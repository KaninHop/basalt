// src/models/mistral5/verdict.cpp - safetensors loader and TP-sharded uploader for Verdict-Nano.
#include "models/mistral5/verdict.hpp"
#include "models/mistral5/model.hpp"

#include "basalt/log.hpp"
#include "basalt/core/model_file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

std::string& verdict_adapter_file() {
    static std::string path;
    return path;
}

VerdictAdapter::~VerdictAdapter() {
    int prev = 0;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    for (const auto& [dev, ptr] : allocs) {
        if (!ptr) continue;
        cudaSetDevice(dev);
        cudaFree(ptr);
    }
    if (have_prev) cudaSetDevice(prev);
    allocs.clear();
}

bool Mistral5Model::verdict_loaded() const {
    return verdict_ && verdict_->loaded;
}

namespace {

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
};

bool parse_st_header(const uint8_t* data, uint64_t fsize, std::map<std::string, StTensor>& out,
                     uint64_t& data_base, std::string& err) {
    if (fsize < 8) {
        err = "safetensors file too small";
        return false;
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, data, 8);
    if (hlen == 0 || hlen > (64ull << 20) || 8 + hlen > fsize) {
        err = "invalid safetensors header length";
        return false;
    }
    core::Json root;
    if (!core::parse_json(reinterpret_cast<const char*>(data + 8), (size_t) hlen, root, err) || !root.is_object()) {
        if (err.empty()) err = "safetensors header is not a JSON object";
        return false;
    }
    data_base = 8 + hlen;
    const uint64_t data_len = fsize - data_base;
    for (const auto& [name, val] : root.members) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) {
            err = "tensor entry '" + name + "' is not an object";
            return false;
        }
        const core::Json* dt = val.get("dtype");
        const core::Json* sh = val.get("shape");
        const core::Json* of = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !of || !of->is_array() || of->items.size() != 2) {
            err = "tensor entry '" + name + "' missing dtype/shape/data_offsets";
            return false;
        }
        StTensor t;
        t.dtype = dt->s;
        for (const core::Json& d : sh->items) {
            if (!d.is_number()) {
                err = "tensor entry '" + name + "' has non-numeric shape";
                return false;
            }
            t.shape.push_back(d.i64());
        }
        t.start = of->items[0].u64();
        t.end = of->items[1].u64();
        if (t.end < t.start || t.end > data_len) {
            err = "tensor entry '" + name + "' offsets out of range";
            return false;
        }
        out[name] = std::move(t);
    }
    return true;
}

const StTensor* require_tensor(const std::map<std::string, StTensor>& ts, const std::string& name,
                               const char* dtype, const std::vector<int64_t>& shape, uint64_t elem_bytes,
                               std::string& err) {
    const auto it = ts.find(name);
    if (it == ts.end()) {
        err = "missing tensor '" + name + "'";
        return nullptr;
    }
    const StTensor& t = it->second;
    if (t.dtype != dtype) {
        err = "tensor '" + name + "' dtype mismatch (got " + t.dtype + ", expected " + dtype + ")";
        return nullptr;
    }
    if (t.shape != shape) {
        err = "tensor '" + name + "' shape mismatch";
        return nullptr;
    }
    uint64_t expected = elem_bytes;
    for (int64_t d : shape) expected *= (uint64_t) d;
    if (t.end - t.start != expected) {
        err = "tensor '" + name + "' byte length mismatch";
        return nullptr;
    }
    return &t;
}

const float* upload_bytes(VerdictAdapter& va, int dev, const void* src, size_t bytes, std::string& err) {
    void* dst = nullptr;
    if (cudaSetDevice(dev) != cudaSuccess || cudaMalloc(&dst, bytes) != cudaSuccess ||
        cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        if (dst) cudaFree(dst);
        err = "failed uploading Verdict-Nano tensor to GPU " + std::to_string(dev);
        return nullptr;
    }
    va.allocs.push_back({dev, dst});
    return static_cast<const float*>(dst);
}

const float* upload_row_slice(VerdictAdapter& va, int dev, const float* base, int64_t row0, int64_t rows,
                              int64_t cols, std::string& err) {
    return upload_bytes(va, dev, base + (size_t) row0 * (size_t) cols,
                        (size_t) rows * (size_t) cols * sizeof(float), err);
}

const float* upload_col_slice(VerdictAdapter& va, int dev, const float* base, int64_t rows, int64_t full_cols,
                              int64_t col0, int64_t cols, std::string& err) {
    std::vector<float> tmp((size_t) rows * (size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(tmp.data() + (size_t) r * (size_t) cols,
                    base + (size_t) r * (size_t) full_cols + (size_t) col0,
                    (size_t) cols * sizeof(float));
    }
    return upload_bytes(va, dev, tmp.data(), tmp.size() * sizeof(float), err);
}

// Slices [18432, 64] into [P_r, 64] on rank r using the exact 4-segment order of Mistral5Model::gdp_tp_n:
// [Q_r | K_r | V_r | O_gate_r].
const float* upload_gdp_qkv_b_shard(VerdictAdapter& va, int dev, const float* base, int rank, int tp_size,
                                    int64_t q0, int64_t k0, int64_t v0, int64_t o0, std::string& err) {
    const int64_t qh = q0 / tp_size, kh = k0 / tp_size, vh = v0 / tp_size, oh = o0 / tp_size;
    const int64_t in_rows_h = qh + kh + vh + oh;
    std::vector<float> tmp((size_t) in_rows_h * kVerdictRank);
    const int64_t src_offs[4] = {
        rank * qh,
        q0 + rank * kh,
        q0 + k0 + rank * vh,
        q0 + k0 + v0 + rank * oh,
    };
    const int64_t lens[4] = {qh, kh, vh, oh};
    size_t dst_off = 0;
    for (int s = 0; s < 4; ++s) {
        const size_t n_elems = (size_t) lens[s] * kVerdictRank;
        std::memcpy(tmp.data() + dst_off, base + (size_t) src_offs[s] * kVerdictRank, n_elems * sizeof(float));
        dst_off += n_elems;
    }
    return upload_bytes(va, dev, tmp.data(), tmp.size() * sizeof(float), err);
}

}  // namespace

bool Mistral5Model::load_verdict_adapter(std::string& err) {
    verdict_.reset();
    std::string path = verdict_adapter_file();
    if (path.empty()) {
        if (const char* e = std::getenv("MISTRAL5_VERDICT_ADAPTER"); e && *e) path = e;
    }
    if (path.empty()) return true;

    if (tp2_) {
        err = "--verdict-adapter is not supported with --gpu-mode tensor";
        return false;
    }
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd;
    const int64_t FF = g.n_ff;
    const int64_t q0 = g.gdp.q_cols(), k0 = g.gdp.k_cols(), v0 = g.gdp.v_cols(), o0 = g.gdp.out_cols();
    const int64_t P = q0 + k0 + v0 + o0;
    const int N = tp_size_;
    if (E != 3072 || FF != 12288 || q0 != 3072 || k0 != 9216 || v0 != 4608 || o0 != 1536 ||
        blocks_[0].size() != 44) {
        err = "--verdict-adapter requires Mistral-5-Nano geometry (E=3072, FF=12288, P=18432, 44 blocks)";
        return false;
    }
    if (blocks_[0][39].b.kind != Kind::Gdp || blocks_[0][39].moe.layer < 0 ||
        blocks_[0][40].b.kind != Kind::Gdp || blocks_[0][40].moe.layer >= 0 ||
        blocks_[0][41].b.kind != Kind::Mlp ||
        blocks_[0][42].b.kind != Kind::Gdp || blocks_[0][42].moe.layer >= 0 ||
        blocks_[0][43].b.kind != Kind::Mlp) {
        err = "--verdict-adapter block layout mismatch at blocks 39..43";
        return false;
    }
    if ((q0 % N) != 0 || (k0 % N) != 0 || (v0 % N) != 0 || (o0 % N) != 0 || (FF % N) != 0) {
        err = "--verdict-adapter geometry not divisible by TP=" + std::to_string(N);
        return false;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open --verdict-adapter " + path;
        return false;
    }
    const std::streamsize fsize = in.tellg();
    if (fsize < 16 || (uint64_t) fsize > (256ull << 20)) {
        err = "--verdict-adapter " + path + ": unexpected file size " + std::to_string((long long) fsize);
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t) fsize);
    if (!in.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        err = "--verdict-adapter " + path + ": failed reading file";
        return false;
    }

    std::map<std::string, StTensor> ts;
    uint64_t data_base = 0;
    if (!parse_st_header(buf.data(), (uint64_t) fsize, ts, data_base, err)) {
        err = "--verdict-adapter " + path + ": " + err;
        return false;
    }

    const int64_t R = kVerdictRank;
    const int64_t NL = kVerdictLetters;
    const StTensor* t_letters = require_tensor(ts, "letters", "I64", {NL}, 8, err);
    const StTensor* t_head = require_tensor(ts, "head", "F32", {NL, E}, 4, err);
    const StTensor* t_sh37_a = require_tensor(ts, "banks.shared37_a", "F32", {R, 3 * E}, 4, err);
    const StTensor* t_sh37_b = require_tensor(ts, "banks.shared37_b", "F32", {E, R}, 4, err);
    const StTensor* t_qkv38_a = require_tensor(ts, "banks.qkv38_a", "F32", {R, E}, 4, err);
    const StTensor* t_qkv38_b = require_tensor(ts, "banks.qkv38_b", "F32", {P, R}, 4, err);
    const StTensor* t_o38_a = require_tensor(ts, "banks.o38_a", "F32", {R, o0 + 3 * E}, 4, err);
    const StTensor* t_o38_b = require_tensor(ts, "banks.o38_b", "F32", {E, R}, 4, err);
    const StTensor* t_up38_a = require_tensor(ts, "banks.up38_a", "F32", {R, E}, 4, err);
    const StTensor* t_up38_b = require_tensor(ts, "banks.up38_b", "F32", {FF, R}, 4, err);
    const StTensor* t_dn38_a = require_tensor(ts, "banks.down38_a", "F32", {R, FF}, 4, err);
    const StTensor* t_dn38_b = require_tensor(ts, "banks.down38_b", "F32", {E, R}, 4, err);
    const StTensor* t_qkv39_a = require_tensor(ts, "banks.qkv_a", "F32", {R, E}, 4, err);
    const StTensor* t_qkv39_b = require_tensor(ts, "banks.qkv_b", "F32", {P, R}, 4, err);
    const StTensor* t_o39_a = require_tensor(ts, "banks.o39_a", "F32", {R, o0}, 4, err);
    const StTensor* t_o39_b = require_tensor(ts, "banks.o39_b", "F32", {E, R}, 4, err);
    const StTensor* t_up39_a = require_tensor(ts, "banks.up39_a", "F32", {R, E}, 4, err);
    const StTensor* t_up39_b = require_tensor(ts, "banks.up39_b", "F32", {FF, R}, 4, err);
    const StTensor* t_dn39_a = require_tensor(ts, "banks.down39_a", "F32", {R, FF}, 4, err);
    const StTensor* t_dn39_b = require_tensor(ts, "banks.down39_b", "F32", {E, R}, 4, err);
    if (!t_letters || !t_head || !t_sh37_a || !t_sh37_b || !t_qkv38_a || !t_qkv38_b || !t_o38_a || !t_o38_b ||
        !t_up38_a || !t_up38_b || !t_dn38_a || !t_dn38_b || !t_qkv39_a || !t_qkv39_b || !t_o39_a || !t_o39_b ||
        !t_up39_a || !t_up39_b || !t_dn39_a || !t_dn39_b) {
        err = "--verdict-adapter " + path + ": " + err;
        return false;
    }

    auto f32_ptr = [&](const StTensor* t) {
        return reinterpret_cast<const float*>(buf.data() + data_base + t->start);
    };
    const int64_t* letters_i64 = reinterpret_cast<const int64_t*>(buf.data() + data_base + t_letters->start);

    auto va = std::make_unique<VerdictAdapter>();
    for (int i = 0; i < kVerdictLetters; ++i) {
        if (letters_i64[i] < 0 || letters_i64[i] >= g.n_vocab) {
            err = "--verdict-adapter: letter token id out of vocab range";
            return false;
        }
        va->letters_h[i] = (int32_t) letters_i64[i];
    }

    const int dev0 = tp_size_ > 1 ? tp_dev_[0] : device_;
    VerdictRankWeights& r0 = va->rank[0];
    if (!(r0.shared37_a = upload_bytes(*va, dev0, f32_ptr(t_sh37_a), (size_t) R * 3 * E * 4, err)) ||
        !(r0.shared37_b = upload_bytes(*va, dev0, f32_ptr(t_sh37_b), (size_t) E * R * 4, err)) ||
        !(r0.o38_a_skip = upload_col_slice(*va, dev0, f32_ptr(t_o38_a), R, o0 + 3 * E, o0, 3 * E, err)) ||
        !(r0.head = upload_bytes(*va, dev0, f32_ptr(t_head), (size_t) NL * E * 4, err))) {
        cudaSetDevice(device_);
        return false;
    }
    {
        const float* lp = upload_bytes(*va, dev0, va->letters_h, sizeof(va->letters_h), err);
        if (!lp) {
            cudaSetDevice(device_);
            return false;
        }
        r0.letters = reinterpret_cast<const int32_t*>(lp);
    }

    const int64_t oh = o0 / N;
    const int64_t ff_h = FF / N;
    for (int r = 0; r < N; ++r) {
        const int dev = N > 1 ? tp_dev_[r] : device_;
        VerdictRankWeights& vr = va->rank[r];
        if (!(vr.qkv38_a = upload_bytes(*va, dev, f32_ptr(t_qkv38_a), (size_t) R * E * 4, err)) ||
            !(vr.qkv38_b = upload_gdp_qkv_b_shard(*va, dev, f32_ptr(t_qkv38_b), r, N, q0, k0, v0, o0, err)) ||
            !(vr.o38_a = upload_col_slice(*va, dev, f32_ptr(t_o38_a), R, o0 + 3 * E, r * oh, oh, err)) ||
            !(vr.o38_b = upload_bytes(*va, dev, f32_ptr(t_o38_b), (size_t) E * R * 4, err)) ||
            !(vr.up38_a = upload_bytes(*va, dev, f32_ptr(t_up38_a), (size_t) R * E * 4, err)) ||
            !(vr.up38_b = upload_row_slice(*va, dev, f32_ptr(t_up38_b), r * ff_h, ff_h, R, err)) ||
            !(vr.down38_a = upload_col_slice(*va, dev, f32_ptr(t_dn38_a), R, FF, r * ff_h, ff_h, err)) ||
            !(vr.down38_b = upload_bytes(*va, dev, f32_ptr(t_dn38_b), (size_t) E * R * 4, err)) ||
            !(vr.qkv39_a = upload_bytes(*va, dev, f32_ptr(t_qkv39_a), (size_t) R * E * 4, err)) ||
            !(vr.qkv39_b = upload_gdp_qkv_b_shard(*va, dev, f32_ptr(t_qkv39_b), r, N, q0, k0, v0, o0, err)) ||
            !(vr.o39_a = upload_col_slice(*va, dev, f32_ptr(t_o39_a), R, o0, r * oh, oh, err)) ||
            !(vr.o39_b = upload_bytes(*va, dev, f32_ptr(t_o39_b), (size_t) E * R * 4, err)) ||
            !(vr.up39_a = upload_bytes(*va, dev, f32_ptr(t_up39_a), (size_t) R * E * 4, err)) ||
            !(vr.up39_b = upload_row_slice(*va, dev, f32_ptr(t_up39_b), r * ff_h, ff_h, R, err)) ||
            !(vr.down39_a = upload_col_slice(*va, dev, f32_ptr(t_dn39_a), R, FF, r * ff_h, ff_h, err)) ||
            !(vr.down39_b = upload_bytes(*va, dev, f32_ptr(t_dn39_b), (size_t) E * R * 4, err))) {
            cudaSetDevice(device_);
            return false;
        }
    }

    cudaSetDevice(device_);
    va->loaded = true;
    basalt::log::info("basalt mistral5",
                      "Verdict-Nano adapter loaded: %s (tp=%d, letters=[%d..%d], blocks=%d..%d)",
                      path.c_str(), N, va->letters_h[0], va->letters_h[kVerdictLetters - 1],
                      va->bi_37, va->bi_39_mlp);
    verdict_ = std::move(va);
    return true;
}

}  // namespace basalt::models::mistral5
