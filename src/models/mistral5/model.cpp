// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/verdict.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
// The tier's admission constants and kLayerSlotWeights live in pack.hpp so ExpertTier and TpExpertStore share them.
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

bool automatic_copies(const model::LoadRequest& req) {
    return req.gpus.mode == program::GpuMode::One && req.expert_cache <= 0 && !req.resident_budget &&
           !req.diag_tier_frozen && req.diag_tier_vram < 0 && req.diag_tier_ram < 0;
}

}  // namespace

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card and on a tensor pair alike.
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor))
        return kSoloRows;
    return kRows;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    z.cells = cell_bytes(g, kv, mtp) * (uint64_t) context + (uint64_t) z.slots * (4ull << 20);
    // Admission and the pool still count the whole context. A single card's automatic copies can use
    // the unbacked tail past the default context. Session::ensure returns segments as the cells map.
    if (context > kDefaultContext && z.slots == 1 && automatic_copies(req))
        z.lendable = cell_bytes(g, kv, mtp) * (uint64_t) (context - kDefaultContext);
    const uint64_t state = slot_bytes(g, mtp, z.verify_rows);
    z.pool = z.cells + (uint64_t) z.slots * state;
    z.need = z.cells + core::policy::slot_state_room(state, z.slots, req.diag_tier_frozen) + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
    uint64_t one_each = 0;
    for (const ExpertLayer& el : layers) {
        const uint64_t aligned = (el.blob_bytes + 255) / 256 * 256;
        z.slot = std::max(z.slot, aligned);
        one_each += aligned;
    }
    // One text session budgets the full KV beside homes. The image encoder can borrow copies, never fixed homes.
    if (req.vision || z.slots > 1 || req.gpus.cards.size() > 1 ||
        core::policy::staging_possible(free_b, one_each, 2 * z.slot, g.n_expert))
        z.prompt_room = PromptPath::reserve_bytes(g, context);
    return z;
}

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // attach() still needs the full sum for plan_ext(). On reclaim the session is already
    // backed, so a copies-only tier needs just the module allowance above its free floor.
    res.beside_homes = res.homes - kModuleRoom;
    res.modules = kModuleRoom;
    return res;
}

uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve) {
    if (experts.empty() || !basalt::kernels::mx_vhead_supported(g.n_embd, g.n_vocab, 1)) return 0;
    const uint64_t slot = sizing.slot, layers = experts.size();
    const uint64_t bytes = basalt::kernels::mx_vproxy_bytes(g.n_embd, g.n_vocab) + basalt::kernels::mx_vhead_scratch_bytes();
    uint64_t room = sizing.need + (uint64_t) g.n_used * layers * slot;   // the fewest slots the tier opens with
    if (expert_cache > 0) {   // a given count, with what the tier keeps free beside homes (the larger of its reserves)
        const uint64_t n = std::min<uint64_t>((uint64_t) expert_cache / layers, (uint64_t) g.n_expert);
        const core::ExpertTier::Reserve res = tier_reserve(sizing);
        room = std::max(room, res.homes + ((uint64_t) g.n_expert - n) * res.per_off + n * layers * slot);
    }
    return free >= room + reserve + bytes ? bytes : 0;
}

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (tp2_) {   // the second card's work on its own thread, then the first card's, then the pair's sync objects
        tp_abort_all();
        if (stream_[0]) cudaStreamSynchronize(stream_[0]);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                if (stream_[1]) cudaStreamSynchronize(stream_[1]);
                batch_[1].reset();
                for (cudaEvent_t e : {fork_ev_[1], join_ev_[1]})
                    if (e) cudaEventDestroy(e);
                if (side_[1]) cudaStreamDestroy(side_[1]);
                if (stream_[1]) cudaStreamDestroy(stream_[1]);
            });
        }
        batch_[0].reset();
        tp_prompt_.reset();
        for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
            if (e) cudaEventDestroy(e);
        if (side_[0]) cudaStreamDestroy(side_[0]);
        if (stream_[0]) cudaStreamDestroy(stream_[0]);
        tp_experts_.reset();
        for (basalt::kernels::TpSync* p : {tp_pf_, tp_mtp_, tp_lat_, tp_dec_}) basalt::kernels::tp_sync_free(p);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                for (void* p : dev_[1]) cudaFree(p);
                dev_[1].clear();
            });
            tp_worker_->stop();
        }
        for (void* p : dev_[0]) cudaFree(p);
        if (dctx_row_host_) cudaFreeHost(dctx_row_host_);
        if (dctx_host_) cudaFreeHost(dctx_host_);
        if (embd_host_) cudaFreeHost(embd_host_);
        if (fd_ >= 0) platform::close_fd(fd_);
        return;
    }
    if (stream_[0]) cudaStreamSynchronize(stream_[0]);
    prefill_pool_.reset();
    for (int r = 1; r < tp_size_; ++r) {
        if (tp_streams_[r]) {
            cudaSetDevice(tp_dev_[r]);
            cudaStreamSynchronize(tp_streams_[r]);
            cudaStreamDestroy(tp_streams_[r]);
            tp_streams_[r] = nullptr;
        }
    }
    if (tp_size_ > 1) cudaSetDevice(device_);
    for (auto& ln : prefill_lanes_) ln.reset();
    prefill_lanes_.clear();
    batch_[0].reset();
    prompt_.reset();
    for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
        if (e) cudaEventDestroy(e);
    if (side_[0]) cudaStreamDestroy(side_[0]);
    if (stream_[0]) cudaStreamDestroy(stream_[0]);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    tp_ar_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (int r = 1; r < tp_size_; ++r) {
        cudaSetDevice(tp_dev_[r]);
        if (dwm_vecs_[r]) {
            cudaFree(dwm_vecs_[r]);
            dwm_vecs_[r] = nullptr;
        }
        for (void* p : tp_dev_bufs_[r]) cudaFree(p);
        tp_dev_bufs_[r].clear();
    }
    if (tp_size_ > 1) cudaSetDevice(device_);
    if (dwm_vecs_[0]) {
        cudaFree(dwm_vecs_[0]);
        dwm_vecs_[0] = nullptr;
    }
    for (void* p : dev_[0]) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tp2_ ? nullptr : tier_.get(); }

bool Mistral5Model::experts_off() const {
    return tp2_ ? (tp_experts_ && tp_experts_->off_card()) : (experts_ && experts_->off_card());
}

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

std::string& dwm_bank_file() {
    static std::string path;
    return path;
}

std::string& tensor_link_mode() {
    static std::string mode;
    return mode;
}

bool Mistral5Model::load_dwm_bank(std::string& err) {
    dwm_blocks_.assign(blocks_[0].size(), DwmBlock{});
    std::string path = dwm_bank_file();
    if (path.empty()) {
        if (const char* e = std::getenv("MISTRAL5_DWM_BANK"); e && *e) path = e;
    }
    if (path.empty()) return true;

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open --dwm-bank " + path;
        return false;
    }
    const std::streamsize fsize = in.tellg();
    if (fsize < 24) {
        err = "--dwm-bank " + path + ": file too small";
        return false;
    }
    in.seekg(0, std::ios::beg);

    char magic[8] = {};
    uint32_t hdr[4] = {};
    if (!in.read(magic, 8) || !in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        err = "--dwm-bank " + path + ": failed to read header";
        return false;
    }
    if (std::memcmp(magic, "M5DWM001", 8) != 0) {
        err = "--dwm-bank " + path + ": bad magic (expected M5DWM001)";
        return false;
    }
    const uint32_t version = hdr[0], n_embd = hdr[1], n_blocks = hdr[2], n_vecs = hdr[3];
    if (version != 1) {
        err = "--dwm-bank " + path + ": unsupported version " + std::to_string(version);
        return false;
    }
    if ((int) n_embd != pack_.geo.n_embd) {
        err = "--dwm-bank " + path + ": n_embd mismatch (" + std::to_string(n_embd) + " vs " +
              std::to_string(pack_.geo.n_embd) + ")";
        return false;
    }
    int mixer_count = 0;
    for (const BlockWeights& bw : blocks_[0]) {
        if (bw.b.kind == Kind::Gdp || bw.b.kind == Kind::Sdsa) ++mixer_count;
    }
    if ((int) n_blocks != mixer_count) {
        err = "--dwm-bank " + path + ": n_blocks mismatch (" + std::to_string(n_blocks) + " vs " +
              std::to_string(mixer_count) + " mixer blocks)";
        return false;
    }
    if (n_vecs == 0) {
        err = "--dwm-bank " + path + ": n_vecs is 0";
        return false;
    }
    const uint64_t expected_bytes = 24ull + (uint64_t) n_blocks * 20ull + (uint64_t) n_vecs * (uint64_t) n_embd * 4ull;
    if ((uint64_t) fsize != expected_bytes) {
        err = "--dwm-bank " + path + ": size mismatch (" + std::to_string((uint64_t) fsize) + " vs expected " +
              std::to_string(expected_bytes) + ")";
        return false;
    }

    struct RawBlock {
        float wo_alpha, sh_alpha, routed_alpha;
        int32_t r1_idx, r2_idx;
    };
    static_assert(sizeof(RawBlock) == 20, "RawBlock must be 20 bytes");
    std::vector<RawBlock> raw_blocks(n_blocks);
    std::vector<float> vecs((size_t) n_vecs * (size_t) n_embd);
    if (!in.read(reinterpret_cast<char*>(raw_blocks.data()), (std::streamsize) (n_blocks * sizeof(RawBlock))) ||
        !in.read(reinterpret_cast<char*>(vecs.data()), (std::streamsize) (vecs.size() * sizeof(float)))) {
        err = "--dwm-bank " + path + ": failed to read payload";
        return false;
    }

    int mixer_idx = 0;
    int wo_r1 = 0, wo_r2 = 0, sh_cnt = 0, rt_cnt = 0;
    for (size_t bi = 0; bi < blocks_[0].size(); ++bi) {
        const BlockWeights& bw = blocks_[0][bi];
        if (bw.b.kind != Kind::Gdp && bw.b.kind != Kind::Sdsa) continue;
        const RawBlock& rb = raw_blocks[(size_t) mixer_idx++];
        if (rb.r1_idx < -1 || rb.r1_idx >= (int32_t) n_vecs || rb.r2_idx < -1 || rb.r2_idx >= (int32_t) n_vecs) {
            err = "--dwm-bank " + path + ": vector index out of range at block " + std::to_string(mixer_idx - 1);
            return false;
        }
        if ((rb.wo_alpha != 0.0f || rb.sh_alpha != 0.0f || rb.routed_alpha != 0.0f) && rb.r1_idx < 0) {
            err = "--dwm-bank " + path + ": nonzero alpha without r1_idx at block " + std::to_string(mixer_idx - 1);
            return false;
        }
        if ((rb.sh_alpha != 0.0f || rb.routed_alpha != 0.0f) && bw.moe.layer < 0) {
            err = "--dwm-bank " + path + ": MoE alpha set on non-MoE block " + std::to_string(mixer_idx - 1);
            return false;
        }
        dwm_blocks_[bi] = DwmBlock{rb.wo_alpha, rb.sh_alpha, rb.routed_alpha, rb.r1_idx, rb.r2_idx};
        if (rb.wo_alpha != 0.0f) {
            if (rb.r2_idx >= 0) ++wo_r2;
            else ++wo_r1;
        }
        if (rb.sh_alpha != 0.0f) ++sh_cnt;
        if (rb.routed_alpha != 0.0f) ++rt_cnt;
    }

    const size_t vbytes = vecs.size() * sizeof(float);
    for (int r = 0; r < tp_size_; ++r) {
        cudaSetDevice(tp_dev_[r]);
        if (cudaMalloc(&dwm_vecs_[r], vbytes) != cudaSuccess ||
            cudaMemcpy(dwm_vecs_[r], vecs.data(), vbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(device_);
            err = "--dwm-bank: failed to upload vectors to GPU " + std::to_string(tp_dev_[r]);
            return false;
        }
    }
    cudaSetDevice(device_);
    dwm_n_vecs_ = (int) n_vecs;
    const int wo_cnt = wo_r1 + wo_r2;
    basalt::log::info("basalt mistral5",
                      "DWM bank loaded: %s (%d targets: %d wo [%d rank-2, %d rank-1], %d sh_down, %d lat_up; %.1f KiB x %d rank%s)",
                      path.c_str(), wo_cnt + sh_cnt + rt_cnt, wo_cnt, wo_r2, wo_r1, sh_cnt, rt_cnt,
                      (double) vbytes / 1024.0, tp_size_, tp_size_ == 1 ? "" : "s");
    return true;
}

// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
std::string read_draft_ids(int V, std::vector<int32_t>& ids, std::string& path, std::string& note) {
    path = draft_vocab_file();
    ids.clear();
    note.clear();
    const bool given = !path.empty();
    if (path == "none") return "";
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) return "--draft-vocab " + path + ": " + e;
    ids.resize(ids.size() / 16 * 16);
    return "";
}

uint64_t draft_head_bytes(const Geometry& g, size_t ids) {
    const int64_t rows = ids ? (int64_t) ids + kDraftCtxRows : (int64_t) g.n_vocab;
    uint64_t sum = core::cuda_malloc_bytes(basalt::kernels::mx_screen_bytes((int) g.n_embd, rows));
    if (ids)
        sum += core::cuda_malloc_bytes(mx8_bytes(rows, g.n_embd)) + core::cuda_malloc_bytes((uint64_t) rows * 4) +
               core::cuda_malloc_bytes((uint64_t) kDraftCtxRows * 4);
    return sum;
}

bool Mistral5Model::draft_vocab(std::string& err) {
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string path, note;
    if (const std::string e = read_draft_ids(V, ids, path, note); !e.empty()) {
        err = e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    // spare rows after the list's: a request's tokens the list lacks (draft_ctx). Until given a token they repeat the
    // list's last row and token, which ties lose to the row itself.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_[0].K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_[0] = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_[0] = {w, n, K};
    dmap_[0] = map;
    if (tp_mtp_sharded_ && (n % (16 * tp_size_) == 0)) {
        const int64_t sh_rows = n / tp_size_;
        const uint64_t sh_bytes = mx8_bytes(sh_rows, K);
        tp_dhead_[0] = {w, sh_rows, K};
        bool ok_sh = true;
        for (int r = 1; r < tp_size_; ++r) {
            auto* pw = static_cast<uint8_t*>(device_buf_on(r, sh_bytes));
            if (!pw) {
                ok_sh = false;
                break;
            }
            tp_dhead_[r] = {pw, sh_rows, K};
        }
        tp_dhead_sharded_ = ok_sh;
        if (tp_dhead_sharded_) {
            basalt::log::info("basalt mistral5", "TP=%d draft head sharded (%lld rows/rank, %.1f MiB each on peers)",
                              tp_size_, (long long) sh_rows, (double) sh_bytes / 1048576.0);
        }
    }
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}

void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (tp2_) {
        draft_ctx_tp2(prompt, n, pick);
        return;
    }
    if (!dctx_.on() || !head_screen_[0]) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    const int64_t k = (int64_t) ids.size(), rb = (int64_t) mx8_bytes(1, head_[0].K);
    const cudaStream_t s = (cudaStream_t) stream;
    // the rows first, then the map: a draft read in between scores a token's row as its old token, some token's own row
    // staged in page-locked memory at the rows' own offset, so the copy never holds the host back
    std::copy(ids.begin(), ids.end(), dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_[0] + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    if (tp_head_sharded_) {
        const uint8_t* rw[TpAllReduce::kMaxRanks] = {};
        for (int r = 0; r < tp_size_; ++r) rw[r] = tp_head(r).w;
        tp_ar_->gather_table_rows_p2p(rw, head_[0].rows, rb, dctx_ids_[0] + (at - dbase_), k,
                                      const_cast<uint8_t*>(dhead_[0].w) + at * rb, s);
    } else {
        kernels::gather_rows(head_[0].w, rb, dctx_ids_[0] + (at - dbase_), k, const_cast<uint8_t*>(dhead_[0].w) + at * rb, s);
    }
    basalt::kernels::mx_screen_pack_rows(dhead_[0].w, (int) head_[0].K, dhead_[0].rows, at, k, head_screen_[0], s);
    if (tp_dhead_sharded_ && dmap_[0]) {
        const int64_t sh_rows = dhead_[0].rows / tp_size_;
        for (int r = 1; r < tp_size_; ++r) {
            const int64_t r0 = (int64_t) r * sh_rows, r1 = r0 + sh_rows;
            const int64_t ov0 = std::max(at, r0), ov1 = std::min(at + k, r1);
            if (ov0 < ov1) {
                cudaMemcpyPeerAsync(const_cast<uint8_t*>(tp_dhead_[r].w) + (ov0 - r0) * rb, tp_dev_[r],
                                    dhead_[0].w + ov0 * rb, device_, (size_t) (ov1 - ov0) * (size_t) rb, s);
            }
        }
    }
    cudaMemcpyAsync(dmap_[0] + at, dctx_ids_[0] + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void* Mistral5Model::device_buf(uint64_t bytes, int rank) {
    void* p = nullptr;
    if (rank == 0) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_[0].push_back(p);
        return p;
    }
    tp_worker_->run([&] {   // the second card's allocations on its own thread
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
        }
    });
    if (p) dev_[1].push_back(p);
    return p;
}

void* Mistral5Model::dense_buf(uint64_t bytes, int rank) {
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    if (rank < 0 || rank >= TpAllReduce::kMaxRanks || !dense_arena_[rank] ||
        aligned > dense_arena_bytes_[rank] - dense_at_[rank])
        return nullptr;
    void* p = dense_arena_[rank] + dense_at_[rank];
    dense_at_[rank] += aligned;
    return p;
}

void* Mistral5Model::device_buf_on(int rank, uint64_t bytes) {
    if (rank == 0) return device_buf(bytes);
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(tp_dev_[rank]);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        cudaSetDevice(prev);
        return nullptr;
    }
    tp_dev_bufs_[rank].push_back(p);
    cudaSetDevice(prev);
    return p;
}

float* Mistral5Model::small_on(int rank, const std::string& name, uint64_t floats, core::LoadPlan& reads, int file,
                               std::string& err) {
    if (rank == 0) return small(name, floats, reads, file, err);
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(t->bytes, rank);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = tp_dev_[rank];
    reads.add(it);
    return static_cast<float*>(p);
}

float* Mistral5Model::small_slice_on(int rank, const std::string& name, uint64_t elem_off, uint64_t floats, core::LoadPlan& reads,
                                     int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || (elem_off + floats) * 4 > t->bytes) {
        err = name + " slice invalid";
        return nullptr;
    }
    void* p = dense_buf(floats * 4, rank);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset + elem_off * 4;
    it.bytes = floats * 4;
    it.dev = p;
    it.device = tp_dev_[rank];
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8_row_slice_on(int rank, const std::string& name, int64_t full_rows, int64_t row_off, int64_t rows,
                                     int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(full_rows, K) || row_off + rows > full_rows) {
        err = name + " row slice invalid";
        return false;
    }
    const uint64_t row_b = mx8_bytes(1, K);
    void* p = dense_buf((uint64_t) rows * row_b, rank);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset + (uint64_t) row_off * row_b;
    it.bytes = (uint64_t) rows * row_b;
    it.dev = p;
    it.device = tp_dev_[rank];
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    if (rank == 0) weight_bytes_ += it.bytes;
    return true;
}

bool Mistral5Model::mx8_col_shard_n(const std::string& name, int64_t rows, int64_t full_K, Mx8* out_m,
                                    std::vector<ColShard>& shards, std::string& err) {
    const TensorRef* t = pack_.find(name);
    const int N = tp_size_;
    if (!t || t->type != kTypeMxfp8 || full_K % (128 * N) != 0 || rows % 16 || t->bytes != mx8_bytes(rows, full_K)) {
        err = name + " cannot be column-sharded for TP=" + std::to_string(N);
        return false;
    }
    const int64_t part_K = full_K / N;
    const uint64_t part_b = mx8_bytes(rows, part_K);
    ColShard cs{t->offset, rows, full_K, {}};
    for (int r = 0; r < N; ++r) {
        void* p = dense_buf(part_b, r);
        if (!p) {
            err = "out of device memory column-sharding " + name;
            return false;
        }
        cs.dst[r] = p;
        out_m[r] = {static_cast<const uint8_t*>(p), rows, part_K};
    }
    weight_bytes_ += part_b;
    shards.push_back(cs);
    return true;
}

bool Mistral5Model::bf16_col_shard_n(const std::string& name, int64_t rows, int64_t full_K, Bf16* out_m,
                                     std::vector<ColShard>& shards, std::string& err) {
    const TensorRef* t = pack_.find(name);
    const int N = tp_size_;
    if (!t || t->type != kTypeBF16 || full_K % (16 * N) != 0 ||
        t->bytes != (uint64_t) rows * (uint64_t) full_K * 2) {
        err = name + " cannot be BF16 column-sharded for TP=" + std::to_string(N);
        return false;
    }
    const int64_t part_K = full_K / N;
    const uint64_t part_b = (uint64_t) rows * (uint64_t) part_K * 2;
    ColShard cs{t->offset, rows, full_K, {}, true};
    for (int r = 0; r < N; ++r) {
        void* p = dense_buf(part_b, r);
        if (!p) {
            err = "out of device memory column-sharding " + name;
            return false;
        }
        cs.dst[r] = p;
        out_m[r] = {static_cast<const uint16_t*>(p), rows, part_K};
    }
    weight_bytes_ += part_b;
    shards.push_back(cs);
    return true;
}

bool Mistral5Model::ports_on(int rank, const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p,
                             std::string& err) {
    const std::string n = b + port;
    return (p.read = small_on(rank, n + "_read", kStreams, reads, file, err)) &&
           (p.write = small_on(rank, n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small_on(rank, n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::gdp_tp_n(const std::string& b, core::LoadPlan& reads, int file, BlockWeights* bw[TpAllReduce::kMaxRanks],
                             std::vector<ColShard>& shards, std::string& err) {
    const Geometry& g = pack_.geo;
    const GdpShape& gs = g.gdp;
    const int N = tp_size_;
    const int64_t E = g.n_embd;
    const int hh = gs.heads / N;
    const int64_t q0 = gs.q_cols(), k0 = gs.k_cols(), v0 = gs.v_cols(), o0 = gs.out_cols();
    const int64_t qh = q0 / N, kh = k0 / N, vh = v0 / N, oh = o0 / N;
    const int64_t in_rows_h = qh + kh + vh + oh;
    const uint64_t row_b = mx8_bytes(1, E);
    const TensorRef* tin = pack_.find(b + "gdp_in");
    const TensorRef* tab = pack_.find(b + "gdp_ab");
    const TensorRef* tcv = pack_.find(b + "gdp_conv");
    if (!tin || tin->type != kTypeMxfp8 || tin->bytes != (uint64_t) (q0 + k0 + v0 + o0) * row_b ||
        !tab || tab->type != kTypeBF16 || tab->bytes != (uint64_t) gs.heads * (1 + gs.n) * E * 2 ||
        !tcv || tcv->type != kTypeF32 || tcv->bytes != (uint64_t) (q0 + k0 + v0) * gs.conv * 4) {
        err = b + "gdp_* invalid for TP=" + std::to_string(N);
        return false;
    }
    Mx8 out_m[TpAllReduce::kMaxRanks];
    for (int r = 0; r < N; ++r) {
        GdpWeights& d = bw[r]->gdp;
        // gdp_in: 4 head-major slices [Q_r | K_r | V_r | gate_r]
        void* pin = dense_buf((uint64_t) in_rows_h * row_b, r);
        if (!pin) {
            err = "out of device memory loading " + b + "gdp_in";
            return false;
        }
        const int64_t src_offs[4] = {r * qh, q0 + r * kh, q0 + k0 + r * vh, q0 + k0 + v0 + r * oh};
        const int64_t lens[4] = {qh, kh, vh, oh};
        uint64_t dst_off = 0;
        for (int s = 0; s < 4; ++s) {
            core::LoadItem it;
            it.file = file;
            it.off = tin->offset + (uint64_t) src_offs[s] * row_b;
            it.bytes = (uint64_t) lens[s] * row_b;
            it.dev = static_cast<uint8_t*>(pin) + dst_off;
            it.device = tp_dev_[r];
            reads.add(it);
            dst_off += it.bytes;
        }
        d.in = {static_cast<const uint8_t*>(pin), in_rows_h, E};
        if (r == 0) weight_bytes_ += (uint64_t) in_rows_h * row_b;

        // gdp_ab: [decay_r (hh) | betas_r (hh * n)] x E (BF16)
        const uint64_t ab_row_b = (uint64_t) E * 2;
        const int64_t ab_rows_h = (int64_t) hh * (1 + gs.n);
        void* pab = dense_buf((uint64_t) ab_rows_h * ab_row_b, r);
        if (!pab) {
            err = "out of device memory loading " + b + "gdp_ab";
            return false;
        }
        {
            core::LoadItem it0;
            it0.file = file;
            it0.off = tab->offset + (uint64_t) (r * hh) * ab_row_b;
            it0.bytes = (uint64_t) hh * ab_row_b;
            it0.dev = pab;
            it0.device = tp_dev_[r];
            reads.add(it0);
            core::LoadItem it1;
            it1.file = file;
            it1.off = tab->offset + (uint64_t) (gs.heads + r * hh * gs.n) * ab_row_b;
            it1.bytes = (uint64_t) (hh * gs.n) * ab_row_b;
            it1.dev = static_cast<uint8_t*>(pab) + (uint64_t) hh * ab_row_b;
            it1.device = tp_dev_[r];
            reads.add(it1);
        }
        d.ab = {static_cast<const uint16_t*>(pab), ab_rows_h, E};
        if (r == 0) weight_bytes_ += (uint64_t) ab_rows_h * ab_row_b;

        // gdp_conv: [Q_r | K_r | V_r] x gs.conv (F32)
        const uint64_t cv_row_b = (uint64_t) gs.conv * 4;
        void* pcv = dense_buf((uint64_t) (qh + kh + vh) * cv_row_b, r);
        if (!pcv) {
            err = "out of device memory loading " + b + "gdp_conv";
            return false;
        }
        uint64_t cv_dst = 0;
        for (int s = 0; s < 3; ++s) {
            core::LoadItem it;
            it.file = file;
            it.off = tcv->offset + (uint64_t) src_offs[s] * cv_row_b;
            it.bytes = (uint64_t) lens[s] * cv_row_b;
            it.dev = static_cast<uint8_t*>(pcv) + cv_dst;
            it.device = tp_dev_[r];
            reads.add(it);
            cv_dst += it.bytes;
        }
        d.conv = static_cast<const float*>(pcv);
        if (!(d.a_log = small_slice_on(r, b + "gdp_a_log", (uint64_t) (r * hh), (uint64_t) hh, reads, file, err)) ||
            !(d.dt_bias = small_slice_on(r, b + "gdp_dt_bias", (uint64_t) (r * hh), (uint64_t) hh, reads, file, err)) ||
            !(d.norm = small_slice_on(r, b + "gdp_norm", (uint64_t) (r * oh), (uint64_t) oh, reads, file, err)))
            return false;
    }
    if (!mx8_col_shard_n(b + "gdp_out", E, o0, out_m, shards, err)) return false;
    for (int r = 0; r < N; ++r) bw[r]->gdp.out = out_m[r];
    return true;
}

bool Mistral5Model::sdsa_tp_w(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights* sw[TpAllReduce::kMaxRanks],
                               std::vector<ColShard>& shards, std::string& err) {
    const Geometry& g = pack_.geo;
    const int N = tp_size_;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t qh = qd / N, kv_rows = 2 * g.head_dim;
    const int64_t iq_full = (int64_t) g.idx_heads * g.idx_dim, iqh = iq_full / N;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    const uint64_t row_b = mx8_bytes(1, E);
    const TensorRef* tqkv = pack_.find(b + "attn_qkv");
    const TensorRef* tkw = pack_.find(b + "idx_kw");
    if (!tqkv || tqkv->type != kTypeMxfp8 || tqkv->bytes != (uint64_t) (qd + kv_rows) * row_b ||
        !tkw || tkw->type != kTypeBF16 || tkw->bytes != (uint64_t) kw_rows * E * 2) {
        err = b + "attn_qkv/idx_kw invalid for TP=" + std::to_string(N);
        return false;
    }
    Mx8 out_m[TpAllReduce::kMaxRanks];
    for (int r = 0; r < N; ++r) {
        SdsaWeights& w = *sw[r];
        // attn_qkv: [Q_r (qh) | K (head_dim) | V (head_dim)] x E (MXFP8)
        void* pqkv = dense_buf((uint64_t) (qh + kv_rows) * row_b, r);
        if (!pqkv) {
            err = "out of device memory loading " + b + "attn_qkv";
            return false;
        }
        core::LoadItem itq;
        itq.file = file;
        itq.off = tqkv->offset + (uint64_t) (r * qh) * row_b;
        itq.bytes = (uint64_t) qh * row_b;
        itq.dev = pqkv;
        itq.device = tp_dev_[r];
        reads.add(itq);
        core::LoadItem itkv;
        itkv.file = file;
        itkv.off = tqkv->offset + (uint64_t) qd * row_b;
        itkv.bytes = (uint64_t) kv_rows * row_b;
        itkv.dev = static_cast<uint8_t*>(pqkv) + itq.bytes;
        itkv.device = tp_dev_[r];
        reads.add(itkv);
        w.qkv = {static_cast<const uint8_t*>(pqkv), qh + kv_rows, E};
        if (r == 0) weight_bytes_ += (uint64_t) (qh + kv_rows) * row_b;

        if (!mx8_row_slice_on(r, b + "idx_q", iq_full, r * iqh, iqh, E, reads, file, w.idx_q, err)) return false;

        void* pkw = dense_buf(tkw->bytes, r);
        if (!pkw) {
            err = "out of device memory loading " + b + "idx_kw";
            return false;
        }
        core::LoadItem ikw;
        ikw.file = file;
        ikw.off = tkw->offset;
        ikw.bytes = tkw->bytes;
        ikw.dev = pkw;
        ikw.device = tp_dev_[r];
        reads.add(ikw);
        w.idx_kw = {static_cast<const uint16_t*>(pkw), kw_rows, E};
        if (r == 0) weight_bytes_ += tkw->bytes;

        if (!(w.q_norm = small_on(r, b + "idx_q_norm", (uint64_t) E, reads, file, err)) ||
            !(w.q_norm_b = small_on(r, b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) ||
            !(w.k_norm = small_on(r, b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) ||
            !(w.k_norm_b = small_on(r, b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err)))
            return false;
    }
    if (!mx8_col_shard_n(b + "attn_out", E, qd, out_m, shards, err)) return false;
    for (int r = 0; r < N; ++r) sw[r]->out = out_m[r];
    return true;
}

bool Mistral5Model::sdsa_tp_n(const std::string& b, core::LoadPlan& reads, int file, BlockWeights* bw[TpAllReduce::kMaxRanks],
                              std::vector<ColShard>& shards, std::string& err) {
    SdsaWeights* sw[TpAllReduce::kMaxRanks] = {};
    for (int r = 0; r < tp_size_; ++r) sw[r] = &bw[r]->sdsa;
    return sdsa_tp_w(b, reads, file, sw, shards, err);
}

bool Mistral5Model::moe_tp_w(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights* mw[TpAllReduce::kMaxRanks],
                             std::vector<ColShard>& shards, std::string& err) {
    const Geometry& g = pack_.geo;
    const int N = tp_size_;
    const int64_t E = g.n_embd, LT = g.n_latent;
    for (int r = 0; r < N; ++r) mw[r]->layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    if (sf <= 0 || sf % (128 * N) != 0) {
        err = b + "shexp_up shape invalid for TP=" + std::to_string(N);
        return false;
    }
    MoeWeights& w0 = *mw[0];
    if (!(w0.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) ||
        !(w0.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) ||
        !(w0.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) ||
        !bf16(b + "moe_router", g.n_expert, E, reads, file, w0.router, err) ||
        !bf16(b + "moe_lat_down", LT, E, reads, file, w0.lat_down, err))
        return false;
    if (tp_lat_up_sharded_) {
        Bf16 lat_m[TpAllReduce::kMaxRanks];
        if (!bf16_col_shard_n(b + "moe_lat_up", E, LT, lat_m, shards, err)) return false;
        for (int r = 0; r < N; ++r) mw[r]->lat_up = lat_m[r];
    } else {
        if (!bf16(b + "moe_lat_up", E, LT, reads, file, w0.lat_up, err)) return false;
    }
    const int64_t sf_h = sf / N;
    Mx8 dn_m[TpAllReduce::kMaxRanks];
    for (int r = 0; r < N; ++r) {
        if (!mx8_row_slice_on(r, b + "shexp_up", sf, r * sf_h, sf_h, E, reads, file, mw[r]->sh_up, err)) return false;
    }
    if (!mx8_col_shard_n(b + "shexp_down", E, sf, dn_m, shards, err)) return false;
    for (int r = 0; r < N; ++r) mw[r]->sh_down = dn_m[r];
    return true;
}

bool Mistral5Model::moe_tp_n(const std::string& b, int layer, core::LoadPlan& reads, int file,
                             BlockWeights* bw[TpAllReduce::kMaxRanks], std::vector<ColShard>& shards, std::string& err) {
    MoeWeights* mw[TpAllReduce::kMaxRanks] = {};
    for (int r = 0; r < tp_size_; ++r) mw[r] = &bw[r]->moe;
    return moe_tp_w(b, layer, reads, file, mw, shards, err);
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(t->bytes, 0);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes, 0);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes, 0);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    if (!req.adapters.empty()) {   // read before any weight moves
        if (req.gpus.mode == program::GpuMode::Tensor) return {model::Status::Error, core::refuse_settings(kNoAdapters)};
        if (!bank_.read(adapter_places(pack_.geo), req.adapters, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
    }
    flags_ = req;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (pack_.geo.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) pack_.geo.n_moe);
    cudaGetDevice(&device_);
    kv_ = req.kv == "nvfp4" ? KvFmt::Nvfp4 : req.kv == "fp8k4v" ? KvFmt::Fp8K4V : req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    local_geo_ = g;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    const bool tensor = req.gpus.cards.size() > 1 && req.gpus.mode == program::GpuMode::Tensor;
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer && !tensor)
        return fail("a second card runs in --gpu-mode peer or --gpu-mode tensor");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    if (tensor) return plan_tp2(req, reads, file);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    // Configure Phase 1/2 Tensor Parallelism (MISTRAL5_TP=2|4).
    tp_size_ = 1;
    tp_dev_[0] = device_;
    tp_head_sharded_ = false;
    tp_sdsa_sharded_ = false;
    if (const char* tpenv = std::getenv("MISTRAL5_TP")) {
        const int tp_req = std::atoi(tpenv);
        if (tp_req == 2 || tp_req == 4) {
            if (req.gpus.cards.size() < (size_t) tp_req)
                return fail("MISTRAL5_TP=" + std::to_string(tp_req) + " requires at least " + std::to_string(tp_req) + " GPUs");
            for (int r = 0; r < tp_req; ++r) {
                if (req.gpus.cards[(size_t) r].info.cc_major < 12)
                    return fail("MISTRAL5_TP=" + std::to_string(tp_req) + " requires SM120+ GPUs");
                tp_dev_[r] = req.gpus.cards[(size_t) r].device;
            }
            if (g.gdp.heads % tp_req != 0 || g.gdp.out_cols() % (128 * tp_req) != 0 ||
                g.n_ff % (128 * tp_req) != 0 || g.n_vocab % (16 * tp_req) != 0)
                return fail("model dimensions not divisible for MISTRAL5_TP=" + std::to_string(tp_req));
            tp_ar_ = std::make_unique<TpAllReduce>();
            if (!tp_ar_->init(tp_dev_, tp_req, err)) return fail(err);
            tp_size_ = tp_req;
            const char* skv = std::getenv("MISTRAL5_TP_SPLIT_KV");
            const bool want_skv = !skv || std::atoi(skv) != 0;
            tp_sdsa_sharded_ = want_skv && (g.n_head % tp_req == 0) && (g.idx_heads % tp_req == 0) &&
                               (((int64_t) g.n_head * g.head_dim) % (128 * tp_req) == 0);
            const char* tlu_env = std::getenv("MISTRAL5_TP_SHARD_LAT_UP");
            tp_lat_up_sharded_ = (g.n_latent % (16 * tp_req) == 0) && !(tlu_env && std::strcmp(tlu_env, "0") == 0);
            std::string dev_list;
            for (int r = 0; r < tp_size_; ++r) dev_list += (r ? "," : "") + std::to_string(tp_dev_[r]);
            basalt::log::info("basalt mistral5",
                              "TP=%d enabled across GPUs [%s] (32 GDP + 4 Dense MLP + 28 Shared Experts%s + Vocab-Parallel LM Head%s; "
                              "%s on rank 0)",
                              tp_size_, dev_list.c_str(),
                              tp_lat_up_sharded_ ? " + Sharded lat_up" : "",
                              tp_sdsa_sharded_ ? " + 8 SDSA Split-KV" : "",
                              tp_sdsa_sharded_ ? "MTP" : "8 SDSA + MTP");
        }
    }

    const bool want_mtp = g.mtp_layers > 0 && req.spec >= 2;
    tp_head_sharded_ = (tp_size_ > 1) && (!want_mtp || draft_vocab_file() != "none");
    const char* tpm_env = std::getenv("MISTRAL5_TP_MTP");
    tp_mtp_sharded_ = want_mtp && tp_size_ > 1 && tp_sdsa_sharded_ && !(tpm_env && std::strcmp(tpm_env, "0") == 0);
    tp_dhead_sharded_ = false;
    // Pack dense weights into one 256-byte-aligned arena per rank to avoid per-tensor 2 MiB CUDA allocation rounding.
    {
        auto align256 = [](uint64_t b) { return (b + 255) & ~uint64_t(255); };
        for (int r = 0; r < TpAllReduce::kMaxRanks; ++r) {
            dense_arena_[r] = nullptr;
            dense_arena_bytes_[r] = 0;
            dense_at_[r] = 0;
        }
        if (tp_size_ == 1) {
            std::string missing;
            dense_arena_bytes_[0] = dense_weight_bytes(pack_, want_mtp, missing);
            if (!missing.empty()) return fail(missing + " is missing");
        } else {
            const int N = tp_size_;
            const int64_t LT = g.n_latent;
            const int64_t qd = (int64_t) g.n_head * g.head_dim;
            const int64_t iq_full = (int64_t) g.idx_heads * g.idx_dim;
            const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
            const GdpShape& gsa = g.gdp;
            auto add_r = [&](int r, uint64_t b) { dense_arena_bytes_[r] += align256(b); };
            auto add_all = [&](uint64_t b) {
                for (int r = 0; r < N; ++r) add_r(r, b);
            };
            auto add_ports_all = [&]() {
                for (int k = 0; k < 3; ++k) add_all((uint64_t) kStreams * 4);
            };
            auto add_sdsa_full_r0 = [&]() {
                add_r(0, mx8_bytes(qd + 2 * g.head_dim, E));
                add_r(0, mx8_bytes(E, qd));
                add_r(0, mx8_bytes(iq_full, E));
                add_r(0, (uint64_t) kw_rows * (uint64_t) E * 2);
                add_r(0, (uint64_t) E * 4);
                add_r(0, (uint64_t) E * 4);
                add_r(0, (uint64_t) g.idx_dim * 4);
                add_r(0, (uint64_t) g.idx_dim * 4);
            };
            auto add_sdsa_tp = [&]() {
                const uint64_t row_b = mx8_bytes(1, E);
                add_all((uint64_t) (qd / N + 2 * g.head_dim) * row_b);
                add_all((uint64_t) (iq_full / N) * row_b);
                add_all((uint64_t) kw_rows * (uint64_t) E * 2);
                add_all((uint64_t) E * 4);
                add_all((uint64_t) E * 4);
                add_all((uint64_t) g.idx_dim * 4);
                add_all((uint64_t) g.idx_dim * 4);
                add_all(mx8_bytes(E, qd / N));
            };
            auto add_moe_tp = [&](const std::string& pfx) -> bool {
                const TensorRef* up = pack_.find(pfx + "shexp_up");
                const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
                if (sf <= 0 || sf % (128 * N) != 0) return false;
                add_r(0, (uint64_t) E * 4);
                add_r(0, (uint64_t) g.n_expert * 4);
                add_r(0, (uint64_t) LT * 4);
                add_r(0, (uint64_t) g.n_expert * (uint64_t) E * 2);
                add_r(0, (uint64_t) LT * (uint64_t) E * 2);
                if (tp_lat_up_sharded_) add_all((uint64_t) E * (uint64_t) (LT / N) * 2);
                else add_r(0, (uint64_t) E * (uint64_t) LT * 2);
                add_all(mx8_bytes(sf / N, E));
                add_all(mx8_bytes(E, sf / N));
                return true;
            };
            auto add_moe_full_r0 = [&](const std::string& pfx) -> bool {
                const TensorRef* up = pack_.find(pfx + "shexp_up");
                const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
                if (sf <= 0) return false;
                add_r(0, (uint64_t) E * 4);
                add_r(0, (uint64_t) g.n_expert * 4);
                add_r(0, (uint64_t) LT * 4);
                add_r(0, (uint64_t) g.n_expert * (uint64_t) E * 2);
                add_r(0, (uint64_t) LT * (uint64_t) E * 2);
                add_r(0, (uint64_t) E * (uint64_t) LT * 2);
                add_r(0, mx8_bytes(sf, E));
                add_r(0, mx8_bytes(E, sf));
                return true;
            };
            if (tp_head_sharded_) add_all(mx8_bytes(V / N, E));
            else add_r(0, mx8_bytes(V, E));
            add_all((uint64_t) E * 4);
            add_all((uint64_t) kStreams * 4);
            for (const Block& blk : g.blocks) {
                const std::string pfx = "blk." + std::to_string(blk.layer) + ".";
                if (blk.kind == Kind::Mlp) {
                    add_all((uint64_t) E * 4);
                    add_ports_all();
                    add_all(mx8_bytes(g.n_ff / N, E));
                    add_all(mx8_bytes(E, g.n_ff / N));
                    continue;
                }
                add_all((uint64_t) E * 4);
                add_ports_all();
                if (blk.kind == Kind::Gdp) {
                    const uint64_t row_b = mx8_bytes(1, E);
                    add_all((uint64_t) ((gsa.conv_cols() + gsa.out_cols()) / N) * row_b);
                    add_all((uint64_t) (gsa.heads / N) * (1 + gsa.n) * (uint64_t) E * 2);
                    add_all((uint64_t) (gsa.conv_cols() / N) * (uint64_t) gsa.conv * 4);
                    add_all((uint64_t) (gsa.heads / N) * 4);
                    add_all((uint64_t) (gsa.heads / N) * 4);
                    add_all((uint64_t) (gsa.out_cols() / N) * 4);
                    add_all(mx8_bytes(E, gsa.out_cols() / N));
                } else {
                    if (tp_sdsa_sharded_) add_sdsa_tp();
                    else add_sdsa_full_r0();
                }
                if (blk.moe >= 0) {
                    add_all((uint64_t) E * 4);
                    add_ports_all();
                    add_r(0, (uint64_t) kStreams * 4);
                    if (!add_moe_tp(pfx)) return fail(pfx + "shexp_up shape invalid for TP=" + std::to_string(N));
                }
            }
            if (want_mtp) {
                if (tp_mtp_sharded_) {
                    for (int k = 0; k < 5; ++k) add_all((uint64_t) E * 4);
                    add_all(mx8_bytes(E, 2 * E));
                    add_sdsa_tp();
                    if (!add_moe_tp("mtp.")) return fail("mtp.shexp_up shape invalid for TP=" + std::to_string(N));
                } else {
                    for (int k = 0; k < 5; ++k) add_r(0, (uint64_t) E * 4);
                    add_r(0, mx8_bytes(E, 2 * E));
                    add_sdsa_full_r0();
                    if (!add_moe_full_r0("mtp.")) return fail("mtp.shexp_up is missing");
                }
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            dense_arena_[r] = static_cast<uint8_t*>(device_buf_on(r, dense_arena_bytes_[r]));
            if (!dense_arena_[r]) return fail("out of device memory for dense weight arena on rank " + std::to_string(r));
            dense_at_[r] = 0;
        }
    }
    if (tp_head_sharded_) {
        const int64_t vh = V / tp_size_;
        for (int r = 0; r < tp_size_; ++r) {
            if (!mx8_row_slice_on(r, "output", V, r * vh, vh, E, reads, file, tp_head_[r], err)) return fail(err);
        }
        head_[0] = tp_head_[0];
    } else {
        if (!mx8("output", V, E, reads, file, head_[0], err)) return fail(err);
        tp_head_[0] = head_[0];
    }
    if (!(output_norm_[0] = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_[0] = small("readout", kStreams, reads, file, err)))
        return fail(err);
    tp_output_norm_[0] = output_norm_[0];
    tp_readout_[0] = readout_[0];
    for (int r = 1; r < tp_size_; ++r) {
        if (!(tp_output_norm_[r] = small_on(r, "output_norm", (uint64_t) E, reads, file, err)) ||
            !(tp_readout_[r] = small_on(r, "readout", kStreams, reads, file, err)))
            return fail(err);
    }

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_[0].assign(g.blocks.size(), BlockWeights{});
    if (tp_size_ > 1) {
        for (int r = 1; r < tp_size_; ++r) tp_blocks_[r].assign(g.blocks.size(), BlockWeights{});
        std::vector<ColShard> col_shards;
        for (size_t i = 0; i < g.blocks.size(); ++i) {
            BlockWeights* bw[TpAllReduce::kMaxRanks] = {};
            bw[0] = &blocks_[0][i];
            for (int r = 1; r < tp_size_; ++r) bw[r] = &tp_blocks_[r][i];
            for (int r = 0; r < tp_size_; ++r) bw[r]->b = g.blocks[i];
            const std::string b = "blk." + std::to_string(bw[0]->b.layer) + ".";
            if (bw[0]->b.kind == Kind::Mlp) {
                const int64_t ffh = g.n_ff / tp_size_;
                Mx8 dn_m[TpAllReduce::kMaxRanks];
                for (int r = 0; r < tp_size_; ++r) {
                    if (!(bw[r]->ffn_norm = small_on(r, b + "ffn_norm", (uint64_t) E, reads, file, err)) ||
                        !ports_on(r, b, "ffn", reads, file, bw[r]->ffn, err) ||
                        !mx8_row_slice_on(r, b + "ffn_up", g.n_ff, r * ffh, ffh, E, reads, file, bw[r]->up, err))
                        return fail(err);
                }
                if (!mx8_col_shard_n(b + "ffn_down", E, g.n_ff, dn_m, col_shards, err)) return fail(err);
                for (int r = 0; r < tp_size_; ++r) bw[r]->down = dn_m[r];
                continue;
            }
            for (int r = 0; r < tp_size_; ++r) {
                if (!(bw[r]->attn_norm = small_on(r, b + "attn_norm", (uint64_t) E, reads, file, err)) ||
                    !ports_on(r, b, "attn", reads, file, bw[r]->attn, err))
                    return fail(err);
            }
            if (bw[0]->b.kind == Kind::Gdp) {
                const int st = n_gdp++;
                for (int r = 0; r < tp_size_; ++r) bw[r]->state = st;
                if (!gdp_tp_n(b, reads, file, bw, col_shards, err)) return fail(err);
            } else {
                const int st = n_sdsa++;
                for (int r = 0; r < tp_size_; ++r) bw[r]->state = st;
                if (tp_sdsa_sharded_) {
                    if (!sdsa_tp_n(b, reads, file, bw, col_shards, err)) return fail(err);
                } else {
                    if (!sdsa(b, reads, file, bw[0]->sdsa, err)) return fail(err);
                }
            }
            if (bw[0]->b.moe >= 0) {
                for (int r = 0; r < tp_size_; ++r) {
                    if (!(bw[r]->ffn_norm = small_on(r, b + "ffn_norm", (uint64_t) E, reads, file, err)) ||
                        !ports_on(r, b, "ffn", reads, file, bw[r]->ffn, err))
                        return fail(err);
                }
                if (!(bw[0]->moe.read = small(b + "moe_read", kStreams, reads, file, err)) ||
                    !moe_tp_n(b, bw[0]->b.moe, reads, file, bw, col_shards, err))
                    return fail(err);
            }
        }
        const int fd = fd_;
        const int N = tp_size_;
        int devs[TpAllReduce::kMaxRanks] = {};
        for (int r = 0; r < N; ++r) devs[r] = tp_dev_[r];
        reads.after_reads([fd, N, devs, shards = std::move(col_shards)](std::string& e) -> bool {
            std::vector<uint8_t> buf;
            int prev = 0;
            cudaGetDevice(&prev);
            for (const ColShard& cs : shards) {
                const uint64_t full_row_b = cs.is_bf16 ? (uint64_t) cs.full_K * 2 : mx8_bytes(1, cs.full_K);
                const uint64_t part_row_b = cs.is_bf16 ? (uint64_t) (cs.full_K / N) * 2 : mx8_bytes(1, cs.full_K / N);
                const uint64_t total_b = (uint64_t) cs.rows * full_row_b;
                if (buf.size() < total_b) buf.resize(total_b);
                uint64_t got = 0;
                while (got < total_b) {
                    const int64_t n = platform::pread(fd, buf.data() + got, (size_t) (total_b - got), cs.off + got);
                    if (n <= 0) {
                        cudaSetDevice(prev);
                        e = "mistral5 TP=" + std::to_string(N) + ": failed reading column-sharded tensor";
                        return false;
                    }
                    got += (uint64_t) n;
                }
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(devs[r]);
                    const cudaError_t ce = cudaMemcpy2D(cs.dst[r], part_row_b, buf.data() + (size_t) r * part_row_b,
                                                        full_row_b, part_row_b, (size_t) cs.rows, cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) {
                        cudaSetDevice(prev);
                        e = std::string("mistral5 TP shard copy failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            }
            cudaSetDevice(prev);
            return true;
        });
    } else {
        for (size_t i = 0; i < g.blocks.size(); ++i) {
            BlockWeights& w = blocks_[0][i];
            w.b = g.blocks[i];
            const std::string b = "blk." + std::to_string(w.b.layer) + ".";
            auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
            if (w.b.kind == Kind::Mlp) {
                if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                    !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                    return fail(err);
                continue;
            }
            if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
            if (w.b.kind == Kind::Gdp) {
                w.state = n_gdp++;
                GdpWeights& d = w.gdp;
                const int64_t in_rows = gs.conv_cols() + gs.out_cols();
                if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                    !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                    !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                    !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                    return fail(err);
            } else {
                w.state = n_sdsa++;
                if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
            }
            if (w.b.moe >= 0) {
                if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                    !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                    return fail(err);
            }
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (want_mtp) {
        const std::string b = "mtp.";
        if (tp_mtp_sharded_) {
            MtpWeights* mw_arr[TpAllReduce::kMaxRanks] = {};
            SdsaWeights* sw_arr[TpAllReduce::kMaxRanks] = {};
            MoeWeights* mo_arr[TpAllReduce::kMaxRanks] = {};
            for (int r = 0; r < tp_size_; ++r) {
                mw_arr[r] = (r == 0) ? &mtp_w_[0] : &tp_mtp_w_[r];
                sw_arr[r] = &mw_arr[r]->sdsa;
                mo_arr[r] = &mw_arr[r]->moe;
            }
            std::vector<ColShard> mtp_col_shards;
            for (int r = 0; r < tp_size_; ++r) {
                MtpWeights& mr = *mw_arr[r];
                if (!(mr.enorm = small_on(r, b + "enorm", (uint64_t) E, reads, file, err)) ||
                    !(mr.hnorm = small_on(r, b + "hnorm", (uint64_t) E, reads, file, err)) ||
                    !(mr.norm = small_on(r, b + "norm", (uint64_t) E, reads, file, err)) ||
                    !(mr.attn_norm = small_on(r, b + "attn_norm", (uint64_t) E, reads, file, err)) ||
                    !(mr.ffn_norm = small_on(r, b + "ffn_norm", (uint64_t) E, reads, file, err)) ||
                    !mx8_row_slice_on(r, b + "eh_proj", E, 0, E, 2 * E, reads, file, mr.eh, err))
                    return fail(err);
            }
            if (!sdsa_tp_w(b, reads, file, sw_arr, mtp_col_shards, err) ||
                !moe_tp_w(b, g.n_moe, reads, file, mo_arr, mtp_col_shards, err))
                return fail(err);
            const int fd = fd_;
            const int N = tp_size_;
            int devs[TpAllReduce::kMaxRanks] = {};
            for (int r = 0; r < N; ++r) devs[r] = tp_dev_[r];
            reads.after_reads([fd, N, devs, shards = std::move(mtp_col_shards)](std::string& e) -> bool {
                std::vector<uint8_t> buf;
                int prev = 0;
                cudaGetDevice(&prev);
                for (const ColShard& cs : shards) {
                    const uint64_t full_row_b = cs.is_bf16 ? (uint64_t) cs.full_K * 2 : mx8_bytes(1, cs.full_K);
                    const uint64_t part_row_b = cs.is_bf16 ? (uint64_t) (cs.full_K / N) * 2 : mx8_bytes(1, cs.full_K / N);
                    const uint64_t total_b = (uint64_t) cs.rows * full_row_b;
                    if (buf.size() < total_b) buf.resize(total_b);
                    uint64_t got = 0;
                    while (got < total_b) {
                        const int64_t n = platform::pread(fd, buf.data() + got, (size_t) (total_b - got), cs.off + got);
                        if (n <= 0) {
                            cudaSetDevice(prev);
                            e = "mistral5 TP=" + std::to_string(N) + ": failed reading column-sharded MTP tensor";
                            return false;
                        }
                        got += (uint64_t) n;
                    }
                    for (int r = 0; r < N; ++r) {
                        cudaSetDevice(devs[r]);
                        const cudaError_t ce = cudaMemcpy2D(cs.dst[r], part_row_b, buf.data() + (size_t) r * part_row_b,
                                                            full_row_b, part_row_b, (size_t) cs.rows, cudaMemcpyHostToDevice);
                        if (ce != cudaSuccess) {
                            cudaSetDevice(prev);
                            e = std::string("mistral5 TP MTP shard copy failed: ") + cudaGetErrorString(ce);
                            return false;
                        }
                    }
                }
                cudaSetDevice(prev);
                return true;
            });
            basalt::log::info("basalt mistral5",
                              "TP=%d Split-KV MTP enabled (sharded SDSA + Shared Expert + Split-KV MTP cache; replicated eh_proj)",
                              tp_size_);
        } else {
            MtpWeights& m = mtp_w_[0];
            auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
            if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
                !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
                !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
                !moe(b, g.n_moe, reads, file, m.moe, err))
                return fail(err);
        }
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
    }
    for (int r = 0; r < tp_size_; ++r) {
        if (dense_at_[r] != dense_arena_bytes_[r]) {
            return fail("dense weight arena size mismatch on rank " + std::to_string(r) + ": used " +
                        std::to_string(dense_at_[r]) + " of " + std::to_string(dense_arena_bytes_[r]));
        }
    }
    if (tp_size_ > 1) {
        std::string peers;
        for (int r = 1; r < tp_size_; ++r) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%s%.1f", r == 1 ? "" : "/", (double) dense_arena_bytes_[r] / 1048576.0);
            peers += buf;
        }
        basalt::log::info("basalt mistral5", "dense weight arena: rank 0 %.1f MiB, peers %s MiB (exact, 256B-aligned)",
                          (double) dense_arena_bytes_[0] / 1048576.0, peers.c_str());
    } else {
        basalt::log::info("basalt mistral5", "dense weight arena: %.1f MiB (exact, 256B-aligned)",
                          (double) dense_arena_bytes_[0] / 1048576.0);
    }
    if (want_mtp) {
        if (!draft_vocab(err)) return fail(err);
        if (!dmap_[0] && tp_mtp_sharded_ && tp_head_sharded_) tp_dhead_sharded_ = true;
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = dmap_[0] ? dhead_[0].rows : V;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_[0] = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
            return fail("the draft head's 2-bit copy: " + std::to_string(basalt::kernels::mx_screen_bytes((int) E, dv) >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "draft head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) dv,
                          (double) basalt::kernels::mx_screen_bytes((int) E, dv) / (1 << 20));
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights: resident on a non-TP peer GPU (e.g. RTX 3090) when available,
    // else staged in page-locked RAM and streamed layer-by-layer onto the main GPU.
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        int vision_dev = -1;
        if (const char* env = std::getenv("MISTRAL5_VISION_DEVICE")) {
            if (std::strcmp(env, "ram") == 0 || std::strcmp(env, "-1") == 0) {
                vision_dev = -1;
            } else if (std::strcmp(env, "auto") == 0) {
                if (tp_size_ > 1 && req.gpus.cards.size() > (size_t) tp_size_)
                    vision_dev = req.gpus.cards[(size_t) tp_size_].device;
            } else {
                const int d = std::atoi(env);
                int dev_cnt = 0;
                if (d >= 0 && cudaGetDeviceCount(&dev_cnt) == cudaSuccess && d < dev_cnt) vision_dev = d;
                else (void) cudaGetLastError();
            }
        } else if (tp_size_ > 1 && req.gpus.cards.size() > (size_t) tp_size_) {
            vision_dev = req.gpus.cards[(size_t) tp_size_].device;
        }
        if (!vis_.stage(pack_, fd_, err, vision_dev, platform::ram_reserve())) return fail("vision: " + err);
        if (vis_.resident()) {
            basalt::log::info("basalt mistral5",
                              "image encoder: %.2f GiB resident on GPU %d (BF16), workspace %.2f GiB while encoding",
                              (double) vis_.weights_bytes() / (double) kGiB, vis_.device(),
                              (double) vis_.region_bytes() / (double) kGiB);
        } else {
            basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                              "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB);
        }
    }

    if (adapters() != nullptr && (!bank_.upload(err) || !bank_.holds(0, (int64_t) g.blocks.size(), true, err))) return fail(err);

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    if (req.kv_floor != 0) return fail("--kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor");
    // the KV pool: one conversation of the whole context's cells and every slot's own state (a few allocation granules
    // each beside). The start's placement leaves room for one slot's (continuous.md): the others' map as they run, out of
    // the expert tier's slots when the card is short (Session::ensure), unless the tier is frozen and cannot give any up:
    // then every slot's state is left free at the start.
    const Sizing sz = size_start(g, kv_, mtp_, drafts_, want, req, pack_.experts, free_b);
    slots_ = sz.slots;
    batch_rows_ = sz.batch_rows;
    verify_rows_ = sz.verify_rows;
    const uint64_t local_ctx = tp_sdsa_sharded_ ? (uint64_t) ((want + tp_size_ - 1) / tp_size_) : (uint64_t) want;
    kv_mult_ = 1.0;
    if (tp_sdsa_sharded_ && slots_ > 1) {
        kv_mult_ = 3.0;   // fits ~1.23M concurrent tokens (3x400k) in VRAM across 4x16GB
        if (const char* env = std::getenv("MISTRAL5_TP_KV_POOL_MULT")) {
            const double v = std::atof(env);
            if (v >= 1.0) kv_mult_ = v;
        }
        kv_mult_ = std::clamp(kv_mult_, 1.0, (double) slots_);
    }
    uint64_t need = sz.need;
    uint64_t cells = sz.cells;
    uint64_t pool_cells = sz.cells;
    if (tp_sdsa_sharded_) {
        const uint64_t tp_cell_b = sdsa_cell_bytes(g, kv_) + (tp_mtp_sharded_ ? mtp_cell_bytes(g, kv_) : 0);
        const uint64_t base_r0_cells = tp_cell_b * local_ctx + ((mtp_ && !tp_mtp_sharded_) ? mtp_cell_bytes(g, kv_) * (uint64_t) want : 0);
        cells = base_r0_cells + (uint64_t) slots_ * (4ull << 20);
        pool_cells = (uint64_t) ((double) base_r0_cells * kv_mult_) + (uint64_t) slots_ * (4ull << 20);
        kv_pool_[0].pool.set_budget(pool_cells + (uint64_t) slots_ * slot_bytes(g, mtp_, verify_rows_, tp_size_));
        const uint64_t peer_cells = (uint64_t) ((double) (tp_cell_b * local_ctx) * kv_mult_) + (uint64_t) slots_ * (4ull << 20);
        for (int r = 1; r < tp_size_; ++r) tp_kv_pool_[r].pool.set_budget(peer_cells);
        basalt::log::info("basalt mistral5",
                          "Split-KV: %d ranks, local_ctx=%llu, kv_mult=%.2fx, peer KV pool=%.0f MiB each (rank 0 cells=%.0f MiB%s)",
                          tp_size_, (unsigned long long) local_ctx, kv_mult_, (double) peer_cells / 1048576.0,
                          (double) pool_cells / 1048576.0, tp_mtp_sharded_ ? ", incl. MTP" : "");
        need = cells + core::policy::slot_state_room(slot_bytes(g, mtp_, verify_rows_, tp_size_), slots_, req.diag_tier_frozen) +
               batch_bytes(g, batch_rows_, verify_rows_, want) + kModuleRoom;
    } else {
        kv_pool_[0].pool.set_budget(sz.pool);
    }
    reserve_mib_ = reserve.mib;
    basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f, a slot's state %.0f), shared scratch %.0f MiB",
                      slots_, slots_ > 1 ? "s" : "", (double) kv_pool_[0].pool.budget() / 1048576.0, (double) pool_cells / 1048576.0,
                      (double) slot_bytes(g, mtp_, verify_rows_, tp_size_) / 1048576.0, (double) batch_bytes(g, batch_rows_, verify_rows_, want) / 1048576.0);
    if (need + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) +
                                                            " MiB available; lower --max-context or use --kv int8")};
    ctx_ = want;
    // the verify head's 2-bit copy (mx_vhead), before the tier takes the card (single-card only; TP computes exact head)
    if (tp_size_ == 1 && vhead_bytes(g, pack_.experts, sz, req.expert_cache, free_b, (uint64_t) reserve.mib * kMiB) > 0) {
        const size_t pb = basalt::kernels::mx_vproxy_bytes((int) E, V);
        vproxy_[0] = static_cast<uint8_t*>(device_buf(pb));
        vhead_scr_ = vproxy_[0] ? device_buf(basalt::kernels::mx_vhead_scratch_bytes()) : nullptr;
        if (!vhead_scr_) return fail("the verify head's 2-bit copy: " + std::to_string(pb >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "verify head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) V, (double) pb / (double) kMiB);
    }
    if (!open_tier(req, sz, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Nvfp4 ? "nvfp4" : kv_ == KvFmt::Fp8K4V ? "fp8k4v" : kv_ == KvFmt::Fp8 ? "fp8" : "int8",
                      mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

bool Mistral5Model::tp_keep_homes() const {
    if (tp_size_ <= 1) return false;
    const char* env = std::getenv("MISTRAL5_TP_KEEP_HOMES");
    return !(env && std::strcmp(env, "0") == 0);
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const uint64_t slot = sizing.slot;
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.lead_quantizer = true;   // the decode experts' activations: bk::native_quantize_q8_1 (session_forward.cpp)
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.keep_homes = req.mmap_experts;
    if (req.mmap_experts) {
        s.diag_tier_ram = 0;   // keep VRAM homes pinned, back all off-card experts directly from MappedFile (0 pinned RAM)
        basalt::log::info("basalt mistral5", "mmap-experts: VRAM homes pinned, off-card experts backed by mmap (0 pinned RAM)");
    }
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    s.peer_split = req.gpus.cards.size() > 2;   // with several second cards, each holds a share of every layer
    // Prompt passes stage every off-card expert. Leave room on peers for in-place peer prefill buffers (SM120+/SM86)
    // or RAM source mapping.
    if (req.gpus.cards.size() == 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
        req.peer_reserve_mib == model::flag_default::peer_reserve_mib && !req.resident_budget && s.diag_tier_ram < 0) {
        const uint64_t unit = slot * layers;
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes = core::host_vmm_peer_reserve(req.gpus.cards[1].device, req.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    } else if (tp_size_ > 1) {
        int tp_peer_extra_mib = 180 + 50 * slots_;
        if (tp_sdsa_sharded_) {
            const uint64_t local_ctx = (uint64_t) ((ctx_ + tp_size_ - 1) / tp_size_);
            const uint64_t tp_cell_b = sdsa_cell_bytes(g, kv_) + (tp_mtp_sharded_ ? mtp_cell_bytes(g, kv_) : 0);
            const uint64_t peer_cells = (uint64_t) ((double) (tp_cell_b * local_ctx) * kv_mult_) +
                                        (uint64_t) slots_ * (4ull << 20);
            tp_peer_extra_mib = 40 * slots_ + 80 + (tp_mtp_sharded_ ? 64 : 0) + (int) (peer_cells >> 20);
        }
        if (s.peer_reserves_mib.size() < req.gpus.cards.size() - 1)
            s.peer_reserves_mib.resize(req.gpus.cards.size() - 1, std::max(req.peer_reserve_mib, 0));
        for (int r = 1; r < tp_size_; ++r) {
            const size_t c = (size_t) (r - 1);
            s.peer_reserves_mib[c] += tp_peer_extra_mib;
        }
        for (size_t c = (size_t) (tp_size_ - 1); c < s.peer_reserves_mib.size(); ++c) {
            s.peer_reserves_mib[c] += 512;
        }
        s.peer_prefill_reserve_bytes = 640ull << 20;
        if (vis_.resident() && vis_.device() != device_) {
            const int min_vis_mib = (int) ((vis_.region_bytes() + (128ull << 20) + kMiB - 1) / kMiB);
            const int prefill_mib = (int) (s.peer_prefill_reserve_bytes >> 20);
            for (size_t c = 0; c + 1 < req.gpus.cards.size() && c < s.peer_reserves_mib.size(); ++c) {
                if (req.gpus.cards[c + 1].device == vis_.device() && s.peer_reserves_mib[c] + prefill_mib < min_vis_mib) {
                    s.peer_reserves_mib[c] = min_vis_mib - prefill_mib;
                }
            }
        }
        basalt::log::info(s.area.c_str(),
                          "TP=%d%s: adding %d MiB scratch/GDP/KV reserve + %llu MiB prefill headroom per TP peer card",
                          tp_size_, tp_sdsa_sharded_ ? " Split-KV" : "", tp_peer_extra_mib,
                          (unsigned long long) (s.peer_prefill_reserve_bytes >> 20));
    } else if (req.gpus.cards.size() > 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
               req.peer_reserve_mib == model::flag_default::peer_reserve_mib) {
        bool has_sm120_peer = false;
        for (size_t c = 1; c < req.gpus.cards.size(); ++c) {
            if (req.gpus.cards[c].info.cc_major >= 12) has_sm120_peer = true;
        }
        if (has_sm120_peer) {
            s.peer_prefill_reserve_bytes = 512ull << 20;
            basalt::log::info(s.area.c_str(), "peer headroom for in-place peer prefill: 512.0 MiB extra per peer");
        }
    }
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lead_copies = true;
    if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)   // the drafter's block last
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
    if (g.mtp_layers > 0 && layers == g.n_moe) {   // no drafter: the profile still ranks the drafter's layer too, which the tier drops
        s.profile_layers = g.n_moe + 1;
        s.profile_layer_lo = 0;
    }
    const bool mmq_ep_ready =
#ifdef BASALT_PEER_AMPERE
        prefill::mmq::built() && prefill::mmq::fits(39, g.n_ff_exp) && prefill::mmq::fits(39, g.n_latent) &&
        prefill::mmq::read_past_bytes(39, g.n_latent) == 0 && prefill::mmq::read_past_bytes(39, g.n_ff_exp) == 0;
#else
        false;
#endif
    const auto peer_ep_capable = [&](const model::GpuCards::Card& card) {
        if (card.info.cc_major >= 12) return true;
        return mmq_ep_ready && card.info.cc_major == 8 && (card.info.cc_minor == 6 || card.info.cc_minor == 0);
    };
    const bool keep_homes = tp_keep_homes();
    bool all_sm120_peers = req.gpus.cards.size() > 1;
    bool any_sm120_peer = false;
    for (size_t c = 1; c < req.gpus.cards.size(); ++c) {
        if (peer_ep_capable(req.gpus.cards[c])) any_sm120_peer = true;
        else all_sm120_peers = false;
    }
    const char* ep_env = std::getenv("MISTRAL5_PEER_PREFILL");
    const bool peer_ep_enabled = !(ep_env && std::strcmp(ep_env, "0") == 0);
    tp_peer_ep_no_stage_ = keep_homes && any_sm120_peer && peer_ep_enabled;
    int non_sm120_experts = 0;
    if (tp_peer_ep_no_stage_ && !all_sm120_peers) {
        const uint64_t layer_slot = (uint64_t) layers * slot;
        for (size_t c = 1; c < req.gpus.cards.size(); ++c) {
            if (peer_ep_capable(req.gpus.cards[c])) continue;
            cudaSetDevice(req.gpus.cards[c].device);
            size_t pfree = 0, ptotal = 0;
            if (core::gpu_mem_info(&pfree, &ptotal) == cudaSuccess) {
                const uint64_t pres = (uint64_t) std::max(s.peer_reserve_for(c - 1), 0) * kMiB + s.peer_prefill_reserve_bytes;
                if (pfree > pres && layer_slot > 0)
                    non_sm120_experts += (int) std::min<uint64_t>((uint64_t) g.n_expert, (pfree - pres) / layer_slot);
            } else {
                (void) cudaGetLastError();
            }
        }
        cudaSetDevice(device_);
        non_sm120_experts = std::clamp(non_sm120_experts, 0, g.n_expert);
        basalt::log::info(s.area.c_str(),
                          "hybrid peers: reserving Rank 0 staging for up to %d non-SM120 peer experts/layer (%.0f MiB)",
                          non_sm120_experts, (double) (2ull * (uint64_t) non_sm120_experts * slot) / kMiB);
    }
    if (keep_homes) {
        s.keep_homes = true;
        s.peer_no_stage = tp_peer_ep_no_stage_;
    }
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
#ifdef BASALT_PEER_AMPERE
    s.sparse_down = true;
#else
    bool any_non_sm120 = false;
    for (const auto& card : req.gpus.cards)
        if (card.info.cc_major < 12) any_non_sm120 = true;
    s.sparse_down = !any_non_sm120;
#endif
    // The final layer is the drafter. Its weights keep the pack layout.
    if (tp_size_ <= 1 && slots_ == 1 && mtp_ && req.gpus.cards.size() <= 1 && g.n_moe == 28 && layers == g.n_moe + 1 &&
        g.n_expert == 512 && g.n_used == 10 && (req.expert_cache <= 0 || req.diag_tier_frozen))
        s.mxfp4_sector_layers = g.n_moe;
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    prompt_reserve_bytes_ = sizing.prompt_room;
    core::ExpertTier::Reserve res = tier_reserve(sizing);
    if (keep_homes) {
        const uint64_t prompt_chunk_room = PromptPath::reserve_bytes(g, ctx_, PromptPath::tp_max_chunk()) +
                                           (tp_peer_ep_no_stage_ ? (32ull << 20) : 0ull) +
                                           2ull * (uint64_t) non_sm120_experts * slot;
        const uint64_t vision_room = (vis_.staged() && vis_.device() == device_) ? vis_.region_bytes() + (64ull << 20) : 0ull;
        const uint64_t transient_room = std::max(prompt_chunk_room, vision_room);
        const uint64_t tp_cell_b = sdsa_cell_bytes(g, kv_) + (tp_mtp_sharded_ ? mtp_cell_bytes(g, kv_) : 0);
        const uint64_t base_r0_cells = tp_sdsa_sharded_
                                           ? (tp_cell_b * (uint64_t) ((ctx_ + tp_size_ - 1) / tp_size_) +
                                              ((mtp_ && !tp_mtp_sharded_) ? mtp_cell_bytes(g, kv_) * (uint64_t) ctx_ : 0))
                                           : (cell_bytes(g, kv_, mtp_) * (uint64_t) ctx_);
        const uint64_t r0_pool_cells = (uint64_t) ((double) base_r0_cells * kv_mult_) + (uint64_t) slots_ * (4ull << 20);
        const uint64_t r0_kv_budget = r0_pool_cells + (uint64_t) slots_ * slot_bytes(g, mtp_, verify_rows_, tp_size_);
        const uint64_t all_slots_need = r0_kv_budget + batch_bytes(g, batch_rows_, verify_rows_, ctx_) + kModuleRoom;
        res.homes = all_slots_need + transient_room;
        res.beside_homes = res.homes - kModuleRoom;
        res.modules = kModuleRoom;
        basalt::log::info("basalt mistral5",
                          "TP=%d homes reserve: %.0f MiB (KV %.0f + scratch %.0f + modules %.0f + prompt/vision %.0f)",
                          tp_size_, (double) res.homes / kMiB, (double) r0_kv_budget / kMiB,
                          (double) batch_bytes(g, batch_rows_, verify_rows_, ctx_) / kMiB, (double) kModuleRoom / kMiB,
                          (double) transient_room / kMiB);
    }
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

bool Mistral5Model::pack_paired_downs(int rank, std::string& err) {
    if (slots_ > 1 || tp_size_ > 1) return true;   // batch windows can exceed 32 rows; keep paired layout for solo windows
    namespace mx = basalt::prefill::mxfp8;
    auto fits = [](const Mx8& m) {
        if (!m.w || m.rows != 3072 || (m.K != 2048 && m.K != 4096 && m.K != 6144 && m.K != 12288)) return false;
        return mx::dense_paired_shape_fits(m.K, m.rows, m.w);
    };
    size_t max_b = 0;
    auto check_m = [&](const Mx8& m) {
        if (fits(m)) max_b = std::max(max_b, mx8_bytes(m.rows, m.K));
    };
    for (const BlockWeights& b : blocks_[rank]) {
        if (b.b.kind == Kind::Mlp) check_m(b.down);
        if (b.moe.layer >= 0) check_m(b.moe.sh_down);
    }
    if (mtp_) check_m(mtp_w_[rank].moe.sh_down);
    if (max_b == 0) return true;
    void* scr = nullptr;
    const size_t sb = max_b + 64;
    if (cudaMalloc(&scr, sb) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory packing paired MXFP8 down weights";
        return false;
    }
    bool ok = true;
    auto pack_m = [&](Mx8& m) {
        if (!ok || !fits(m)) return;
        bool packed = false;
        if (!kernels::native_mxfp8_pairs(const_cast<uint8_t*>(m.w), (int) m.K, scr, sb, packed)) {
            err = "paired MXFP8 down pack failed";
            ok = false;
            return;
        }
        m.paired = packed;
    };
    for (BlockWeights& b : blocks_[rank]) {
        if (b.b.kind == Kind::Mlp) pack_m(b.down);
        if (b.moe.layer >= 0) pack_m(b.moe.sh_down);
    }
    if (mtp_) pack_m(mtp_w_[rank].moe.sh_down);
    cudaFree(scr);
    return ok;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (tp2_) return attach_tp2(sessions);
    std::string err;
    const bool decode_copies = automatic_copies(req) && !req.reproducible;
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, decode_copies, err)))
        return {model::Status::Error, "mistral5: " + err};
    if (!pack_paired_downs(0, err)) return {model::Status::Error, "mistral5: " + err};
    // With homes on the card nothing can be lent, so KV growth tries to keep the prompt's room free beside them (and
    // drops this reserve down to free_floor() before refusing a conversation). Copies-only, a prompt borrows the copies
    // (PromptPath::begin) and the floor stays the tier's own. The staging counts the experts the card holds no copy of
    // now: copies beside the homes that a shrink drops free far more than their staging takes (every layer against two).
    if (tier_->main_card_homes() == 0) prompt_reserve_bytes_ = 0;
    if (prompt_reserve_bytes_ > 0) {
        int max_off = 0;
        const int layers = (int) pack_.experts.size();
        for (int l = 0; l < layers; ++l) {
            int off = 0;
            for (int e = 0; e < pack_.geo.n_expert; ++e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (tp_peer_ep_no_stage_) {
                    if (src.dev == nullptr) {
                        const int hc = src.peer ? tier_->home_card(l, e) : -1;
                        const bool on_ep_peer = hc >= 0 && (size_t) (hc + 1) < req.gpus.cards.size() &&
                                                (req.gpus.cards[(size_t) (hc + 1)].info.cc_major >= 12 ||
#ifdef BASALT_PEER_AMPERE
                                                 (req.gpus.cards[(size_t) (hc + 1)].info.cc_major == 8 &&
                                                  (req.gpus.cards[(size_t) (hc + 1)].info.cc_minor == 6 ||
                                                   req.gpus.cards[(size_t) (hc + 1)].info.cc_minor == 0) &&
                                                  prefill::mmq::built() &&
                                                  prefill::mmq::fits(39, pack_.geo.n_ff_exp) &&
                                                  prefill::mmq::fits(39, pack_.geo.n_latent) &&
                                                  prefill::mmq::read_past_bytes(39, pack_.geo.n_latent) == 0 &&
                                                  prefill::mmq::read_past_bytes(39, pack_.geo.n_ff_exp) == 0)
#else
                                                 false
#endif
                                                );
                        if (!on_ep_peer) ++off;
                    }
                } else {
                    off += (src.dev == nullptr);
                }
            }
            max_off = std::max(max_off, off);
        }
        const int chunk = tp_size_ > 1 ? PromptPath::tp_max_chunk() : PromptPath::kHomeChunk;
        const uint64_t prompt_base = PromptPath::reserve_bytes(pack_.geo, ctx_, chunk) +
                                     (tp_peer_ep_no_stage_ ? (32ull << 20) : 0ull) +
                                     2ull * (uint64_t) max_off * stage_slot_;
        const uint64_t vision_room = (vis_.staged() && vis_.device() == device_) ? vis_.region_bytes() + (64ull << 20) : 0ull;
        prompt_reserve_bytes_ = std::max(prompt_base, vision_room);
        basalt::log::info("basalt mistral5", "prompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                          (double) prompt_reserve_bytes_ / 1048576.0, max_off, max_off == 1 ? "" : "s");
    }
    if (dmap_[0]) {   // the head's rows are on the card now
        if (tp_head_sharded_) {
            const uint8_t* rw[TpAllReduce::kMaxRanks] = {};
            for (int r = 0; r < tp_size_; ++r) rw[r] = tp_head(r).w;
            tp_ar_->gather_table_rows_p2p(rw, head_[0].rows, (int64_t) mx8_bytes(1, head_[0].K), dmap_[0], dhead_[0].rows,
                                          const_cast<uint8_t*>(dhead_[0].w), nullptr);
        } else {
            kernels::gather_rows(head_[0].w, (int64_t) mx8_bytes(1, head_[0].K), dmap_[0], dhead_[0].rows,
                                 const_cast<uint8_t*>(dhead_[0].w), nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's rows did not copy"};
        if (tp_dhead_sharded_) {
            const int64_t sh_rows = dhead_[0].rows / tp_size_;
            const size_t sh_bytes = mx8_bytes(sh_rows, dhead_[0].K);
            for (int r = 1; r < tp_size_; ++r) {
                if (cudaMemcpyPeer(const_cast<uint8_t*>(tp_dhead_[r].w), tp_dev_[r],
                                   dhead_[0].w + (size_t) r * sh_bytes, device_, sh_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return {model::Status::Error, "mistral5: failed mirroring draft head shard to peer GPU " + std::to_string(tp_dev_[r])};
                }
            }
        }
    }
    if (head_screen_[0]) {   // the draft head is on the card now
        basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's copy failed"};
    }
    if (vproxy_[0]) {
        const bool zeroed = cudaMemset(vhead_scr_, 0, basalt::kernels::mx_vhead_scratch_bytes()) == cudaSuccess;
        basalt::kernels::mx_vproxy_pack(head_[0].w, (int) pack_.geo.n_embd, head_[0].rows, vproxy_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess || !zeroed) return {model::Status::Error, "mistral5: the verify head's copy failed"};
    }
    if (tp_size_ > 1) {
        tp_ar_->warm_kernels();
        for (int r = 0; r < tp_size_; ++r) {
            cudaSetDevice(tp_dev_[r]);
            warm_streams_kernels();
            warm_ops_kernels();
            warm_sdsa_kernels();
            warm_peer_prefill_kernels();
            basalt::kernels::warm_mxfp8_mmvq_kernels();
            basalt::kernels::warm_native_quantize_q8_1_kernels();
            basalt::kernels::warm_bf16_gemv_kernels();
            basalt::kernels::warm_row_norm_kernels();
            basalt::kernels::warm_mxfp4_sparse_down_kernels();
            cudaDeviceSynchronize();
        }
        cudaSetDevice(device_);
        basalt::log::info("basalt mistral5", "TP=%d: preloaded CUDA kernels across %d devices", tp_size_, tp_size_);
    }
    if (!load_dwm_bank(err)) return {model::Status::Error, "mistral5: " + err};
    if (!load_verdict_adapter(err)) return {model::Status::Error, "mistral5: " + err};
    if (!shared_init(err)) return {model::Status::Error, "mistral5: " + err};
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;

    // Open the second lane and load peer prompt kernels before accepting traffic. Release
    // the temporary workspaces so a decode-only workload still has the full KV budget.
    const int lanes = prefill_streams_config();
    if (tp_sdsa_sharded_ && slots_ > 1 && lanes > 1 && !vram_loan() && !tier_->lent_bytes() &&
        tier_->main_card_homes() + tier_->peer_homes() == geo().n_expert) {
        const int cap = prefill_stream_chunk_config(lanes);
        if (auto* lane = ensure_prefill_lane(1, cap, err)) {
            bool windows = false;
            if (!lane->prompt->begin(lane->st[0], std::min(512, cap), windows, err) ||
                !lane->prompt->end(lane->st[0], err))
                return {model::Status::Error, "mistral5: " + err};
        }
    }
    return {};
}

uint64_t Mistral5Model::prompt_room() const {
    if (!prompt_) return 0;   // tensor mode: the pair's prompt path keeps no reserve of its own
    const uint64_t held = prompt_->held_bytes();
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

int Mistral5Model::prefill_streams_config() {
    static const int n = [] {
        const char* rp = std::getenv("MISTRAL5_RAGGED_PREFILL");
        if (rp && std::strcmp(rp, "0") == 0) return 1;
        const char* e = std::getenv("MISTRAL5_PREFILL_STREAMS");
        if (!e || !e[0]) return 2;
        const int v = std::atoi(e);
        return std::max(1, std::min(PrefillLane::kMaxLanes, v));
    }();
    return n;
}

int Mistral5Model::prefill_stream_chunk_config(int streams) {
    (void) streams;
    if (const char* e = std::getenv("MISTRAL5_PREFILL_STREAM_CHUNK"); e && e[0]) {
        const int v = std::atoi(e);
        if (v == 512 || v == 1024 || v == 2048 || v == 3072 || v == 4096) return std::min(v, kTpRowTableCap);
    }
    return std::min(PromptPath::tp_max_chunk(), kTpRowTableCap);
}

PrefillLane* Mistral5Model::ensure_prefill_lane(int lane_idx, int max_chunk, std::string& err) {
    if (lane_idx <= 0 || lane_idx >= PrefillLane::kMaxLanes || tp_size_ <= 1 || !tp_sdsa_sharded_) return nullptr;
    const size_t idx = (size_t) (lane_idx - 1);
    if (prefill_lanes_.size() <= idx) prefill_lanes_.resize(idx + 1);
    if (!prefill_lanes_[idx]) prefill_lanes_[idx] = std::make_unique<PrefillLane>();
    PrefillLane& pl = *prefill_lanes_[idx];
    if (!pl.ready) {
        if (!pl.init(*this, lane_idx, max_chunk, err)) {
            basalt::log::warn("basalt mistral5", "parallel prefill lane %d unavailable (%s); falling back to fewer lanes",
                              lane_idx, err.c_str());
            err.clear();
            pl.destroy();
            return nullptr;
        }
    }
    return &pl;
}

struct PrefillPool {
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    std::vector<std::thread> threads;
    uint64_t gen = 0;
    size_t active = 0;
    size_t remaining = 0;
    bool stop = false;
    // The caller may pass a temporary. Keep the callable alive until every worker has returned.
    std::function<void(size_t)> fn;
    std::exception_ptr failure;

    void worker(size_t wi) {
        uint64_t my_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || (my_gen != gen && wi < active); });
                if (stop) break;
                my_gen = gen;
            }
            try {
                fn(wi);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                if (!failure) failure = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (remaining > 0 && --remaining == 0) done_cv.notify_one();
            }
        }
    }

    void start(size_t count, const std::function<void(size_t)>& f) {
        if (count == 0) return;
        const size_t cap = (size_t) (PrefillLane::kMaxLanes - 1);
        if (count > cap) count = cap;
        while (threads.size() < count) {
            const size_t wi = threads.size();
            threads.emplace_back([this, wi] { worker(wi); });
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = f;
            failure = nullptr;
            active = count;
            remaining = count;
            ++gen;
        }
        cv.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return remaining == 0; });
        fn = nullptr;
        active = 0;
        if (failure) std::rethrow_exception(failure);
    }

    ~PrefillPool() {
        {
            std::unique_lock<std::mutex> lk(mu);
            done_cv.wait(lk, [&] { return remaining == 0; });
            stop = true;
            fn = nullptr;
            active = 0;
        }
        cv.notify_all();
        for (std::thread& th : threads)
            if (th.joinable()) th.join();
    }
};

void Mistral5Model::prefill_pool_start(size_t count, const std::function<void(size_t)>& fn) {
    if (count == 0) return;
    if (!prefill_pool_) prefill_pool_ = std::make_unique<PrefillPool>();
    prefill_pool_->start(count, fn);
}

void Mistral5Model::prefill_pool_wait() {
    if (prefill_pool_) prefill_pool_->wait();
}

void Mistral5Model::end_extra_prefill_lanes(bool release_all) {
    for (auto& pl : prefill_lanes_) {
        if (!pl) continue;
        if (pl->prompt && pl->prompt->began()) {
            std::string e;
            (void) pl->prompt->end(pl->st[0], e);
        }
        if (release_all) pl.reset();
    }
}

}  // namespace basalt::models::mistral5
