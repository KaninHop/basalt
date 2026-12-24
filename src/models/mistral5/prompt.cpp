// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;
constexpr uint64_t kTpBlasWorkspace = 16ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kStageRoom = 32 * kMiB;   // beside the staging's own bytes: its zeroed page and the allocation's granule
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// The prompt products run on one stream. A router's BF16 rows, the experts' latent planes and a
// dense product's input planes are never live together. Keep disjoint sizes for the tier budget.
size_t input_bytes(const Geometry& g, int64_t rows, bool share) {
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    const size_t dense = mx::act_bytes(rows, wide), latent = mx::act_bytes(rows, g.n_latent);
    const size_t bf = (size_t) rows * g.n_embd * sizeof(uint16_t);
    return share ? std::max({dense, latent, bf}) : dense + latent + bf;
}

std::vector<PeerPingTarget> peer_ping_targets(const core::ExpertTier& tier, const std::vector<char>& direct,
                                              const std::vector<cudaStream_t>& streams) {
    const auto& peers = tier.peers();
    const size_t n = std::min({peers.size(), direct.size(), streams.size()});
    std::vector<PeerPingTarget> out;
    out.reserve(n);
    for (size_t c = 0; c < n; ++c) out.push_back({peers[c]->device(), direct[c] != 0, (void*) streams[c]});
    return out;
}

struct CudaPeerPingOps {
    int ok_code = (int) cudaSuccess;
    int oom_code = (int) cudaErrorMemoryAllocation;
    int get_device(int* dev) const { return (int) cudaGetDevice(dev); }
    int set_device(int dev) const { return (int) cudaSetDevice(dev); }
    int malloc_word(void** ptr) const { return (int) cudaMalloc(ptr, 4); }
    int free_word(void* ptr) const { return (int) cudaFree(ptr); }
    int memset_word(void* ptr, void* st) const { return (int) cudaMemsetAsync(ptr, 1, 4, (cudaStream_t) st); }
    void clear_last_error() const { (void) cudaGetLastError(); }
};

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m, int max_chunk_override, bool extra_lane, const cudaStream_t* tp_streams)
    : m_(m),
      max_chunk_override_(max_chunk_override),
      extra_lane_(extra_lane),
      tp_streams_(tp_streams),
      w_(std::make_unique<Work>()) {}

cudaStream_t PromptPath::lane_tp_stream(int r) const { return tp_streams_ ? tp_streams_[r] : m_.tp_stream(r); }

PromptPath::~PromptPath() {
    if (began_ && m_.tp_sdsa_sharded()) m_.experts()->release_prompt_tables();
    close_peer_ep();
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (int r = 1; r < m_.tp_size(); ++r) {
        if (tp_[r].blas || tp_[r].staged) {
            cudaSetDevice(m_.tp_dev(r));
            if (tp_[r].blas) {
                cublasDestroy((cublasHandle_t) tp_[r].blas);
                tp_[r].blas = nullptr;
            }
            if (tp_[r].staged) {
                cudaEventDestroy(tp_[r].staged);
                tp_[r].staged = nullptr;
            }
        }
    }
    if (m_.tp_size() > 1) cudaSetDevice(m_.device());
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (side_blas_) cublasDestroy((cublasHandle_t) side_blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            if (c < peer_ping_.size() && peer_ping_[c]) {
                cudaFree(peer_ping_[c]);
                peer_ping_[c] = nullptr;
            }
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches with verified peer access, and the other way: its experts are
    // copied card to card in one hop in place of two through the bounce.
    direct_.assign(peers.size(), 0);
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = core::enable_peer_access_pair(m_.device(), peers[c]->device()) &&
                     core::enable_peer_access_pair(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    peer_ping_.clear();
    if (ok) {
        const PeerPingStatus ping_st =
            alloc_peer_ping_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
        if (!ping_st.ok) {
            err = ping_st.err;
            return false;
        }
    }
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocPortable) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    if (m_.tp_size() > 1) {
        cublasHandle_t sh = nullptr;
        if (cublasCreate(&sh) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open side cuBLAS for TP async route";
            return false;
        }
        cublasSetMathMode(sh, CUBLAS_DEFAULT_MATH);
        side_blas_ = sh;
    }
    for (int r = 1; r < m_.tp_size(); ++r) {
        cudaSetDevice(m_.tp_dev(r));
        cublasHandle_t th = nullptr;
        if (cublasCreate(&th) != CUBLAS_STATUS_SUCCESS) {
            cudaSetDevice(m_.device());
            err = "cannot open cuBLAS for TP prompt path on GPU " + std::to_string(m_.tp_dev(r));
            return false;
        }
        cublasSetMathMode(th, CUBLAS_DEFAULT_MATH);
        tp_[r].blas = th;
        if (cudaEventCreateWithFlags(&tp_[r].staged, cudaEventDisableTiming) != cudaSuccess) {
            cudaSetDevice(m_.device());
            err = "cannot create TP staging event on GPU " + std::to_string(m_.tp_dev(r));
            return false;
        }
    }
    if (m_.tp_size() > 1) cudaSetDevice(m_.device());
    return open_bounce(err);
}

// Placement budget before sharing buffers (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows, int64_t score_cap) {
    const int64_t R = rows, P = R * g.n_used;
    uint64_t sum = 0;
    if (score_cap > 0) {
        Work w;
        const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
        work_layout(w, g, rows, context, nullptr, &sum, score_cap);
        sum += mx::act_bytes(R, wide);
    } else {
        sum = prompt_work_bytes(g, rows, context, false);
        sum += input_bytes(g, R, false);
    }
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

int PromptPath::tp_max_chunk() {
    static int cached = 0;
    if (cached) return cached;
    int v = kTpMaxChunk;
    if (const char* env = std::getenv("MISTRAL5_TP_CHUNK")) {
        const int parsed = std::atoi(env);
        if (parsed == 512 || parsed == 1024 || parsed == 2048 || parsed == 3072 || parsed == 4096) v = parsed;
    }
    v = std::min(v, kTpRowTableCap);
    cached = v;
    return v;
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context, int chunk) {
    return buffer_bytes(g, context, chunk, kPromptScores) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows, scores_); }

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const size_t bytes = staging_bytes();   // includes a zeroed page past the last blob
    const bool peer_direct = std::any_of(direct_.begin(), direct_.end(), [](char d) { return d != 0; });
    const bool reuse = (m_.tp_size() == 1);
    bool ok = true;
    // Peer-to-peer DMA requires cudaMalloc memory: ExpertTier's segmented VMM arena grants access only to the main card.
    // Keep staging out of the loan when direct peer copies are active, falling back to the loan if free VRAM is tight.
    const auto take_staging = [&] {
        if (!peer_direct) return (uint8_t*) bufs_.take(bytes, ok);
        if (!ok) return (uint8_t*) nullptr;
        size_t free_b = 0, total_b = 0;
        const uint64_t floor_b = m_.tier() ? m_.tier()->free_floor() : 0;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= floor_b && free_b - floor_b >= bytes) {
            bool own_ok = true;
            void* p = core::device_take(bufs_.owned, bytes, own_ok);
            if (own_ok) return (uint8_t*) p;
        }
        const cudaError_t last = cudaPeekAtLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
            ok = false;
            return (uint8_t*) nullptr;
        }
        if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        return (uint8_t*) bufs_.take(bytes, ok);
    };
    const bool deep = stage_n_ > 0 && !peer_direct && bufs_.left >= bytes + prompt_work_bytes(g, rows_, m_.context(), reuse);
    if (stage_n_ > 0 && !deep) staging_ = take_staging();
    if (ok) ok = work_layout(*w_, g, rows_, m_.context(), bufs_, reuse);
    if (ok && deep) staging_ = take_staging();
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    const int64_t width = std::max<int64_t>(g.n_embd, (int64_t) g.n_head * g.head_dim);
    const size_t half = (size_t) R * g.n_embd * sizeof(uint16_t);
    if (ok && reuse && w_->latn == w_->xr && 2 * g.gdp.out_cols() <= g.n_embd && mx::act_bytes(R, width) <= half &&
        input_bytes(g, R, true) <= 2 * half) {
        route_act_ = reinterpret_cast<uint16_t*>(w_->routed);
        act_ = reinterpret_cast<uint16_t*>(w_->upd);
        out_act_ = reinterpret_cast<uint16_t*>(w_->xa) + R * g.n_embd;
    } else {
        route_act_ = act_ = out_act_ = (uint16_t*) a(input_bytes(g, R, true));
    }
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = reuse ? (void*) w_->proj : a(ExpertBufs::hidden_bytes(g, (int) R));
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    if (m_.tp_size() > 1)
        mlp_xq_h_ = a(mx::act_bytes(R, std::max<int64_t>(g.n_ff / m_.tp_size(), 4096 / m_.tp_size())));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    blas_ws_ = a(kBlasWorkspace);
    if (m_.tp_size() > 1) {
        side_xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
        side_blas_ws_ = a(4ull << 20);
    }
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    if (m_.tp_size() > 1) {
        const int N = m_.tp_size();
        const int64_t tp_wide_h = std::max<int64_t>(g.n_ff / N, 4096 / N);
        const int64_t tp_wide_in = std::max<int64_t>({g.n_embd, g.gdp.out_cols() / N,
                                                      m_.tp_mtp_sharded() ? 2 * (int64_t) g.n_embd : (int64_t) 0});
        for (int r = 1; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            TpPrompt& tp = tp_[r];
            bool rok = tp_work_alloc(tp.w, g, N, rows_, true, tp.bufs, m_.tp_sdsa_sharded(), m_.tp_mtp_sharded());
            auto ta = [&](size_t b) { return core::device_take(tp.bufs, b, rok); };
            tp.xq = ta(mx::act_bytes(R, tp_wide_in));
            tp.xq_h = ta(mx::act_bytes(R, tp_wide_h));
            tp.xb = (uint16_t*) ta((size_t) R * g.n_embd * 2);
            tp.bounds1 = (int32_t*) ta(8);
            tp.blk1 = (int32_t*) ta(8);
            tp.blas_ws = ta(kTpBlasWorkspace);
            tp.plan_rows = 0;
            if (!rok) {
                const cudaError_t st = cudaGetLastError();
                cudaSetDevice(m_.device());
                return st == cudaSuccess ? cudaErrorMemoryAllocation : st;
            }
        }
        cudaSetDevice(m_.device());
    }
    return staging_ ? cudaMemsetAsync(staging_, 0, bytes, copy_) : cudaSuccess;
}

void PromptPath::free_all() {
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    for (int r = 1; r < m_.tp_size(); ++r) {
        cudaSetDevice(m_.tp_dev(r));
        TpPrompt& tp = tp_[r];
        for (void* p : tp.bufs) cudaFree(p);
        tp.bufs.clear();
        tp_work_free(tp.w);
        tp.xq = tp.xq_h = tp.blas_ws = nullptr;
        tp.xb = nullptr;
        tp.bounds1 = tp.blk1 = nullptr;
        tp.plan_rows = 0;
    }
    if (m_.tp_size() > 1) cudaSetDevice(m_.device());
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    staging_ = nullptr;
    stage_n_ = 0;
    route_act_ = act_ = out_act_ = nullptr;
    xq_lat_ = nullptr;
    blas_ws_ = nullptr;
    side_xb_ = nullptr;
    side_blas_ws_ = nullptr;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    mlp_xq_h_ = nullptr;
    pass_streams_.clear();
    pass_io_.clear();
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
}

bool PromptPath::ping_direct_peers(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || peer_ping_.empty() || direct_.empty() || bounce_.st.empty()) return true;
    const PeerPingStatus st =
        ping_peer_words(peer_ping_targets(*tier, direct_, bounce_.st), peer_ping_, CudaPeerPingOps{});
    if (!st.ok) {
        err = st.err;
        return false;
    }
    return true;
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    if (!ping_direct_peers(err)) return false;
    last_peer_ping_ = std::chrono::steady_clock::now();
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk (effective_tp_max_chunk() under TP=2/4)
    const int cap_chunk = m_.tp_size() > 1 ? effective_tp_max_chunk() : kMaxChunk;
    if (!began_) fit_ = cap_chunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (!extra_lane_) {
        if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
            if (err.empty()) err = "the session stream failed";
            return false;
        }
        tier->settle();
    } else if (cudaStreamSynchronize(st) != cudaSuccess) {
        err = "the prefill lane stream failed";
        return false;
    }
    const auto fallback = [&] {
        close_peer_ep();
        free_all();
        if (!extra_lane_ && !restore_tier(st, err, boundary_)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging%s, reading in decode windows",
                          extra_lane_ ? " (extra lane)" : "");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                if (src.dev) continue;
                if (peer_ep_ && src.peer) {
                    const int c = tier->home_card(l, e);
                    if (c >= 0 && (size_t) c < ep_peers_.size() && ep_peers_[(size_t) c].active) continue;
                }
                ++n;
            }
            most = std::max(most, n);
        }
        return most;
    };
    // Open multi-peer-per-layer in-place MXFP8/MXFP4 prefill BEFORE sizing Rank 0 staging, so experts owned by
    // SM120/SM86 peer cards are never counted toward or bounced into Rank 0's staging buffer.
    if (!open_peer_ep(rows_, err)) {
        close_peer_ep();
        return false;
    }
    // Never stage a peer whose W_down layout differs from the main card (e.g. an SM86 row-major peer falling back
    // from PeerEp while Rank 0 uses column-major sparse_down): decode windows handle per-card layouts safely.
    for (size_t c = 0; c < tier->peers().size(); ++c) {
        if (tier->peer_sparse_down(c) == tier->sparse_down()) continue;
        const bool ep_active = peer_ep_ && c < ep_peers_.size() && ep_peers_[c].active;
        if (!ep_active) {
            basalt::log::warn("basalt mistral5",
                              "prompt path: peer card %zu W_down layout (%s) differs from main card (%s) without PeerEp; "
                              "falling back to decode windows",
                              c, tier->peer_sparse_down(c) ? "col-major" : "row-major",
                              tier->sparse_down() ? "col-major" : "row-major");
            return fallback();
        }
    }
    // During an external loan the other program can already be using the reserve. Stage one layer at a time
    // and pay for the whole prompt from the remaining copies, counting only segments closed for this prompt.
    boundary_ = m_.vram_loan() ? tier->mapped_base() : -1;
    banks_ = boundary_ >= 0 ? 1 : 2;
    uint64_t own = work_bytes(rows_) + kMargin;
    const auto savings = [&]() -> uint64_t {
        if (m_.tp_size() > 1) return 0;
        const uint64_t budget = prompt_work_bytes(g, rows_, m_.context(), false) + input_bytes(g, rows_, false);
        const uint64_t used = prompt_work_bytes(g, rows_, m_.context(), true) + input_bytes(g, rows_, true);
        return budget > used ? budget - used : 0;
    };
    // An external loan unmaps whole segments. Only the ordinary scratch loan can retain displaced copies.
    const int staged_layers = boundary_ >= 0 ? 0 : (tier->peers().empty() ? 4 : 2);
    int most = most_off();
    bool shrunk = false;
    // the full-width chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them) and the
    // stream of the short last piece when the read has one to ride (ride()): that piece is not one of the pass limit's chunks.
    // The piece's stream is sized in steps of kMinChunk like every other buffer, so a kernel that reads the padding of its last
    // tile stays inside it.
    const bool shared = m_.tp_size() == 1 && boundary_ < 0 && most > 0;
    int tail_rows = shared && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = rows % rows_;
        return std::max(1, (rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    const int chunks = shared ? std::min(pass_limit(), (rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    uint64_t extra = shared ? ((uint64_t) (std::min(pass_limit(), whole()) - 1) * rows_ + (uint64_t) tail_rows) * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        free_b += tier->lent_bytes();
        const uint64_t avail = boundary_ >= 0 ? (uint64_t) (boundary_ - tier->mapped_base())
                                              : free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        // above the tier's floor, with one block (the loan or the free memory beside it) as large as the staging
        const uint64_t staging = banks_ * (uint64_t) most * slot;
        const uint64_t need = staging_need(own + extra + staging, avail, tier->lent_bytes(), tier->free_floor(),
                                           most > 0 ? staging + kStageRoom : 0);
        if (avail >= need) break;
        // without partial_lend (homes on the card, or non-VMM copies), drop grown ext slots before narrowing the chunk
        if (!shrunk && !tier->partial_lend()) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            round = -1;
            continue;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        // The launch margin stays outside the buffers. Keep displaced copies there too,
        // subject to the untouched range after the actual allocations.
        const bool lent = !extra_lane_ && round < 8 && tier->partial_lend() &&
                          (boundary_ >= 0 ? tier->lend_bytes(short_b) : tier->lend(need, true, savings() + kMargin, staged_layers));
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (m_.tp_size() == 1 && boundary_ < 0 && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        // The buffers take their products' shared layout, savings() less than own (the full budget the start's placement keeps):
        // the other chunks' streams fit beside what the buffers take.
        const uint64_t held = tier->free_floor() + own - savings() + banks_ * (uint64_t) most * slot + (uint64_t) tail_rows * pass_row_bytes(g);
        free_b += tier->lent_bytes();
        pass = room_chunks(free_b, held, (uint64_t) rows_ * pass_row_bytes(g), whole(), kMaxPass);
    }
    if (!extra_lane_ && (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess)) return false;
    bufs_.base = tier->lent_data();
    const uint64_t loan = tier->lent_bytes();
    const bool protect = loan && loan <= savings();
    bufs_.left = protect ? 0 : loan;
    stage_n_ = most;
    const cudaError_t status = alloc_all();
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (tail_rows > 0) {   // the short last chunk's streams, sized to it; none when the card has no room for them
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    const uint64_t untouched = protect ? loan : bufs_.left;
    int reused = 0, ready = 0;
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE, nullptr), dn((size_t) NL * NE, nullptr);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0, tail = stage_n_;
        const int occupied = l < banks_ ? 0 : (int) ram_[(size_t) l - banks_].size();
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                if (peer_ep_ && src.peer) {
                    const int c = tier->home_card(l, e);
                    if (c >= 0 && (size_t) c < ep_peers_.size() && ep_peers_[(size_t) c].active) continue;
                }
                dev = tier->lent_copy(l, e, untouched);
                if (dev) ++reused;
            }
            if (!dev) {
                Staged x{0, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        close_peer_ep();
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                }
                // Layers 0 and 1 start at the front of each staging half. Store displaced
                // copies for layers 2 and 3 at the back, clear of the first layer in that half.
                const uint8_t* save = nullptr;
                if (l < staged_layers && x.host && tail > occupied) {
                    const uint8_t* src_ptr = tier->lent_copy(l, e, loan);
                    const uintptr_t src_addr = (uintptr_t) src_ptr, begin = (uintptr_t) staging_;
                    // The initial clear has already consumed any slot overlapping staging.
                    if (src_ptr && (src_addr + x.bytes <= begin || src_addr >= begin + staging_bytes())) save = src_ptr;
                }
                x.k = save && l >= banks_ ? --tail : k++;
                uint8_t* to = staging_ + ((size_t) (l % banks_) * stage_n_ + x.k) * slot;
                dev = to;
                if (save) {
                    if (cudaMemcpyAsync(to, save, x.bytes, cudaMemcpyDeviceToDevice, copy_) != cudaSuccess) {
                        free_all();
                        err = "cannot stage a displaced expert";
                        return false;
                    }
                    x.ready = true;
                    ++ready;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    if (ready) {
        basalt::log::info("basalt mistral5", "prompt path: %d first-pass experts staged on the card", ready);
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            free_all();
            err = "cannot finish staging displaced experts";
            return false;
        }
    }
    if (reused)
        basalt::log::info("basalt mistral5", "prompt path: reading %d experts from the unused %llu MiB of the loan", reused,
                          (unsigned long long) (untouched >> 20));
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    if (m_.tp_sdsa_sharded()) m_.experts()->retain_prompt_tables();
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    for (int r = 1; r < m_.tp_size(); ++r) {
        cudaSetDevice(m_.tp_dev(r));
        cudaStreamSynchronize(lane_tp_stream(r));
    }
    if (m_.tp_size() > 1) cudaSetDevice(m_.device());
    cudaStreamSynchronize(copy_);
    close_peer_ep();
    free_all();
    if (m_.tp_sdsa_sharded()) m_.experts()->release_prompt_tables();
    return extra_lane_ ? true : restore_tier(st, err, boundary_);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? staging_bytes() : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, int64_t boundary) {
    core::ExpertTier* tier = m_.tier();
    if (boundary >= 0) {
        if (!tier->reclaim_to(boundary, err)) return false;
    } else {
        // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
        bool no_room = false;
        if (!tier->reclaim(err, true, &no_room)) {
            if (!no_room) return false;
            basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
            err.clear();
        }
        tier->grow();
    }
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int r = 1; r < m_.tp_size(); ++r)
        if (tp_[r].staged) cudaEventSynchronize(tp_[r].staged);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::stage_ragged(const int32_t* tokens, const int32_t* positions, int rows, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int r = 1; r < m_.tp_size(); ++r)
        if (tp_[r].staged) cudaEventSynchronize(tp_[r].staged);
    std::memcpy(io_h_, tokens, (size_t) rows * sizeof(int32_t));
    std::memcpy(io_h_ + kMaxChunk, positions, (size_t) rows * sizeof(int32_t));
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

bool PromptPath::issue(int l, int rows, std::string& err) {
    if (l == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            if (!ping_direct_peers(err)) return false;
            last_peer_ping_ = now;
        }
    }
    const int b = l % banks_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        cudaSetDevice(m_.tier()->peers()[card]->device());
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
        cudaSetDevice(m_.device());
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (banks_ == 2 && l == 0 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    cudaEventRecord(copied_[b], copy_);
    return true;
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    first_pending_ = staging_ && m_.geo().n_moe > 0;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    void* xq_h = mlp_xq_h_ ? mlp_xq_h_ : eb_.xq_h;
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    if (x) mx::quantize_tokens(x, rows, up.K, up.K, input_planes(), st);
    mlp(up, down, rows, y, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

void PromptPath::bf16_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st, bool use_side) {
    const bool side = use_side && side_blas_ != nullptr;
    const cublasHandle_t h = (cublasHandle_t) (side ? side_blas_ : blas_);
    cublasSetStream(h, st);
    void* ws = side ? side_blas_ws_ : blas_ws_;
    const size_t ws_bytes = side ? (4ull << 20) : kBlasWorkspace;
    cublasSetWorkspace(h, ws, ws_bytes);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st,
                       bool use_side) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    const bool side = use_side && side_xb_ != nullptr && side_blas_ != nullptr;
    if (side) {
        bk::f32_to_bf16_bulk(x, side_xb_, n, st);
        gemm_xb(lat_down, g.n_latent, E, side_xb_, rows, lat, g.n_latent, false, st, true);
        gemm_xb(router, g.n_expert, E, side_xb_, rows, rlog, g.n_expert, false, st, true);
        bf16_lo(x, side_xb_, n, st);
        gemm_xb(router, g.n_expert, E, side_xb_, rows, rlog, g.n_expert, true, st, true);
    } else {
        // The routed output is an unused FP32 row per token until the experts
        // have been combined. Both BF16 terms fit there in either work layout.
        auto* hi = reinterpret_cast<uint16_t*>(w_->routed);
        bf16_split(x, hi, n, st);
        gemm_xb(lat_down, g.n_latent, E, hi, rows, lat, g.n_latent, false, st);
        gemm_xb(router, g.n_expert, E, hi, rows, rlog, g.n_expert, false, st);
        gemm_xb(router, g.n_expert, E, hi + n, rows, rlog, g.n_expert, true, st);
    }
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::latent(const float* lat, int rows, cudaStream_t st) {
    ep_lat_src_ = lat;
    if (peer_ep_ && rows > ep_chunk_) return;
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, err)) throw std::runtime_error(err);
        }
    }
}

uint64_t PromptPath::peer_ep_main_bytes(int max_rows) const {
    const Geometry& g = m_.geo();
    const int64_t LT = g.n_latent;
    return (uint64_t) max_rows * LT * 4 + mx::act_bytes(std::max(ep_chunk_, 512), LT) +
           (uint64_t) std::max(ep_chunk_, 512) * g.n_used * 4;
}

static uint64_t peer_ep_card_bytes(const Geometry& g, int chunk) {
    const int64_t R = chunk, P = R * g.n_used, LT = g.n_latent, NE = g.n_expert, NL = g.n_moe;
    uint64_t sum = 0;
    sum += mx::act_bytes(P, g.n_ff_exp);
    sum += (uint64_t) P * LT * 4;
    sum += mx::act_bytes(R, LT);
    sum += (uint64_t) R * LT * 4;
    sum += (uint64_t) P * 4 * 2;
    sum += (uint64_t) P * 4;
    sum += bk::moe_sort_scratch((int) P, (int) NE);
    sum += (uint64_t) (NE + 1) * 4 * 2;
    sum += (uint64_t) P * 4 * 3;
    sum += (uint64_t) NL * NE * sizeof(void*) * 2;
    sum += (uint64_t) NL * NE;
    return sum + (16ull << 20);
}

static uint64_t peer_ep_card_bytes_mmq(const Geometry& g, int chunk) {
    const int64_t R = chunk, P = R * g.n_used, LT = g.n_latent, F = g.n_ff_exp, NE = g.n_expert, NL = g.n_moe;
    uint64_t sum = 0;
    sum += mmq::q8_bytes(R, LT);
    sum += mmq::q8_bytes(P, LT);
    sum += mmq::q8_bytes(P, F);
    sum += (uint64_t) P * std::max(F, LT) * 4;
    sum += (uint64_t) R * LT * sizeof(uint16_t);
    sum += (uint64_t) P * 4 * 6;   // iota, ids, ids_filt, rw, tok, dst, exp (rounded conservatively)
    sum += bk::moe_sort_scratch((int) P, (int) NE);
    sum += (uint64_t) (NE + 1) * 4;
    sum += (uint64_t) NL * NE * (sizeof(void*) * 2 + sizeof(int16_t));
    return sum + (32ull << 20);
}

void PromptPath::close_peer_ep() {
    const int main_dev = m_.device();
    for (PeerEp& p : ep_peers_) {
        if (p.dev < 0) continue;
        cudaSetDevice(p.dev);
        if (p.st) {
            cudaStreamSynchronize(p.st);
            cudaStreamDestroy(p.st);
        }
        if (p.ev_done) cudaEventDestroy(p.ev_done);
        p.mmq_ctx.reset();
        for (void* b : p.bufs) cudaFree(b);
        p.bufs.clear();
        if (p.h_q8) cudaFreeHost(p.h_q8);
        if (p.h_ids) cudaFreeHost(p.h_ids);
        if (p.h_rw) cudaFreeHost(p.h_rw);
        if (p.h_part) cudaFreeHost(p.h_part);
        p.h_q8 = nullptr;
        p.h_ids = nullptr;
        p.h_rw = nullptr;
        p.h_part = nullptr;
    }
    cudaSetDevice(main_dev);
    for (void* b : ep_main_bufs_) cudaFree(b);
    ep_main_bufs_.clear();
    if (ep_ev_ready_) {
        cudaEventDestroy(ep_ev_ready_);
        ep_ev_ready_ = nullptr;
    }
    ep_peers_.clear();
    ep_mask_ = nullptr;
    ep_ids_main_ = nullptr;
    ep_part_main_ = nullptr;
    ep_tmp_lat_ = nullptr;
    ep_q8_main_ = nullptr;
    ep_has_mmq_ = false;
    ep_lat_src_ = nullptr;
    ep_chunk_ = 0;
    ep_main_rows_ = 0;
    peer_ep_ = false;
}

bool PromptPath::open_peer_ep(int max_rows, std::string& err) {
    close_peer_ep();
    const char* env = std::getenv("MISTRAL5_PEER_PREFILL");
    if (env && std::strcmp(env, "0") == 0) return true;
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;

    const Geometry& g = m_.geo();
    const int NL = g.n_moe, NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    const auto& peers = tier->peers();
    const int main_dev = m_.device();

    const bool mmq_ready =
#ifdef BASALT_PEER_AMPERE
        mmq::built() && mmq::fits(kTypeMxfp4, F) && mmq::fits(kTypeMxfp4, LT) &&
        mmq::read_past_bytes(kTypeMxfp4, LT) == 0 && mmq::read_past_bytes(kTypeMxfp4, F) == 0;
#else
        false;
#endif

    // Check which peers are eligible:
    //  - SM120+: requires verified bidirectional P2P (runs W4A8 MXFP8/MXFP4).
    //  - SM80/SM86 (with -DPEER_AMPERE=ON): runs in-place MMQ MXFP4 with or without P2P.
    std::vector<char> eligible(peers.size(), 0);
    std::vector<char> use_mmq(peers.size(), 0);
    std::vector<char> use_p2p(peers.size(), 0);
    int best_chunk = 4096;
    int n_eligible = 0, n_sm120 = 0, n_mmq = 0;
    for (size_t c = 0; c < peers.size(); ++c) {
        const bool has_p2p = direct_.size() > c && direct_[c];
        const int dev = peers[c]->device();
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        bool card_mmq = false;
        if (major >= 12) {
            if (!has_p2p) continue;
        } else if (mmq_ready && major == 8 && (minor == 6 || minor == 0)) {
            card_mmq = true;
        } else {
            continue;
        }
        bool owns_any = false;
        for (int l = 0; l < NL && !owns_any; ++l)
            for (int e = 0; e < NE && !owns_any; ++e) {
                const auto src = tier->locate(l, e);
                if (!src.dev && src.peer && tier->home_card(l, e) == (int) c) owns_any = true;
            }
        if (!owns_any) continue;
        size_t free_b = 0, total_b = 0;
        cudaSetDevice(dev);
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        int fit = 0;
        const uint64_t tp_headroom = (m_.tp_size() > 1 && c + 1 < (size_t) m_.tp_size())
                                         ? (m_.tp_sdsa_sharded() ? (352ull << 20) : (288ull << 20))
                                         : 0;
        for (const int cand : {4096, 3072, 2048, 1024, 512}) {
            const int eff_max = effective_tp_max_chunk();
            if (m_.tp_size() > 1 && cand > eff_max) continue;
            if (cand == 3072 && (m_.tp_size() == 1 || eff_max != 3072)) continue;
            const uint64_t need_b = card_mmq ? peer_ep_card_bytes_mmq(g, cand) : peer_ep_card_bytes(g, cand);
            if (need_b + (128ull << 20) + tp_headroom <= free_b) {
                fit = cand;
                break;
            }
        }
        if (!fit) {
            basalt::log::warn("basalt mistral5", "peer prefill: GPU %d has only %.0f MiB free; keeping staging for its experts",
                              dev, (double) free_b / (double) kMiB);
            continue;
        }
        eligible[c] = 1;
        use_mmq[c] = card_mmq ? 1 : 0;
        use_p2p[c] = has_p2p ? 1 : 0;
        best_chunk = std::min(best_chunk, fit);
        ++n_eligible;
        if (card_mmq) ++n_mmq;
        else ++n_sm120;
    }
    cudaSetDevice(main_dev);
    if (n_eligible == 0) return true;

    ep_chunk_ = best_chunk;
    ep_main_rows_ = max_rows;
    ep_has_mmq_ = n_mmq > 0;
    ep_peers_.resize(peers.size());

    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, F);
    bk::native_expert_gateless(L, g.clamp);

    std::vector<uint8_t> owner((size_t) NL * NE, 0);
    std::vector<std::vector<const void*>> peer_up(peers.size()), peer_dn(peers.size());
    std::vector<std::vector<int16_t>> local_maps(peers.size());
    for (size_t c = 0; c < peers.size(); ++c) {
        if (!eligible[c]) continue;
        ep_peers_[c].use_mmq = use_mmq[c] != 0;
        ep_peers_[c].p2p = use_p2p[c] != 0;
        ep_peers_[c].has_layer.assign((size_t) NL, 0);
        if (use_mmq[c]) {
            ep_peers_[c].mmq_m.assign((size_t) NL, 0);
            local_maps[c].assign((size_t) NL * NE, -1);
        } else {
            peer_up[c].assign((size_t) NL * NE, nullptr);
            peer_dn[c].assign((size_t) NL * NE, nullptr);
        }
    }
    int total_peer_experts = 0;
    for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < NE; ++e) {
            const auto src = tier->locate(l, e);
            if (src.dev || !src.peer) continue;
            const int c = tier->home_card(l, e);
            if (c < 0 || (size_t) c >= peers.size() || !eligible[(size_t) c]) continue;
            owner[(size_t) l * NE + e] = (uint8_t) (c + 1);
            ep_peers_[(size_t) c].has_layer[(size_t) l] = 1;
            if (use_mmq[(size_t) c]) {
                const int m_idx = ep_peers_[(size_t) c].mmq_m[(size_t) l]++;
                local_maps[(size_t) c][(size_t) l * NE + e] = (int16_t) m_idx;
            } else {
                peer_up[(size_t) c][(size_t) l * NE + e] = src.peer;
                peer_dn[(size_t) c][(size_t) l * NE + e] = src.peer + L.down_off;
            }
            ++total_peer_experts;
        }
    }
    for (size_t c = 0; c < peers.size(); ++c) {
        if (!eligible[c] || !use_mmq[c]) continue;
        int mxm = 0;
        for (int l = 0; l < NL; ++l) mxm = std::max(mxm, ep_peers_[c].mmq_m[(size_t) l]);
        ep_peers_[c].mmq_max_m = mxm;
        peer_up[c].assign((size_t) NL * mxm, nullptr);
        peer_dn[c].assign((size_t) NL * mxm, nullptr);
        for (int l = 0; l < NL; ++l) {
            for (int e = 0; e < NE; ++e) {
                const int16_t li = local_maps[c][(size_t) l * NE + e];
                if (li < 0) continue;
                const auto src = tier->locate(l, e);
                peer_up[c][(size_t) l * mxm + li] = src.peer;
                peer_dn[c][(size_t) l * mxm + li] = src.peer + L.down_off;
            }
        }
    }

    const int64_t R = ep_chunk_, P = R * k;
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        if (!eligible[c]) continue;
        PeerEp& p = ep_peers_[c];
        p.dev = peers[c]->device();
        cudaSetDevice(p.dev);
        ok = cudaStreamCreateWithFlags(&p.st, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&p.ev_done, cudaEventDisableTiming) == cudaSuccess;
        const auto a = [&](size_t b) { return core::device_take(p.bufs, b, ok); };
        if (p.use_mmq) {
            if (ok) {
                warm_peer_prefill_kernels();
                mmq::load(kTypeMxfp4, F, true);
                mmq::load(kTypeMxfp4, LT, true);
                p.mmq_ctx = std::make_unique<mmq::Context>();
            }
            const size_t ptr_n = (size_t) NL * p.mmq_max_m;
            p.xq_src = a(mmq::q8_bytes(R, LT));
            p.xq_lat = a(mmq::q8_bytes(P, LT));
            p.eb.xq_h = a(mmq::q8_bytes(P, F));
            p.out = (float*) a((size_t) P * std::max(F, LT) * 4);
            p.up_f32 = p.out;
            p.part = (float*) a((size_t) R * LT * sizeof(uint16_t));
            p.iota = (int32_t*) a((size_t) P * 4);
            p.ids = (int32_t*) a((size_t) P * 4);
            p.ids_filt = (int32_t*) a((size_t) P * 4);
            p.rw = (float*) a((size_t) P * 4);
            p.eb.sort_scr = a(bk::moe_sort_scratch((int) P, std::max(p.mmq_max_m, 1)));
            p.eb.bounds = (int32_t*) a((size_t) (std::max(p.mmq_max_m, 1) + 1) * 4);
            p.eb.tok = (int32_t*) a((size_t) P * 4);
            p.eb.dst = (int32_t*) a((size_t) P * 4);
            p.up_ptrs = (const void**) a(ptr_n * sizeof(void*));
            p.dn_ptrs = (const void**) a(ptr_n * sizeof(void*));
            p.local_map = (int16_t*) a((size_t) NL * NE * sizeof(int16_t));
            if (ok && !p.p2p) {
                ok = cudaHostAlloc(&p.h_q8, mmq::q8_bytes(R, LT), cudaHostAllocPortable) == cudaSuccess &&
                     cudaHostAlloc((void**) &p.h_ids, (size_t) P * 4, cudaHostAllocPortable) == cudaSuccess &&
                     cudaHostAlloc((void**) &p.h_rw, (size_t) P * 4, cudaHostAllocPortable) == cudaSuccess &&
                     cudaHostAlloc((void**) &p.h_part, (size_t) R * LT * sizeof(uint16_t), cudaHostAllocPortable) == cudaSuccess;
            }
            if (ok) {
                mmq::iota(p.iota, P, p.st);
                ok = cudaMemcpyAsync((void*) p.up_ptrs, peer_up[c].data(), peer_up[c].size() * sizeof(void*),
                                     cudaMemcpyHostToDevice, p.st) == cudaSuccess &&
                     cudaMemcpyAsync((void*) p.dn_ptrs, peer_dn[c].data(), peer_dn[c].size() * sizeof(void*),
                                     cudaMemcpyHostToDevice, p.st) == cudaSuccess &&
                     cudaMemcpyAsync(p.local_map, local_maps[c].data(), local_maps[c].size() * sizeof(int16_t),
                                     cudaMemcpyHostToDevice, p.st) == cudaSuccess &&
                     cudaStreamSynchronize(p.st) == cudaSuccess;
            }
        } else {
            p.eb.sort_scr = a(bk::moe_sort_scratch((int) P, NE));
            p.eb.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
            p.eb.tok = (int32_t*) a((size_t) P * 4);
            p.eb.dst = (int32_t*) a((size_t) P * 4);
            p.eb.blk = (int32_t*) a((size_t) (NE + 1) * 4);
            p.eb.xq_h = a(mx::act_bytes(P, F));
            p.xq_lat = a(mx::act_bytes(R, LT));
            p.ids = (int32_t*) a((size_t) P * 4);
            p.ids_filt = (int32_t*) a((size_t) P * 4);
            p.rw = (float*) a((size_t) P * 4);
            p.out = (float*) a((size_t) P * LT * 4);
            p.part = (float*) a((size_t) R * LT * 4);
            p.up_ptrs = (const void**) a((size_t) NL * NE * sizeof(void*));
            p.dn_ptrs = (const void**) a((size_t) NL * NE * sizeof(void*));
            p.mask = (uint8_t*) a((size_t) NL * NE);
            if (ok) {
                ok = cudaMemcpyAsync((void*) p.up_ptrs, peer_up[c].data(), peer_up[c].size() * sizeof(void*),
                                     cudaMemcpyHostToDevice, p.st) == cudaSuccess &&
                     cudaMemcpyAsync((void*) p.dn_ptrs, peer_dn[c].data(), peer_dn[c].size() * sizeof(void*),
                                     cudaMemcpyHostToDevice, p.st) == cudaSuccess &&
                     cudaMemcpyAsync(p.mask, owner.data(), owner.size(), cudaMemcpyHostToDevice, p.st) == cudaSuccess &&
                     cudaStreamSynchronize(p.st) == cudaSuccess;
            }
        }
        p.active = ok;
    }
    cudaSetDevice(main_dev);
    if (ok) ok = cudaEventCreateWithFlags(&ep_ev_ready_, cudaEventDisableTiming) == cudaSuccess;
    const auto am = [&](size_t b) { return core::device_take(ep_main_bufs_, b, ok); };
    ep_mask_ = (uint8_t*) am((size_t) NL * NE);
    ep_ids_main_ = (int32_t*) am((size_t) P * 4);
    ep_part_main_ = (float*) am((size_t) max_rows * LT * 4);
    ep_tmp_lat_ = am(mx::act_bytes(R, LT));
    if (ep_has_mmq_) ep_q8_main_ = am(mmq::q8_bytes(R, LT));
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        if (!eligible[c]) continue;
        ep_peers_[c].part_main = (float*) am((size_t) R * LT * 4);
    }
    if (ok) {
        ok = cudaMemcpyAsync(ep_mask_, owner.data(), owner.size(), cudaMemcpyHostToDevice, copy_) == cudaSuccess &&
             cudaStreamSynchronize(copy_) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt mistral5", "peer prefill: allocation failed; falling back to staging");
        close_peer_ep();
        err.clear();
        return true;
    }
    peer_ep_ = true;
    if (n_mmq > 0) {
        basalt::log::info("basalt mistral5",
                          "peer prefill: in-place active on %d/%zu peer card%s (%d SM120 MXFP8/MXFP4 + %d SM86 MMQ MXFP4, "
                          "%d experts, slice=%d rows, combined rw)",
                          n_eligible, peers.size(), peers.size() == 1 ? "" : "s", n_sm120, n_mmq, total_peer_experts,
                          ep_chunk_);
    } else {
        basalt::log::info("basalt mistral5",
                          "peer prefill: in-place MXFP8/MXFP4 active on %d/%zu peer card%s (%d experts, slice=%d rows, combined rw)",
                          n_eligible, peers.size(), peers.size() == 1 ? "" : "s", total_peer_experts, ep_chunk_);
    }
    return true;
}

bool PromptPath::experts_ep_start(int l, const int32_t* ids, const float* rw, int rows, float* out, cudaStream_t st) {
    if (!peer_ep_) return false;
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    const int main_dev = m_.device();
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);

    const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
    for (int r0 = 0; r0 < rows; r0 += ep_chunk_) {
        const int n = std::min(ep_chunk_, rows - r0);
        const int pairs = n * k;
        const bool whole = (r0 == 0 && n == rows);
        void* xq_slice = whole ? xq_lat_ : ep_tmp_lat_;
        if (!whole) mx::quantize_tokens(ep_lat_src_ + (size_t) r0 * LT, n, LT, LT, ep_tmp_lat_, st);
        const size_t xq_bytes = mx::act_bytes(n, LT);
        const int32_t* ids_s = ids + (size_t) r0 * k;
        const float* rw_s = rw + (size_t) r0 * k;
        const size_t q8_n_bytes = ep_has_mmq_ ? std::min(mmq::q8_bytes(n, LT), mmq::q8_bytes(ep_chunk_, LT)) : 0;

        static const bool ep_peer_mmq_quant = []() {
            const char* e = std::getenv("MISTRAL5_EP_PEER_MMQ_QUANT");
            return e && std::strcmp(e, "1") == 0;
        }();
        bool need_main_mmq_quant = false;
        if (ep_has_mmq_) {
            if (!ep_peer_mmq_quant) {
                need_main_mmq_quant = true;
            } else {
                for (size_t c = 0; c < ep_peers_.size(); ++c) {
                    const PeerEp& p = ep_peers_[c];
                    if (p.active && p.use_mmq && !p.p2p && p.has_layer[(size_t) l]) {
                        need_main_mmq_quant = true;
                        break;
                    }
                }
            }
        }
        if (need_main_mmq_quant) {
            mmq::quantize(ep_lat_src_ + (size_t) r0 * LT, nullptr, ep_q8_main_, kTypeMxfp4, LT, LT, n, st);
            for (size_t c = 0; c < ep_peers_.size(); ++c) {
                PeerEp& p = ep_peers_[c];
                if (!p.active || !p.use_mmq || p.p2p || !p.has_layer[(size_t) l]) continue;
                cudaMemcpyAsync(p.h_q8, ep_q8_main_, q8_n_bytes, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(p.h_ids, ids_s, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(p.h_rw, rw_s, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st);
            }
        }

        cudaEventRecord(ep_ev_ready_, st);

        static const bool ep_bf16_pull = []() {
            const char* e = std::getenv("MISTRAL5_EP_BF16_PULL");
            return !e || std::atoi(e) != 0;
        }();
        // Launch all active peer cards that hold experts in layer `l` concurrently.
        for (size_t c = 0; c < ep_peers_.size(); ++c) {
            PeerEp& p = ep_peers_[c];
            if (!p.active || !p.has_layer[(size_t) l]) continue;
            cudaSetDevice(p.dev);
            cudaStreamWaitEvent(p.st, ep_ev_ready_, 0);
            if (p.use_mmq) {
                const int M = p.mmq_m[(size_t) l];
                if (p.p2p) {
                    if (ep_peer_mmq_quant) {
                        cudaMemcpyPeerAsync(p.out, p.dev, ep_lat_src_ + (size_t) r0 * LT, main_dev,
                                            (size_t) n * LT * sizeof(float), p.st);
                        mmq::quantize(p.out, nullptr, p.xq_src, kTypeMxfp4, LT, LT, n, p.st);
                    } else {
                        cudaMemcpyPeerAsync(p.xq_src, p.dev, ep_q8_main_, main_dev, q8_n_bytes, p.st);
                    }
                    cudaMemcpyPeerAsync(p.ids, p.dev, ids_s, main_dev, (size_t) pairs * 4, p.st);
                    cudaMemcpyPeerAsync(p.rw, p.dev, rw_s, main_dev, (size_t) pairs * 4, p.st);
                } else {
                    cudaMemcpyAsync(p.xq_src, p.h_q8, q8_n_bytes, cudaMemcpyHostToDevice, p.st);
                    cudaMemcpyAsync(p.ids, p.h_ids, (size_t) pairs * 4, cudaMemcpyHostToDevice, p.st);
                    cudaMemcpyAsync(p.rw, p.h_rw, (size_t) pairs * 4, cudaMemcpyHostToDevice, p.st);
                }
                map_local_ids(p.ids, p.local_map + (size_t) l * NE, p.ids_filt, pairs, p.st);
                bk::moe_sort(p.ids_filt, n, k, M, p.eb.sort_scr, p.eb.bounds, p.eb.tok, p.eb.dst, nullptr, p.st);
                mmq::gather_q8_bounded(p.xq_src, n, p.eb.tok, p.eb.bounds + M, p.xq_lat, pairs, LT, p.st);
                const int64_t opt_r = std::max<int64_t>(16, std::min<int64_t>(n, (int64_t) pairs / std::max(NE, 1) * 2));
                const size_t ptr_base = (size_t) l * p.mmq_max_m;
                for (int g0 = 0; g0 < M; g0 += 32) {
                    const int gn = std::min(32, M - g0);
                    mmq::Product up;
                    up.type = kTypeMxfp4;
                    up.w_rows = F;
                    up.w_cols = LT;
                    up.n = gn;
                    up.xq = p.xq_lat;
                    up.bounds = p.eb.bounds + g0;
                    up.ids = p.iota;
                    up.total_rows = pairs;
                    up.max_rows = n;
                    up.opt_rows = opt_r;
                    up.dst = p.up_f32;
                    up.ld_dst = F;
                    up.w_ptrs = p.up_ptrs + ptr_base + g0;
                    p.mmq_ctx->run(up, p.st);
                }
                mmq::relu2_clamped_quantize(p.up_f32, p.eb.xq_h, kTypeMxfp4, pairs, p.eb.bounds + M, F, g.clamp, p.st);
                for (int g0 = 0; g0 < M; g0 += 32) {
                    const int gn = std::min(32, M - g0);
                    mmq::Product dn;
                    dn.type = kTypeMxfp4;
                    dn.w_rows = LT;
                    dn.w_cols = F;
                    dn.n = gn;
                    dn.xq = p.eb.xq_h;
                    dn.bounds = p.eb.bounds + g0;
                    dn.ids = p.eb.dst;
                    dn.total_rows = pairs;
                    dn.max_rows = n;
                    dn.opt_rows = opt_r;
                    dn.dst = p.out;
                    dn.ld_dst = LT;
                    dn.w_ptrs = p.dn_ptrs + ptr_base + g0;
                    p.mmq_ctx->run(dn, p.st);
                }
                weighted_sum_masked_bf16(p.out, p.rw, p.ids_filt, n, k, LT, reinterpret_cast<uint16_t*>(p.part), p.st);
                if (!p.p2p) {
                    cudaMemcpyAsync(p.h_part, p.part, (size_t) n * LT * sizeof(uint16_t), cudaMemcpyDeviceToHost, p.st);
                }
            } else {
                cudaMemcpyPeerAsync(p.xq_lat, p.dev, xq_slice, main_dev, xq_bytes, p.st);
                cudaMemcpyPeerAsync(p.ids, p.dev, ids_s, main_dev, (size_t) pairs * 4, p.st);
                cudaMemcpyPeerAsync(p.rw, p.dev, rw_s, main_dev, (size_t) pairs * 4, p.st);
                filter_owner_ids(p.ids, p.mask + (size_t) l * NE, (uint8_t) (c + 1), p.ids_filt, pairs, p.st);
                expert_products(g, p.eb, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                                reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE), p.xq_lat, n,
                                p.ids_filt, n, (int64_t) pairs, p.out, p.st, m_.tier() && m_.tier()->peer_sparse_down(c));
                if (ep_bf16_pull) {
                    weighted_sum_masked_bf16(p.out, p.rw, p.ids_filt, n, k, LT, reinterpret_cast<uint16_t*>(p.part), p.st);
                } else {
                    weighted_sum_masked(p.out, p.rw, p.ids_filt, n, k, LT, p.part, p.st);
                    cudaMemcpyPeerAsync(p.part_main, main_dev, p.part, p.dev, (size_t) n * LT * 4, p.st);
                }
            }
            cudaEventRecord(p.ev_done, p.st);
        }
        cudaSetDevice(main_dev);

        // Concurrently run Rank 0's local + RAM-staged experts for this slice.
        filter_owner_ids(ids_s, ep_mask_ + (size_t) l * NE, 0, ep_ids_main_, pairs, st);
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_slice, n,
                        ep_ids_main_, n, (int64_t) pairs, out, st, colmajor_dn);
        weighted_sum_masked(out, rw_s, ep_ids_main_, n, k, LT, ep_part_main_ + (size_t) r0 * LT, st);

        // Join all peer cards' weighted [n][LT] partial sums onto Rank 0's sum.
        for (size_t c = 0; c < ep_peers_.size(); ++c) {
            PeerEp& p = ep_peers_[c];
            if (!p.active || !p.has_layer[(size_t) l]) continue;
            cudaStreamWaitEvent(st, p.ev_done, 0);
            if (p.use_mmq) {
                if (p.p2p) {
                    cudaMemcpyPeerAsync(p.part_main, main_dev, p.part, p.dev, (size_t) n * LT * sizeof(uint16_t), st);
                } else {
                    cudaMemcpyAsync(p.part_main, p.h_part, (size_t) n * LT * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
                }
                add_bf16_to_f32_inplace(ep_part_main_ + (size_t) r0 * LT,
                                        reinterpret_cast<const uint16_t*>(p.part_main), (int64_t) n * LT, st);
            } else if (ep_bf16_pull) {
                cudaMemcpyPeerAsync(p.part_main, main_dev, p.part, p.dev, (size_t) n * LT * sizeof(uint16_t), st);
                add_bf16_to_f32_inplace(ep_part_main_ + (size_t) r0 * LT,
                                        reinterpret_cast<const uint16_t*>(p.part_main), (int64_t) n * LT, st);
            } else {
                add_f32_inplace(ep_part_main_ + (size_t) r0 * LT, p.part_main, (int64_t) n * LT, st);
            }
        }
    }

    if (staging_ && !hold_) {
        cudaEventRecord(done_[l & 1], st);
        std::string ierr;
        if (l + 2 < g.n_moe && !issue(l + 2, rows, ierr)) throw std::runtime_error(ierr);
    }
    return true;
}

bool PromptPath::experts_ep_finish(int rows, const float* norm, float eps, float* latn, cudaStream_t st) {
    if (!peer_ep_) return false;
    rms_norm_rows(ep_part_main_, rows, m_.geo().n_latent, norm, eps, latn, st);
    return true;
}

TpWork& PromptPath::tp_work(int r) { return tp_[r].w; }

void PromptPath::tp_stage_tokens(int r, int rows, cudaStream_t st) {
    TpWork& tw = tp_[r].w;
    cudaMemcpyAsync(tw.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(tw.io + tw.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    if (tp_[r].staged) cudaEventRecord(tp_[r].staged, st);
}

void PromptPath::tp_plan_rows(int r, int rows, cudaStream_t st) {
    TpPrompt& tp = tp_[r];
    if (rows == tp.plan_rows) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(tp.bounds1, b, 8, cudaMemcpyHostToDevice, st);
    mx::plan_blocks(tp.bounds1, 1, tp.blk1, st);
    tp.plan_rows = rows;
}

void PromptPath::tp_mx8(int r, const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    TpPrompt& tp = tp_[r];
    tp_plan_rows(r, rows, st);
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, tp.xq, st);
    mx::Product p;
    p.base = m.w, p.w_rows = m.rows, p.w_cols = m.K, p.n = 1;
    p.act = tp.xq, p.act_rows = rows;
    p.bounds = tp.bounds1, p.blk_off = tp.blk1, p.blocks = mx::max_blocks(rows, 1);
    p.dst = y, p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::tp_mlp(int r, const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    TpPrompt& tp = tp_[r];
    tp_plan_rows(r, rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, tp.xq, st);
    mx::Product u;
    u.base = up.w, u.w_rows = up.rows, u.w_cols = up.K, u.n = 1;
    u.act = tp.xq, u.act_rows = rows;
    u.bounds = tp.bounds1, u.blk_off = tp.blk1, u.blocks = mx::max_blocks(rows, 1);
    u.relu2_act = tp.xq_h, u.relu2_rows = rows, u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d;
    d.base = down.w, d.w_rows = down.rows, d.w_cols = down.K, d.n = 1;
    d.act = tp.xq_h, d.act_rows = rows;
    d.bounds = tp.bounds1, d.blk_off = tp.blk1, d.blocks = mx::max_blocks(rows, 1);
    d.dst = y, d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::tp_bf16(int r, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                         cudaStream_t st) {
    TpPrompt& tp = tp_[r];
    bk::f32_to_bf16_bulk(x, tp.xb, (int64_t) rows * K, st);
    tp_bf16_xb(r, w, n_out, K, rows, y, ld_y, st);
}

void PromptPath::tp_bf16_xb(int r, const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y,
                            cudaStream_t st) {
    TpPrompt& tp = tp_[r];
    const cublasHandle_t h = (cublasHandle_t) tp.blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, tp.blas_ws, kTpBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          tp.xb, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 tp prompt bf16: cuBLAS status " + std::to_string((int) e));
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
