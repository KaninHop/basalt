// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/verdict.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <cstdlib>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

bool tp_prof_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("MISTRAL5_TP_PROFILE");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

bool tp_dma_topk() {
    static const bool v = []() {
        const char* e = std::getenv("MISTRAL5_TP_DMA_TOPK");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

bool tp_dist_topk() {
    static const bool v = []() {
        const char* e = std::getenv("MISTRAL5_TP_DIST_TOPK");
        return !e || std::atoi(e) != 0;
    }();
    return v;
}

bool tp_async_route() {
    static const bool v = []() {
        const char* e = std::getenv("MISTRAL5_TP_ASYNC_ROUTE");
        return !e || std::atoi(e) != 0;
    }();
    return v;
}

bool is_identity_prefix(const std::vector<int>& rows) {
    for (size_t j = 0; j < rows.size(); ++j)
        if (rows[j] != (int) j) return false;
    return true;
}

void compact_rows_f32(const float* src, float* dst, const std::vector<int>& rows, int64_t width, cudaStream_t st) {
    const size_t n = rows.size();
    for (size_t k = 0; k < n;) {
        size_t end = k + 1;
        while (end < n && rows[end] == rows[end - 1] + 1) ++end;
        const size_t len = end - k;
        cudaMemcpyAsync(dst + k * (size_t) width, src + (size_t) rows[k] * (size_t) width,
                        len * (size_t) width * sizeof(float), cudaMemcpyDeviceToDevice, st);
        k = end;
    }
}

// Strict-increasing rows[j] >= j guarantees backward D2D copies never clobber unread sources.
void scatter_rows_f32_inplace(float* buf, const std::vector<int>& rows, int64_t width, cudaStream_t st) {
    for (int j = (int) rows.size() - 1; j >= 0; --j) {
        if (rows[(size_t) j] != j) {
            cudaMemcpyAsync(buf + (size_t) rows[(size_t) j] * (size_t) width, buf + (size_t) j * (size_t) width,
                            (size_t) width * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
    }
}

bool tp_overlap_sh() {
    static const bool v = []() {
        const char* e = std::getenv("MISTRAL5_TP_OVERLAP_SH");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

int tp_tile_rows() {
    static const int v = []() {
        const char* e = std::getenv("MISTRAL5_TP_TILE");
        int t = e ? std::atoi(e) : TpAllReduce::kLseTileRows;
        if (t <= 0) t = TpAllReduce::kLseTileRows;
        if (t > TpAllReduce::kLseTileRows) t = TpAllReduce::kLseTileRows;
        return t;
    }();
    return v;
}

enum TpPhase {
    kTpGdpComp = 0,
    kTpGdpAr,
    kTpMlpComp,
    kTpMlpAr,
    kTpSdsaQkvAg,
    kTpSdsaScoreTopk,
    kTpSdsaMerge,
    kTpSdsaAttendLse,
    kTpSdsaOutGemm,
    kTpSdsaOutAr,
    kTpMoeRoute,
    kTpSharedExp,
    kTpMoeWaitFinish,
    kTpMoeAr,
    kTpHead,
    kTpPhaseCount
};

struct TpChunkProf {
    bool active = false;
    int dev = 0;
    cudaStream_t st = nullptr;
    std::vector<cudaEvent_t> evs;
    std::vector<std::pair<int, size_t>> spans;
    size_t used = 0;
    size_t total_s = 0, total_e = 0;
    TpArProf ar_gdp, ar_sdsa, ar_moe;

    cudaEvent_t take() {
        if (used >= evs.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            evs.push_back(e);
        }
        return evs[used++];
    }
    void begin(int dev0, cudaStream_t s0) {
        active = true;
        dev = dev0;
        st = s0;
        used = 0;
        spans.clear();
        ar_gdp = TpArProf{};
        ar_sdsa = TpArProf{};
        ar_moe = TpArProf{};
        cudaSetDevice(dev);
        total_s = used;
        cudaEventRecord(take(), st);
    }
    size_t mark_start() {
        if (!active) return 0;
        cudaSetDevice(dev);
        const size_t idx = used;
        cudaEventRecord(take(), st);
        return idx;
    }
    void mark_end(TpPhase p, size_t s_idx) {
        if (!active) return;
        cudaSetDevice(dev);
        cudaEventRecord(take(), st);
        spans.push_back({(int) p, s_idx});
    }
    void finish(int rows, int64_t keys, TpAllReduce* ar = nullptr) {
        if (!active) return;
        cudaSetDevice(dev);
        total_e = used;
        cudaEventRecord(take(), st);
        cudaStreamSynchronize(st);
        if (ar) ar->flush_prof();
        float tot_ms = 0.f;
        cudaEventElapsedTime(&tot_ms, evs[total_s], evs[total_e]);
        double ms[kTpPhaseCount] = {};
        for (const auto& sp : spans) {
            float dt = 0.f;
            cudaEventElapsedTime(&dt, evs[sp.second], evs[sp.second + 1]);
            ms[sp.first] += (double) dt;
        }
        static const char* kNames[kTpPhaseCount] = {
            "gdp_comp", "gdp_ar", "mlp_comp", "mlp_ar",
            "sdsa_qkv_ag", "sdsa_score_topk", "sdsa_merge", "sdsa_attend_lse", "sdsa_out_gemm", "sdsa_out_ar",
            "moe_route", "shared_exp", "moe_wait_finish", "moe_ar", "head"
        };
        std::ostringstream profile;
        profile << std::fixed << std::setprecision(1) << "TP_PROF chunk rows=" << rows << " keys=" << keys
                << " total=" << tot_ms << "ms";
        for (int i = 0; i < kTpPhaseCount; ++i)
            if (ms[i] > 0.0) profile << " | " << kNames[i] << "=" << ms[i];
        basalt::log::info("basalt mistral5", "%s", profile.str().c_str());
        if (ar_gdp.calls || ar_sdsa.calls || ar_moe.calls) {
            basalt::log::info("basalt mistral5",
                         "TP_PROF_AR gdp(n=%d wld=%.1f pk=%.1f rw0=%.1f rs=%.1f ag=%.1f unp=%.1f)"
                         " sdsa(n=%d wld=%.1f pk=%.1f rw0=%.1f rs=%.1f ag=%.1f unp=%.1f)"
                         " moe(n=%d wld=%.1f pk=%.1f rw0=%.1f rs=%.1f ag=%.1f unp=%.1f)",
                         ar_gdp.calls, ar_gdp.wait_ldone_ms, ar_gdp.pack_ms, ar_gdp.rs_wait0_ms, ar_gdp.rs_body_ms, ar_gdp.ag_body_ms, ar_gdp.unpack_ms,
                         ar_sdsa.calls, ar_sdsa.wait_ldone_ms, ar_sdsa.pack_ms, ar_sdsa.rs_wait0_ms, ar_sdsa.rs_body_ms, ar_sdsa.ag_body_ms, ar_sdsa.unpack_ms,
                         ar_moe.calls, ar_moe.wait_ldone_ms, ar_moe.pack_ms, ar_moe.rs_wait0_ms, ar_moe.rs_body_ms, ar_moe.ag_body_ms, ar_moe.unpack_ms);
        }
        active = false;
    }
};

TpChunkProf g_tp_prof;

}  // namespace

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 3 * w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    adapted_ = adapter_ >= 0;
    if (adapted_) std::fill_n(io + 2 * w.R, rows, adapter_);
    cudaMemcpyAsync(w.io, io, (size_t) (adapted_ ? 3 : 2) * w.R * 4, cudaMemcpyHostToDevice, stream_);
    const int N = m_.tp_size();
    if (N > 1 && &w == &w_ && m_.tp_solo_graph()) {
        void* vst[TpAllReduce::kMaxRanks] = {stream_};
        const bool copy_tok = m_.embedding_host();
        const bool copy_pos = m_.tp_sdsa_sharded();
        for (int r = 1; r < N; ++r) {
            vst[r] = m_.tp_stream(r);
            if (copy_tok || copy_pos) {
                cudaSetDevice(m_.tp_dev(r));
                TpWork& tw = m_.batch().tp_solo[r];
                const cudaStream_t st = m_.tp_stream(r);
                if (copy_tok) cudaMemcpyAsync(tw.io, io, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
                if (copy_pos) cudaMemcpyAsync(tw.io + tw.R, io + w.R, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
            }
        }
        if (copy_tok || copy_pos) cudaSetDevice(m_.device());
        m_.tp_ar()->sync_peers_to_rank0(vst);
    }
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead,
                      bool tp_greedy) {
    tp_greedy_compact_ = false;
    tp_greedy_row0_ = -1;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        const int N = m_.tp_size();
        if (N > 1) {
            const int E = g_.n_embd;
            const int slot = (int) ((stage_n_ - 1) % kStage);
            const int32_t* io_src = io_h_ + (size_t) slot * 3 * w_.R;
            if (!embeds && !verdict_on_ && m_.tp_solo_graph()) {
                const auto launch_tp_solo = [&](bool graph_wrap) {
                    void* vst[TpAllReduce::kMaxRanks] = {stream_};
                    for (int r = 1; r < N; ++r) vst[r] = m_.tp_stream(r);
                    if (graph_wrap) m_.tp_ar()->sync_rank0_to_peers(vst);
                    embed_streams(m_.embedding(), w_.io, rows, E, w_.streams, stream_);
                    if (m_.embedding_host()) {
                        for (int r = 1; r < N; ++r) {
                            cudaSetDevice(m_.tp_dev(r));
                            TpWork& tw = m_.batch().tp_solo[r];
                            embed_streams(m_.embedding(), tw.io, rows, E, tw.streams, m_.tp_stream(r));
                        }
                        cudaSetDevice(m_.device());
                    } else {
                        float* dsts[TpAllReduce::kMaxRanks] = {};
                        for (int r = 1; r < N; ++r) dsts[r] = m_.batch().tp_solo[r].streams;
                        m_.tp_ar()->broadcast(w_.streams, dsts, vst, (int64_t) rows * kStreams * E);
                    }
                    body_tp(w_, rows, head, keys, true, -1, tp_greedy);
                    if (graph_wrap) {
                        m_.tp_ar()->sync_peers_to_rank0(vst);
                        cudaSetDevice(m_.device());
                    }
                };
                const uint64_t key = ((uint64_t) keys << 17) | ((uint64_t) (dwm_on_ ? 1 : 0) << 16) |
                                     ((uint64_t) head << 8) | (uint64_t) rows;
                auto it = graphs_.find(key);
                if (it != graphs_.end()) {
                    ok = it->second.launch(stream_, err);
                } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {
                    launch_tp_solo(false);
                } else {
                    core::CapturedGraph gr;
                    const auto end_active_capture = [&]() {
                        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(stream_, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                            cudaGraph_t dropped = nullptr;
                            cudaStreamEndCapture(stream_, &dropped);
                            if (dropped) cudaGraphDestroy(dropped);
                        }
                    };
                    m_.tp_ar()->reset_capture_steps();
                    ok = gr.begin(stream_, err);
                    if (ok) {
                        try {
                            launch_tp_solo(true);
                        } catch (...) {
                            end_active_capture();
                            m_.tp_ar()->reset_capture_steps();
                            throw;
                        }
                        const cudaError_t body_err = cudaGetLastError();
                        if (body_err != cudaSuccess) {
                            end_active_capture();
                            err = std::string("TP capture body: ") + cudaGetErrorString(body_err);
                            ok = false;
                        } else {
                            ok = gr.end(stream_, err);
                            if (!ok) end_active_capture();
                        }
                    }
                    m_.tp_ar()->reset_capture_steps();
                    if (ok) {
                        static bool noted = false;
                        if (!noted) {
                            noted = true;
                            basalt::log::info("mistral5", "TP=%d solo decode graph captured (%zu nodes, rows=%d, keys=%lld)",
                                              N, gr.nodes(), rows, (long long) keys);
                        }
                        auto inserted = graphs_.emplace(key, std::move(gr)).first;
                        ok = inserted->second.launch(stream_, err);
                    } else {
                        static bool warned = false;
                        if (!warned) {
                            warned = true;
                            basalt::log::warn("mistral5", "TP=%d solo decode graph capture failed (%s); falling back to eager",
                                              N, err.c_str());
                        }
                        (void) cudaGetLastError();
                        err.clear();
                        if (gr.status() == cudaErrorMemoryAllocation) graphs_.clear();
                        nocapture_.insert(key);
                        launch_tp_solo(false);
                        ok = true;
                    }
                }
            } else {
                // Default non-spinning eager TP path (MISTRAL5_TP_GRAPH=1 enables experimental multi-GPU CUDA graphs).
                if (embeds) {
                    float* dsts[TpAllReduce::kMaxRanks] = {};
                    void* vst[TpAllReduce::kMaxRanks] = {stream_};
                    replicate_streams(embeds, rows, E, w_.streams, stream_);
                    for (int r = 1; r < N; ++r) {
                        dsts[r] = m_.batch().tp_solo[r].hn;
                        vst[r] = m_.tp_stream(r);
                    }
                    m_.tp_ar()->broadcast(embeds, dsts, vst, (int64_t) rows * E);
                    for (int r = 1; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        if (m_.tp_sdsa_sharded()) {
                            TpWork& tw = m_.batch().tp_solo[r];
                            cudaMemcpyAsync(tw.io + tw.R, io_src + w_.R, (size_t) rows * 4, cudaMemcpyHostToDevice, m_.tp_stream(r));
                        }
                        replicate_streams(dsts[r], rows, E, m_.batch().tp_solo[r].streams, m_.tp_stream(r));
                    }
                    cudaSetDevice(m_.device());
                } else if (m_.embedding_host()) {
                    embed_streams(m_.embedding(), w_.io, rows, E, w_.streams, stream_);
                    for (int r = 1; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        TpWork& tw = m_.batch().tp_solo[r];
                        const cudaStream_t st = m_.tp_stream(r);
                        cudaMemcpyAsync(tw.io, io_src, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
                        if (m_.tp_sdsa_sharded())
                            cudaMemcpyAsync(tw.io + tw.R, io_src + w_.R, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
                        embed_streams(m_.embedding(), tw.io, rows, E, tw.streams, st);
                    }
                    cudaSetDevice(m_.device());
                } else {
                    embed_streams(m_.embedding(), w_.io, rows, E, w_.streams, stream_);
                    float* dsts[TpAllReduce::kMaxRanks] = {};
                    void* vst[TpAllReduce::kMaxRanks] = {stream_};
                    for (int r = 1; r < N; ++r) {
                        dsts[r] = m_.batch().tp_solo[r].streams;
                        vst[r] = m_.tp_stream(r);
                    }
                    m_.tp_ar()->broadcast(w_.streams, dsts, vst, (int64_t) rows * kStreams * E);
                    if (m_.tp_sdsa_sharded()) {
                        for (int r = 1; r < N; ++r) {
                            cudaSetDevice(m_.tp_dev(r));
                            TpWork& tw = m_.batch().tp_solo[r];
                            cudaMemcpyAsync(tw.io + tw.R, io_src + w_.R, (size_t) rows * 4, cudaMemcpyHostToDevice, m_.tp_stream(r));
                        }
                        cudaSetDevice(m_.device());
                    }
                }
                body_tp(w_, rows, head, keys, true, -1, tp_greedy);
            }
        } else if (embeds || verdict_on_) {
            if (embeds) replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            else embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
            const uint64_t key = single_window_graph_key(keys, ex->all_on_card(), head, rows, vhead, adapted_, dwm_on_);
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
            } else {
                // Keep only the active keys bucket's captured graphs so dead past buckets never pin VRAM.
                bool stale_bucket = false;
                for (const auto& kv : graphs_)
                    if (single_window_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
                if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    using Priority = core::CapturedGraph::Priority;
                    ok = gr.end(stream_, err, Priority::Captured) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    (void) cudaStreamSynchronize(stream_);
                    evict_graphs();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (ok) ok = check(err);
    ex->issue_copies();
    ex->end_window(rows, stream_);
    head_exact_ = head == 0 || (m_.tp_size() > 1 ? !tp_greedy_compact_ : !vhead);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

bool Session::touched(const Work& w, At at) const {
    if (layer_ < 0) return false;
    const int place = place_of(layer_, at);
    return w.prompt ? adapter_ >= 0 && m_.adapters()->host(place, adapter_) != nullptr : adapted_ && m_.adapters()->touches(place);
}

void Session::adapt(const Work& w, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x, int rows, float* z,
                    adapter::Num x_num) {
    if (layer_ < 0) return;
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(layer_, at), y, ld});
    const bool streams = to.begin()->first == At::Stream;   // each row's, one after another
    if (streams) rows *= kStreams;
    if (w.prompt) adapter::chunk(*m_.adapters(), m_.device(), adapter_, steps, x, x_num, adapter::Num::F32, rows, z, stream_);
    else if (adapted_)
        adapter::window(*m_.adapters(), m_.device(), steps, x, x_num, adapter::Num::F32, rows, w.io + 2 * w.R, z, stream_, streams ? kStreams : 1);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (x) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    if (rows == 32 && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), stream_))
        return;
    if (m.paired) {
        if (rows > 32) throw std::runtime_error("mistral5 decode: paired MXFP8 weight exceeds 32 rows");
        bk::native_mxfp8_paired_mmvq(m.w, w.xq, y, (int) m.K, rows, stream_);
        return;
    }
    if (rows > kRows && w.xp) {   // a batch window of more than one tile of columns: one pass over the activations, then the product reads them packed
        bk::native_mxfp8_pack_act(w.xq, w.xp, (int) m.K, rows, stream_);
        bk::native_mxfp8_mmvq_packed(m.w, w.xp, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (work.prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, size_t bi, bool verdict_any) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool batch = !segs_.empty();
    const bool is_v38 = verdict_any && (int) bi == m_.verdict().bi_38_gdp;
    const bool is_v39 = verdict_any && (int) bi == m_.verdict().bi_39_gdp;
    const uint8_t* vmask = batch ? m_.batch().row_verdict[0] : nullptr;
    const int stride = rows > kRows ? kSoloRows : kRows;
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * stride * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    if (w.prompt_rows(rows)) {
        prompt_->gdp_input(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows, w.proj, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, xq ? nullptr : w.xa, rows, w.proj);
        if (is_v38 || is_v39) {
            const VerdictRankWeights& vr = m_.verdict().rank[0];
            BatchScratch& bs = m_.batch();
            verdict_lora_a(w.xa, is_v38 ? vr.qkv38_a : vr.qkv39_a, rows, E, kVerdictRank, bs.verdict_tmp[0], false,
                           vmask, stream_);
            verdict_lora_b_add(bs.verdict_tmp[0], is_v38 ? vr.qkv38_b : vr.qkv39_b, rows, (int) P, kVerdictRank,
                               kVerdictMult, w.proj, P, vmask, stream_);
        }
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
          w.ad_z, w.prompt_rows(rows) ? adapter::Num::BF16 : adapter::Num::F32);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * stride * cc;
            float* conv = rec_conv_ + (size_t) b.state * stride * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else if (w.prompt_rows(rows) && rows >= s.conv - 1) {
        static const bool tc_on = [] {
            const char* e = std::getenv("MISTRAL5_GDP_SCAN_TC");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        void* tc_scr = nullptr;
        size_t tc_scr_bytes = 0;
        if (tc_on && s.n == 3 && w.xa && w.go == w.xa) {
            const size_t go_bytes =
                (size_t) w.R * (size_t) std::max<int64_t>(s.out_cols(), (int64_t) g_.idx_heads * g_.idx_dim) * sizeof(float);
            const uintptr_t xa0 = reinterpret_cast<uintptr_t>(w.xa);
            const uintptr_t gap0 = (xa0 + go_bytes + 15u) & ~(uintptr_t) 15u;
            const uintptr_t xa_end = xa0 + (size_t) w.R * (size_t) E * sizeof(float);
            const uintptr_t ab0 = reinterpret_cast<uintptr_t>(ab);
            const uintptr_t gap1 = (ab0 >= xa0 && ab0 < xa_end) ? ab0 : xa_end;
            if (gap1 > gap0) {
                tc_scr = reinterpret_cast<void*>(gap0);
                tc_scr_bytes = (size_t) (gap1 - gap0);
            }
        }
        if (tc_scr) {
            if (scan_fork_ >= 0) experts_beside(w, rows);
            gdp_scan_tc(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_, tc_scr, tc_scr_bytes, false);
        } else {
            gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
            if (scan_fork_ >= 0) experts_beside(w, rows);   // the recurrence is narrow: the routed experts fill the rest of the card
            gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
        }
    } else {
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, nullptr, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
        gdp_gram(w.conv, cc, ab, lab, rows, s, stream_);
        if (scan_fork_ >= 0) experts_beside(w, rows);   // the recurrence is narrow: the routed experts fill the rest of the card
        gdp_scan_prompt(w.conv, cc, ab, lab, st, st, rows, s, w.go, stream_);
    }
    const bool chunk = w.prompt_rows(rows);
    const bool want_go = is_v38 || is_v39 || touched(w, At::Out);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s,
                  (is_v38 || is_v39) ? m_.batch().verdict_gn[0] : (want_go ? w.go : nullptr),
                  chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    mx8(w, b.gdp.out, nullptr, rows, w.upd);
    if (is_v38 || is_v39) {
        const VerdictRankWeights& vr = m_.verdict().rank[0];
        BatchScratch& bs = m_.batch();
        const int oh = (int) s.out_cols();
        verdict_lora_a(bs.verdict_gn[0], is_v38 ? vr.o38_a : vr.o39_a, rows, oh, kVerdictRank, bs.verdict_tmp[0], false,
                       vmask, stream_);
        if (is_v38) {
            verdict_lora_a(bs.verdict_r38, vr.o38_a_skip, rows, 3 * E, kVerdictRank, bs.verdict_tmp[0], true, vmask,
                           stream_);
        }
        verdict_lora_b_add(bs.verdict_tmp[0], is_v38 ? vr.o38_b : vr.o39_b, rows, E, kVerdictRank, kVerdictMult, w.upd,
                           E, vmask, stream_);
    }
    adapt(w, {{At::Out, w.upd}}, E, w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, kv_rows = 2LL * g_.head_dim, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    const bool mx_slice = keys_only && !w.prompt && rows <= kRows && !s.qkv.paired &&
                          s.qkv.K % 128 == 0 && qd % 16 == 0 && s.qkv.rows == qd + kv_rows && kv_rows % 16 == 0;
    const int64_t ld = mx_slice ? kv_rows : s.qkv.rows;
    const int64_t k_off = mx_slice ? 0 : qd;
    if (mx_slice) {
        Mx8 kv = s.qkv;
        kv.w += static_cast<size_t>(qd) * static_cast<size_t>(kv.K / 128) * 132u;
        kv.rows = kv_rows;
        mx8(w, kv, xq ? nullptr : x, rows, w.proj);
        adapt(w, {{At::K, w.proj}, {At::V, w.proj + g_.head_dim}}, ld, x, rows, w.ad_z);
    } else {
        mx8(w, s.qkv, xq ? nullptr : x, rows, w.proj);
        adapt(w, {{At::Q, w.proj}, {At::K, w.proj + qd}, {At::V, w.proj + qd + g_.head_dim}}, ld, x, rows, w.ad_z);
    }
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        const float* key = w.proj + (size_t) r0 * ld + k_off;
        kv_store(key, key + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else {   // every segment's rows in one launch each, each row to its own session's cache (the batch's row tables)
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        const size_t li = (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap;
        kv_store_rows(w.proj + k_off, w.proj + k_off + g_.head_dim, ld, pos, rows, m_.batch().row_kv + li, c0, stream_);
        idx_prepare_rows(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, H, head_scale, m_.batch().row_ik + li, c0,
                         w.qf, w.qw, stream_);
    }
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, int64_t prompt_end) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !w.prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const bool rows_f32 = !use_q8 || touched(w, At::Out);   // an adapter's step reads the attention's rows, not their codes
    const auto window_attend = [&](int r0, int n, const SdsaCache& sc, int64_t kb, const uint8_t* const* row_kv) {
        const float* q = w.proj + (size_t) r0 * ld;
        if (rows_f32)
            sdsa_attend(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr, w.att + (size_t) r0 * qd, stream_, row_kv);
        else
            sdsa_attend_q8_1(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr,
                             static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_, row_kv);
    };
    float* att = w.att;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        uint32_t* k_panels = nullptr;
        float* q_panels = nullptr;
        const int64_t pos_end = std::min(kb, backed_);
        float* scores = w.scores;
        bool screen = false;
        if (!use_q8 && prompt_ && row0 == 0 && segs_.empty() && &w == &prompt_->work()) {
            // Only QKV remains live in the projection after idx_prepare. Lay out attention just past
            // QKV, followed by a whole score panel for retries, then the packed keys and queries.
            const int64_t width = g_.gdp.conv_cols() + g_.gdp.out_cols();
            const int64_t spare = (int64_t) w.R * (width - ld - qd) - 32 * kb;
            screen = (kb == (1 << 20) || (kb == (1 << 19) && w.pass >= 128)) &&
                     prompt_end <= pos_end && prompt_end - nrows >= kb / 2 &&
                     nrows >= 2048 && nrows % 32 == 0 && w.pass >= 32 && H == 4 && g_.idx_dim == kIdxDim &&
                     g_.top_k == 2048 && m_.slots() == 1 && !m_.experts()->peer() && spare > 0 &&
                     (size_t) spare * sizeof(float) >= idx_panel_key_bytes((int) prompt_end) + idx_panel_query_bytes(nrows);
            if (screen) {
                att = w.proj + w.R * ld;
                scores = att + w.R * qd;
                k_panels = reinterpret_cast<uint32_t*>(scores + 32 * kb);
                q_panels = reinterpret_cast<float*>(k_panels + idx_panel_key_bytes((int) prompt_end) / sizeof(*k_panels));
                idx_panels(sc, (int) prompt_end, w.qf, nrows, k_panels, q_panels, stream_);
            } else {
                prompt_->prepare_idx_panels(sc, pos_end, w.qf, nrows, H, k_panels, q_panels, stream_);
            }
        }
        const int nr_panel = (nrows / 32) * 32;
        const int limit = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        const int pass = screen ? 32 : !use_q8 && nrows > limit ? sdsa_pass_rows(limit, stream_) : limit;
        // A prompt chunk's passes pick into w.sel side by side (it holds w.pass rows) and one attention takes the group: a
        // launch of one pass's rows (few of them deep into a long prompt) leaves most of the card idle.
        const int group = use_q8 ? pass : std::max(pass, w.pass / pass * pass);
        for (int g0 = row0; g0 < row0 + nrows; g0 += group) {
            const int gn = std::min(group, row0 + nrows - g0);
            for (int r0 = g0, n = 0; r0 < g0 + gn; r0 += n) {
                n = std::min(pass, g0 + gn - r0);
                int32_t* selected = w.sel + (size_t) (r0 - g0) * g_.top_k;
                if (screen) {
                    // Group complete panels inside one attention launch. A declined group
                    // falls back to one ordinary pass, which always fits the score buffer.
                    const int take = g0 + gn - r0 >= 128 ? 128 : n;
                    if (idx_panel_select(q_panels + (size_t) r0 * kIdxDim, w.qw + (size_t) r0 * H,
                                         pos + r0, k_panels, take, (int) (prompt_end - nrows + r0 + take),
                                         scores, (int) kb, selected, w.top_scr, stream_)) {
                        n = take;
                        continue;
                    }
                }
                const int lead = (k_panels && q_panels) ? std::min(n, (32 - (r0 & 31)) & 31) : n;
                const int p_off = r0 + lead;
                const int n_panel = (k_panels && q_panels && p_off < nr_panel)
                                        ? (std::min(n - lead, nr_panel - p_off) / 32) * 32
                                        : 0;
                if (n_panel > 0) {
                    if (lead > 0)
                        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, lead, H, g_.top_k,
                                   sc, kb, scores, kb, stream_);
                    idx_panel_scores(q_panels + (size_t) p_off * g_.idx_dim, w.qw + (size_t) p_off * H, pos + p_off,
                                     n_panel, g_.top_k, k_panels, (int) pos_end, scores + (size_t) lead * kb, kb, stream_);
                    const int done = lead + n_panel;
                    if (done < n)
                        idx_scores(w.qf + (size_t) (r0 + done) * H * g_.idx_dim, w.qw + (size_t) (r0 + done) * H,
                                   pos + r0 + done, n - done, H, g_.top_k, sc, kb, scores + (size_t) done * kb, kb,
                                   stream_);
                } else {
                    idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc,
                               kb, scores, kb, stream_);
                }
                idx_topk(scores, kb, pos + r0, n, g_.top_k, kb, selected, w.top_scr, stream_);
                if (use_q8) window_attend(r0, n, sc, kb, nullptr);
            }
            if (!use_q8)   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, sc,
                                 att + (size_t) g0 * qd, stream_);
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, stream_);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     stream_);
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        window_attend(0, rows, c0, most, m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    mx8(w, s.out, rows_f32 ? att : nullptr, rows, out);
    adapt(w, {{At::Out, out}}, g_.n_embd, att, rows, w.ad_z);
    adapt(w, {{At::OutAfter, out}}, g_.n_embd, out, rows, w.ad_z);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

// A prompt chunk's routed experts of layer scan_fork_: forked to side_ from where stream_ has got to, joined (join_ev_)
// before the shared expert.
void Session::experts_beside(Work& w, int rows) {
    cudaEventRecord(fork_ev_, stream_);
    cudaStreamWaitEvent(side_, fork_ev_, 0);
    if (!prompt_->experts_ep_start(scan_fork_, w.ids, w.rw, rows, w.ex_rows, side_))
        prompt_->experts(scan_fork_, w.ids, rows, w.ex_rows, side_);
    cudaEventRecord(join_ev_, side_);
    scan_fork_ = -1;
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, bool beside, bool at_scan) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (w.prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        adapt(w, {{At::LatDown, w.lat}}, g_.n_latent, x, rows, w.ad_zr);
        prompt_->latent(w.lat, rows, stream_);
        if (beside) {   // the experts read only this block's pre-mixer inputs: they run beside its mixer
            scan_fork_ = mw.layer;
            if (!at_scan) experts_beside(w, rows);
        } else if (!prompt_->experts_ep_start(mw.layer, w.ids, w.rw, rows, w.ex_rows, stream_)) {
            prompt_->experts(mw.layer, w.ids, rows, w.ex_rows, stream_);
        }
    } else {
        const bool pre_q = moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows, pre_q, ring);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm,
                         bool skip_lat_up) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (!w.prompt_rows(rows) && ring && m_.experts()->off_card())
        m_.experts()->merge(mw.layer, rows, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!w.prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    if (!(prompt_rows(rows) && prompt_->experts_ep_finish(rows, mw.lat_norm, g_.rms_eps, w.latn, stream_)))
        latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    if (!skip_lat_up) {
        bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
        adapt(w, {{At::LatUp, out}}, E, w.latn, rows, w.ad_zr);
        adapt(w, {{At::LatUpAfter, out}}, E, out, rows, w.ad_zr);
    }
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
bool Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    if (!prompt_rows(rows) && bk::router_select_latent_rows(rows) && k == 10 && LT == 768 && E == 3072 &&
        g_.n_expert == 512 && !(reinterpret_cast<uintptr_t>(x) & 7u) && !(reinterpret_cast<uintptr_t>(mw.lat_down.w) & 3u)) {
        if (ring && rows <= 4 && m_.slots() == 1 && m_.batch_rows() == 0 && !(reinterpret_cast<uintptr_t>(x) & 15u) &&
            !(reinterpret_cast<uintptr_t>(mw.router.w) & 7u))
            bk::router_logits_3072(x, mw.router.w, rows, w.rlog, stream_);
        else
            bk::router_logits_bf16(x, mw.router.w, rows, ra, w.rlog, stream_);
        bk::router_select_latent(w.rlog, mw.bias, rows, ra.weight_scale, ids, w.rw, x, mw.lat_down.w, w.lat, stream_);
    } else {
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
        bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    }
    adapt(w, {{At::LatDown, w.lat}}, LT, x, rows, w.ad_zr);
    return decode_send(w, mw, rows, ring);
}

bool Session::decode_send(Work& w, const MoeWeights& mw, int rows, bool ring) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    const int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    bool pre_q = false;
    if (ring) {
        if (ex.peer_send_compressed()) {
            // IEEE division matches the host path and avoids 4 redundant peer quantize kernels + 1 on GPU 0.
            bk::quantize_q8_1_rows(w.lat, rows, LT, w.exq, stream_);
            ex.peer_send_q8(mw.layer, rows, w.exq, ids, stream_);
            pre_q = true;
        } else {
            ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
        }
    }
    if (off) ex.ring(mw.layer, rows, w.lat, ids, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return pre_q;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, bool pre_quantized, bool ring) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    const int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    if (!pre_quantized && rows <= kSoloRows && k == 10 && g_.n_expert == 512 && LT == 768) {
        moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    } else {
        if (!pre_quantized)
            bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.colmajor_down = m_.tier() && m_.tier()->sparse_down();
    L.down_sectors = m_.tier() && m_.tier()->fmt(mw.layer).down_sectors;
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq) {
    const bool apart = touched(w, At::Up) || touched(w, At::Down);   // the fused call shows no hidden row
    if (!apart && !up.paired && rows <= 16 && up.K % 128 == 0 && up.rows % 16 == 0) {
        if (!xq) bk::native_quantize_q8_1(w.xf, w.xq, (int) up.K, rows, stream_);
        bk::native_mxfp8_mmvq_relu2_q8_1(up.w, w.xq, w.ffh, (int) up.K, (int) up.rows, rows, g_.clamp, stream_);
        if (down.paired) bk::native_mxfp8_paired_mmvq(down.w, w.ffh, w.upd, (int) down.K, rows, stream_);
        else bk::native_mxfp8_mmvq(down.w, w.ffh, w.upd, (int) down.K, (int) down.rows, rows, stream_);
        return;
    }
    mx8(w, up, xq ? nullptr : w.xf, rows, w.ffh);
    adapt(w, {{At::Up, w.ffh}}, up.rows, w.xf, rows, w.ad_z);
    glu(w, w.ffh, (int64_t) rows * up.rows);
    mx8(w, down, nullptr, rows, w.upd);
    adapt(w, {{At::Down, w.upd}}, down.rows, w.ffh, rows, w.ad_z);
}

void Session::adapted_mlp(Work& w, const Mx8& up, const Mx8& down, int rows) {
    void* planes = prompt_->hidden_planes();
    for (int t0 = 0; t0 < rows; t0 += kAdaptedRows) {
        const int n = std::min(kAdaptedRows, rows - t0);
        const float* x = w.xf + (size_t) t0 * up.K;
        float* y = w.upd + (size_t) t0 * down.rows;
        prompt_->mx8(up, x, n, w.ffh, stream_, planes);
        adapt(w, {{At::Up, w.ffh}}, up.rows, x, n, w.ad_z);
        relu2(w.ffh, w.ffh, (int64_t) n * up.rows, g_.clamp, stream_);
        prompt_->mx8(down, w.ffh, n, y, stream_, planes);
        adapt(w, {{At::Down, y}}, down.rows, w.ffh, n, w.ad_z);
    }
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block, int vhead,
                   int64_t prompt_end, const std::function<void(size_t)>& progress) {
    if (m_.tp_size() > 1) {
        body_tp(w, rows, head, keys, window, only_block);
        return;
    }
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    scan_fork_ = -1;   // none pending from a body that stopped early
    void* xq = prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !prompt_rows(rows);
    const bool verdict_any = fork && m_.verdict_loaded() && (!segs_.empty() ? batch_verdict_any_ : (verdict_on_ && head > 0));
    const bool verdict_all = verdict_any && (!segs_.empty() ? batch_verdict_all_ : (verdict_on_ && head > 0));
    const uint8_t* vmask0 = !segs_.empty() ? m_.batch().row_verdict[0] : nullptr;
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        pend = {};
    };
    const auto ffn = [&](const BlockWeights& b, const Mx8& up, const Mx8& down) {
        if (xq) {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            window_mlp(w, up, down, rows, true);
        } else if (touched(w, At::Up) || touched(w, At::Down)) {
            step({b.ffn.read, b.ffn_norm, w.xf}, {}, 1);
            adapted_mlp(w, up, down, rows);
        } else {
            step({b.ffn.read, b.ffn_norm, nullptr, nullptr, prompt_->input_planes()}, {}, 1);
            prompt_->mlp(up, down, rows, w.upd, stream_);
        }
        adapt(w, {{At::DownAfter, w.upd}}, E, w.upd, rows, w.ad_z);
    };
    const auto apply_dwm = [&](float* buf, const DwmBlock& dw, float alpha, bool rank2) {
        if (!m_.dwm_loaded() || alpha == 0.0f) return;
        const uint8_t* mask = nullptr;
        if (!segs_.empty()) {
            if (!batch_dwm_any_) return;
            mask = batch_dwm_all_ ? nullptr : m_.batch().row_dwm[0];
        } else if (!dwm_on_) {
            return;
        }
        dwm_project_rows(buf, rows, E, m_.dwm_vec(0, dw.r1_idx),
                         rank2 ? m_.dwm_vec(0, dw.r2_idx) : nullptr, alpha, mask, stream_);
    };
    const auto& blocks = m_.blocks();
    // The residual after a layer whose adapters steer it: the pending write goes in first.
    const auto steer = [&](size_t bi) {
        if (!touched(w, At::Stream) || (bi + 1 < blocks.size() && blocks[bi + 1].b.kind == Kind::Mlp)) return;
        step({}, {}, 0);
        adapt(w, {{At::Stream, w.streams}}, E, w.streams, rows, w.ad_z);
    };
    struct Layer {
        int& at;
        ~Layer() { at = -1; }   // the drafter's block runs the same functions and takes no steps
    } in_layer{layer_};
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        if (progress) progress(bi);
        const BlockWeights& b = blocks[bi];
        if (m_.adapters()) layer_ = b.b.mixer;
        if (b.b.kind == Kind::Mlp) {
            const bool is_vm38 = verdict_any && (int) bi == m_.verdict().bi_38_mlp;
            const bool is_vm39 = verdict_any && (int) bi == m_.verdict().bi_39_mlp;
            if (is_vm38 || is_vm39) {
                const VerdictRankWeights& vr = m_.verdict().rank[0];
                BatchScratch& bs = m_.batch();
                step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
                bk::native_mxfp8_mmvq(b.up.w, xq, w.ffh, (int) b.up.K, (int) b.up.rows, rows, stream_);
                verdict_lora_a(w.xf, is_vm38 ? vr.up38_a : vr.up39_a, rows, E, kVerdictRank, bs.verdict_tmp[0], false,
                               vmask0, stream_);
                verdict_lora_b_add(bs.verdict_tmp[0], is_vm38 ? vr.up38_b : vr.up39_b, rows, (int) b.up.rows,
                                   kVerdictRank, kVerdictMult, w.ffh, b.up.rows, vmask0, stream_);
                relu2_q8_1(w.ffh, w.ffh, xq, (int64_t) rows * b.up.rows, g_.clamp, stream_);
                bk::native_mxfp8_mmvq(b.down.w, xq, w.upd, (int) b.down.K, (int) b.down.rows, rows, stream_);
                verdict_lora_a(w.ffh, is_vm38 ? vr.down38_a : vr.down39_a, rows, (int) b.up.rows, kVerdictRank,
                               bs.verdict_tmp[0], false, vmask0, stream_);
                verdict_lora_b_add(bs.verdict_tmp[0], is_vm38 ? vr.down38_b : vr.down39_b, rows, E, kVerdictRank,
                                   kVerdictMult, w.upd, E, vmask0, stream_);
            } else {
                ffn(b, b.up, b.down);
            }
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            steer(bi);
            continue;
        }
        // After sparse attention the card's experts can finish before the shared MLP. Collect
        // and project the routed rows on their own stream while the mixer writes its update.
        const bool overlap = fork && b.moe.layer >= 0 && b.b.kind == Kind::Sdsa;
        const auto finish = [&] {
            Mx8 warm;
            if (bi + 1 < blocks.size()) {
                const BlockWeights& next = blocks[bi + 1];
                warm = next.b.kind == Kind::Gdp ? next.gdp.in : next.b.kind == Kind::Mlp ? next.up : next.sdsa.qkv;
                if (overlap) warm.rows /= 4;   // leave bandwidth for the shared MLP
            }
            moe_finish(w, b.moe, rows, true, w.routed, &warm);
        };
        StreamRead attn{b.attn.read, b.attn_norm, w.xa, xq};
        if (!fork && b.b.kind == Kind::Gdp) {
            // Both projections read after the routed branch has used the prompt's own input planes.
            // The BF16 rows and the MXFP8 planes (33 bytes per 32 values) fit in the FP32 rows.
            attn.out = nullptr;
            attn.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
            attn.out_mx = attn.out_bf16 + (size_t) rows * E;
        }
        if (b.moe.layer >= 0) {
            step({b.moe.read, b.moe.norm, w.xr, nullptr}, attn, 2);
            if (verdict_any && (int) bi == m_.verdict().bi_37) {
                verdict_rms_streams(w.streams, rows, E, 1e-5f, m_.batch().verdict_r37, vmask0, stream_);
            }
            if (fork) {   // the card's own experts beside the mixer
                // The router, the latent projection and what leaves the card go first, on this stream: the mixer's first
                // product fills every SM for a while, and a kernel forked behind it waits for that. The route ends with
                // the doorbell when experts are off the card, otherwise with the latent projection, a
                // kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait therefore
                // still covers everything before it
                const bool pre_q = moe_route(w, b.moe, w.xr, rows, true);
                cudaEventRecord(fork_ev_, stream_);
                cudaStreamWaitEvent(side_, fork_ev_, 0);
                std::swap(stream_, side_);
                {
                    const bk::PdlScope pdl(true, true);
                    decode_own(w, b.moe, rows, pre_q);
                    if (overlap) finish();
                }
                std::swap(stream_, side_);
                cudaEventRecord(join_ev_, side_);
            } else {
                moe(w, b.moe, w.xr, rows, true, w.routed);
                if (m_.dwm_loaded()) {
                    const DwmBlock& dw = m_.dwm_block(bi);
                    apply_dwm(w.routed, dw, dw.routed_alpha, false);
                }
            }
        } else {
            step(attn, {}, 1);
            if (verdict_any && (int) bi == m_.verdict().bi_38_gdp) {
                verdict_rms_streams(w.streams, rows, E, 1e-5f, m_.batch().verdict_r38, vmask0, stream_);
            }
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr, bi, verdict_any);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state, prompt_end);
        if (m_.dwm_loaded()) {
            const DwmBlock& dw = m_.dwm_block(bi);
            apply_dwm(w.upd, dw, dw.wo_alpha, true);
        }
        if (scan_fork_ >= 0) experts_beside(w, rows);   // a mixer that did not start them
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (b.moe.layer < 0) {
            steer(bi);
            continue;
        }
        ffn(b, b.moe.sh_up, b.moe.sh_down);
        if (verdict_any && (int) bi == m_.verdict().bi_37) {
            const VerdictRankWeights& vr = m_.verdict().rank[0];
            BatchScratch& bs = m_.batch();
            verdict_lora_a(bs.verdict_r37, vr.shared37_a, rows, 3 * E, kVerdictRank, bs.verdict_tmp[0], false, vmask0,
                           stream_);
            verdict_lora_b_add(bs.verdict_tmp[0], vr.shared37_b, rows, E, kVerdictRank, kVerdictMult, w.upd, E, vmask0,
                               stream_);
        }
        if (m_.dwm_loaded()) {
            const DwmBlock& dw = m_.dwm_block(bi);
            apply_dwm(w.upd, dw, dw.sh_alpha, false);
        }
        if (fork) {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            if (overlap) bk::pdl_state().plain = 1;
            else finish();
            if (m_.dwm_loaded()) {
                const DwmBlock& dw = m_.dwm_block(bi);
                apply_dwm(w.routed, dw, dw.routed_alpha, false);
            }
        }
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
        steer(bi);
    }
    if (only_block >= 0) {
        if (pend.write) step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    float* hn = window && segs_.empty() ? tap_ : w.hn;
    step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        for (const Seg& sg : segs_)
            cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        if (head > 0) {
            if (verdict_all) {
                const VerdictRankWeights& vr = m_.verdict().rank[0];
                BatchScratch& bs = m_.batch();
                verdict_head_compact(w.hn, vr.head, vr.letters, kVerdictLetters, rows, E, bs.verdict_logits,
                                     bs.verdict_picks, nullptr, stream_);
                cudaMemcpyAsync(bs.verdict_logits_h, bs.verdict_logits,
                                (size_t) rows * kVerdictLetters * sizeof(float), cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(bs.verdict_picks_h, bs.verdict_picks,
                                (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            } else {
                std::vector<int> nv_rows;
                nv_rows.reserve((size_t) rows);
                for (const Seg& sg : segs_) {
                    if (sg.s->verdict_on_ || sg.head <= 0) continue;
                    const int r_start = sg.row0 + sg.rows - sg.head;
                    for (int row = r_start; row < sg.row0 + sg.rows; ++row) nv_rows.push_back(row);
                }
                if (!nv_rows.empty()) {
                    const int K = (int) nv_rows.size();
                    const bool direct = (K == rows) || is_identity_prefix(nv_rows);
                    const float* h_in = w.hn;
                    if (!direct) {
                        compact_rows_f32(w.hn, w.xa, nv_rows, E, stream_);
                        h_in = w.xa;
                    }
                    mx8(w, m_.head(), h_in, K, m_.batch().logits);
                    if (!direct) scatter_rows_f32_inplace(m_.batch().logits, nv_rows, g_.n_vocab, stream_);
                }
                if (verdict_any) {
                    const VerdictRankWeights& vr = m_.verdict().rank[0];
                    BatchScratch& bs = m_.batch();
                    if (batch_verdict_compact_) {
                        verdict_head_compact(w.hn, vr.head, vr.letters, kVerdictLetters, rows, E, bs.verdict_logits,
                                             bs.verdict_picks, vmask0, stream_);
                        cudaMemcpyAsync(bs.verdict_logits_h, bs.verdict_logits,
                                        (size_t) rows * kVerdictLetters * sizeof(float), cudaMemcpyDeviceToHost, stream_);
                        cudaMemcpyAsync(bs.verdict_picks_h, bs.verdict_picks,
                                        (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
                    } else {
                        verdict_head_replace(w.hn, vr.head, vr.letters, kVerdictLetters, rows, E, g_.n_vocab,
                                             bs.logits, vmask0, stream_);
                    }
                }
            }
        }
        return;
    }
    if (head == 0) return;
    const float* x = hn + (size_t) (rows - head) * E;
    if (verdict_all) {
        const VerdictRankWeights& vr = m_.verdict().rank[0];
        if (head == 1) {
            BatchScratch& bs = m_.batch();
            verdict_head_compact(x, vr.head, vr.letters, kVerdictLetters, 1, E, bs.verdict_logits,
                                 bs.verdict_picks, nullptr, stream_);
            cudaMemcpyAsync(bs.verdict_logits_h, bs.verdict_logits,
                            (size_t) kVerdictLetters * sizeof(float), cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(bs.verdict_picks_h, bs.verdict_picks, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            verdict_compact_ = true;
            verdict_compact_row_ = 0;
        } else {
            verdict_compact_ = false;
            verdict_compact_row_ = -1;
            verdict_head_replace(x, vr.head, vr.letters, kVerdictLetters, head, E, g_.n_vocab, logits_, nullptr,
                                 stream_);
        }
        return;
    }
    verdict_compact_ = false;
    verdict_compact_row_ = -1;
    if (!vhead) {
        mx8(w, m_.head(), x, head, logits_);
        if (verdict_any) {
            const VerdictRankWeights& vr = m_.verdict().rank[0];
            verdict_head_replace(x, vr.head, vr.letters, kVerdictLetters, head, E, g_.n_vocab, logits_, nullptr,
                                 stream_);
        }
        return;
    }
    bk::native_quantize_q8_1(x, w.xq, E, head, stream_);
    bk::mx_vhead(m_.vproxy(), m_.head().w, w.xq, logits_, E, (int) m_.head().rows, head, m_.vhead_scratch(), stream_,
                 nullptr, 0, vhead > 1 ? kVheadDepth : 0.0f);
}

bool Session::ensure_exact_logits(std::string& err) {
    if (m_.tp2()) return ensure_full_logits_tp2(err);
    if (head_exact_ || head_rows_ <= 0) return true;
    if (win_rows_ < head_rows_) {
        err = "the window's states are gone";
        return false;
    }
    const int E = g_.n_embd;
    if (m_.tp_head_sharded()) {
        const int N = m_.tp_size();
        BatchScratch& bs = m_.batch();
        const int max_chunk = std::min(bs.tp_solo[1].R, std::max(kRows, m_.batch_rows()));
        void* vst[TpAllReduce::kMaxRanks] = {stream_};
        float* dsts[TpAllReduce::kMaxRanks] = {};
        for (int r = 1; r < N; ++r) {
            vst[r] = m_.tp_stream(r);
            dsts[r] = bs.tp_solo[r].hn;
        }
        const float* lg_cp[TpAllReduce::kMaxRanks] = {};
        for (int r = 0; r < N; ++r) lg_cp[r] = bs.tp_logits[r];
        for (int off = 0; off < head_rows_; off += max_chunk) {
            const int chunk = std::min(max_chunk, head_rows_ - off);
            const float* h_src = tap_ + (size_t) (win_rows_ - head_rows_ + off) * E;
            m_.tp_ar()->broadcast(h_src, dsts, vst, (int64_t) chunk * E);
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const Mx8& hm = m_.tp_head(r);
                if (r == 0) mx8(w_, hm, h_src, chunk, bs.tp_logits[0]);
                else {
                    TpWork& tw = bs.tp_solo[r];
                    bk::native_quantize_q8_1(tw.hn, tw.xq, (int) hm.K, chunk, m_.tp_stream(r));
                    bk::native_mxfp8_mmvq(hm.w, tw.xq, bs.tp_logits[r], (int) hm.K, (int) hm.rows, chunk, m_.tp_stream(r));
                }
            }
            cudaSetDevice(m_.device());
            m_.tp_ar()->gather_rows_2d(lg_cp, logits_ + (size_t) off * g_.n_vocab, vst, chunk, g_.n_vocab / N);
        }
        tp_greedy_compact_ = false;
        tp_greedy_row0_ = -1;
        head_exact_ = check(err) && cudaStreamSynchronize(stream_) == cudaSuccess;
        if (!head_exact_ && err.empty()) err = "the head failed";
        return head_exact_;
    }
    mx8(w_, m_.head(), tap_ + (size_t) (win_rows_ - head_rows_) * E, head_rows_, logits_);
    head_exact_ = check(err) && cudaStreamSynchronize(stream_) == cudaSuccess;
    if (!head_exact_ && err.empty()) err = "the head failed";
    return head_exact_;
}

void Session::sdsa_tp(Work& w, int bi, int sdsa_state, int rows, int64_t keys, bool chunk, bool batch) {
    BatchScratch& bs = m_.batch();
    TpRunCtx ctx;
    ctx.lane = 0;
    ctx.prompt = prompt_;
    ctx.tp_ar = m_.tp_ar();
    ctx.st[0] = stream_;
    for (int r = 1; r < m_.tp_size(); ++r) ctx.st[r] = m_.tp_stream(r);
    ctx.side = side_;
    ctx.fork_ev = fork_ev_;
    ctx.join_ev = join_ev_;
    ctx.tp_sdsa = bs.tp_sdsa;
    ctx.row_dwm = bs.row_dwm;
    ctx.row_verdict = bs.row_verdict;
    ctx.tp_merged_cand = bs.tp_merged_cand;
    ctx.tp_cand_stage0 = bs.tp_cand_stage0;
    ctx.tp_cand_cnt_stage0 = bs.tp_cand_cnt_stage0;
    ctx.segs = &segs_;
    ctx.row_kv_stride = row_kv_stride_;
    ctx.batch_dwm_any = batch_dwm_any_;
    ctx.batch_dwm_all = batch_dwm_all_;
    ctx.batch_verdict_any = batch_verdict_any_;
    ctx.batch_verdict_all = batch_verdict_all_;
    ctx.ragged_prompt = ragged_prompt_;
    ctx.scan_fork = scan_fork_;
    sdsa_tp_ctx(ctx, w, bi, sdsa_state, rows, keys, chunk, batch);
    scan_fork_ = ctx.scan_fork;
}

void Session::sdsa_tp_ctx(TpRunCtx& ctx, Work& w, int bi, int sdsa_state, int rows, int64_t keys, bool chunk, bool batch,
                          const SdsaWeights* const* sdsa_override, const int32_t* const* pos_override) {
    const int N = m_.tp_size();
    const int E = g_.n_embd;
    const int H = g_.idx_heads;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim;
    const int64_t qh = qd / N;
    const int64_t iq_full_w = (int64_t) H * g_.idx_dim;
    const int64_t iqh = iq_full_w / N;
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) H));
    const float attn_scale = 1.0f / std::sqrt((float) g_.head_dim);
    const size_t q8_row_bytes_h = (size_t) (g_.n_head / N) * (size_t) (g_.head_dim / 32) * 36;
    const bool rotate_nvfp4 = m_.kv_fmt() == KvFmt::Nvfp4 || m_.kv_fmt() == KvFmt::Fp8K4V;

    const bool use_prof = ctx.lane == 0 && chunk && g_tp_prof.active;
    const std::vector<Seg>& segs = *ctx.segs;
    PromptPath* prompt = ctx.prompt;
    TpAllReduce* tp_ar = ctx.tp_ar;
    BatchScratch& bs = m_.batch();
    TpWork* tw[TpAllReduce::kMaxRanks] = {};
    cudaStream_t st[TpAllReduce::kMaxRanks] = {};
    void* vst[TpAllReduce::kMaxRanks] = {};
    const float* q_loc_p[TpAllReduce::kMaxRanks] = {};
    const float* iq_loc_p[TpAllReduce::kMaxRanks] = {};
    float* q_full_p[TpAllReduce::kMaxRanks] = {};
    float* iq_full_p[TpAllReduce::kMaxRanks] = {};
    float* upd_p[TpAllReduce::kMaxRanks] = {};
    const float* upd_cp[TpAllReduce::kMaxRanks] = {};
    int32_t* pos_p[TpAllReduce::kMaxRanks] = {};
    int64_t ld_q = 0;

    const size_t tp_p_qkv = use_prof ? g_tp_prof.mark_start() : 0;
    for (int r = 0; r < N; ++r) {
        cudaSetDevice(m_.tp_dev(r));
        tw[r] = (r == 0) ? nullptr : (chunk ? &prompt->tp_work(r) : batch ? &bs.tp_batch[r] : &bs.tp_solo[r]);
        st[r] = ctx.st[r];
        vst[r] = st[r];
        const SdsaWeights& sr = sdsa_override ? *sdsa_override[r] : m_.tp_blocks(r)[(size_t) bi].sdsa;
        ld_q = sr.qkv.rows;
        const int64_t kwr = sr.idx_kw.rows;
        const float* xa = (r == 0) ? w.xa : tw[r]->xa;
        float* proj = (r == 0) ? w.proj : tw[r]->proj;
        float* kw = (r == 0) ? w.kw : tw[r]->kw;
        float* xln = (r == 0) ? w.xln : tw[r]->upd;
        float* iq = (r == 0) ? w.iq : tw[r]->iq;
        upd_p[r] = (r == 0) ? w.upd : tw[r]->upd;
        upd_cp[r] = upd_p[r];
        pos_p[r] = pos_override ? const_cast<int32_t*>(pos_override[r])
                                : ((r == 0) ? (w.io + w.R) : (tw[r]->io + tw[r]->R));
        q_loc_p[r] = proj;
        iq_loc_p[r] = iq;
        q_full_p[r] = (r == 0) ? (chunk ? (w.conv + (size_t) rows * qd) : w.conv) : tw[r]->q_full;
        iq_full_p[r] = (r == 0) ? (chunk ? (w.conv + (size_t) rows * (2 * qd)) : (w.conv + (size_t) rows * qd)) : tw[r]->iq_full;

        if (r == 0 && chunk) {
            prompt->mx8(sr.qkv, xa, rows, proj, st[0]);
            prompt->bf16(sr.idx_kw.w, kwr, E, xa, rows, kw, kwr, st[0]);
            bk::layernorm_rows(xa, sr.q_norm, sr.q_norm_b, rows, E, g_.idx_eps, xln, st[0]);
            prompt->mx8(sr.idx_q, xln, rows, iq, st[0]);
        } else if (r == 0) {
            mx8(w, sr.qkv, nullptr, rows, proj);
            bf16(w, sr.idx_kw.w, kwr, E, xa, rows, kw, kwr);
            bk::layernorm_rows(xa, sr.q_norm, sr.q_norm_b, rows, E, g_.idx_eps, xln, st[0]);
            mx8(w, sr.idx_q, xln, rows, iq);
        } else if (chunk) {
            prompt->tp_mx8(r, sr.qkv, xa, rows, proj, st[r]);
            prompt->tp_bf16(r, sr.idx_kw.w, kwr, E, xa, rows, kw, kwr, st[r]);
            bk::layernorm_rows(xa, sr.q_norm, sr.q_norm_b, rows, E, g_.idx_eps, xln, st[r]);
            prompt->tp_mx8(r, sr.idx_q, xln, rows, iq, st[r]);
        } else {
            bk::native_mxfp8_mmvq(sr.qkv.w, tw[r]->xq, proj, (int) sr.qkv.K, (int) sr.qkv.rows, rows, st[r]);
            bk::bf16_gemv_fp32_mmvf_multi(xa, E, sr.idx_kw.w, kw, kwr, E, kwr, rows, st[r]);
            bk::layernorm_rows(xa, sr.q_norm, sr.q_norm_b, rows, E, g_.idx_eps, xln, st[r]);
            bk::native_quantize_q8_1(xln, tw[r]->xq, E, rows, st[r]);
            bk::native_mxfp8_mmvq(sr.idx_q.w, tw[r]->xq, iq, (int) sr.idx_q.K, (int) sr.idx_q.rows, rows, st[r]);
        }
    }

    // AllGather Q (4096) and idx_q (512) across all ranks in BF16.
    tp_ar->allgather_q_iq(q_loc_p, ld_q, iq_loc_p, q_full_p, iq_full_p, vst, rows, qh, iqh);

    // Split-KV store (only pos % N == r written to rank r) + idx_prepare on all ranks.
    for (int r = 0; r < N; ++r) {
        cudaSetDevice(m_.tp_dev(r));
        const SdsaWeights& sr = sdsa_override ? *sdsa_override[r] : m_.tp_blocks(r)[(size_t) bi].sdsa;
        const int64_t kwr = sr.idx_kw.rows;
        float* proj = (r == 0) ? w.proj : tw[r]->proj;
        float* kw = (r == 0) ? w.kw : tw[r]->kw;
        float* qf = (r == 0) ? w.qf : tw[r]->qf;
        float* qw = (r == 0) ? w.qw : tw[r]->qw;
        const SdsaCache& sc = batch ? segs[0].s->tp_caches_[r][(size_t) sdsa_state] : tp_caches_[r][(size_t) sdsa_state];
        if (batch) {
            const size_t li = (size_t) sdsa_state * (size_t) ctx.row_kv_stride;
            kv_store_rows_split(proj + qh, proj + qh + g_.head_dim, ld_q, pos_p[r], rows, ctx.tp_sdsa[r].row_kv + li, sc, r, N, st[r]);
            idx_prepare_rows_split(iq_full_p[r], kw, kwr, sr.k_norm, sr.k_norm_b, g_.idx_eps, pos_p[r], rows, H, head_scale,
                                   ctx.tp_sdsa[r].row_ik + li, sc, qf, qw, r, N, st[r]);
        } else {
            kv_store_split(proj + qh, proj + qh + g_.head_dim, ld_q, pos_p[r], rows, sc, r, N, st[r]);
            idx_prepare_split(iq_full_p[r], kw, kwr, sr.k_norm, sr.k_norm_b, g_.idx_eps, pos_p[r], rows, H, head_scale, sc,
                              qf, qw, r, N, st[r]);
        }
    }

    if (chunk && ctx.scan_fork >= 0) {
        cudaSetDevice(m_.device());
        cudaEventRecord(ctx.fork_ev, ctx.st[0]);
        cudaStreamWaitEvent(ctx.side, ctx.fork_ev, 0);
        if (!prompt->experts_ep_start(ctx.scan_fork, w.ids, w.rw, rows, w.ex_rows, ctx.side))
            prompt->experts(ctx.scan_fork, w.ids, rows, w.ex_rows, ctx.side);
        cudaEventRecord(ctx.join_ev, ctx.side);
        ctx.scan_fork = -1;
    }
    if (use_prof) g_tp_prof.mark_end(kTpSdsaQkvAg, tp_p_qkv);

    int64_t max_keys_all = keys;
    if (batch) {
        max_keys_all = 1;
        for (const Seg& sg : segs) max_keys_all = std::max(max_keys_all, sg.keys);
    }
    const int64_t max_local_all = std::max<int64_t>(1, (max_keys_all + N - 1) / N);
    const int tile_rows = std::min(rows, tp_tile_rows());
    const bool dma_topk = tp_dma_topk();
    const int score_pass = (int) std::max<int64_t>(
        1, std::min<int64_t>(tile_rows, ctx.tp_sdsa[0].score_cap / max_local_all));

    for (int r0 = 0; r0 < rows; r0 += tile_rows) {
        const int tlen = std::min(tile_rows, rows - r0);
        if (max_keys_all > g_.top_k) {
            const bool dist_topk = tp_dist_topk() && tlen >= 32;
            const size_t tp_p_sc = use_prof ? g_tp_prof.mark_start() : 0;
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                TpSdsaWork& sw = ctx.tp_sdsa[r];
                float* qf = (r == 0) ? w.qf : tw[r]->qf;
                float* qw = (r == 0) ? w.qw : tw[r]->qw;
                if (batch) {
                    for (const Seg& sg : segs) {
                        if (sg.row0 >= r0 + tlen || sg.row0 + sg.rows <= r0) continue;
                        const int s0 = std::max(sg.row0, r0);
                        const int s1 = std::min(sg.row0 + sg.rows, r0 + tlen);
                        const int64_t lkb = std::max<int64_t>(1, (sg.keys + N - 1) / N);
                        const int seg_pass = (int) std::max<int64_t>(1, std::min<int64_t>(s1 - s0, sw.score_cap / lkb));
                        const SdsaCache& sc = sg.s->tp_caches_[r][(size_t) sdsa_state];
                        for (int sp0 = s0; sp0 < s1; sp0 += seg_pass) {
                            const int sn = std::min(seg_pass, s1 - sp0);
                            idx_scores_split(qf + (size_t) sp0 * H * g_.idx_dim, qw + (size_t) sp0 * H, pos_p[r] + sp0, sn, H,
                                             g_.top_k, sc, sg.keys, r, N, sw.scores, lkb, st[r]);
                            idx_topk_cand_split(sw.scores, lkb, pos_p[r] + sp0, sn, g_.top_k, sg.keys, r, N,
                                                sw.cand + (size_t) (sp0 - r0) * g_.top_k, sw.cand_cnt + (sp0 - r0), sw.top_scr, st[r]);
                        }
                    }
                } else {
                    const SdsaCache& sc = tp_caches_[r][(size_t) sdsa_state];
                    for (int sr0 = r0; sr0 < r0 + tlen; sr0 += score_pass) {
                        const int sn = std::min(score_pass, r0 + tlen - sr0);
                        idx_scores_split(qf + (size_t) sr0 * H * g_.idx_dim, qw + (size_t) sr0 * H, pos_p[r] + sr0, sn, H,
                                         g_.top_k, sc, max_keys_all, r, N, sw.scores, max_local_all, st[r]);
                        idx_topk_cand_split(sw.scores, max_local_all, pos_p[r] + sr0, sn, g_.top_k, max_keys_all, r, N,
                                            sw.cand + (size_t) (sr0 - r0) * g_.top_k, sw.cand_cnt + (sr0 - r0), sw.top_scr, st[r]);
                    }
                }
                if (dist_topk) {
                    // Fuse pass-0 histogram before sync_peers_to_rank0 to save one barrier per tile.
                    idx_topk_dist_hist(sw.cand, sw.cand_cnt, pos_p[r] + r0, nullptr, tlen, g_.top_k, 0, sw.dist_hist, st[r]);
                } else if (dma_topk && r >= 1) {
                    cudaMemcpyPeerAsync(ctx.tp_cand_stage0[r], m_.tp_dev(0), sw.cand, m_.tp_dev(r),
                                        (size_t) tlen * (size_t) g_.top_k * sizeof(uint64_t), st[r]);
                    cudaMemcpyPeerAsync(ctx.tp_cand_cnt_stage0[r], m_.tp_dev(0), sw.cand_cnt, m_.tp_dev(r),
                                        (size_t) tlen * sizeof(int32_t), st[r]);
                }
            }
            tp_ar->sync_peers_to_rank0(vst);
            if (use_prof) g_tp_prof.mark_end(kTpSdsaScoreTopk, tp_p_sc);
            cudaSetDevice(m_.device());
            const size_t tp_p_mg = use_prof ? g_tp_prof.mark_start() : 0;
            if (dist_topk) {
                DistTopkPtrs dp{};
                for (int r = 0; r < N; ++r) {
                    dp.hist[r] = ctx.tp_sdsa[r].dist_hist;
                    dp.state_out[r] = ctx.tp_sdsa[r].dist_state;
                }
                idx_topk_dist_reduce(dp, N, pos_p[0] + r0, tlen, g_.top_k, 0, st[0]);
                tp_ar->sync_rank0_to_peers(vst);
                for (int pass = 1; pass <= 2; ++pass) {
                    for (int r = 0; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        TpSdsaWork& sw = ctx.tp_sdsa[r];
                        idx_topk_dist_hist(sw.cand, sw.cand_cnt, pos_p[r] + r0, sw.dist_state, tlen, g_.top_k, pass,
                                           sw.dist_hist, st[r]);
                    }
                    tp_ar->sync_peers_to_rank0(vst);
                    cudaSetDevice(m_.device());
                    idx_topk_dist_reduce(dp, N, pos_p[0] + r0, tlen, g_.top_k, pass, st[0]);
                    tp_ar->sync_rank0_to_peers(vst);
                }
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    TpSdsaWork& sw = ctx.tp_sdsa[r];
                    idx_topk_dist_emit(sw.cand, sw.cand_cnt, pos_p[r] + r0, sw.dist_state, tlen, g_.top_k, r, N, sw.sel,
                                       sw.sel_cnt, st[r]);
                }
                cudaSetDevice(m_.device());
            } else {
                SplitTopkPtrs spt{};
                for (int r = 0; r < N; ++r) {
                    spt.cand[r] = (dma_topk && r >= 1) ? ctx.tp_cand_stage0[r] : ctx.tp_sdsa[r].cand;
                    spt.cand_cnt[r] = (dma_topk && r >= 1) ? ctx.tp_cand_cnt_stage0[r] : ctx.tp_sdsa[r].cand_cnt;
                    spt.sel_out[r] = ctx.tp_sdsa[r].sel;
                    spt.sel_cnt_out[r] = ctx.tp_sdsa[r].sel_cnt;
                }
                idx_topk_global_merge_split(spt, N, pos_p[0] + r0, tlen, g_.top_k, ctx.tp_merged_cand, st[0]);
                tp_ar->sync_rank0_to_peers(vst);
            }
            if (use_prof) g_tp_prof.mark_end(kTpSdsaMerge, tp_p_mg);
        }

        const size_t tp_p_att = use_prof ? g_tp_prof.mark_start() : 0;
        const float* po_p[TpAllReduce::kMaxRanks] = {};
        const SdsaPart* pml_p[TpAllReduce::kMaxRanks] = {};
        float* out_f32_p[TpAllReduce::kMaxRanks] = {};
        void* out_q8_p[TpAllReduce::kMaxRanks] = {};
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            TpSdsaWork& sw = ctx.tp_sdsa[r];
            const SdsaCache& sc = batch ? segs[0].s->tp_caches_[r][(size_t) sdsa_state] : tp_caches_[r][(size_t) sdsa_state];
            const uint8_t* const* rkv = batch ? (sw.row_kv + (size_t) sdsa_state * (size_t) ctx.row_kv_stride + r0) : nullptr;
            sdsa_attend_split_partial(q_full_p[r] + (size_t) r0 * qd, qd, pos_p[r] + r0, sw.sel, sw.sel_cnt, tlen, g_.n_head,
                                      g_.top_k, attn_scale, sc, max_keys_all, r, N, sw.attn_scr, sw.part_o, sw.part_ml, st[r],
                                      rkv);
            po_p[r] = sw.part_o;
            pml_p[r] = sw.part_ml;
            if (chunk) out_f32_p[r] = ((r == 0) ? w.att : tw[r]->att) + (size_t) r0 * qh;
            else out_q8_p[r] = static_cast<uint8_t*>(r == 0 ? w.xq : tw[r]->xq) + (size_t) r0 * q8_row_bytes_h;
        }
        tp_ar->lse_reduce_scatter(po_p, pml_p, chunk ? out_f32_p : nullptr, chunk ? nullptr : out_q8_p, vst, tlen,
                                  g_.n_head, !chunk, rotate_nvfp4);
        if (use_prof) g_tp_prof.mark_end(kTpSdsaAttendLse, tp_p_att);
    }

    // Column-sharded attn_out across all ranks + ONE AllReduce.
    const size_t tp_p_out_g = use_prof ? g_tp_prof.mark_start() : 0;
    for (int r = 0; r < N; ++r) {
        cudaSetDevice(m_.tp_dev(r));
        const SdsaWeights& sr = sdsa_override ? *sdsa_override[r] : m_.tp_blocks(r)[(size_t) bi].sdsa;
        if (r == 0) {
            if (chunk) prompt->mx8(sr.out, w.att, rows, w.upd, st[0]);
            else bk::native_mxfp8_mmvq(sr.out.w, w.xq, w.upd, (int) sr.out.K, (int) sr.out.rows, rows, st[0]);
        } else if (chunk) {
            prompt->tp_mx8(r, sr.out, tw[r]->att, rows, tw[r]->upd, st[r]);
        } else {
            bk::native_mxfp8_mmvq(sr.out.w, tw[r]->xq, tw[r]->upd, (int) sr.out.K, (int) sr.out.rows, rows, st[r]);
        }
    }
    if (use_prof) g_tp_prof.mark_end(kTpSdsaOutGemm, tp_p_out_g);
    cudaSetDevice(m_.device());
    const size_t tp_p_out_a = use_prof ? g_tp_prof.mark_start() : 0;
    if (use_prof) tp_ar->set_prof(&g_tp_prof.ar_sdsa);
    tp_ar->allreduce(upd_cp, nullptr, upd_p, vst, (int64_t) rows * E);
    if (use_prof) {
        tp_ar->set_prof(nullptr);
        g_tp_prof.mark_end(kTpSdsaOutAr, tp_p_out_a);
    }
}

void Session::body_tp(Work& w, int rows, int head, int64_t keys, bool window, int only_block, bool tp_greedy) {
    BatchScratch& bs = m_.batch();
    TpRunCtx ctx;
    ctx.lane = 0;
    ctx.prompt = prompt_;
    ctx.tp_ar = m_.tp_ar();
    ctx.st[0] = stream_;
    for (int r = 1; r < m_.tp_size(); ++r) ctx.st[r] = m_.tp_stream(r);
    ctx.side = side_;
    ctx.fork_ev = fork_ev_;
    ctx.join_ev = join_ev_;
    ctx.tp_sdsa = bs.tp_sdsa;
    ctx.row_dwm = bs.row_dwm;
    ctx.row_verdict = bs.row_verdict;
    ctx.tp_merged_cand = bs.tp_merged_cand;
    ctx.tp_cand_stage0 = bs.tp_cand_stage0;
    ctx.tp_cand_cnt_stage0 = bs.tp_cand_cnt_stage0;
    ctx.segs = &segs_;
    ctx.row_kv_stride = row_kv_stride_;
    ctx.batch_dwm_any = batch_dwm_any_;
    ctx.batch_dwm_all = batch_dwm_all_;
    ctx.batch_verdict_any = batch_verdict_any_;
    ctx.batch_verdict_all = batch_verdict_all_;
    ctx.tp_greedy = tp_greedy;
    ctx.batch_tp_greedy = batch_tp_greedy_;
    ctx.ragged_prompt = ragged_prompt_;
    ctx.scan_fork = scan_fork_;
    body_tp_ctx(ctx, w, rows, head, keys, window, only_block);
    scan_fork_ = ctx.scan_fork;
}

void Session::body_tp_ctx(TpRunCtx& ctx, Work& w, int rows, int head, int64_t keys, bool window, int only_block) {
    const int N = m_.tp_size();
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    ctx.scan_fork = -1;
    const std::vector<Seg>& segs = *ctx.segs;
    PromptPath* prompt = ctx.prompt;
    TpAllReduce* tp_ar = ctx.tp_ar;
    const bool chunk = ctx.ragged_prompt || (rows > kRows && segs.empty());
    const bool batch = !segs.empty();
    const bool fork = !chunk;
    const bool verdict_any = fork && m_.verdict_loaded() && (batch ? ctx.batch_verdict_any : (verdict_on_ && head > 0));
    const bool verdict_all = verdict_any && (batch ? ctx.batch_verdict_all : (verdict_on_ && head > 0));
    const auto vmask_of = [&](int r) -> const uint8_t* {
        return (batch && ctx.row_verdict) ? ctx.row_verdict[r] : nullptr;
    };
    void* xq0 = chunk ? nullptr : w.xq;
    const GdpShape tgs = m_.tp_gdp_shape();
    const int64_t cc = tgs.conv_cols(), abw = (int64_t) tgs.heads * (1 + tgs.n);
    const size_t sf = (size_t) tgs.heads * kGdpV * kGdpK;
    const int64_t lab = window ? abw : abw + (int64_t) tgs.heads * tgs.rec_n();

    BatchScratch& bs = m_.batch();
    TpWork* tw[TpAllReduce::kMaxRanks] = {};
    cudaStream_t st[TpAllReduce::kMaxRanks] = {};
    void* vst[TpAllReduce::kMaxRanks] = {};
    float* upd_p[TpAllReduce::kMaxRanks] = {};
    const float* upd_cp[TpAllReduce::kMaxRanks] = {};
    st[0] = ctx.st[0];
    vst[0] = st[0];
    upd_p[0] = w.upd;
    upd_cp[0] = w.upd;
    for (int r = 1; r < N; ++r) {
        tw[r] = chunk ? &prompt->tp_work(r) : batch ? &bs.tp_batch[r] : &bs.tp_solo[r];
        st[r] = ctx.st[r];
        vst[r] = st[r];
        upd_p[r] = tw[r]->upd;
        upd_cp[r] = tw[r]->upd;
    }

    struct Write {
        const float *u = nullptr, *write = nullptr, *retain = nullptr;
    } pend[TpAllReduce::kMaxRanks];

    const auto streams_of = [&](int r) { return r == 0 ? w.streams : tw[r]->streams; };
    const auto xa_of = [&](int r) { return r == 0 ? w.xa : tw[r]->xa; };
    const auto xf_of = [&](int r) { return r == 0 ? w.xf : tw[r]->xf; };
    const auto hn_of = [&](int r) { return r == 0 ? w.hn : tw[r]->hn; };
    const auto xq_of = [&](int r) -> void* { return chunk ? nullptr : (r == 0 ? w.xq : tw[r]->xq); };

    const auto step_r = [&](int r, StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(streams_of(r), pend[r].u, nullptr, pend[r].write, pend[r].retain, g_.max_forget, rd, n, eps, rows, E, st[r]);
        pend[r] = {};
    };
    const auto apply_dwm_tp = [&](int r, float* buf, const DwmBlock& dw, float alpha, bool rank2) {
        if (!m_.dwm_loaded() || alpha == 0.0f) return;
        const uint8_t* mask = nullptr;
        if (batch) {
            if (!ctx.batch_dwm_any) return;
            mask = ctx.batch_dwm_all ? nullptr : ctx.row_dwm[r];
        } else if (!dwm_on_) {
            return;
        }
        dwm_project_rows(buf, rows, E, m_.dwm_vec(r, dw.r1_idx),
                         rank2 ? m_.dwm_vec(r, dw.r2_idx) : nullptr, alpha, mask, st[r]);
    };
    const auto experts_beside_ctx = [&]() {
        cudaEventRecord(ctx.fork_ev, st[0]);
        cudaStreamWaitEvent(ctx.side, ctx.fork_ev, 0);
        if (!prompt->experts_ep_start(ctx.scan_fork, w.ids, w.rw, rows, w.ex_rows, ctx.side))
            prompt->experts(ctx.scan_fork, w.ids, rows, w.ex_rows, ctx.side);
        cudaEventRecord(ctx.join_ev, ctx.side);
        ctx.scan_fork = -1;
    };
    const auto moe_start_chunk = [&](const MoeWeights& mw, bool at_scan) {
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
        prompt->route(w.xr, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, st[0]);
        prompt->latent(w.lat, rows, st[0]);
        ctx.scan_fork = mw.layer;
        if (!at_scan) experts_beside_ctx();
    };
    const auto run_tp_dense = [&](int r, const Mx8& up, const Mx8& down, const float* x, float* y) {
        if (chunk) {
            prompt->tp_mlp(r, up, down, x, rows, y, st[r]);
        } else {
            TpWork& t = *tw[r];
            bk::native_mxfp8_mmvq(up.w, t.xq, t.ffh, (int) up.K, (int) up.rows, rows, st[r]);
            relu2_q8_1(t.ffh, t.ffh, t.xq, (int64_t) rows * up.rows, g_.clamp, st[r]);
            bk::native_mxfp8_mmvq(down.w, t.xq, y, (int) down.K, (int) down.rows, rows, st[r]);
        }
    };
    const auto run_tp_gdp = [&](int r, const BlockWeights& br, size_t bi) {
        const int64_t P = br.gdp.in.rows;
        const bool is_v38 = verdict_any && (int) bi == m_.verdict().bi_38_gdp;
        const bool is_v39 = verdict_any && (int) bi == m_.verdict().bi_39_gdp;
        const uint8_t* vmask = (is_v38 || is_v39) ? vmask_of(r) : nullptr;
        float* xa = r == 0 ? w.xa : tw[r]->xa;
        float* proj = r == 0 ? w.proj : tw[r]->proj;
        float* conv = r == 0 ? w.conv : tw[r]->conv;
        float* go = r == 0 ? w.go : tw[r]->go;
        float* upd = upd_p[r];
        float* ab = window && !batch ? (r == 0 ? rec_ab_ : tp_rec_ab_[r]) + (size_t) br.state * kRows * abw
                                     : (r == 0 ? w.ab : tw[r]->ab);
        if (chunk) {
            if (r == 0) {
                prompt->mx8(br.gdp.in, xa, rows, proj, st[0]);
                prompt->bf16(br.gdp.ab.w, abw, E, xa, rows, ab, lab, st[0]);
            } else {
                prompt->tp_mx8(r, br.gdp.in, xa, rows, proj, st[r]);
                prompt->tp_bf16(r, br.gdp.ab.w, abw, E, xa, rows, ab, lab, st[r]);
            }
        } else {
            void* xq = r == 0 ? w.xq : tw[r]->xq;
            bk::native_mxfp8_mmvq(br.gdp.in.w, xq, proj, (int) br.gdp.in.K, (int) br.gdp.in.rows, rows, st[r]);
            if (is_v38 || is_v39) {
                const VerdictRankWeights& vr = m_.verdict().rank[r];
                verdict_lora_a(xa, is_v38 ? vr.qkv38_a : vr.qkv39_a, rows, E, kVerdictRank, bs.verdict_tmp[r], false,
                               vmask, st[r]);
                verdict_lora_b_add(bs.verdict_tmp[r], is_v38 ? vr.qkv38_b : vr.qkv39_b, rows, (int) P, kVerdictRank,
                                   kVerdictMult, proj, P, vmask, st[r]);
            }
            bk::bf16_gemv_fp32_mmvf_multi(xa, E, br.gdp.ab.w, ab, lab, E, abw, rows, st[r]);
        }
        float* gst = (r == 0 ? gs_ : tp_gs_[r]) + (size_t) br.state * sf;
        float* cst = (r == 0 ? gconv_ : tp_gconv_[r]) + (size_t) br.state * (tgs.conv - 1) * cc;
        if (window) {
            if (batch) {
                const GdpOff off{(int64_t) br.state * (tgs.conv - 1) * cc, (int64_t) br.state * kRows * cc,
                                 (int64_t) br.state * kRows * abw, (int64_t) br.state * (int64_t) sf};
                GdpSeg* gseg = r == 0 ? bs.gseg : bs.tp_gseg[r];
                const int nseg = (int) segs.size();
                gdp_conv_prep_segs(proj, P, br.gdp.conv, rows, tgs, ab, abw, br.gdp.a_log, br.gdp.dt_bias, gseg, nseg, off, st[r]);
                gdp_scan_segs(abw, tgs, go, gseg, nseg, off, st[r]);
            } else {
                float* rin = (r == 0 ? rec_in_ : tp_rec_in_[r]) + (size_t) br.state * kRows * cc;
                float* rcv = (r == 0 ? rec_conv_ : tp_rec_conv_[r]) + (size_t) br.state * kRows * cc;
                gdp_conv_prep(proj, P, br.gdp.conv, cst, rows, tgs, rcv, rin, ab, abw, br.gdp.a_log, br.gdp.dt_bias, st[r]);
                gdp_scan(rcv, ab, abw, gst, rows == 1 ? gst : (r == 0 ? gs_win_ : tp_gs_win_[r]) + (size_t) br.state * sf, rows,
                         tgs, go, st[r]);
            }
        } else if (batch) {
            static const bool tc_on = [] {
                const char* e = std::getenv("MISTRAL5_GDP_SCAN_TC");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const int64_t oc = tgs.out_cols();
            if (tc_on && tgs.n == 3) {
                const size_t tc_bytes = (size_t) (r == 0 ? w.R : tw[r]->R) * (size_t) cc * sizeof(float);
                // Pass 1 (before experts_beside_ctx): conv_prompt for TC-eligible segments (>= conv-1 rows).
                for (const Seg& sg : segs) {
                    if (sg.rows < tgs.conv - 1) continue;
                    float* sg_cst = (r == 0 ? sg.s->gconv_ : sg.s->tp_gconv_[r]) + (size_t) br.state * (tgs.conv - 1) * cc;
                    float* sg_proj = proj + (size_t) sg.row0 * P;
                    float* sg_ab = ab + (size_t) sg.row0 * lab;
                    gdp_conv_prompt(sg_proj, P, br.gdp.conv, sg_cst, sg.rows, tgs, conv, sg_ab, lab, br.gdp.a_log,
                                    br.gdp.dt_bias, st[r]);
                }
                if (r == 0 && ctx.scan_fork >= 0) experts_beside_ctx();
                // Pass 2a: run TC scan for all TC-eligible segments first (uses `conv` from offset 0 as scratch).
                for (const Seg& sg : segs) {
                    if (sg.rows < tgs.conv - 1) continue;
                    float* sg_gst = (r == 0 ? sg.s->gs_ : sg.s->tp_gs_[r]) + (size_t) br.state * sf;
                    const float* sg_proj = proj + (size_t) sg.row0 * P;
                    float* sg_ab = ab + (size_t) sg.row0 * lab;
                    float* sg_go = go + (size_t) sg.row0 * oc;
                    gdp_scan_tc(sg_proj, P, sg_ab, lab, sg_gst, sg_gst, sg.rows, tgs, sg_go, st[r], conv, tc_bytes,
                                false);
                }
                // Pass 2b: tiny segments (< conv-1 rows) run after TC scans finish so `conv` is never aliased.
                for (const Seg& sg : segs) {
                    if (sg.rows >= tgs.conv - 1) continue;
                    float* sg_cst = (r == 0 ? sg.s->gconv_ : sg.s->tp_gconv_[r]) + (size_t) br.state * (tgs.conv - 1) * cc;
                    float* sg_gst = (r == 0 ? sg.s->gs_ : sg.s->tp_gs_[r]) + (size_t) br.state * sf;
                    const float* sg_proj = proj + (size_t) sg.row0 * P;
                    float* sg_conv = conv + (size_t) sg.row0 * cc;
                    float* sg_ab = ab + (size_t) sg.row0 * lab;
                    float* sg_go = go + (size_t) sg.row0 * oc;
                    gdp_conv_prep(sg_proj, P, br.gdp.conv, sg_cst, sg.rows, tgs, sg_conv, nullptr, sg_ab, lab, br.gdp.a_log,
                                  br.gdp.dt_bias, st[r]);
                    gdp_conv_commit(sg_proj, P, 0, sg_cst, 1, sg.rows, tgs, st[r]);
                    gdp_gram(sg_conv, cc, sg_ab, lab, sg.rows, tgs, st[r]);
                    gdp_scan_prompt(sg_conv, cc, sg_ab, lab, sg_gst, sg_gst, sg.rows, tgs, sg_go, st[r]);
                }
            } else {
                for (const Seg& sg : segs) {
                    float* sg_cst = (r == 0 ? sg.s->gconv_ : sg.s->tp_gconv_[r]) + (size_t) br.state * (tgs.conv - 1) * cc;
                    const float* sg_proj = proj + (size_t) sg.row0 * P;
                    float* sg_conv = conv + (size_t) sg.row0 * cc;
                    float* sg_ab = ab + (size_t) sg.row0 * lab;
                    gdp_conv_prep(sg_proj, P, br.gdp.conv, sg_cst, sg.rows, tgs, sg_conv, nullptr, sg_ab, lab, br.gdp.a_log,
                                  br.gdp.dt_bias, st[r]);
                    gdp_conv_commit(sg_proj, P, 0, sg_cst, 1, sg.rows, tgs, st[r]);
                    gdp_gram(sg_conv, cc, sg_ab, lab, sg.rows, tgs, st[r]);
                }
                if (r == 0 && ctx.scan_fork >= 0) experts_beside_ctx();
                for (const Seg& sg : segs) {
                    float* sg_gst = (r == 0 ? sg.s->gs_ : sg.s->tp_gs_[r]) + (size_t) br.state * sf;
                    const float* sg_conv = conv + (size_t) sg.row0 * cc;
                    const float* sg_ab = ab + (size_t) sg.row0 * lab;
                    float* sg_go = go + (size_t) sg.row0 * oc;
                    gdp_scan_prompt(sg_conv, cc, sg_ab, lab, sg_gst, sg_gst, sg.rows, tgs, sg_go, st[r]);
                }
            }
        } else {
            static const bool tc_on = [] {
                const char* e = std::getenv("MISTRAL5_GDP_SCAN_TC");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            if (tc_on && rows >= tgs.conv - 1 && tgs.n == 3) {
                const size_t tc_bytes = (size_t) (r == 0 ? w.R : tw[r]->R) * (size_t) cc * sizeof(float);
                gdp_conv_prompt(proj, P, br.gdp.conv, cst, rows, tgs, conv, ab, lab, br.gdp.a_log, br.gdp.dt_bias, st[r]);
                if (r == 0 && ctx.scan_fork >= 0) experts_beside_ctx();
                gdp_scan_tc(proj, P, ab, lab, gst, gst, rows, tgs, go, st[r], conv, tc_bytes, false);
            } else {
                gdp_conv_prep(proj, P, br.gdp.conv, cst, rows, tgs, conv, nullptr, ab, lab, br.gdp.a_log, br.gdp.dt_bias, st[r]);
                gdp_conv_commit(proj, P, 0, cst, 1, rows, tgs, st[r]);
                gdp_gram(conv, cc, ab, lab, rows, tgs, st[r]);
                if (r == 0 && ctx.scan_fork >= 0) experts_beside_ctx();
                gdp_scan_prompt(conv, cc, ab, lab, gst, gst, rows, tgs, go, st[r]);
            }
        }
        void* gn_codes = chunk ? (r == 0 ? prompt->input_planes() : prompt->tp_input_planes(r))
                               : (r == 0 ? w.xq : tw[r]->xq);
        gdp_gate_norm(go, proj + cc, P, br.gdp.norm, eps, rows, tgs,
                      (is_v38 || is_v39) ? bs.verdict_gn[r] : nullptr, gn_codes,
                      chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, st[r]);
        if (chunk) {
            if (r == 0) prompt->mx8(br.gdp.out, nullptr, rows, upd, st[0]);
            else prompt->tp_mx8(r, br.gdp.out, nullptr, rows, upd, st[r]);
        } else {
            bk::native_mxfp8_mmvq(br.gdp.out.w, r == 0 ? w.xq : tw[r]->xq, upd, (int) br.gdp.out.K, (int) br.gdp.out.rows, rows,
                                  st[r]);
            if (is_v38 || is_v39) {
                const VerdictRankWeights& vr = m_.verdict().rank[r];
                const int oh = (int) tgs.out_cols();
                verdict_lora_a(bs.verdict_gn[r], is_v38 ? vr.o38_a : vr.o39_a, rows, oh, kVerdictRank,
                               bs.verdict_tmp[r], false, vmask, st[r]);
                if (is_v38 && r == 0) {
                    verdict_lora_a(bs.verdict_r38, vr.o38_a_skip, rows, 3 * E, kVerdictRank, bs.verdict_tmp[0], true,
                                   vmask, st[0]);
                }
                verdict_lora_b_add(bs.verdict_tmp[r], is_v38 ? vr.o38_b : vr.o39_b, rows, E, kVerdictRank, kVerdictMult,
                                   upd, E, vmask, st[r]);
            }
        }
    };

    const bool prof = (ctx.lane == 0) && chunk && tp_prof_enabled();
    const bool overlap_sh = tp_overlap_sh();
    const bool async_route = !fork && tp_async_route();
    const auto launch_async_route = [&](const MoeWeights& mw) {
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
        cudaEventRecord(ctx.fork_ev, st[0]);
        cudaStreamWaitEvent(ctx.side, ctx.fork_ev, 0);
        prompt->route(w.xr, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, ctx.side, /*use_side=*/true);
        prompt->latent(w.lat, rows, ctx.side);
        if (!prompt->experts_ep_start(mw.layer, w.ids, w.rw, rows, w.ex_rows, ctx.side))
            prompt->experts(mw.layer, w.ids, rows, w.ex_rows, ctx.side);
        cudaEventRecord(ctx.join_ev, ctx.side);
        ctx.scan_fork = -1;
    };
    if (prof) g_tp_prof.begin(m_.device(), st[0]);

    const auto& blocks0 = m_.blocks();
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks0.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        const BlockWeights& b0 = blocks0[bi];
        if (b0.b.kind == Kind::Mlp) {
            const size_t p_mlp = prof ? g_tp_prof.mark_start() : 0;
            const bool is_vm38 = verdict_any && (int) bi == m_.verdict().bi_38_mlp;
            const bool is_vm39 = verdict_any && (int) bi == m_.verdict().bi_39_mlp;
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const BlockWeights& br = m_.tp_blocks(r)[bi];
                step_r(r, {br.ffn.read, br.ffn_norm, xf_of(r), xq_of(r)}, {}, 1);
                if (is_vm38 || is_vm39) {
                    const VerdictRankWeights& vr = m_.verdict().rank[r];
                    const uint8_t* vmask = vmask_of(r);
                    void* xq_r = r == 0 ? w.xq : tw[r]->xq;
                    float* xf_r = r == 0 ? w.xf : tw[r]->xf;
                    float* ffh_r = r == 0 ? w.ffh : tw[r]->ffh;
                    float* upd_r = upd_p[r];
                    bk::native_mxfp8_mmvq(br.up.w, xq_r, ffh_r, (int) br.up.K, (int) br.up.rows, rows, st[r]);
                    verdict_lora_a(xf_r, is_vm38 ? vr.up38_a : vr.up39_a, rows, E, kVerdictRank, bs.verdict_tmp[r],
                                   false, vmask, st[r]);
                    verdict_lora_b_add(bs.verdict_tmp[r], is_vm38 ? vr.up38_b : vr.up39_b, rows, (int) br.up.rows,
                                       kVerdictRank, kVerdictMult, ffh_r, br.up.rows, vmask, st[r]);
                    relu2_q8_1(ffh_r, ffh_r, xq_r, (int64_t) rows * br.up.rows, g_.clamp, st[r]);
                    bk::native_mxfp8_mmvq(br.down.w, xq_r, upd_r, (int) br.down.K, (int) br.down.rows, rows, st[r]);
                    verdict_lora_a(ffh_r, is_vm38 ? vr.down38_a : vr.down39_a, rows, (int) br.up.rows, kVerdictRank,
                                   bs.verdict_tmp[r], false, vmask, st[r]);
                    verdict_lora_b_add(bs.verdict_tmp[r], is_vm38 ? vr.down38_b : vr.down39_b, rows, E, kVerdictRank,
                                       kVerdictMult, upd_r, E, vmask, st[r]);
                } else if (r == 0) {
                    if (chunk) prompt->mlp(br.up, br.down, w.xf, rows, w.upd, st[0]);
                    else window_mlp(w, br.up, br.down, rows, xq0 != nullptr);
                } else {
                    run_tp_dense(r, br.up, br.down, tw[r]->xf, tw[r]->upd);
                }
            }
            if (prof) g_tp_prof.mark_end(kTpMlpComp, p_mlp);
            cudaSetDevice(m_.device());
            const size_t p_mlpar = prof ? g_tp_prof.mark_start() : 0;
            tp_ar->allreduce(upd_cp, nullptr, upd_p, vst, (int64_t) rows * E);
            if (prof) g_tp_prof.mark_end(kTpMlpAr, p_mlpar);
            for (int r = 0; r < N; ++r) {
                const BlockWeights& br = m_.tp_blocks(r)[bi];
                pend[r] = {upd_p[r], br.ffn.write, br.ffn.retain};
            }
            continue;
        }

        if (b0.b.kind == Kind::Gdp) {
            if (b0.moe.layer >= 0) {
                const size_t p_mr = prof ? g_tp_prof.mark_start() : 0;
                step_r(0, {b0.moe.read, b0.moe.norm, w.xr, nullptr}, {b0.attn.read, b0.attn_norm, w.xa, xq0}, 2);
                if (verdict_any && (int) bi == m_.verdict().bi_37) {
                    verdict_rms_streams(w.streams, rows, E, 1e-5f, bs.verdict_r37, vmask_of(0), st[0]);
                }
                if (fork) {
                    const bool pre_q = moe_route(w, b0.moe, w.xr, rows, true);
                    cudaEventRecord(ctx.fork_ev, st[0]);
                    cudaStreamWaitEvent(ctx.side, ctx.fork_ev, 0);
                    std::swap(stream_, side_);
                    {
                        const bk::PdlScope pdl(true, true);
                        decode_own(w, b0.moe, rows, pre_q);
                    }
                    std::swap(stream_, side_);
                    cudaEventRecord(ctx.join_ev, ctx.side);
                } else if (async_route) {
                    launch_async_route(b0.moe);
                } else {
                    moe_start_chunk(b0.moe, true);
                }
                if (prof) g_tp_prof.mark_end(kTpMoeRoute, p_mr);
                for (int r = 1; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    const BlockWeights& br = m_.tp_blocks(r)[bi];
                    step_r(r, {br.attn.read, br.attn_norm, tw[r]->xa, xq_of(r)}, {}, 1);
                }
            } else {
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    const BlockWeights& br = m_.tp_blocks(r)[bi];
                    step_r(r, {br.attn.read, br.attn_norm, xa_of(r), xq_of(r)}, {}, 1);
                    if (r == 0 && verdict_any && (int) bi == m_.verdict().bi_38_gdp) {
                        verdict_rms_streams(w.streams, rows, E, 1e-5f, bs.verdict_r38, vmask_of(0), st[0]);
                    }
                }
            }
            const size_t p_gdp = prof ? g_tp_prof.mark_start() : 0;
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                run_tp_gdp(r, m_.tp_blocks(r)[bi], bi);
            }
            if (prof) g_tp_prof.mark_end(kTpGdpComp, p_gdp);
            cudaSetDevice(m_.device());
            const size_t p_gdpar = prof ? g_tp_prof.mark_start() : 0;
            if (prof) tp_ar->set_prof(&g_tp_prof.ar_gdp);
            tp_ar->allreduce(upd_cp, nullptr, upd_p, vst, (int64_t) rows * E);
            if (prof) {
                tp_ar->set_prof(nullptr);
                g_tp_prof.mark_end(kTpGdpAr, p_gdpar);
            }
            if (m_.dwm_loaded()) {
                const DwmBlock& dw = m_.dwm_block(bi);
                if (dw.wo_alpha != 0.0f) {
                    for (int r = 0; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        apply_dwm_tp(r, upd_p[r], dw, dw.wo_alpha, true);
                    }
                    cudaSetDevice(m_.device());
                }
            }
            for (int r = 0; r < N; ++r) {
                const BlockWeights& br = m_.tp_blocks(r)[bi];
                pend[r] = {upd_p[r], br.attn.write, br.attn.retain};
            }
        } else if (m_.tp_sdsa_sharded()) {
            // Phase 2 Split-KV + SDSA TP across all N ranks.
            if (b0.moe.layer >= 0) {
                const size_t p_mr = prof ? g_tp_prof.mark_start() : 0;
                step_r(0, {b0.moe.read, b0.moe.norm, w.xr, nullptr}, {b0.attn.read, b0.attn_norm, w.xa, xq0}, 2);
                if (fork) {
                    const bool pre_q = moe_route(w, b0.moe, w.xr, rows, true);
                    cudaEventRecord(ctx.fork_ev, st[0]);
                    cudaStreamWaitEvent(ctx.side, ctx.fork_ev, 0);
                    std::swap(stream_, side_);
                    {
                        const bk::PdlScope pdl(true, true);
                        decode_own(w, b0.moe, rows, pre_q);
                    }
                    std::swap(stream_, side_);
                    cudaEventRecord(ctx.join_ev, ctx.side);
                } else if (async_route) {
                    launch_async_route(b0.moe);
                } else {
                    moe_start_chunk(b0.moe, false);
                }
                if (prof) g_tp_prof.mark_end(kTpMoeRoute, p_mr);
                for (int r = 1; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    const BlockWeights& br = m_.tp_blocks(r)[bi];
                    step_r(r, {br.attn.read, br.attn_norm, tw[r]->xa, xq_of(r)}, {}, 1);
                }
            } else {
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    const BlockWeights& br = m_.tp_blocks(r)[bi];
                    step_r(r, {br.attn.read, br.attn_norm, xa_of(r), xq_of(r)}, {}, 1);
                }
            }
            sdsa_tp_ctx(ctx, w, (int) bi, b0.state, rows, keys, chunk, batch);
            if (m_.dwm_loaded()) {
                const DwmBlock& dw = m_.dwm_block(bi);
                if (dw.wo_alpha != 0.0f) {
                    for (int r = 0; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        apply_dwm_tp(r, upd_p[r], dw, dw.wo_alpha, true);
                    }
                    cudaSetDevice(m_.device());
                }
            }
            for (int r = 0; r < N; ++r) {
                const BlockWeights& br = m_.tp_blocks(r)[bi];
                pend[r] = {upd_p[r], br.attn.write, br.attn.retain};
            }
        } else {
            // SDSA layer: runs on Rank 0 (no KV replication on Ranks 1..N-1), broadcasts w.upd to peers.
            if (b0.moe.layer >= 0) {
                step_r(0, {b0.moe.read, b0.moe.norm, w.xr, nullptr}, {b0.attn.read, b0.attn_norm, w.xa, xq0}, 2);
                if (fork) {
                    const bool pre_q = moe_route(w, b0.moe, w.xr, rows, true);
                    cudaEventRecord(ctx.fork_ev, st[0]);
                    cudaStreamWaitEvent(ctx.side, ctx.fork_ev, 0);
                    std::swap(stream_, side_);
                    {
                        const bk::PdlScope pdl(true, true);
                        decode_own(w, b0.moe, rows, pre_q);
                    }
                    std::swap(stream_, side_);
                    cudaEventRecord(ctx.join_ev, ctx.side);
                } else {
                    moe_start_chunk(b0.moe, false);
                }
            } else {
                step_r(0, {b0.attn.read, b0.attn_norm, w.xa, xq0}, {}, 1);
            }
            for (int r = 1; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                step_r(r, {}, {}, 0);   // commit pending residual into tw[r]->streams
            }
            cudaSetDevice(m_.device());
            sdsa(w, b0.sdsa, caches_[(size_t) b0.state], w.xa, rows, pos, keys, w.upd, xq0 != nullptr, b0.state);
            if (m_.dwm_loaded()) {
                const DwmBlock& dw = m_.dwm_block(bi);
                apply_dwm_tp(0, w.upd, dw, dw.wo_alpha, true);
            }
            if (ctx.scan_fork >= 0) experts_beside_ctx();
            tp_ar->broadcast(w.upd, upd_p, vst, (int64_t) rows * E);
            for (int r = 0; r < N; ++r) {
                const BlockWeights& br = m_.tp_blocks(r)[bi];
                pend[r] = {upd_p[r], br.attn.write, br.attn.retain};
            }
        }

        if (b0.moe.layer < 0) continue;

        // Shared expert (TP=N) + fused Rank-0 routed MoE output in ONE AllReduce!
        const bool wait_before_sh = !fork && !overlap_sh;
        const size_t p_mw_pre = (prof && wait_before_sh) ? g_tp_prof.mark_start() : 0;
        if (wait_before_sh) {
            cudaSetDevice(m_.device());
            cudaStreamWaitEvent(st[0], ctx.join_ev, 0);
            if (prof) g_tp_prof.mark_end(kTpMoeWaitFinish, p_mw_pre);
        }
        const size_t p_sh = prof ? g_tp_prof.mark_start() : 0;
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            const BlockWeights& br = m_.tp_blocks(r)[bi];
            step_r(r, {br.ffn.read, br.ffn_norm, xf_of(r), xq_of(r)}, {}, 1);
            if (r == 0) {
                if (chunk) prompt->mlp(br.moe.sh_up, br.moe.sh_down, w.xf, rows, w.upd, st[0]);
                else window_mlp(w, br.moe.sh_up, br.moe.sh_down, rows, xq0 != nullptr);
                if (verdict_any && (int) bi == m_.verdict().bi_37) {
                    const VerdictRankWeights& vr = m_.verdict().rank[0];
                    verdict_lora_a(bs.verdict_r37, vr.shared37_a, rows, 3 * E, kVerdictRank, bs.verdict_tmp[0], false,
                                   vmask_of(0), st[0]);
                    verdict_lora_b_add(bs.verdict_tmp[0], vr.shared37_b, rows, E, kVerdictRank, kVerdictMult, w.upd, E,
                                       vmask_of(0), st[0]);
                }
            } else {
                run_tp_dense(r, br.moe.sh_up, br.moe.sh_down, tw[r]->xf, tw[r]->upd);
            }
            if (m_.dwm_loaded()) {
                const DwmBlock& dw = m_.dwm_block(bi);
                apply_dwm_tp(r, upd_p[r], dw, dw.sh_alpha, false);
            }
        }
        if (prof) g_tp_prof.mark_end(kTpSharedExp, p_sh);
        cudaSetDevice(m_.device());
        const size_t p_mf = prof ? g_tp_prof.mark_start() : 0;
        if (!wait_before_sh) cudaStreamWaitEvent(st[0], ctx.join_ev, 0);
        const float* extra_p[TpAllReduce::kMaxRanks] = {w.routed, nullptr, nullptr, nullptr};
        if (m_.tp_lat_up_sharded()) {
            const int64_t lth = g_.n_latent / N;
            if (chunk) {
                if (!prompt->experts_ep_finish(rows, b0.moe.lat_norm, eps, w.latn, st[0]))
                    latent_combine(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, b0.moe.lat_norm, eps, w.latn, st[0]);
                pack_lat_shards_bf16(w.latn, prompt->xb_buf(), rows, g_.n_latent, N, st[0]);
                for (int r = 1; r < N; ++r) {
                    cudaMemcpyPeerAsync(prompt->tp_xb_buf(r), m_.tp_dev(r),
                                        prompt->xb_buf() + (size_t) r * (size_t) rows * (size_t) lth, m_.tp_dev(0),
                                        (size_t) rows * (size_t) lth * sizeof(uint16_t), st[0]);
                }
                tp_ar->sync_rank0_to_peers(vst);
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    float* dst = (r == 0) ? w.routed : tw[r]->xf;
                    if (r == 0) prompt->bf16_xb(b0.moe.lat_up.w, E, lth, rows, dst, E, st[0]);
                    else prompt->tp_bf16_xb(r, m_.tp_blocks(r)[bi].moe.lat_up.w, E, lth, rows, dst, E, st[r]);
                    if (m_.dwm_loaded()) {
                        const DwmBlock& dw = m_.dwm_block(bi);
                        apply_dwm_tp(r, dst, dw, dw.routed_alpha, false);
                    }
                    extra_p[r] = dst;
                }
                cudaSetDevice(m_.device());
            } else {
                const BlockWeights* nb = bi + 1 < blocks0.size() ? &blocks0[bi + 1] : nullptr;
                const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
                moe_finish(w, b0.moe, rows, true, w.routed, warm, /*skip_lat_up=*/true);
                pack_lat_peer_shards_f32(w.latn, w.ffh, rows, g_.n_latent, N, st[0]);
                for (int r = 1; r < N; ++r) {
                    cudaMemcpyPeerAsync(tw[r]->latn, m_.tp_dev(r),
                                        w.ffh + (size_t) (r - 1) * (size_t) rows * (size_t) lth, m_.tp_dev(0),
                                        (size_t) rows * (size_t) lth * sizeof(float), st[0]);
                }
                tp_ar->sync_rank0_to_peers(vst);
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    float* dst = (r == 0) ? w.routed : tw[r]->xf;
                    if (r == 0)
                        bk::bf16_gemv_fp32_mmvf_multi(w.latn, g_.n_latent, b0.moe.lat_up.w, dst, E, lth, E, rows, st[0]);
                    else
                        bk::bf16_gemv_fp32_mmvf_multi(tw[r]->latn, lth, m_.tp_blocks(r)[bi].moe.lat_up.w, dst, E, lth, E, rows, st[r]);
                    if (m_.dwm_loaded()) {
                        const DwmBlock& dw = m_.dwm_block(bi);
                        apply_dwm_tp(r, dst, dw, dw.routed_alpha, false);
                    }
                    extra_p[r] = dst;
                }
                cudaSetDevice(m_.device());
            }
            if (prof) g_tp_prof.mark_end(kTpMoeWaitFinish, p_mf);
        } else {
            if (chunk) {
                if (!prompt->experts_ep_finish(rows, b0.moe.lat_norm, eps, w.latn, st[0]))
                    latent_combine(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, b0.moe.lat_norm, eps, w.latn, st[0]);
                prompt->bf16(b0.moe.lat_up.w, E, g_.n_latent, w.latn, rows, w.routed, E, st[0]);
            } else {
                const BlockWeights* nb = bi + 1 < blocks0.size() ? &blocks0[bi + 1] : nullptr;
                const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
                moe_finish(w, b0.moe, rows, true, w.routed, warm);
            }
            if (m_.dwm_loaded()) {
                const DwmBlock& dw = m_.dwm_block(bi);
                apply_dwm_tp(0, w.routed, dw, dw.routed_alpha, false);
            }
            if (prof) g_tp_prof.mark_end(kTpMoeWaitFinish, p_mf);
        }
        const size_t p_moear = prof ? g_tp_prof.mark_start() : 0;
        if (prof) tp_ar->set_prof(&g_tp_prof.ar_moe);
        tp_ar->allreduce(upd_cp, extra_p, upd_p, vst, (int64_t) rows * E);
        if (prof) {
            tp_ar->set_prof(nullptr);
            g_tp_prof.mark_end(kTpMoeAr, p_moear);
        }
        for (int r = 0; r < N; ++r) {
            const BlockWeights& br = m_.tp_blocks(r)[bi];
            pend[r] = {upd_p[r], br.ffn.write, br.ffn.retain};
        }
    }

    if (only_block >= 0) {
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            step_r(r, {}, {}, 0);
        }
        cudaSetDevice(m_.device());
        if (prof) g_tp_prof.finish(rows, keys, tp_ar);
        return;
    }

    const size_t p_hd = prof ? g_tp_prof.mark_start() : 0;
    for (int r = 0; r < N; ++r) {
        cudaSetDevice(m_.tp_dev(r));
        step_r(r, {m_.tp_readout(r), m_.tp_output_norm(r), hn_of(r), nullptr}, {}, 1);
    }
    cudaSetDevice(m_.device());
    if (!segs.empty()) {
        if (window)
            for (const Seg& sg : segs)
                cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, st[0]);
        if (head > 0) {
            if (verdict_all) {
                const VerdictRankWeights& vr = m_.verdict().rank[0];
                verdict_head_compact(w.hn, vr.head, vr.letters, kVerdictLetters, rows, E, bs.verdict_logits,
                                     bs.verdict_picks, nullptr, st[0]);
                cudaMemcpyAsync(bs.verdict_logits_h, bs.verdict_logits,
                                (size_t) rows * kVerdictLetters * sizeof(float), cudaMemcpyDeviceToHost, st[0]);
                cudaMemcpyAsync(bs.verdict_picks_h, bs.verdict_picks,
                                (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, st[0]);
            } else {
                std::vector<int> nv_rows;
                nv_rows.reserve((size_t) rows);
                for (const Seg& sg : segs) {
                    if (sg.s->verdict_on_ || sg.head <= 0) continue;
                    const int r_start = sg.row0 + sg.rows - sg.head;
                    for (int row = r_start; row < sg.row0 + sg.rows; ++row) nv_rows.push_back(row);
                }
                if (!nv_rows.empty()) {
                    const int K = (int) nv_rows.size();
                    const bool direct = (K == rows) || is_identity_prefix(nv_rows);
                    if (m_.tp_head_sharded()) {
                        const float* lg_cp[TpAllReduce::kMaxRanks] = {};
                        for (int r = 0; r < N; ++r) {
                            cudaSetDevice(m_.tp_dev(r));
                            const Mx8& hm = m_.tp_head(r);
                            const float* h_in = (r == 0 ? w.hn : tw[r]->hn);
                            if (!direct) {
                                float* h_tmp = (r == 0 ? w.xa : tw[r]->xa);
                                compact_rows_f32(h_in, h_tmp, nv_rows, E, st[r]);
                                h_in = h_tmp;
                            }
                            if (r == 0) mx8(w, hm, h_in, K, bs.tp_logits[0]);
                            else {
                                bk::native_quantize_q8_1(h_in, tw[r]->xq, (int) hm.K, K, st[r]);
                                bk::native_mxfp8_mmvq(hm.w, tw[r]->xq, bs.tp_logits[r], (int) hm.K, (int) hm.rows, K, st[r]);
                            }
                            lg_cp[r] = bs.tp_logits[r];
                        }
                        cudaSetDevice(m_.device());
                        if (ctx.batch_tp_greedy) {
                            tp_ar->argmax_sharded(lg_cp, bs.tp_greedy_picks, vst, K, g_.n_vocab / N);
                            cudaMemcpyAsync(bs.tp_greedy_picks_h, bs.tp_greedy_picks,
                                            (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost, st[0]);
                        } else {
                            tp_ar->gather_rows_2d(lg_cp, bs.logits, vst, K, g_.n_vocab / N);
                        }
                    } else {
                        const float* h_in = w.hn;
                        if (!direct) {
                            compact_rows_f32(w.hn, w.xa, nv_rows, E, st[0]);
                            h_in = w.xa;
                        }
                        mx8(w, m_.head(), h_in, K, bs.logits);
                    }
                    if (!direct && !ctx.batch_tp_greedy) scatter_rows_f32_inplace(bs.logits, nv_rows, g_.n_vocab, st[0]);
                }
                if (verdict_any) {
                    const VerdictRankWeights& vr = m_.verdict().rank[0];
                    if (batch_verdict_compact_) {
                        verdict_head_compact(w.hn, vr.head, vr.letters, kVerdictLetters, rows, E, bs.verdict_logits,
                                             bs.verdict_picks, vmask_of(0), st[0]);
                        cudaMemcpyAsync(bs.verdict_logits_h, bs.verdict_logits,
                                        (size_t) rows * kVerdictLetters * sizeof(float), cudaMemcpyDeviceToHost, st[0]);
                        cudaMemcpyAsync(bs.verdict_picks_h, bs.verdict_picks,
                                        (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, st[0]);
                    } else {
                        verdict_head_replace(w.hn, vr.head, vr.letters, kVerdictLetters, rows, E, g_.n_vocab, bs.logits,
                                             vmask_of(0), st[0]);
                    }
                }
            }
        }
        if (prof) {
            g_tp_prof.mark_end(kTpHead, p_hd);
            g_tp_prof.finish(rows, keys, tp_ar);
        }
        return;
    }
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st[0]);
    if (head > 0) {
        if (verdict_all) {
            tp_greedy_compact_ = false;
            tp_greedy_row0_ = -1;
            const VerdictRankWeights& vr = m_.verdict().rank[0];
            if (head == 1) {
                verdict_head_compact(w.hn + (size_t) (rows - 1) * E, vr.head, vr.letters, kVerdictLetters, 1, E,
                                     bs.verdict_logits, bs.verdict_picks, nullptr, st[0]);
                cudaMemcpyAsync(bs.verdict_logits_h, bs.verdict_logits,
                                (size_t) kVerdictLetters * sizeof(float), cudaMemcpyDeviceToHost, st[0]);
                cudaMemcpyAsync(bs.verdict_picks_h, bs.verdict_picks, sizeof(int32_t), cudaMemcpyDeviceToHost, st[0]);
                verdict_compact_ = true;
                verdict_compact_row_ = 0;
            } else {
                verdict_compact_ = false;
                verdict_compact_row_ = -1;
                verdict_head_replace(w.hn + (size_t) (rows - head) * E, vr.head, vr.letters, kVerdictLetters, head, E,
                                     g_.n_vocab, logits_, nullptr, st[0]);
            }
        } else {
            verdict_compact_ = false;
            verdict_compact_row_ = -1;
            if (m_.tp_head_sharded()) {
                const float* lg_cp[TpAllReduce::kMaxRanks] = {};
                const size_t hoff = (size_t) (rows - head) * E;
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    const Mx8& hm = m_.tp_head(r);
                    if (r == 0) mx8(w, hm, w.hn + hoff, head, bs.tp_logits[0]);
                    else {
                        bk::native_quantize_q8_1(tw[r]->hn + hoff, tw[r]->xq, (int) hm.K, head, st[r]);
                        bk::native_mxfp8_mmvq(hm.w, tw[r]->xq, bs.tp_logits[r], (int) hm.K, (int) hm.rows, head, st[r]);
                    }
                    lg_cp[r] = bs.tp_logits[r];
                }
                cudaSetDevice(m_.device());
                if (ctx.tp_greedy && !verdict_any) {
                    tp_ar->argmax_sharded(lg_cp, bs.tp_greedy_picks, vst, head, g_.n_vocab / N);
                    cudaMemcpyAsync(bs.tp_greedy_picks_h, bs.tp_greedy_picks,
                                    (size_t) head * sizeof(int32_t), cudaMemcpyDeviceToHost, st[0]);
                    tp_greedy_compact_ = true;
                    tp_greedy_row0_ = 0;
                } else {
                    tp_ar->gather_rows_2d(lg_cp, logits_, vst, head, g_.n_vocab / N);
                    tp_greedy_compact_ = false;
                    tp_greedy_row0_ = -1;
                }
            } else {
                tp_greedy_compact_ = false;
                tp_greedy_row0_ = -1;
                mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_);
            }
            if (verdict_any) {
                const VerdictRankWeights& vr = m_.verdict().rank[0];
                verdict_head_replace(w.hn + (size_t) (rows - head) * E, vr.head, vr.letters, kVerdictLetters, head, E,
                                     g_.n_vocab, logits_, nullptr, st[0]);
            }
        }
    }
    if (prof) {
        g_tp_prof.mark_end(kTpHead, p_hd);
        g_tp_prof.finish(rows, keys, tp_ar);
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err,
                             bool* compact) {
    if (verdict_compact_) {
        const bool greedy_ok = rows == 1 && !draws_.bias() && (r.history == nullptr || r.history_len == 0) &&
                               (!r.sampling || ((r.sampling->greedy || r.sampling->temperature <= 0.0f) &&
                                                r.sampling->think_temperature <= 0.0f && !r.sampling->allow_mask &&
                                                !r.sampling->logit_bias && !r.sampling->top_ids));
        if (greedy_ok) {
            bk::SamplerParams sp;
            if (r.sampling) sp = *r.sampling;
            else {
                sp.greedy = true;
                sp.temperature = 0.f;
            }
            sp.counter += (uint64_t) t0;
            sp.logit_bias = nullptr;
            sampling_ = sp;
            history_len_ = 0;
            if (compact) *compact = false;
            return m_.batch().verdict_picks_h + verdict_compact_row_;
        }
        if (!materialize_verdict_logits(err)) return nullptr;
    }
    if (tp_greedy_compact_) {
        if (tp_greedy_row0_ >= 0 && tp_greedy_req_ok(verdict_on_, draws_.bias(), r, false)) {
            bk::SamplerParams sp;
            if (r.sampling) sp = *r.sampling;
            else {
                sp.greedy = true;
                sp.temperature = 0.f;
            }
            sp.counter += (uint64_t) t0;
            sp.logit_bias = nullptr;
            sampling_ = sp;
            history_len_ = 0;
            if (compact) *compact = false;
            return m_.batch().tp_greedy_picks_h + tp_greedy_row0_;
        }
        if (!ensure_exact_logits(err)) return nullptr;
    }
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) w_.R * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    if (compact) {
        *compact = m_.slots() == 1 && m_.batch_rows() == 0 && !history_len_ &&
                   bk::try_sample_compact(logits_, rows, g_.n_vocab, sp, pick_, w_.xa,
                                          (size_t) w_.R * g_.n_embd * sizeof(float), st);
    }
    if (!compact || !*compact)
        bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
