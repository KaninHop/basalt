// src/models/mistral5/session_batch.cpp - a Mistral 5 session's hooks for the batch driver (model/batch_driver.hpp): the
// running slots' windows as one forward on the shared batch scratch. The products, the router, the latent projections and
// the experts run once over every row (each row bitwise what it is in its own window: the window kernels' columns do not
// depend on each other); each segment's DeltaProduct recurrence and sparse attention run on its own session's state and
// caches (session_forward.cpp, segs_). Every session runs on the model's one stream.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace bk = basalt::kernels;

namespace basalt::models::mistral5 {

model::BatchShared& Session::batch_shared() { return m_.batch().shared; }

// The session's last window settled and its prompt's room back, as a window of its own starts.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (m_.tp2()) {   // a tensor pair runs one slot: its windows are the session's own (decode_window)
        err = "--gpu-mode tensor runs no batch windows";
        return false;
    }
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    if (!ensure(r.pos + r.n_tokens, refused, err)) return false;   // a refusal leaves the state as it was
    if ((m_.tp_size() <= 1 || (m_.tier() && m_.tier()->closed_wanted(0) > 0)) && !prompt_end(err)) return false;
    stale_ = true;   // until the window is in (batch_end)
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    return true;
}

// On the leader: the experts' tables follow the last window's choices, the segments and their keys' bounds (the graph's
// launches depend on them), every row's token and position to the card.
bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    BatchScratch& b = m_.batch();
    if (v.w.rows > b.w.R) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(b.w.R) + ")";
        return false;
    }
    if (!m_.experts()->begin_window(stream_, err) || !m_.experts()->launch_peers(v.w.rows, err)) return false;
    segs_.clear();
    any_head_ = false;
    batch_dwm_any_ = false;
    batch_dwm_all_ = (v.n > 0);
    batch_verdict_any_ = false;
    batch_verdict_compact_ = true;
    batch_verdict_all_ = (v.n > 0);
    batch_tp_greedy_ = false;
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys, v.head[i]});
        key.push_back((uint64_t) keys);
        any_head_ = any_head_ || v.head[i] > 0;
        batch_dwm_any_ = batch_dwm_any_ || s->dwm_on_;
        batch_dwm_all_ = batch_dwm_all_ && s->dwm_on_;
        if (s->verdict_on_ && v.head[i] != 1) batch_verdict_compact_ = false;
        const bool v_on = s->verdict_on_ && v.head[i] > 0;
        batch_verdict_any_ = batch_verdict_any_ || v_on;
        batch_verdict_all_ = batch_verdict_all_ && v_on && sg.rows == 1;
    }
    if (m_.tp_head_sharded() && tp_greedy_shard_enabled() && any_head_ && !batch_verdict_all_) {
        bool ok_g = true;
        int nv_head_segs = 0;
        for (int i = 0; i < v.n; ++i) {
            const Session* s = static_cast<const Session*>(v.ss[i]);
            if (s->verdict_on_ || v.head[i] <= 0) continue;
            ++nv_head_segs;
            if (!tp_greedy_req_ok(s->verdict_on_, s->draws_.bias(), v.reqs[i], v.reqs[i].logits != nullptr))
                ok_g = false;
        }
        batch_tp_greedy_ = ok_g && nv_head_segs > 0;
    }
    append_batch_graph_key(key, any_head_, m_.experts()->all_on_card());
    key.push_back(batch_dwm_any_ ? (batch_dwm_all_ ? 1u : 2u) : 0u);
    key.push_back(batch_verdict_any_ ? (batch_verdict_all_ ? 1u : 2u) : 0u);
    key.push_back(batch_tp_greedy_ ? 1u : 0u);
    bool partial_head = false;
    for (int i = 0; i < v.n; ++i)
        if (v.head[i] != v.w.segs[(size_t) i].rows) {
            partial_head = true;
            break;
        }
    if (any_head_ && ((batch_verdict_any_ && !batch_verdict_all_) || partial_head)) {
        for (int i = 0; i < v.n; ++i) {
            const Session* s = static_cast<const Session*>(v.ss[i]);
            const uint64_t vflag = (s->verdict_on_ && v.head[i] > 0) ? 1ull : 0ull;
            key.push_back(((uint64_t) (uint32_t) v.head[i] << 1) | vflag);
        }
    }
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + (size_t) slot * 3 * b.w.R;
    std::fill(io, io + 2 * b.w.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + b.w.R);
    adapted_ = adapter_ >= 0;   // (a batch's rows are all the base model's or all adapters')
    for (const Seg& sg : segs_)
        if (adapted_) std::fill_n(io + 2 * b.w.R + sg.row0, sg.rows, sg.s->adapter_);
    cudaMemcpyAsync(b.w.io, io, (size_t) (adapted_ ? 3 : 2) * b.w.R * 4, cudaMemcpyHostToDevice, stream_);
    if (m_.tp_size() > 1 && batch_captured() && (m_.embedding_host() || m_.tp_sdsa_sharded())) {
        const bool copy_tok = m_.embedding_host();
        const bool copy_pos = m_.tp_sdsa_sharded();
        for (int r = 1; r < m_.tp_size(); ++r) {
            cudaSetDevice(m_.tp_dev(r));
            TpWork& tw = b.tp_batch[r];
            const cudaStream_t st = m_.tp_stream(r);
            if (copy_tok) cudaMemcpyAsync(tw.io, io, (size_t) v.w.rows * 4, cudaMemcpyHostToDevice, st);
            if (copy_pos) cudaMemcpyAsync(tw.io + tw.R, io + b.w.R, (size_t) v.w.rows * 4, cudaMemcpyHostToDevice, st);
        }
        cudaSetDevice(m_.device());
    }
    if (m_.dwm_loaded() && batch_dwm_any_ && !batch_dwm_all_) {
        uint8_t* dh = b.row_dwm_h + (size_t) slot * kTpRowTableCap;
        std::fill(dh, dh + v.w.rows, (uint8_t) 0);
        for (const Seg& sg : segs_) {
            const uint8_t on = sg.s->dwm_on_ ? 1u : 0u;
            std::fill(dh + sg.row0, dh + sg.row0 + sg.rows, on);
        }
        cudaMemcpyAsync(b.row_dwm[0], dh, (size_t) v.w.rows, cudaMemcpyHostToDevice, stream_);
        if (m_.tp_size() > 1) {
            for (int r = 1; r < m_.tp_size(); ++r) {
                cudaSetDevice(m_.tp_dev(r));
                cudaMemcpyAsync(b.row_dwm[r], dh, (size_t) v.w.rows, cudaMemcpyHostToDevice, m_.tp_stream(r));
            }
            cudaSetDevice(m_.device());
        }
    }
    if (m_.verdict_loaded() && batch_verdict_any_) {
        uint8_t* vh = b.row_verdict_h + (size_t) slot * kTpRowTableCap;
        std::fill(vh, vh + v.w.rows, (uint8_t) 0);
        for (int i = 0; i < v.n; ++i) {
            const Seg& sg = segs_[(size_t) i];
            const uint8_t on = (sg.s->verdict_on_ && v.head[i] > 0) ? 1u : 0u;
            std::fill(vh + sg.row0, vh + sg.row0 + sg.rows, on);
        }
        cudaMemcpyAsync(b.row_verdict[0], vh, (size_t) v.w.rows, cudaMemcpyHostToDevice, stream_);
        if (m_.tp_size() > 1) {
            for (int r = 1; r < m_.tp_size(); ++r) {
                cudaSetDevice(m_.tp_dev(r));
                cudaMemcpyAsync(b.row_verdict[r], vh, (size_t) v.w.rows, cudaMemcpyHostToDevice, m_.tp_stream(r));
            }
            cudaSetDevice(m_.device());
        }
    }
    stage_row_kv(slot, false);
    if (m_.tp_size() > 1 && batch_captured()) {
        void* vst[TpAllReduce::kMaxRanks] = {stream_};
        for (int r = 1; r < m_.tp_size(); ++r) vst[r] = m_.tp_stream(r);
        m_.tp_ar()->sync_peers_to_rank0(vst);
    }
    cudaEventRecord(b.stage_ev[slot], stream_);
    return check(err);
}

// The row tables of the segments (staging `slot`): every sparse attention layer's cache of each row, and with `mtp` the
// MTP block's.
void Session::stage_row_kv(int slot, bool mtp) {
    BatchScratch& b = m_.batch();
    const int L = g_.sdsa_layers() + 1;
    const uint8_t** h = b.row_kv_h + (size_t) slot * 2 * L * kBatchCap;
    const uint8_t** hi = h + (size_t) L * kBatchCap;   // the indexer keys' table after the keys'
    for (const Seg& sg : segs_)
        for (int r = sg.row0; r < sg.row0 + sg.rows; ++r) {
            if (mtp) {
                h[(size_t) (L - 1) * kBatchCap + r] = sg.s->mtp_cache_.kv;
                hi[(size_t) (L - 1) * kBatchCap + r] = sg.s->mtp_cache_.idx;
            } else
                for (int l = 0; l + 1 < L; ++l) {
                    h[(size_t) l * kBatchCap + r] = sg.s->caches_[(size_t) l].kv;
                    hi[(size_t) l * kBatchCap + r] = sg.s->caches_[(size_t) l].idx;
                }
        }
    const size_t first = mtp ? (size_t) (L - 1) * kBatchCap : 0, n = mtp ? kBatchCap : (size_t) (L - 1) * kBatchCap;
    cudaMemcpyAsync(b.row_kv + first, h + first, n * sizeof(void*), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(b.row_ik + first, hi + first, n * sizeof(void*), cudaMemcpyHostToDevice, stream_);
    if (mtp) {
        if (m_.tp_mtp_sharded()) {
            const int Ls = g_.sdsa_layers();
            const int Ls_alloc = Ls + 1;
            const size_t off = (size_t) Ls * kBatchCap;
            const size_t bytes = (size_t) kBatchCap * sizeof(void*);
            for (int tr = 0; tr < m_.tp_size(); ++tr) {
                const uint8_t** th = b.tp_row_kv_h[tr] + (size_t) slot * 2 * (size_t) Ls_alloc * kTpRowTableCap;
                const uint8_t** thi = th + (size_t) Ls_alloc * kTpRowTableCap;
                for (const Seg& sg : segs_)
                    for (int row = sg.row0; row < sg.row0 + sg.rows; ++row) {
                        th[off + row] = sg.s->tp_caches_[tr][(size_t) Ls].kv;
                        thi[off + row] = sg.s->tp_caches_[tr][(size_t) Ls].idx;
                    }
                cudaSetDevice(m_.tp_dev(tr));
                const cudaStream_t st = m_.tp_stream(tr);
                cudaMemcpyAsync(b.tp_sdsa[tr].row_kv + off, th + off, bytes, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(b.tp_sdsa[tr].row_ik + off, thi + off, bytes, cudaMemcpyHostToDevice, st);
            }
            cudaSetDevice(m_.device());
        }
        return;
    }
    GdpSeg* gs = b.gseg_h + (size_t) slot * basalt::kernels::kWindowSegsMax;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Session& t = *segs_[i].s;
        // a one-row segment cannot be rolled back (the next call keeps its row), so its scan updates the kept state in place
        gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_, segs_[i].rows == 1 ? t.gs_ : t.gs_win_, segs_[i].row0,
                       segs_[i].rows};
    }
    cudaMemcpyAsync(b.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, stream_);
    if (m_.tp_size() > 1) {
        for (int r = 1; r < m_.tp_size(); ++r) {
            GdpSeg* tgs = b.tp_gseg_h[r] + (size_t) slot * basalt::kernels::kWindowSegsMax;
            for (size_t i = 0; i < segs_.size(); ++i) {
                const Session& t = *segs_[i].s;
                tgs[i] = GdpSeg{t.tp_gconv_[r], t.tp_rec_in_[r], t.tp_rec_conv_[r], t.tp_rec_ab_[r],
                                t.tp_gs_[r], segs_[i].rows == 1 ? t.tp_gs_[r] : t.tp_gs_win_[r],
                                segs_[i].row0, segs_[i].rows};
            }
            cudaSetDevice(m_.tp_dev(r));
            cudaMemcpyAsync(b.tp_gseg[r], tgs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, m_.tp_stream(r));
        }
        if (m_.tp_sdsa_sharded()) {
            const int Ls = g_.sdsa_layers();
            const int Ls_alloc = Ls + (m_.tp_mtp_sharded() ? 1 : 0);
            for (int tr = 0; tr < m_.tp_size(); ++tr) {
                const uint8_t** th = b.tp_row_kv_h[tr] + (size_t) slot * 2 * (size_t) Ls_alloc * kTpRowTableCap;
                const uint8_t** thi = th + (size_t) Ls_alloc * kTpRowTableCap;
                for (const Seg& sg : segs_)
                    for (int row = sg.row0; row < sg.row0 + sg.rows; ++row)
                        for (int l = 0; l < Ls; ++l) {
                            th[(size_t) l * kBatchCap + row] = sg.s->tp_caches_[tr][(size_t) l].kv;
                            thi[(size_t) l * kBatchCap + row] = sg.s->tp_caches_[tr][(size_t) l].idx;
                        }
                cudaSetDevice(m_.tp_dev(tr));
                const cudaStream_t st = m_.tp_stream(tr);
                const size_t bytes = (size_t) Ls * kBatchCap * sizeof(void*);
                cudaMemcpyAsync(b.tp_sdsa[tr].row_kv, th, bytes, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(b.tp_sdsa[tr].row_ik, thi, bytes, cudaMemcpyHostToDevice, st);
            }
        }
        cudaSetDevice(m_.device());
    }
}

// On the leader: every row through the blocks (launches only), each segment's state its own session's.
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    Work& w = m_.batch().w;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        const int N = m_.tp_size();
        if (N > 1) {
            BatchScratch& b = m_.batch();
            const int E = g_.n_embd;
            const int slot = (int) ((b.stage_n - 1) % kStage);
            const int32_t* io_src = b.io_h + (size_t) slot * 3 * b.w.R;
            void* vst[TpAllReduce::kMaxRanks] = {stream_};
            for (int r = 1; r < N; ++r) vst[r] = m_.tp_stream(r);
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            const bool capturing = batch_captured() && cudaStreamIsCapturing(stream_, &cs) == cudaSuccess &&
                                   cs == cudaStreamCaptureStatusActive;
            struct CaptureStepGuard {
                TpAllReduce* ar;
                bool active;
                ~CaptureStepGuard() {
                    if (active) ar->reset_capture_steps();
                }
            } guard{m_.tp_ar(), capturing};
            if (capturing) {
                m_.tp_ar()->reset_capture_steps();
                m_.tp_ar()->sync_rank0_to_peers(vst);
            }
            embed_streams(m_.embedding(), w.io, v.w.rows, E, w.streams, stream_);
            if (m_.embedding_host()) {
                for (int r = 1; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    TpWork& tw = b.tp_batch[r];
                    const cudaStream_t st = m_.tp_stream(r);
                    if (!batch_captured()) {
                        cudaMemcpyAsync(tw.io, io_src, (size_t) v.w.rows * 4, cudaMemcpyHostToDevice, st);
                        if (m_.tp_sdsa_sharded())
                            cudaMemcpyAsync(tw.io + tw.R, io_src + b.w.R, (size_t) v.w.rows * 4, cudaMemcpyHostToDevice, st);
                    }
                    embed_streams(m_.embedding(), tw.io, v.w.rows, E, tw.streams, st);
                }
                cudaSetDevice(m_.device());
            } else {
                float* dsts[TpAllReduce::kMaxRanks] = {};
                for (int r = 1; r < N; ++r) dsts[r] = b.tp_batch[r].streams;
                m_.tp_ar()->broadcast(w.streams, dsts, vst, (int64_t) v.w.rows * kStreams * E);
                if (m_.tp_sdsa_sharded() && !batch_captured()) {
                    for (int r = 1; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        TpWork& tw = b.tp_batch[r];
                        cudaMemcpyAsync(tw.io + tw.R, io_src + b.w.R, (size_t) v.w.rows * 4, cudaMemcpyHostToDevice, m_.tp_stream(r));
                    }
                    cudaSetDevice(m_.device());
                }
            }
            body_tp(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true);
            if (capturing) {
                m_.tp_ar()->sync_peers_to_rank0(vst);
                cudaSetDevice(m_.device());
            }
        } else {
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

// Session i's rows back: its head rows' logits, its window's record (settled by its next call), its history.
void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    if (i == 0) {   // the leader: the experts' copies behind the window, its choices to the host for the next one
        m_.experts()->issue_copies();
        m_.experts()->end_window(v.w.rows, v.stream);
    }
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_pos_ = r.pos;
    win_rows_ = sg.rows;
    win_inplace_ = sg.rows == 1;
    win_row0_ = sg.row0;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
    const int h = v.head[i];
    head_rows_ = h;
    head_exact_ = true;
    if (h == 0) {
        verdict_compact_ = false;
        verdict_compact_row_ = -1;
        tp_greedy_compact_ = false;
        tp_greedy_row0_ = -1;
        return;
    }
    const size_t V = (size_t) g_.n_vocab;
    if (verdict_on_ && h == 1 && static_cast<Session*>(v.ss[0])->batch_verdict_compact_) {
        tp_greedy_compact_ = false;
        tp_greedy_row0_ = -1;
        const int vrow = sg.row0 + sg.rows - 1;
        if (r.logits) {
            BatchScratch& bs = m_.batch();
            verdict_expand_logits(bs.verdict_logits + (size_t) vrow * kVerdictLetters,
                                  m_.verdict().rank[0].letters, kVerdictLetters, g_.n_vocab, logits_, v.stream);
            cudaMemcpyAsync(r.logits, logits_, V * 4, cudaMemcpyDeviceToHost, v.stream);
            verdict_compact_ = false;
            verdict_compact_row_ = -1;
        } else {
            verdict_compact_ = true;
            verdict_compact_row_ = vrow;
        }
        return;
    }
    verdict_compact_ = false;
    verdict_compact_row_ = -1;
    if (!verdict_on_ && static_cast<Session*>(v.ss[0])->batch_tp_greedy_) {
        int k0 = 0;
        for (int j = 0; j < i; ++j) {
            const Session* sj = static_cast<const Session*>(v.ss[j]);
            if (!sj->verdict_on_ && v.head[j] > 0) k0 += v.head[j];
        }
        tp_greedy_compact_ = true;
        tp_greedy_row0_ = k0;
        head_exact_ = false;
        return;
    }
    tp_greedy_compact_ = false;
    tp_greedy_row0_ = -1;
    cudaMemcpyAsync(logits_, m_.batch().logits + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4,
                    cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], v.stream, err);
}

namespace {

constexpr int kCompactBatchMinRows = 8;

struct CompactSamplerStats {
    bool enabled = false;
    std::atomic<uint64_t> attempts{0};
    std::atomic<uint64_t> compact_ok{0};
    std::atomic<uint64_t> overflow_1{0};
    std::atomic<uint64_t> overflow_multi{0};
    std::atomic<uint64_t> rej_greedy{0};
    std::atomic<uint64_t> rej_verdict{0};
    std::atomic<uint64_t> rej_history{0};
    std::atomic<uint64_t> rej_narrow{0};
    std::atomic<uint64_t> rej_unbatchable{0};
    std::atomic<uint64_t> rej_mismatch{0};
    std::atomic<uint64_t> rej_small_batch{0};
    std::atomic<uint64_t> events{0};
    CompactSamplerStats() {
        const char* e = std::getenv("MISTRAL5_SAMPLER_STATS");
        enabled = e && e[0] == '1' && e[1] == '\0';
    }
    void maybe_log() {
        if (!enabled) return;
        const uint64_t n = events.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % 512 == 0) {
            basalt::log::info("basalt mistral5",
                              "compact sampler stats: attempts=%llu ok=%llu ovf1=%llu ovfN=%llu | rej greedy=%llu "
                              "verdict=%llu history=%llu narrow=%llu unbatch=%llu mismatch=%llu small=%llu",
                              (unsigned long long) attempts.load(std::memory_order_relaxed),
                              (unsigned long long) compact_ok.load(std::memory_order_relaxed),
                              (unsigned long long) overflow_1.load(std::memory_order_relaxed),
                              (unsigned long long) overflow_multi.load(std::memory_order_relaxed),
                              (unsigned long long) rej_greedy.load(std::memory_order_relaxed),
                              (unsigned long long) rej_verdict.load(std::memory_order_relaxed),
                              (unsigned long long) rej_history.load(std::memory_order_relaxed),
                              (unsigned long long) rej_narrow.load(std::memory_order_relaxed),
                              (unsigned long long) rej_unbatchable.load(std::memory_order_relaxed),
                              (unsigned long long) rej_mismatch.load(std::memory_order_relaxed),
                              (unsigned long long) rej_small_batch.load(std::memory_order_relaxed));
        }
    }
};

CompactSamplerStats& sampler_stats() {
    static CompactSamplerStats s;
    return s;
}

}  // namespace

// Slot i's sampler settings, for every slot of the window, when all of them can draw in one call: each has a contiguous
// segment whose rows all take the head, a request that samples (no history, no bias or mask of its own, no xtc),
// either a list past the narrow path (> 64) or a bounded top_k in 33..64 when total rows > 8, and the same settings
// as slot 0 but for its seed and draw index. Each row's pick is then the one its own call makes.
bool Session::batch_draw_rows(const model::BatchView& v) {
    auto& st = sampler_stats();
    const bool log_rej = st.enabled && v.n >= 2;
    auto reject = [&](std::atomic<uint64_t>& c) {
        if (log_rej) {
            c.fetch_add(1, std::memory_order_relaxed);
            st.maybe_log();
        }
        return false;
    };
    if (v.n > 0 && static_cast<Session*>(v.ss[0])->batch_tp_greedy_) return reject(st.rej_greedy);
    bk::SamplerParams* own = m_.batch().rows_p;
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    int total = 0;
    bool any_narrow_compact = false;
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        // The driver decides before batch_take updates each slot's compact output.
        if (static_cast<Session*>(v.ss[i])->verdict_on_) return reject(st.rej_verdict);
        if (sg.rows < 1 || v.head[i] != sg.rows || sg.row0 != s0.row0 + total || total + sg.rows > kBatchCap)
            return reject(st.rej_mismatch);
        if (r.sampling == nullptr) return reject(st.rej_greedy);
        if (r.history != nullptr && r.history_len > 0) return reject(st.rej_history);
        total += sg.rows;
        own[i] = *r.sampling;
        own[i].logit_bias = static_cast<Session*>(v.ss[i])->draws_.bias();
        // Mistral 5 does not use speculative drawn drafts (drafts/q_ids/q_p/n_drawn), so unseeded
        // API traffic with draw_drafts=true is safe to batch through batch_draw_all.
        own[i].draw_drafts = false;
        if (!bk::sampler_rows_batchable(own[i])) {
            return reject((own[i].greedy || own[i].temperature <= 0.0f) ? st.rej_greedy : st.rej_unbatchable);
        }
        const int list_len = bk::sampler_list_len(own[i].top_k, g_.n_vocab);
        if (list_len <= 32) return reject(st.rej_narrow);
        if (list_len <= bk::kSamplerNarrowMax) any_narrow_compact = true;
        if (i > 0 && !bk::sampler_rows_share(own[0], own[i])) return reject(st.rej_mismatch);
    }
    if (any_narrow_compact && total <= kCompactBatchMinRows) return reject(st.rej_small_batch);
    return true;
}

bool Session::batch_draw_together(const model::BatchView& v) { return v.n >= 2 && batch_draw_rows(v); }

// Every slot's picks in one sampler call over the window's contiguous head rows (each slot's logits are still copied to its own too).
bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    BatchScratch& bs = m_.batch();
    const bk::SamplerParams* own = bs.rows_p;   // as batch_draw_together left them
    uint64_t ids[2 * kBatchCap] = {};
    // sampler_wide.cuh handles up to kWideRows (8) rows in one parallel pass across w.side[], so keep
    // batches of at most 8 rows on the baseline sample_wide path with no extra host_sync.
    int off[kBatchCap] = {};
    uint8_t slot_of[kBatchCap] = {};
    uint8_t local_row[kBatchCap] = {};
    int total = 0;
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        const int h = v.head[i];
        off[i] = total;
        for (int j = 0; j < h; ++j) {
            const int t = total + j;
            ids[t] = own[i].seed;
            ids[kBatchCap + t] = own[i].counter + (uint64_t) j;
            slot_of[t] = (uint8_t) i;
            local_row[t] = (uint8_t) j;
        }
        total += h;
        s.history_len_ = 0;   // as draw() leaves them
        s.sampling_ = own[i];
    }
    bk::SamplerParams shared = own[0];
    shared.row_seeds = bs.draw_ids;
    shared.row_counters = bs.draw_ids + kBatchCap;
    if (cudaMemcpyAsync(bs.draw_ids, ids, sizeof(ids), cudaMemcpyHostToDevice, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    float* const logits = bs.logits + (size_t) v.w.segs[0].row0 * g_.n_vocab;
    const size_t cs_bytes = (size_t) bs.w.R * g_.n_embd * sizeof(float);
    const bool narrow_list = bk::sampler_list_len(shared.top_k, g_.n_vocab) <= bk::kSamplerNarrowMax;
    auto fallback_rows = [&]() -> bool {
        if (narrow_list) {
            for (int t = 0; t < total; ++t) {
                bk::SamplerParams row_sp = own[slot_of[t]];
                row_sp.counter += (uint64_t) local_row[t];
                row_sp.row_seeds = nullptr;
                row_sp.row_counters = nullptr;
                bk::sample_tokens(logits + (size_t) t * g_.n_vocab, 1, g_.n_vocab, nullptr, 0, row_sp, bs.picks + t,
                                  v.stream);
            }
        } else {
            bk::sample_tokens(logits, total, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
        }
        return cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream) == cudaSuccess;
    };
    auto& st = sampler_stats();
    if (st.enabled) st.attempts.fetch_add(1, std::memory_order_relaxed);
    const bool compact = total > kCompactBatchMinRows && !(shared.greedy || shared.temperature <= 0.0f) &&
                         bk::try_sample_compact(logits, total, g_.n_vocab, shared, bs.picks, bs.w.xa, cs_bytes, v.stream);
    if (compact) {
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess ||
            core::window_sync::host_sync(v.stream) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        int bad = 0;
        for (int t = 0; t < total; ++t)
            if (bs.picks_h[t] < 0) ++bad;
        if (bad > 0) {
            if (bad == 1) {
                if (st.enabled) st.overflow_1.fetch_add(1, std::memory_order_relaxed);
                for (int t = 0; t < total; ++t) {
                    if (bs.picks_h[t] >= 0) continue;
                    bk::SamplerParams row_sp = own[slot_of[t]];
                    row_sp.counter += (uint64_t) local_row[t];
                    row_sp.row_seeds = nullptr;
                    row_sp.row_counters = nullptr;
                    bk::sample_tokens(logits + (size_t) t * g_.n_vocab, 1, g_.n_vocab, nullptr, 0, row_sp, bs.picks + t,
                                      v.stream);
                    if (cudaMemcpyAsync(bs.picks_h + t, bs.picks + t, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                        v.stream) != cudaSuccess) {
                        err = "the pick failed";
                        return false;
                    }
                }
            } else {
                if (st.enabled) st.overflow_multi.fetch_add(1, std::memory_order_relaxed);
                if (!fallback_rows()) {
                    err = "the pick failed";
                    return false;
                }
            }
            if (core::window_sync::host_sync(v.stream) != cudaSuccess) {
                err = "the pick failed";
                return false;
            }
        } else if (st.enabled) {
            st.compact_ok.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (!fallback_rows()) {
            err = "the pick failed";
            return false;
        }
    }
    st.maybe_log();
    for (int i = 0; i < v.n; ++i) picks[i] = bs.picks_h + off[i];
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    bool ok = synced.has_value() && *synced == cudaSuccess;
    std::string err;
    if (ok && m_.experts()->failed(err)) ok = false;
    if (ok)
        for (const Seg& sg : segs_) {
            sg.s->stale_ = false;
            sg.s->cells_valid_ = sg.pos + sg.rows;
        }
    segs_.clear();
    any_head_ = false;
    batch_dwm_any_ = false;
    batch_dwm_all_ = false;
    return ok;
}

}  // namespace basalt::models::mistral5
