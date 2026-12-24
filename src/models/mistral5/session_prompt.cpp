// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass

bool ragged_prefill_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MISTRAL5_RAGGED_PREFILL");
        return !e || std::strcmp(e, "0") != 0;
    }();
    return on;
}

struct LiveTick {
    const model::PrefillCallbacks* callbacks;
    int rows;
};

void CUDART_CB report_live(void* arg) {
    const auto& tick = *static_cast<const LiveTick*>(arg);
    tick.callbacks->live(tick.rows);
}

bool mixed_prefill_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MISTRAL5_MIXED_PREFILL");
        return !e || std::strcmp(e, "0") != 0;
    }();
    return on;
}
}

bool Session::prefill_mixed_images() const { return mixed_prefill_enabled(); }

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err,
                           const model::PrefillCallbacks& callbacks, int base,
                           const model::PrefillImageSpan* imgs, int n_imgs) {
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err)) return false;
    if (windows || tail) {
        rows = std::min(kRows, rows);
        const float* win_embeds = embeds;
        if (!win_embeds && imgs && n_imgs > 0) {
            for (int i = 0; i < n_imgs; ++i) {
                const model::PrefillImageSpan& sp = imgs[i];
                if (sp.n_rows <= 0 || !sp.rows) continue;
                const int64_t sp_end = sp.pos + sp.n_rows;
                if (sp_end <= pos0) continue;
                if (sp.pos >= pos0 + rows) break;
                if (sp.pos <= pos0) {
                    rows = std::min(rows, (int) (sp_end - pos0));
                    win_embeds = sp.rows + (size_t) (pos0 - sp.pos) * E;
                } else {
                    rows = std::min(rows, (int) (sp.pos - pos0));
                }
                break;
            }
        }
        if (win_embeds && cudaMemcpyAsync(w_.hn, win_embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, win_embeds ? w_.hn : nullptr, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    const int S = pass_chunks(rows, R, prompt_->pass_cap(), prompt_->tail_stream_rows(), kRows);   // (a window-sized tail uses the window kernels)
    rows = std::min(rows, S * R);
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens ? tokens + (size_t) s * R : nullptr, n_of(s), at(s), stream_);
            const int n = n_of(s);
            const int N = m_.tp_size();
            if (embeds) {
                cudaMemcpyAsync(w.hn, embeds + (size_t) s * R * E, (size_t) n * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, n, E, w.streams, stream_);
                if (N > 1) {
                    float* dsts[TpAllReduce::kMaxRanks] = {};
                    void* vst[TpAllReduce::kMaxRanks] = {stream_};
                    for (int r = 1; r < N; ++r) {
                        dsts[r] = prompt_->tp_work(r).hn;
                        vst[r] = m_.tp_stream(r);
                    }
                    m_.tp_ar()->broadcast(w.hn, dsts, vst, (int64_t) n * E);
                    for (int r = 1; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        if (m_.tp_sdsa_sharded()) prompt_->tp_stage_tokens(r, n, m_.tp_stream(r));
                        replicate_streams(dsts[r], n, E, prompt_->tp_work(r).streams, m_.tp_stream(r));
                    }
                    cudaSetDevice(m_.device());
                }
            } else {
                const int64_t c_pos = at(s);
                bool has_img_overlap = false;
                if (imgs && n_imgs > 0) {
                    for (int i = 0; i < n_imgs; ++i) {
                        const model::PrefillImageSpan& sp = imgs[i];
                        if (sp.n_rows <= 0 || !sp.rows) continue;
                        if (sp.pos + sp.n_rows <= c_pos) continue;
                        if (sp.pos >= c_pos + n) break;
                        has_img_overlap = true;
                        break;
                    }
                }
                embed_streams(m_.embedding(), w.io, n, E, w.streams, stream_);
                if (has_img_overlap) {
                    for (int i = 0; i < n_imgs; ++i) {
                        const model::PrefillImageSpan& sp = imgs[i];
                        if (sp.n_rows <= 0 || !sp.rows) continue;
                        const int64_t sp_end = sp.pos + sp.n_rows;
                        if (sp_end <= c_pos) continue;
                        if (sp.pos >= c_pos + n) break;
                        const int64_t ov0 = std::max(c_pos, sp.pos);
                        const int64_t ov1 = std::min(c_pos + n, sp_end);
                        const int ov_n = (int) (ov1 - ov0);
                        const int row_off = (int) (ov0 - c_pos);
                        cudaMemcpyAsync(w.hn + (size_t) row_off * E, sp.rows + (size_t) (ov0 - sp.pos) * E,
                                        (size_t) ov_n * E * sizeof(float), cudaMemcpyHostToDevice, stream_);
                        replicate_streams(w.hn + (size_t) row_off * E, ov_n, E,
                                          w.streams + (size_t) row_off * kStreams * E, stream_);
                    }
                }
                if (N > 1) {
                    if (!has_img_overlap && m_.embedding_host()) {
                        for (int r = 1; r < N; ++r) {
                            cudaSetDevice(m_.tp_dev(r));
                            const cudaStream_t st = m_.tp_stream(r);
                            prompt_->tp_stage_tokens(r, n, st);
                            embed_streams(m_.embedding(), prompt_->tp_work(r).io, n, E, prompt_->tp_work(r).streams, st);
                        }
                        cudaSetDevice(m_.device());
                    } else {
                        float* dsts[TpAllReduce::kMaxRanks] = {};
                        void* vst[TpAllReduce::kMaxRanks] = {stream_};
                        for (int r = 1; r < N; ++r) {
                            dsts[r] = prompt_->tp_work(r).streams;
                            vst[r] = m_.tp_stream(r);
                        }
                        m_.tp_ar()->broadcast(w.streams, dsts, vst, (int64_t) n * kStreams * E);
                        if (m_.tp_sdsa_sharded()) {
                            for (int r = 1; r < N; ++r) {
                                cudaSetDevice(m_.tp_dev(r));
                                prompt_->tp_stage_tokens(r, n, m_.tp_stream(r));
                            }
                            cudaSetDevice(m_.device());
                        }
                    }
                }
            }
        }
        prompt_->start(stream_);
        // The next block starts after every chunk of the previous block. Count it once,
        // when the stream gets there, rather than when the host enqueues the work.
        const size_t blocks = m_.blocks().size();
        std::vector<LiveTick> ticks(callbacks.live ? blocks : 0);
        struct Drain {
            cudaStream_t stream;
            bool queued = false;
            ~Drain() { if (queued) cudaStreamSynchronize(stream); }
        } drain{stream_};   // the callbacks borrow ticks, including on an error path
        const auto progress = [&](size_t bi) {
            if (ticks.empty() || !bi || bi % kStopEvery) return;
            ticks[bi] = {&callbacks, base + (int) ((int64_t) rows * bi / blocks)};
            if (cudaLaunchHostFunc(stream_, report_live, &ticks[bi]) != cudaSuccess)
                throw std::runtime_error("cannot enqueue prompt progress");
            drain.queued = true;
        };
        if (S == 1) body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, 0, pos0 + rows, progress);
        bool stopped = false;
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
            progress(bi);
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                prompt_->hold(s + 1 < S);
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, 0, at(s) + n_of(s));
            }
        }
        prompt_->hold(false);
        if (stopped) {
            cudaStreamSynchronize(stream_);
            prompt_->use(0);
            rows = 0;
            return true;
        }
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens ? tokens + (size_t) s * R : nullptr;
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (!m_.mtp() || verdict_on_) {
                if (verdict_on_) mtp_next_ = -1;
                continue;
            }
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1) {
                const float* h_tp[TpAllReduce::kMaxRanks] = {};
                if (m_.tp_mtp_sharded()) {
                    h_tp[0] = w.hn;
                    for (int r = 1; r < m_.tp_size(); ++r) h_tp[r] = prompt_->tp_work(r).hn;
                }
                if (!mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err, m_.tp_mtp_sharded() ? h_tp : nullptr)) return false;
            }
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        scan_fork_ = -1;   // a block that stopped between its route and the experts' launch leaves none pending
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err) {
    if (m_.tp2()) return tp_prompt_->end(err);
    m_.end_extra_prefill_lanes(false);
    return prompt_->end(stream_, err);
}

int Session::prefill_window_rows() const {
    if (m_.slots() <= 1) return 0;
    return m_.tp_size() > 1 ? PromptPath::tp_max_chunk() : kGridRows;
}

int Session::prefill_batch_rows() const {
    if (m_.tp_size() <= 1 || !m_.tp_sdsa_sharded() || m_.slots() <= 1 || !ragged_prefill_enabled()) return 0;
    return m_.prefill_stream_chunk_config(m_.prefill_streams_config());
}

int Session::prefill_batch_lanes() const {
    return prefill_batch_rows() > 0 ? m_.prefill_streams_config() : 1;
}

bool Session::can_decode_beside(int64_t pos) const {
    // Include the draft following the accepted window. A KV allocation can evict the live prompt lane.
    const int64_t end = pos + 2 * max_window();
    if (!m_.tp_sdsa_sharded() || end > m_.context() || m_.tier()->closed_wanted(0)) return false;
    if (end <= backed_) return true;
    if (pk_.growth(end)) return false;
    const int n = m_.tp_size();
    for (int r = 0; r < n; ++r)
        if (tp_sdsa_pk_[r].growth((end + n - 1) / n)) return false;
    return true;
}

void Session::between_requests() {
    end_prompt();
}

model::Result Session::prefill_batch(model::ModelSession* const* sessions, const model::PrefillRequest* reqs, int n) {
    if (n <= 0) return {};
    if (m_.tp_size() <= 1 || !m_.tp_sdsa_sharded() || !ragged_prefill_enabled()) {
        for (int i = 0; i < n; ++i)
            if (model::Result r = sessions[i]->prefill_chunk(reqs[i]); !r.ok()) return r;
        return {};
    }
    const int max_lanes = m_.prefill_streams_config();
    const int lane_cap = std::min(m_.prefill_stream_chunk_config(max_lanes), kTpRowTableCap);
    std::vector<int> active_idx;
    active_idx.reserve((size_t) n);
    int total_rows = 0;
    bool has_images = false;
    for (int i = 0; i < n; ++i) {
        if (reqs[i].n_tokens < 0) return {model::Status::Error, "mistral5: negative prefill_batch token count"};
        if (reqs[i].n_tokens == 0) continue;
        if (reqs[i].n_images > 0) has_images = true;
        active_idx.push_back(i);
        total_rows += reqs[i].n_tokens;
    }
    if (active_idx.empty()) return {};
    if (has_images || (max_lanes == 1 && total_rows > lane_cap)) {
        for (int i : active_idx)
            if (model::Result r = sessions[i]->prefill_chunk(reqs[i]); !r.ok()) return r;
        return {};
    }

    // Validate all segments up front before mutating session state.
    for (int i : active_idx) {
        Session* s = static_cast<Session*>(sessions[i]);
        if (s->stale_ && reqs[i].pos > 0) return stale();
        if (reqs[i].pos + reqs[i].n_tokens > m_.context())
            return {model::Status::Refused, "mistral5: the prompt runs past the context"};
        if (model::Result b = s->ensured(reqs[i].pos + reqs[i].n_tokens); !b.ok()) return b;
    }

    // If any single item exceeds lane_cap, fall back cleanly to serial prefill_chunk.
    for (int i : active_idx) {
        if (reqs[i].n_tokens > lane_cap) {
            for (int j : active_idx)
                if (model::Result r = sessions[j]->prefill_chunk(reqs[j]); !r.ok()) return r;
            return {};
        }
    }

    std::string err;
    for (int i : active_idx) {
        Session* s = static_cast<Session*>(sessions[i]);
        s->stale_ = true;
        s->cells_valid_ = std::min(s->cells_valid_, reqs[i].pos);
        if (!s->settle(reqs[i].pos, err)) return {model::Status::Error, "mistral5: " + err};
        s->hist_.resize((size_t) std::min<int64_t>(reqs[i].pos, (int64_t) s->hist_.size()));
        if (!s->verdict_on_) m_.draft_ctx(reqs[i].tokens, reqs[i].n_tokens, -1, stream_);
    }

    const int N = m_.tp_size();
    const int Ls = g_.sdsa_layers();
    const int E = g_.n_embd;
    BatchScratch& b = m_.batch();

    // Respect caller-provided prefill_lane assignments when every segment specifies a valid lane
    // and no lane exceeds lane_cap; otherwise fall back to LPT bin packing.
    bool use_caller_lanes = true;
    std::vector<std::vector<int>> caller_bins((size_t) max_lanes);
    std::vector<int> caller_rows((size_t) max_lanes, 0);
    for (int idx : active_idx) {
        const int ln = reqs[idx].prefill_lane;
        if (ln < 0 || ln >= max_lanes || caller_rows[(size_t) ln] + reqs[idx].n_tokens > lane_cap) {
            use_caller_lanes = false;
            break;
        }
        caller_bins[(size_t) ln].push_back(idx);
        caller_rows[(size_t) ln] += reqs[idx].n_tokens;
    }

    // LPT sort descending by length for balanced multi-lane bin packing (fallback only).
    if (!use_caller_lanes) {
        std::sort(active_idx.begin(), active_idx.end(),
                  [&](int a, int b_idx) { return reqs[a].n_tokens > reqs[b_idx].n_tokens; });
    }

    const int need_lanes = (total_rows + lane_cap - 1) / lane_cap;
    const int target_lanes =
        (max_lanes >= 2 && active_idx.size() >= 2 && need_lanes >= 2)
            ? std::min<int>({max_lanes, (int) active_idx.size(), need_lanes})
            : 1;

    std::vector<int> remaining = std::move(active_idx);
    while (!remaining.empty()) {
        std::vector<std::vector<int>> wave_bins;
        std::vector<int> wave_rows;
        std::vector<int> next_wave;
        if (use_caller_lanes) {
            use_caller_lanes = false;   // single-wave caller plan; any unavailable extra lane folds into LPT next_wave
            for (size_t p = 0; p < caller_bins.size(); ++p) {
                if (!caller_bins[p].empty()) {
                    wave_bins.push_back(std::move(caller_bins[p]));
                    wave_rows.push_back(caller_rows[p]);
                }
            }
        } else {
            // Pack one wave across up to target_lanes disjoint bins (each <= lane_cap rows).
            std::vector<std::vector<int>> bins((size_t) target_lanes);
            std::vector<int> bin_rows((size_t) target_lanes, 0);
            for (int idx : remaining) {
                const int rn = reqs[idx].n_tokens;
                int best = -1;
                for (int p = 0; p < target_lanes; ++p) {
                    if (bin_rows[(size_t) p] + rn <= lane_cap && (best < 0 || bin_rows[(size_t) p] < bin_rows[(size_t) best]))
                        best = p;
                }
                if (best >= 0) {
                    bins[(size_t) best].push_back(idx);
                    bin_rows[(size_t) best] += rn;
                } else {
                    next_wave.push_back(idx);
                }
            }
            // Drop empty bins.
            for (size_t p = 0; p < bins.size(); ++p) {
                if (!bins[p].empty()) {
                    wave_bins.push_back(std::move(bins[p]));
                    wave_rows.push_back(bin_rows[p]);
                }
            }
        }

        // Open lane PromptPaths on the main thread; fold any unavailable extra lane into next_wave.
        struct LaneJob {
            int lane_idx = 0;
            PrefillLane* lane_ptr = nullptr;
            TpRunCtx ctx;
            std::vector<Seg> segs;
            std::vector<const int32_t*> seg_toks;
            std::vector<int32_t> tokens_flat;
            std::vector<int32_t> pos_flat;
            int total_rows = 0;
            const uint8_t** kv_h[TpAllReduce::kMaxRanks] = {};
            int kv_h_layers = 0;
            uint8_t* dwm_h = nullptr;
            std::string err;
        };
        const int Ls_alloc = Ls + (m_.tp_mtp_sharded() ? 1 : 0);
        std::vector<LaneJob> jobs;
        jobs.reserve(wave_bins.size());

        const int slot0 = (int) (b.stage_n++ % kStage);
        core::window_sync::host_sync(b.stage_ev[slot0]);

        bool win0 = false;
        if (!prompt_->begin(stream_, wave_rows[0], win0, err))
            return {model::Status::Error, "mistral5: " + err};
        if (win0 || wave_rows[0] > prompt_->chunk_rows()) {
            for (const auto& wb : wave_bins)
                for (int idx : wb) {
                    static_cast<Session*>(sessions[idx])->stale_ = false;
                    if (model::Result r = sessions[idx]->prefill_chunk(reqs[idx]); !r.ok()) return r;
                }
            for (int idx : next_wave) {
                static_cast<Session*>(sessions[idx])->stale_ = false;
                if (model::Result r = sessions[idx]->prefill_chunk(reqs[idx]); !r.ok()) return r;
            }
            return {};
        }

        auto fill_job = [&](LaneJob& job, const std::vector<int>& idxs) {
            job.total_rows = 0;
            for (int idx : idxs) job.total_rows += reqs[idx].n_tokens;
            job.tokens_flat.resize((size_t) job.total_rows);
            job.pos_flat.resize((size_t) job.total_rows);
            job.seg_toks.reserve(idxs.size());
            job.ctx.batch_dwm_any = false;
            job.ctx.batch_dwm_all = true;
            job.ctx.ragged_prompt = true;
            job.ctx.row_kv_stride = job.total_rows;
            int cur_row = 0;
            for (int idx : idxs) {
                const int rn = reqs[idx].n_tokens;
                Session* s = static_cast<Session*>(sessions[idx]);
                const int64_t keys = s->keys_of(reqs[idx].pos + rn - 1);
                job.segs.push_back({s, cur_row, rn, reqs[idx].pos, keys});
                job.seg_toks.push_back(reqs[idx].tokens);
                std::memcpy(job.tokens_flat.data() + cur_row, reqs[idx].tokens, (size_t) rn * sizeof(int32_t));
                for (int j = 0; j < rn; ++j) job.pos_flat[(size_t) (cur_row + j)] = (int32_t) (reqs[idx].pos + j);
                job.ctx.batch_dwm_any = job.ctx.batch_dwm_any || s->dwm_on_;
                job.ctx.batch_dwm_all = job.ctx.batch_dwm_all && s->dwm_on_;
                cur_row += rn;
            }
            job.ctx.segs = &job.segs;
        };

        {
            LaneJob j0;
            j0.lane_idx = 0;
            j0.ctx.lane = 0;
            j0.ctx.prompt = prompt_;
            j0.ctx.tp_ar = m_.tp_ar();
            j0.ctx.st[0] = stream_;
            for (int r = 1; r < N; ++r) j0.ctx.st[r] = m_.tp_stream(r);
            j0.ctx.side = side_;
            j0.ctx.fork_ev = fork_ev_;
            j0.ctx.join_ev = join_ev_;
            j0.ctx.tp_sdsa = b.tp_sdsa;
            j0.ctx.row_dwm = b.row_dwm;
            j0.ctx.tp_merged_cand = b.tp_merged_cand;
            j0.ctx.tp_cand_stage0 = b.tp_cand_stage0;
            j0.ctx.tp_cand_cnt_stage0 = b.tp_cand_cnt_stage0;
            j0.kv_h_layers = Ls_alloc;
            for (int r = 0; r < N; ++r)
                j0.kv_h[r] = b.tp_row_kv_h[r] + (size_t) slot0 * 2 * (size_t) Ls_alloc * kTpRowTableCap;
            j0.dwm_h = b.row_dwm_h + (size_t) slot0 * kTpRowTableCap;
            jobs.push_back(std::move(j0));
        }

        // Prompt tables pin the expert homes, including staged RAM weights. File refills and
        // loans can change their backing, so keep those on the interleaved path.
        auto* tier = m_.tier();
        const bool try_beside = reqs[0].decode_beside && max_lanes > 1 && wave_bins.size() == 1 &&
            next_wave.empty() && !m_.tp_solo_graph() && !m_.tp_batch_graph() && !m_.vram_loan() && !tier->lent_bytes() &&
            tier->main_card_homes() > 0 && !tier->reads_open() && !tier->closed_wanted(0);
        for (size_t p = try_beside ? 0 : 1; p < wave_bins.size(); ++p) {
            const int lane = p == 0 ? 1 : (int) p;
            std::string lerr;
            PrefillLane* pl = m_.ensure_prefill_lane(lane, lane_cap, lerr);
            bool win_p = false;
            if (!pl || !pl->prompt->begin(pl->st[0], wave_rows[p], win_p, lerr) || win_p ||
                wave_rows[p] > pl->prompt->chunk_rows()) {
                if (pl && pl->prompt && pl->prompt->began()) {
                    std::string ee;
                    (void) pl->prompt->end(pl->st[0], ee);
                }
                if (p != 0)
                    for (int idx : wave_bins[p]) next_wave.push_back(idx);
                continue;
            }
            LaneJob jp;
            jp.lane_idx = lane;
            jp.lane_ptr = pl;
            jp.ctx.lane = lane;
            jp.ctx.prompt = pl->prompt.get();
            jp.ctx.tp_ar = pl->tp_ar.get();
            for (int r = 0; r < N; ++r) jp.ctx.st[r] = pl->st[r];
            jp.ctx.side = pl->side;
            jp.ctx.fork_ev = pl->fork_ev;
            jp.ctx.join_ev = pl->join_ev;
            jp.ctx.tp_sdsa = pl->tp_sdsa;
            jp.ctx.row_dwm = pl->row_dwm;
            jp.ctx.tp_merged_cand = pl->tp_merged_cand;
            jp.ctx.tp_cand_stage0 = pl->tp_cand_stage0;
            jp.ctx.tp_cand_cnt_stage0 = pl->tp_cand_cnt_stage0;
            jp.kv_h_layers = Ls;
            for (int r = 0; r < N; ++r) jp.kv_h[r] = pl->tp_row_kv_h[r];
            jp.dwm_h = pl->row_dwm_h;
            if (p == 0) jobs.clear();
            if (p != 0) fill_job(jp, wave_bins[p]);
            jobs.push_back(std::move(jp));
        }

        fill_job(jobs.front(), wave_bins.front());
        // Re-bind ctx.segs pointers after vector growth.
        for (LaneJob& job : jobs) job.ctx.segs = &job.segs;

        const bool beside = jobs.front().lane_idx != 0;
        const size_t first_worker = beside ? 0 : 1;
        const bool parallel = jobs.size() > first_worker;
        static const bool lane_event_sync = []() {
            const char* e = std::getenv("MISTRAL5_LANE_EVENT_SYNC");
            return !e || std::strcmp(e, "0") != 0;
        }();
        auto exec_job = [&](LaneJob& job) {
            try {
                cudaSetDevice(m_.tp_dev(0));
                TpRunCtx& ctx = job.ctx;
                const int rows = job.total_rows;
                for (int tr = 0; tr < N; ++tr) {
                    const uint8_t** th = job.kv_h[tr];
                    const uint8_t** thi = th + (size_t) job.kv_h_layers * kTpRowTableCap;
                    for (const Seg& sg : job.segs)
                        for (int row = sg.row0; row < sg.row0 + sg.rows; ++row)
                            for (int l = 0; l < Ls; ++l) {
                                th[(size_t) l * (size_t) rows + (size_t) row] = sg.s->tp_caches_[tr][(size_t) l].kv;
                                thi[(size_t) l * (size_t) rows + (size_t) row] = sg.s->tp_caches_[tr][(size_t) l].idx;
                            }
                    cudaSetDevice(m_.tp_dev(tr));
                    const cudaStream_t st = ctx.st[tr];
                    const size_t bytes = (size_t) Ls * (size_t) rows * sizeof(void*);
                    cudaMemcpyAsync(ctx.tp_sdsa[tr].row_kv, th, bytes, cudaMemcpyHostToDevice, st);
                    cudaMemcpyAsync(ctx.tp_sdsa[tr].row_ik, thi, bytes, cudaMemcpyHostToDevice, st);
                }
                if (m_.dwm_loaded() && ctx.batch_dwm_any && !ctx.batch_dwm_all) {
                    uint8_t* dh = job.dwm_h;
                    for (const Seg& sg : job.segs) {
                        const uint8_t on = sg.s->dwm_on_ ? 1u : 0u;
                        std::fill(dh + sg.row0, dh + sg.row0 + sg.rows, on);
                    }
                    for (int tr = 0; tr < N; ++tr) {
                        cudaSetDevice(m_.tp_dev(tr));
                        cudaMemcpyAsync(ctx.row_dwm[tr], dh, (size_t) rows, cudaMemcpyHostToDevice, ctx.st[tr]);
                    }
                }
                cudaSetDevice(m_.tp_dev(0));
                if (job.lane_idx == 0) {
                    void* vst[TpAllReduce::kMaxRanks] = {ctx.st[0]};
                    for (int r = 1; r < N; ++r) vst[r] = ctx.st[r];
                    ctx.tp_ar->sync_peers_to_rank0(vst);
                    cudaEventRecord(b.stage_ev[slot0], ctx.st[0]);
                }

                ctx.prompt->use(0);
                ctx.prompt->stage_ragged(job.tokens_flat.data(), job.pos_flat.data(), rows, ctx.st[0]);
                Work& w = ctx.prompt->work();
                embed_streams(m_.embedding(), w.io, rows, E, w.streams, ctx.st[0]);
                if (m_.embedding_host()) {
                    for (int r = 1; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        const cudaStream_t st = ctx.st[r];
                        ctx.prompt->tp_stage_tokens(r, rows, st);
                        embed_streams(m_.embedding(), ctx.prompt->tp_work(r).io, rows, E, ctx.prompt->tp_work(r).streams, st);
                    }
                    cudaSetDevice(m_.tp_dev(0));
                } else {
                    float* dsts[TpAllReduce::kMaxRanks] = {};
                    void* vst[TpAllReduce::kMaxRanks] = {ctx.st[0]};
                    for (int r = 1; r < N; ++r) {
                        dsts[r] = ctx.prompt->tp_work(r).streams;
                        vst[r] = ctx.st[r];
                    }
                    ctx.tp_ar->broadcast(w.streams, dsts, vst, (int64_t) rows * kStreams * E);
                    for (int r = 1; r < N; ++r) {
                        cudaSetDevice(m_.tp_dev(r));
                        ctx.prompt->tp_stage_tokens(r, rows, ctx.st[r]);
                    }
                    cudaSetDevice(m_.tp_dev(0));
                }

                ctx.prompt->start(ctx.st[0]);
                body_tp_ctx(ctx, w, rows, 0, 0, /*window=*/false);
                ctx.prompt->use(0);

                if (parallel) {
                    if (lane_event_sync) {
                        if (job.lane_idx > 0 && job.lane_ptr) {
                            for (int r = 0; r < N; ++r) {
                                cudaSetDevice(m_.tp_dev(r));
                                cudaEventRecord(job.lane_ptr->done_ev[r], ctx.st[r]);
                            }
                            cudaSetDevice(m_.tp_dev(0));
                        }
                    } else {
                        for (int r = 1; r < N; ++r) {
                            cudaSetDevice(m_.tp_dev(r));
                            const cudaError_t ce = cudaStreamSynchronize(ctx.st[r]);
                            if (ce != cudaSuccess) {
                                cudaSetDevice(m_.tp_dev(0));
                                job.err = "ragged prefill failed on TP rank " + std::to_string(r) + " (lane " +
                                          std::to_string(job.lane_idx) + "): " + std::string(cudaGetErrorString(ce));
                                return;
                            }
                        }
                        cudaSetDevice(m_.tp_dev(0));
                        const cudaError_t ce = cudaStreamSynchronize(ctx.st[0]);
                        if (ce != cudaSuccess) {
                            job.err = "ragged prefill failed (lane " + std::to_string(job.lane_idx) + "): " +
                                      std::string(cudaGetErrorString(ce));
                            return;
                        }
                    }
                }
                if (!check(job.err)) return;
            } catch (const std::exception& e) {
                cudaSetDevice(m_.tp_dev(0));
                job.err = e.what();
            }
        };

        // Ensure settle() / prompt_->begin() work enqueued on Lane 0 streams is visible to extra lanes.
        if (parallel) {
            if (lane_event_sync) {
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    for (size_t p = first_worker; p < jobs.size(); ++p) {
                        PrefillLane* pl = jobs[p].lane_ptr;
                        cudaEventRecord(pl->pre_ev[r], m_.tp_stream(r));
                        cudaStreamWaitEvent(pl->st[r], pl->pre_ev[r], 0);
                    }
                }
                cudaSetDevice(m_.tp_dev(0));
            } else {
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    cudaStreamSynchronize(m_.tp_stream(r));
                }
                cudaSetDevice(m_.tp_dev(0));
            }
        }

        std::atomic<bool> submitted{false};
        if (parallel)
            m_.prefill_pool_start(jobs.size() - first_worker, [&](size_t wi) {
                exec_job(jobs[wi + first_worker]);
                if (beside) submitted.store(true, std::memory_order_release);
            });
        try {
            if (beside) {
                struct Overlap {
                    TierExperts* experts;
                    explicit Overlap(TierExperts* e) : experts(e) { experts->set_prefill_overlap(true); }
                    ~Overlap() { experts->set_prefill_overlap(false); }
                } overlap(m_.experts());
                // A recorded event can still refer to the previous wave until the worker submits this one.
                while (reqs[0].decode_beside()) {
                    if (!submitted.load(std::memory_order_acquire)) continue;
                    if (!lane_event_sync || !jobs[0].err.empty() ||
                        cudaEventQuery(jobs[0].lane_ptr->done_ev[0]) != cudaErrorNotReady) break;
                }
            } else exec_job(jobs[0]);
        } catch (...) {
            if (parallel) m_.prefill_pool_wait();
            throw;
        }
        if (parallel) m_.prefill_pool_wait();

        for (const LaneJob& job : jobs) {
            if (!job.err.empty()) return {model::Status::Error, "mistral5: " + job.err};
        }

        if (parallel && lane_event_sync) {
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                for (size_t p = first_worker; p < jobs.size(); ++p) {
                    cudaStreamWaitEvent(m_.tp_stream(r), jobs[p].lane_ptr->done_ev[r], 0);
                }
            }
            cudaSetDevice(m_.tp_dev(0));
        }

        // Post-wave MTP history update (coalesced stitch + interior rows) & session state commit on main thread.
        segs_.clear();
        ragged_prompt_ = false;
        row_kv_stride_ = kBatchCap;
        batch_dwm_any_ = false;
        batch_dwm_all_ = false;
        Work& w0 = prompt_->work();
        if (m_.mtp()) {
            // Step A: batch all stitch rows (sg.pos - 1) across all jobs into one history_flush().
            {
                struct Collect {
                    BatchScratch::History& q;
                    Collect(BatchScratch::History& h, int cap) : q(h) {
                        q.on = true, q.cap = cap;
                        q.items.clear(), q.tok.clear(), q.pos.clear();
                        q.rows = 0;
                    }
                    ~Collect() {
                        q.on = false;
                        q.items.clear(), q.tok.clear(), q.pos.clear();
                        q.rows = 0;
                    }
                } collect(b.hist, std::min(kHistoryRows, b.w.R));
                for (const LaneJob& job : jobs) {
                    for (size_t i = 0; i < job.segs.size(); ++i) {
                        const Seg& sg = job.segs[i];
                        const int32_t* tk = job.seg_toks[i];
                        if (!sg.s->verdict_on_ && sg.pos > 0 && sg.s->mtp_next_ == sg.pos - 1) {
                            if (!sg.s->history_queue(sg.pos - 1, 1, tk, /*first_from_last=*/true, nullptr)) {
                                cudaMemcpyAsync(sg.s->ds_.w.hn, sg.s->h_last_, (size_t) E * 4,
                                                cudaMemcpyDeviceToDevice, stream_);
                                if (!sg.s->mtp_history(sg.s->w_, sg.pos - 1, 1, tk, sg.s->ds_.w.hn, err))
                                    return {model::Status::Error, "mistral5: " + err};
                            }
                        }
                    }
                }
                b.hist.on = false;
                if (!history_flush(err)) return {model::Status::Error, "mistral5: " + err};
            }
            // Step B: coalesce interior rows (rows > 1) per job when tp_mtp_sharded && multi-segment.
            void* vst[TpAllReduce::kMaxRanks] = {stream_};
            for (int r = 1; r < N; ++r) vst[r] = m_.tp_stream(r);
            const int mtp_st = Ls;
            const size_t mtp_off = (size_t) mtp_st * kTpRowTableCap;
            const int64_t qh = ((int64_t) g_.n_head * g_.head_dim) / N;
            const int64_t kwr = ((int64_t) g_.idx_dim + g_.idx_heads + 15) / 16 * 16;
            for (const LaneJob& job : jobs) {
                const float* job_hn = job.ctx.prompt->work().hn;
                bool any_interior = false;
                for (const Seg& sg : job.segs)
                    if (!sg.s->verdict_on_ && sg.rows > 1) {
                        any_interior = true;
                        break;
                    }
                if (!any_interior) continue;
                if (m_.tp_mtp_sharded() && job.segs.size() > 1) {
                    std::vector<int32_t> mtp_tok;
                    std::vector<int32_t> mtp_pos;
                    std::vector<Session*> row_sess;
                    std::vector<int> mtp_src_row;
                    mtp_tok.reserve((size_t) job.total_rows);
                    mtp_pos.reserve((size_t) job.total_rows);
                    row_sess.reserve((size_t) job.total_rows);
                    mtp_src_row.reserve((size_t) job.total_rows);
                    for (size_t i = 0; i < job.segs.size(); ++i) {
                        const Seg& sg = job.segs[i];
                        if (sg.s->verdict_on_ || sg.rows <= 1) continue;
                        const int32_t* tk = job.seg_toks[i];
                        for (int j = 0; j + 1 < sg.rows; ++j) {
                            mtp_tok.push_back(tk[j + 1]);
                            mtp_pos.push_back((int32_t) (sg.pos + j));
                            row_sess.push_back(sg.s);
                            mtp_src_row.push_back(sg.row0 + j);
                        }
                    }
                    const int live_rows = (int) mtp_tok.size();
                    const int step_cap = std::min(w0.R, kTpRowTableCap);
                    for (int r0 = 0; r0 < live_rows; r0 += step_cap) {
                        const int n = std::min(step_cap, live_rows - r0);
                        const int s0 = mtp_src_row[(size_t) r0];
                        bool contiguous = true;
                        for (int k = 1; k < n; ++k) {
                            if (mtp_src_row[(size_t) (r0 + k)] != s0 + k) {
                                contiguous = false;
                                break;
                            }
                        }
                        const int mslot = (int) (b.stage_n++ % kStage);
                        core::window_sync::host_sync(b.stage_ev[mslot]);
                        for (int tr = 0; tr < N; ++tr) {
                            const uint8_t** th = b.tp_row_kv_h[tr] + (size_t) mslot * 2 * (size_t) Ls_alloc * kTpRowTableCap + mtp_off;
                            const uint8_t** thi = th + (size_t) Ls_alloc * kTpRowTableCap;
                            for (int k = 0; k < n; ++k) {
                                const SdsaCache& sc = row_sess[(size_t) (r0 + k)]->tp_caches_[tr][(size_t) mtp_st];
                                th[k] = sc.kv;
                                thi[k] = sc.idx;
                            }
                            cudaSetDevice(m_.tp_dev(tr));
                            const cudaStream_t st = tr == 0 ? stream_ : m_.tp_stream(tr);
                            const size_t bytes = (size_t) n * sizeof(void*);
                            cudaMemcpyAsync(b.tp_sdsa[tr].row_kv + mtp_off, th, bytes, cudaMemcpyHostToDevice, st);
                            cudaMemcpyAsync(b.tp_sdsa[tr].row_ik + mtp_off, thi, bytes, cudaMemcpyHostToDevice, st);
                        }
                        cudaSetDevice(m_.tp_dev(0));
                        prompt_->stage_ragged(mtp_tok.data() + r0, mtp_pos.data() + r0, n, stream_);
                        for (int r = 0; r < N; ++r) {
                            cudaSetDevice(m_.tp_dev(r));
                            const cudaStream_t st = r == 0 ? stream_ : m_.tp_stream(r);
                            const MtpWeights& mt = m_.tp_mtp_weights(r);
                            TpWork* tw = r == 0 ? nullptr : &prompt_->tp_work(r);
                            if (r >= 1) prompt_->tp_stage_tokens(r, n, st);
                            const int32_t* tok_r = r == 0 ? w0.io : tw->io;
                            const int32_t* pos_r = r == 0 ? (w0.io + w0.R) : (tw->io + tw->R);
                            const float* src_hn = (r == 0 ? job_hn : job.ctx.prompt->tp_work(r).hn);
                            const float* hr = nullptr;
                            if (contiguous) {
                                hr = src_hn + (size_t) s0 * E;
                            } else {
                                float* hr_buf = r == 0 ? w0.streams : (tw->streams + (size_t) 2 * (size_t) tw->R * E);
                                for (int k = 0; k < n;) {
                                    int end = k + 1;
                                    while (end < n &&
                                           mtp_src_row[(size_t) (r0 + end)] == mtp_src_row[(size_t) (r0 + end - 1)] + 1)
                                        ++end;
                                    const size_t run = (size_t) (end - k);
                                    cudaMemcpyAsync(hr_buf + (size_t) k * E,
                                                    src_hn + (size_t) mtp_src_row[(size_t) (r0 + k)] * E,
                                                    run * (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, st);
                                    k = end;
                                }
                                hr = hr_buf;
                            }
                            float* xr = r == 0 ? w0.xr : tw->streams;
                            float* xf = r == 0 ? w0.xf : tw->upd;
                            float* xa = r == 0 ? w0.xa : (tw->streams + (size_t) tw->R * E);
                            float* proj = r == 0 ? w0.proj : tw->proj;
                            float* kw = r == 0 ? w0.kw : tw->kw;
                            embed_rows(m_.embedding(), tok_r, n, E, xr, st);
                            mtp_concat(xr, hr, mt.enorm, mt.hnorm, g_.rms_eps, n, E, proj, st);
                            if (r == 0) {
                                mx8(w0, mt.eh, proj, n, xf);
                                bk::rms_norm_rows(xf, mt.attn_norm, n, E, g_.rms_eps, xa, st);
                                mx8(w0, mt.sdsa.qkv, xa, n, proj);
                                bf16(w0, mt.sdsa.idx_kw.w, kwr, E, xa, n, kw, kwr);
                            } else {
                                prompt_->tp_mx8(r, mt.eh, proj, n, xf, st);
                                bk::rms_norm_rows(xf, mt.attn_norm, n, E, g_.rms_eps, xa, st);
                                prompt_->tp_mx8(r, mt.sdsa.qkv, xa, n, proj, st);
                                prompt_->tp_bf16(r, mt.sdsa.idx_kw.w, kwr, E, xa, n, kw, kwr, st);
                            }
                            const SdsaCache& c0 = row_sess[(size_t) r0]->tp_caches_[r][(size_t) mtp_st];
                            const int64_t ld = mt.sdsa.qkv.rows;
                            kv_store_rows_split(proj + qh, proj + qh + g_.head_dim, ld, pos_r, n,
                                                b.tp_sdsa[r].row_kv + mtp_off, c0, r, N, st);
                            idx_prepare_rows_split(nullptr, kw, kwr, mt.sdsa.k_norm, mt.sdsa.k_norm_b, g_.idx_eps, pos_r,
                                                   n, 0, 1.f, b.tp_sdsa[r].row_ik + mtp_off, c0, nullptr, nullptr, r, N, st);
                        }
                        cudaSetDevice(m_.device());
                        m_.tp_ar()->sync_peers_to_rank0(vst);
                        cudaEventRecord(b.stage_ev[mslot], stream_);
                        if (!check(err)) return {model::Status::Error, "mistral5: " + err};
                    }
                } else {
                    for (size_t i = 0; i < job.segs.size(); ++i) {
                        const Seg& sg = job.segs[i];
                        if (sg.s->verdict_on_) continue;
                        const int32_t* tk = job.seg_toks[i];
                        if (sg.rows > 1) {
                            const float* h_tp[TpAllReduce::kMaxRanks] = {};
                            if (m_.tp_mtp_sharded()) {
                                h_tp[0] = job_hn + (size_t) sg.row0 * E;
                                for (int r = 1; r < N; ++r) h_tp[r] = job.ctx.prompt->tp_work(r).hn + (size_t) sg.row0 * E;
                            }
                            if (!sg.s->mtp_history(w0, sg.pos, sg.rows - 1, tk + 1, job_hn + (size_t) sg.row0 * E, err,
                                                   m_.tp_mtp_sharded() ? h_tp : nullptr))
                                return {model::Status::Error, "mistral5: " + err};
                        }
                    }
                }
            }
            // Step C: save h_last_ and advance mtp_next_ after Step A has read previous h_last_.
            for (const LaneJob& job : jobs) {
                const float* job_hn = job.ctx.prompt->work().hn;
                for (size_t i = 0; i < job.segs.size(); ++i) {
                    const Seg& sg = job.segs[i];
                    if (sg.s->verdict_on_) {
                        sg.s->mtp_next_ = -1;
                        continue;
                    }
                    cudaMemcpyAsync(sg.s->h_last_, job_hn + (size_t) (sg.row0 + sg.rows - 1) * E, (size_t) E * 4,
                                    cudaMemcpyDeviceToDevice, stream_);
                    sg.s->mtp_next_ = sg.pos + sg.rows - 1;
                }
            }
        }
        if (N > 1) {
            for (int r = 1; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const cudaError_t ce = cudaStreamSynchronize(m_.tp_stream(r));
                if (ce != cudaSuccess) {
                    cudaSetDevice(m_.tp_dev(0));
                    return {model::Status::Error, "mistral5: ragged prefill/MTP update failed on TP rank " +
                                                        std::to_string(r) + ": " + std::string(cudaGetErrorString(ce))};
                }
            }
            cudaSetDevice(m_.tp_dev(0));
        }
        {
            const cudaError_t ce = cudaStreamSynchronize(stream_);
            if (ce != cudaSuccess)
                return {model::Status::Error,
                        "mistral5: MTP history update failed after parallel prefill: " + std::string(cudaGetErrorString(ce))};
        }
        for (const LaneJob& job : jobs) {
            for (size_t i = 0; i < job.segs.size(); ++i) {
                const Seg& sg = job.segs[i];
                sg.s->hist_.insert(sg.s->hist_.end(), job.seg_toks[i], job.seg_toks[i] + sg.rows);
                sg.s->win_pos_ = sg.pos + sg.rows;
                sg.s->win_rows_ = 0;
                sg.s->head_rows_ = 0;
                sg.s->stale_ = false;
                sg.s->cells_valid_ = sg.pos + sg.rows;
            }
        }

        remaining = std::move(next_wave);
    }
    return {};
}

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (about
// a second when most are off it, the time of some 300 rows in windows), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    constexpr int kCopiedFrom = 320;
    return m_.experts_off() ? kCopiedFrom : 2 * kRows;
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (m_.tp2()) return 0;   // the tensor pair's prompt borrows from its expert store as it begins
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return m_.tier()->closed_wanted(free_b);
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (m_.tp2()) {
        if (!prefill_tp2(r, err)) return {model::Status::Error, "mistral5: " + err};
        return {};
    }
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);   // the prompt's tokens the draft vocabulary lacks
    int done = 0;
    bool windows = false;
    // a short last piece past the window tail rides in the read's last pass as one more chunk (PromptPath::ride)
    const int last = r.n_tokens % PromptPath::kMaxChunk;
    prompt_->ride(r.n_tokens > last && last > chunk_from() && last <= PromptPath::kTailRides ? last : 0);
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        // the short last piece rides in the last pass, so it is not spread as a chunk of its own
        const int rem = bulk % PromptPath::kMaxChunk;
        const int ride = bulk > rem && rem > 0 && rem <= prompt_->tail_ride() ? rem : 0;
        const int chunks = (bulk - ride + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk + (passes_left == 1 ? ride : 0));
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err, r, t0, r.images, r.n_images)) return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        // A full pass has settled the recurrent state and left the last row for the next MTP input.
        // Windows still owe rows, and the final boundary already has the caller's own checkpoint.
        if (r.checkpoint && !windows && n > kRows && t0 < r.n_tokens && win_rows_ == 0 &&
            win_pos_ == r.pos + t0 && (!m_.mtp() || mtp_next_ == win_pos_ - 1)) {
            core::RunningState st;
            running_view(st);
            if (!r.checkpoint(win_pos_, st, err)) return {model::Status::Error, "mistral5: " + err};
        }
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) {
        stale_ = false;
        cells_valid_ = r.pos + done;
    }
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
void Session::images_done() { m_.encoder().release(); }

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    const bool same_dev = (enc.device() == m_.device());
    if (same_dev) {
        m_.end_extra_prefill_lanes(true);
        if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    }
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: when running on the main card, take what is free above the tier's floor, else lend slots
    // from the tier (copies) or shrink grown ext slots (homes) for the encode and restore after it (idea from #3055 by fortun8te).
    // When resident on a peer card (e.g. RTX 3090), the peer's reserve covers the transient workspace without disturbing the main card or prompt lanes.
    std::string err;
    core::ExpertTier* tier = same_dev ? m_.tier() : nullptr;
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    // During an external loan the reserved bytes may already be in use. Pay for the
    // encoder from the remaining copies and return only the segments it closed.
    const int64_t boundary = same_dev && tier && m_.vram_loan() ? tier->mapped_base() : -1;
    bool borrow = false;
    if (same_dev) {
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
        borrow = tier && (boundary >= 0 || free_b < tier->free_floor() + room);
    }
    if (borrow) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (tier->partial_lend()) {
            if (!(boundary >= 0 ? tier->lend_bytes(room) : tier->lend(room)))
                return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                                  " MiB)"};
        } else if (tier->main_card_homes() > 0) {
            tier->shrink();
        } else {
            tier->lend_all();
        }
        tier->settle();
        const auto status = core::gpu_mem_info(&free_b, &total_b);
        const uint64_t required = room + (boundary >= 0 ? 0 : tier->free_floor());
        if (status != cudaSuccess || free_b < required) {
            if (status != cudaSuccess) (void) cudaGetLastError();
            if (!prompt_->restore_tier(stream_, err, boundary)) return {model::Status::Error, "mistral5: " + err};
            if (status != cudaSuccess) return {model::Status::Error, "mistral5: cannot query free memory for the image encoder"};
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB, " + std::to_string(free_b >> 20) + " MiB free)"};
        }
    }
    grid = {};
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, grid.w, grid.h, err);
    if (borrow) {
        std::string rerr;
        if (!prompt_->restore_tier(stream_, rerr, boundary)) return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks& callbacks) {
    if (m_.tp2()) return {model::Status::NotImplemented, "mistral5: --gpu-mode tensor reads no picture rows"};
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    cells_valid_ = std::min(cells_valid_, pos);
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    prompt_->ride(0);   // a picture's rows are chunks of their own
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err, callbacks, t0))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
        if (callbacks.progress && (n > kRows || t0 == n_rows)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
            callbacks.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    cells_valid_ = pos + n_rows;
    return {};
}

}  // namespace basalt::models::mistral5
