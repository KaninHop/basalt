// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/window_sync.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass

bool ragged_prefill_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MISTRAL5_RAGGED_PREFILL");
        return !e || std::strcmp(e, "0") != 0;
    }();
    return on;
}
}

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err) {
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err)) return false;
    if (windows || tail) {
        rows = std::min(kRows, rows);
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    int S = std::max(1, std::min(prompt_->pass_cap(), (rows + R - 1) / R));
    if (S > 1 && rows - (S - 1) * R <= kRows) --S;   // a window-sized tail uses the window kernels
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
                embed_streams(m_.embedding(), w.io, n, E, w.streams, stream_);
                if (N > 1) {
                    if (m_.embedding_host()) {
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
        if (S == 1) body(w, rows, 0, keys_of(pos0 + rows - 1), false);
        bool stopped = false;
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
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
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi);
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
            if (!m_.mtp()) continue;
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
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
bool Session::prompt_end(std::string& err) { return prompt_->end(stream_, err); }

int Session::prefill_window_rows() const {
    if (m_.slots() <= 1) return 0;
    return m_.tp_size() > 1 ? PromptPath::tp_max_chunk() : kGridRows;
}

int Session::prefill_batch_rows() const {
    if (m_.tp_size() <= 1 || !m_.tp_sdsa_sharded() || m_.slots() <= 1 || !ragged_prefill_enabled()) return 0;
    return PromptPath::tp_max_chunk();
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
    int total_rows = 0;
    for (int i = 0; i < n; ++i) {
        if (reqs[i].n_tokens < 0) return {model::Status::Error, "mistral5: negative prefill_batch token count"};
        total_rows += reqs[i].n_tokens;
    }
    if (total_rows <= 0) return {};
    if (total_rows > PromptPath::tp_max_chunk() || total_rows > kTpRowTableCap) {
        for (int i = 0; i < n; ++i)
            if (model::Result r = sessions[i]->prefill_chunk(reqs[i]); !r.ok()) return r;
        return {};
    }

    // Validate all segments up front before mutating session state.
    for (int i = 0; i < n; ++i) {
        if (reqs[i].n_tokens == 0) continue;
        Session* s = static_cast<Session*>(sessions[i]);
        if (s->stale_ && reqs[i].pos > 0) return stale();
        if (reqs[i].pos + reqs[i].n_tokens > m_.context())
            return {model::Status::Refused, "mistral5: the prompt runs past the context"};
        if (model::Result b = s->ensured(reqs[i].pos + reqs[i].n_tokens); !b.ok()) return b;
    }

    std::string err;
    bool windows = false;
    if (!prompt_->begin(stream_, total_rows, windows, err)) return {model::Status::Error, "mistral5: " + err};
    if (windows || total_rows > prompt_->chunk_rows()) {
        for (int i = 0; i < n; ++i)
            if (model::Result r = sessions[i]->prefill_chunk(reqs[i]); !r.ok()) return r;
        return {};
    }

    for (int i = 0; i < n; ++i) {
        if (reqs[i].n_tokens == 0) continue;
        Session* s = static_cast<Session*>(sessions[i]);
        s->stale_ = true;
        if (!s->settle(reqs[i].pos, err)) return {model::Status::Error, "mistral5: " + err};
        s->hist_.resize((size_t) std::min<int64_t>(reqs[i].pos, (int64_t) s->hist_.size()));
        m_.draft_ctx(reqs[i].tokens, reqs[i].n_tokens, -1, stream_);
    }

    struct RaggedScope {
        Session* self;
        ~RaggedScope() {
            self->ragged_prompt_ = false;
            self->segs_.clear();
            self->batch_dwm_any_ = false;
            self->batch_dwm_all_ = false;
            self->row_kv_stride_ = kBatchCap;
        }
    } scope{this};

    segs_.clear();
    batch_dwm_any_ = false;
    batch_dwm_all_ = true;
    std::vector<int32_t> tokens_flat((size_t) total_rows);
    std::vector<int32_t> pos_flat((size_t) total_rows);
    std::vector<const int32_t*> seg_toks;
    seg_toks.reserve((size_t) n);
    int cur_row = 0;
    for (int i = 0; i < n; ++i) {
        const int rn = reqs[i].n_tokens;
        if (rn == 0) continue;
        Session* s = static_cast<Session*>(sessions[i]);
        const int64_t keys = s->keys_of(reqs[i].pos + rn - 1);
        segs_.push_back({s, cur_row, rn, reqs[i].pos, keys});
        seg_toks.push_back(reqs[i].tokens);
        std::memcpy(tokens_flat.data() + cur_row, reqs[i].tokens, (size_t) rn * sizeof(int32_t));
        for (int j = 0; j < rn; ++j) pos_flat[(size_t) (cur_row + j)] = (int32_t) (reqs[i].pos + j);
        batch_dwm_any_ = batch_dwm_any_ || s->dwm_on_;
        batch_dwm_all_ = batch_dwm_all_ && s->dwm_on_;
        cur_row += rn;
    }
    if (segs_.empty()) return {};

    BatchScratch& b = m_.batch();
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    const int N = m_.tp_size();
    const int Ls = g_.sdsa_layers();
    row_kv_stride_ = total_rows;
    try {
        for (int tr = 0; tr < N; ++tr) {
            const uint8_t** th = b.tp_row_kv_h[tr] + (size_t) slot * 2 * (size_t) Ls * kTpRowTableCap;
            const uint8_t** thi = th + (size_t) Ls * kTpRowTableCap;
            for (const Seg& sg : segs_)
                for (int row = sg.row0; row < sg.row0 + sg.rows; ++row)
                    for (int l = 0; l < Ls; ++l) {
                        th[(size_t) l * (size_t) total_rows + (size_t) row] = sg.s->tp_caches_[tr][(size_t) l].kv;
                        thi[(size_t) l * (size_t) total_rows + (size_t) row] = sg.s->tp_caches_[tr][(size_t) l].idx;
                    }
            cudaSetDevice(m_.tp_dev(tr));
            const cudaStream_t st = m_.tp_stream(tr);
            const size_t bytes = (size_t) Ls * (size_t) total_rows * sizeof(void*);
            cudaMemcpyAsync(b.tp_sdsa[tr].row_kv, th, bytes, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(b.tp_sdsa[tr].row_ik, thi, bytes, cudaMemcpyHostToDevice, st);
        }
        if (m_.dwm_loaded() && batch_dwm_any_ && !batch_dwm_all_) {
            uint8_t* dh = b.row_dwm_h + (size_t) slot * kTpRowTableCap;
            for (const Seg& sg : segs_) {
                const uint8_t on = sg.s->dwm_on_ ? 1u : 0u;
                std::fill(dh + sg.row0, dh + sg.row0 + sg.rows, on);
            }
            for (int tr = 0; tr < N; ++tr) {
                cudaSetDevice(m_.tp_dev(tr));
                cudaMemcpyAsync(b.row_dwm[tr], dh, (size_t) total_rows, cudaMemcpyHostToDevice, m_.tp_stream(tr));
            }
        }
        cudaSetDevice(m_.device());
        cudaEventRecord(b.stage_ev[slot], stream_);

        prompt_->use(0);
        prompt_->stage_ragged(tokens_flat.data(), pos_flat.data(), total_rows, stream_);
        Work& w = prompt_->work();
        const int E = g_.n_embd;
        embed_streams(m_.embedding(), w.io, total_rows, E, w.streams, stream_);
        if (m_.embedding_host()) {
            for (int r = 1; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const cudaStream_t st = m_.tp_stream(r);
                prompt_->tp_stage_tokens(r, total_rows, st);
                embed_streams(m_.embedding(), prompt_->tp_work(r).io, total_rows, E, prompt_->tp_work(r).streams, st);
            }
            cudaSetDevice(m_.device());
        } else {
            float* dsts[TpAllReduce::kMaxRanks] = {};
            void* vst[TpAllReduce::kMaxRanks] = {stream_};
            for (int r = 1; r < N; ++r) {
                dsts[r] = prompt_->tp_work(r).streams;
                vst[r] = m_.tp_stream(r);
            }
            m_.tp_ar()->broadcast(w.streams, dsts, vst, (int64_t) total_rows * kStreams * E);
            for (int r = 1; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                prompt_->tp_stage_tokens(r, total_rows, m_.tp_stream(r));
            }
            cudaSetDevice(m_.device());
        }

        prompt_->start(stream_);
        ragged_prompt_ = true;
        body_tp(w, total_rows, 0, 0, /*window=*/false);
        ragged_prompt_ = false;

        // Clear leader batch state before per-segment MTP history calls.
        const std::vector<Seg> done_segs = std::move(segs_);
        segs_.clear();
        row_kv_stride_ = kBatchCap;
        batch_dwm_any_ = false;
        batch_dwm_all_ = false;

        if (m_.mtp()) {
            for (size_t i = 0; i < done_segs.size(); ++i) {
                const Seg& sg = done_segs[i];
                const int32_t* tk = seg_toks[i];
                if (sg.pos > 0 && sg.s->mtp_next_ == sg.pos - 1) {
                    cudaMemcpyAsync(sg.s->ds_.w.hn, sg.s->h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                    if (!sg.s->mtp_history(sg.s->w_, sg.pos - 1, 1, tk, sg.s->ds_.w.hn, err))
                        return {model::Status::Error, "mistral5: " + err};
                }
                if (sg.rows > 1 && !sg.s->mtp_history(w, sg.pos, sg.rows - 1, tk + 1, w.hn + (size_t) sg.row0 * E, err))
                    return {model::Status::Error, "mistral5: " + err};
                cudaMemcpyAsync(sg.s->h_last_, w.hn + (size_t) (sg.row0 + sg.rows - 1) * E, (size_t) E * 4,
                                cudaMemcpyDeviceToDevice, stream_);
                sg.s->mtp_next_ = sg.pos + sg.rows - 1;
            }
        }
        prompt_->use(0);

        for (int r = 1; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            if (cudaStreamSynchronize(m_.tp_stream(r)) != cudaSuccess) {
                cudaSetDevice(m_.device());
                return {model::Status::Error, "mistral5: ragged prefill failed on TP rank " + std::to_string(r)};
            }
        }
        cudaSetDevice(m_.device());
        if (cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: ragged prefill failed"};
        if (!check(err)) return {model::Status::Error, "mistral5: " + err};

        for (size_t i = 0; i < done_segs.size(); ++i) {
            const Seg& sg = done_segs[i];
            sg.s->hist_.insert(sg.s->hist_.end(), seg_toks[i], seg_toks[i] + sg.rows);
            sg.s->win_pos_ = sg.pos + sg.rows;
            sg.s->win_rows_ = 0;
            sg.s->head_rows_ = 0;
            sg.s->stale_ = false;
        }
    } catch (const std::exception& e) {
        scan_fork_ = -1;
        prompt_->hold(false);
        cudaSetDevice(m_.device());
        return {model::Status::Error, std::string("mistral5: ") + e.what()};
    }
    return {};
}

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (about
// a second when most are off it, the time of some 300 rows in windows), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    constexpr int kCopiedFrom = 320;
    return m_.experts()->off_card() ? kCopiedFrom : 2 * kRows;
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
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
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        const int chunks = (bulk + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err)) return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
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
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends for the encode
    // and maps again after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const bool lend = tier && free_b < tier->free_floor() + room;
    if (lend) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (!tier->lend(room))
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB)"};
    }
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (lend) {
        std::string rerr;
        if (!tier->reclaim(rerr, true)) return {model::Status::Error, "mistral5: " + rerr};
        tier->grow();
        if (!m_.experts()->prompt_begin(stream_, rerr) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
