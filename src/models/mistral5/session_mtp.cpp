// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err,
                          const float* const* h_tp) {
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    if (m_.tp_mtp_sharded()) {
        const int N = m_.tp_size();
        const int mtp_st = g_.sdsa_layers();
        const int64_t qh = ((int64_t) g_.n_head * g_.head_dim) / N;
        const int64_t kwr = ((int64_t) g_.idx_dim + g_.idx_heads + 15) / 16 * 16;
        void* vst[TpAllReduce::kMaxRanks] = {stream_};
        for (int r = 1; r < N; ++r) vst[r] = m_.tp_stream(r);
        BatchScratch& b = m_.batch();
        for (int r0 = 0; r0 < rows; r0 += w.R) {
            const int n = std::min(w.R, rows - r0);
            int stage_slot = 0;
            if (chunk) {
                prompt_->stage(next + r0, n, pos0 + r0, stream_);
            } else {
                stage(w, next + r0, n, pos0 + r0);
                stage_slot = (int) ((stage_n_ - 1) % kStage);
            }
            const int32_t* io_src = io_h_ + (size_t) stage_slot * 2 * kRows;
            if (!h_tp) {
                for (int r = 1; r < N; ++r) {
                    TpWork& tw = chunk ? prompt_->tp_work(r) : b.tp_solo[r];
                    cudaMemcpyPeerAsync(tw.hn, m_.tp_dev(r), h + (size_t) r0 * E, m_.tp_dev(0),
                                        (size_t) n * (size_t) E * 4, stream_);
                }
                m_.tp_ar()->sync_rank0_to_peers(vst);
            }
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const cudaStream_t st = r == 0 ? stream_ : m_.tp_stream(r);
                const MtpWeights& mt = m_.tp_mtp_weights(r);
                TpWork* tw = r == 0 ? nullptr : (chunk ? &prompt_->tp_work(r) : &b.tp_solo[r]);
                if (r >= 1) {
                    if (chunk) {
                        prompt_->tp_stage_tokens(r, n, st);
                    } else {
                        cudaMemcpyAsync(tw->io, io_src, (size_t) n * 4, cudaMemcpyHostToDevice, st);
                        cudaMemcpyAsync(tw->io + tw->R, io_src + w.R, (size_t) n * 4, cudaMemcpyHostToDevice, st);
                    }
                }
                const int32_t* tok_r = r == 0 ? w.io : tw->io;
                const int32_t* pos_r = r == 0 ? (w.io + w.R) : (tw->io + tw->R);
                const float* hr = h_tp ? (h_tp[r] + (size_t) r0 * E) : (r == 0 ? (h + (size_t) r0 * E) : tw->hn);
                // On chunk && r >= 1, tw->hn aliases tw->xa/xf, so use streams/upd/streams+R*E to avoid overwriting hr.
                float* xr = r == 0 ? w.xr : (chunk ? tw->streams : tw->upd);
                float* xf = r == 0 ? w.xf : (chunk ? tw->upd : tw->xf);
                float* xa = r == 0 ? w.xa : (chunk ? (tw->streams + (size_t) tw->R * E) : tw->xa);
                float* proj = r == 0 ? w.proj : tw->proj;
                float* kw = r == 0 ? w.kw : tw->kw;
                embed_rows(m_.embedding(), tok_r, n, E, xr, st);
                mtp_concat(xr, hr, mt.enorm, mt.hnorm, g_.rms_eps, n, E, proj, st);
                if (r == 0) {
                    mx8(w, mt.eh, proj, n, xf);
                    bk::rms_norm_rows(xf, mt.attn_norm, n, E, g_.rms_eps, xa, st);
                    mx8(w, mt.sdsa.qkv, xa, n, proj);
                    bf16(w, mt.sdsa.idx_kw.w, kwr, E, xa, n, kw, kwr);
                } else if (chunk) {
                    prompt_->tp_mx8(r, mt.eh, proj, n, xf, st);
                    bk::rms_norm_rows(xf, mt.attn_norm, n, E, g_.rms_eps, xa, st);
                    prompt_->tp_mx8(r, mt.sdsa.qkv, xa, n, proj, st);
                    prompt_->tp_bf16(r, mt.sdsa.idx_kw.w, kwr, E, xa, n, kw, kwr, st);
                } else {
                    bk::native_quantize_q8_1(proj, tw->xq, (int) mt.eh.K, n, st);
                    bk::native_mxfp8_mmvq(mt.eh.w, tw->xq, xf, (int) mt.eh.K, (int) mt.eh.rows, n, st);
                    bk::rms_norm_rows(xf, mt.attn_norm, n, E, g_.rms_eps, xa, st);
                    bk::native_quantize_q8_1(xa, tw->xq, (int) mt.sdsa.qkv.K, n, st);
                    bk::native_mxfp8_mmvq(mt.sdsa.qkv.w, tw->xq, proj, (int) mt.sdsa.qkv.K, (int) mt.sdsa.qkv.rows, n, st);
                    bk::bf16_gemv_fp32_mmvf_multi(xa, E, mt.sdsa.idx_kw.w, kw, kwr, E, kwr, n, st);
                }
                const SdsaCache& sc = tp_caches_[r][(size_t) mtp_st];
                const int64_t ld = mt.sdsa.qkv.rows;
                kv_store_split(proj + qh, proj + qh + g_.head_dim, ld, pos_r, n, sc, r, N, st);
                idx_prepare_split(nullptr, kw, kwr, mt.sdsa.k_norm, mt.sdsa.k_norm_b, g_.idx_eps, pos_r, n, 0, 1.f, sc,
                                  nullptr, nullptr, r, N, st);
            }
            cudaSetDevice(m_.device());
            m_.tp_ar()->sync_peers_to_rank0(vst);
            if (!chunk) cudaEventRecord(stage_ev_[stage_slot], stream_);
        }
        return check(err);
    }
    const MtpWeights& mt = *m_.mtp();
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// A draft_batch settles its slots one after the other: each slot's MTP rows join one call instead of a call of their own
// (about ten small kernels each). The rows' states are copied now, before the slot's last-state copy overwrites h_last_.
bool Session::history_queue(int64_t pos0, int rows, const int32_t* next, bool first_from_last, const float* tap_rows) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (!q.on || q.rows + rows > q.cap || (int) q.items.size() >= bk::kWindowSegsMax) return false;
    const size_t E = (size_t) g_.n_embd;
    float* dst = b.dr.cat + (size_t) q.rows * E;
    const int lead = first_from_last ? 1 : 0;
    if (lead) cudaMemcpyAsync(dst, h_last_, E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (rows > lead) cudaMemcpyAsync(dst + (size_t) lead * E, tap_rows, (size_t) (rows - lead) * E * 4, cudaMemcpyDeviceToDevice, stream_);
    for (int i = 0; i < rows; ++i) {
        q.tok.push_back(next[i]);
        q.pos.push_back((int32_t) (pos0 + i));
    }
    q.items.push_back({this, q.rows, rows});
    q.rows += rows;
    return true;
}

// The queued slots' MTP cache rows in one pass over every row, each segment's keys to its own session's cache (the rows
// are what mtp_history makes of them alone, row by row).
bool Session::history_flush(std::string& err) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (q.items.empty()) return true;
    const MtpWeights& mt = *m_.mtp();
    Work& w = b.w;
    const int E = g_.n_embd, rows = q.rows;
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + (size_t) slot * 2 * w.R;
    std::fill(io, io + 2 * w.R, 0);
    std::copy(q.tok.begin(), q.tok.end(), io);
    std::copy(q.pos.begin(), q.pos.end(), io + w.R);
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    segs_.clear();
    for (const BatchScratch::History::Item& it : q.items) segs_.push_back({it.s, it.row0, it.rows, (int64_t) q.pos[(size_t) it.row0], 1});
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    try {
        if (m_.tp_mtp_sharded()) {
            const int N = m_.tp_size();
            const int mtp_st = g_.sdsa_layers();
            const int64_t qh = ((int64_t) g_.n_head * g_.head_dim) / N;
            const int64_t kwr = ((int64_t) g_.idx_dim + g_.idx_heads + 15) / 16 * 16;
            const size_t li = (size_t) mtp_st * kBatchCap;
            void* vst[TpAllReduce::kMaxRanks] = {stream_};
            for (int r = 1; r < N; ++r) {
                vst[r] = m_.tp_stream(r);
                cudaMemcpyPeerAsync(b.tp_dr[r].hin, m_.tp_dev(r), b.dr.cat, m_.tp_dev(0),
                                    (size_t) rows * (size_t) E * 4, stream_);
            }
            m_.tp_ar()->sync_rank0_to_peers(vst);
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const cudaStream_t st = r == 0 ? stream_ : m_.tp_stream(r);
                const MtpWeights& mr = m_.tp_mtp_weights(r);
                TpWork* tw = r == 0 ? nullptr : &b.tp_batch[r];
                if (r >= 1) {
                    cudaMemcpyAsync(tw->io, io, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
                    cudaMemcpyAsync(tw->io + tw->R, io + w.R, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
                }
                const int32_t* tok_r = r == 0 ? w.io : tw->io;
                const int32_t* pos_r = r == 0 ? (w.io + w.R) : (tw->io + tw->R);
                const float* hr = r == 0 ? b.dr.cat : b.tp_dr[r].hin;
                float* xr = r == 0 ? w.xr : tw->upd;
                float* xf = r == 0 ? w.xf : tw->xf;
                float* xa = r == 0 ? w.xa : tw->xa;
                float* proj = r == 0 ? w.proj : tw->proj;
                float* kw = r == 0 ? w.kw : tw->kw;
                float* cat = r == 0 ? w.proj : b.tp_dr[r].cat;
                embed_rows(m_.embedding(), tok_r, rows, E, xr, st);
                mtp_concat(xr, hr, mr.enorm, mr.hnorm, g_.rms_eps, rows, E, cat, st);
                if (r == 0) {
                    mx8(w, mr.eh, cat, rows, xf);
                    bk::rms_norm_rows(xf, mr.attn_norm, rows, E, g_.rms_eps, xa, st);
                    mx8(w, mr.sdsa.qkv, xa, rows, proj);
                    bf16(w, mr.sdsa.idx_kw.w, kwr, E, xa, rows, kw, kwr);
                } else {
                    bk::native_quantize_q8_1(cat, tw->xq, (int) mr.eh.K, rows, st);
                    bk::native_mxfp8_mmvq(mr.eh.w, tw->xq, xf, (int) mr.eh.K, (int) mr.eh.rows, rows, st);
                    bk::rms_norm_rows(xf, mr.attn_norm, rows, E, g_.rms_eps, xa, st);
                    bk::native_quantize_q8_1(xa, tw->xq, (int) mr.sdsa.qkv.K, rows, st);
                    bk::native_mxfp8_mmvq(mr.sdsa.qkv.w, tw->xq, proj, (int) mr.sdsa.qkv.K, (int) mr.sdsa.qkv.rows, rows, st);
                    bk::bf16_gemv_fp32_mmvf_multi(xa, E, mr.sdsa.idx_kw.w, kw, kwr, E, kwr, rows, st);
                }
                const SdsaCache& c0 = segs_[0].s->tp_caches_[r][(size_t) mtp_st];
                const int64_t ld = mr.sdsa.qkv.rows;
                kv_store_rows_split(proj + qh, proj + qh + g_.head_dim, ld, pos_r, rows, b.tp_sdsa[r].row_kv + li, c0, r, N, st);
                idx_prepare_rows_split(nullptr, kw, kwr, mr.sdsa.k_norm, mr.sdsa.k_norm_b, g_.idx_eps, pos_r, rows, 0, 1.f,
                                       b.tp_sdsa[r].row_ik + li, c0, nullptr, nullptr, r, N, st);
            }
            cudaSetDevice(m_.device());
            m_.tp_ar()->sync_peers_to_rank0(vst);
        } else {
            embed_rows(m_.embedding(), w.io, rows, E, w.xr, stream_);
            mtp_concat(w.xr, b.dr.cat, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.proj, stream_);
            mx8(w, mt.eh, w.proj, rows, w.xf);
            bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, stream_);
            sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, rows, w.io + w.R, true, false, kMtpState);
        }
    } catch (const std::exception& e) {
        segs_.clear();
        err = e.what();
        return false;
    }
    segs_.clear();
    q.items.clear(), q.tok.clear(), q.pos.clear();
    q.rows = 0;
    return check(err);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd, S = m_.batch_rows();
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        int32_t* pick = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: the route goes first on this stream, the card's own
        // experts beside the mixer and the shared expert on the side stream (as a window's blocks), merged after them
        moe_route(w, mt.moe, w.xr, rows, false);
        cudaEventRecord(fork_ev_, stream_);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        std::swap(stream_, side_);
        {
            const bk::PdlScope pdl(true, true);
            decode_own(w, mt.moe, rows, false, false);
        }
        std::swap(stream_, side_);
        cudaEventRecord(join_ev_, side_);
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        add(b.dr.x, w.upd, b.dr.res, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(b.dr.res, mt.ffn_norm, rows, E, eps, w.xf, stream_);
        window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, rows, false);
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        moe_finish(w, mt.moe, rows, false, w.routed);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
        add(w.upd, b.dr.res, w.upd, (int64_t) rows * E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, rows, E, eps, w.hn, stream_);
        const Mx8& head = m_.draft_head();
        mx8(w, head, w.hn, rows, b.logits);
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) throw std::runtime_error("the draft head's pick needs thread-block clusters");
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

void Session::draft_rows_tp(int rows, int n, int64_t keys, bool solo) {
    const int N = m_.tp_size();
    const int E = g_.n_embd;
    const int S = solo ? 1 : m_.batch_rows();
    const int mtp_st = g_.sdsa_layers();
    const float eps = g_.rms_eps;
    BatchScratch& b = m_.batch();
    Work& w = solo ? ds_.w : b.w;
    const MtpWeights& mt0 = m_.tp_mtp_weights(0);
    TpAllReduce* tp_ar = m_.tp_ar();

    TpRunCtx ctx;
    ctx.lane = 0;
    ctx.prompt = prompt_;
    ctx.tp_ar = tp_ar;
    ctx.st[0] = stream_;
    for (int r = 1; r < N; ++r) ctx.st[r] = m_.tp_stream(r);
    ctx.side = side_;
    ctx.fork_ev = fork_ev_;
    ctx.join_ev = join_ev_;
    ctx.tp_sdsa = b.tp_sdsa;
    ctx.row_dwm = b.row_dwm;
    ctx.tp_merged_cand = b.tp_merged_cand;
    ctx.tp_cand_stage0 = b.tp_cand_stage0;
    ctx.tp_cand_cnt_stage0 = b.tp_cand_cnt_stage0;
    ctx.segs = &segs_;
    ctx.row_kv_stride = kBatchCap;
    ctx.batch_dwm_any = false;
    ctx.batch_dwm_all = false;
    ctx.ragged_prompt = false;
    ctx.scan_fork = -1;

    TpWork* tw[TpAllReduce::kMaxRanks] = {};
    cudaStream_t st[TpAllReduce::kMaxRanks] = {stream_};
    void* vst[TpAllReduce::kMaxRanks] = {stream_};
    float* upd_p[TpAllReduce::kMaxRanks] = {w.upd};
    const float* upd_cp[TpAllReduce::kMaxRanks] = {w.upd};
    const SdsaWeights* sdsa_ov[TpAllReduce::kMaxRanks] = {&mt0.sdsa};
    for (int r = 1; r < N; ++r) {
        tw[r] = solo ? &b.tp_solo[r] : &b.tp_batch[r];
        st[r] = m_.tp_stream(r);
        vst[r] = st[r];
        upd_p[r] = tw[r]->upd;
        upd_cp[r] = tw[r]->upd;
        sdsa_ov[r] = &m_.tp_mtp_weights(r).sdsa;
    }

    int32_t* io0 = solo ? ds_.io : b.dr.io;
    float* hin0 = solo ? ds_.hin : b.dr.hin;
    float* cat0 = solo ? ds_.cat : b.dr.cat;
    float* x0 = solo ? ds_.x : b.dr.x;
    float* res0 = solo ? ds_.res : b.dr.res;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;

    for (int j = 0; j < n; ++j) {
        const int32_t* pos_ov[TpAllReduce::kMaxRanks] = {};
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            const MtpWeights& mr = m_.tp_mtp_weights(r);
            int32_t* io_r = r == 0 ? io0 : b.tp_dr[r].io;
            pos_ov[r] = io_r + (size_t) j * S;
            const int32_t* tok_r = io_r + (size_t) (kMaxDrafts + j) * S;
            float* hin_r = r == 0 ? hin0 : b.tp_dr[r].hin;
            float* cat_r = r == 0 ? cat0 : b.tp_dr[r].cat;
            float* x_r = r == 0 ? x0 : b.tp_dr[r].x;
            float* xa_r = r == 0 ? w.xa : tw[r]->xa;
            float* hn_r = r == 0 ? w.hn : tw[r]->hn;
            embed_rows(m_.embedding(), tok_r, rows, E, xa_r, st[r]);
            mtp_concat(xa_r, j == 0 ? hin_r : hn_r, mr.enorm, mr.hnorm, eps, rows, E, cat_r, st[r]);
            if (r == 0) {
                mx8(w, mr.eh, cat_r, rows, x_r);
            } else {
                bk::native_quantize_q8_1(cat_r, tw[r]->xq, (int) mr.eh.K, rows, st[r]);
                bk::native_mxfp8_mmvq(mr.eh.w, tw[r]->xq, x_r, (int) mr.eh.K, (int) mr.eh.rows, rows, st[r]);
            }
        }
        cudaSetDevice(m_.device());
        bk::rms_norm_rows(x0, mt0.moe.norm, rows, E, eps, w.xr, st[0]);
        const bool pre_q = moe_route(w, mt0.moe, w.xr, rows, false);
        cudaEventRecord(fork_ev_, st[0]);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        std::swap(stream_, side_);
        {
            const bk::PdlScope pdl(true, true);
            decode_own(w, mt0.moe, rows, pre_q, false);
        }
        std::swap(stream_, side_);
        cudaEventRecord(join_ev_, side_);

        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            const MtpWeights& mr = m_.tp_mtp_weights(r);
            float* x_r = r == 0 ? x0 : b.tp_dr[r].x;
            float* xa_r = r == 0 ? w.xa : tw[r]->xa;
            void* xq_r = r == 0 ? w.xq : tw[r]->xq;
            bk::rms_norm_rows(x_r, mr.attn_norm, rows, E, eps, xa_r, st[r]);
            bk::native_quantize_q8_1(xa_r, xq_r, E, rows, st[r]);
        }
        cudaSetDevice(m_.device());
        sdsa_tp_ctx(ctx, w, -1, mtp_st, rows, keys, /*chunk=*/false, /*batch=*/!solo, sdsa_ov, pos_ov);

        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            const MtpWeights& mr = m_.tp_mtp_weights(r);
            float* x_r = r == 0 ? x0 : b.tp_dr[r].x;
            float* res_r = r == 0 ? res0 : b.tp_dr[r].res;
            float* xf_r = r == 0 ? w.xf : tw[r]->xf;
            float* upd_r = upd_p[r];
            add(x_r, upd_r, res_r, (int64_t) rows * E, st[r]);
            bk::rms_norm_rows(res_r, mr.ffn_norm, rows, E, eps, xf_r, st[r]);
            if (r == 0) {
                window_mlp(w, mr.moe.sh_up, mr.moe.sh_down, rows, false);
            } else {
                TpWork& t = *tw[r];
                bk::native_quantize_q8_1(xf_r, t.xq, E, rows, st[r]);
                bk::native_mxfp8_mmvq(mr.moe.sh_up.w, t.xq, t.ffh, (int) mr.moe.sh_up.K, (int) mr.moe.sh_up.rows, rows, st[r]);
                relu2_q8_1(t.ffh, t.ffh, t.xq, (int64_t) rows * mr.moe.sh_up.rows, g_.clamp, st[r]);
                bk::native_mxfp8_mmvq(mr.moe.sh_down.w, t.xq, upd_r, (int) mr.moe.sh_down.K, (int) mr.moe.sh_down.rows, rows, st[r]);
            }
        }
        cudaSetDevice(m_.device());
        cudaStreamWaitEvent(st[0], join_ev_, 0);
        const float* extra_p[TpAllReduce::kMaxRanks] = {w.routed, nullptr, nullptr, nullptr};
        if (m_.tp_lat_up_sharded()) {
            const int64_t lth = g_.n_latent / N;
            moe_finish(w, mt0.moe, rows, false, w.routed, nullptr, /*skip_lat_up=*/true);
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
                    bk::bf16_gemv_fp32_mmvf_multi(w.latn, g_.n_latent, mt0.moe.lat_up.w, dst, E, lth, E, rows, st[0]);
                else
                    bk::bf16_gemv_fp32_mmvf_multi(tw[r]->latn, lth, m_.tp_mtp_weights(r).moe.lat_up.w, dst, E, lth, E, rows, st[r]);
                extra_p[r] = dst;
            }
            cudaSetDevice(m_.device());
        } else {
            moe_finish(w, mt0.moe, rows, false, w.routed);
        }
        tp_ar->allreduce(upd_cp, extra_p, upd_p, vst, (int64_t) rows * E);

        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            const MtpWeights& mr = m_.tp_mtp_weights(r);
            float* res_r = r == 0 ? res0 : b.tp_dr[r].res;
            float* upd_r = upd_p[r];
            float* hn_r = r == 0 ? w.hn : tw[r]->hn;
            add(upd_r, res_r, upd_r, (int64_t) rows * E, st[r]);
            bk::rms_norm_rows(upd_r, mr.norm, rows, E, eps, hn_r, st[r]);
        }
        cudaSetDevice(m_.device());

        const Mx8& head = m_.draft_head();
        int32_t* pick = io0 + (size_t) (kMaxDrafts + 1 + j) * S;
        if (solo) {
            float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
            bk::native_quantize_q8_1(w.hn, w.xq, E, 1, st[0]);
            bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, pick,
                               m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, st[0]);
        } else {
            if (m_.tp_dhead_sharded()) {
                const float* lg_cp[TpAllReduce::kMaxRanks] = {};
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(m_.tp_dev(r));
                    const Mx8& hm = m_.tp_draft_head(r);
                    if (r == 0) {
                        mx8(w, hm, w.hn, rows, b.tp_logits[0]);
                    } else {
                        bk::native_quantize_q8_1(tw[r]->hn, tw[r]->xq, (int) hm.K, rows, st[r]);
                        bk::native_mxfp8_mmvq(hm.w, tw[r]->xq, b.tp_logits[r], (int) hm.K, (int) hm.rows, rows, st[r]);
                    }
                    lg_cp[r] = b.tp_logits[r];
                }
                cudaSetDevice(m_.device());
                tp_ar->gather_rows_2d(lg_cp, b.logits, vst, rows, head.rows / N);
            } else {
                mx8(w, head, w.hn, rows, b.logits);
            }
            float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;
            if (!(m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, st[0]))) {
                if (m_.draft_map()) throw std::runtime_error("the draft head's pick needs thread-block clusters");
                bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, st[0]);
                bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, st[0]);
            }
        }
        if (j + 1 < n) {
            for (int r = 1; r < N; ++r) {
                cudaMemcpyPeerAsync(b.tp_dr[r].io + (size_t) (kMaxDrafts + 1 + j) * S, m_.tp_dev(r),
                                    pick, m_.tp_dev(0), (size_t) rows * 4, st[0]);
            }
            tp_ar->sync_rank0_to_peers(vst);
        }
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    {
        // the slots' settles queue their MTP rows (history_queue); they run as one call once every slot is settled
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
        model::Result bad;
        for (int i = 0; i < count; ++i) {
            Session* s = static_cast<Session*>(peers[i]);
            int k = n[i];
            if (model::Result r = s->draft_ready(pos[i], k); !r.ok()) {
                bad = r;
                break;
            }
            if (k == 0) continue;
            m_.draft_ctx(nullptr, 0, anchors[i], stream_);
            s->ds_.pending = k;
            on.push_back(s), at.push_back(i);
            most = std::max(most, k);
        }
        std::string herr;
        b.hist.on = false;
        const bool flushed = history_flush(herr);   // the settled slots' rows, also when a later slot failed
        if (!bad.ok()) return bad;
        if (!flushed) {
            for (Session* s : on) s->ds_.pending = 0;
            return {model::Status::Error, "mistral5: the drafter: " + herr};
        }
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return fail(err);
    try {
        const bk::PdlScope pdl(true, true);
        if (m_.tp_mtp_sharded()) {
            const int N = m_.tp_size();
            void* vst[TpAllReduce::kMaxRanks] = {stream_};
            for (int r = 1; r < N; ++r) {
                vst[r] = m_.tp_stream(r);
                cudaSetDevice(m_.tp_dev(r));
                cudaMemcpyAsync(b.tp_dr[r].io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice,
                                m_.tp_stream(r));
            }
            cudaSetDevice(m_.device());
            for (int r = 1; r < N; ++r) {
                cudaMemcpyPeerAsync(b.tp_dr[r].hin, m_.tp_dev(r), b.dr.hin, m_.tp_dev(0),
                                    (size_t) rows * (size_t) g_.n_embd * 4, stream_);
            }
            m_.tp_ar()->sync_rank0_to_peers(vst);
            draft_rows_tp(rows, most, most_keys, /*solo=*/false);
        } else {
            draft_rows(rows, most, most_keys);
        }
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    segs_.clear();
    for (int r = 0; r < rows; ++r) {   // each slot's picks and their log probabilities, read by its draft_end
        Drafts& d = on[(size_t) r]->ds_;
        cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1, 4, b.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                          (size_t) d.pending, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(d.lp_h, bk::kLogprobStride * 4, b.dr.lp + (size_t) r * (m_.draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, bk::kLogprobStride * 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: they run on the side stream beside the attention and
        // the shared expert (as a window's blocks)
        const bool ring = j == 0 && m_.experts()->draft_ram_step0();
        cudaEventRecord(fork_ev_, stream_);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        std::swap(stream_, side_);
        moe_start(w, mt.moe, w.xr, 1, ring);   // wait for RAM experts only on the first draft step
        std::swap(stream_, side_);
        cudaEventRecord(join_ev_, side_);
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        bk::add_rms_norm(ds_.x, w.upd, nullptr, mt.ffn_norm, 1, E, eps, ds_.res, w.xf, stream_);
        window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, 1);
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        moe_finish(w, mt.moe, 1, ring, w.routed);
        bk::add_rms_norm(w.routed, w.upd, ds_.res, mt.norm, 1, E, eps, nullptr, w.hn, stream_);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_);
    }
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if ((m_.tp_size() <= 1 || (m_.tier() && m_.tier()->closed_wanted(0) > 0)) && !prompt_end(err))
        return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err) || mtp_next_ != pos - 1) n = 0;   // the next window reports what is wrong; no state for
    return {};                                                        // the row before the anchor
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.tp2()) return draft_begin_tp2(anchor, pos, n);
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    m_.draft_ctx(nullptr, 0, anchor, stream_);
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = draft_graph_key(keys, n, m_.experts()->draft_ram_step0());
    try {
        const bk::PdlScope pdl(true, true);
        if (m_.tp_mtp_sharded()) {
            const int N = m_.tp_size();
            BatchScratch& b = m_.batch();
            void* vst[TpAllReduce::kMaxRanks] = {stream_};
            for (int r = 1; r < N; ++r) {
                vst[r] = m_.tp_stream(r);
                cudaSetDevice(m_.tp_dev(r));
                cudaMemcpyAsync(b.tp_dr[r].io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, m_.tp_stream(r));
            }
            cudaSetDevice(m_.device());
            for (int r = 1; r < N; ++r) {
                cudaMemcpyPeerAsync(b.tp_dr[r].hin, m_.tp_dev(r), ds_.hin, m_.tp_dev(0), (size_t) g_.n_embd * 4, stream_);
            }
            m_.tp_ar()->sync_rank0_to_peers(vst);
            draft_rows_tp(1, n, keys, /*solo=*/true);
        } else {
            auto it = ds_.graphs.find(key);
            if (it != ds_.graphs.end()) {
                if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            } else if (ds_.direct.insert(key).second) {
                draft_chain(n, keys);
            } else {
                bool stale_bucket = false;
                for (const auto& kv : ds_.graphs)
                    if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
                if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
                core::CapturedGraph gr;
                if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
                draft_chain(n, keys);
                if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
                ds_.graphs.emplace(key, std::move(gr));
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (m_.tp2()) return draft_end_tp2(ids, conf, max_n, n);
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        const float v = ds_.lp_h[(size_t) i * bk::kLogprobStride];
        conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
    }
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
