// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

size_t q8_bytes(int64_t rows, int64_t K) { return (size_t) rows * (size_t) (K / 32) * 36; }

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim,
                              2 * (int64_t) g.n_embd});   // the MTP block's concatenated input too
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer). `context`: the keys an attention row reads at most.
// `batch`: a batch window's (every row on the window kernels, the attention a segment of at most kRows rows at a time);
// otherwise more rows than kRows are a prompt chunk's, whose products have their own planes (prompt.hpp) and whose
// attention scores take `scores` floats.
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a, bool batch = false, bool reuse = false,
              int64_t scores = kPromptScores) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    // Prompt chunks finish the routed branch before the mixer and the shared MLP when reusing buffers.
    const bool chunk = R > kRows && !batch;
    w.prompt = chunk;
    const bool share = chunk && reuse;
    const int64_t hidden = R * E;
    const size_t proj = (size_t) R * proj_width(g) * sizeof(float);
    const size_t planes = chunk ? ExpertBufs::hidden_bytes(g, R) : 0;
    // A block uses either DeltaProduct or sparse attention.
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    const int64_t out = std::max((int64_t) R * g.gdp.out_cols(), chunk ? idx : 0);
    // The expert outputs, sparse attention outputs and final rows are live at different times.
    // Only the convolution needs the whole projection at once.
    const int64_t conv = (int64_t) R * g.gdp.conv_cols(), pairs = P * g.n_latent;
    const int64_t prefix = std::max(att + (int64_t) 2 * R * g.head_dim, 2 * hidden);
    const int64_t front = std::max((int64_t) ((planes + 255) / 256 * 64), prefix);
    const int64_t tail = std::max({att, pairs, hidden});
    const bool split = share && front % 64 == 0 && front + tail <= (int64_t) (proj / sizeof(float));
    // The router and MLP finish reading their inputs before their products write the hidden planes.
    // Keep xr beyond QKV and the MTP concat, before the final rows. The two indexer buffers then share xa.
    const bool pack = split && prefix % 64 == 0 && prefix + hidden <= front && out % 64 == 0 && 2 * out <= hidden;
    // Once the experts have been combined their rows can hold the update. Keep it past both
    // the sparse attention output and the final rows, which can be live with the update.
    const int64_t offset = std::max(att, hidden), history = g.gdp.history_floats(R);
    const int64_t records = (int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n());
    const bool overlay = split && offset % 64 == 0 && offset + hidden <= tail && (hidden - records) % 64 == 0 &&
                         std::max({history, out, hidden / 2}) + records <= hidden;
    w.xa = f(hidden), w.xr = pack ? nullptr : f(hidden);
    if (!share) w.xf = f(hidden);
    w.upd = overlay ? nullptr : f(hidden), w.routed = f(hidden);
    auto temp = [&](int64_t n, float* reuse_row) { return share && n <= hidden ? reuse_row : f(n); };
    if (!share) w.hn = f(hidden);
    w.proj = (float*) a(std::max(proj, planes));
    if (pack && w.proj) w.xr = w.proj + prefix;
    if (share) w.xf = w.xr;
    // The last read of xa is the decay projection. The convolution history dies before the scan writes go.
    if (split) w.conv = temp(history, w.xa);
    else w.conv = f(share ? std::max(history, tail) : std::max(conv, chunk ? att : 0));
    float* scratch = split && w.proj ? w.proj + front : w.conv;
    if (share) w.hn = scratch;
    if (overlay && scratch) w.upd = scratch + offset;
    // Keep the decay records past the BF16 input in the first half of xa, the history and the scan output.
    // The MXFP8 input in the second half is dead by the time the decay product writes its records.
    w.ab = overlay && w.xa ? w.xa + (hidden - records) : temp(records, w.upd);
    w.go = temp(out, w.xa);
    w.xln = share ? w.xr : f(hidden);
    w.iq = chunk ? w.go : f(idx), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = chunk ? (pack && w.xa ? w.xa + out : temp(out, w.xr)) : f(idx);
    w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = chunk ? scratch : f(att);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    const int64_t RW = batch ? R : std::min(R, kRows);   // a window's rows
    w.ffh = f((chunk && g.adapter_rank > 0 ? std::min(R, kAdaptedRows) : RW) * wide);
    w.xq = a(q8_bytes(RW, wide));
    w.xp = batch && R > kRows ? a(bk::native_mxfp8_packed_bytes((int) ((wide + 127) / 128 * 128), R)) : nullptr;
    // The router and latent projection finish before the expert rows arrive. If those rows
    // cover the update, combine into the spent router input instead.
    const int64_t logits = (int64_t) R * g.n_expert, latent = (int64_t) R * g.n_latent;
    const bool fit = share && logits + latent <= hidden && logits % 64 == 0;
    w.rlog = fit ? w.upd : f(logits), w.rw = f(P);
    w.lat = fit ? (w.upd ? w.upd + logits : nullptr) : f(latent);
    w.latn = overlay && fit ? w.xr : share ? w.lat : f(latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.exq = a(q8_bytes(R, g.n_latent));
    w.ex_ptr = (unsigned long long*) a((size_t) P * 8);
    w.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
    w.ex_ng = (int32_t*) a(4);
    w.ex_dst = (int32_t*) a((size_t) P * 4);
    w.ex_tok = (int32_t*) a((size_t) P * 4);
    {
        bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);
        w.ex_scr = a(bk::native_expert_scratch_bytes(L, RW * g.n_used));   // a window's
    }
    w.ex_rows = share ? scratch : f(pairs);
    // a window's passes are its rows; a prompt slice's as many rows as its scores' buffer holds (up to 1,024)
    w.score_cap = std::max<int64_t>((int64_t) std::min(R, kRows) * context, chunk ? scores : 0);
    w.pass = batch ? kRows : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    w.scores = temp(w.score_cap, w.upd);
    w.sel = (int32_t*) a((size_t) (batch ? R : w.pass) * g.top_k * 4);   // a batch window's rows' picks side by side
    w.attn_scr = a(attn_scratch_bytes(batch ? R : std::min(w.pass, kRows), g.n_head, g.top_k, context));   // windows only: a chunk's rows take sdsa_attend_rows
    w.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes(batch ? R : w.pass, g.top_k, context), 256));
    w.io = (int32_t*) a((size_t) (g.adapter_rank > 0 ? 3 : 2) * R * 4);
    if (g.adapter_rank > 0) {
        w.ad_z = f((int64_t) bk::adapter::scratch_floats(bk::adapter::kMaxDests, R, g.adapter_rank));
        w.ad_zr = f((int64_t) bk::adapter::scratch_floats(1, R, g.adapter_rank));
    }
}

KvFmt mtp_format(KvFmt kv) { return (kv == KvFmt::Nvfp4 || kv == KvFmt::Fp8K4V) ? KvFmt::Nvfp4 : KvFmt::Bf16; }

std::vector<uint64_t> sdsa_cell_sizes(const Geometry& g, KvFmt kv) {
    std::vector<uint64_t> per;
    for (int i = 0; i < g.sdsa_layers(); ++i) per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    return per;
}

std::vector<uint64_t> mtp_cell_sizes(const Geometry& g, KvFmt kv) {
    return {(uint64_t) kv_row_bytes(mtp_format(kv)), (uint64_t) kIdxRowBytes};
}

// A session's per-position cells, side by side in one range of its KV pool (core::PooledKv::add_cells): each sparse
// attention layer's key/value row and indexer key, then the MTP block's.
std::vector<uint64_t> cell_sizes(const Geometry& g, KvFmt kv, bool mtp) {
    std::vector<uint64_t> per = sdsa_cell_sizes(g, kv);
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(mtp_format(kv)), (uint64_t) kIdxRowBytes});
    return per;
}

// A session's own state, one fixed region of its KV pool (core::PooledKv::add_fixed), backed with its first position: the
// DeltaProduct states and records, its window's logits and final states, its picks, its drafter's own rows.
struct Own {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *h_last = nullptr, *tap = nullptr;
    int32_t* pick = nullptr;
};

template <class A>
void lay_own(Own& o, const Geometry& g, int rows, int tp_size, A&& a) {
    GdpShape gs = g.gdp;
    if (tp_size > 1) gs.heads /= tp_size;
    const int64_t E = g.n_embd, cc = gs.conv_cols(), ab = (int64_t) gs.heads * (1 + gs.n);
    const int ng = g.gdp_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) gs.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (gs.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * rows * cc), o.rec_conv = f((int64_t) ng * rows * cc), o.rec_ab = f((int64_t) ng * rows * ab);
    o.logits = f((int64_t) rows * g.n_vocab);
    o.h_last = f((rows + 1) * E);   // the previous state followed by the window, contiguous for MTP history
    o.tap = o.h_last ? (o.h_last + E) : nullptr;
    o.pick = (int32_t*) a(4 * 2 * rows);
}

// A bump allocator over a region (null: counting only), 256-byte aligned pieces.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

// The MTP chain's scratch (one row), shared by the sessions.
// Without `need_logits` no head logits or their log probabilities' scratch, without `need_screen` no head screen scratch.
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a, bool need_screen = true, bool need_logits = true) {
    lay_work(d.w, g, 1, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E);
    d.logits = need_logits ? f(g.n_vocab) : nullptr;
    d.lp_scr = need_logits ? f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab)) : nullptr;
    d.screen = need_screen ? a(bk::mx_screen_scratch_bytes(g.n_vocab)) : nullptr;
}
// ... and each session's own: its chain's positions and tokens, its picks' log probabilities.
template <class A>
void lay_draft_own(Drafts& d, A&& a) {
    d.lp = (float*) a((size_t) kMaxDrafts * bk::kLogprobStride * 4);
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}
// The bytes of a session's fixed region.
uint64_t fixed_bytes(const Geometry& g, bool mtp, int rows, int tp_size = 1) {
    Bump b;
    Own o;
    lay_own(o, g, rows, tp_size, b);
    if (mtp) {
        Drafts d;
        lay_draft_own(d, b);
    }
    return b.at;
}

size_t lp_floats(const Geometry& g, int rows) {
    return bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride;
}

}  // namespace

uint64_t prompt_work_bytes(const Geometry& g, int R, int64_t context, bool share) {
    Work w;
    uint64_t sum = 0;
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
        return nullptr;
    }, false, share);
    return sum;
}

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, PromptBuffers& bufs, bool reuse) {
    bool ok = true;
    lay_work(w, g, R, context, [&](size_t b) { return bufs.take(b, ok); }, false, reuse);
    // PromptPath::alloc_all distinguishes a recoverable allocation failure from other CUDA errors.
    return ok;
}

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes, int64_t scores) {
    bool ok = true;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        if (!bufs) {
            sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
            return mark;
        }
        return core::device_take(*bufs, b, ok);
    }, false, false, scores);
    if (bytes) *bytes = sum;
    return ok;
}

uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    uint64_t sum = 0;
    for (const uint64_t b : cell_sizes(g, kv, mtp)) sum += (b + 15) / 16 * 16;
    return sum;
}

uint64_t sdsa_cell_bytes(const Geometry& g, KvFmt kv) {
    uint64_t sum = 0;
    for (const uint64_t b : sdsa_cell_sizes(g, kv)) sum += (b + 15) / 16 * 16;
    return sum;
}

uint64_t mtp_cell_bytes(const Geometry& g, KvFmt kv) {
    uint64_t sum = 0;
    for (const uint64_t b : mtp_cell_sizes(g, kv)) sum += (b + 15) / 16 * 16;
    return sum;
}

uint64_t slot_bytes(const Geometry& g, bool mtp, int rows, int tp_size) {
    return fixed_bytes(g, mtp, rows, tp_size) + (64ull << 20);   // and its windows' graphs
}

// The batched drafter's rows (BatchScratch::dr), `rows` at most.
template <class A>
void lay_batch_drafts(BatchScratch& b, const Geometry& g, int rows, A&& a) {
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    b.dr.io = (int32_t*) a((size_t) (2 * kMaxDrafts + 1) * rows * 4);
    b.dr.hin = f(rows * E), b.dr.cat = f(rows * 2 * E), b.dr.x = f(rows * E), b.dr.res = f(rows * E);
    b.dr.lp = f((int64_t) kMaxDrafts * rows * bk::kLogprobStride);
    b.dr.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(rows, g.n_vocab));
}

// The batch's row tables: each sparse attention layer's (and the MTP block's) cache of every row.
template <class A>
void lay_row_kv(BatchScratch& b, const Geometry& g, A&& a) {
    b.row_kv = (const uint8_t**) a((size_t) 2 * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*));   // and row_ik after it
    b.row_ik = b.row_kv + (size_t) (g.sdsa_layers() + 1) * kBatchCap;
    b.gseg = (GdpSeg*) a((size_t) bk::kWindowSegsMax * sizeof(GdpSeg));
    b.draw_ids = (uint64_t*) a((size_t) 2 * kBatchCap * sizeof(uint64_t));
    b.picks = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
}

uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp, bool need_draft_screen,
                     bool need_draft_logits) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, true);   // a session window's
    Drafts d;
    lay_drafts(d, g, context, count, need_draft_screen, need_draft_logits);
    if (need_lp) count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        BatchScratch b;
        lay_batch_drafts(b, g, rows, count);
        lay_row_kv(b, g, count);
    }
    return sum + PromptPath::bytes(g, context) + (rows > 0 ? 256ull << 20 : 0);   // and the batch windows' graphs
}

bool tp_work_alloc(TpWork& tw, const Geometry& g, int tp_size, int R, bool chunk, std::vector<void*>& bufs,
                   bool tp_sdsa_sharded, bool tp_mtp_sharded) {
    tw = TpWork{};
    tw.R = R;
    GdpShape gs = g.gdp;
    gs.heads /= tp_size;
    const int64_t E = g.n_embd;
    const int64_t cc = gs.conv_cols(), oc = gs.out_cols();
    const int64_t qd = (int64_t) g.n_head * g.head_dim;
    const int64_t qh = qd / tp_size;
    const int64_t kv_rows = 2 * g.head_dim;
    const int64_t idx_full = (int64_t) g.idx_heads * g.idx_dim;
    const int64_t iqh = idx_full / tp_size;
    const int64_t kwr = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    const int64_t ff_shard = g.n_ff / tp_size;
    const int64_t wide_ff = std::max<int64_t>(ff_shard, 4096 / tp_size);
    const int64_t wide_q8 = std::max<int64_t>({E, wide_ff, oc, tp_sdsa_sharded ? qh : (int64_t) 0,
                                               tp_mtp_sharded ? 2 * E : (int64_t) 0});
    const int64_t proj_cols = std::max<int64_t>({cc + oc, tp_sdsa_sharded ? (qh + kv_rows) : (int64_t) 0,
                                                 tp_mtp_sharded ? 2 * E : (int64_t) 0});
    bool ok = true;
    auto f = [&](int64_t n) { return (float*) core::device_take(bufs, (size_t) std::max<int64_t>(n, 4) * 4, ok); };
    tw.streams = f((int64_t) R * kStreams * E);
    tw.xa = f((int64_t) R * E);
    tw.xf = chunk ? tw.xa : f((int64_t) R * E);
    tw.upd = f((int64_t) R * E);
    tw.hn = chunk ? tw.xa : f((int64_t) R * E);
    tw.proj = f((int64_t) R * proj_cols);
    tw.conv = f((int64_t) R * std::max<int64_t>(cc, tp_sdsa_sharded ? qd : (int64_t) 0));
    tw.ab = f((int64_t) R * gs.heads * (1 + gs.n + (chunk ? gs.rec_n() : 0)));
    tw.go = f((int64_t) R * oc);
    tw.gn = f((int64_t) R * oc);
    tw.ffh = chunk ? nullptr : f((int64_t) R * wide_ff);
    tw.latn = chunk ? nullptr : f((int64_t) R * (g.n_latent / tp_size));
    if (tp_sdsa_sharded) {
        tw.q_full = tw.conv;
        tw.kw = f((int64_t) R * kwr);
        tw.iq = f((int64_t) R * iqh);
        tw.iq_full = f((int64_t) R * idx_full);
        tw.qf = f((int64_t) R * idx_full);
        tw.qw = f((int64_t) R * kIdxMaxHeads);
        tw.att = chunk ? f((int64_t) R * qh) : nullptr;
    }
    tw.xq = chunk ? nullptr : core::device_take(bufs, q8_bytes(R, wide_q8), ok);
    tw.io = (int32_t*) core::device_take(bufs, (size_t) 2 * R * 4, ok);
    return ok;
}

void tp_work_free(TpWork& tw) {
    for (void* p : tw.bufs) cudaFree(p);
    tw.bufs.clear();
    tw = TpWork{};
}

uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, true);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        if (mtp) {
            BatchScratch b;
            lay_batch_drafts(b, g, rows, count);
        }
        BatchScratch b;
        lay_row_kv(b, g, count);
    }
    return sum;
}

BatchScratch::~BatchScratch() {
    for (cudaEvent_t& e : stage_ev)
        if (e) cudaEventDestroy(e);
    shared.graphs.clear();
    for (int r = 1; r < tp_size; ++r) {
        cudaSetDevice(tp_dev[r]);
        tp_work_free(tp_solo[r]);
        tp_work_free(tp_batch[r]);
        if (tp_gseg[r]) cudaFree(tp_gseg[r]);
        if (tp_logits[r]) cudaFree(tp_logits[r]);
        if (row_dwm[r]) cudaFree(row_dwm[r]);
        if (row_verdict[r]) cudaFree(row_verdict[r]);
        if (verdict_gn[r]) cudaFree(verdict_gn[r]);
        if (verdict_tmp[r]) cudaFree(verdict_tmp[r]);
        if (tp_gseg_h[r]) cudaFreeHost(tp_gseg_h[r]);
        if (tp_row_kv_h[r]) cudaFreeHost(tp_row_kv_h[r]);
        for (void* p : tp_sdsa[r].bufs) cudaFree(p);
        tp_sdsa[r].bufs.clear();
        tp_sdsa[r] = TpSdsaWork{};
        for (void* p : tp_dr[r].bufs) cudaFree(p);
        tp_dr[r].bufs.clear();
        tp_dr[r] = TpDraftBufs{};
        tp_gseg[r] = nullptr;
        tp_logits[r] = nullptr;
        row_dwm[r] = nullptr;
        row_verdict[r] = nullptr;
        verdict_gn[r] = nullptr;
        verdict_tmp[r] = nullptr;
        tp_gseg_h[r] = nullptr;
        tp_row_kv_h[r] = nullptr;
    }
    if (tp_size > 1) cudaSetDevice(tp_dev[0]);
    if (tp_row_kv_h[0]) {
        cudaFreeHost(tp_row_kv_h[0]);
        tp_row_kv_h[0] = nullptr;
    }
    for (void* p : tp_sdsa[0].bufs) cudaFree(p);
    tp_sdsa[0].bufs.clear();
    tp_sdsa[0] = TpSdsaWork{};
    if (tp_merged_cand) {
        cudaFree(tp_merged_cand);
        tp_merged_cand = nullptr;
    }
    for (int r = 1; r < tp_size; ++r) {
        if (tp_cand_stage0[r]) cudaFree(tp_cand_stage0[r]);
        if (tp_cand_cnt_stage0[r]) cudaFree(tp_cand_cnt_stage0[r]);
        tp_cand_stage0[r] = nullptr;
        tp_cand_cnt_stage0[r] = nullptr;
    }
    if (tp_logits[0]) {
        cudaFree(tp_logits[0]);
        tp_logits[0] = nullptr;
    }
    for (void* p : bufs) cudaFree(p);
    if (io_h) cudaFreeHost(io_h);
    if (dr.io_h) cudaFreeHost(dr.io_h);
    if (row_kv_h) cudaFreeHost(row_kv_h);
    if (gseg_h) cudaFreeHost(gseg_h);
    if (picks_h) cudaFreeHost(picks_h);
    if (row_dwm[0]) cudaFree(row_dwm[0]);
    if (row_dwm_h) cudaFreeHost(row_dwm_h);
    if (row_verdict[0]) cudaFree(row_verdict[0]);
    if (row_verdict_h) cudaFreeHost(row_verdict_h);
    if (verdict_r37) cudaFree(verdict_r37);
    if (verdict_r38) cudaFree(verdict_r38);
    if (verdict_gn[0]) cudaFree(verdict_gn[0]);
    if (verdict_tmp[0]) cudaFree(verdict_tmp[0]);
    if (verdict_logits) cudaFree(verdict_logits);
    if (verdict_logits_h) cudaFreeHost(verdict_logits_h);
    if (verdict_picks) cudaFree(verdict_picks);
    if (verdict_picks_h) cudaFreeHost(verdict_picks_h);
    if (tp_greedy_picks) cudaFree(tp_greedy_picks);
    if (tp_greedy_picks_h) cudaFreeHost(tp_greedy_picks_h);
}

bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp,
                std::string& err, bool need_lp, bool need_draft_screen, bool need_draft_logits,
                int tp_size, const int* tp_devs, bool tp_head_sharded, bool tp_sdsa_sharded,
                bool tp_mtp_sharded) {
    b.shared.set_slots(slots);
    b.tp_size = tp_size;
    b.tp_sdsa_sharded = tp_sdsa_sharded;
    b.tp_mtp_sharded = tp_mtp_sharded;
    if (tp_devs)
        for (int r = 0; r < tp_size; ++r) b.tp_dev[r] = tp_devs[r];
    bool ok = true;
    const auto a = [&](size_t n) { return core::device_take(b.bufs, n, ok); };
    lay_work(b.solo, g, verify_rows, context, a, true);
    if (mtp) lay_drafts(b.draft, g, context, a, need_draft_screen, need_draft_logits);
    if (need_lp) b.lp = (float*) a(lp_floats(g, verify_rows) * 4);
    if (ok && rows > 0) {
        lay_work(b.w, g, rows, context, a, true);
        b.logits = (float*) a((size_t) rows * g.n_vocab * 4);
        if (mtp) lay_batch_drafts(b, g, rows, a);
        lay_row_kv(b, g, a);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' shared scratch";
        return false;
    }
    if (tp_size > 1) {
        const int prev = b.tp_dev[0];
        const int lrows = std::max(kRows, rows);
        const size_t lbytes = (size_t) lrows * (size_t) (g.n_vocab / tp_size) * sizeof(float);
        if (tp_head_sharded && cudaMalloc(&b.tp_logits[0], lbytes) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for TP rank 0 logit shard";
            return false;
        }
        for (int r = 1; r < tp_size; ++r) {
            cudaSetDevice(b.tp_dev[r]);
            bool rok = tp_work_alloc(b.tp_solo[r], g, tp_size, kRows, false, b.tp_solo[r].bufs, tp_sdsa_sharded, tp_mtp_sharded);
            if (rok && rows > 0) {
                rok = tp_work_alloc(b.tp_batch[r], g, tp_size, rows, false, b.tp_batch[r].bufs, tp_sdsa_sharded, tp_mtp_sharded);
                rok = rok && cudaMalloc(&b.tp_gseg[r], (size_t) bk::kWindowSegsMax * sizeof(GdpSeg)) == cudaSuccess;
                rok = rok && cudaHostAlloc((void**) &b.tp_gseg_h[r], (size_t) kStage * bk::kWindowSegsMax * sizeof(GdpSeg),
                                           cudaHostAllocPortable) == cudaSuccess;
            }
            if (rok && tp_head_sharded) rok = cudaMalloc(&b.tp_logits[r], lbytes) == cudaSuccess;
            if (rok && tp_mtp_sharded) {
                const int64_t S = std::max(kRows, rows);
                const int64_t E = g.n_embd;
                auto da = [&](size_t bytes) { return core::device_take(b.tp_dr[r].bufs, std::max<size_t>(bytes, 16), rok); };
                b.tp_dr[r].io = (int32_t*) da((size_t) (2 * kMaxDrafts + 1) * (size_t) S * 4);
                b.tp_dr[r].hin = (float*) da((size_t) S * (size_t) E * 4);
                b.tp_dr[r].cat = (float*) da((size_t) S * (size_t) (2 * E) * 4);
                b.tp_dr[r].x = (float*) da((size_t) S * (size_t) E * 4);
                b.tp_dr[r].res = (float*) da((size_t) S * (size_t) E * 4);
            }
            if (!rok) {
                cudaGetLastError();
                cudaSetDevice(prev);
                err = "out of device memory for TP peer scratch on GPU " + std::to_string(b.tp_dev[r]);
                return false;
            }
        }
        cudaSetDevice(prev);
        if (tp_sdsa_sharded) {
            const int64_t local_ctx = (context + tp_size - 1) / tp_size;
            const int64_t score_cap = std::max<int64_t>(8ll << 20, 32ll * local_ctx);
            const size_t tile = (size_t) TpAllReduce::kLseTileRows;
            const size_t tk = (size_t) g.top_k;
            const int Ls_alloc = g.sdsa_layers() + (tp_mtp_sharded ? 1 : 0);
            const size_t rk_bytes = (size_t) Ls_alloc * (size_t) kTpRowTableCap * sizeof(void*);
            for (int r = 0; r < tp_size; ++r) {
                cudaSetDevice(b.tp_dev[r]);
                TpSdsaWork& sw = b.tp_sdsa[r];
                sw.score_cap = score_cap;
                bool rok = true;
                auto a = [&](size_t bytes) { return core::device_take(sw.bufs, std::max<size_t>(bytes, 16), rok); };
                sw.scores = (float*) a((size_t) score_cap * sizeof(float));
                sw.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes((int) tile, g.top_k, local_ctx), 256));
                sw.cand = (uint64_t*) a(tile * tk * sizeof(uint64_t));
                sw.cand_cnt = (int32_t*) a(tile * sizeof(int32_t));
                sw.dist_hist = (uint16_t*) a(tile * 256 * sizeof(uint16_t));
                sw.dist_state = (DistTopkState*) a(tile * sizeof(DistTopkState));
                sw.sel = (int32_t*) a(tile * tk * sizeof(int32_t));
                sw.sel_cnt = (int32_t*) a(tile * sizeof(int32_t));
                sw.attn_scr = a(split_attn_scratch_bytes((int) tile, g.n_head, g.top_k, local_ctx));
                sw.part_o = (float*) a(tile * (size_t) g.n_head * (size_t) g.head_dim * sizeof(float));
                sw.part_ml = (SdsaPart*) a(tile * (size_t) g.n_head * sizeof(SdsaPart));
                if (rows > 0) {
                    sw.row_kv = (const uint8_t**) a(2 * rk_bytes);
                    sw.row_ik = sw.row_kv + (size_t) Ls_alloc * (size_t) kTpRowTableCap;
                    rok = rok && cudaHostAlloc((void**) &b.tp_row_kv_h[r], (size_t) kStage * 2 * rk_bytes,
                                               cudaHostAllocPortable) == cudaSuccess;
                }
                if (r == 0 && rok) {
                    rok = cudaMalloc(&b.tp_merged_cand, tile * (size_t) tp_size * tk * sizeof(uint64_t)) == cudaSuccess;
                    for (int p = 1; p < tp_size && rok; ++p) {
                        rok = cudaMalloc(&b.tp_cand_stage0[p], tile * tk * sizeof(uint64_t)) == cudaSuccess &&
                              cudaMalloc(&b.tp_cand_cnt_stage0[p], tile * sizeof(int32_t)) == cudaSuccess;
                    }
                }
                if (!rok) {
                    cudaGetLastError();
                    cudaSetDevice(prev);
                    err = "out of device memory for TP Split-KV scratch on GPU " + std::to_string(b.tp_dev[r]);
                    return false;
                }
            }
            cudaSetDevice(prev);
        }
    }
    {
        const size_t v_cap = (size_t) std::max(kBatchCap, verify_rows);
        const size_t v_lg_b = v_cap * (size_t) kVerdictLetters * sizeof(float);
        const size_t v_pk_b = v_cap * sizeof(int32_t);
        if (cudaMalloc(&b.verdict_logits, v_lg_b) != cudaSuccess ||
            cudaMalloc(&b.verdict_picks, v_pk_b) != cudaSuccess ||
            cudaHostAlloc((void**) &b.verdict_logits_h, v_lg_b, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &b.verdict_picks_h, v_pk_b, cudaHostAllocPortable) != cudaSuccess ||
            cudaMalloc(&b.tp_greedy_picks, v_pk_b) != cudaSuccess ||
            cudaHostAlloc((void**) &b.tp_greedy_picks_h, v_pk_b, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate compact Verdict-Nano / TP greedy scoring buffers";
            return false;
        }
    }
    // Solo Verdict forwards use the same LoRA scratch as batched decode, even without batch staging.
    if (cudaMalloc(&b.row_dwm[0], (size_t) kTpRowTableCap) != cudaSuccess ||
        cudaHostAlloc((void**) &b.row_dwm_h, (size_t) kStage * kTpRowTableCap, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot allocate the batch DWM row mask";
        return false;
    }
    const size_t v_r_bytes = (size_t) std::max(kBatchCap, verify_rows) * 3 * (size_t) g.n_embd * sizeof(float);
    const size_t v_gn_bytes = (size_t) std::max(kBatchCap, verify_rows) * (size_t) (g.gdp.out_cols() / tp_size) * sizeof(float);
    const size_t v_tmp_bytes = (size_t) std::max(kBatchCap, verify_rows) * 64u * sizeof(float);
    if (cudaMalloc(&b.row_verdict[0], (size_t) kTpRowTableCap) != cudaSuccess ||
        cudaHostAlloc((void**) &b.row_verdict_h, (size_t) kStage * kTpRowTableCap, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc(&b.verdict_r37, v_r_bytes) != cudaSuccess ||
        cudaMalloc(&b.verdict_r38, v_r_bytes) != cudaSuccess ||
        cudaMalloc(&b.verdict_gn[0], v_gn_bytes) != cudaSuccess ||
        cudaMalloc(&b.verdict_tmp[0], v_tmp_bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot allocate the Verdict-Nano scratch";
        return false;
    }
    if (tp_size > 1) {
        const int prev = b.tp_dev[0];
        for (int r = 1; r < tp_size; ++r) {
            cudaSetDevice(b.tp_dev[r]);
            if (cudaMalloc(&b.row_dwm[r], (size_t) kTpRowTableCap) != cudaSuccess ||
                cudaMalloc(&b.row_verdict[r], (size_t) kTpRowTableCap) != cudaSuccess ||
                cudaMalloc(&b.verdict_gn[r], v_gn_bytes) != cudaSuccess ||
                cudaMalloc(&b.verdict_tmp[r], v_tmp_bytes) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(prev);
                err = "cannot allocate the batch DWM/Verdict scratch on GPU " + std::to_string(b.tp_dev[r]);
                return false;
            }
        }
        cudaSetDevice(prev);
    }
    if (rows <= 0) return true;
    for (cudaEvent_t& e : b.stage_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (cudaHostAlloc((void**) &b.io_h, (size_t) kStage * 3 * rows * 4, cudaHostAllocPortable) != cudaSuccess) {
        b.io_h = nullptr;
        err = "cannot pin the batch window's staging";
        return false;
    }
    if (cudaHostAlloc((void**) &b.gseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(GdpSeg), cudaHostAllocDefault) != cudaSuccess) {
        b.gseg_h = nullptr;
        err = "cannot pin the batch's segment tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.row_kv_h, (size_t) kStage * 2 * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*), cudaHostAllocDefault) !=
        cudaSuccess) {
        b.row_kv_h = nullptr;
        err = "cannot pin the batch's row tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.picks_h, (size_t) kBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        b.picks_h = nullptr;
        err = "cannot pin the batch's picks";
        return false;
    }
    if (mtp && cudaHostAlloc((void**) &b.dr.io_h, (size_t) (2 * kMaxDrafts + 1) * rows * 4, cudaHostAllocPortable) != cudaSuccess) {
        b.dr.io_h = nullptr;
        err = "cannot pin the batched drafter's staging";
        return false;
    }
    return true;
}

PrefillLane::~PrefillLane() { destroy(); }

void PrefillLane::destroy() {
    if (tp_size > 0) {
        if (st[0]) cudaStreamSynchronize(st[0]);
        for (int r = 1; r < tp_size; ++r) {
            if (st[r]) {
                cudaSetDevice(tp_dev[r]);
                cudaStreamSynchronize(st[r]);
            }
        }
        cudaSetDevice(tp_dev[0]);
    }
    prompt.reset();
    tp_ar.reset();
    for (int r = 1; r < tp_size; ++r) {
        cudaSetDevice(tp_dev[r]);
        if (pre_ev[r]) {
            cudaEventDestroy(pre_ev[r]);
            pre_ev[r] = nullptr;
        }
        if (done_ev[r]) {
            cudaEventDestroy(done_ev[r]);
            done_ev[r] = nullptr;
        }
        if (st[r]) {
            cudaStreamDestroy(st[r]);
            st[r] = nullptr;
        }
        if (row_dwm[r]) {
            cudaFree(row_dwm[r]);
            row_dwm[r] = nullptr;
        }
        if (tp_row_kv_h[r]) {
            cudaFreeHost(tp_row_kv_h[r]);
            tp_row_kv_h[r] = nullptr;
        }
        for (void* p : tp_sdsa[r].bufs) cudaFree(p);
        tp_sdsa[r].bufs.clear();
        tp_sdsa[r] = TpSdsaWork{};
    }
    if (tp_size > 0) cudaSetDevice(tp_dev[0]);
    if (tp_row_kv_h[0]) {
        cudaFreeHost(tp_row_kv_h[0]);
        tp_row_kv_h[0] = nullptr;
    }
    for (void* p : tp_sdsa[0].bufs) cudaFree(p);
    tp_sdsa[0].bufs.clear();
    tp_sdsa[0] = TpSdsaWork{};
    if (tp_merged_cand) {
        cudaFree(tp_merged_cand);
        tp_merged_cand = nullptr;
    }
    for (int r = 1; r < tp_size; ++r) {
        if (tp_cand_stage0[r]) {
            cudaFree(tp_cand_stage0[r]);
            tp_cand_stage0[r] = nullptr;
        }
        if (tp_cand_cnt_stage0[r]) {
            cudaFree(tp_cand_cnt_stage0[r]);
            tp_cand_cnt_stage0[r] = nullptr;
        }
    }
    if (row_dwm[0]) {
        cudaFree(row_dwm[0]);
        row_dwm[0] = nullptr;
    }
    if (row_dwm_h) {
        cudaFreeHost(row_dwm_h);
        row_dwm_h = nullptr;
    }
    if (fork_ev) {
        cudaEventDestroy(fork_ev);
        fork_ev = nullptr;
    }
    if (join_ev) {
        cudaEventDestroy(join_ev);
        join_ev = nullptr;
    }
    if (side) {
        cudaStreamDestroy(side);
        side = nullptr;
    }
    if (st[0]) {
        if (pre_ev[0]) {
            cudaEventDestroy(pre_ev[0]);
            pre_ev[0] = nullptr;
        }
        if (done_ev[0]) {
            cudaEventDestroy(done_ev[0]);
            done_ev[0] = nullptr;
        }
        cudaStreamDestroy(st[0]);
        st[0] = nullptr;
    } else {
        if (pre_ev[0]) {
            cudaEventDestroy(pre_ev[0]);
            pre_ev[0] = nullptr;
        }
        if (done_ev[0]) {
            cudaEventDestroy(done_ev[0]);
            done_ev[0] = nullptr;
        }
    }
    ready = false;
    tp_size = 0;
}

bool PrefillLane::init(Mistral5Model& m, int idx, int max_chunk, std::string& err) {
    destroy();
    lane_idx = idx;
    tp_size = m.tp_size();
    for (int r = 0; r < tp_size; ++r) tp_dev[r] = m.tp_dev(r);
    const Geometry& g = m.geo();
    const int64_t context = m.context();
    const int prev = tp_dev[0];
    cudaSetDevice(prev);

    int prio_least = 0, prio_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
    if (cudaStreamCreateWithFlags(&st[0], cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, prio_greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create prefill lane streams/events on GPU " + std::to_string(prev);
        destroy();
        return false;
    }
    static const bool ep_tp_low_prio = []() {
        const char* e = std::getenv("MISTRAL5_EP_TP_LOW_PRIO");
        return e && std::strcmp(e, "1") == 0;
    }();
    for (int r = 1; r < tp_size; ++r) {
        cudaSetDevice(tp_dev[r]);
        cudaError_t ce = cudaSuccess;
        if (ep_tp_low_prio) {
            int p_lo = 0, p_hi = 0;
            cudaDeviceGetStreamPriorityRange(&p_lo, &p_hi);
            const int mid_prio = (p_lo + p_hi) / 2;
            ce = cudaStreamCreateWithPriority(&st[r], cudaStreamNonBlocking, mid_prio);
        } else {
            ce = cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking);
        }
        if (ce != cudaSuccess) {
            cudaSetDevice(prev);
            err = "cannot create prefill lane TP stream on GPU " + std::to_string(tp_dev[r]);
            destroy();
            return false;
        }
    }
    for (int r = 0; r < tp_size; ++r) {
        cudaSetDevice(tp_dev[r]);
        if (cudaEventCreateWithFlags(&pre_ev[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done_ev[r], cudaEventDisableTiming) != cudaSuccess) {
            cudaSetDevice(prev);
            err = "cannot create prefill lane sync events on GPU " + std::to_string(tp_dev[r]);
            destroy();
            return false;
        }
    }
    cudaSetDevice(prev);

    tp_ar = std::make_unique<TpAllReduce>();
    if (!tp_ar->init(tp_dev, tp_size, err)) {
        cudaSetDevice(prev);
        destroy();
        return false;
    }

    const int64_t local_ctx = (context + tp_size - 1) / tp_size;
    const int64_t score_cap = std::max<int64_t>(8ll << 20, 32ll * local_ctx);
    const size_t tile = (size_t) TpAllReduce::kLseTileRows;
    const size_t tk = (size_t) g.top_k;
    const size_t rk_bytes = (size_t) g.sdsa_layers() * (size_t) kTpRowTableCap * sizeof(void*);
    for (int r = 0; r < tp_size; ++r) {
        cudaSetDevice(tp_dev[r]);
        TpSdsaWork& sw = tp_sdsa[r];
        sw.score_cap = score_cap;
        bool rok = true;
        auto a = [&](size_t bytes) { return core::device_take(sw.bufs, std::max<size_t>(bytes, 16), rok); };
        sw.scores = (float*) a((size_t) score_cap * sizeof(float));
        sw.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes((int) tile, g.top_k, local_ctx), 256));
        sw.cand = (uint64_t*) a(tile * tk * sizeof(uint64_t));
        sw.cand_cnt = (int32_t*) a(tile * sizeof(int32_t));
        sw.dist_hist = (uint16_t*) a(tile * 256 * sizeof(uint16_t));
        sw.dist_state = (DistTopkState*) a(tile * sizeof(DistTopkState));
        sw.sel = (int32_t*) a(tile * tk * sizeof(int32_t));
        sw.sel_cnt = (int32_t*) a(tile * sizeof(int32_t));
        sw.attn_scr = a(split_attn_scratch_bytes((int) tile, g.n_head, g.top_k, local_ctx));
        sw.part_o = (float*) a(tile * (size_t) g.n_head * (size_t) g.head_dim * sizeof(float));
        sw.part_ml = (SdsaPart*) a(tile * (size_t) g.n_head * sizeof(SdsaPart));
        sw.row_kv = (const uint8_t**) a(2 * rk_bytes);
        sw.row_ik = sw.row_kv + (size_t) g.sdsa_layers() * (size_t) kTpRowTableCap;
        rok = rok && cudaHostAlloc((void**) &tp_row_kv_h[r], 2 * rk_bytes, cudaHostAllocPortable) == cudaSuccess;
        if (r == 0 && rok) {
            rok = cudaMalloc(&tp_merged_cand, tile * (size_t) tp_size * tk * sizeof(uint64_t)) == cudaSuccess;
            for (int p = 1; p < tp_size && rok; ++p) {
                rok = cudaMalloc(&tp_cand_stage0[p], tile * tk * sizeof(uint64_t)) == cudaSuccess &&
                      cudaMalloc(&tp_cand_cnt_stage0[p], tile * sizeof(int32_t)) == cudaSuccess;
            }
        }
        if (rok) rok = cudaMalloc(&row_dwm[r], (size_t) kTpRowTableCap) == cudaSuccess;
        if (r == 0 && rok) rok = cudaHostAlloc((void**) &row_dwm_h, (size_t) kTpRowTableCap, cudaHostAllocPortable) == cudaSuccess;
        if (!rok) {
            cudaGetLastError();
            cudaSetDevice(prev);
            err = "out of device memory for prefill lane " + std::to_string(idx) + " Split-KV scratch on GPU " +
                  std::to_string(tp_dev[r]);
            destroy();
            return false;
        }
    }
    cudaSetDevice(prev);

    prompt = std::make_unique<PromptPath>(m, max_chunk, /*extra_lane=*/true, st);
    if (!prompt->init(err)) {
        cudaSetDevice(prev);
        destroy();
        return false;
    }
    ready = true;
    basalt::log::info("basalt mistral5", "parallel prefill lane %d ready (max_chunk=%d)", idx, max_chunk);
    return true;
}

// The sessions' one stream, the prompt path and the batch window's scratch.
bool Mistral5Model::shared_init(std::string& err) {
    if (tp2_) return shared_init_tp2(err);
    int prio_least = 0, prio_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
    // On one card let the mixer's short kernels run between waves of the routed products.
    // A peer tier keeps the side stream at high priority for its handoffs.
    const bool peer = experts_->peer();
    if (tp_size_ > 1) {
        // The independent peer chain waits for sends from the window. Capturing that
        // window can invalidate the capture and strand the peer before any send runs.
        const char* solo = std::getenv("MISTRAL5_TP_GRAPH");
        const char* batch = std::getenv("MISTRAL5_TP_BATCH_GRAPH");
        tp_solo_graph_ = solo && std::atoi(solo);
        tp_batch_graph_ = batch && std::atoi(batch);
        if (peer && (tp_solo_graph_ || tp_batch_graph_)) {
            basalt::log::warn("basalt mistral5", "TP decode graphs unavailable with peer experts, using eager decode");
            tp_solo_graph_ = tp_batch_graph_ = false;
        }
    }
    // Let short decode kernels run between waves of the extra prompt lane.
    const bool mixed = tp_sdsa_sharded_ && slots_ > 1 && prefill_streams_config() > 1;
    if (cudaStreamCreateWithPriority(&stream_[0], cudaStreamNonBlocking, peer && !mixed ? 0 : prio_greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&side_[0], cudaStreamNonBlocking, peer ? prio_greatest : 0) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (cudaEventCreateWithFlags(&fork_ev_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join_ev_[0], cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create an event";
        return false;
    }
    static const bool ep_tp_low_prio = []() {
        const char* e = std::getenv("MISTRAL5_EP_TP_LOW_PRIO");
        return e && std::strcmp(e, "1") == 0;
    }();
    for (int r = 1; r < tp_size_; ++r) {
        cudaSetDevice(tp_dev_[r]);
        cudaError_t ce = cudaSuccess;
        if (ep_tp_low_prio) {
            int p_lo = 0, p_hi = 0;
            cudaDeviceGetStreamPriorityRange(&p_lo, &p_hi);
            const int mid_prio = (p_lo + p_hi) / 2;
            ce = cudaStreamCreateWithPriority(&tp_streams_[r], cudaStreamNonBlocking, mid_prio);
        } else {
            ce = cudaStreamCreateWithPriority(&tp_streams_[r], cudaStreamNonBlocking, mixed ? prio_greatest : 0);
        }
        if (ce != cudaSuccess) {
            cudaSetDevice(device_);
            err = "cannot create TP stream on GPU " + std::to_string(tp_dev_[r]);
            return false;
        }
    }
    if (tp_size_ > 1) cudaSetDevice(device_);
    prompt_ = std::make_unique<PromptPath>(*this);
    if (!prompt_->init(err)) return false;
    batch_[0] = std::make_unique<BatchScratch>();
    return batch_init(*batch_[0], geo(), batch_rows_, verify_rows_, ctx_, slots_, mtp_, err, true, true, true, tp_size_,
                      tp_dev_, tp_head_sharded_, tp_sdsa_sharded_, tp_mtp_sharded_);
}

Session::~Session() {
    if (m_.tp2()) {
        destroy_tp2();
        return;
    }
    if (stream_) cudaStreamSynchronize(stream_);
    for (int r = 1; r < m_.tp_size(); ++r) {
        cudaSetDevice(m_.tp_dev(r));
        cudaStreamSynchronize(m_.tp_stream(r));
        for (void* p : tp_bufs_[r]) cudaFree(p);
        tp_bufs_[r].clear();
    }
    if (m_.tp_size() > 1) cudaSetDevice(m_.device());
    if (backed_ > 0) {
        if (m_.tp_sdsa_sharded()) {
            for (int r = 0; r < m_.tp_size(); ++r) {
                cudaSetDevice(m_.tp_dev(r));
                tp_sdsa_pk_[r].trim(0, m_.tp_kv_pool(r));
            }
            cudaSetDevice(m_.device());
        }
        pk_.trim(0, m_.kv_pool());
    }
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

bool Session::init(std::string& err) {
    if (m_.tp2()) return init_tp2(err);
    stream_ = m_.stream();   // every session's: a slot's work never runs beside another's on the shared buffers
    side_ = m_.side(), fork_ev_ = m_.fork_ev(), join_ev_ = m_.join_ev();
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    w_ = m_.batch().solo;
    // the cells: every cache's of a position side by side in one range of the pool, backed as the conversation grows
    const bool mtp = m_.mtp() != nullptr;
    if (m_.tp_sdsa_sharded()) {
        const int N = m_.tp_size();
        const int64_t lctx = m_.tp_local_ctx();
        const bool mtp_sh = mtp && m_.tp_mtp_sharded();
        std::vector<uint64_t> ss = sdsa_cell_sizes(g_, m_.kv_fmt());
        if (mtp_sh) {
            const std::vector<uint64_t> ms = mtp_cell_sizes(g_, m_.kv_fmt());
            ss.insert(ss.end(), ms.begin(), ms.end());
        }
        const size_t n_sdsa = (size_t) g_.sdsa_layers();
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            std::vector<void*> rat;
            const int64_t rcs = tp_sdsa_pk_[r].add_cells(ss, lctx, rat, err);
            if (rcs == 0) {
                cudaSetDevice(m_.device());
                return false;
            }
            if (r == 0) cs_sdsa_ = rcs;
            tp_sdsa_cells_[r] = (uint8_t*) *std::min_element(rat.begin(), rat.end());
            tp_caches_[r].assign(n_sdsa + (mtp_sh ? 1u : 0u), SdsaCache{});
            for (size_t i = 0; i < n_sdsa; ++i)
                tp_caches_[r][i] = SdsaCache{(uint8_t*) rat[2 * i], (uint8_t*) rat[2 * i + 1], m_.kv_fmt(), rcs};
            if (mtp_sh)
                tp_caches_[r][n_sdsa] = SdsaCache{(uint8_t*) rat[2 * n_sdsa], (uint8_t*) rat[2 * n_sdsa + 1],
                                                  mtp_format(m_.kv_fmt()), rcs};
        }
        cudaSetDevice(m_.device());
        caches_.assign(tp_caches_[0].begin(), tp_caches_[0].begin() + (std::ptrdiff_t) n_sdsa);
        if (mtp_sh) {
            cs_mtp_ = 0;
            mtp_cells_ = nullptr;
            mtp_cache_ = tp_caches_[0][n_sdsa];
        } else if (mtp) {
            std::vector<void*> mat;
            cs_mtp_ = pk_.add_cells(mtp_cell_sizes(g_, m_.kv_fmt()), m_.context(), mat, err);
            if (cs_mtp_ == 0) return false;
            mtp_cells_ = (uint8_t*) *std::min_element(mat.begin(), mat.end());
            mtp_cache_ = SdsaCache{(uint8_t*) mat[0], (uint8_t*) mat[1], mtp_format(m_.kv_fmt()), cs_mtp_};
        }
        cs_ = cs_mtp_;
        cells_ = mtp_cells_;
    } else {
        std::vector<void*> at;
        cs_ = pk_.add_cells(cell_sizes(g_, m_.kv_fmt(), mtp), m_.context(), at, err);
        if (cs_ == 0) return false;
        cells_ = (uint8_t*) *std::min_element(at.begin(), at.end());
        caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
        for (size_t i = 0; i < caches_.size(); ++i)
            caches_[i] = SdsaCache{(uint8_t*) at[2 * i], (uint8_t*) at[2 * i + 1], m_.kv_fmt(), cs_};
        if (mtp) mtp_cache_ = SdsaCache{(uint8_t*) at[2 * caches_.size()], (uint8_t*) at[2 * caches_.size() + 1], mtp_format(m_.kv_fmt()), cs_};
    }
    // the state: one fixed region, backed with the first position (its pages zeroed; settle(0) clears the states)
    uint8_t* fixed = (uint8_t*) pk_.add_fixed(fixed_bytes(g_, mtp, w_.R, m_.tp_size()), err);
    if (!fixed) return false;
    Bump b{fixed, 0};
    Own o;
    lay_own(o, g_, w_.R, m_.tp_size(), b);
    if (mtp) {
        const Drafts& d = m_.batch().draft;
        ds_.w = d.w, ds_.hin = d.hin, ds_.cat = d.cat, ds_.x = d.x, ds_.res = d.res, ds_.logits = d.logits, ds_.lp_scr = d.lp_scr, ds_.screen = d.screen;
        lay_draft_own(ds_, b);
    }
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_conv_ = o.rec_conv, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    if (m_.tp_size() > 1) {
        const GdpShape tgs = m_.tp_gdp_shape();
        const int ng = g_.gdp_layers();
        const int64_t cc = tgs.conv_cols(), ab = (int64_t) tgs.heads * (1 + tgs.n);
        const int64_t sf = (int64_t) tgs.heads * kGdpV * kGdpK;
        tp_gs_floats_ = (size_t) ng * (size_t) sf;
        tp_gs_[0] = gs_, tp_gs_win_[0] = gs_win_, tp_gconv_[0] = gconv_;
        tp_rec_in_[0] = rec_in_, tp_rec_conv_[0] = rec_conv_, tp_rec_ab_[0] = rec_ab_;
        for (int r = 1; r < m_.tp_size(); ++r) {
            cudaSetDevice(m_.tp_dev(r));
            bool ok = true;
            auto f = [&](int64_t n) { return (float*) core::device_take(tp_bufs_[r], (size_t) n * 4, ok); };
            tp_gs_[r] = f(ng * sf);
            tp_gs_win_[r] = f(ng * sf);
            tp_gconv_[r] = f((int64_t) ng * (tgs.conv - 1) * cc);
            tp_rec_in_[r] = f((int64_t) ng * kRows * cc);
            tp_rec_conv_[r] = f((int64_t) ng * kRows * cc);
            tp_rec_ab_[r] = f((int64_t) ng * kRows * ab);
            if (!ok) {
                cudaGetLastError();
                cudaSetDevice(m_.device());
                err = "out of device memory for TP GDP state on GPU " + std::to_string(m_.tp_dev(r));
                return false;
            }
        }
        cudaSetDevice(m_.device());
    }
    logits_ = o.logits, lp_ = m_.batch().lp, h_last_ = o.h_last, tap_ = o.tap, pick_ = o.pick;
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 3 * w_.R * 4 + 32 * 4, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 3 * w_.R;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool k = true;
        return alloc(bytes, k);
    });
    prompt_ = &m_.prompt();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    return true;
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// The last window's first `kept` rows (its position says how many) into the kept DeltaProduct states, and the MTP
// block's caches of the positions whose next token is now known.
bool Session::settle(int64_t pos, std::string& err) {
    if (m_.tp2()) return settle_tp2(pos, err);
    if (pos == 0) {   // a new conversation
        win_rows_ = 0;
        mtp_next_ = 0;
        if (m_.tp_size() > 1) {
            const GdpShape tgs = m_.tp_gdp_shape();
            for (int r = 0; r < m_.tp_size(); ++r) {
                cudaSetDevice(m_.tp_dev(r));
                const cudaStream_t st = m_.tp_stream(r);
                cudaMemsetAsync(r == 0 ? gs_ : tp_gs_[r], 0, tp_gs_floats_ * 4, st);
                cudaMemsetAsync(r == 0 ? gconv_ : tp_gconv_[r], 0, (size_t) g_.gdp_layers() * (tgs.conv - 1) * tgs.conv_cols() * 4, st);
            }
            cudaSetDevice(m_.device());
        } else {
            cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
            cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
        }
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    m_.experts()->settle_rows(win_row0_, n);
    if (m_.tp_size() > 1) {
        const GdpShape tgs = m_.tp_gdp_shape();
        const int64_t cc = tgs.conv_cols(), abw = (int64_t) tgs.heads * (1 + tgs.n);
        const size_t sf = (size_t) tgs.heads * kGdpV * kGdpK;
        for (int r = 0; r < m_.tp_size(); ++r) {
            cudaSetDevice(m_.tp_dev(r));
            const cudaStream_t st = m_.tp_stream(r);
            float* r_gs = r == 0 ? gs_ : tp_gs_[r];
            float* r_gsw = r == 0 ? gs_win_ : tp_gs_win_[r];
            float* r_gc = r == 0 ? gconv_ : tp_gconv_[r];
            float* r_ri = r == 0 ? rec_in_ : tp_rec_in_[r];
            float* r_rc = r == 0 ? rec_conv_ : tp_rec_conv_[r];
            float* r_ra = r == 0 ? rec_ab_ : tp_rec_ab_[r];
            if (n == win_rows_) {
                if (!win_inplace_) cudaMemcpyAsync(r_gs, r_gsw, tp_gs_floats_ * 4, cudaMemcpyDeviceToDevice, st);
            } else {
                for (const BlockWeights& b : m_.tp_blocks(r))
                    if (b.b.kind == Kind::Gdp)
                        gdp_scan(r_rc + (size_t) b.state * kRows * cc, r_ra + (size_t) b.state * kRows * abw, abw,
                                 r_gs + (size_t) b.state * sf, r_gs + (size_t) b.state * sf, n, tgs, nullptr, st);
            }
            gdp_conv_commit(r_ri, cc, (int64_t) kRows * cc, r_gc, g_.gdp_layers(), n, tgs, st);
        }
        cudaSetDevice(m_.device());
    } else if (n < win_rows_) {
        const GdpShape& gs = g_.gdp;
        gdp_commit(rec_conv_, rec_ab_, gs_, g_.gdp_layers(), n, gs, stream_);
    } else if (win_inplace_) {
        // The one-row window updated gs_ in place; gs_win_ was not written.
    } else if (graphs_.empty()) {
        // Batch windows read both addresses from the segment table staged each time.
        // Once a solo graph captures them the two buffers must stay in their roles.
        std::swap(gs_, gs_win_);
    } else {
        const GdpShape& gs = g_.gdp;
        const int64_t cc = gs.conv_cols();
        const int stride = win_rows_ > kRows ? kSoloRows : kRows;
        if (n < win_rows_ && stride > kRows) {
            const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
            for (int l = 0; l < g_.gdp_layers(); ++l) {
                const size_t first = (size_t) l * stride;
                gdp_commit(rec_conv_ + first * cc, rec_ab_ + first * gs.heads * (1 + gs.n), gs_ + l * sf, 1, n, gs, stream_);
            }
        } else if (n < win_rows_) {
            gdp_commit(rec_conv_, rec_ab_, gs_, g_.gdp_layers(), n, gs, stream_);
        } else if (!win_inplace_) {
            if (graphs_.empty()) std::swap(gs_, gs_win_);
            else cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
        }
        gdp_conv_commit(rec_in_, cc, (int64_t) stride * cc, gconv_, g_.gdp_layers(), n, gs, stream_);
    }
    if (m_.mtp()) {
        // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
        const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
        if (from < to) {
            std::vector<int32_t> next;
            for (int64_t i = from; i < to; ++i) next.push_back(win_tok_[(size_t) (i + 1 - win_pos_)]);
            const float* h = tap_ + (size_t) (from - win_pos_) * g_.n_embd;
            const bool first = from == win_pos_ - 1;   // the row before the window first: its state is h_last_
            if (!history_queue(from, (int) (to - from), next.data(), first, first ? tap_ : h)) {
                if (first) {
                    if (!mtp_history(w_, from, (int) (to - from), next.data(), h_last_, err)) return false;
                } else if (!mtp_history(w_, from, (int) (to - from), next.data(), h, err)) {
                    return false;
                }
            }
        }
        cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        mtp_next_ = to;
    }
    win_pos_ = pos;
    win_rows_ = 0;
    win_inplace_ = false;
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::mistral5
