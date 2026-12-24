// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier into one or two staging buffers. The squared ReLU of the MLPs
// and the routed experts runs in the up product's epilogue, which writes the down product's MXFP8 rows. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

/// A prompt can borrow the tail of the expert arena. Only the allocations outside it need freeing.
struct PromptBuffers {
    std::vector<void*> owned;
    uint8_t* base = nullptr;
    size_t left = 0;
    void* take(size_t bytes, bool& ok);
};

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 2, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP, over buffers idle while the experts run beside the mixer (Work::hid).
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent] (or, with `rw`, weighted scatter-add directly into out [rows][n_latent]). The buffers hold max_pairs pairs
/// (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down = false, bool down_sectors = false,
                     const float* rw = nullptr);
void filter_owner_ids(const int32_t* ids, const uint8_t* owner, uint8_t owner_id, int32_t* out, int pairs, void* stream);
void map_local_ids(const int32_t* ids, const int16_t* local_map, int32_t* out, int pairs, void* stream);
void weighted_sum_masked(const float* e, const float* w, const int32_t* ids, int rows, int k, int width, float* part,
                         void* stream);
void weighted_sum_masked_bf16(const float* e, const float* w, const int32_t* ids, int rows, int k, int width,
                              uint16_t* part_bf16, void* stream);
void add_f32_inplace(float* dst, const float* src, int64_t n, void* stream);
void add_bf16_to_f32_inplace(float* dst, const uint16_t* src_bf16, int64_t n, void* stream);
void rms_norm_rows(const float* x, int rows, int width, const float* norm, float eps, float* out, void* stream);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kTpMaxChunk = 2048;  // bounds TpPrompt + PeerEp VRAM cleanly inside peer reserve
    static int tp_max_chunk();                // optional MISTRAL5_TP_CHUNK override (512/1024/2048/3072/4096)
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;

    explicit PromptPath(Mistral5Model& m, int max_chunk_override = 0, bool extra_lane = false,
                        const cudaStream_t* tp_streams = nullptr);
    ~PromptPath();
    int effective_tp_max_chunk() const { return max_chunk_override_ > 0 ? max_chunk_override_ : tp_max_chunk(); }
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows, int64_t score_cap = 0);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context, int chunk = kHomeChunk);

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const;
    /// A short last piece of a read, of at most kTailRides rows, rides in the read's last pass as one more chunk with a stream
    /// of its own, sized to it (a chunk of the pass limit would be a whole sweep of the staging for a few rows). `rows` is that
    /// piece (0: none); set before begin() so that it lends the room, and before the read's passes are planned.
    static constexpr int kTailRides = 4096;
    void ride(int rows) { ride_ = std::min(rows, kTailRides); }
    int tail_ride() const { return ride_; }
    /// The chunks a pass takes: pass_cap() of the full width and, when begin() had room for it, the short one.
    int pass_slots() const { return pass_cap() + (tail_streams_ ? 1 : 0); }
    /// The most rows the short last chunk of a pass holds (0: there is no stream for it).
    int tail_stream_rows() const { return tail_streams_ ? tail_rows_ : 0; }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    /// Restore borrowed expert storage and publish the tables after a prompt, image or KV allocation.
    /// A nested loan restores only the arena mapped when that specific operation began.
    bool restore_tier(cudaStream_t st, std::string& err, int64_t boundary = -1);
    bool began() const { return began_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// A ragged batch's flattened tokens and per-row positions to the work's io (and io_h_ for TP peers).
    void stage_ragged(const int32_t* tokens, const int32_t* positions, int rows, cudaStream_t st);
    /// Prepare the staging buffers for a pass (and the first two MoE layers' staging copies, at a chunk's start).
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores. Null x uses input_planes(); `planes`: where x is
    /// rounded to, in place of the path's own choice.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes = nullptr);
    /// A GDP read leaves both products' inputs in xa, each rounded from the same normed value.
    void gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st);
    /// A preceding kernel can write the next product's MXFP8 activation planes directly.
    void* input_planes() { return out_act_; }
    void* hidden_planes() { return eb_.xq_h; }   ///< an MLP's or the experts' hidden rows; free before the up product
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st);
    void mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs `x` [rows][n_embd]: x rounded to BF16 once for
    /// both products (lat [rows][n_latent] = x . lat_down^T); the router's scores from x's BF16 split hi + lo (two
    /// products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const float* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st,
               bool use_side = false);
    /// A MoE layer's latent rows `lat` [rows][n_latent] rounded to its experts' MXFP8 input planes (lat_planes()).
    void latent(const float* lat, int rows, cudaStream_t st);
    const void* lat_planes() const { return xq_lat_; }
    /// The routed experts of MoE layer `l` on the planes latent() wrote: choices `ids` [rows][k] (expert_products) into
    /// `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the next layer using that bank.
    void experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);
    /// Pack paired-head SDSA indexer key and query panels into dead w_->go scratch (zero extra VRAM).
    bool prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                            uint32_t*& k_panels, float*& q_panels, cudaStream_t st);
    /// Multi-peer in-place prefill: runs Rank 0 + all active peer cards for layer `l` (sliced by `ep_chunk_`),
    /// summing weighted latent partials into `ep_part_main_`. Called on `st` (may be `side_` under #3388 GDP overlap).
    bool experts_ep_start(int l, const int32_t* ids, const float* rw, int rows, float* out, cudaStream_t st);
    /// Final RMSNorm of `ep_part_main_` into `latn` after `experts_ep_start`. Returns true when handled.
    bool experts_ep_finish(int rows, const float* norm, float eps, float* latn, cudaStream_t st);
    bool peer_ep_active() const { return peer_ep_; }
    const int32_t* io_host() const { return io_h_; }
    // TP=2/4 dense prefill helpers (ranks 1..tp_size-1).
    TpWork& tp_work(int r);
    void tp_stage_tokens(int r, int rows, cudaStream_t st);
    void tp_mx8(int r, const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    void tp_mlp(int r, const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    void tp_bf16(int r, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                 cudaStream_t st);
    uint16_t* xb_buf() { return act_; }
    void* tp_input_planes(int r) { return tp_[r].xq; }
    uint16_t* tp_xb_buf(int r) { return tp_[r].xb; }
    void bf16_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, cudaStream_t st);
    void tp_bf16_xb(int r, const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, cudaStream_t st);

private:
    void mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st);
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                 bool accumulate, cudaStream_t st, bool use_side = false);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    bool issue(int l, int rows, std::string& err);
    size_t staging_bytes() const { return banks_ * (size_t) stage_n_ * m_.stage_slot() + 4096; }
    cudaError_t alloc_all();
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    int max_chunk_override_ = 0;
    bool extra_lane_ = false;
    const cudaStream_t* tp_streams_ = nullptr;
    cudaStream_t lane_tp_stream(int r) const;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    PromptBuffers bufs_;
    int banks_ = 2;
    int64_t boundary_ = -1;   // mapped expert arena before a prompt inside an external loan
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    int64_t scores_ = 0;                // the floats of the open buffers' attention scores
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    // Conversion scratch before the routed output, before the mixer update and beside the scan output.
    uint16_t *route_act_ = nullptr, *act_ = nullptr, *out_act_ = nullptr;
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    void* side_blas_ = nullptr;                      // dedicated cuBLAS handle for async moe_route on side_
    void* side_blas_ws_ = nullptr;                   // 4 MiB
    uint16_t* side_xb_ = nullptr;                    // BF16 input rows for async moe_route on side_
    ExpertBufs eb_;
    void* xq_lat_ = nullptr;
    void* mlp_xq_h_ = nullptr;   // dedicated MXFP8 hidden planes for TP Rank 0 shared_expert overlap
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool ready = false;       // already staged for the next use of this layer
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
    };
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    float* tail_streams_ = nullptr;     // the short last chunk's streams [tail_rows_][kStreams][E] and its rows [2][rows_]
    int32_t* tail_io_ = nullptr;
    int tail_rows_ = 0;
    int ride_ = 0;                      // the rows of the read's short last piece (ride())
    bool hold_ = false, first_pending_ = false;
    // the copies in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    std::vector<void*> peer_ping_;                   // 4-byte per-direct-peer device word keeping peer memory clocks awake
    std::chrono::steady_clock::time_point last_peer_ping_{};
    bool ping_direct_peers(std::string& err);
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);

    // Multi-peer-per-layer in-place MXFP8/MXFP4 prompt prefill (MISTRAL5_PEER_PREFILL=1, default on for SM120 P2P peers).
    bool open_peer_ep(int max_rows, std::string& err);
    void close_peer_ep();
    uint64_t peer_ep_main_bytes(int max_rows) const;
    bool peer_ep_ = false;
    int ep_chunk_ = 0;                               // slice rows per peer launch (4096 -> 2048 -> 1024 -> 512)
    int ep_main_rows_ = 0;
    struct PeerEp {
        int dev = -1;
        bool active = false;
        bool p2p = false;
        bool use_mmq = false;
        int mmq_max_m = 0;                          // max owned experts in any layer (<= NE)
        std::vector<int> mmq_m;                     // [NL] owned expert count per layer
        std::unique_ptr<prefill::mmq::Context> mmq_ctx;
        cudaStream_t st = nullptr;
        cudaEvent_t ev_done = nullptr;
        std::vector<void*> bufs;
        ExpertBufs eb;
        void* xq_src = nullptr;                     // [q8_bytes(ep_chunk_, LT)] token-major q8_1 on peer (MMQ)
        void* xq_lat = nullptr;
        int32_t* ids = nullptr;
        int32_t* ids_filt = nullptr;
        float* rw = nullptr;
        float* out = nullptr;
        float* up_f32 = nullptr;                    // aliases `out` ([max(P*F, P*LT)])
        int32_t* iota = nullptr;                    // [P] identity scatter indices 0..P-1 (MMQ)
        int16_t* local_map = nullptr;               // [NL * NE] global e -> local 0..M-1 or -1 (MMQ)
        float* part = nullptr;                       // [ep_chunk_ * LT]
        float* part_main = nullptr;                  // [ep_chunk_ * LT] on main card
        const void** up_ptrs = nullptr;
        const void** dn_ptrs = nullptr;
        uint8_t* mask = nullptr;                     // [NL * NE] owner ids (0 = main/RAM, c+1 = peer c)
        std::vector<uint8_t> has_layer;              // [NL] 1 if this peer owns >= 1 expert in layer l
        // Small pinned host staging when `!p2p` (zero host bounce when P2P is active).
        void* h_q8 = nullptr;
        int32_t* h_ids = nullptr;
        float* h_rw = nullptr;
        uint16_t* h_part = nullptr;
    };
    std::vector<PeerEp> ep_peers_;
    std::vector<void*> ep_main_bufs_;
    uint8_t* ep_mask_ = nullptr;                     // [NL * NE] on main card
    int32_t* ep_ids_main_ = nullptr;                 // [ep_chunk_ * k] on main card
    float* ep_part_main_ = nullptr;                  // [rows_ * LT] on main card
    void* ep_tmp_lat_ = nullptr;                     // [act_bytes(ep_chunk_, LT)] on main card
    void* ep_q8_main_ = nullptr;                     // [q8_bytes(ep_chunk_, LT)] on main card when any MMQ peer active
    bool ep_has_mmq_ = false;
    const float* ep_lat_src_ = nullptr;              // source FP32 latent rows passed to latent()
    cudaEvent_t ep_ev_ready_ = nullptr;              // recorded on caller stream before peer cards pull slice inputs

    // Per-rank dense prompt workspace for TP=2/4 (ranks 1..tp_size-1).
    struct TpPrompt {
        TpWork w;
        void* blas = nullptr;                        // cublasHandle_t (created once in init)
        void* blas_ws = nullptr;                     // 16 MiB
        void* xq = nullptr;                          // MXFP8 planes of widest input
        void* xq_h = nullptr;                        // MXFP8 planes of MLP/shexp hidden
        uint16_t* xb = nullptr;                      // BF16 input rows
        int32_t* bounds1 = nullptr;
        int32_t* blk1 = nullptr;
        int plan_rows = 0;
        cudaEvent_t staged = nullptr;
        std::vector<void*> bufs;
    };
    TpPrompt tp_[TpAllReduce::kMaxRanks];
    void tp_plan_rows(int r, int rows, cudaStream_t st);
};

}  // namespace basalt::models::mistral5
