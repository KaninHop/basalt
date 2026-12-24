// include/basalt/models/mistral5/tp_allreduce.hpp - N-rank (2..4) non-spinning P2P BF16-transport collectives
// (AllReduce, Broadcast, 2D Logit Gather, P2P Row Gather) for Mistral 5 TP=2/4.
//
// Zero SM busy-wait spinning: every synchronization uses CUDA hardware events (cudaEventRecord / cudaStreamWaitEvent),
// so TP ranks can simultaneously host PeerExperts and in-place peer prefill without any possibility of deadlock.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct TpArProf {
    double wait_ldone_ms = 0.0;
    double pack_ms = 0.0;
    double rs_wait0_ms = 0.0;
    double rs_body_ms = 0.0;
    double ag_body_ms = 0.0;
    double unpack_ms = 0.0;
    int calls = 0;
};

class TpAllReduce {
public:
    static constexpr int kMaxRanks = 4;
    /// Small direct BAR1 push threshold: up to 64 rows x 3072 floats (covers solo + batched decode windows).
    static constexpr size_t kSmallMaxFloats = 64ull * 3072ull;
    /// Prefill slice size for ring AllReduce / tree Broadcast (16 MiB BF16 per rank, 1 single slice for 2048-row chunk).
    static constexpr size_t kLargeSliceFloats = 2048ull * 4096ull;
    /// Split-KV AllGather slice (rows per push) and max per-row width (qh + iqh <= 1152 BF16/rank for TP=4/2: use 2304 for TP=2).
    static constexpr int kAgSliceRows = 2048;
    static constexpr size_t kAgRowFloatsMax = 2048 + 256;   // supports both TP=2 (2304) and TP=4 (1152)
    /// Split-KV LSE Reduce-Scatter tile limit (rows per call).
    static constexpr int kLseTileRows = 256;
    /// Distributed greedy argmax row limit per call.
    static constexpr int kArgmaxMaxRows = 256;

    TpAllReduce() = default;
    ~TpAllReduce();
    TpAllReduce(const TpAllReduce&) = delete;
    TpAllReduce& operator=(const TpAllReduce&) = delete;

    /// Initializes P2P staging buffers and hardware events across `n_ranks` (2..kMaxRanks) devices.
    bool init(const int* devs, int n_ranks, std::string& err);
    void destroy();
    /// Preloads all TP collective kernels on every rank via cudaFuncGetAttributes to prevent lazy-loading deadlocks.
    void warm_kernels();

    /// Non-spinning BF16-transport AllReduce across all ranks:
    ///   out[r][i] = sum_{k=0..n_ranks-1} (local[k][i] + (extra[k] ? extra[k][i] : 0))
    /// Uses direct 1-hop BAR1 push for n <= kSmallMaxFloats, and full-duplex ring Reduce-Scatter + All-Gather
    /// for larger prefill chunks. `n` must be a multiple of 4. `out[r]` may alias `local[r]`.
    void allreduce(const float* const* local, const float* const* extra, float* const* out, void* const* streams, int64_t n);

    /// Non-spinning BF16-transport Broadcast from rank 0 (`src0`) to `dst[1..n_ranks-1]`.
    /// `dst[0]` is ignored (caller already has `src0` on rank 0). `n` must be a multiple of 4.
    void broadcast(const float* src0, float* const* dst, void* const* streams, int64_t n);

    /// Gathers `[rows][shard_cols]` FP32 matrices from each rank `r` into rank 0's `[rows][n_ranks * shard_cols]`
    /// output at column offset `r * shard_cols` (used for vocab-parallel LM head).
    void gather_rows_2d(const float* const* src, float* dst0, void* const* streams, int rows, int64_t shard_cols);

    /// Distributed greedy argmax across `[rows][shard_cols]` FP32 logit shards on ranks `0..n_ranks-1`.
    /// Writes global winning token IDs (`[rows]`) to `picks_out0` on rank 0 using hardware-event sync
    /// and IEEE-754 order-preserving tie-breaking matching `sampler.cu` (lowest global ID wins ties;
    /// all-NaN / -Inf rows return 0). `shard_cols` must be a multiple of 4, `rows <= kArgmaxMaxRows`.
    void argmax_sharded(const float* const* src, int32_t* picks_out0, void* const* streams, int rows, int64_t shard_cols);

    /// Gathers `k` rows of `row_bytes` bytes (indexed by device array `ids` on rank 0) across the rank-sharded
    /// tables `rank_w[0..n_ranks-1]` (each holding `rows_per_rank` rows) directly into `dst` on rank 0 via P2P.
    void gather_table_rows_p2p(const uint8_t* const* rank_w, int64_t rows_per_rank, int64_t row_bytes, const int32_t* ids,
                               int64_t k, uint8_t* dst, void* stream0) const;

    /// Non-spinning BF16 P2P AllGather of local Q (`[rows][qh]`, stride `ld_q`) and indexer Q (`[rows][iqh]`, stride `iqh`)
    /// into contiguous `q_full[r]` (`[rows][N*qh]`) and `iq_full[r]` (`[rows][N*iqh]`) on all ranks.
    void allgather_q_iq(const float* const* q_local, int64_t ld_q, const float* const* iq_local,
                        float* const* q_full, float* const* iq_full, void* const* streams,
                        int rows, int64_t qh, int64_t iqh);

    /// Non-spinning FP32 LSE Reduce-Scatter over Split-KV partial attention outputs (`rows <= kLseTileRows`):
    /// each rank `r` pushes only destination rank `p`'s `heads / N` Q-heads to `p`, and each rank `p` merges all `N`
    /// partials in exact FP32, optionally applies Hadamard-256 (`rotate_nvfp4`), and writes either Q8_1 or FP32.
    void lse_reduce_scatter(const float* const* part_o, const SdsaPart* const* part_ml,
                            float* const* out_f32, void* const* out_q8, void* const* streams,
                            int rows, int heads, bool use_q8, bool rotate_nvfp4);

    /// Hardware-event barriers between rank 0 and peer ranks 1..N-1 (0 spinning SMs).
    void sync_peers_to_rank0(void* const* streams);
    void sync_rank0_to_peers(void* const* streams);
    /// Resets ping-pong slot counters before/after CUDA graph capture so captured graphs never wait on external events.
    void reset_capture_steps() { small_step_ = 0; ag_step_ = 0; lse_step_ = 0; argmax_step_ = 0; large_used_ = false; }

    int n_ranks() const { return n_ranks_; }
    int dev(int rank) const { return dev_[rank]; }
    bool active() const { return ready_; }

    /// Optional async GPU-event profiling for allreduce_ring on rank 0 (zero syncs until flush_prof).
    void set_prof(TpArProf* p) { prof_ = p; }
    void flush_prof();

private:
    void* prof_take_ev();
    void allreduce_small(const float* const* local, const float* const* extra, float* const* out, void* const* streams, int64_t n);
    void allreduce_ring(const float* const* local, const float* const* extra, float* const* out, void* const* streams, int64_t n);
    void broadcast_small(const float* src0, float* const* dst, void* const* streams, int64_t n);
    void broadcast_large(const float* src0, float* const* dst, void* const* streams, int64_t n);

    int n_ranks_ = 0;
    int dev_[kMaxRanks] = {-1, -1, -1, -1};
    bool ready_ = false;

    // Small direct-push ping-pong buffers on dev_[r]: [2 slots][kMaxRanks senders][kSmallMaxFloats] BF16.
    uint16_t* small_buf_[kMaxRanks] = {};
    // Large prefill staging on dev_[r]: send/recv BF16 buffers of kLargeSliceFloats.
    uint16_t* large_send_[kMaxRanks] = {};
    uint16_t* large_recv_[kMaxRanks] = {};
    // Split-KV AllGather Q+idx_q ping-pong staging on dev_[r]: [2 slots][n_ranks][kAgSliceRows][kAgRowFloatsMax] BF16.
    uint16_t* ag_buf_[kMaxRanks] = {};
    // Split-KV LSE Reduce-Scatter ping-pong staging on dev_[r]: [2 slots][kLseTileRows][kSdsaMaxHeads][kSdsaHeadDim] FP32.
    float* lse_o_[kMaxRanks] = {};
    SdsaPart* lse_ml_[kMaxRanks] = {};
    // Local BF16/SdsaPart send staging on dev_[r] for CE-pull LSE Reduce-Scatter.
    uint16_t* lse_send_o_[kMaxRanks] = {};
    SdsaPart* lse_send_ml_[kMaxRanks] = {};
    // Distributed greedy argmax staging on dev_[0]: [2 slots][kMaxRanks][kArgmaxMaxRows] uint64_t.
    uint64_t* argmax_buf0_ = nullptr;

    // Hardware synchronization events (created on dev_[r], cudaEventDisableTiming).
    void* ev_sready_[kMaxRanks][2] = {};
    void* ev_sdone_[kMaxRanks][2] = {};
    void* ev_lready_[kMaxRanks] = {};
    void* ev_ldone_[kMaxRanks] = {};
    void* ev_gather_[kMaxRanks] = {};
    void* ev_ag_ready_[kMaxRanks][2] = {};
    void* ev_ag_done_[kMaxRanks][2] = {};
    void* ev_lse_ready_[kMaxRanks][2] = {};
    void* ev_lse_done_[kMaxRanks][2] = {};
    void* ev_argmax_ready_[kMaxRanks][2] = {};
    void* ev_argmax_done_[2] = {};
    void* ev_p2r_[kMaxRanks] = {};
    void* ev_r2p_ = nullptr;
    // Dedicated highest-priority streams for allreduce_ring so tiny ring kernels preempt background GEMMs.
    void* ar_st_[kMaxRanks] = {};
    void* ev_ar_in_[kMaxRanks] = {};
    uint64_t small_step_ = 0;
    uint64_t ag_step_ = 0;
    uint64_t lse_step_ = 0;
    uint64_t argmax_step_ = 0;
    bool large_used_ = false;

    struct ProfRec {
        TpArProf* bucket = nullptr;
        void* ev[7] = {};
    };
    TpArProf* prof_ = nullptr;
    std::vector<ProfRec> prof_recs_;
    std::vector<void*> prof_evs_;
    size_t prof_ev_used_ = 0;
};

}  // namespace basalt::models::mistral5
