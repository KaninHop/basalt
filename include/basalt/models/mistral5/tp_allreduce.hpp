// include/basalt/models/mistral5/tp_allreduce.hpp - N-rank (2..4) non-spinning P2P BF16-transport collectives
// (AllReduce, Broadcast, 2D Logit Gather, P2P Row Gather) for Mistral 5 TP=2/4.
//
// Zero SM busy-wait spinning: every synchronization uses CUDA hardware events (cudaEventRecord / cudaStreamWaitEvent),
// so TP ranks can simultaneously host PeerExperts and in-place peer prefill without any possibility of deadlock.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

class TpAllReduce {
public:
    static constexpr int kMaxRanks = 4;
    /// Small direct BAR1 push threshold: up to 64 rows x 3072 floats (covers solo + batched decode windows).
    static constexpr size_t kSmallMaxFloats = 64ull * 3072ull;
    /// Prefill slice size for ring AllReduce / tree Broadcast (6 MiB BF16 per rank, divisible by 16).
    static constexpr size_t kLargeSliceFloats = 1024ull * 3072ull;

    TpAllReduce() = default;
    ~TpAllReduce();
    TpAllReduce(const TpAllReduce&) = delete;
    TpAllReduce& operator=(const TpAllReduce&) = delete;

    /// Initializes P2P staging buffers and hardware events across `n_ranks` (2..kMaxRanks) devices.
    bool init(const int* devs, int n_ranks, std::string& err);
    void destroy();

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

    /// Gathers `k` rows of `row_bytes` bytes (indexed by device array `ids` on rank 0) across the rank-sharded
    /// tables `rank_w[0..n_ranks-1]` (each holding `rows_per_rank` rows) directly into `dst` on rank 0 via P2P.
    void gather_table_rows_p2p(const uint8_t* const* rank_w, int64_t rows_per_rank, int64_t row_bytes, const int32_t* ids,
                               int64_t k, uint8_t* dst, void* stream0) const;

    int n_ranks() const { return n_ranks_; }
    int dev(int rank) const { return dev_[rank]; }
    bool active() const { return ready_; }

private:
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

    // Hardware synchronization events (created on dev_[r], cudaEventDisableTiming).
    void* ev_sready_[kMaxRanks][2] = {};
    void* ev_sdone_[kMaxRanks][2] = {};
    void* ev_lready_[kMaxRanks] = {};
    void* ev_ldone_[kMaxRanks] = {};
    void* ev_gather_[kMaxRanks] = {};
    uint64_t small_step_ = 0;
    bool large_used_ = false;
};

}  // namespace basalt::models::mistral5
