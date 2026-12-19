// src/models/mistral5/kernels/tp_allreduce.cu - N-rank (2..4) non-spinning P2P BF16-transport collectives
// for Mistral 5 TP=2/4.
#include "basalt/models/mistral5/tp_allreduce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ uint2 f4_to_bf16x4(float4 v) {
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 u) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 add_f4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

struct PeerPtrs {
    uint16_t* p[TpAllReduce::kMaxRanks];
};

// Packs FP32 local (+ optional extra) -> BF16 and pushes directly to all peers' BAR1 staging slots in one pass.
__global__ void tp_push_bf16_all_kernel(const float* __restrict__ local, const float* __restrict__ extra, PeerPtrs dsts,
                                        int n_peers, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(local)[i];
    if (extra) v = add_f4(v, reinterpret_cast<const float4*>(extra)[i]);
    const uint2 packed = f4_to_bf16x4(v);
#pragma unroll
    for (int k = 0; k < TpAllReduce::kMaxRanks - 1; ++k) {
        if (k < n_peers) reinterpret_cast<uint2*>(dsts.p[k])[i] = packed;
    }
}

// Sums local (+ optional extra) and all peers' received BF16 buffers in deterministic fixed rank order (0..n_ranks-1).
__global__ void tp_sum_bf16_all_kernel(const float* __restrict__ local, const float* __restrict__ extra, PeerPtrs srcs,
                                       int my_rank, int n_ranks, float* __restrict__ out, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < TpAllReduce::kMaxRanks; ++r) {
        if (r >= n_ranks) break;
        float4 term;
        if (r == my_rank) {
            term = reinterpret_cast<const float4*>(local)[i];
            if (extra) term = add_f4(term, reinterpret_cast<const float4*>(extra)[i]);
            // Round-trip local term through BF16 so all ranks see bit-identical sums regardless of rank index!
            term = bf16x4_to_f4(f4_to_bf16x4(term));
        } else {
            term = bf16x4_to_f4(reinterpret_cast<const uint2*>(srcs.p[r])[i]);
        }
        acc = add_f4(acc, term);
    }
    reinterpret_cast<float4*>(out)[i] = acc;
}

__global__ void pack_f32_to_bf16_kernel(const float* __restrict__ local, const float* __restrict__ extra, uint16_t* __restrict__ dst,
                                        int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(local)[i];
    if (extra) v = add_f4(v, reinterpret_cast<const float4*>(extra)[i]);
    reinterpret_cast<uint2*>(dst)[i] = f4_to_bf16x4(v);
}

__global__ void unpack_bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    reinterpret_cast<float4*>(dst)[i] = bf16x4_to_f4(reinterpret_cast<const uint2*>(src)[i]);
}

__global__ void init_f32_add_bf16_kernel(const float* __restrict__ local, const float* __restrict__ extra,
                                         const uint16_t* __restrict__ src_bf16, uint16_t* __restrict__ out_bf16,
                                         int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 a = reinterpret_cast<const float4*>(local)[i];
    if (extra) a = add_f4(a, reinterpret_cast<const float4*>(extra)[i]);
    const float4 v = add_f4(a, bf16x4_to_f4(reinterpret_cast<const uint2*>(src_bf16)[i]));
    reinterpret_cast<uint2*>(out_bf16)[i] = f4_to_bf16x4(v);
}

struct TablePtrs {
    const uint8_t* p[TpAllReduce::kMaxRanks];
};

__global__ void tp_gather_2d_push_kernel(const float4* __restrict__ src, float4* __restrict__ dst0,
                                         int rows, int64_t shard4, int64_t full4, int64_t col_off4) {
    const int64_t total4 = (int64_t) rows * shard4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t row = idx / shard4;
    const int64_t col = idx - row * shard4;
    dst0[row * full4 + col_off4 + col] = src[idx];
}

__global__ void gather_table_rows_p2p_kernel(TablePtrs tab, int n_ranks, int64_t rows_per_rank, int64_t row_bytes,
                                             const int32_t* __restrict__ ids, int64_t k, uint8_t* __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= k) return;
    const int64_t id = ids[r];
    const int rank = (int) (id / rows_per_rank);
    const int64_t local_row = id - (int64_t) rank * rows_per_rank;
    if (rank < 0 || rank >= n_ranks) return;
    const uint8_t* src = tab.p[rank] + local_row * row_bytes;
    uint8_t* out = dst + r * row_bytes;
    const int64_t n4 = row_bytes >> 2;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x)
        reinterpret_cast<uint32_t*>(out)[i] = reinterpret_cast<const uint32_t*>(src)[i];
    for (int64_t i = (n4 << 2) + threadIdx.x; i < row_bytes; i += blockDim.x) out[i] = src[i];
}

}  // namespace

TpAllReduce::~TpAllReduce() { destroy(); }

bool TpAllReduce::init(const int* devs, int n_ranks, std::string& err) {
    destroy();
    if (n_ranks < 2 || n_ranks > kMaxRanks) {
        err = "TP requires 2..4 GPUs, got " + std::to_string(n_ranks);
        return false;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    n_ranks_ = n_ranks;
    for (int r = 0; r < n_ranks; ++r) dev_[r] = devs[r];

    // Verify and enable pairwise P2P across all TP ranks.
    for (int a = 0; a < n_ranks; ++a) {
        for (int b = 0; b < n_ranks; ++b) {
            if (a == b) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dev_[a], dev_[b]);
            if (!can) {
                cudaSetDevice(prev);
                err = "CUDA P2P not available between GPU " + std::to_string(dev_[a]) + " and GPU " + std::to_string(dev_[b]);
                return false;
            }
            cudaSetDevice(dev_[a]);
            const cudaError_t e = cudaDeviceEnablePeerAccess(dev_[b], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                cudaSetDevice(prev);
                err = "cudaDeviceEnablePeerAccess failed: " + std::string(cudaGetErrorString(e));
                return false;
            }
            (void) cudaGetLastError();
        }
    }

    const size_t small_bytes = (size_t) 2 * (size_t) n_ranks * kSmallMaxFloats * sizeof(uint16_t);
    const size_t large_bytes = kLargeSliceFloats * sizeof(uint16_t);

    for (int r = 0; r < n_ranks; ++r) {
        cudaSetDevice(dev_[r]);
        if (cudaMalloc(&small_buf_[r], small_bytes) != cudaSuccess || cudaMemset(small_buf_[r], 0, small_bytes) != cudaSuccess ||
            cudaMalloc(&large_send_[r], large_bytes) != cudaSuccess || cudaMalloc(&large_recv_[r], large_bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "out of device memory for TP AllReduce buffers on GPU " + std::to_string(dev_[r]);
            return false;
        }
        if (cudaEventCreateWithFlags((cudaEvent_t*) &ev_lready_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ldone_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_gather_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sready_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sready_[r][1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sdone_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sdone_[r][1], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "cannot create TP AllReduce events on GPU " + std::to_string(dev_[r]);
            return false;
        }
    }
    small_step_ = 0;
    large_used_ = false;
    cudaSetDevice(prev);
    ready_ = true;
    return true;
}

void TpAllReduce::destroy() {
    if (!ready_ && n_ranks_ == 0) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int r = 0; r < n_ranks_; ++r) {
        if (dev_[r] >= 0) {
            cudaSetDevice(dev_[r]);
            if (small_buf_[r]) cudaFree(small_buf_[r]);
            if (large_send_[r]) cudaFree(large_send_[r]);
            if (large_recv_[r]) cudaFree(large_recv_[r]);
            if (ev_lready_[r]) cudaEventDestroy((cudaEvent_t) ev_lready_[r]);
            if (ev_ldone_[r]) cudaEventDestroy((cudaEvent_t) ev_ldone_[r]);
            if (ev_gather_[r]) cudaEventDestroy((cudaEvent_t) ev_gather_[r]);
            for (int s = 0; s < 2; ++s) {
                if (ev_sready_[r][s]) cudaEventDestroy((cudaEvent_t) ev_sready_[r][s]);
                if (ev_sdone_[r][s]) cudaEventDestroy((cudaEvent_t) ev_sdone_[r][s]);
                ev_sready_[r][s] = nullptr;
                ev_sdone_[r][s] = nullptr;
            }
        }
        small_buf_[r] = nullptr;
        large_send_[r] = nullptr;
        large_recv_[r] = nullptr;
        ev_lready_[r] = nullptr;
        ev_ldone_[r] = nullptr;
        ev_gather_[r] = nullptr;
        dev_[r] = -1;
    }
    cudaSetDevice(prev);
    n_ranks_ = 0;
    ready_ = false;
    large_used_ = false;
}

void TpAllReduce::allreduce(const float* const* local, const float* const* extra, float* const* out, void* const* streams, int64_t n) {
    if (n <= 0) return;
    if ((n & 3) != 0) throw std::runtime_error("mistral5 tp_allreduce: unaligned size " + std::to_string(n));
    if ((size_t) n <= kSmallMaxFloats) allreduce_small(local, extra, out, streams, n);
    else allreduce_ring(local, extra, out, streams, n);
}

void TpAllReduce::allreduce_small(const float* const* local, const float* const* extra, float* const* out, void* const* streams,
                                  int64_t n) {
    int prev = 0;
    cudaGetDevice(&prev);
    const uint64_t step = small_step_++;
    const int slot = (int) (step & 1u);
    const size_t slot_stride = (size_t) n_ranks_ * kSmallMaxFloats;
    const size_t slot_off = (size_t) slot * slot_stride;
    const int64_t n4 = n >> 2;
    const unsigned blocks = (unsigned) ((n4 + 255) / 256);

    // 1. Every rank packs FP32 -> BF16 and pushes directly to every other rank's BAR1 staging slot.
    for (int r = 0; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        const cudaStream_t st = (cudaStream_t) streams[r];
        if (step >= 2) {
            for (int p = 0; p < n_ranks_; ++p)
                if (p != r) cudaStreamWaitEvent(st, (cudaEvent_t) ev_sdone_[p][slot], 0);
        }
        PeerPtrs dsts{};
        int k = 0;
        for (int p = 0; p < n_ranks_; ++p)
            if (p != r) dsts.p[k++] = small_buf_[p] + slot_off + (size_t) r * kSmallMaxFloats;
        tp_push_bf16_all_kernel<<<blocks, 256, 0, st>>>(local[r], extra ? extra[r] : nullptr, dsts, n_ranks_ - 1, n4);
        cudaEventRecord((cudaEvent_t) ev_sready_[r][slot], st);
    }

    // 2. Hardware event wait (0 spinning SMs), then deterministic rank-order sum in local VRAM.
    for (int r = 0; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        const cudaStream_t st = (cudaStream_t) streams[r];
        PeerPtrs srcs{};
        for (int p = 0; p < n_ranks_; ++p) {
            if (p != r) {
                cudaStreamWaitEvent(st, (cudaEvent_t) ev_sready_[p][slot], 0);
                srcs.p[p] = small_buf_[r] + slot_off + (size_t) p * kSmallMaxFloats;
            }
        }
        tp_sum_bf16_all_kernel<<<blocks, 256, 0, st>>>(local[r], extra ? extra[r] : nullptr, srcs, r, n_ranks_, out[r], n4);
        cudaEventRecord((cudaEvent_t) ev_sdone_[r][slot], st);
    }
    cudaSetDevice(prev);
}

void TpAllReduce::allreduce_ring(const float* const* local, const float* const* extra, float* const* out, void* const* streams,
                                 int64_t n) {
    int prev = 0;
    cudaGetDevice(&prev);
    const int N = n_ranks_;

    for (int64_t off = 0; off < n; off += (int64_t) kLargeSliceFloats) {
        const int64_t len = std::min<int64_t>((int64_t) kLargeSliceFloats, n - off);
        // Split slice into N sub-chunks aligned to 4 floats.
        int64_t c_off[kMaxRanks + 1];
        c_off[0] = 0;
        for (int c = 1; c < N; ++c) c_off[c] = ((len * c / N) >> 2) << 2;
        c_off[N] = len;

        // Pack full slice to BF16 send buffer on each rank (wait for prior large call/slice reads before overwriting).
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            const cudaStream_t st = (cudaStream_t) streams[r];
            if (off > 0 || large_used_) {
                for (int p = 0; p < N; ++p)
                    if (p != r) cudaStreamWaitEvent(st, (cudaEvent_t) ev_ldone_[p], 0);
            }
            const int64_t len4 = len >> 2;
            const unsigned blocks = (unsigned) ((len4 + 255) / 256);
            pack_f32_to_bf16_kernel<<<blocks, 256, 0, st>>>(local[r] + off, extra && extra[r] ? extra[r] + off : nullptr,
                                                            large_send_[r], len4);
            cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
        }

        // Phase 1: Ring Reduce-Scatter (N - 1 steps).
        // After step s (0..N-2), rank r holds the partial sum of chunk c = (r - 1 - s + 2*N) % N.
        // After the last step (s = N - 2), rank r holds the FINAL sum of chunk c_owner = (r + 1) % N in large_send_[r] + c_off[c_owner].
        for (int s = 0; s < N - 1; ++s) {
            for (int r = 0; r < N; ++r) {
                const int src_r = (r + N - 1) % N;
                const int c = (r - 1 - s + 2 * N) % N;
                const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                if (clen <= 0) continue;
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) streams[r];
                cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                cudaMemcpyPeerAsync(large_recv_[r] + co, dev_[r], large_send_[src_r] + co, dev_[src_r],
                                    (size_t) clen * sizeof(uint16_t), st);
                cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
            }
            for (int r = 0; r < N; ++r) {
                const int next_r = (r + 1) % N;
                const int c = (r - 1 - s + 2 * N) % N;
                const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                if (clen <= 0) continue;
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) streams[r];
                // Wait until next_r finished reading our previous large_send_[r] before overwriting it.
                cudaStreamWaitEvent(st, (cudaEvent_t) ev_ldone_[next_r], 0);
                const int64_t clen4 = clen >> 2;
                const unsigned blocks = (unsigned) ((clen4 + 255) / 256);
                init_f32_add_bf16_kernel<<<blocks, 256, 0, st>>>(
                    local[r] + off + co, extra && extra[r] ? extra[r] + off + co : nullptr, large_recv_[r] + co,
                    large_send_[r] + co, clen4);
                cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
            }
        }

        // Phase 2: Ring All-Gather (N - 1 steps) so every rank gets all N finalized chunks in large_send_[r].
        for (int s = 0; s < N - 1; ++s) {
            for (int r = 0; r < N; ++r) {
                const int src_r = (r + N - 1) % N;
                const int c = (r - s + 2 * N) % N;   // chunk finalized at src_r
                const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                if (clen <= 0) continue;
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) streams[r];
                cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                cudaMemcpyPeerAsync(large_send_[r] + co, dev_[r], large_send_[src_r] + co, dev_[src_r],
                                    (size_t) clen * sizeof(uint16_t), st);
                cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
            }
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(dev_[r]);
                cudaEventRecord((cudaEvent_t) ev_lready_[r], (cudaStream_t) streams[r]);
            }
        }

        // Unpack final BF16 slice into out[r] + off on all ranks.
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            const cudaStream_t st = (cudaStream_t) streams[r];
            const int64_t len4 = len >> 2;
            const unsigned blocks = (unsigned) ((len4 + 255) / 256);
            unpack_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(large_send_[r], out[r] + off, len4);
            cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
        }
        large_used_ = true;
    }
    cudaSetDevice(prev);
}

void TpAllReduce::broadcast(const float* src0, float* const* dst, void* const* streams, int64_t n) {
    if (n <= 0 || n_ranks_ < 2) return;
    if ((n & 3) != 0) throw std::runtime_error("mistral5 tp_broadcast: unaligned size " + std::to_string(n));
    if ((size_t) n <= kSmallMaxFloats) broadcast_small(src0, dst, streams, n);
    else broadcast_large(src0, dst, streams, n);
}

void TpAllReduce::broadcast_small(const float* src0, float* const* dst, void* const* streams, int64_t n) {
    int prev = 0;
    cudaGetDevice(&prev);
    const uint64_t step = small_step_++;
    const int slot = (int) (step & 1u);
    const size_t slot_off = (size_t) slot * (size_t) n_ranks_ * kSmallMaxFloats;
    const int64_t n4 = n >> 2;
    const unsigned blocks = (unsigned) ((n4 + 255) / 256);

    // Rank 0 pushes BF16 directly to all peers' slot 0 staging buffer.
    cudaSetDevice(dev_[0]);
    const cudaStream_t s0 = (cudaStream_t) streams[0];
    if (step >= 2) {
        for (int p = 1; p < n_ranks_; ++p) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_sdone_[p][slot], 0);
    }
    PeerPtrs dsts{};
    for (int p = 1; p < n_ranks_; ++p) dsts.p[p - 1] = small_buf_[p] + slot_off;
    tp_push_bf16_all_kernel<<<blocks, 256, 0, s0>>>(src0, nullptr, dsts, n_ranks_ - 1, n4);
    cudaEventRecord((cudaEvent_t) ev_sready_[0][slot], s0);
    cudaEventRecord((cudaEvent_t) ev_sdone_[0][slot], s0);

    // Ranks 1..N-1 wait on rank 0 and unpack BF16 -> FP32 locally.
    for (int r = 1; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        const cudaStream_t st = (cudaStream_t) streams[r];
        cudaStreamWaitEvent(st, (cudaEvent_t) ev_sready_[0][slot], 0);
        unpack_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(small_buf_[r] + slot_off, dst[r], n4);
        cudaEventRecord((cudaEvent_t) ev_sdone_[r][slot], st);
        cudaEventRecord((cudaEvent_t) ev_sready_[r][slot], st);
    }
    cudaSetDevice(prev);
}

void TpAllReduce::broadcast_large(const float* src0, float* const* dst, void* const* streams, int64_t n) {
    int prev = 0;
    cudaGetDevice(&prev);
    const int N = n_ranks_;

    for (int64_t off = 0; off < n; off += (int64_t) kLargeSliceFloats) {
        const int64_t len = std::min<int64_t>((int64_t) kLargeSliceFloats, n - off);
        const size_t bytes_bf16 = (size_t) len * sizeof(uint16_t);
        const int64_t len4 = len >> 2;
        const unsigned blocks = (unsigned) ((len4 + 255) / 256);

        // Rank 0 packs slice to BF16.
        cudaSetDevice(dev_[0]);
        const cudaStream_t s0 = (cudaStream_t) streams[0];
        if (off > 0 || large_used_) {
            for (int p = 1; p < N; ++p) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_ldone_[p], 0);
        }
        pack_f32_to_bf16_kernel<<<blocks, 256, 0, s0>>>(src0 + off, nullptr, large_send_[0], len4);
        cudaEventRecord((cudaEvent_t) ev_lready_[0], s0);

        // Tree step 1: 0 -> 1.
        cudaSetDevice(dev_[1]);
        const cudaStream_t s1 = (cudaStream_t) streams[1];
        if ((off > 0 || large_used_) && N > 3) cudaStreamWaitEvent(s1, (cudaEvent_t) ev_ldone_[3], 0);
        cudaStreamWaitEvent(s1, (cudaEvent_t) ev_lready_[0], 0);
        cudaMemcpyPeerAsync(large_send_[1], dev_[1], large_send_[0], dev_[0], bytes_bf16, s1);
        cudaEventRecord((cudaEvent_t) ev_lready_[1], s1);
        unpack_bf16_to_f32_kernel<<<blocks, 256, 0, s1>>>(large_send_[1], dst[1] + off, len4);
        cudaEventRecord((cudaEvent_t) ev_ldone_[1], s1);

        // Tree step 2 (parallel): 0 -> 2 and 1 -> 3.
        if (N > 2) {
            cudaSetDevice(dev_[2]);
            const cudaStream_t s2 = (cudaStream_t) streams[2];
            cudaStreamWaitEvent(s2, (cudaEvent_t) ev_lready_[0], 0);
            cudaMemcpyPeerAsync(large_send_[2], dev_[2], large_send_[0], dev_[0], bytes_bf16, s2);
            unpack_bf16_to_f32_kernel<<<blocks, 256, 0, s2>>>(large_send_[2], dst[2] + off, len4);
            cudaEventRecord((cudaEvent_t) ev_ldone_[2], s2);
        }
        if (N > 3) {
            cudaSetDevice(dev_[3]);
            const cudaStream_t s3 = (cudaStream_t) streams[3];
            cudaStreamWaitEvent(s3, (cudaEvent_t) ev_lready_[1], 0);
            cudaMemcpyPeerAsync(large_send_[3], dev_[3], large_send_[1], dev_[1], bytes_bf16, s3);
            unpack_bf16_to_f32_kernel<<<blocks, 256, 0, s3>>>(large_send_[3], dst[3] + off, len4);
            cudaEventRecord((cudaEvent_t) ev_ldone_[3], s3);
        }
    }
    // Keep rank 0 ordered after peers finish reading large_send_[0] before any subsequent reuse,
    // and mark rank 0 done so a subsequent allreduce_ring waits on all ranks cleanly.
    cudaSetDevice(dev_[0]);
    const cudaStream_t s0 = (cudaStream_t) streams[0];
    for (int p = 1; p < N; ++p) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_ldone_[p], 0);
    cudaEventRecord((cudaEvent_t) ev_ldone_[0], s0);
    large_used_ = true;
    cudaSetDevice(prev);
}

void TpAllReduce::gather_rows_2d(const float* const* src, float* dst0, void* const* streams, int rows, int64_t shard_cols) {
    if (rows <= 0 || shard_cols <= 0) return;
    if ((shard_cols & 3) != 0) throw std::runtime_error("mistral5 tp_gather_rows_2d: unaligned shard_cols " + std::to_string(shard_cols));
    int prev = 0;
    cudaGetDevice(&prev);
    const int64_t shard4 = shard_cols >> 2;
    const int64_t full4 = shard4 * n_ranks_;
    const int64_t total4 = (int64_t) rows * shard4;
    const unsigned blocks = (unsigned) ((total4 + 255) / 256);

    for (int r = 0; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        const cudaStream_t st = (cudaStream_t) streams[r];
        tp_gather_2d_push_kernel<<<blocks, 256, 0, st>>>(
            reinterpret_cast<const float4*>(src[r]), reinterpret_cast<float4*>(dst0),
            rows, shard4, full4, (int64_t) r * shard4);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            cudaSetDevice(prev);
            throw std::runtime_error(std::string("mistral5 tp_gather_rows_2d: ") + cudaGetErrorString(e));
        }
        if (r > 0) cudaEventRecord((cudaEvent_t) ev_gather_[r], st);
    }

    cudaSetDevice(dev_[0]);
    const cudaStream_t s0 = (cudaStream_t) streams[0];
    for (int r = 1; r < n_ranks_; ++r) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_gather_[r], 0);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        cudaSetDevice(prev);
        throw std::runtime_error(std::string("mistral5 tp_gather_rows_2d wait: ") + cudaGetErrorString(e));
    }
    cudaSetDevice(prev);
}

void TpAllReduce::gather_table_rows_p2p(const uint8_t* const* rank_w, int64_t rows_per_rank, int64_t row_bytes, const int32_t* ids,
                                        int64_t k, uint8_t* dst, void* stream0) const {
    if (k <= 0) return;
    TablePtrs tab{};
    for (int r = 0; r < n_ranks_; ++r) tab.p[r] = rank_w[r];
    gather_table_rows_p2p_kernel<<<(unsigned) k, 256, 0, (cudaStream_t) stream0>>>(tab, n_ranks_, rows_per_rank, row_bytes, ids, k,
                                                                                   dst);
}

}  // namespace basalt::models::mistral5
