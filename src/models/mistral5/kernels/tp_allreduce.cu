// src/models/mistral5/kernels/tp_allreduce.cu - N-rank (2..4) non-spinning P2P BF16-transport collectives
// for Mistral 5 TP=2/4.
#include "basalt/models/mistral5/tp_allreduce.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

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

// Half-warp (16-element block) Q8-16 P2P Ring AllReduce kernels (1.125 B/elem vs 2.0 B/elem BF16 = -43.75% PCIe traffic).
__device__ __forceinline__ int8_t q8_16_quant_halfwarp(float v, int lane, __half& out_hs) {
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 16));
    const __half hs = __float2half(amax * (1.0f / 127.0f));
    const float sc = __half2float(hs);
    const float inv = sc > 0.f ? (1.0f / sc) : 0.f;
    int qi = __float2int_rn(v * inv);
    qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
    out_hs = hs;
    return (int8_t) qi;
}

__global__ void pack_f32_to_q8_16_kernel(const float* __restrict__ local, const float* __restrict__ extra,
                                         int8_t* __restrict__ dst_q, __half* __restrict__ dst_s, int64_t n_blocks) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 4;
    if (blk >= n_blocks) return;
    const int lane = (int) (tid & 15);
    const int64_t idx = (blk << 4) + lane;
    float v = local[idx];
    if (extra) v += extra[idx];
    __half hs;
    dst_q[idx] = q8_16_quant_halfwarp(v, lane, hs);
    if (lane == 0) dst_s[blk] = hs;
}

__global__ void add_f32_q8_16_kernel(const float* __restrict__ local, const float* __restrict__ extra,
                                     const int8_t* __restrict__ recv_q, const __half* __restrict__ recv_s,
                                     int8_t* __restrict__ out_q, __half* __restrict__ out_s, int64_t n_blocks) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t blk = tid >> 4;
    if (blk >= n_blocks) return;
    const int lane = (int) (tid & 15);
    const int64_t idx = (blk << 4) + lane;
    float v = local[idx];
    if (extra) v += extra[idx];
    v += (float) recv_q[idx] * __half2float(recv_s[blk]);
    __half hs;
    out_q[idx] = q8_16_quant_halfwarp(v, lane, hs);
    if (lane == 0) out_s[blk] = hs;
}

// One grid per rank. Each y slice has its own Q8 payload followed by its scales.
// Pass the actual boundaries because the last 128-element groups may split unevenly.
struct RingChunks {
    int offset[TpAllReduce::kMaxRanks + 1];
};

__global__ void unpack_q8_16_to_f32_kernel(const uint8_t* __restrict__ src, float* __restrict__ out, RingChunks chunks) {
    const int c = blockIdx.y;
    const int start = chunks.offset[c];
    const int count = chunks.offset[c + 1] - start;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto* q = reinterpret_cast<const int8_t*>(src + start + start / 8);
    const auto* scales = reinterpret_cast<const __half*>(q + count);
    out[start + i] = (float) q[i] * __half2float(scales[i >> 4]);
}

struct TablePtrs {
    const uint8_t* p[TpAllReduce::kMaxRanks];
};

struct Float4Ptrs {
    const float4* p[TpAllReduce::kMaxRanks];
};

__global__ void tp_gather_2d_pull_kernel(Float4Ptrs srcs, float4* __restrict__ dst0,
                                         int rows, int n_ranks, int64_t shard4) {
    const int64_t full4 = shard4 * n_ranks;
    const int64_t total4 = (int64_t) rows * full4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t row = idx / full4;
    const int64_t col = idx - row * full4;
    const int r = (int) (col / shard4);
    const int64_t lcol = col - (int64_t) r * shard4;
    dst0[idx] = srcs.p[r][row * shard4 + lcol];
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
        const size_t ag_row_f = (size_t) (4096 + 512) / (size_t) n_ranks;
        const size_t ag_bytes = (size_t) 2 * (size_t) n_ranks * (size_t) kAgSliceRows * ag_row_f * sizeof(uint16_t);
        const size_t lse_o_bytes = (size_t) 2 * (size_t) kLseTileRows * (size_t) kSdsaMaxHeads * (size_t) kSdsaHeadDim * sizeof(float);
        const size_t lse_send_o_bytes = (size_t) 2 * (size_t) kLseTileRows * (size_t) kSdsaMaxHeads * (size_t) kSdsaHeadDim * sizeof(uint16_t);
        const size_t lse_ml_bytes = (size_t) 2 * (size_t) kLseTileRows * (size_t) kSdsaMaxHeads * sizeof(SdsaPart);
        if (cudaMalloc(&ag_buf_[r], ag_bytes) != cudaSuccess ||
            cudaMalloc(&lse_o_[r], lse_o_bytes) != cudaSuccess ||
            cudaMalloc(&lse_ml_[r], lse_ml_bytes) != cudaSuccess ||
            cudaMalloc(&lse_send_o_[r], lse_send_o_bytes) != cudaSuccess ||
            cudaMalloc(&lse_send_ml_[r], lse_ml_bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "out of device memory for TP Split-KV buffers on GPU " + std::to_string(dev_[r]);
            return false;
        }
        if (cudaEventCreateWithFlags((cudaEvent_t*) &ev_lready_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ldone_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_gather_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_p2r_[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sready_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sready_[r][1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sdone_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_sdone_[r][1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ag_ready_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ag_ready_[r][1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ag_done_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ag_done_[r][1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_lse_ready_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_lse_ready_[r][1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_lse_done_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_lse_done_[r][1], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "cannot create TP AllReduce events on GPU " + std::to_string(dev_[r]);
            return false;
        }
        if (r == 0 && cudaEventCreateWithFlags((cudaEvent_t*) &ev_r2p_, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "cannot create TP r2p event on GPU 0";
            return false;
        }
        if (cudaEventCreateWithFlags((cudaEvent_t*) &ev_argmax_ready_[r][0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_argmax_ready_[r][1], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "cannot create TP argmax ready events on GPU " + std::to_string(dev_[r]);
            return false;
        }
        if (r == 0) {
            const size_t am_bytes = (size_t) 2 * (size_t) kMaxRanks * (size_t) kArgmaxMaxRows * sizeof(uint64_t);
            if (cudaMalloc(&argmax_buf0_, am_bytes) != cudaSuccess ||
                cudaEventCreateWithFlags((cudaEvent_t*) &ev_argmax_done_[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags((cudaEvent_t*) &ev_argmax_done_[1], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(prev);
                destroy();
                err = "cannot allocate TP argmax staging on GPU 0";
                return false;
            }
        }
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithPriority((cudaStream_t*) &ar_st_[r], cudaStreamNonBlocking, prio_hi) != cudaSuccess ||
            cudaEventCreateWithFlags((cudaEvent_t*) &ev_ar_in_[r], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaSetDevice(prev);
            destroy();
            err = "cannot create TP priority AR stream/event on GPU " + std::to_string(dev_[r]);
            return false;
        }
    }
    small_step_ = 0;
    ag_step_ = 0;
    lse_step_ = 0;
    argmax_step_ = 0;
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
            if (ag_buf_[r]) cudaFree(ag_buf_[r]);
            if (lse_o_[r]) cudaFree(lse_o_[r]);
            if (lse_ml_[r]) cudaFree(lse_ml_[r]);
            if (lse_send_o_[r]) cudaFree(lse_send_o_[r]);
            if (lse_send_ml_[r]) cudaFree(lse_send_ml_[r]);
            if (ev_lready_[r]) cudaEventDestroy((cudaEvent_t) ev_lready_[r]);
            if (ev_ldone_[r]) cudaEventDestroy((cudaEvent_t) ev_ldone_[r]);
            if (ev_gather_[r]) cudaEventDestroy((cudaEvent_t) ev_gather_[r]);
            if (ev_p2r_[r]) cudaEventDestroy((cudaEvent_t) ev_p2r_[r]);
            if (r == 0 && ev_r2p_) {
                cudaEventDestroy((cudaEvent_t) ev_r2p_);
                ev_r2p_ = nullptr;
            }
            if (r == 0 && argmax_buf0_) {
                cudaFree(argmax_buf0_);
                argmax_buf0_ = nullptr;
            }
            for (int s = 0; s < 2; ++s) {
                if (ev_argmax_ready_[r][s]) cudaEventDestroy((cudaEvent_t) ev_argmax_ready_[r][s]);
                ev_argmax_ready_[r][s] = nullptr;
                if (r == 0 && ev_argmax_done_[s]) {
                    cudaEventDestroy((cudaEvent_t) ev_argmax_done_[s]);
                    ev_argmax_done_[s] = nullptr;
                }
            }
            if (ev_ar_in_[r]) {
                cudaEventDestroy((cudaEvent_t) ev_ar_in_[r]);
                ev_ar_in_[r] = nullptr;
            }
            if (ar_st_[r]) {
                cudaStreamDestroy((cudaStream_t) ar_st_[r]);
                ar_st_[r] = nullptr;
            }
            for (int s = 0; s < 2; ++s) {
                if (ev_sready_[r][s]) cudaEventDestroy((cudaEvent_t) ev_sready_[r][s]);
                if (ev_sdone_[r][s]) cudaEventDestroy((cudaEvent_t) ev_sdone_[r][s]);
                if (ev_ag_ready_[r][s]) cudaEventDestroy((cudaEvent_t) ev_ag_ready_[r][s]);
                if (ev_ag_done_[r][s]) cudaEventDestroy((cudaEvent_t) ev_ag_done_[r][s]);
                if (ev_lse_ready_[r][s]) cudaEventDestroy((cudaEvent_t) ev_lse_ready_[r][s]);
                if (ev_lse_done_[r][s]) cudaEventDestroy((cudaEvent_t) ev_lse_done_[r][s]);
                ev_sready_[r][s] = nullptr;
                ev_sdone_[r][s] = nullptr;
                ev_ag_ready_[r][s] = nullptr;
                ev_ag_done_[r][s] = nullptr;
                ev_lse_ready_[r][s] = nullptr;
                ev_lse_done_[r][s] = nullptr;
            }
        }
        small_buf_[r] = nullptr;
        large_send_[r] = nullptr;
        large_recv_[r] = nullptr;
        ag_buf_[r] = nullptr;
        lse_o_[r] = nullptr;
        lse_ml_[r] = nullptr;
        lse_send_o_[r] = nullptr;
        lse_send_ml_[r] = nullptr;
        ev_lready_[r] = nullptr;
        ev_ldone_[r] = nullptr;
        ev_gather_[r] = nullptr;
        ev_p2r_[r] = nullptr;
        dev_[r] = -1;
    }
    if (n_ranks_ > 0 && dev_[0] >= 0) {
        cudaSetDevice(dev_[0]);
        for (void* e : prof_evs_) cudaEventDestroy((cudaEvent_t) e);
    }
    prof_evs_.clear();
    prof_recs_.clear();
    prof_ev_used_ = 0;
    prof_ = nullptr;
    cudaSetDevice(prev);
    n_ranks_ = 0;
    ready_ = false;
    large_used_ = false;
}

void* TpAllReduce::prof_take_ev() {
    if (prof_ev_used_ >= prof_evs_.size()) {
        cudaEvent_t e = nullptr;
        cudaSetDevice(dev_[0]);
        cudaEventCreate(&e);
        prof_evs_.push_back(e);
    }
    return prof_evs_[prof_ev_used_++];
}

void TpAllReduce::flush_prof() {
    if (prof_recs_.empty()) return;
    auto dt = [](void* a, void* b) -> double {
        if (!a || !b) return 0.0;
        float ms = 0.f;
        cudaEventElapsedTime(&ms, (cudaEvent_t) a, (cudaEvent_t) b);
        return (double) ms;
    };
    for (const ProfRec& rec : prof_recs_) {
        if (!rec.bucket) continue;
        rec.bucket->wait_ldone_ms += dt(rec.ev[0], rec.ev[1]);
        rec.bucket->pack_ms += dt(rec.ev[1], rec.ev[2]);
        rec.bucket->rs_wait0_ms += dt(rec.ev[2], rec.ev[3]);
        rec.bucket->rs_body_ms += dt(rec.ev[3], rec.ev[4]);
        rec.bucket->ag_body_ms += dt(rec.ev[4], rec.ev[5]);
        rec.bucket->unpack_ms += dt(rec.ev[5], rec.ev[6]);
        rec.bucket->calls += 1;
    }
    prof_recs_.clear();
    prof_ev_used_ = 0;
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
    static const int64_t slice_floats = []() {
        int64_t v = (int64_t) kLargeSliceFloats;
        if (const char* e = std::getenv("MISTRAL5_TP_RING_SLICE")) {
            const int m = std::atoi(e);
            if (m > 0) v = (int64_t) m * 1024ll * 1024ll;
        }
        return std::clamp<int64_t>(v, 1024ll * 1024ll, (int64_t) kLargeSliceFloats);
    }();
    static const bool ring_push = []() {
        const char* e = std::getenv("MISTRAL5_TP_RING_PUSH");
        return e && std::atoi(e) != 0;
    }();
    static const bool ar_q8 = []() {
        const char* e = std::getenv("MISTRAL5_TP_AR_Q8");
        return !e || std::atoi(e) != 0;
    }();
    static const bool ar_prio = []() {
        const char* e = std::getenv("MISTRAL5_TP_AR_PRIO");
        return !e || std::atoi(e) != 0;
    }();

    int prev = 0;
    cudaGetDevice(&prev);
    const int N = n_ranks_;

    void* eff_st[kMaxRanks] = {};
    if (ar_prio) {
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            cudaEventRecord((cudaEvent_t) ev_ar_in_[r], (cudaStream_t) streams[r]);
            cudaStreamWaitEvent((cudaStream_t) ar_st_[r], (cudaEvent_t) ev_ar_in_[r], 0);
            eff_st[r] = ar_st_[r];
        }
    } else {
        for (int r = 0; r < N; ++r) eff_st[r] = streams[r];
    }

    for (int64_t off = 0; off < n; off += slice_floats) {
        const int64_t len = std::min<int64_t>(slice_floats, n - off);
        const bool use_q8 = ar_q8 && !ring_push && (len & 127) == 0 && len >= 128ll * N;
        if (use_q8) {
            int64_t c_off[kMaxRanks + 1];
            int64_t b_off[kMaxRanks + 1];
            c_off[0] = 0;
            for (int c = 1; c < N; ++c) c_off[c] = ((len * c / N) >> 7) << 7;
            c_off[N] = len;
            for (int c = 0; c <= N; ++c) b_off[c] = (c_off[c] * 9) >> 3;

            ProfRec rec{};
            const bool do_prof = (prof_ != nullptr);
            if (do_prof) {
                rec.bucket = prof_;
                cudaSetDevice(dev_[0]);
                rec.ev[0] = prof_take_ev();
                cudaEventRecord((cudaEvent_t) rec.ev[0], (cudaStream_t) eff_st[0]);
            }

            // Pack only chunk c=r (RS s=0 pulls c=src_r; RS s=0..N-2 overwrite all other chunks before read).
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) eff_st[r];
                if (off > 0 || large_used_) {
                    for (int p = 0; p < N; ++p)
                        if (p != r) cudaStreamWaitEvent(st, (cudaEvent_t) ev_ldone_[p], 0);
                }
                if (do_prof && r == 0) {
                    rec.ev[1] = prof_take_ev();
                    cudaEventRecord((cudaEvent_t) rec.ev[1], st);
                }
                uint8_t* sbase = reinterpret_cast<uint8_t*>(large_send_[r]);
                const int c = r;
                const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                if (clen > 0) {
                    const int64_t cblks = clen >> 4;
                    const unsigned blocks = (unsigned) ((cblks + 15) / 16);
                    int8_t* dq = reinterpret_cast<int8_t*>(sbase + b_off[c]);
                    __half* ds = reinterpret_cast<__half*>(sbase + b_off[c] + clen);
                    pack_f32_to_q8_16_kernel<<<blocks, 256, 0, st>>>(
                        local[r] + off + co, extra && extra[r] ? extra[r] + off + co : nullptr, dq, ds, cblks);
                }
                cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
                if (do_prof && r == 0) {
                    rec.ev[2] = prof_take_ev();
                    cudaEventRecord((cudaEvent_t) rec.ev[2], st);
                }
            }

            // Phase 1: Ring Reduce-Scatter (N - 1 steps, pull).
            for (int s = 0; s < N - 1; ++s) {
                for (int r = 0; r < N; ++r) {
                    const int src_r = (r + N - 1) % N;
                    const int c = (r - 1 - s + 2 * N) % N;
                    const int64_t bo = b_off[c], cbytes = b_off[c + 1] - bo;
                    if (cbytes <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                    if (do_prof && s == 0 && r == 0) {
                        rec.ev[3] = prof_take_ev();
                        cudaEventRecord((cudaEvent_t) rec.ev[3], st);
                    }
                    cudaMemcpyPeerAsync(reinterpret_cast<uint8_t*>(large_recv_[r]) + bo, dev_[r],
                                        reinterpret_cast<uint8_t*>(large_send_[src_r]) + bo, dev_[src_r],
                                        (size_t) cbytes, st);
                }
                for (int r = 0; r < N; ++r) {
                    const int c = (r - 1 - s + 2 * N) % N;
                    const int64_t co = c_off[c], clen = c_off[c + 1] - co, bo = b_off[c];
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    const int64_t cblks = clen >> 4;
                    const unsigned blocks = (unsigned) ((cblks + 15) / 16);
                    uint8_t* rbase = reinterpret_cast<uint8_t*>(large_recv_[r]) + bo;
                    uint8_t* sbase = reinterpret_cast<uint8_t*>(large_send_[r]) + bo;
                    add_f32_q8_16_kernel<<<blocks, 256, 0, st>>>(
                        local[r] + off + co, extra && extra[r] ? extra[r] + off + co : nullptr,
                        reinterpret_cast<const int8_t*>(rbase), reinterpret_cast<const __half*>(rbase + clen),
                        reinterpret_cast<int8_t*>(sbase), reinterpret_cast<__half*>(sbase + clen), cblks);
                    cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
                }
            }
            if (do_prof) {
                cudaSetDevice(dev_[0]);
                rec.ev[4] = prof_take_ev();
                cudaEventRecord((cudaEvent_t) rec.ev[4], (cudaStream_t) eff_st[0]);
            }

            // Phase 2: Ring All-Gather (N - 1 steps, pull).
            for (int s = 0; s < N - 1; ++s) {
                for (int r = 0; r < N; ++r) {
                    const int src_r = (r + N - 1) % N;
                    const int c = (r - s + 2 * N) % N;
                    const int64_t bo = b_off[c], cbytes = b_off[c + 1] - bo;
                    if (cbytes <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                    cudaMemcpyPeerAsync(reinterpret_cast<uint8_t*>(large_send_[r]) + bo, dev_[r],
                                        reinterpret_cast<uint8_t*>(large_send_[src_r]) + bo, dev_[src_r],
                                        (size_t) cbytes, st);
                }
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(dev_[r]);
                    cudaEventRecord((cudaEvent_t) ev_lready_[r], (cudaStream_t) eff_st[r]);
                }
            }
            if (do_prof) {
                cudaSetDevice(dev_[0]);
                rec.ev[5] = prof_take_ev();
                cudaEventRecord((cudaEvent_t) rec.ev[5], (cudaStream_t) eff_st[0]);
            }

            RingChunks chunks{};
            for (int c = 0; c <= N; ++c) chunks.offset[c] = (int) c_off[c];
            const unsigned max_count = (unsigned) ((len / 128 + N - 1) / N) * 128;
            const dim3 grid((max_count + 255) / 256, N);
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) eff_st[r];
                unpack_q8_16_to_f32_kernel<<<grid, 256, 0, st>>>(
                    reinterpret_cast<const uint8_t*>(large_send_[r]), out[r] + off, chunks);
                cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
                if (do_prof && r == 0) {
                    rec.ev[6] = prof_take_ev();
                    cudaEventRecord((cudaEvent_t) rec.ev[6], st);
                }
            }
            if (do_prof) prof_recs_.push_back(rec);
            large_used_ = true;
            continue;
        }
        // Split slice into N sub-chunks aligned to 4 floats.
        int64_t c_off[kMaxRanks + 1];
        c_off[0] = 0;
        for (int c = 1; c < N; ++c) c_off[c] = ((len * c / N) >> 2) << 2;
        c_off[N] = len;

        // Pack full slice to BF16 send buffer on each rank (wait for prior large call/slice reads before overwriting).
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            const cudaStream_t st = (cudaStream_t) eff_st[r];
            if (off > 0 || large_used_) {
                for (int p = 0; p < N; ++p)
                    if (p != r) cudaStreamWaitEvent(st, (cudaEvent_t) ev_ldone_[p], 0);
            }
            const int64_t len4 = len >> 2;
            const unsigned blocks = (unsigned) ((len4 + 255) / 256);
            pack_f32_to_bf16_kernel<<<blocks, 256, 0, st>>>(local[r] + off, extra && extra[r] ? extra[r] + off : nullptr,
                                                            large_send_[r], len4);
            if (!ring_push) cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
        }

        if (ring_push) {
            // Posted-write PUSH ring: source rank's DMA engine writes to next_r (no non-posted PCIe read stalls).
            // Phase 1: Ring Reduce-Scatter (N - 1 steps).
            for (int s = 0; s < N - 1; ++s) {
                for (int r = 0; r < N; ++r) {
                    const int next_r = (r + 1) % N;
                    const int c = (r - s + 2 * N) % N;
                    const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    cudaMemcpyPeerAsync(large_recv_[next_r] + co, dev_[next_r], large_send_[r] + co, dev_[r],
                                        (size_t) clen * sizeof(uint16_t), st);
                    cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
                }
                for (int r = 0; r < N; ++r) {
                    const int src_r = (r + N - 1) % N;
                    const int c_in = (r - 1 - s + 2 * N) % N;
                    const int64_t co = c_off[c_in], clen = c_off[c_in + 1] - co;
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                    const int64_t clen4 = clen >> 2;
                    const unsigned blocks = (unsigned) ((clen4 + 255) / 256);
                    init_f32_add_bf16_kernel<<<blocks, 256, 0, st>>>(
                        local[r] + off + co, extra && extra[r] ? extra[r] + off + co : nullptr, large_recv_[r] + co,
                        large_send_[r] + co, clen4);
                    if (s == N - 2) cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
                }
            }

            // Phase 2: Ring All-Gather (N - 1 steps) using posted-write PUSH into large_send_[next_r].
            for (int s = 0; s < N - 1; ++s) {
                for (int r = 0; r < N; ++r) {
                    const int next_r = (r + 1) % N;
                    const int src_r = (r + N - 1) % N;
                    const int c = (r + 1 - s + 2 * N) % N;
                    const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    // Ensure next_r finished Phase 1 reads/writes of large_send_[next_r] before first Phase 2 push.
                    if (s == 0) cudaStreamWaitEvent(st, (cudaEvent_t) ev_ldone_[next_r], 0);
                    else cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                    cudaMemcpyPeerAsync(large_send_[next_r] + co, dev_[next_r], large_send_[r] + co, dev_[r],
                                        (size_t) clen * sizeof(uint16_t), st);
                    cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
                }
            }

            // Unpack final BF16 slice into out[r] + off on all ranks.
            for (int r = 0; r < N; ++r) {
                const int src_r = (r + N - 1) % N;
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) eff_st[r];
                cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                const int64_t len4 = len >> 2;
                const unsigned blocks = (unsigned) ((len4 + 255) / 256);
                unpack_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(large_send_[r], out[r] + off, len4);
                cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
            }
        } else {
            // Phase 1: Ring Reduce-Scatter (N - 1 steps, pull).
            for (int s = 0; s < N - 1; ++s) {
                for (int r = 0; r < N; ++r) {
                    const int src_r = (r + N - 1) % N;
                    const int c = (r - 1 - s + 2 * N) % N;
                    const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                    cudaMemcpyPeerAsync(large_recv_[r] + co, dev_[r], large_send_[src_r] + co, dev_[src_r],
                                        (size_t) clen * sizeof(uint16_t), st);
                    cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
                }
                for (int r = 0; r < N; ++r) {
                    const int c = (r - 1 - s + 2 * N) % N;
                    const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    // Disjoint chunks across steps; ev_lready_ ring causality protects Phase 2 chunk reuse.
                    const int64_t clen4 = clen >> 2;
                    const unsigned blocks = (unsigned) ((clen4 + 255) / 256);
                    init_f32_add_bf16_kernel<<<blocks, 256, 0, st>>>(
                        local[r] + off + co, extra && extra[r] ? extra[r] + off + co : nullptr, large_recv_[r] + co,
                        large_send_[r] + co, clen4);
                    cudaEventRecord((cudaEvent_t) ev_lready_[r], st);
                }
            }

            // Phase 2: Ring All-Gather (N - 1 steps, pull) so every rank gets all N finalized chunks in large_send_[r].
            for (int s = 0; s < N - 1; ++s) {
                for (int r = 0; r < N; ++r) {
                    const int src_r = (r + N - 1) % N;
                    const int c = (r - s + 2 * N) % N;   // chunk finalized at src_r
                    const int64_t co = c_off[c], clen = c_off[c + 1] - co;
                    if (clen <= 0) continue;
                    cudaSetDevice(dev_[r]);
                    const cudaStream_t st = (cudaStream_t) eff_st[r];
                    cudaStreamWaitEvent(st, (cudaEvent_t) ev_lready_[src_r], 0);
                    cudaMemcpyPeerAsync(large_send_[r] + co, dev_[r], large_send_[src_r] + co, dev_[src_r],
                                        (size_t) clen * sizeof(uint16_t), st);
                    cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
                }
                for (int r = 0; r < N; ++r) {
                    cudaSetDevice(dev_[r]);
                    cudaEventRecord((cudaEvent_t) ev_lready_[r], (cudaStream_t) eff_st[r]);
                }
            }

            // Unpack final BF16 slice into out[r] + off on all ranks.
            for (int r = 0; r < N; ++r) {
                cudaSetDevice(dev_[r]);
                const cudaStream_t st = (cudaStream_t) eff_st[r];
                const int64_t len4 = len >> 2;
                const unsigned blocks = (unsigned) ((len4 + 255) / 256);
                unpack_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(large_send_[r], out[r] + off, len4);
                cudaEventRecord((cudaEvent_t) ev_ldone_[r], st);
            }
        }
        large_used_ = true;
    }
    if (ar_prio) {
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            cudaStreamWaitEvent((cudaStream_t) streams[r], (cudaEvent_t) ev_ldone_[r], 0);
        }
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

    for (int r = 1; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        cudaEventRecord((cudaEvent_t) ev_gather_[r], (cudaStream_t) streams[r]);
    }

    cudaSetDevice(dev_[0]);
    const cudaStream_t s0 = (cudaStream_t) streams[0];
    for (int r = 1; r < n_ranks_; ++r) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_gather_[r], 0);

    Float4Ptrs srcs{};
    for (int r = 0; r < n_ranks_; ++r) srcs.p[r] = reinterpret_cast<const float4*>(src[r]);
    const int64_t shard4 = shard_cols >> 2;
    const int64_t total4 = (int64_t) rows * shard4 * n_ranks_;
    const unsigned blocks = (unsigned) ((total4 + 255) / 256);
    tp_gather_2d_pull_kernel<<<blocks, 256, 0, s0>>>(srcs, reinterpret_cast<float4*>(dst0), rows, n_ranks_, shard4);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        cudaSetDevice(prev);
        throw std::runtime_error(std::string("mistral5 tp_gather_rows_2d: ") + cudaGetErrorString(e));
    }
    cudaSetDevice(prev);
}

namespace {

// Strict total order matching sampler.cu: larger finite value wins, lower global id wins ties, -inf/NaN -> 0.
__device__ __forceinline__ uint64_t tp_argmax_order_key(float v, int32_t id) {
    if (isnan(v) || v == -INFINITY) return 0ull;
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    const uint32_t ord = (b & 0x80000000u) != 0u ? ~b : (b ^ 0x80000000u);
    return ((uint64_t) ord << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}

__device__ __forceinline__ uint64_t tp_argmax_warp_max(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__global__ void __launch_bounds__(256) tp_shard_argmax_kernel(
    const float* __restrict__ src, uint64_t* __restrict__ dst_slot_r, int64_t shard4, int32_t id_base) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float4* s4 = reinterpret_cast<const float4*>(src) + (int64_t) row * shard4;
    uint64_t best = 0ull;
    for (int64_t i = tid; i < shard4; i += 256) {
        const float4 v = s4[i];
        const int32_t base = id_base + (int32_t) (i << 2);
        const uint64_t k0 = tp_argmax_order_key(v.x, base);
        if (k0 > best) best = k0;
        const uint64_t k1 = tp_argmax_order_key(v.y, base + 1);
        if (k1 > best) best = k1;
        const uint64_t k2 = tp_argmax_order_key(v.z, base + 2);
        if (k2 > best) best = k2;
        const uint64_t k3 = tp_argmax_order_key(v.w, base + 3);
        if (k3 > best) best = k3;
    }
    best = tp_argmax_warp_max(best);
    __shared__ uint64_t s_warp[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp[warp] = best;
    __syncthreads();
    if (warp == 0) {
        uint64_t wv = lane < 8 ? s_warp[lane] : 0ull;
        wv = tp_argmax_warp_max(wv);
        if (lane == 0) dst_slot_r[row] = wv;
    }
}

__global__ void __launch_bounds__(32) tp_merge_argmax_kernel(
    const uint64_t* __restrict__ slot_base, int32_t* __restrict__ picks_out, int rows, int n_ranks, int stride) {
    const int row = (int) blockIdx.x * 32 + (int) threadIdx.x;
    if (row >= rows) return;
    uint64_t best = 0ull;
    for (int r = 0; r < n_ranks; ++r) {
        const uint64_t k = slot_base[(size_t) r * (size_t) stride + (size_t) row];
        if (k > best) best = k;
    }
    picks_out[row] = (best == 0ull) ? 0 : (int32_t) (0xffffffffu - (uint32_t) best);
}

}  // namespace

void TpAllReduce::argmax_sharded(const float* const* src, int32_t* picks_out0, void* const* streams, int rows, int64_t shard_cols) {
    if (rows <= 0 || shard_cols <= 0) return;
    if ((shard_cols & 3) != 0)
        throw std::runtime_error("mistral5 tp_argmax_sharded: unaligned shard_cols " + std::to_string(shard_cols));
    if (rows > kArgmaxMaxRows)
        throw std::runtime_error("mistral5 tp_argmax_sharded: rows " + std::to_string(rows) + " exceeds " +
                                 std::to_string(kArgmaxMaxRows));
    int prev = 0;
    cudaGetDevice(&prev);
    const int slot = (int) (argmax_step_++ & 1);
    const int64_t shard4 = shard_cols >> 2;
    uint64_t* slot_base = argmax_buf0_ + (size_t) slot * (size_t) kMaxRanks * (size_t) kArgmaxMaxRows;

    for (int r = 0; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        const cudaStream_t st = (cudaStream_t) streams[r];
        cudaStreamWaitEvent(st, (cudaEvent_t) ev_argmax_done_[slot], 0);
        uint64_t* dst_slot_r = slot_base + (size_t) r * (size_t) kArgmaxMaxRows;
        tp_shard_argmax_kernel<<<(unsigned) rows, 256, 0, st>>>(src[r], dst_slot_r, shard4, (int32_t) (r * shard_cols));
        if (r >= 1) cudaEventRecord((cudaEvent_t) ev_argmax_ready_[r][slot], st);
    }

    cudaSetDevice(dev_[0]);
    const cudaStream_t s0 = (cudaStream_t) streams[0];
    for (int r = 1; r < n_ranks_; ++r) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_argmax_ready_[r][slot], 0);
    tp_merge_argmax_kernel<<<(unsigned) ((rows + 31) / 32), 32, 0, s0>>>(slot_base, picks_out0, rows, n_ranks_, kArgmaxMaxRows);
    cudaEventRecord((cudaEvent_t) ev_argmax_done_[slot], s0);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        cudaSetDevice(prev);
        throw std::runtime_error(std::string("mistral5 tp_argmax_sharded: ") + cudaGetErrorString(e));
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

namespace {

// Packs local [rows][qh] (stride ld_q) and [rows][iqh] (stride iqh) to BF16 and pushes to all peers' ag_buf slots.
__global__ void tp_ag_push_q_iq_kernel(const float* __restrict__ q_loc, int64_t ld_q, const float* __restrict__ iq_loc,
                                       PeerPtrs dsts, int n_peers, int rows, int64_t qh4, int64_t iqh4) {
    const int64_t w4 = qh4 + iqh4;
    const int64_t total4 = (int64_t) rows * w4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t row = idx / w4;
    const int64_t col = idx - row * w4;
    float4 v;
    if (col < qh4) v = reinterpret_cast<const float4*>(q_loc + row * ld_q)[col];
    else v = reinterpret_cast<const float4*>(iq_loc + row * (iqh4 << 2))[col - qh4];
    const uint2 packed = f4_to_bf16x4(v);
#pragma unroll
    for (int k = 0; k < TpAllReduce::kMaxRanks - 1; ++k) {
        if (k < n_peers) reinterpret_cast<uint2*>(dsts.p[k])[idx] = packed;
    }
}

// Unpacks all ranks' Q and idx_q into contiguous [rows][N*qh] and [rows][N*iqh] on each rank (self read directly in FP32).
__global__ void tp_ag_unpack_q_iq_kernel(const float* __restrict__ q_loc, int64_t ld_q, const float* __restrict__ iq_loc,
                                         PeerPtrs srcs, int my_rank, int n_ranks, int rows, int64_t qh4, int64_t iqh4,
                                         float* __restrict__ q_full, float* __restrict__ iq_full) {
    const int64_t w4 = qh4 + iqh4;
    const int64_t total4 = (int64_t) rows * (int64_t) n_ranks * w4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t row_w4 = (int64_t) n_ranks * w4;
    const int64_t row = idx / row_w4;
    const int64_t rem = idx - row * row_w4;
    const int s = (int) (rem / w4);
    const int64_t col = rem - (int64_t) s * w4;
    float4 v;
    if (s == my_rank) {
        if (col < qh4) v = reinterpret_cast<const float4*>(q_loc + row * ld_q)[col];
        else v = reinterpret_cast<const float4*>(iq_loc + row * (iqh4 << 2))[col - qh4];
    } else {
        v = bf16x4_to_f4(reinterpret_cast<const uint2*>(srcs.p[s])[row * w4 + col]);
    }
    if (col < qh4) {
        reinterpret_cast<float4*>(q_full)[row * ((int64_t) n_ranks * qh4) + (int64_t) s * qh4 + col] = v;
    } else {
        reinterpret_cast<float4*>(iq_full)[row * ((int64_t) n_ranks * iqh4) + (int64_t) s * iqh4 + (col - qh4)] = v;
    }
}

struct LseDstPtrs {
    float* o[TpAllReduce::kMaxRanks];
    SdsaPart* ml[TpAllReduce::kMaxRanks];
};

// Pushes each destination peer p's h_per Q-heads of part_o (FP32 or BF16 transport) and FP32 part_ml.
template <bool Bf16>
__global__ void tp_lse_push_kernel(const float* __restrict__ part_o, const SdsaPart* __restrict__ part_ml,
                                   LseDstPtrs dsts, int my_rank, int n_ranks, int rows, int h_per) {
    const int64_t full_h = (int64_t) n_ranks * h_per;
    const int64_t hd4 = kSdsaHeadDim >> 2;
    const int64_t total4 = (int64_t) rows * full_h * hd4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t d4 = idx % hd4;
    const int64_t rh = idx / hd4;
    const int64_t h = rh % full_h;
    const int64_t row = rh / full_h;
    const int dst_r = (int) (h / h_per);
    if (dst_r == my_rank) return;
    const int64_t hl = h - (int64_t) dst_r * h_per;
    const int64_t dst_idx = (row * h_per + hl) * hd4 + d4;
    if constexpr (Bf16) {
        reinterpret_cast<uint2*>(dsts.o[dst_r])[dst_idx] = f4_to_bf16x4(reinterpret_cast<const float4*>(part_o)[idx]);
    } else {
        reinterpret_cast<float4*>(dsts.o[dst_r])[dst_idx] = reinterpret_cast<const float4*>(part_o)[idx];
    }
    if (d4 == 0) dsts.ml[dst_r][row * h_per + hl] = part_ml[rh];
}

template <bool Q8, bool Rotate, bool Bf16>
__global__ void __launch_bounds__(256) tp_lse_merge_kernel(
    const float* __restrict__ self_o, const SdsaPart* __restrict__ self_ml,
    LseDstPtrs srcs, int my_rank, int n_ranks, int h_per, int64_t sender_o_stride, int64_t sender_ml_stride,
    float* __restrict__ out_f32, ::basalt::kernels::Q81Fm* __restrict__ out_q8) {
    const int hl = (int) blockIdx.x, row = (int) blockIdx.y, d = (int) threadIdx.x;
    const int full_h = n_ranks * h_per;
    const int gh = my_rank * h_per + hl;
    __shared__ float s_w[TpAllReduce::kMaxRanks];
    __shared__ float s_L;
    if (d == 0) {
        float m_arr[TpAllReduce::kMaxRanks];
        float l_arr[TpAllReduce::kMaxRanks];
        float M = -INFINITY;
        for (int s = 0; s < n_ranks; ++s) {
            const SdsaPart ml = (s == my_rank)
                                    ? self_ml[(size_t) row * full_h + gh]
                                    : srcs.ml[s][row * h_per + hl];
            m_arr[s] = ml.m;
            l_arr[s] = ml.l;
            M = fmaxf(M, ml.m);
        }
        float L = 0.f;
        for (int s = 0; s < n_ranks; ++s) {
            const float w = (M == -INFINITY || m_arr[s] == -INFINITY) ? 0.f : (l_arr[s] * expf(m_arr[s] - M));
            s_w[s] = w;
            L += w;
        }
        s_L = L;
    }
    __syncthreads();
    const float L = s_L;
    float O = 0.f;
    for (int s = 0; s < n_ranks; ++s) {
        const float w = s_w[s];
        if (w == 0.f) continue;
        float v;
        if (s == my_rank) {
            v = self_o[((size_t) row * full_h + gh) * kSdsaHeadDim + d];
        } else if constexpr (Bf16) {
            const uint16_t* bo = reinterpret_cast<const uint16_t*>(srcs.o[s]);
            v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bo[((size_t) row * h_per + hl) * kSdsaHeadDim + d]));
        } else {
            v = srcs.o[s][((size_t) row * h_per + hl) * kSdsaHeadDim + d];
        }
        O += v * w;
    }
    float val = L > 0.f ? (O / L) : 0.f;
    if constexpr (Rotate) {
        __shared__ float xs[kSdsaHeadDim];
        val = ::basalt::kernels::kv4_hadamard256(val, xs, d);
    }
    if constexpr (Q8) {
        const size_t blk_idx = ((size_t) row * h_per + hl) * (kSdsaHeadDim / 32) + (size_t) (d >> 5);
        ::basalt::kernels::q8_1_store_fm(val, out_q8, blk_idx, d & 31);
    } else {
        out_f32[((size_t) row * h_per + hl) * kSdsaHeadDim + d] = val;
    }
    (void) sender_o_stride;
    (void) sender_ml_stride;
}

__global__ void tp_ag_pack_local_kernel(const float* __restrict__ q_loc, int64_t ld_q, const float* __restrict__ iq_loc,
                                        uint16_t* __restrict__ dst_self, int rows, int64_t qh4, int64_t iqh4) {
    const int64_t w4 = qh4 + iqh4;
    const int64_t total4 = (int64_t) rows * w4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t row = idx / w4;
    const int64_t col = idx - row * w4;
    float4 v;
    if (col < qh4) v = reinterpret_cast<const float4*>(q_loc + row * ld_q)[col];
    else v = reinterpret_cast<const float4*>(iq_loc + row * (iqh4 << 2))[col - qh4];
    reinterpret_cast<uint2*>(dst_self)[idx] = f4_to_bf16x4(v);
}

__global__ void tp_lse_pack_local_kernel(const float* __restrict__ part_o, const SdsaPart* __restrict__ part_ml,
                                         uint16_t* __restrict__ send_o, SdsaPart* __restrict__ send_ml,
                                         int my_rank, int n_ranks, int rows, int h_per,
                                         int64_t o_peer_stride_u2, int64_t ml_peer_stride) {
    const int64_t full_h = (int64_t) n_ranks * h_per;
    const int64_t hd4 = kSdsaHeadDim >> 2;
    const int64_t total4 = (int64_t) rows * full_h * hd4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int64_t d4 = idx % hd4;
    const int64_t rh = idx / hd4;
    const int64_t h = rh % full_h;
    const int64_t row = rh / full_h;
    const int dst_r = (int) (h / h_per);
    if (dst_r == my_rank) return;
    const int64_t hl = h - (int64_t) dst_r * h_per;
    const int64_t dst_idx = (row * h_per + hl) * hd4 + d4;
    reinterpret_cast<uint2*>(send_o)[(int64_t) dst_r * o_peer_stride_u2 + dst_idx] =
        f4_to_bf16x4(reinterpret_cast<const float4*>(part_o)[idx]);
    if (d4 == 0) send_ml[(int64_t) dst_r * ml_peer_stride + row * h_per + hl] = part_ml[rh];
}

bool tp_ce_sdsa_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("MISTRAL5_TP_CE_SDSA");
        return e && std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace

void TpAllReduce::allgather_q_iq(const float* const* q_local, int64_t ld_q, const float* const* iq_local,
                                 float* const* q_full, float* const* iq_full, void* const* streams,
                                 int rows, int64_t qh, int64_t iqh) {
    if (rows <= 0 || n_ranks_ < 2) return;
    if ((qh & 3) != 0 || (iqh & 3) != 0 || (ld_q & 3) != 0)
        throw std::runtime_error("mistral5 tp_allgather_q_iq: unaligned widths");
    int prev = 0;
    cudaGetDevice(&prev);
    const int N = n_ranks_;
    const int64_t qh4 = qh >> 2, iqh4 = iqh >> 2, w4 = qh4 + iqh4;
    const size_t ag_row_f = (size_t) (4096 + 512) / (size_t) N;
    const size_t slot_stride = (size_t) N * (size_t) kAgSliceRows * ag_row_f;
    const size_t sender_stride = (size_t) kAgSliceRows * ag_row_f;
    const bool use_ce = tp_ce_sdsa_enabled() && rows >= 128;

    for (int r0 = 0; r0 < rows; r0 += kAgSliceRows) {
        const int n = std::min(kAgSliceRows, rows - r0);
        const uint64_t step = ag_step_++;
        const int slot = (int) (step & 1u);
        const size_t slot_off = (size_t) slot * slot_stride;
        const int64_t push4 = (int64_t) n * w4;
        const unsigned pblocks = (unsigned) ((push4 + 255) / 256);
        const int64_t unp4 = (int64_t) n * (int64_t) N * w4;
        const unsigned ublocks = (unsigned) ((unp4 + 255) / 256);
        const size_t pull_bytes = (size_t) n * (size_t) (qh + iqh) * sizeof(uint16_t);

        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            const cudaStream_t st = (cudaStream_t) streams[r];
            if (step >= 2) {
                for (int p = 0; p < N; ++p)
                    if (p != r) cudaStreamWaitEvent(st, (cudaEvent_t) ev_ag_done_[p][slot], 0);
            }
            if (use_ce) {
                tp_ag_pack_local_kernel<<<pblocks, 256, 0, st>>>(
                    q_local[r] + (size_t) r0 * ld_q, ld_q, iq_local[r] + (size_t) r0 * iqh,
                    ag_buf_[r] + slot_off + (size_t) r * sender_stride, n, qh4, iqh4);
            } else {
                PeerPtrs dsts{};
                int k = 0;
                for (int p = 0; p < N; ++p)
                    if (p != r) dsts.p[k++] = ag_buf_[p] + slot_off + (size_t) r * sender_stride;
                tp_ag_push_q_iq_kernel<<<pblocks, 256, 0, st>>>(
                    q_local[r] + (size_t) r0 * ld_q, ld_q, iq_local[r] + (size_t) r0 * iqh,
                    dsts, N - 1, n, qh4, iqh4);
            }
            cudaEventRecord((cudaEvent_t) ev_ag_ready_[r][slot], st);
        }

        for (int r = 0; r < N; ++r) {
            cudaSetDevice(dev_[r]);
            const cudaStream_t st = (cudaStream_t) streams[r];
            PeerPtrs srcs{};
            for (int s = 0; s < N; ++s) {
                if (s != r) {
                    cudaStreamWaitEvent(st, (cudaEvent_t) ev_ag_ready_[s][slot], 0);
                    srcs.p[s] = ag_buf_[r] + slot_off + (size_t) s * sender_stride;
                    if (use_ce) {
                        cudaMemcpyPeerAsync(srcs.p[s], dev_[r],
                                            ag_buf_[s] + slot_off + (size_t) s * sender_stride, dev_[s],
                                            pull_bytes, st);
                    }
                }
            }
            tp_ag_unpack_q_iq_kernel<<<ublocks, 256, 0, st>>>(
                q_local[r] + (size_t) r0 * ld_q, ld_q, iq_local[r] + (size_t) r0 * iqh,
                srcs, r, N, n, qh4, iqh4,
                q_full[r] + (size_t) r0 * (N * qh), iq_full[r] + (size_t) r0 * (N * iqh));
            cudaEventRecord((cudaEvent_t) ev_ag_done_[r][slot], st);
        }
    }
    cudaSetDevice(prev);
}

void TpAllReduce::lse_reduce_scatter(const float* const* part_o, const SdsaPart* const* part_ml,
                                     float* const* out_f32, void* const* out_q8, void* const* streams,
                                     int rows, int heads, bool use_q8, bool rotate_nvfp4) {
    if (rows <= 0 || n_ranks_ < 2) return;
    if (rows > kLseTileRows || heads % n_ranks_ != 0)
        throw std::runtime_error("mistral5 tp_lse_reduce_scatter: invalid rows or heads");
    int prev = 0;
    cudaGetDevice(&prev);
    const int N = n_ranks_;
    const int h_per = heads / N;
    const uint64_t step = lse_step_++;
    const int slot = (int) (step & 1u);
    const size_t o_slot_stride = (size_t) kLseTileRows * (size_t) kSdsaMaxHeads * (size_t) kSdsaHeadDim;
    const size_t ml_slot_stride = (size_t) kLseTileRows * (size_t) kSdsaMaxHeads;
    const size_t o_sender_stride = (size_t) kLseTileRows * (size_t) h_per * (size_t) kSdsaHeadDim;
    const size_t ml_sender_stride = (size_t) kLseTileRows * (size_t) h_per;
    const int64_t total4 = (int64_t) rows * heads * (kSdsaHeadDim >> 2);
    const unsigned pblocks = (unsigned) ((total4 + 255) / 256);

    static const bool lse_bf16 = []() {
        const char* e = std::getenv("MISTRAL5_TP_LSE_BF16");
        return !e || std::atoi(e) != 0;
    }();
    const bool use_ce = tp_ce_sdsa_enabled() && lse_bf16 && rows >= 128;
    const size_t o_send_peer_stride = o_sender_stride;
    const size_t o_send_slot_stride = (size_t) N * o_send_peer_stride;
    const size_t o_pull_bytes = (size_t) rows * (size_t) h_per * (size_t) kSdsaHeadDim * sizeof(uint16_t);
    const size_t ml_pull_bytes = (size_t) rows * (size_t) h_per * sizeof(SdsaPart);

    for (int r = 0; r < N; ++r) {
        cudaSetDevice(dev_[r]);
        const cudaStream_t st = (cudaStream_t) streams[r];
        if (step >= 2) {
            for (int p = 0; p < N; ++p)
                if (p != r) cudaStreamWaitEvent(st, (cudaEvent_t) ev_lse_done_[p][slot], 0);
        }
        if (use_ce) {
            tp_lse_pack_local_kernel<<<pblocks, 256, 0, st>>>(
                part_o[r], part_ml[r],
                lse_send_o_[r] + (size_t) slot * o_send_slot_stride,
                lse_send_ml_[r] + (size_t) slot * ml_slot_stride,
                r, N, rows, h_per, (int64_t) (o_send_peer_stride >> 2), (int64_t) ml_sender_stride);
        } else {
            LseDstPtrs dsts{};
            for (int p = 0; p < N; ++p) {
                if (p != r) {
                    dsts.o[p] = lse_o_[p] + (size_t) slot * o_slot_stride + (size_t) r * o_sender_stride;
                    dsts.ml[p] = lse_ml_[p] + (size_t) slot * ml_slot_stride + (size_t) r * ml_sender_stride;
                }
            }
            if (lse_bf16) tp_lse_push_kernel<true><<<pblocks, 256, 0, st>>>(part_o[r], part_ml[r], dsts, r, N, rows, h_per);
            else tp_lse_push_kernel<false><<<pblocks, 256, 0, st>>>(part_o[r], part_ml[r], dsts, r, N, rows, h_per);
        }
        cudaEventRecord((cudaEvent_t) ev_lse_ready_[r][slot], st);
    }

    const dim3 mgrid((unsigned) h_per, (unsigned) rows);
    for (int p = 0; p < N; ++p) {
        cudaSetDevice(dev_[p]);
        const cudaStream_t st = (cudaStream_t) streams[p];
        LseDstPtrs srcs{};
        for (int s = 0; s < N; ++s) {
            if (s != p) {
                cudaStreamWaitEvent(st, (cudaEvent_t) ev_lse_ready_[s][slot], 0);
                srcs.o[s] = lse_o_[p] + (size_t) slot * o_slot_stride + (size_t) s * o_sender_stride;
                srcs.ml[s] = lse_ml_[p] + (size_t) slot * ml_slot_stride + (size_t) s * ml_sender_stride;
                if (use_ce) {
                    cudaMemcpyPeerAsync(srcs.o[s], dev_[p],
                                        lse_send_o_[s] + (size_t) slot * o_send_slot_stride + (size_t) p * o_send_peer_stride,
                                        dev_[s], o_pull_bytes, st);
                    cudaMemcpyPeerAsync(srcs.ml[s], dev_[p],
                                        lse_send_ml_[s] + (size_t) slot * ml_slot_stride + (size_t) p * ml_sender_stride,
                                        dev_[s], ml_pull_bytes, st);
                }
            }
        }
        auto* f32 = out_f32 ? out_f32[p] : nullptr;
        auto* q8 = out_q8 ? static_cast<::basalt::kernels::Q81Fm*>(out_q8[p]) : nullptr;
        const auto launch = [&](auto q8_tag, auto rot_tag) {
            constexpr bool Q = decltype(q8_tag)::value;
            constexpr bool R = decltype(rot_tag)::value;
            if (lse_bf16)
                tp_lse_merge_kernel<Q, R, true><<<mgrid, 256, 0, st>>>(
                    part_o[p], part_ml[p], srcs, p, N, h_per, (int64_t) o_sender_stride, (int64_t) ml_sender_stride, f32, q8);
            else
                tp_lse_merge_kernel<Q, R, false><<<mgrid, 256, 0, st>>>(
                    part_o[p], part_ml[p], srcs, p, N, h_per, (int64_t) o_sender_stride, (int64_t) ml_sender_stride, f32, q8);
        };
        if (use_q8) {
            if (rotate_nvfp4) launch(std::true_type{}, std::true_type{});
            else launch(std::true_type{}, std::false_type{});
        } else {
            if (rotate_nvfp4) launch(std::false_type{}, std::true_type{});
            else launch(std::false_type{}, std::false_type{});
        }
        cudaEventRecord((cudaEvent_t) ev_lse_done_[p][slot], st);
    }
    cudaSetDevice(prev);
}

void TpAllReduce::sync_peers_to_rank0(void* const* streams) {
    int prev = 0;
    cudaGetDevice(&prev);
    for (int r = 1; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        cudaEventRecord((cudaEvent_t) ev_p2r_[r], (cudaStream_t) streams[r]);
    }
    cudaSetDevice(dev_[0]);
    const cudaStream_t s0 = (cudaStream_t) streams[0];
    for (int r = 1; r < n_ranks_; ++r) cudaStreamWaitEvent(s0, (cudaEvent_t) ev_p2r_[r], 0);
    cudaSetDevice(prev);
}

void TpAllReduce::sync_rank0_to_peers(void* const* streams) {
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_[0]);
    cudaEventRecord((cudaEvent_t) ev_r2p_, (cudaStream_t) streams[0]);
    for (int r = 1; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        cudaStreamWaitEvent((cudaStream_t) streams[r], (cudaEvent_t) ev_r2p_, 0);
    }
    cudaSetDevice(prev);
}

void TpAllReduce::warm_kernels() {
    if (n_ranks_ < 2) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaFuncAttributes fa{};
    for (int r = 0; r < n_ranks_; ++r) {
        cudaSetDevice(dev_[r]);
        (void) cudaFuncGetAttributes(&fa, tp_push_bf16_all_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_sum_bf16_all_kernel);
        (void) cudaFuncGetAttributes(&fa, pack_f32_to_bf16_kernel);
        (void) cudaFuncGetAttributes(&fa, unpack_bf16_to_f32_kernel);
        (void) cudaFuncGetAttributes(&fa, init_f32_add_bf16_kernel);
        (void) cudaFuncGetAttributes(&fa, pack_f32_to_q8_16_kernel);
        (void) cudaFuncGetAttributes(&fa, add_f32_q8_16_kernel);
        (void) cudaFuncGetAttributes(&fa, unpack_q8_16_to_f32_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_gather_2d_pull_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_shard_argmax_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_merge_argmax_kernel);
        (void) cudaFuncGetAttributes(&fa, gather_table_rows_p2p_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_ag_push_q_iq_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_ag_pack_local_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_ag_unpack_q_iq_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_lse_pack_local_kernel);
        (void) cudaFuncGetAttributes(&fa, tp_lse_push_kernel<false>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_push_kernel<true>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<false, false, false>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<false, false, true>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<false, true, false>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<false, true, true>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<true, false, false>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<true, false, true>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<true, true, false>);
        (void) cudaFuncGetAttributes(&fa, tp_lse_merge_kernel<true, true, true>);
        (void) cudaGetLastError();
    }
    cudaSetDevice(prev);
}

}  // namespace basalt::models::mistral5
