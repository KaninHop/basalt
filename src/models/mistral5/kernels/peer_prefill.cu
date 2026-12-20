// src/models/mistral5/kernels/peer_prefill.cu - GPU helpers for multi-peer-per-layer in-place MXFP8/MXFP4 prompt prefill.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

// Keeps only pairs owned by `owner_id` (0 = main card / staged RAM, 1..N = peer card owner_id - 1); others become -1.
__global__ void filter_owner_ids_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ owner,
                                        uint8_t owner_id, int32_t* __restrict__ out, int pairs) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int32_t e = ids[i];
    out[i] = (e >= 0 && owner[e] == owner_id) ? e : -1;
}

// Maps global expert ids to compact local peer indices (0..M-1) or -1 if not owned by this peer.
__global__ void map_local_ids_kernel(const int32_t* __restrict__ ids, const int16_t* __restrict__ local_map,
                                     int32_t* __restrict__ out, int pairs) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int32_t e = ids[i];
    out[i] = (e >= 0) ? (int32_t) local_map[e] : -1;
}

// Weighted latent sum over the slots owned by this device (ids[r*k + j] >= 0), preserving slot order.
// Output is [rows][width] FP32 (10x smaller than [rows][k][width]).
__global__ void weighted_sum_masked_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                           const int32_t* __restrict__ ids, int k, int width4, float* __restrict__ part) {
    const int r = (int) blockIdx.x;
    float4* o4 = reinterpret_cast<float4*>(part) + (size_t) r * width4;
    const int base = r * k;
    for (int i = (int) threadIdx.x; i < width4; i += blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < k; ++j) {
            if (ids[base + j] >= 0) {
                const float wj = w[base + j];
                const float4 ev = reinterpret_cast<const float4*>(e)[((size_t) (base + j)) * width4 + i];
                acc.x += wj * ev.x;
                acc.y += wj * ev.y;
                acc.z += wj * ev.z;
                acc.w += wj * ev.w;
            }
        }
        o4[i] = acc;
    }
}

__global__ void add_f32_inplace_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = dst[i];
    const float4 b = src[i];
    dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void weighted_sum_masked_bf16_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                const int32_t* __restrict__ ids, int k, int width4,
                                                uint16_t* __restrict__ part_bf16) {
    const int r = (int) blockIdx.x;
    uint2* o2 = reinterpret_cast<uint2*>(part_bf16) + (size_t) r * width4;
    const int base = r * k;
    for (int i = (int) threadIdx.x; i < width4; i += blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < k; ++j) {
            if (ids[base + j] >= 0) {
                const float wj = w[base + j];
                const float4 ev = reinterpret_cast<const float4*>(e)[((size_t) (base + j)) * width4 + i];
                acc.x += wj * ev.x;
                acc.y += wj * ev.y;
                acc.z += wj * ev.z;
                acc.w += wj * ev.w;
            }
        }
        const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(acc.x, acc.y));
        const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(acc.z, acc.w));
        o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

__global__ void add_bf16_to_f32_inplace_kernel(float4* __restrict__ dst, const uint2* __restrict__ src, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = dst[i];
    const uint2 u = src[i];
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    dst[i] = make_float4(a.x + lo.x, a.y + lo.y, a.z + hi.x, a.w + hi.y);
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_down_sync(0xffffffffu, v, m);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    v = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.f;
    if (warp == 0) {
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) v += __shfl_down_sync(0xffffffffu, v, m);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

// out[r] = rms(x[r]) * norm
__global__ void rms_norm_rows_kernel(const float* __restrict__ x, int width, const float* __restrict__ norm, float eps,
                                     float* __restrict__ out) {
    const int r = (int) blockIdx.x;
    const float* xr = x + (size_t) r * width;
    float* o = out + (size_t) r * width;
    float ss = 0.f;
    for (int i = (int) threadIdx.x; i < width; i += 256) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum_256(ss) / (float) width + eps);
    for (int i = (int) threadIdx.x; i < width; i += 256) o[i] = xr[i] * inv * norm[i];
}

}  // namespace

void filter_owner_ids(const int32_t* ids, const uint8_t* owner, uint8_t owner_id, int32_t* out, int pairs, void* stream) {
    if (pairs <= 0) return;
    const unsigned blocks = (unsigned) ((pairs + 255) / 256);
    filter_owner_ids_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(ids, owner, owner_id, out, pairs);
}

void map_local_ids(const int32_t* ids, const int16_t* local_map, int32_t* out, int pairs, void* stream) {
    if (pairs <= 0) return;
    const unsigned blocks = (unsigned) ((pairs + 255) / 256);
    map_local_ids_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(ids, local_map, out, pairs);
}

void weighted_sum_masked(const float* e, const float* w, const int32_t* ids, int rows, int k, int width, float* part,
                         void* stream) {
    if (rows <= 0 || width <= 0) return;
    weighted_sum_masked_kernel<<<(unsigned) rows, 192, 0, (cudaStream_t) stream>>>(e, w, ids, k, width >> 2, part);
}

void add_f32_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n >> 2;
    const unsigned blocks = (unsigned) ((n4 + 255) / 256);
    add_f32_inplace_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                      reinterpret_cast<const float4*>(src), n4);
}

void weighted_sum_masked_bf16(const float* e, const float* w, const int32_t* ids, int rows, int k, int width,
                              uint16_t* part_bf16, void* stream) {
    if (rows <= 0 || width <= 0) return;
    weighted_sum_masked_bf16_kernel<<<(unsigned) rows, 192, 0, (cudaStream_t) stream>>>(e, w, ids, k, width >> 2,
                                                                                        part_bf16);
}

void add_bf16_to_f32_inplace(float* dst, const uint16_t* src_bf16, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n >> 2;
    const unsigned blocks = (unsigned) ((n4 + 255) / 256);
    add_bf16_to_f32_inplace_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                              reinterpret_cast<const uint2*>(src_bf16), n4);
}

void rms_norm_rows(const float* x, int rows, int width, const float* norm, float eps, float* out, void* stream) {
    if (rows <= 0 || width <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, width, norm, eps, out);
}

void warm_peer_prefill_kernels() {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, filter_owner_ids_kernel);
    (void) cudaFuncGetAttributes(&fa, map_local_ids_kernel);
    (void) cudaFuncGetAttributes(&fa, weighted_sum_masked_kernel);
    (void) cudaFuncGetAttributes(&fa, add_f32_inplace_kernel);
    (void) cudaFuncGetAttributes(&fa, weighted_sum_masked_bf16_kernel);
    (void) cudaFuncGetAttributes(&fa, add_bf16_to_f32_inplace_kernel);
    (void) cudaFuncGetAttributes(&fa, rms_norm_rows_kernel);
    (void) cudaGetLastError();
}

}  // namespace basalt::models::mistral5
