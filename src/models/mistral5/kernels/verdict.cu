// src/models/mistral5/kernels/verdict.cu - exact FP32 CUDA kernels for Verdict-Nano adapter hooks.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

namespace {

inline void check_v(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__global__ void verdict_rms_streams_kernel(const float* __restrict__ streams, int E, float eps,
                                           float* __restrict__ out_3E, const uint8_t* __restrict__ mask) {
    const int s = blockIdx.x;     // 0..2
    const int row = blockIdx.y;
    if (mask && !mask[row]) return;
    const float* src = streams + ((size_t) row * kStreams + (size_t) s) * (size_t) E;
    float* dst = out_3E + ((size_t) row * kStreams + (size_t) s) * (size_t) E;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float v = src[c];
        ss += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum_256(ss) / (float) E + eps);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        dst[c] = src[c] * inv;
    }
}

__global__ void verdict_lora_a_kernel(const float* __restrict__ x, const float* __restrict__ A,
                                      int in_dim, int rank, float* __restrict__ tmp, bool accum,
                                      const uint8_t* __restrict__ mask) {
    const int k = blockIdx.x;
    const int row = blockIdx.y;
    if (mask && !mask[row]) return;
    const float* xr = x + (size_t) row * (size_t) in_dim;
    const float* ar = A + (size_t) k * (size_t) in_dim;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < in_dim; j += blockDim.x) {
        acc += ar[j] * xr[j];
    }
    const float dot = block_reduce_sum_256(acc);
    if (threadIdx.x == 0) {
        float& dst = tmp[(size_t) row * (size_t) rank + (size_t) k];
        dst = accum ? (dst + dot) : dot;
    }
}

__global__ void verdict_lora_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ B,
                                          int out_dim, int rank, float scale, float* __restrict__ y,
                                          int64_t ld_y, const uint8_t* __restrict__ mask) {
    const int row = blockIdx.y;
    if (mask && !mask[row]) return;
    extern __shared__ float tmp_s[];
    for (int k = threadIdx.x; k < rank; k += blockDim.x) {
        tmp_s[k] = tmp[(size_t) row * (size_t) rank + (size_t) k];
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= out_dim) return;
    const float* br = B + (size_t) j * (size_t) rank;
    float acc = 0.0f;
    for (int k = 0; k < rank; ++k) {
        acc += br[k] * tmp_s[k];
    }
    y[(size_t) row * (size_t) ld_y + (size_t) j] += scale * acc;
}

__global__ void verdict_head_mask_kernel(int V, float* __restrict__ logits, const uint8_t* __restrict__ mask) {
    const int row = blockIdx.y;
    if (mask && !mask[row]) return;
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) logits[(size_t) row * (size_t) V + (size_t) v] = -1e30f;
}

__global__ void verdict_head_score_kernel(const float* __restrict__ hn, const float* __restrict__ head,
                                          const int32_t* __restrict__ letters, int E, int V,
                                          float* __restrict__ logits, const uint8_t* __restrict__ mask) {
    const int i = blockIdx.x;
    const int row = blockIdx.y;
    if (mask && !mask[row]) return;
    const float* hr = hn + (size_t) row * (size_t) E;
    const float* wr = head + (size_t) i * (size_t) E;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        acc += wr[c] * hr[c];
    }
    const float dot = block_reduce_sum_256(acc);
    if (threadIdx.x == 0) {
        logits[(size_t) row * (size_t) V + (size_t) letters[i]] = dot;
    }
}

}  // namespace

void verdict_rms_streams(const float* streams, int rows, int E, float eps, float* out_3E, const uint8_t* mask,
                         void* stream) {
    if (rows <= 0 || E <= 0) return;
    verdict_rms_streams_kernel<<<dim3(kStreams, rows), 256, 0, (cudaStream_t) stream>>>(streams, E, eps, out_3E, mask);
    check_v("verdict_rms_streams");
}

void verdict_lora_a(const float* x, const float* A, int rows, int in_dim, int rank, float* tmp, bool accum,
                    const uint8_t* mask, void* stream) {
    if (rows <= 0 || in_dim <= 0 || rank <= 0) return;
    verdict_lora_a_kernel<<<dim3(rank, rows), 256, 0, (cudaStream_t) stream>>>(x, A, in_dim, rank, tmp, accum, mask);
    check_v("verdict_lora_a");
}

void verdict_lora_b_add(const float* tmp, const float* B, int rows, int out_dim, int rank, float scale, float* y,
                        int64_t ld_y, const uint8_t* mask, void* stream) {
    if (rows <= 0 || out_dim <= 0 || rank <= 0) return;
    const int grid_x = (out_dim + 255) / 256;
    verdict_lora_b_add_kernel<<<dim3(grid_x, rows), 256, (size_t) rank * sizeof(float), (cudaStream_t) stream>>>(
        tmp, B, out_dim, rank, scale, y, ld_y, mask);
    check_v("verdict_lora_b_add");
}

__global__ void verdict_head_compact_score_kernel(const float* __restrict__ hn, const float* __restrict__ head, int E,
                                                  int n_letters, float* __restrict__ out_scores,
                                                  const uint8_t* __restrict__ mask) {
    const int i = blockIdx.x;
    const int row = blockIdx.y;
    if (mask && !mask[row]) return;
    const float* hr = hn + (size_t) row * (size_t) E;
    const float* wr = head + (size_t) i * (size_t) E;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        acc += wr[c] * hr[c];
    }
    const float dot = block_reduce_sum_256(acc);
    if (threadIdx.x == 0) {
        out_scores[(size_t) row * (size_t) n_letters + (size_t) i] = dot;
    }
}

__global__ void verdict_head_compact_pick_kernel(const float* __restrict__ scores, const int32_t* __restrict__ letters,
                                                 int n_letters, int32_t* __restrict__ out_picks,
                                                 const uint8_t* __restrict__ mask) {
    const int row = blockIdx.x;
    if (mask && !mask[row]) return;
    if (threadIdx.x != 0) return;
    const float* sc = scores + (size_t) row * (size_t) n_letters;
    float best_v = sc[0];
    int32_t best_id = letters[0];
    for (int i = 1; i < n_letters; ++i) {
        const float v = sc[i];
        const int32_t id = letters[i];
        if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    out_picks[row] = best_id;
}

__global__ void verdict_expand_scatter_kernel(const float* __restrict__ scores, const int32_t* __restrict__ letters,
                                              int n_letters, int V, float* __restrict__ logits) {
    const int i = threadIdx.x;
    if (i < n_letters) {
        const int32_t id = letters[i];
        if (id >= 0 && id < V) logits[id] = scores[i];
    }
}

void verdict_head_replace(const float* hn, const float* head, const int32_t* letters, int n_letters, int rows, int E,
                          int V, float* logits, const uint8_t* mask, void* stream) {
    if (rows <= 0 || n_letters <= 0 || E <= 0 || V <= 0) return;
    const int grid_x = (V + 255) / 256;
    verdict_head_mask_kernel<<<dim3(grid_x, rows), 256, 0, (cudaStream_t) stream>>>(V, logits, mask);
    verdict_head_score_kernel<<<dim3(n_letters, rows), 256, 0, (cudaStream_t) stream>>>(hn, head, letters, E, V, logits,
                                                                                         mask);
    check_v("verdict_head_replace");
}

void verdict_head_compact(const float* hn, const float* head, const int32_t* letters, int n_letters, int rows, int E,
                          float* out_scores, int32_t* out_picks, const uint8_t* mask, void* stream) {
    if (rows <= 0 || n_letters <= 0 || E <= 0) return;
    verdict_head_compact_score_kernel<<<dim3(n_letters, rows), 256, 0, (cudaStream_t) stream>>>(
        hn, head, E, n_letters, out_scores, mask);
    if (out_picks) {
        verdict_head_compact_pick_kernel<<<rows, 32, 0, (cudaStream_t) stream>>>(
            out_scores, letters, n_letters, out_picks, mask);
    }
    check_v("verdict_head_compact");
}

void verdict_expand_logits(const float* scores, const int32_t* letters, int n_letters, int V, float* logits,
                           void* stream) {
    if (n_letters <= 0 || V <= 0) return;
    const int grid_x = (V + 255) / 256;
    verdict_head_mask_kernel<<<dim3(grid_x, 1), 256, 0, (cudaStream_t) stream>>>(V, logits, nullptr);
    verdict_expand_scatter_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(scores, letters, n_letters, V, logits);
    check_v("verdict_expand_logits");
}

}  // namespace basalt::models::mistral5
