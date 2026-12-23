// src/models/mistral5/verdict.hpp - Verdict-Nano safetensors adapter weights (loaded via --verdict-adapter).
#pragma once

#include "basalt/models/mistral5/tp_allreduce.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kVerdictRank = 64;
constexpr int kVerdictLetters = 7;
constexpr float kVerdictMult = 2.0f;

/// Per-rank Verdict-Nano device pointers (`r = 0..tp_size-1`; works for both TP=1 and TP=2|4).
/// Output-side `*_b` matrices (`o38_b`, `o39_b`, `down38_b`, `down39_b`) are replicated across ranks so each rank adds
/// its local linear contribution prior to the existing `tp_ar->allreduce` with zero extra P2P barriers.
struct VerdictRankWeights {
    // Rank 0 only (nullptr on ranks > 0)
    const float* shared37_a = nullptr;   // [64, 9216]
    const float* shared37_b = nullptr;   // [3072, 64]
    const float* o38_a_skip = nullptr;   // [64, 9216] (cols [1536..10752) of banks.o38_a)
    const float* head = nullptr;         // [7, 3072]
    const int32_t* letters = nullptr;    // [7]

    // All ranks 0..N-1
    const float* qkv38_a = nullptr;      // [64, 3072] (replicated)
    const float* qkv38_b = nullptr;      // [P_r, 64]  (head-sharded like gdp_tp_n)
    const float* o38_a = nullptr;        // [64, oh]   (col-sharded, oh = 1536 / N)
    const float* o38_b = nullptr;        // [3072, 64] (replicated)
    const float* up38_a = nullptr;       // [64, 3072] (replicated)
    const float* up38_b = nullptr;       // [ff_h, 64] (row-sharded, ff_h = 12288 / N)
    const float* down38_a = nullptr;     // [64, ff_h] (col-sharded)
    const float* down38_b = nullptr;     // [3072, 64] (replicated)

    const float* qkv39_a = nullptr;      // [64, 3072] (banks.qkv_a, replicated)
    const float* qkv39_b = nullptr;      // [P_r, 64]  (banks.qkv_b, head-sharded like gdp_tp_n)
    const float* o39_a = nullptr;        // [64, oh]   (col-sharded)
    const float* o39_b = nullptr;        // [3072, 64] (replicated)
    const float* up39_a = nullptr;       // [64, 3072] (replicated)
    const float* up39_b = nullptr;       // [ff_h, 64] (row-sharded)
    const float* down39_a = nullptr;     // [64, ff_h] (col-sharded)
    const float* down39_b = nullptr;     // [3072, 64] (replicated)
};

struct VerdictAdapter {
    bool loaded = false;
    int bi_37 = 39;
    int bi_38_gdp = 40;
    int bi_38_mlp = 41;
    int bi_39_gdp = 42;
    int bi_39_mlp = 43;
    int32_t letters_h[kVerdictLetters] = {};
    VerdictRankWeights rank[TpAllReduce::kMaxRanks];
    std::vector<std::pair<int, void*>> allocs;   // (cuda device id, device pointer)

    VerdictAdapter() = default;
    ~VerdictAdapter();
    VerdictAdapter(const VerdictAdapter&) = delete;
    VerdictAdapter& operator=(const VerdictAdapter&) = delete;
};

}  // namespace basalt::models::mistral5
