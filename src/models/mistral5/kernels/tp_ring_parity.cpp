// Mistral 5 Q8 ring. Check every partition on each available P2P rank against exact CPU sums.
#include "basalt/models/mistral5/tp_allreduce.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using basalt::models::mistral5::TpAllReduce;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

bool run(const int* devices, int ranks) {
    TpAllReduce ar;
    std::string err;
    if (!ar.init(devices, ranks, err)) throw std::runtime_error(err);
    constexpr int capacity = (int) TpAllReduce::kLargeSliceFloats + 197120;
    constexpr int max_ranks = TpAllReduce::kMaxRanks;
    void* streams[max_ranks] = {};
    float* data[max_ranks] = {};
    const float* inputs[max_ranks] = {};
    std::vector<float> host(capacity), expected(capacity);
    // Each group has one producer and an exact power-of-two scale. Repacking a
    // partial sum is exact, regardless of its starting rank or chunk boundary.
    std::mt19937 rng(72683);
    for (int i = 0; i < capacity; i += 16) {
        const double scale = 1.0 / (1 << (rng() % 9));
        for (int j = 0; j < 16; ++j)
            expected[i + j] = (float) (scale * (j ? (int) (rng() % 255) - 127 : 127));
    }
    for (int r = 0; r < ranks; ++r) {
        check(cudaSetDevice(devices[r]));
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        streams[r] = stream;
        check(cudaMalloc(&data[r], capacity * sizeof(float)));
        inputs[r] = data[r];
    }
    // The first three lengths split unevenly. The final length reuses the staging area within one call.
    for (int n : {196736, 196864, 196992, 512 * 3072, 1490 * 3072, 2048 * 3072, capacity}) {
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]));
            for (int i = 0; i < n; ++i) host[i] = (i / 16) % ranks == r ? expected[i] : 0;
            const auto stream = (cudaStream_t) streams[r];
            check(cudaMemcpyAsync(data[r], host.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
        }
        ar.allreduce(inputs, nullptr, data, streams, n);
        check(cudaGetLastError());
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]));
            check(cudaStreamSynchronize((cudaStream_t) streams[r]));
            check(cudaMemcpy(host.data(), data[r], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                if (host[i] == expected[i]) continue;
                std::printf("TP=%d rank=%d length=%d element=%d got %g expected %g\n", ranks, r, n, i, host[i], expected[i]);
                return false;
            }
        }
    }
    for (int r = 0; r < ranks; ++r) {
        check(cudaSetDevice(devices[r]));
        check(cudaFree(data[r]));
        check(cudaStreamDestroy((cudaStream_t) streams[r]));
    }
    std::printf("TP=%d all partitions matched the CPU exactly\n", ranks);
    return true;
}
}  // namespace

int main() try {
    int count = 0, ranks = 0, devices[TpAllReduce::kMaxRanks] = {};
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 77;
    for (int i = 0; i < count && ranks < TpAllReduce::kMaxRanks; ++i) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, i));
        if (prop.major != 12) continue;
        bool connected = true;
        for (int r = 0; r < ranks; ++r) {
            int a = 0, b = 0;
            check(cudaDeviceCanAccessPeer(&a, i, devices[r]));
            check(cudaDeviceCanAccessPeer(&b, devices[r], i));
            connected = connected && a && b;
        }
        if (connected) devices[ranks++] = i;
    }
    if (ranks < 2) return 77;
    for (int n = 2; n <= ranks; ++n)
        if (!run(devices, n)) return 1;
    return 0;
} catch (const std::exception& e) {
    std::printf("TP parity failed: %s\n", e.what());
    return 1;
}
