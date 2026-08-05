#pragma once

#include <cuda_runtime.h>

namespace cuda_matmul {

// A 32 x 32 block contains 1,024 threads, the architectural maximum on the
// RTX 3050 (compute capability 8.6). Each block computes one 32 x 32 output
// tile and reuses every shared-memory input value 32 times.
inline constexpr int kTileSize = 32;

void launch_naive(
    const float* a,
    const float* b,
    float* c,
    int m,
    int k,
    int n,
    cudaStream_t stream = nullptr);

void launch_tiled(
    const float* a,
    const float* b,
    float* c,
    int m,
    int k,
    int n,
    cudaStream_t stream = nullptr);

}  // namespace cuda_matmul

