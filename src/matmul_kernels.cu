#include "matmul_kernels.cuh"

#include <cuda_runtime.h>

namespace {

__global__ void matmul_naive_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int k,
    int n) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || column >= n) {
        return;
    }

    float accumulator = 0.0F;
    for (int inner = 0; inner < k; ++inner) {
        accumulator = fmaf(a[row * k + inner], b[inner * n + column], accumulator);
    }
    c[row * n + column] = accumulator;
}

__global__ void matmul_tiled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int k,
    int n) {
    constexpr int tile = cuda_matmul::kTileSize;
    __shared__ float a_tile[tile][tile];
    __shared__ float b_tile[tile][tile];

    const int local_column = threadIdx.x;
    const int local_row = threadIdx.y;
    const int global_column = blockIdx.x * tile + local_column;
    const int global_row = blockIdx.y * tile + local_row;

    float accumulator = 0.0F;
    const int tile_count = (k + tile - 1) / tile;

    for (int tile_index = 0; tile_index < tile_count; ++tile_index) {
        const int a_column = tile_index * tile + local_column;
        const int b_row = tile_index * tile + local_row;

        // Zero padding makes arbitrary, non-multiple-of-32 dimensions safe.
        a_tile[local_row][local_column] =
            (global_row < m && a_column < k)
                ? a[global_row * k + a_column]
                : 0.0F;
        b_tile[local_row][local_column] =
            (b_row < k && global_column < n)
                ? b[b_row * n + global_column]
                : 0.0F;

        __syncthreads();

#pragma unroll
        for (int inner = 0; inner < tile; ++inner) {
            accumulator =
                fmaf(a_tile[local_row][inner], b_tile[inner][local_column], accumulator);
        }

        // No thread may overwrite shared memory for the next tile until every
        // thread has finished consuming the current tile.
        __syncthreads();
    }

    if (global_row < m && global_column < n) {
        c[global_row * n + global_column] = accumulator;
    }
}

}  // namespace

namespace cuda_matmul {

void launch_naive(
    const float* a,
    const float* b,
    float* c,
    int m,
    int k,
    int n,
    cudaStream_t stream) {
    const dim3 threads(kTileSize, kTileSize);
    const dim3 blocks(
        (n + kTileSize - 1) / kTileSize,
        (m + kTileSize - 1) / kTileSize);
    matmul_naive_kernel<<<blocks, threads, 0, stream>>>(a, b, c, m, k, n);
}

void launch_tiled(
    const float* a,
    const float* b,
    float* c,
    int m,
    int k,
    int n,
    cudaStream_t stream) {
    const dim3 threads(kTileSize, kTileSize);
    const dim3 blocks(
        (n + kTileSize - 1) / kTileSize,
        (m + kTileSize - 1) / kTileSize);
    matmul_tiled_kernel<<<blocks, threads, 0, stream>>>(a, b, c, m, k, n);
}

}  // namespace cuda_matmul

