#pragma once

#if defined(_WIN32)
#if defined(CUDA_MATMUL_EXPORTS)
#define CUDA_MATMUL_API __declspec(dllexport)
#else
#define CUDA_MATMUL_API __declspec(dllimport)
#endif
#else
#define CUDA_MATMUL_API
#endif

extern "C" {

// Computes C[M,N] = A[M,K] * B[K,N] for contiguous row-major float32 arrays.
// Host-to-device copies, the custom tiled kernel, synchronization, and the
// device-to-host copy are all completed before this function returns.
//
// Returns 0 on success. On failure, call cuda_matmul_last_error() on the same
// thread for a human-readable explanation.
CUDA_MATMUL_API int cuda_matmul_tiled_f32(
    const float* a,
    const float* b,
    float* c,
    int m,
    int k,
    int n);

CUDA_MATMUL_API const char* cuda_matmul_last_error();

CUDA_MATMUL_API int cuda_matmul_tile_size();

}  // extern "C"

