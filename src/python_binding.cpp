#include "cuda_matmul_api.h"
#include "matmul_kernels.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string last_error;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceAllocation {
public:
    explicit DeviceAllocation(std::size_t bytes) {
        check_cuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
    }

    ~DeviceAllocation() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;

    float* get() const {
        return static_cast<float*>(pointer_);
    }

private:
    void* pointer_ = nullptr;
};

std::size_t checked_element_count(int rows, int columns, const char* matrix_name) {
    if (rows <= 0 || columns <= 0) {
        throw std::invalid_argument(
            std::string(matrix_name) + " dimensions must be positive");
    }
    const auto count =
        static_cast<unsigned long long>(rows) * static_cast<unsigned long long>(columns);
    const auto maximum = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (count > maximum) {
        throw std::overflow_error(std::string(matrix_name) + " is too large");
    }
    return static_cast<std::size_t>(count);
}

}  // namespace

extern "C" CUDA_MATMUL_API int cuda_matmul_tiled_f32(
    const float* a,
    const float* b,
    float* c,
    int m,
    int k,
    int n) {
    last_error.clear();
    try {
        if (a == nullptr || b == nullptr || c == nullptr) {
            throw std::invalid_argument("A, B, and C pointers must not be null");
        }

        const std::size_t a_bytes =
            checked_element_count(m, k, "A") * sizeof(float);
        const std::size_t b_bytes =
            checked_element_count(k, n, "B") * sizeof(float);
        const std::size_t c_bytes =
            checked_element_count(m, n, "C") * sizeof(float);

        DeviceAllocation device_a(a_bytes);
        DeviceAllocation device_b(b_bytes);
        DeviceAllocation device_c(c_bytes);

        check_cuda(
            cudaMemcpy(device_a.get(), a, a_bytes, cudaMemcpyHostToDevice),
            "copying A to the GPU");
        check_cuda(
            cudaMemcpy(device_b.get(), b, b_bytes, cudaMemcpyHostToDevice),
            "copying B to the GPU");

        cuda_matmul::launch_tiled(
            device_a.get(), device_b.get(), device_c.get(), m, k, n);
        check_cuda(cudaGetLastError(), "launching the tiled matrix-multiply kernel");
        check_cuda(cudaDeviceSynchronize(), "waiting for the tiled kernel");

        check_cuda(
            cudaMemcpy(c, device_c.get(), c_bytes, cudaMemcpyDeviceToHost),
            "copying C to the CPU");
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    } catch (...) {
        last_error = "unknown native exception";
        return 2;
    }
}

extern "C" CUDA_MATMUL_API const char* cuda_matmul_last_error() {
    return last_error.c_str();
}

extern "C" CUDA_MATMUL_API int cuda_matmul_tile_size() {
    return cuda_matmul::kTileSize;
}

