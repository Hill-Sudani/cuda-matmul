#include "matmul_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void check_cuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, std::string_view operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream message;
        message << operation << ": cuBLAS status " << static_cast<int>(status);
        throw std::runtime_error(message.str());
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t element_count)
        : bytes_(element_count * sizeof(float)) {
        check_cuda(cudaMalloc(&pointer_, bytes_), "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const {
        return static_cast<float*>(pointer_);
    }

    std::size_t bytes() const {
        return bytes_;
    }

private:
    void* pointer_ = nullptr;
    std::size_t bytes_ = 0;
};

class CudaEvent {
public:
    CudaEvent() {
        check_cuda(cudaEventCreate(&event_), "cudaEventCreate");
    }

    ~CudaEvent() {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
        }
    }

    operator cudaEvent_t() const {
        return event_;
    }

private:
    cudaEvent_t event_ = nullptr;
};

class CublasHandle {
public:
    explicit CublasHandle(bool pedantic) {
        check_cublas(cublasCreate(&handle_), "cublasCreate");
        if (pedantic) {
            check_cublas(
                cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH),
                "cublasSetMathMode(CUBLAS_PEDANTIC_MATH)");
        } else {
            check_cublas(
                cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH),
                "cublasSetMathMode(CUBLAS_DEFAULT_MATH)");
        }
    }

    ~CublasHandle() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
    }

    operator cublasHandle_t() const {
        return handle_;
    }

private:
    cublasHandle_t handle_ = nullptr;
};

struct Options {
    std::vector<int> sizes{256, 1024, 4096};
    int warmup_iterations = 3;
    int measured_iterations = 0;  // 0 means choose based on matrix size.
    int cpu_repeats = 1;  // reported CPU time is the median of these runs.
    std::filesystem::path output = "results/benchmark_results.csv";
    std::string profile_kernel;
    int profile_size = 1024;
    int profile_repeats = 1;
    bool cublas_pedantic = false;
    bool device_info_only = false;
};

struct ErrorSummary {
    double maximum_absolute = 0.0;
    double maximum_relative = 0.0;
    bool within_tolerance = true;
};

struct Result {
    int size = 0;
    double cpu_ms = 0.0;  // median
    double cpu_min_ms = 0.0;
    double cpu_max_ms = 0.0;
    double naive_ms = 0.0;
    double tiled_ms = 0.0;
    double cublas_ms = 0.0;
    ErrorSummary naive_error;
    ErrorSummary tiled_error;
    ErrorSummary cublas_error;
};

std::vector<int> parse_sizes(const std::string& text) {
    std::vector<int> sizes;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        const int size = std::stoi(token);
        if (size <= 0) {
            throw std::invalid_argument("matrix sizes must be positive");
        }
        sizes.push_back(size);
    }
    if (sizes.empty()) {
        throw std::invalid_argument("--sizes must contain at least one integer");
    }
    return sizes;
}

int parse_positive_integer(const char* value, std::string_view option) {
    const int parsed = std::stoi(value);
    if (parsed <= 0) {
        throw std::invalid_argument(std::string(option) + " must be positive");
    }
    return parsed;
}

Options parse_arguments(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        auto require_value = [&](std::string_view option) -> const char* {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    std::string(option) + " requires a value");
            }
            return argv[++index];
        };

        if (argument == "--sizes") {
            options.sizes = parse_sizes(require_value(argument));
        } else if (argument == "--warmup") {
            options.warmup_iterations =
                parse_positive_integer(require_value(argument), argument);
        } else if (argument == "--iterations") {
            options.measured_iterations =
                parse_positive_integer(require_value(argument), argument);
        } else if (argument == "--output") {
            options.output = require_value(argument);
        } else if (argument == "--cpu-repeats") {
            options.cpu_repeats =
                parse_positive_integer(require_value(argument), argument);
        } else if (argument == "--profile") {
            options.profile_kernel = require_value(argument);
            if (options.profile_kernel != "naive" &&
                options.profile_kernel != "tiled") {
                throw std::invalid_argument("--profile must be naive or tiled");
            }
        } else if (argument == "--profile-size") {
            options.profile_size =
                parse_positive_integer(require_value(argument), argument);
        } else if (argument == "--profile-repeats") {
            options.profile_repeats =
                parse_positive_integer(require_value(argument), argument);
        } else if (argument == "--cublas-pedantic") {
            options.cublas_pedantic = true;
        } else if (argument == "--device-info") {
            options.device_info_only = true;
        } else if (argument == "--help" || argument == "-h") {
            std::cout
                << "Usage: matmul_benchmark [options]\n"
                << "  --sizes 256,1024,4096   square matrix sizes\n"
                << "  --warmup N              untimed GPU warm-up launches\n"
                << "  --iterations N          measured GPU launches per method\n"
                << "  --cpu-repeats N          timed CPU runs; the median is reported\n"
                << "  --output PATH            benchmark CSV path\n"
                << "  --cublas-pedantic        disable reduced-precision cuBLAS math\n"
                << "  --device-info            print detected roofline inputs and exit\n"
                << "  --profile naive|tiled    launch only one kernel for Nsight\n"
                << "  --profile-size N         square size used by --profile\n"
                << "  --profile-repeats N      launches used by --profile\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + argument);
        }
    }
    return options;
}

int fp32_cores_per_sm(int major, int minor) {
    // Ampere GA10x (8.6) has 128 FP32 lanes per SM. This project deliberately
    // rejects unknown architectures instead of silently reporting a false roof.
    if (major == 8 && minor == 6) {
        return 128;
    }
    return 0;
}

void print_device_info() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    int core_clock_khz = 0;
    int memory_clock_khz = 0;
    int memory_bus_width_bits = 0;
    check_cuda(
        cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, device),
        "querying the maximum core clock");
    check_cuda(
        cudaDeviceGetAttribute(
            &memory_clock_khz, cudaDevAttrMemoryClockRate, device),
        "querying the memory clock");
    check_cuda(
        cudaDeviceGetAttribute(
            &memory_bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device),
        "querying the memory bus width");

    const int cores_per_sm = fp32_cores_per_sm(properties.major, properties.minor);
    const int total_fp32_cores = cores_per_sm * properties.multiProcessorCount;
    const double clock_ghz = core_clock_khz / 1.0e6;
    const double peak_fp32_tflops =
        total_fp32_cores > 0
            ? total_fp32_cores * 2.0 * clock_ghz / 1000.0
            : 0.0;
    const double memory_bandwidth_gbps =
        2.0 * memory_clock_khz *
        (memory_bus_width_bits / 8.0) / 1.0e6;

    std::cout << std::fixed << std::setprecision(3)
              << "device_name=" << properties.name << '\n'
              << "compute_capability=" << properties.major << '.'
              << properties.minor << '\n'
              << "multiprocessors=" << properties.multiProcessorCount << '\n'
              << "fp32_cores_per_sm=" << cores_per_sm << '\n'
              << "estimated_fp32_cores=" << total_fp32_cores << '\n'
              << "reported_max_core_clock_ghz=" << clock_ghz << '\n'
              << "reported_memory_clock_mhz="
              << memory_clock_khz / 1000.0 << '\n'
              << "memory_bus_width_bits=" << memory_bus_width_bits << '\n'
              << "global_memory_mib="
              << properties.totalGlobalMem / (1024.0 * 1024.0) << '\n'
              << "shared_memory_per_block_kib="
              << properties.sharedMemPerBlock / 1024.0 << '\n'
              << "max_threads_per_block=" << properties.maxThreadsPerBlock << '\n'
              << "derived_peak_fp32_tflops=" << peak_fp32_tflops << '\n'
              << "derived_peak_memory_bandwidth_gbps="
              << memory_bandwidth_gbps << '\n';
}

std::vector<float> random_matrix(std::size_t element_count, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    std::vector<float> matrix(element_count);
    std::generate(matrix.begin(), matrix.end(), [&] { return distribution(generator); });
    return matrix;
}

void cpu_matmul(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    int m,
    int k,
    int n) {
    std::fill(c.begin(), c.end(), 0.0F);
    // Still the requested plain triple-nested algorithm. i-k-j loop order
    // traverses B and C contiguously, avoiding an unnecessary CPU cache penalty.
    for (int row = 0; row < m; ++row) {
        for (int inner = 0; inner < k; ++inner) {
            const float a_value = a[static_cast<std::size_t>(row) * k + inner];
            for (int column = 0; column < n; ++column) {
                c[static_cast<std::size_t>(row) * n + column] +=
                    a_value * b[static_cast<std::size_t>(inner) * n + column];
            }
        }
    }
}

template <typename Launch>
double time_gpu_operation(
    Launch&& launch,
    int warmup_iterations,
    int measured_iterations) {
    for (int iteration = 0; iteration < warmup_iterations; ++iteration) {
        launch();
    }
    check_cuda(cudaGetLastError(), "GPU warm-up launch");
    check_cuda(cudaDeviceSynchronize(), "GPU warm-up synchronization");

    CudaEvent start;
    CudaEvent stop;
    check_cuda(cudaEventRecord(start), "recording the start event");
    for (int iteration = 0; iteration < measured_iterations; ++iteration) {
        launch();
    }
    check_cuda(cudaEventRecord(stop), "recording the stop event");
    check_cuda(cudaEventSynchronize(stop), "waiting for the stop event");
    check_cuda(cudaGetLastError(), "measured GPU launch");

    float total_milliseconds = 0.0F;
    check_cuda(
        cudaEventElapsedTime(&total_milliseconds, start, stop),
        "measuring elapsed GPU time");
    return total_milliseconds / measured_iterations;
}

ErrorSummary summarize_error(
    const std::vector<float>& reference,
    const std::vector<float>& actual,
    int k) {
    ErrorSummary summary;
    // Floating-point dot-product error grows with K. The combined absolute and
    // relative rule avoids declaring near-zero reference values incorrect.
    const double absolute_tolerance = 1.0e-5 + 2.0e-6 * std::max(1, k);
    const double relative_tolerance = 2.0e-3;

    for (std::size_t index = 0; index < reference.size(); ++index) {
        const double expected = reference[index];
        const double observed = actual[index];
        const double absolute = std::abs(observed - expected);
        const double relative =
            absolute / std::max(std::abs(expected), 1.0e-6);
        summary.maximum_absolute = std::max(summary.maximum_absolute, absolute);
        summary.maximum_relative = std::max(summary.maximum_relative, relative);
        if (absolute > absolute_tolerance &&
            relative > relative_tolerance) {
            summary.within_tolerance = false;
        }
    }
    return summary;
}

double gflops(int size, double milliseconds) {
    const double operations =
        2.0 * static_cast<double>(size) * size * size;
    return operations / (milliseconds * 1.0e6);
}

int choose_iterations(int size, int requested) {
    if (requested > 0) {
        return requested;
    }
    if (size <= 256) {
        return 100;
    }
    if (size <= 1024) {
        return 30;
    }
    return 5;
}

Result benchmark_size(int size, const Options& options) {
    const std::size_t element_count =
        static_cast<std::size_t>(size) * size;
    auto a = random_matrix(element_count, 1000U + size);
    auto b = random_matrix(element_count, 2000U + size);
    std::vector<float> reference(element_count);
    std::vector<float> output(element_count);

    std::cout << "\nN=" << size << ": computing CPU reference..." << std::flush;
    // One CPU run is not a measurement: on a laptop the same loop has taken
    // anywhere from 33 to 50 seconds at N=4096. Repeat it and keep the spread.
    std::vector<double> cpu_times;
    for (int repeat = 0; repeat < options.cpu_repeats; ++repeat) {
        const auto cpu_start = std::chrono::steady_clock::now();
        cpu_matmul(a, b, reference, size, size, size);
        const auto cpu_stop = std::chrono::steady_clock::now();
        cpu_times.push_back(
            std::chrono::duration<double, std::milli>(cpu_stop - cpu_start)
                .count());
        std::cout << ' ' << std::fixed << std::setprecision(3)
                  << cpu_times.back() << std::flush;
    }
    std::sort(cpu_times.begin(), cpu_times.end());
    const std::size_t middle = cpu_times.size() / 2;
    const double cpu_ms = cpu_times.size() % 2 == 1
        ? cpu_times[middle]
        : 0.5 * (cpu_times[middle - 1] + cpu_times[middle]);
    std::cout << " done (median " << cpu_ms << " ms)\n";

    DeviceBuffer device_a(element_count);
    DeviceBuffer device_b(element_count);
    DeviceBuffer device_c(element_count);
    check_cuda(
        cudaMemcpy(
            device_a.get(), a.data(), device_a.bytes(), cudaMemcpyHostToDevice),
        "copying A to the GPU");
    check_cuda(
        cudaMemcpy(
            device_b.get(), b.data(), device_b.bytes(), cudaMemcpyHostToDevice),
        "copying B to the GPU");

    const int iterations = choose_iterations(size, options.measured_iterations);
    Result result;
    result.size = size;
    result.cpu_ms = cpu_ms;
    result.cpu_min_ms = cpu_times.front();
    result.cpu_max_ms = cpu_times.back();

    result.naive_ms = time_gpu_operation(
        [&] {
            cuda_matmul::launch_naive(
                device_a.get(), device_b.get(), device_c.get(), size, size, size);
        },
        options.warmup_iterations,
        iterations);
    check_cuda(
        cudaMemcpy(
            output.data(),
            device_c.get(),
            device_c.bytes(),
            cudaMemcpyDeviceToHost),
        "copying naive output to the CPU");
    result.naive_error = summarize_error(reference, output, size);

    result.tiled_ms = time_gpu_operation(
        [&] {
            cuda_matmul::launch_tiled(
                device_a.get(), device_b.get(), device_c.get(), size, size, size);
        },
        options.warmup_iterations,
        iterations);
    check_cuda(
        cudaMemcpy(
            output.data(),
            device_c.get(),
            device_c.bytes(),
            cudaMemcpyDeviceToHost),
        "copying tiled output to the CPU");
    result.tiled_error = summarize_error(reference, output, size);

    CublasHandle cublas(options.cublas_pedantic);
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    auto launch_cublas = [&] {
        // cuBLAS is column-major. Reversing A and B computes
        // C^T = B^T A^T while the same bytes represent row-major C.
        check_cublas(
            cublasSgemm(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                size,
                size,
                size,
                &alpha,
                device_b.get(),
                size,
                device_a.get(),
                size,
                &beta,
                device_c.get(),
                size),
            "cublasSgemm");
    };
    result.cublas_ms = time_gpu_operation(
        launch_cublas, options.warmup_iterations, iterations);
    check_cuda(
        cudaMemcpy(
            output.data(),
            device_c.get(),
            device_c.bytes(),
            cudaMemcpyDeviceToHost),
        "copying cuBLAS output to the CPU");
    result.cublas_error = summarize_error(reference, output, size);

    auto print_method = [&](std::string_view name,
                            double milliseconds,
                            const ErrorSummary& error) {
        std::cout << "  " << std::left << std::setw(7) << name << std::right
                  << std::setw(11) << std::fixed << std::setprecision(3)
                  << milliseconds << " ms  " << std::setw(9)
                  << std::setprecision(2) << gflops(size, milliseconds)
                  << " GFLOP/s  correct="
                  << (error.within_tolerance ? "yes" : "NO")
                  << "  max_abs=" << std::scientific << std::setprecision(3)
                  << error.maximum_absolute << '\n';
    };
    print_method("naive", result.naive_ms, result.naive_error);
    print_method("tiled", result.tiled_ms, result.tiled_error);
    print_method("cuBLAS", result.cublas_ms, result.cublas_error);

    return result;
}

void write_results(
    const std::filesystem::path& output_path,
    const std::vector<Result>& results,
    bool cublas_pedantic,
    int cpu_repeats) {
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    std::ofstream output(output_path);
    if (!output) {
        throw std::runtime_error("could not open " + output_path.string());
    }
    output
        << "size,cpu_ms,naive_ms,tiled_ms,cublas_ms,"
        << "cpu_gflops,naive_gflops,tiled_gflops,cublas_gflops,"
        << "cpu_vs_naive_speedup,cpu_vs_tiled_speedup,cpu_vs_cublas_speedup,"
        << "tiled_vs_naive_speedup,tiled_percent_of_cublas,"
        << "naive_correct,tiled_correct,cublas_correct,"
        << "naive_max_abs_error,tiled_max_abs_error,cublas_max_abs_error,"
        << "cublas_math_mode,cpu_ms_min,cpu_ms_max,cpu_repeats\n";
    output << std::setprecision(9);
    for (const Result& result : results) {
        output
            << result.size << ',' << result.cpu_ms << ',' << result.naive_ms << ','
            << result.tiled_ms << ',' << result.cublas_ms << ','
            << gflops(result.size, result.cpu_ms) << ','
            << gflops(result.size, result.naive_ms) << ','
            << gflops(result.size, result.tiled_ms) << ','
            << gflops(result.size, result.cublas_ms) << ','
            << result.cpu_ms / result.naive_ms << ','
            << result.cpu_ms / result.tiled_ms << ','
            << result.cpu_ms / result.cublas_ms << ','
            << result.naive_ms / result.tiled_ms << ','
            << 100.0 * result.cublas_ms / result.tiled_ms << ','
            << (result.naive_error.within_tolerance ? "true" : "false") << ','
            << (result.tiled_error.within_tolerance ? "true" : "false") << ','
            << (result.cublas_error.within_tolerance ? "true" : "false") << ','
            << result.naive_error.maximum_absolute << ','
            << result.tiled_error.maximum_absolute << ','
            << result.cublas_error.maximum_absolute << ','
            << (cublas_pedantic ? "pedantic_fp32" : "default") << ','
            << result.cpu_min_ms << ',' << result.cpu_max_ms << ','
            << cpu_repeats << '\n';
    }
    std::cout << "\nWrote " << std::filesystem::absolute(output_path).string()
              << '\n';
}

void run_profile_mode(const Options& options) {
    const int size = options.profile_size;
    const std::size_t element_count =
        static_cast<std::size_t>(size) * size;
    auto a = random_matrix(element_count, 3000U + size);
    auto b = random_matrix(element_count, 4000U + size);
    DeviceBuffer device_a(element_count);
    DeviceBuffer device_b(element_count);
    DeviceBuffer device_c(element_count);
    check_cuda(
        cudaMemcpy(
            device_a.get(), a.data(), device_a.bytes(), cudaMemcpyHostToDevice),
        "copying profile A");
    check_cuda(
        cudaMemcpy(
            device_b.get(), b.data(), device_b.bytes(), cudaMemcpyHostToDevice),
        "copying profile B");

    check_cuda(cudaDeviceSynchronize(), "pre-profile synchronization");
    for (int repeat = 0; repeat < options.profile_repeats; ++repeat) {
        if (options.profile_kernel == "naive") {
            cuda_matmul::launch_naive(
                device_a.get(), device_b.get(), device_c.get(), size, size, size);
        } else {
            cuda_matmul::launch_tiled(
                device_a.get(), device_b.get(), device_c.get(), size, size, size);
        }
    }
    check_cuda(cudaGetLastError(), "profile kernel launch");
    check_cuda(cudaDeviceSynchronize(), "profile kernel synchronization");
    std::cout << "Profiled " << options.profile_kernel << " kernel at N=" << size
              << " for " << options.profile_repeats << " launch(es).\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_arguments(argc, argv);
        print_device_info();

        if (options.device_info_only) {
            return 0;
        }
        if (!options.profile_kernel.empty()) {
            run_profile_mode(options);
            return 0;
        }

        std::cout
            << "\nTiming policy: CPU is the median of "
            << options.cpu_repeats << " single-threaded wall-clock run(s); "
            << "GPU values are CUDA-event kernel-only averages.\n"
            << "Host/device transfers and allocation are intentionally excluded "
            << "from the core-kernel comparison.\n"
            << "cuBLAS math mode: "
            << (options.cublas_pedantic ? "pedantic FP32" : "default") << "\n";

        std::vector<Result> results;
        for (const int size : options.sizes) {
            results.push_back(benchmark_size(size, options));
        }
        write_results(
            options.output, results, options.cublas_pedantic, options.cpu_repeats);

        const bool all_correct = std::all_of(
            results.begin(), results.end(), [](const Result& result) {
                return result.naive_error.within_tolerance &&
                    result.tiled_error.within_tolerance &&
                    result.cublas_error.within_tolerance;
            });
        if (!all_correct) {
            std::cerr << "ERROR: at least one result failed numerical validation.\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
