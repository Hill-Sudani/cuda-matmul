cmake_minimum_required(VERSION 3.24)

project(cuda_matmul LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(matmul_core STATIC src/matmul_kernels.cu)
target_include_directories(matmul_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(matmul_core PUBLIC CUDA::cudart)
set_target_properties(
    matmul_core
    PROPERTIES
        CUDA_ARCHITECTURES 86
        POSITION_INDEPENDENT_CODE ON
)

add_library(cuda_matmul SHARED src/python_binding.cpp)
target_include_directories(cuda_matmul PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(cuda_matmul PRIVATE matmul_core CUDA::cudart)
target_compile_definitions(cuda_matmul PRIVATE CUDA_MATMUL_EXPORTS)
set_target_properties(
    cuda_matmul
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

add_executable(matmul_benchmark src/benchmark.cu)
target_include_directories(matmul_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(matmul_benchmark PRIVATE matmul_core CUDA::cublas CUDA::cudart)
set_target_properties(
    matmul_benchmark
    PROPERTIES
        CUDA_ARCHITECTURES 86
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(MSVC)
    target_compile_options(matmul_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
    target_compile_options(cuda_matmul PRIVATE /W4)
    target_compile_options(matmul_benchmark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
else()
    target_compile_options(matmul_core PRIVATE -Wall -Wextra)
    target_compile_options(cuda_matmul PRIVATE -Wall -Wextra)
    target_compile_options(matmul_benchmark PRIVATE -Wall -Wextra)
endif()

