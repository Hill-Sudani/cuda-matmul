# CUDA Matrix Multiplication: From First Kernel to Roofline

This project implements and measures four square-matrix multiplication paths:

1. a plain C++ triple-loop CPU baseline;
2. a naive CUDA kernel where one thread computes one output element;
3. a custom 32 × 32 shared-memory tiled CUDA kernel;
4. NVIDIA cuBLAS SGEMM.

It also exports the tiled kernel through a Windows DLL, replaces every forward
and backward matrix multiplication in a copied 784-128-64-10 NumPy MNIST
network, measures real training, and contains an Nsight Compute roofline
pipeline. The original `D:\Documents\nn-from-scratch` project is never modified.

The detailed derivations, measured results, limitations, verification checklist,
and interview preparation are in [ARCHITECTURE.md](ARCHITECTURE.md). The
requirement-by-requirement evidence is in
[COMPLETION_AUDIT.md](COMPLETION_AUDIT.md).

## Measured headline results

All values below were measured on the local RTX 3050 Laptop GPU and its host CPU,
an i7-11370H. GPU times are kernel-only CUDA-event averages, without copies. CPU
times are the median of five runs. They come from `results/benchmark_results.csv`,
written on December 30, 2026. The neural-network comparison and the Nsight Compute roofline below carry their own
recorded timestamps of July 23, 2026.

| N | CPU | naive CUDA | tiled CUDA | cuBLAS | tiled / cuBLAS throughput |
|---:|---:|---:|---:|---:|---:|
| 256 | 6.793 ms | 0.096 ms | 0.073 ms | 0.026 ms | 35.15% |
| 1024 | 443.833 ms | 6.065 ms | 3.946 ms | 0.458 ms | 11.61% |
| 4096 | 33,072.106 ms | 321.607 ms | 247.477 ms | 35.785 ms | 14.46% |

At N=4096 the tiled kernel is **134× faster than the CPU loop** (132–135× over the
five CPU runs) and reaches **14.5% of cuBLAS**. The CPU side is one thread running
a plain triple loop in i-k-j order, compiled with `-O3`. It is not a tuned CPU
library, so 134× says little about GPU against CPU in general. The comparison with
cuBLAS is the more useful one.

Earlier versions of this page reported other speedups from the same source code:

| Date | CPU, N=4096 | tiled CUDA | speedup | CPU runs |
|---|---:|---:|---:|---:|
| July 23, 2026 | 36.7 s | 249.9 ms | 147× | 1 |
| July 24, 2026 | 50.2 s | 248.2 ms | 202× | 1 |
| December 30, 2026 | 33.1 s (32.7–33.5) | 247.5 ms | 134× | 5 |

The GPU time moved by under 1%. The CPU time was a single run in July, so whatever
slowed the laptop that day went straight into the speedup. The program now repeats
the CPU run and reports the median. All raw files are in `results/history/`.

The full three-epoch, 60,000-example MNIST comparison measured 0.554 seconds
per epoch with NumPy and 3.342 seconds with the custom CUDA binding. That is a
0.166× "speedup," or a 6.04× slowdown. This is an important honest result:
86% of the CUDA time is spent inside the native calls, and each of the 11,256 calls
allocates GPU buffers and copies small matrices over PCIe. Those are the likely
cause; allocation, copying and computing were not timed separately. Three reruns on
December 30, 2026 gave slowdowns of 4.83×, 3.47× and 6.38×, so read this as "3 to 6
times slower"; the final loss was the same every time.

## Build and run

Open PowerShell in the project root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\build.ps1
.\scripts\run_benchmarks.ps1
python .\scripts\verify_correctness.py
python -m pytest -q
```

The build script discovers CUDA and Visual Studio automatically. It targets
compute capability 8.6 (`sm_86`) and produces:

- `build\matmul_benchmark.exe`
- `build\cuda_matmul.dll`

Run the real training comparison:

```powershell
python .\nn_integration\benchmark_training.py --epochs 3 --no-download
```

The copied MNIST gzip files are intentionally ignored by Git. If
`nn_integration\data` is absent, omit `--no-download` to fetch them or copy the
four gzip files from the original project's `data` directory.

## Nsight Compute roofline

The measured N=4096 roofline points are:

| Kernel | FP32 throughput | DRAM bandwidth | arithmetic intensity | share of peak bandwidth | share of peak compute |
|---|---:|---:|---:|---:|---:|
| naive | 355.98 GFLOP/s | 25.68 GB/s | 13.863 FLOP/B | 13.37% | 5.79% |
| tiled | 443.24 GFLOP/s | 29.67 GB/s | 14.940 FLOP/B | 15.45% | 7.21% |

Both kernels lie left of the ridge point (31.995 FLOP/byte), where the memory roof
is the lower of the two. **That does not make them memory-bound**, as this page used
to say: they use only 13–15% of the DRAM bandwidth, so something else holds them
back. Likely candidates are low occupancy, waiting on dependencies and, in the tiled
kernel, two barriers per tile. The saved profile has no stall counters, so the
actual limiter is not known.

The plot and measurements are in `results\roofline.png`, `roofline_results.json`
and the two `ncu_*.csv` exports.

To reproduce them:

```powershell
.\scripts\profile_roofline.ps1
```

If the local driver reports `ERR_NVGPUCTRPERM`, use the NVIDIA App:

1. Open **System > Advanced > Developer > Manage GPU Performance Counters**.
2. Select **Allow access to the GPU performance counters by all users**.
3. Re-run the command.

Alternatively, run PowerShell as Administrator for the profiling command only.
The script captures both kernels, parses FP32 instruction and DRAM-byte
counters, places each point on the roofline, and writes CSV, JSON, and a PNG plot.

For a session-only UAC prompt without changing the persistent NVIDIA setting:

```powershell
.\scripts\profile_roofline_as_admin.ps1
```

## Repository map

```text
include/                    CUDA launch and DLL APIs
src/matmul_kernels.cu       naive and tiled kernels
src/benchmark.cu            CPU/CUDA/cuBLAS benchmark and correctness checks
src/python_binding.cpp      host-array ctypes bridge
nn_integration/             copied and CUDA-integrated MNIST network
scripts/build.ps1           standalone Windows build
scripts/run_benchmarks.ps1  reproducible core benchmark
scripts/profile_roofline.ps1 Nsight Compute collection
scripts/roofline_analysis.py counter parser and roofline plot
scripts/verify_correctness.py element-by-element NumPy comparison
scripts/verify.py           recomputes the reported numbers from results/
tests/                      backend, integration, and parser tests
results/                    measured machine-readable results
```
