# Architecture and Performance Analysis

## Project status and scope

This is a first CUDA project built to connect familiar CPU memory-hierarchy
ideas to GPU execution. It is intentionally more comprehensive than a minimal
matrix-multiplication tutorial. The deliverables are the implementation,
reproducible measurements, a real neural-network integration, a machine-specific
roofline workflow, and enough explanation to defend every decision in an
internship interview.

Implemented and measured:

- plain C++ CPU matrix multiplication;
- one-thread-per-output naive CUDA multiplication;
- a custom 32 × 32 shared-memory tiled CUDA multiplication;
- cuBLAS SGEMM comparison at the same sizes;
- numerical checking at every benchmark size and at non-tile-aligned shapes;
- a Windows DLL and NumPy `ctypes` binding;
- all three forward-pass and all five backward-pass neural-network matmuls
  routed through the custom kernel;
- a real three-epoch, 60,000-example MNIST timing comparison;
- actual Nsight Compute FP32-instruction, DRAM-byte, and duration counters for
  both custom kernels;
- a measured roofline classification, machine-readable report, and plotted
  roofline for the RTX 3050 Laptop GPU.

The project uses row-major, single-precision matrices:

\[
A \in \mathbb{R}^{M\times K},\quad
B \in \mathbb{R}^{K\times N},\quad
C = AB \in \mathbb{R}^{M\times N}
\]

Each output is a length-\(K\) dot product:

\[
C_{row,column} =
\sum_{inner=0}^{K-1} A_{row,inner}B_{inner,column}.
\]

That is \(K\) multiplications and \(K-1\) additions. Performance literature
convention counts a multiply-add as two floating-point operations, so this
project reports \(2MNK\) FLOPs.

## Hardware and software actually used

The executable's `--device-info` mode queries the CUDA runtime rather than
assuming a generic RTX 3050:

| Property | Detected value |
|---|---:|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Architecture | Ampere, compute capability 8.6 |
| Streaming multiprocessors | 16 |
| FP32 lanes per SM for sm_86 | 128 |
| Derived FP32 lanes | 2,048 |
| CUDA-reported maximum core clock | 1.500 GHz |
| CUDA-reported GDDR clock | 6,001 MHz |
| Memory bus width | 128 bits |
| VRAM | 4,095.5 MiB |
| Shared memory per block | 48 KiB |
| Maximum threads per block | 1,024 |
| CUDA Toolkit | 13.3 |
| Nsight Compute | 2026.2.1 |
| Windows | Windows 11 |

NVIDIA lists the RTX 3050 Laptop family as 2,048–2,560 CUDA cores, a
990–1,740 MHz boost range, and 4 or 6 GB of GDDR6. Laptop vendors select a
power/clock configuration inside that family range. The runtime values above
describe this exact laptop rather than the fastest possible 3050 configuration.
See NVIDIA's [official RTX 30-series laptop specifications][rtx-specs].

The build targets `sm_86`, the exact compute capability. It uses `-O3` and
`-lineinfo`; line information helps Nsight map machine behavior back to source
without disabling optimization.

## Repository architecture

```text
CUDA C++ benchmark
  src/benchmark.cu
       |
       +--> plain CPU triple loop
       +--> launch_naive ----------+
       +--> launch_tiled ----------+--> src/matmul_kernels.cu
       +--> cublasSgemm

Python training
  nn_integration/network.py
       |
       +--> CudaMatmul.__call__
              |
              +--> ctypes
                     |
                     +--> build/cuda_matmul.dll
                            |
                            +--> cuda_matmul_tiled_f32
                                   |
                                   +--> launch_tiled
```

The kernel launch wrappers are shared by the standalone benchmark and the DLL.
There is therefore only one tiled-kernel implementation to validate. The Python
path does not quietly substitute CuPy, cuBLAS, or `np.matmul`; when the CUDA
backend is selected, it calls `cuda_matmul_tiled_f32` in this project.

## CUDA execution model applied to this kernel

### Grid, block, thread, and output mapping

CUDA launches many threads in a **grid**. The grid is divided into **thread
blocks**. Threads within a block can cooperate through shared memory and
block-wide barriers; separate blocks must be independent for this kernel.
NVIDIA's programming guide defines `threadIdx`, `blockIdx`, `blockDim`, and
`gridDim` as the indices and dimensions used for this mapping
([CUDA thread hierarchy][cuda-hierarchy]).

Both custom kernels launch:

```cpp
dim3 threads(32, 32);
dim3 blocks((N + 31) / 32, (M + 31) / 32);
```

A block therefore contains \(32\times32=1024\) threads. Thread
`(threadIdx.y, threadIdx.x)` computes:

```text
row    = blockIdx.y * 32 + threadIdx.y
column = blockIdx.x * 32 + threadIdx.x
C[row, column]
```

For a square 1024 × 1024 multiplication:

- block dimensions are `(32, 32, 1)`;
- grid dimensions are `(32, 32, 1)`;
- there are 1,024 blocks;
- every block has 1,024 threads;
- exactly 1,048,576 threads are launched;
- every thread corresponds to one unique output element.

For 4096 × 4096, the grid is `(128, 128, 1)`, or 16,384 blocks and
16,777,216 threads.

Ceiling division makes partial edge tiles legal. For a 37 × 19 output, the grid
is `(1, 2)`. Threads whose output coordinates exceed the matrix bounds do not
store. In the tiled kernel they still reach both barriers, because returning
some threads before `__syncthreads()` while other threads wait would be unsafe.

### Why 32 × 32

Thirty-two is meaningful in three ways:

1. NVIDIA schedules threads in groups of 32 called **warps**. CUDA linearizes
   `threadIdx.x` first, so each warp in this 2-D block is one full tile row.
2. Adjacent warp lanes load adjacent `float` values from both input tiles.
   Those addresses can be combined into coalesced global-memory transactions.
3. One input tile value is reused by 32 output threads. A tile ideally reduces
   redundant global loads by a factor near 32.

The cost is that 1,024 threads is this GPU's maximum block size. Such a large
block can reduce occupancy: an SM cannot fit a second 1,024-thread block even if
registers and shared memory would otherwise allow it. This is a defensible
learning-oriented choice, not a claim that 32 × 32 is universally optimal.
Testing 16 × 16 threads with register tiling is an important next experiment.

### Warp behavior and coalescing

The warp whose `threadIdx.y` is fixed and whose `threadIdx.x` runs from 0 to 31
does the following during tile loading:

- it loads 32 adjacent elements of one row of A;
- it loads 32 adjacent elements of one row of B.

Both are row-major contiguous accesses. During the inner product:

- every lane in the warp reads the same `a_tile[local_row][inner]`, which shared
  memory broadcasts efficiently;
- lane \(x\) reads `b_tile[inner][x]`, so lanes read adjacent values.

The only data-dependent branch in either kernel is a matrix-boundary check.
Interior blocks have no divergence. Only edge warps for dimensions not divisible
by 32 differ in whether they load/store a real element or zero. The main
4096-sized benchmark has no edge divergence.

## Part 1: the three baseline implementations

### CPU triple loop

`cpu_matmul` uses three nested loops. It is mathematically naive, but uses
`row-inner-column` order rather than `row-column-inner`:

```cpp
for row
    for inner
        a_value = A[row, inner]
        for column
            C[row, column] += a_value * B[inner, column]
```

This still performs the same \(O(N^3)\) work. The order reuses `a_value` and
walks B and C contiguously, so the CPU baseline is not handicapped by a
needlessly cache-hostile layout. It is not a threaded or BLAS CPU baseline.

### Naive CUDA: one thread, one dot product

Each valid GPU thread executes:

```cpp
float accumulator = 0;
for (int inner = 0; inner < K; ++inner)
    accumulator = fmaf(A[row * K + inner],
                       B[inner * N + column],
                       accumulator);
C[row * N + column] = accumulator;
```

The large parallelism is useful: many output dot products execute at once.
However, the kernel expresses no explicit data reuse. Consider one 32 × 32
output block during one 32-wide portion of K:

- 1,024 threads each need 32 A values and 32 B values;
- that is 65,536 logical input loads;
- neighboring output threads request much of the same input data.

Hardware L1/L2 caches can catch some repetition, so actual DRAM traffic is lower
than the worst-case logical count. The kernel still gives the hardware no
block-level reuse structure and has low logical arithmetic intensity.

Ignoring cache hits, one output performs \(2K\) FLOPs and loads \(2K\) floats:

\[
AI_{naive}
= \frac{2K}{(2K)(4\ bytes)+4\ output\ bytes}
\xrightarrow[K\to\infty]{}
0.25\ FLOP/byte.
\]

For N=4096, the no-cache logical input traffic is:

\[
8N^3 = 549.76\ GB
\]

plus roughly 67.1 MB for the output write. That low 0.25-FLOP/byte ratio is why
the naive algorithm would be limited by memory on a GPU whose compute/memory
ridge point is about 32 FLOP/byte, if there were no caches. Part 4 shows that the
caches change this.

### Tiled CUDA: explicit shared-memory reuse

Each block declares:

```cpp
__shared__ float a_tile[32][32];
__shared__ float b_tile[32][32];
```

Together they use:

\[
2(32)(32)(4\ bytes)=8192\ bytes=8\ KiB
\]

per block, below the detected 48 KiB per-block limit.

For each 32-wide K tile:

1. each thread loads one A element and one B element into shared memory;
2. out-of-bounds elements are stored as zero;
3. all 1,024 threads execute `__syncthreads()`;
4. every thread performs 32 fused multiply-adds using the shared tiles;
5. all threads execute a second `__syncthreads()` before anyone overwrites the
   tiles for the next phase.

The first barrier establishes that every tile element is initialized before
consumption. The second prevents fast threads from replacing values while slow
threads still use them. NVIDIA documents that `__syncthreads()` is a block-wide
barrier with the memory-ordering needed for shared communication
([CUDA synchronization][cuda-sync]).

One phase loads 2,048 floats, or 8,192 bytes. It computes:

\[
1024\ outputs \times 32\ FMAs/output \times 2\ FLOPs/FMA
= 65,536\ FLOPs.
\]

Its logical arithmetic intensity is therefore:

\[
AI_{tiled}=\frac{65,536}{8,192}=8\ FLOP/byte
\]

before the final C store. That is about 32 times the naive logical intensity.
The optimization does not reduce the \(2N^3\) arithmetic; it reduces redundant
global-memory traffic by loading a chunk once and reusing it from on-chip shared
memory. This is the central performance idea in the project.

The kernel uses `fmaf` explicitly. A fused multiply-add performs multiplication
and addition with one final rounding and counts as two FLOPs.

## Numerical correctness

Floating-point matrix products can differ slightly when operation ordering or
reduced-precision hardware changes. The benchmark therefore does not demand
bitwise identity for all methods. It checks every output against the CPU
reference with a combined absolute/relative tolerance that scales with K and
records maximum absolute error.

The benchmark failed with a nonzero exit code if any result failed. All measured
sizes passed:

| N | naive max abs error | tiled max abs error | cuBLAS max abs error |
|---:|---:|---:|---:|
| 256 | 5.722e-6 | 5.722e-6 | 1.526e-5 |
| 1024 | 2.098e-5 | 2.098e-5 | 8.011e-5 |
| 4096 | 6.485e-5 | 6.485e-5 | 4.349e-4 |

The larger cuBLAS difference is expected when its default high-performance math
mode selects a different reduction order or Tensor Core path. It is still well
within the size-aware tolerance. Passing `--cublas-pedantic` requests prescribed
FP32 arithmetic for a numerical study.

Correctness coverage also includes:

- a hand-worked 2 × 3 times 3 × 2 product checked element by element;
- rectangular 31 × 33 times 33 × 17;
- rectangular 37 × 65 times 65 × 19;
- transposed, noncontiguous NumPy views used by backpropagation;
- a 31 × 31 standalone benchmark that forces partial tiles;
- verification that all eight network matmuls use the injected backend;
- identical loss and accuracy between full NumPy and CUDA training.

## Part 1 and Part 2 benchmark method

The tables in this section are reproduced from
`results/benchmark_results.csv`, which was last written on December 30, 2026 by the
command below. (The Nsight Compute counters in Part 4 and the
neural-network timings in Part 3 are from the July 23, 2026 session and carry
their own recorded timestamps.)

```powershell
.\scripts\build.ps1
.\scripts\run_benchmarks.ps1
```

Method:

- deterministic random float32 inputs in \([-1,1]\);
- CPU reference timed five times with `std::chrono`, median reported (the July 2026
  runs timed it once, see below);
- three untimed GPU warm-up calls;
- CUDA events around repeated kernel launches;
- 100 measured launches at N=256, 30 at N=1024, 5 at N=4096;
- allocations and host/device copies excluded from core GPU timing;
- one already-resident A, B, and C allocation shared across GPU methods;
- default cuBLAS high-performance math mode;
- every result copied back and checked against the CPU reference.

Excluding transfers answers, “How fast is this multiplication implementation
once matrices are resident?” It is the right comparison between kernels and
cuBLAS. It does **not** claim that a tiny isolated GPU call is faster end to end.
The neural-network experiment separately includes transfers and allocations.

### Actual timing and throughput

| N | CPU ms | naive ms | tiled ms | cuBLAS ms | CPU GFLOP/s | naive GFLOP/s | tiled GFLOP/s | cuBLAS GFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 6.793 | 0.096 | 0.073 | 0.026 | 4.94 | 349.38 | 461.39 | 1,312.82 |
| 1024 | 443.833 | 6.065 | 3.946 | 0.458 | 4.84 | 354.08 | 544.28 | 4,688.47 |
| 4096 | 33,072.106 | 321.607 | 247.477 | 35.785 | 4.16 | 427.35 | 555.36 | 3,840.70 |

The five CPU runs at N=4096 took 32.7 to 33.5 s.

### Actual speedups

| N | naive / CPU speedup | tiled / CPU speedup | cuBLAS / CPU speedup | tiled over naive | tiled throughput as % of cuBLAS |
|---:|---:|---:|---:|---:|---:|
| 256 | 70.74× | 93.41× | 265.80× | 1.321× | 35.15% |
| 1024 | 73.18× | 112.49× | 968.99× | 1.537× | 11.61% |
| 4096 | 102.83× | 133.64× | 924.19× | 1.300× | 14.46% |

**Why older copies say 147× or 202×.** The same source code gave 36.7 s for the CPU
on July 23, 2026 and 50.2 s on July 24, against 249.9 and 248.2 ms for the tiled
kernel. Each CPU figure was a single run. On December 30 the July program was run
five more times (33.1–34.7 s), then the version that repeats the CPU loop (32.7–33.5
s). The GPU time is stable; the July speedups were distorted by one slow CPU run.
What slowed the CPU in July was not recorded. All files are in `results/history/`.

The CPU baseline is one thread and a plain loop, not a tuned library, so none of
these speedups should be read as "GPU against CPU".

The tiled kernel consistently improves over naive CUDA. Its 1.30–1.54× measured
gain is much smaller than the ideal 32× global-load reduction because:

- hardware caches already rescue some naive requests;
- both kernels pay instruction, scheduling, and launch costs;
- the tiled kernel adds two barriers per K tile;
- its 1,024-thread blocks limit occupancy;
- one accumulator per thread exposes little instruction-level parallelism;
- shared-memory throughput and address calculations are not free.

The N=256 cuBLAS percentage is unusually high because tiny GEMMs are dominated
by fixed launch/setup overhead. N=1024 and N=4096 better represent steady-state
throughput.

## Why the custom kernel does not match cuBLAS

cuBLAS is not merely the same tiled kernel written more carefully. Its default
GEMM path applies heuristics to choose an implementation for the GPU, dimensions,
alignment, types, and workspace. NVIDIA documents that `CUBLAS_DEFAULT_MATH` is
the highest-performance mode and may use Tensor Cores when possible, while
pedantic mode prioritizes prescribed arithmetic
([cuBLAS math modes][cublas-docs]).

Important differences:

1. **Register tiling.** The custom kernel computes one C value per thread.
   Production GEMM lets a thread hold several accumulators in registers, reusing
   each loaded operand across multiple FMAs and increasing instruction-level
   parallelism.
2. **More levels of tiling.** cuBLAS coordinates DRAM, L2, shared memory,
   registers, and warp-level fragments. This project explicitly tiles only
   global-to-shared traffic.
3. **Tensor Cores.** Ampere Tensor Cores can execute matrix operations at much
   higher rates than ordinary FP32 CUDA lanes, subject to mode and precision.
4. **Asynchronous pipelines.** Optimized Ampere kernels can overlap loading the
   next tile with computing the current tile, often using multiple shared-memory
   stages. This kernel loads, stops at a barrier, computes, and stops again.
5. **Occupancy tuning.** cuBLAS selects block/warp shapes that balance registers,
   shared memory, active warps, and problem shape. The custom 1,024-thread block
   allows at most one such block on an SM.
6. **Vectorized memory operations and alignment.** Production kernels commonly
   move wider values and handle aligned fast paths.
7. **Specialized edge and shape kernels.** cuBLAS has variants for dimensions
   and layouts instead of forcing one shape to handle every case.
8. **Years of architecture-specific tuning.** Its instruction scheduling and
   resource use are tuned separately across GPU generations.

Reaching 11.61–14.46% of cuBLAS for the large measured cases is therefore an
honest starting point, not evidence that tiling failed. The custom kernel proves
the memory-reuse concept; cuBLAS shows how much deeper GEMM optimization goes.

## Part 3: integrating the existing neural network

### Preserving the original

The source project at `D:\Documents\nn-from-scratch` was read but never changed.
Before integration, SHA-256 hashes of `network.py`, `train.py`, `mnist.py`, and
`evaluation.py` were recorded. They were checked again afterward and remained
identical. See `nn_integration/SOURCE_PROVENANCE.md`.

The relevant sources were copied into `nn_integration`. That copy can evolve
without affecting the original project or its independent test evidence.

### Actual forward-pass matmuls

For batch size \(B=128\), the copied `network.py` performs:

| Operation | Left shape | Right shape | Output shape |
|---|---:|---:|---:|
| \(Z_1=XW_1\) | 128 × 784 | 784 × 128 | 128 × 128 |
| \(Z_2=A_1W_2\) | 128 × 128 | 128 × 64 | 128 × 64 |
| \(Z_3=A_2W_3\) | 128 × 64 | 64 × 10 | 128 × 10 |

Bias addition, ReLU, softmax, and cross-entropy remain NumPy operations.

### Actual backward-pass matmuls

| Operation | Left shape | Right shape | Output shape |
|---|---:|---:|---:|
| \(dW_3=A_2^TdZ_3\) | 64 × 128 | 128 × 10 | 64 × 10 |
| \(dA_2=dZ_3W_3^T\) | 128 × 10 | 10 × 64 | 128 × 64 |
| \(dW_2=A_1^TdZ_2\) | 128 × 128 | 128 × 64 | 128 × 64 |
| \(dA_1=dZ_2W_2^T\) | 128 × 64 | 64 × 128 | 128 × 128 |
| \(dW_1=X^TdZ_1\) | 784 × 128 | 128 × 128 | 784 × 128 |

Thus every one of the three forward and five backward matrix multiplications
uses the custom backend when `--backend cuda` is selected.

### Binding design

`CudaMatmul.__call__`:

1. checks that both inputs are 2-D and their inner dimensions match;
2. materializes C-contiguous float32 buffers (necessary for transposed views);
3. allocates the NumPy output;
4. passes raw pointers and M/K/N through `ctypes`;
5. the DLL allocates A, B, and C on the GPU;
6. it copies A and B host-to-device;
7. it launches the same 32 × 32 tiled kernel used in the benchmark;
8. it synchronizes and copies C device-to-host;
9. Python checks the native return code.

This design is simple to audit and requires no heavyweight Python GPU package.
Its expected performance weakness is equally clear: every one of thousands of
small matmuls pays allocation, synchronization, and PCIe-copy overhead.

### Real training measurement

Command:

```powershell
python .\nn_integration\benchmark_training.py --epochs 3 --no-download
```

Conditions:

- actual 60,000-example MNIST training split, not random matrices;
- 784-128-64-10 network;
- batch size 128;
- learning rate 0.05;
- seed 42;
- three shuffled training epochs;
- byte-identical initial parameters and identical shuffle order;
- NumPy 2.3.5, Python 3.14.0;
- one CUDA warm-up before timing.

| Backend | Epoch 1 | Epoch 2 | Epoch 3 | Mean epoch | Total timed training |
|---|---:|---:|---:|---:|---:|
| NumPy | 0.577 s | 0.575 s | 0.508 s | 0.554 s | 1.661 s |
| Custom tiled CUDA | 2.697 s | 3.335 s | 3.994 s | 3.342 s | 10.027 s |

\[
speedup = \frac{T_{NumPy}}{T_{CUDA}}
= \frac{0.5536}{3.3422}
= 0.1656\times.
\]

Three reruns on December 30, 2026 gave 4.83×, 3.47× and 6.38×, so the direction is
certain and the size is not.

So this integration is a **6.04× slowdown**, not a speedup. Reporting the ratio
as 0.166× avoids relabeling a slowdown as a positive speedup.

Correctness remained excellent:

| Metric | NumPy | custom CUDA | difference |
|---|---:|---:|---:|
| Final epoch loss | 0.2248994618 | 0.2248994612 | 6.596e-10 |
| Final training accuracy | 93.4567% | 93.4567% | 0 |

Across the CUDA training run:

- custom matmul calls: 11,256;
- input bytes presented to the binding: 2,268,354,048;
- output bytes returned: 898,167,552;
- time inside native calls: 8.592 seconds;
- whole timed CUDA training: 10.027 seconds.

Native calls therefore consumed about 85.7% of CUDA training time. The problem is
not that GPUs are intrinsically slow. The layer matrices are small, NumPy's CPU
BLAS is highly optimized, and the binding repeatedly moves data across PCIe. How the
8.592 seconds divide between allocation, copying and computing was not measured, and
the CUDA epochs got slower during the run (2.697 to 3.994 s) for an unknown reason.

A serious accelerated design would:

- store weights on the GPU for the entire training run;
- keep activations and gradients on the GPU across a full step;
- implement/fuse bias, ReLU, softmax, and gradient elementwise operations;
- reuse a memory pool rather than calling `cudaMalloc` per operation;
- use streams or a single extension call for the whole train step;
- compare against cuBLAS/CuPy as a production baseline.

That would be a broader GPU neural-network runtime. This project deliberately
keeps the matrix kernel visible and measures the architectural cost honestly.

## Part 4: roofline analysis

### What “compute-bound” and “memory-bound” mean

A roofline plot uses:

- horizontal position: arithmetic intensity, FLOPs per byte fetched from DRAM;
- vertical position: achieved FLOP/s;
- diagonal roof: memory bandwidth × arithmetic intensity;
- horizontal roof: peak compute throughput.

At low arithmetic intensity, memory sets the lower roof. A kernel that also runs
close to that roof is **memory-bound**. More compute units would not help much, but
reducing bytes or increasing reuse could.

At high arithmetic intensity, there is enough work per byte to saturate
arithmetic hardware. A kernel close to that roof is **compute-bound**. More bandwidth alone would
not raise its roof, but better instruction scheduling or compute hardware could.

A kernel far below both roofs is neither: something the roofline does not show is
holding it back.

The ridge point where the two roofs meet is:

\[
AI_{ridge} = \frac{Peak\ FLOP/s}{Peak\ bytes/s}.
\]

### Theoretical roof for this exact GPU

For compute capability 8.6, this device has 128 FP32 lanes per SM. CUDA reports
16 SMs and a 1.500 GHz maximum clock:

\[
Peak_{FP32}
= 16\ SM
\times128\ FP32\ lanes/SM
\times2\ FLOPs/cycle
\times1.500\times10^9\ cycles/s
= 6.144\times10^{12}\ FLOP/s.
\]

The factor two is one fused multiply-add per lane per cycle.

CUDA reports a 6,001 MHz GDDR memory clock and a 128-bit bus. GDDR transfers on
both clock edges:

\[
Peak_{memory}
= 2
\times6.001\times10^9
\times\frac{128}{8}
= 192.032\times10^9\ bytes/s
=192.032\ GB/s.
\]

Therefore:

\[
AI_{ridge}
=\frac{6144\ GFLOP/s}{192.032\ GB/s}
=31.995\ FLOP/byte.
\]

These are theoretical ceilings, not promises. Thermal/power limits, instruction
mix, occupancy, synchronization, and imperfect transfers reduce achieved rates.

### Logical prediction before profiling

| Kernel | Logical arithmetic intensity | Position relative to 31.995 FLOP/B | Prediction (without caches) |
|---|---:|---:|---|
| naive | approximately 0.25 FLOP/B | far left | limited by memory |
| tiled 32 × 32 | approximately 8.0 FLOP/B | left | limited by memory, but less severely |

The measurement below does not confirm this prediction.

Tiling moves the kernel right by about 32×. It does not automatically cross the
ridge. A further register tile could reuse shared-memory operands across several
outputs and move arithmetic intensity higher.

### Nsight metrics and actual calculation

`scripts/profile_roofline.ps1` collects these for each kernel:

- `gpu__time_duration.sum`;
- `dram__bytes_read.sum`;
- `dram__bytes_write.sum`;
- FP32 thread-instruction counts for FFMA, FADD, and FMUL.

The parser computes:

\[
FLOPs_{SASS}=2(FFMA)+FADD+FMUL,
\]

\[
Achieved\ FLOP/s = FLOPs_{SASS}/duration,
\]

\[
Achieved\ DRAM\ bandwidth
=(DRAM\ read\ bytes+DRAM\ write\ bytes)/duration,
\]

\[
AI_{measured}
=FLOPs_{SASS}/DRAM\ bytes.
\]

Counting executed SASS FP32 instructions makes “achieved FLOPS” a profiler-based
measurement rather than only assuming \(2N^3\). The report also includes
\(2N^3/duration\) as a cross-check.

### Actual Nsight Compute results

These counters were collected on July 23, 2026 at N=4096 with Nsight Compute
2026.2.1. “SASS GFLOP/s” counts the FP32 instructions the GPU actually executed,
not merely the source-level \(2N^3\) formula.

| Kernel | duration | executed FP32 FLOPs | SASS GFLOP/s | DRAM bytes | DRAM GB/s | measured FLOP/B | ridge | share of peak bandwidth |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| naive | 386.081 ms | 137,438,953,472 | 355.98 | 9.914 GB | 25.68 | 13.863 | 31.995 | 13.37% |
| tiled | 310.080 ms | 137,438,953,472 | 443.24 | 9.199 GB | 29.67 | 14.940 | 31.995 | 15.45% |

The FFMA counter was 68,719,476,736 for each kernel, exactly \(4096^3\).
Each FFMA counts as two FP32 operations, giving 137,438,953,472 FLOPs. FADD and
FMUL counters were zero because the compiler generated fused instructions.

The actual counter comparison is:

| Effect of tiling | measured change |
|---|---:|
| Kernel duration | 386.081 ms → 310.080 ms, **19.69% lower** |
| Executed throughput | 355.98 → 443.24 GFLOP/s, **1.245×** |
| DRAM reads | 9.846 → 9.131 GB, **7.26% lower** |
| Total DRAM bytes | 9.914 → 9.199 GB, **7.21% lower** |
| Achieved DRAM bandwidth | 25.68 → 29.67 GB/s, **15.53% higher** |
| Measured arithmetic intensity | 13.863 → 14.940 FLOP/B, **7.78% higher** |
| Fraction of applicable memory roof | 13.37% → 15.45% |

Both points lie left of the 31.995-FLOP/byte ridge, so the bandwidth roof is the one
that applies to them. **Neither kernel is shown to be memory-bound**: they use 13.37%
and 15.45% of the DRAM bandwidth. Tiling moved the measured point
to the right and upward: less data reached DRAM, more work was performed per
DRAM byte, and throughput increased. It did not move far enough to cross the
ridge.

The measured improvement is much smaller than the ideal 32× reuse factor.
That is not a contradiction. The logical model counts every source-level global
load before caching:

- naive logical traffic: 549.823 GB and 0.250 FLOP/B;
- tiled logical traffic: 17.247 GB and 7.969 FLOP/B.

Nsight counts bytes that actually reached DRAM **after** L1/L2 caching. The
naive kernel's repeated requests were already served heavily by caches, reducing
its physical DRAM traffic to 9.914 GB. Explicit tiling still reduced that to
9.199 GB, but cache behavior narrowed the physical difference.

Neither kernel approaches the diagonal roof: the naive point achieves 13.37%
of its applicable roof and tiled achieves 15.45%. A kernel held back by DRAM
bandwidth would be close to 100%. The 1,024-thread block permits only
66.67% theoretical warp occupancy on this GPU, and the kernels also face
dependency latency, address instructions, shared-memory operations, and—in the
tiled version—two block barriers per K tile. Which of these matters most is not known: the
saved profile holds only duration, DRAM bytes and FP32 instruction counts. Finding out
needs the warp-stall and L1/L2 metrics of Nsight Compute.

![Measured RTX 3050 Laptop GPU roofline](results/roofline.png)

The authoritative raw and derived artifacts are:

- `results\ncu_naive.ncu-rep` and `results\ncu_tiled.ncu-rep`;
- `results\ncu_naive.csv` and `results\ncu_tiled.csv`;
- `results\roofline_results.json`;
- `results\roofline_results.csv`;
- `results\roofline.png`.

### Running the Nsight roofline measurement

Preferred one-time setting for this personal development laptop:

1. Open the **NVIDIA App** as an administrator.
2. Go to **System > Advanced > Developer > Manage GPU Performance Counters**.
3. Choose **Allow access to the GPU performance counters by all users**.
4. Close the app.
5. In the project root, run:

   ```powershell
   .\scripts\profile_roofline.ps1
   ```

Session-only alternative: open PowerShell with **Run as administrator**, change
to the project root, and run the same command.

The supplied wrapper performs that session-only elevation and displays the
standard Windows UAC prompt:

```powershell
.\scripts\profile_roofline_as_admin.ps1
```

Click **Yes** at the UAC prompt. It elevates only the profiling process and does
not change the persistent NVIDIA counter policy.

The script writes:

- `results\ncu_naive.ncu-rep` and `results\ncu_tiled.ncu-rep`;
- raw `ncu_naive.csv` and `ncu_tiled.csv`;
- parsed `roofline_results.csv`;
- complete `roofline_results.json`;
- `roofline.png`.

Nsight UI alternative:

1. Open Nsight Compute as Administrator.
2. Create a new activity for `build\matmul_benchmark.exe`.
3. Use arguments `--profile naive --profile-size 4096`.
4. Select a metric set containing GPU duration, DRAM bytes, and FP32 SASS
   instruction counts.
5. Profile and export the report.
6. Repeat with `--profile tiled --profile-size 4096`.

The CLI path is preferable because it records exact metrics and performs all
calculations reproducibly.

## Commands to verify every part

Run these from the project root in PowerShell.

### 1. Confirm toolchain and GPU

```powershell
& "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" --version
nvidia-smi
```

Expected: CUDA 13.3 and `NVIDIA GeForce RTX 3050 Laptop GPU`.

### 2. Compile the executable and DLL

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\build.ps1
Get-Item .\build\matmul_benchmark.exe, .\build\cuda_matmul.dll
```

### 3. Query device roof inputs

```powershell
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64;$env:Path"
.\build\matmul_benchmark.exe --device-info
```

### 4. Exercise partial-tile correctness in native CUDA

```powershell
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64;$env:Path"
.\build\matmul_benchmark.exe --sizes 31,64 --warmup 1 --iterations 2 `
    --output .\results\boundary_check.csv
```

Expected: naive, tiled, and cuBLAS each print `correct=yes`.

### 5. Run the required benchmark

```powershell
.\scripts\run_benchmarks.ps1
Import-Csv .\results\benchmark_results.csv | Format-Table
```

### 6. Compare prescribed FP32 cuBLAS

```powershell
.\scripts\run_benchmarks.ps1 -Sizes "256,1024,4096" -PedanticCublas
```

Do this as a separate numerical/performance experiment; it overwrites the
default result CSV unless the script/output is adjusted.

### 7. Verify DLL output against NumPy element by element

```powershell
python .\scripts\verify_correctness.py
```

Expected hand result:

```text
[[ 58.  64.]
 [139. 154.]]
```

### 8. Run all automated tests

```powershell
python -m pytest -q
```

Expected current result: `10 passed`.

### 9. Smoke-test copied neural-network training

```powershell
python .\nn_integration\train.py --backend numpy --epochs 1 `
    --limit-train 1024 --limit-test 256 --no-download `
    --output-dir .\nn_integration\artifacts\numpy-smoke

python .\nn_integration\train.py --backend cuda --epochs 1 `
    --limit-train 1024 --limit-test 256 --no-download `
    --output-dir .\nn_integration\artifacts\cuda-smoke
```

### 10. Reproduce real training timing

```powershell
python .\nn_integration\benchmark_training.py --epochs 3 --no-download
Get-Content .\results\nn_training_results.json
```

Do not use `--limit-train` for the reported result; the required measurement is
the full 60,000-example training split.

### 11. Confirm the original network remains unchanged

```powershell
Get-FileHash -Algorithm SHA256 `
    D:\Documents\nn-from-scratch\network.py, `
    D:\Documents\nn-from-scratch\train.py, `
    D:\Documents\nn-from-scratch\mnist.py, `
    D:\Documents\nn-from-scratch\evaluation.py
```

Compare with `nn_integration\SOURCE_PROVENANCE.md`.

### 12. Collect and plot actual roofline data

```powershell
.\scripts\profile_roofline.ps1
Import-Csv .\results\roofline_results.csv | Format-Table
```

If `ERR_NVGPUCTRPERM` appears, follow the administrator setting above. This
cannot be solved inside CUDA source code; it is an intentional driver security
policy.

## What to verify manually

Automated tests are necessary, but for a first CUDA project the following
manual checks make the reasoning tangible:

1. Read the hand-worked 2 × 3 by 3 × 2 output from
   `scripts\verify_correctness.py`. For each of four elements, calculate the dot
   product on paper and compare both NumPy and CUDA values.
2. Change one matrix shape to cross 32 in M, K, and N, such as 37 × 65 by
   65 × 19. Confirm the binding still matches `np.matmul`; this specifically
   tests partial tiles and zero padding.
3. Temporarily print `grid` and `block` for N=1024. Confirm `(32,32)` blocks and
   `(32,32)` threads, then derive the 1,048,576 output threads yourself.
4. Put a deliberate error in one kernel expression, rebuild, and see the
   benchmark fail correctness. Then undo it. This proves the validation is
   actually observing kernel output.
5. Inspect `src\matmul_kernels.cu`. Verify no thread in the tiled kernel can
   return before a barrier and that both tile arrays are initialized on every
   phase.
6. Verify that `network.py` contains no `@` operator in forward or backward and
   that each of the eight products calls `self._matmul`.
7. Compare the NumPy and CUDA final loss/accuracy in
   `results\nn_training_results.json`. Timing without matching training behavior
   would not be a valid performance result.
8. Watch GPU utilization during N=4096 with `nvidia-smi` or Task Manager. Tiny
   cases may finish too quickly to appear; the large case should be visible.
9. Open each `.ncu-rep` in Nsight Compute after profiling. Confirm the selected
   kernel name is `matmul_naive_kernel` or `matmul_tiled_kernel`, not cuBLAS or a
   memory-copy kernel.
10. Check that the plotted arithmetic intensity and throughput equal the raw
    counter formulas. Treat the JSON as a convenient calculation, not as a
    substitute for understanding the units.
11. Re-run the original `nn-from-scratch` tests in its own directory and compare
    the four SHA-256 hashes. This confirms independence.
12. Repeat performance runs while plugged in, with a stable power mode and no
    major background workload. Laptop GPU clocks are power/temperature
    sensitive; report the condition with any new numbers.

## Likely Interview Questions

### 1. How does a CUDA thread know which output element to compute?

The host launches a two-dimensional grid of two-dimensional blocks. Inside the
kernel, a thread combines its block coordinate and local coordinate:

```text
row = blockIdx.y * blockDim.y + threadIdx.y
col = blockIdx.x * blockDim.x + threadIdx.x
```

That mapping is one-to-one for valid output coordinates. Ceiling-divided grid
dimensions cover the edges, and a bounds check prevents invalid loads/stores.
For N=1024 and a 32 × 32 block, both grid axes contain 32 blocks.

### 2. Is the naive GPU kernel memory-bound?

Each output thread performs a dot product but independently loads K values from
A and K from B. Without cache reuse, that is approximately 8K bytes for 2K
FLOPs, or only 0.25 FLOP/byte. This GPU's compute-to-bandwidth ridge is about
32 FLOP/byte, so on paper memory should run out long before arithmetic does.

The profile says otherwise. Caches cut the real traffic to 9.9 GB (13.9 FLOP/byte),
and the kernel uses 25.7 of 192 GB/s, about 13%. That is not a kernel waiting for DRAM
bandwidth. It may still wait for memory latency or cache bandwidth, but the saved
counters cannot show that.

### 3. Why does shared memory reduce global-memory traffic?

An input tile loaded from DRAM is useful to many outputs in the same block. The
tiled kernel has each thread load one A and one B element once. After a barrier,
32 different output calculations reuse each value from on-chip shared memory.
The ideal global-load reduction is about the tile width, 32. The computation
count stays \(2N^3\); the bytes per computation fall.

### 4. Why are there two `__syncthreads()` calls per tile?

The first prevents any thread from reading the tile before every thread has
written its assigned element. The second prevents a thread that finishes its 32
FMAs early from overwriting shared memory for the next K tile while another
thread is still reading the current one. Both are correctness barriers, not
merely timing hints.

### 5. What is a warp, and why does warp divergence hurt?

A warp is the 32-thread scheduling unit. Its lanes execute the same instruction
stream in SIMT style. If a branch sends some lanes down one path and others down
another, the warp generally executes both paths with different lanes masked,
reducing useful parallel work. Here the main loops are uniform. Only partial
edge tiles have lanes that differ in load/store validity.

### 6. What is memory coalescing in this kernel?

When adjacent lanes access adjacent global addresses, hardware can serve the
warp with a small number of wide transactions instead of many scattered ones.
Because `threadIdx.x` changes across a warp and matrices are row-major, tile
loads access adjacent columns. The B loads in both kernels are naturally
coalesced. A values used in the naive dot-product can be broadcast within each
warp because every lane requests the same A[row, inner].

### 7. Why use a 32 × 32 tile instead of 16 × 16?

It provides 32-way tile reuse and aligns a warp with one tile row, making the
load pattern easy to explain. It also uses the maximum 1,024 threads per block,
which may reduce occupancy. A 16 × 16 block has only 256 threads and can allow
more blocks per SM, but offers a smaller tile unless each thread computes
multiple outputs. The correct answer is empirical: benchmark alternatives and
inspect resource/occupancy data.

### 8. What is occupancy, and is maximum occupancy always best?

Occupancy is active warps divided by the architectural maximum active warps on
an SM. More active warps help hide latency when one warp waits for memory or a
dependency. This 1,024-thread block can limit the number of resident blocks.
Maximum occupancy is not automatically maximum performance: using more
registers per thread can reduce occupancy while increasing reuse and
instruction-level parallelism. Occupancy is a constraint and diagnostic, not an
optimization goal by itself.

### 9. Why does the tiled kernel improve by only 1.30–1.54×, not 32×?

The 32× figure describes ideal logical input-load reduction, not total runtime.
The naive kernel benefits from L1/L2 caching and broadcasts. Tiling introduces
shared-memory instructions and two barriers per phase. Both kernels still have
only one accumulator per thread, and the large block constrains occupancy.
Runtime includes every bottleneck, so eliminating one source of traffic cannot
produce the logical traffic ratio as a guaranteed speedup.

### 10. Why is cuBLAS much faster?

cuBLAS uses architecture- and shape-specific kernels selected by heuristics. It
adds register tiling, warp-level matrix operations, asynchronous multistage
loading, vectorized accesses, carefully tuned occupancy, and potentially Tensor
Cores. This custom kernel implements one important optimization level only:
global-to-shared tiling. Comparing against cuBLAS reveals the distance between a
correct educational kernel and production GEMM.

### 11. Is the cuBLAS comparison fair?

It is fair for the stated question: all GPU methods reuse the same resident
float32 inputs, are warmed up, and are timed with CUDA events around
multiplication only. Default cuBLAS math may choose Tensor Cores and a different
precision path; that is intentional for comparison with NVIDIA's production
high-performance default. The `--cublas-pedantic` option offers a stricter FP32
comparison. Neither kernel-only result includes PCIe transfer time.

### 12. What is the difference between latency and throughput here?

Latency is how long one multiplication takes. Throughput is the rate of
operations, reported in GFLOP/s. A tiny N=256 multiplication has low latency but
cannot fully amortize launch/setup overhead, so throughput is lower and
comparisons can be distorted. N=1024 and N=4096 expose steady-state behavior
better. For neural-network batches, many small calls make fixed latency crucial.

### 13. What does compute-bound versus memory-bound mean, and how do you tell?

Compute-bound means the kernel is held back by arithmetic capacity; memory-bound
means it is held back by DRAM bandwidth. Divide achieved FLOPs by DRAM bytes to get arithmetic
intensity and compare it with peak FLOP/s divided by peak bandwidth. Below the
ridge, the memory roof is lower. Above it, the compute roof is lower. Then check how
close the kernel is to that roof. Both kernels here are left of the ridge but reach
only 13–15% of the memory roof, so neither label fits. Nsight
counters are important because caches can make actual DRAM bytes differ from a
source-level traffic model.

### 14. Which bottleneck does tiling address?

It addresses redundant global-memory traffic. It moves arithmetic intensity
rightward by reusing input values from shared memory. It does not directly fix
low instruction-level parallelism, limited occupancy, synchronization cost, or
Tensor Core underuse. A strong explanation names both what an optimization
changes and what it leaves unchanged.

### 15. Why use CUDA events instead of CPU timers for kernels?

Kernel launches are asynchronous: a CPU timer around the launch may measure
only enqueue time. CUDA events are recorded in the GPU stream and the stop event
is synchronized, so elapsed time covers GPU execution in that stream. The CPU
baseline uses a CPU wall-clock timer because it executes synchronously on the
host.

### 16. Why does the neural-network CUDA version run slower?

The benchmark matrices are large and resident on the GPU. The network matrices
are mostly small and the rest of the network remains on the CPU. Every custom
call allocates three GPU buffers, copies inputs over PCIe, launches, synchronizes,
and copies output back. It does this 11,256 times in three epochs. NumPy's tuned
CPU BLAS handles those small matrices without a device boundary. Kernel
throughput alone cannot compensate for thousands of fixed overheads.

### 17. How would you make the neural-network integration genuinely faster?

Move ownership of the model state to the GPU: allocate weights once, keep batch
activations/gradients on device, reuse memory, and execute bias, activation,
softmax, loss, and update operations there. Fuse compatible elementwise
operations and reduce Python/native crossings. Then compare the custom kernel
with cuBLAS and profile whole training steps. The key is avoiding device
round-trips, not merely replacing the `@` token.

### 18. Why do floating-point results differ from the CPU?

Floating-point addition is not associative. Parallel reductions, fused
multiply-add, different tiling, and Tensor Core modes can change operation order
or intermediate precision. Small numerical differences are expected even when
algorithms are mathematically equivalent. Correctness uses tolerances and also
checks that full training loss/accuracy remains aligned.

### 19. How does the kernel handle sizes that are not multiples of 32?

Grid dimensions use ceiling division. During each phase, an out-of-range A or B
load writes zero into shared memory. All threads still reach the barriers. At
the end, only threads with a valid output row and column store C. Zero padding
does not change valid dot products and avoids illegal memory accesses.

### 20. How would you further optimize the tiled kernel?

First use Nsight to identify the current limiter. Likely experiments include
16 × 16 or warp-specialized blocks, multiple output elements per thread,
register tiling, vectorized loads, transposed/padded shared layouts where needed
to avoid bank conflicts, `cp.async` multistage double buffering on Ampere,
separate aligned/edge kernels, and Tensor Core WMMA for acceptable precision.
Each change should be benchmarked across shapes and checked numerically; stacking
optimizations without measurement makes attribution impossible.

### 21. What are shared-memory bank conflicts?

Shared memory is divided into banks that can serve different addresses
concurrently. If lanes in a warp request different addresses that map to the
same bank, accesses may serialize; a broadcast of one shared address is handled
specially. In this kernel, `b_tile[inner][threadIdx.x]` walks adjacent banks and
`a_tile[threadIdx.y][inner]` is a warp-wide broadcast. More complex transpose
tiles often need padding, such as `[32][33]`, to avoid conflicts.

### 22. Why is \(2N^3\) used for GFLOP/s?

There are \(N^2\) output elements and each length-N dot product performs N
multiplications and approximately N additions. Performance convention counts
that as \(2N\) operations per output, hence \(2N^3\). The exact scalar expression
has N-1 additions, but using \(2N^3\) is the standard GEMM convention and makes
comparisons with cuBLAS meaningful.

### 23. What would you change for rectangular matrices?

The kernels and DLL already accept M, K, and N independently. Performance tuning
would no longer assume one square tile is best for every dimension. Very narrow
N or M may need different block shapes; small K reduces reuse; tall-skinny GEMM
may favor specialized scheduling. The benchmark currently focuses on square
sizes because that is the required controlled comparison.

### 24. What did Nsight Compute add beyond timing?

Timing says which kernel is faster but not why. Nsight provides executed FP32
instruction counts, DRAM bytes, duration, occupancy/resource information, and
stall/throughput metrics. Those support an evidence-based roofline point and can
separate bandwidth, compute, synchronization, and latency limitations. The
profiler's current counter-permission error is an OS/driver policy, so the
collection code and manual enablement are both recorded rather than replacing
actual counters with guesses.

## Reproducibility notes

- Laptop performance changes with power adapter, thermal state, and background
  work. Repeat runs and report distribution if publishing final numbers.
- The CPU baseline is single-process C++ source but compiler vectorization is
  allowed by `-O3`.
- CUDA event values exclude allocation and transfer; NN wall time includes them.
- cuBLAS default math is the production-performance comparison. Record pedantic
  mode separately if used.
- Result CSV/JSON files are machine-readable evidence. Documentation tables are
  rounded for readability.
- The reported roofline uses actual Nsight SASS and DRAM counters; logical
  traffic values are kept separately and are never presented as measured bytes.

[rtx-specs]: https://www.nvidia.com/en-us/geforce/laptops/30-series/
[cuda-hierarchy]: https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html
[cuda-sync]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
[cublas-docs]: https://docs.nvidia.com/cuda/cublas/index.html
[counter-permission]: https://developer.nvidia.com/nvidia-development-tools-solutions-ERR_NVGPUCTRPERM-permission-issue-performance-counters
