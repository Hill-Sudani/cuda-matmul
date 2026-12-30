# Completion Audit

Audit date: July 23, 2026  
Authoritative project: `D:\Documents\cuda-matmul`  
GPU: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6

This audit maps every requested deliverable to current-state evidence. A passing
test is cited only where that test actually exercises the requirement.

`results/benchmark_results.csv` was regenerated on July 24 and December 30, 2026,
after this audit was first written; the last run times the CPU five times instead of
once. The throughput figures in requirement 6 below match the December run, and
requirement 13 was corrected: the measurements do not show that either kernel is
memory-bound. Every other line still refers to the July 23
session. `scripts\verify.py docs` re-checks the documentation against the CSV
and fails if the two drift apart again.

## Numbered project requirements

| # | Requirement | Status | Authoritative evidence |
|---:|---|---|---|
| 1 | Plain CPU triple-loop matmul | Complete | `src/benchmark.cu::cpu_matmul`; three nested row/inner/column loops; benchmark CSV contains all three required sizes |
| 2 | One-thread-per-output naive CUDA kernel | Complete | `src/matmul_kernels.cu::matmul_naive_kernel`; unique row/column mapping and one C store per valid thread |
| 3 | Shared-memory tiled CUDA kernel | Complete | `src/matmul_kernels.cu::matmul_tiled_kernel`; two 32 × 32 shared arrays, cooperative loads, two barriers, tile reuse |
| 4 | CPU/naive/tiled benchmark at multiple sizes and speedups | Complete | `results/benchmark_results.csv`: N=256, 1024, 4096; timing, GFLOP/s, speedup, correctness, and errors |
| 5 | cuBLAS at the same sizes | Complete | `cublasSgemm` path in `src/benchmark.cu`; same three rows in `benchmark_results.csv` |
| 6 | Tiled proximity to cuBLAS and gap explanation | Complete | `ARCHITECTURE.md`, “Why the custom kernel does not match cuBLAS”; measured 35.15%, 11.61%, and 14.46% |
| 7 | Identify real NN forward/backward matmuls | Complete | Eight shape-specific operations documented in `ARCHITECTURE.md`; copied implementation in `nn_integration/network.py` |
| 8 | Replace NumPy forward and ideally backward matmuls | Complete | Three forward and all five backward sites call injected `self._matmul`; tests verify eight calls and shapes; `ctypes` reaches `cuda_matmul.dll` |
| 9 | Real-training before/after measurement | Complete | `results/nn_training_results.json`: full 60,000-example MNIST split, 3 epochs, NumPy 0.554 s/epoch, custom CUDA 3.342 s/epoch, 0.166× ratio |
| 10 | Do not modify original NN | Complete | Copied sources live under `nn_integration`; original four SHA-256 hashes still match `nn_integration/SOURCE_PROVENANCE.md` |
| 11 | Theoretical peak compute and bandwidth | Complete | Runtime/device derivation in `ARCHITECTURE.md`: 6.144 TFLOP/s, 192.032 GB/s, 31.995 FLOP/B ridge |
| 12 | Nsight actual FLOP/s and bandwidth for both kernels | Complete | Raw `.ncu-rep`/CSV files plus `roofline_results.json`: naive 355.98 GFLOP/s and 25.68 GB/s; tiled 443.24 GFLOP/s and 29.67 GB/s |
| 13 | Actual roofline plot, bound classification, and explanation | Complete | `results/roofline.png`, CSV/JSON, and detailed `ARCHITECTURE.md` analysis; both measured points lie left of the ridge but use only 13.37% and 15.45% of peak bandwidth, so the limiter is not identified |

## Critical documentation requirements

| Documentation requirement | Evidence |
|---|---|
| Concrete grid/block/thread explanation | `ARCHITECTURE.md`, “CUDA execution model applied to this kernel”; 32 × 32 threads, explicit grids for N=1024 and N=4096 |
| Naive memory-traffic derivation and tiled fix | Logical 0.250 versus 7.969–8.0 FLOP/B derivations plus measured DRAM counter discussion |
| Actual four-method benchmark table | Timing, GFLOP/s, and speedup tables for N=256, 1024, 4096 |
| Actual roofline numbers and plain-English classification | Nsight table, counter formulas, measured plot, cache/reuse interpretation |
| Actual NN timings | Full-dataset per-epoch table, ratio, correctness, transfer/call accounting |
| At least 15 detailed interview Q&As | Section contains 24 numbered questions with model answers |
| Manual correctness guidance | “What to verify manually” contains 12 concrete checks |
| Specific verification commands | “Commands to verify every part” contains 12 command groups |

## Final verification evidence

- `scripts\build.ps1` completed directly in `D:\Documents\cuda-matmul`.
- `python -m pytest -q`: **10 passed**.
- Hand-worked 2 × 3 by 3 × 2 output matched NumPy element by element.
- Non-tile-aligned 37 × 65 by 65 × 19 output matched NumPy; maximum absolute
  error was `3.815e-06`.
- Native N=31 and N=256 final validation: CPU, naive, tiled, and cuBLAS all
  reported `correct=yes`.
- Compute Sanitizer memcheck: **0 errors**.
- Compute Sanitizer racecheck: **0 errors, 0 warnings**.
- Nsight parser regenerated JSON, CSV, and PNG from the saved raw counter CSVs.
- The plotted roofline was visually inspected; both labels and points are
  readable and the ridge is shown at 31.995 FLOP/byte.
- Original NN SHA-256 hashes after all work:

  - `network.py`: `902F0D8622BF147F3F6BB1927A227EF626D04F06585903A525951C292C90CEE4`
  - `train.py`: `D41226F3E84FB5C505B55A10898AF478E67FC9805CC58D233AA3102C47D79949`
  - `mnist.py`: `CEF9A4E41DC5D20CDAF2299BAEB1EF730947922446B4E2D4A3BD92826FF2B5E0`
  - `evaluation.py`: `E87A73E20191BFFBC158EEDAB1A89CABCE22933E58E750705D06BC849B96D82A`

## Interpretation guardrails

- Core benchmark GPU times exclude allocation and PCIe copies; NN wall times
  include them. They answer different questions and are labeled accordingly.
- Nsight duration differs from ordinary event timing because profiling performs
  counter collection/replay. Roofline throughput and bandwidth use the same
  Nsight duration, keeping each point internally consistent.
- Logical memory traffic models source-level requests before caches. Actual
  roofline intensity uses DRAM counters after caches. The documentation keeps
  these values separate.
- The NN “speedup” is honestly reported as 0.166×, meaning a 6.04× slowdown.
  Matching final loss and accuracy prove that timing did not compare different
  training computations.

