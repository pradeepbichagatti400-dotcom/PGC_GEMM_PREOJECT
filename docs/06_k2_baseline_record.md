\# K2 Baseline Record — Shared-Memory Tiled FP32 GEMM



\*\*Project:\*\* CUDA GEMM Research  

\*\*Experiment:\*\* K2 — Shared-Memory Tiled GEMM  

\*\*Date:\*\* 19 December 2026  

\*\*Status:\*\* Completed



\## 1. Objective



The objective of K2 was to improve the performance of the K1 naive FP32 GEMM implementation by introducing shared-memory tiling.



K2 serves as the first optimized CUDA GEMM implementation and provides a baseline for further optimization experiments.



\## 2. Implementation Details



\*\*Source file:\*\* `src/custom\_cuda/gemm\_tiled\_fp32.cu`



\*\*Executable:\*\* `build/gemm\_tiled\_fp32.exe`



Implementation characteristics:



\- FP32 matrix multiplication.

\- Row-major matrix storage.

\- 16×16 output tile.

\- 16×16 shared-memory tiles for matrices A and B.

\- 256 CUDA threads per block.

\- Shared-memory loading and reuse.

\- Boundary checks for matrix dimensions.

\- FP32 accumulation.

\- CPU reference implementation for correctness verification.



\### CUDA configuration



| Parameter | Configuration |

|---|---|

| Output tile | 16×16 |

| Shared-memory A tile | 16×16

