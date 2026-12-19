\# K1 Repeated Benchmark Analysis



\## 1. Experiment identification



\- Kernel: K1 — Naive FP32 CUDA GEMM

\- Precision: FP32

\- Matrix layout: Row-major

\- GPU: NVIDIA GeForce RTX 5060 Ti 16 GB

\- CUDA Toolkit: 13.4

\- Compiler: NVCC

\- Optimization flag: -O3

\- GPU architecture target: sm\_120



\## 2. Benchmark methodology



\- Approved workloads: 16

\- Independent process trials per workload: 5

\- GPU timing iterations per trial: 100

\- Total benchmark trials: 80

\- Timing method: CUDA events

\- Correctness checked against CPU reference implementation.



\## 3. Validation outcome



\- Total trials: 80

\- Passed: 80

\- Failed: 0

\- Correctness failures: 0



\## 4. Statistical analysis



The following metrics were calculated for every workload:



\- Mean GPU execution time

\- Median GPU execution time

\- Sample standard deviation

\- Coefficient of variation (CV)

\- Mean and median GFLOPS

\- Maximum absolute error

\- RMS error



Detailed results are stored in:



`experiments/raw\_results/k1\_statistical\_summary.csv`



\## 5. Raw experimental evidence



\- `k1\_repeated\_trials.txt`

\- `k1\_official\_workload\_pass1.txt`

\- `k1\_official\_workload\_pass1.csv`

\- `k1\_statistical\_summary.csv`



The original raw measurements are preserved.



\## 6. Initial observations



\- W04 achieved the highest mean throughput at approximately 1542.87 GFLOPS.

\- W12 was the largest workload and averaged approximately 5.609 ms.

\- W07, W10 and W04 showed particularly low timing variation.

\- W13 and W14 showed higher timing variation.

\- Decode-style workloads demonstrated lower throughput for small output-row counts.



\## 7. Interpretation



K1 establishes the naive global-memory CUDA GEMM baseline.



The results provide a reference for comparing future implementations using identical workloads, FP32 precision, row-major layout and measurement methodology.



The observations are preliminary performance findings, not universal conclusions about GPU GEMM performance.



\## 8. Status



K1 repeated benchmarking: COMPLETED.



Correctness validation: PASSED.



Statistical analysis: COMPLETED.



Next implementation: K2 — Shared-Memory Tiled GEMM.



The K2 implementation must preserve the approved FP32 precision and row-major matrix layout.



