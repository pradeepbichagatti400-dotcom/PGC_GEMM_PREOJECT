\# K1 Baseline Record — Naive FP32 CUDA GEMM



\## 1. Implementation

\- Kernel: K1 — Naive FP32 CUDA GEMM

\- Language: CUDA C++

\- Precision: FP32

\- Matrix layout: Row-major

\- Thread mapping: One CUDA thread per output element

\- Block dimensions: 16 x 16

\- GPU: NVIDIA GeForce RTX 5060 Ti 16 GB

\- Compute capability: 12.0

\- CUDA Toolkit: 13.4

\- Architecture target: sm\_120



\## 2. Preserved Files

\- Source: src/custom\_cuda/versions/gemm\_naive\_fp32\_v1.cu

\- Executable: build/gemm\_naive\_fp32\_v1.exe



\## 3. Source SHA-256

8a74f6c75e5ad0078d567e4118e6a4a63950caa9e481e11370afae63ffee1009



\## 4. Validation

\- Validation cases: 7

\- Correctness passed: 7

\- Correctness failed: 0

\- Iterations per case: 100

\- Warm-up launches: 10



\## 5. Benchmark Results

\- 1024 x 1024 x 1024

\- Average GPU time: 1.39342785 ms

\- Throughput: 1541.15166410 GFLOPS

\- Maximum absolute error: 0.00000358

\- RMS error: 0.00000140

\- Correctness: PASS



\## 6. Result Files

\- experiments/raw\_results/k1\_256x256x256\_initial.txt

\- experiments/raw\_results/k1\_1024\_trials.csv

\- experiments/raw\_results/k1\_validation.csv

\- experiments/raw\_results/k1\_automated\_run.txt



\## 7. Status

K1 source and executable preserved as version 1.

Seven preliminary validation cases passed.

The seven validation cases are not the official 16 research workloads.

This record does not constitute final benchmark certification.

