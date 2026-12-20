

\# L2 CUTLASS FP32 GEMM Baseline Record



\## 1. Overview



L2 is the CUTLASS-based FP32 General Matrix Multiplication (GEMM) implementation in this research project.



It uses NVIDIA CUTLASS to execute matrix multiplication on the GPU. The implementation provides a library-based comparison against the custom CUDA kernels (K1–K4) and the cuBLAS implementation (L1).



\## 2. Implementation Details



\- Version: L2

\- Library: NVIDIA CUTLASS v4.8.1

\- Operation: FP32 GEMM

\- Algorithm class: SIMT

\- GPU architecture target: SM120

\- CUTLASS device interface: `cutlass::gemm::device::Gemm`

\- Accumulation type: FP32

\- Output type: FP32

\- Matrix layout: Row-major

\- Source file: `src/custom\_cuda/gemm\_l2\_cutlass\_fp32.cu`

\- Executable: `build/gemm\_l2\_cutlass\_fp32.exe`



The implementation uses the CUTLASS device GEMM interface with FP32 operands and FP32 accumulation.



\## 3. CUTLASS Version



\- Repository: NVIDIA CUTLASS

\- Version tag: v4.8.1

\- Commit: `2c85f497547eb441f0be80bfb0fb2e6f9add1719`

\- Repository directory: `third\_party/cutlass`



\## 4. Compilation



The implementation was compiled using CUDA Toolkit 13.4 and the SM120 architecture target.



```cmd

nvcc -O3 -std=c++17 -arch=sm\_120 -Xcompiler=/Zc:preprocessor -Ithird\_party\\cutlass\\include src\\custom\_cuda\\gemm\_l2\_cutlass\_fp32.cu -o build\\gemm\_l2\_cutlass\_fp32.exe

```



Compilation completed successfully. Non-fatal warnings were reported from a CUTLASS convolution header.



\## 5. Benchmark Configuration



\- Workloads: 16

\- Trials per workload: 5

\- GPU iterations per trial: 100

\- Warm-up calls per execution: 10

\- Total benchmark executions: 80

\- Matrix dimensions: Defined in `experiments/configs/workloads.csv`



The benchmark uses the same frozen workload configuration as K1, K2, K3, K4 and L1.



\## 6. Correctness Validation



The implementation compares GPU output against a CPU FP32 reference.



The following checks are performed:



\- Maximum absolute error

\- Root Mean Square (RMS) error

\- Finite output validation

\- Correctness threshold: maximum absolute error below 1e-3



All 80 repeated benchmark executions passed.



This threshold is an experimental validation criterion and should not be interpreted as a universal application-level accuracy requirement.



\## 7. Benchmark Automation



Script:



`run\_l2\_cutlass\_fp32\_benchmark.py`



Raw results:



`experiments/raw\_results/l2\_cutlass\_fp32\_repeated\_trials.csv`



Execution summary:



\- Total executions: 80

\- Passed: 80

\- Failed: 0

\- Elapsed time: 148.07 seconds



\## 8. Statistical Analysis



Analysis script:



`analyze\_l2\_cutlass\_fp32\_results.py`



Statistical summary:



`experiments/raw\_results/l2\_cutlass\_fp32\_statistical\_summary.csv`



The analysis calculates:



\- Mean GPU execution time

\- Median GPU execution time

\- Standard deviation

\- Timing coefficient of variation (CV)

\- Mean and median GFLOPS

\- Mean and worst maximum absolute error

\- Mean and worst RMS error

\- Overall correctness status



Analysis results:



\- Measurements analyzed: 80

\- Workloads analyzed: 16

\- Trials per workload: 5

\- All workloads passed: True



\## 9. Preliminary Observations



\- W04 achieved approximately 16,072.82 GFLOPS.

\- W11 achieved approximately 15,368.14 GFLOPS.

\- W12 achieved approximately 15,402.26 GFLOPS.

\- W15 recorded a timing CV of approximately 0.075%.

\- W05 recorded a timing CV of approximately 21.88%.

\- The worst maximum absolute error across the workload summaries was approximately 3.58e-6.



These observations describe L2 results only. They do not establish that CUTLASS is faster than the other implementations.



\## 10. Research Role



L2 provides a CUTLASS-based FP32 library implementation for comparison with:



1\. K1 – Naive CUDA FP32 GEMM

2\. K2 – Shared-memory tiled CUDA FP32 GEMM

3\. K3 – Optimized tiled CUDA FP32 GEMM

4\. K4 – Tensor Core TF32 WMMA GEMM

5\. L1 – cuBLAS FP32 GEMM

6\. L2 – CUTLASS FP32 GEMM



The next experimental stage is a consolidated six-way comparison using the same 16 workloads.



\## 11. Conclusion



The CUTLASS FP32 implementation compiled and executed successfully on the target GPU.



All 80 repeated benchmark executions passed correctness validation. Statistical summaries were generated for all 16 workloads.



L2 is now ready to be included in the consolidated six-way performance, timing-stability and numerical-accuracy comparison.
