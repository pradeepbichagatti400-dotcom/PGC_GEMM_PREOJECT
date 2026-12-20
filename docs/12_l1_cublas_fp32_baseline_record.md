\# L1 – cuBLAS FP32 GEMM Baseline Record



\## 1. Overview



L1 is the cuBLAS FP32 baseline implementation for the CUDA GEMM research project.



It uses NVIDIA's cuBLAS library to perform general matrix multiplication (GEMM) and provides a highly optimized library-based reference for comparison against the custom CUDA implementations K1, K2, K3 and K4.



\## 2. Implementation Details



\- \*\*Implementation:\*\* NVIDIA cuBLAS

\- \*\*Precision:\*\* FP32 pedantic math

\- \*\*GEMM operation:\*\* C = A × B

\- \*\*Matrix storage:\*\* Row-major

\- \*\*GEMM API:\*\* `cublasSgemm`

\- \*\*Target GPU:\*\* NVIDIA GeForce RTX 5060 Ti 16 GB

\- \*\*CUDA Toolkit:\*\* 13.4

\- \*\*GPU architecture:\*\* sm\_120



The cuBLAS interface uses column-major matrix interpretation. To support the project's row-major matrices, the implementation reverses the operands and computes the equivalent transposed operation.



The implementation uses the same deterministic input-generation pattern as K3 to maintain consistency across custom and library-based comparisons.



\## 3. Numerical Validation



The output of cuBLAS is compared against a CPU FP32 reference implementation.



The correctness condition is:



\- Maximum absolute error < 0.001

\- All output values must be finite.



Both initial tests passed:



| Test | Matrix dimensions (M × N × K) | Result |

|---|---|---|

| W01 | 128 × 128 × 128 | PASS |

| W04 | 1024 × 1024 × 1024 | PASS |



\## 4. Benchmark Configuration



\- Workloads: 16

\- Trials per workload: 5

\- Total benchmark executions: 80

\- GEMM iterations per execution: 100

\- Warm-up launches per execution: 10

\- Timing method: CUDA events

\- Timing scope: GPU GEMM execution only

\- Data transfer and CPU reference computation excluded from GPU timing.



\## 5. Benchmark Results



All 80 benchmark executions completed successfully.



| Metric | Result |

|---|---:|

| Workloads analyzed | 16 |

| Total executions | 80 |

| Passed | 80 |

| Failed | 0 |

| Trials per workload | 5 |

| Total benchmark duration | 148.65 seconds |



\## 6. Selected Performance Results



| Workload | Category | Mean GPU time (ms) | Mean GFLOPS |

|---|---|---:|---:|

| W01 | Small square | 0.016428 | 258.02 |

| W04 | Very large square | 0.151140 | 14208.78 |

| W06 | Attention QKᵀ | 0.009408 | 3585.11 |

| W09 | Attention AV | 0.030975 | 4393.24 |

| W12 | FFN projection | 0.586325 | 14651.38 |

| W13 | Decode style | 0.012638 | 173.28 |

| W16 | Decode style | 0.016284 | 533.99 |



These results show that cuBLAS performance varies considerably with matrix dimensions and workload characteristics.



\## 7. Numerical Accuracy Results



Across the 16 workload summaries:



\- All workloads passed the configured correctness threshold.

\- Worst maximum absolute error: 0.00000334.

\- Worst RMS error: 0.00000135.



The results demonstrate close agreement with the CPU FP32 reference for the tested workloads.



\## 8. Timing Stability



Timing variation differs across workloads.



For example:



\- W04 timing CV: approximately 0.40%.

\- W11 timing CV: approximately 0.09%.

\- W14 timing CV: approximately 42.61%.



Small and decode-style workloads can be more sensitive to launch overhead and measurement variation. These differences should be considered when interpreting performance comparisons.



\## 9. Generated Files



\### Source



`src/custom\_cuda/gemm\_l1\_cublas\_fp32.cu`



\### Executable



`build/gemm\_l1\_cublas\_fp32.exe`



\### Benchmark automation



`run\_l1\_cublas\_fp32\_benchmark.py`



\### Raw benchmark measurements



`experiments/raw\_results/l1\_cublas\_fp32\_repeated\_trials.csv`



\### Statistical analysis script



`analyze\_l1\_cublas\_fp32\_results.py`



\### Statistical summary



`experiments/raw\_results/l1\_cublas\_fp32\_statistical\_summary.csv`



\## 10. Conclusion



The L1 cuBLAS FP32 implementation was successfully compiled, validated and benchmarked across all 16 predefined Transformer-relevant workloads.



All 80 benchmark executions passed correctness validation. Statistical summaries were generated for execution time, throughput, timing variation and numerical error.



L1 now provides a library-based FP32 performance baseline for comparison with the custom CUDA GEMM implementations.



The next planned implementation is L2, using NVIDIA CUTLASS GEMM.
