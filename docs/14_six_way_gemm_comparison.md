\# Six-Way GEMM Performance Comparison



\## 1. Objective



This experiment compares six GPU General Matrix Multiplication (GEMM) implementations across 16 fixed workloads representing square matrices, attention operations, feed-forward network projections and decode-style workloads.



The objective is to evaluate execution time, computational throughput, numerical accuracy and timing stability, and to determine whether one implementation performs best across all workload shapes.



\## 2. Implementations



| ID | Implementation | Description |

|---|---|---|

| K1 | Naive CUDA FP32 | Basic CUDA GEMM kernel |

| K2 | Tiled CUDA FP32 | Shared-memory tiled GEMM |

| K3 | Optimized CUDA FP32 | Register tiling and vectorized B-load |

| K4 | CUDA TF32 WMMA | Tensor Core GEMM with FP32 accumulation |

| L1 | cuBLAS FP32 | NVIDIA cuBLAS library implementation |

| L2 | CUTLASS FP32 | NVIDIA CUTLASS SIMT GEMM implementation |



K1 is used as the reference implementation for relative speedup calculations.



\## 3. Experimental Methodology



\- Workloads: 16 fixed matrix shapes from `experiments/configs/workloads.csv`.

\- Implementations: K1, K2, K3, K4, L1 and L2.

\- Repeated measurements: Five trials per workload and implementation.

\- Total measurements: 16 × 6 × 5 = 480.

\- GEMM execution timing is measured on the GPU.

\- Correctness is checked against CPU reference results.

\- Performance metrics include average execution time, GFLOPS and speedup relative to K1.

\- Numerical metrics include maximum absolute error and RMS error.

\- Timing stability is evaluated using the coefficient of variation (CV).



The consolidated comparison uses the five-trial statistical summaries. These are descriptive comparisons of measured means, not paired statistical significance tests.



\## 4. Aggregate Results



Geometric mean speedup relative to K1:



| Implementation | Geometric mean speedup | Faster than K1 | Slower than K1 | Fastest workloads |

|---|---:|---:|---:|---:|

| K1 | 1.000× | 0 | 0 | 1 |

| K2 | 1.112× | 11 | 5 | 0 |

| K3 | 1.250× | 12 | 4 | 1 |

| K4 | 2.535× | 14 | 2 | 3 |

| L1 | 2.919× | 14 | 2 | 7 |

| L2 | 2.056× | 10 | 6 | 4 |



The geometric mean summarizes per-workload speedup ratios. It should not be interpreted as the ratio of total aggregate throughput.



\## 5. Workload-Category Observations



\- \*\*Attention QKᵀ:\*\* CUTLASS achieved the highest observed category geometric mean speedup at approximately 2.192× relative to K1.

\- \*\*Attention AV:\*\* K4 achieved approximately 2.866×.

\- \*\*FFN projections:\*\* CUTLASS and cuBLAS achieved approximately 7.956× and 7.881× respectively.

\- \*\*Decode-style workloads:\*\* cuBLAS achieved approximately 2.364×.

\- \*\*Square workloads:\*\* The observed fastest implementation varied by matrix size. K1 was fastest for W01, K4 for W02, cuBLAS for W03, and CUTLASS for W04.



Categories containing only one workload represent individual observations and should not be generalized to all workloads in that category.



\## 6. Numerical Accuracy



K1, K2, K3, L1 and L2 use FP32 computation paths. K4 uses TF32 input precision with FP32 accumulation and output.



TF32 provides Tensor Core acceleration but has different input precision from full FP32. Its numerical error must therefore be evaluated separately from performance.



All six implementations passed their configured correctness checks in the benchmark summaries. The configured error thresholds are experimental validation criteria, not universal application accuracy requirements.



Maximum absolute error and RMS error are recorded in the consolidated CSV and visualized in the research graphs.



\## 7. Timing Stability and Limitations



Some small and decode-style workloads exhibited relatively high timing variation. Consequently, small performance differences should be interpreted cautiously.



The five-trial aggregate comparison is descriptive. It does not establish statistical significance for every workload.



A separate 30-pair K3-versus-K4 experiment was conducted for W01, W02, W05 and W06. That paired analysis is documented separately in `11\_k3\_fp32\_vs\_k4\_tf32\_paired\_statistical\_analysis.md`.



The results apply to the tested GPU, software environment, kernel configurations and workload shapes. They should not be assumed to represent all GPUs or all Transformer workloads.



\## 8. Conclusion



The experiment shows that GEMM performance depends on workload shape and implementation strategy. No single implementation was fastest across all 16 workloads.



cuBLAS achieved the highest overall geometric mean speedup relative to K1, while CUTLASS, Tensor Core WMMA and custom CUDA kernels showed different strengths across workload categories.



The findings motivate further investigation into workload-aware implementation selection, subject to additional validation, accuracy constraints and evaluation on previously unseen matrix shapes.



\## 9. Reproducibility Artifacts



\- Workload specification: `experiments/configs/workloads.csv`

\- Six-way comparison: `experiments/raw\_results/k1\_k2\_k3\_k4\_l1\_l2\_six\_way\_comparison.csv`

\- Aggregate summary: `experiments/raw\_results/k1\_k2\_k3\_k4\_l1\_l2\_aggregate\_performance\_summary.csv`

\- Category summary: `experiments/raw\_results/k1\_k2\_k3\_k4\_l1\_l2\_category\_performance\_summary.csv`

\- Graphs: `experiments/graphs/six\_way/`

\- Comparison script: `analyze\_k1\_k2\_k3\_k4\_l1\_l2\_six\_way\_comparison.py`

\- Aggregate analysis script: `analyze\_k1\_k2\_k3\_k4\_l1\_l2\_aggregate\_performance.py`

\- Graph generation script: `generate\_k1\_k2\_k3\_k4\_l1\_l2\_six\_way\_research\_graphs.py`

\- CUTLASS dependency: NVIDIA CUTLASS v4.8.1, recorded as a Git submodule.
