\# K2 Repeated Benchmark Statistical Analysis



\*\*Project:\*\* CUDA GEMM Research  

\*\*Experiment:\*\* K2 — Shared-Memory Tiled FP32 GEMM  

\*\*Date:\*\* 19 December 2026  

\*\*Status:\*\* Completed



\## 1. Purpose



This document records the repeated benchmark measurements and statistical analysis of K2.



The objective is to evaluate the performance consistency of the shared-memory tiled GEMM implementation across all 16 workloads.



\## 2. Experimental Configuration



| Parameter | Value |

|---|---|

| Implementation | K2 Shared-Memory Tiled GEMM |

| Precision | FP32 |

| Output tile | 16×16 |

| Threads per block | 256 |

| Workloads | 16 |

| Independent trials per workload | 5 |

| Timed GPU iterations per execution | 100 |

| Warm-up launches | 10 |

| Total executions | 80 |



GPU execution time was measured using CUDA events. Host-device memory transfer time was excluded.



\## 3. Repeated Benchmark Results



All 80 executions completed successfully.



| Metric | Result |

|---|---:|

| Total executions | 80 |

| Passed executions | 80 |

| Failed executions | 0 |

| Workloads | 16 |

| Trials per workload | 5 |



\*\*Correctness status: PASS\*\*



\## 4. Statistical Analysis Method



The following statistical measurements were calculated for each workload.



\### Mean execution time



The arithmetic mean of the five independent trial measurements.



\### Median execution time



The middle measurement after sorting the five trial measurements.



\### Standard deviation



Measures the spread of execution times across independent trials.



\### Coefficient of variation



CV measures relative execution-time variability.



CV is calculated as:



`CV (%) = (Standard deviation / Mean execution time) × 100`



\### Mean GFLOPS



Average floating-point throughput across the five trials.



\### Numerical error



Maximum absolute error and RMS error were recorded for correctness assessment.



\## 5. Workload Performance Summary



| M | N | K | Mean Time (ms) | Mean GFLOPS | CV (%) |

|---:|---:|---:|---:|---:|---:|

| 128 | 128 | 128 | 0.0095 | 446.7393 | 11.0534 |

| 256 | 256 | 256 | 0.0227 | 1479.8582 | 0.5124 |

| 512 | 512 | 512 | 0.1363 | 1969.3026 | 0.1269 |

| 1024 | 1024 | 1024 | 1.0309 | 2083.0431 | 0.0289 |

| 128 | 128 | 64 | 0.0093 | 240.2735 | 27.8962 |

| 512 | 512 | 64 | 0.0206 | 1632.7878 | 0.0644 |

| 1024 | 1024 | 64 | 0.0706 | 1902.6121 | 2.6629 |

| 512 | 64 | 512 | 0.0248 | 1351.2410 | 1.8637 |

| 1024 | 64 | 1024 | 0.0804 | 1668.8877 | 0.2891 |

| 128 | 2048 | 512 | 0.1353 | 1984.6435 | 0.0754 |

| 512 | 2048 | 512 | 0.5144 | 2087.2364 | 0.0461 |

| 1024 | 4096 | 1024 | 4.1110 | 2089.5649 | 0.5753 |

| 1 | 2048 | 512 | 0.0246 | 85.0879 | 0.2234 |

| 8 | 2048 | 512 | 0.0247 | 680.2457 | 0.2765 |

| 32 | 4096 | 1024 | 0.1434 | 1871.8857 | 0.0270 |

| 1 | 4096 | 1024 | 0.0799 | 104.9350 | 0.0981 |



\*Values are rounded to four decimal places for presentation.\*



\## 6. Performance Consistency



Most workloads showed relatively low execution-time variability.



However, two workloads had notably high CV values:



\- 128×128×64: 27.8962%.

\- 128×128×128: 11.0534%.



These results indicate that additional investigation is needed before treating small-workload timing differences as definitive.



The other workloads generally showed more consistent measurements.



\## 7. Observations



1\. Larger matrix workloads achieved higher computational throughput.

2\. Shared-memory tiling improved performance for several medium and large workloads.

3\. Small-M workloads exhibited poor performance relative to the K1 baseline.

4\. The fixed 16×16 tile configuration is not equally suitable for all matrix shapes.

5\. Repeated trials provide a more reliable evaluation than a single benchmark execution.



\## 8. Limitations



\- Only one fixed tile configuration was evaluated.

\- Only FP32 precision was tested.

\- No Tensor Core implementation was evaluated.

\- Results represent the tested GPU and software environment.

\- Small-workload timing variability requires further investigation.

\- Five independent trials provide an initial statistical baseline, not exhaustive characterization.



\## 9. Conclusion



The K2 repeated benchmark completed successfully with 80 passed executions and zero failures.



The statistical analysis demonstrates that shared-memory tiling provides useful performance for larger GEMM workloads, but the fixed tile configuration has limitations for smaller output dimensions.



These findings motivate workload-aware kernel optimization in K3.



\## 10. Reproducibility Files



\- Raw repeated measurements: `experiments/raw\_results/k2\_repeated\_trials.txt`

\- Statistical summary: `experiments/raw\_results/k2\_statistical\_summary.csv`

\- Validation record: `experiments/raw\_results/k2\_validation.txt`

\- Analysis script: `analyze\_k2\_results.py`



\---



\*\*Experiment:\*\* K2  

\*\*Benchmark executions:\*\* 80  

\*\*Correctness:\*\* PASS  

\*\*Statistical analysis:\*\* Completed

