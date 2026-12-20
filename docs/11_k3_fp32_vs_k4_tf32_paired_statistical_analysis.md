

\# 11. K3 FP32 vs K4 TF32 Paired Statistical Analysis



\## 1. Objective



This experiment evaluates the performance and numerical accuracy of:



\- K3: Vectorized B-load FP32 GEMM.

\- K4: Tensor Core TF32 WMMA GEMM.



The objective is to determine whether the performance differences observed in the initial five-trial comparison are consistent under controlled paired benchmarking.



K3 uses FP32 arithmetic, whereas K4 uses TF32 input precision with FP32 accumulation. Therefore, performance and numerical accuracy are evaluated separately.



\## 2. Experimental Configuration



| Parameter | Configuration |

|---|---|

| K3 implementation | Vectorized B-load FP32 |

| K4 implementation | Tensor Core TF32 WMMA |

| Workloads | W01, W02, W05, W06 |

| Paired trials per workload | 30 |

| GPU iterations per execution | 100 |

| Total paired measurements | 120 |

| Total measured executions | 240 |

| Warm-up | One execution of each implementation per workload |

| Execution order | Alternating K3/K4 and K4/K3 |

| Statistical test | Wilcoxon signed-rank, two-sided |

| Multiple-testing correction | Holm correction |

| Significance level | 0.05 |

| Confidence interval | 95% bootstrap percentile interval for median paired speedup |

| Bootstrap samples | 20,000 |

| Random seed | 42 |



Each pair consists of one K3 execution and one K4 execution using identical matrix dimensions and iteration counts.



The execution order alternated between pairs to reduce systematic execution-order bias.



\## 3. Workloads Evaluated



| Workload | M | N | K | Category |

|---|---:|---:|---:|---|

| W01 | 128 | 128 | 128 | Small square |

| W02 | 256 | 256 | 256 | Medium square |

| W05 | 128 | 128 | 64 | Attention QKᵀ |

| W06 | 512 | 512 | 64 | Attention QKᵀ |



\## 4. Paired Performance Results



| Metric | W01 | W02 | W05 | W06 |

|---|---:|---:|---:|---:|

| K3 mean time (ms) | 0.009758 | 0.020787 | 0.008361 | 0.018961 |

| K4 mean time (ms) | 0.009839 | 0.009842 | 0.009160 | 0.010178 |

| Median paired speedup | 1.0081x | 2.2510x | 0.9715x | 2.0848x |

| Median time reduction | 0.80% | 55.58% | -2.93% | 52.03% |

| K4 faster pairs | 16 | 30 | 10 | 29 |

| K4 slower pairs | 14 | 0 | 20 | 1 |



Speedup is calculated as:



K3 execution time / K4 execution time.



A speedup greater than 1.0 indicates that K4 is faster.



\## 5. Statistical Results



The Wilcoxon signed-rank test was applied to paired K3 and K4 execution times.



Holm correction was applied across the four workload comparisons.



| Workload | Wilcoxon p-value | Holm-adjusted p-value | Significant at 0.05 |

|---|---:|---:|---|

| W01 | 0.761065 | 0.761065 | No |

| W02 | 0.00000000186 | 0.00000000745 | Yes |

| W05 | 0.164184 | 0.328368 | No |

| W06 | 0.00000000373 | 0.00000001118 | Yes |



\### 5.1 Bootstrap Confidence Intervals



The following intervals represent 95% bootstrap percentile confidence intervals for the median paired speedup.



| Workload | Lower bound | Median speedup | Upper bound |

|---|---:|---:|---:|

| W01 | 0.96699 | 1.00812 | 1.05093 |

| W02 | 2.19990 | 2.25099 | 2.31165 |

| W05 | 0.93748 | 0.97155 | 1.00202 |

| W06 | 2.03658 | 2.08481 | 2.18155 |



W02 and W06 have confidence intervals entirely above 1.0, supporting the observed K4 performance improvements.



W01 and W05 have intervals that include 1.0. Their performance differences are therefore inconclusive.



\## 6. Numerical Accuracy Results



K3 uses FP32 arithmetic while K4 uses TF32 input precision and FP32 accumulation.



Worst observed errors across the 30 paired trials:



| Workload | K3 maximum absolute error | K4 maximum absolute error | K3 RMS error | K4 RMS error |

|---|---:|---:|---:|---:|

| W01 | 0.00000036 | 0.00180142 | 0.00000011 | 0.00035036 |

| W02 | 0.00000089 | 0.00226755 | 0.00000032 | 0.00049496 |

| W05 | 0.00000021 | 0.00113481 | 0.00000006 | 0.00024825 |

| W06 | 0.00000024 | 0.00131650 | 0.00000011 | 0.00025556 |



All measured executions passed their respective implementation correctness checks.



The existing K4 prototype uses a maximum absolute error threshold of 0.01. Passing this threshold does not establish that TF32 accuracy is sufficient for every transformer application. Application-specific numerical requirements must be considered.



\## 7. Findings



\### W01: Small square GEMM



The median paired speedup was 1.0081x.



The confidence interval includes 1.0 and the Holm-adjusted p-value is 0.761065.



There is no statistically significant performance difference in this experiment.



\### W02: Medium square GEMM



The median paired speedup was 2.2510x.



K4 was faster in all 30 pairs. The confidence interval is entirely above 1.0 and the Holm-adjusted p-value is below 0.05.



This provides statistically significant evidence of a K4 performance improvement for this workload.



\### W05: Small attention GEMM



The median paired speedup was 0.9715x.



K4 was slower in 20 of 30 pairs. However, the confidence interval includes 1.0 and the Holm-adjusted p-value is 0.328368.



The observed slowdown is not statistically significant.



\### W06: Medium attention GEMM



The median paired speedup was 2.0848x.



K4 was faster in 29 of 30 pairs. The confidence interval is entirely above 1.0 and the Holm-adjusted p-value is below 0.05.



This provides statistically significant evidence of a K4 performance improvement for this workload.



\## 8. Overall Conclusion



The paired experiment demonstrates that Tensor Core TF32 performance benefits are workload-dependent.



K4 showed statistically significant performance improvements for W02 and W06.



W01 and W05 did not show statistically significant differences under the tested conditions.



K4 also produced higher numerical errors than K3 because the implementations use different input precision modes.



Consequently, K4 should not be considered universally faster or numerically equivalent to K3. Performance and numerical accuracy must both be considered when evaluating Tensor Core GEMM for transformer workloads.



These conclusions apply to the four selected workloads and the tested GPU and software configuration. They should not be generalized to all 16 workloads without additional paired measurements.



\## 9. Experimental Limitations



1\. Only four of the sixteen workloads received 30-trial paired testing.

2\. The remaining workloads were compared using five-trial summary measurements.

3\. Alternating execution order reduces order bias but does not eliminate all GPU timing variation.

4\. The bootstrap confidence intervals are based on 30 pairs and should be interpreted accordingly.

5\. The numerical error threshold is a prototype criterion, not a universal transformer accuracy requirement.

6\. Results apply to the tested hardware, CUDA environment, kernel implementations and benchmark configuration.



\## 10. Reproducibility and Output Files



Paired benchmark script:



`run\_k3\_k4\_paired\_stability\_benchmark.py`



Statistical analysis script:



`analyze\_k3\_fp32\_vs\_k4\_tf32\_paired\_stability.py`



Raw paired measurements:



`experiments/raw\_results/k3\_fp32\_vs\_k4\_tf32\_paired\_30\_trials.csv`



Statistical summary:



`experiments/raw\_results/k3\_fp32\_vs\_k4\_tf32\_paired\_30\_trials\_statistical\_summary.csv`



This document records the paired experimental methodology, performance results, numerical accuracy observations and statistical conclusions.
