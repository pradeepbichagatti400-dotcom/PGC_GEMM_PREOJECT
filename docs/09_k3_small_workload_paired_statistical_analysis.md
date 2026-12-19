\# K3 Register Tiling: Small-Workload Paired Statistical Analysis



\## 1. Objective



This experiment evaluates the stability of K3 register tiling on two small Transformer-related GEMM workloads where the initial benchmark showed inconsistent performance.



The objective is to determine whether the observed performance differences represent consistent improvements or measurement variability.



\## 2. Workloads



| Workload | Dimensions | Category |

|---|---|---|

| W01 | 128 × 128 × 128 | Small square GEMM |

| W05 | 128 × 128 × 64 | Attention QKᵀ |



\## 3. Experimental Method



\- K3 control: Original 16 × 16 shared-memory tiled GEMM.

\- K3 optimization: 16 × 32 register-tiled GEMM.

\- Precision: FP32.

\- Trials: 30 paired trials per workload.

\- Total executions: 120.

\- Each execution: 100 timed GPU iterations.

\- Execution order alternated between control-first and register-first.

\- Correctness was checked for every execution.

\- All 120 executions passed.



\## 4. Results



| Metric | W01 | W05 |

|---|---:|---:|

| Control mean (ms) | 0.01025860 | 0.00836774 |

| Register mean (ms) | 0.00931100 | 0.00821073 |

| Control median (ms) | 0.00894656 | 0.00748080 |

| Register median (ms) | 0.00896128 | 0.00745504 |

| Control CV (%) | 23.6198 | 31.9767 |

| Register CV (%) | 13.9810 | 24.5184 |

| Mean paired speedup | 1.1238× | 1.0562× |

| Median paired speedup | 1.0176× | 0.9931× |

| Geometric mean paired speedup | 1.0849× | 1.0053× |

| Median paired time reduction (%) | 1.73 | -0.69 |

| Register faster pairs | 17/30 | 13/30 |

| Control faster pairs | 13/30 | 17/30 |

| Wilcoxon p-value | 0.177193 | 0.381798 |

| Significant at 0.05 | No | No |



\## 5. Statistical Interpretation



\### W01



Register tiling has a positive geometric mean paired speedup of 1.0849×.



However:

\- The median paired speedup is only 1.0176×.

\- Register tiling wins 17 of 30 paired trials.

\- The Wilcoxon p-value is 0.177193.



The result does not establish a statistically significant performance improvement.



\### W05



Register tiling has a geometric mean paired speedup of 1.0053×.



However:

\- The median paired speedup is 0.9931×.

\- Register tiling wins 13 of 30 paired trials.

\- The Wilcoxon p-value is 0.381798.



The result indicates approximately neutral performance, without statistically significant improvement.



\## 6. Overall Interpretation



The two small workloads exhibit substantial timing variability.



The mean paired speedup and geometric mean paired speedup are positive, but median paired results and win counts show that these improvements are not consistent across trials.



Neither workload demonstrates a statistically significant improvement at the 0.05 significance level.



The results suggest that register tiling may offer limited or inconsistent benefits for these small workloads.



\## 7. Research Decision



\- Retain the K3 register-tiling implementation.

\- Do not claim a statistically significant improvement for W01 or W05.

\- Preserve the original control implementation for reproducibility.

\- Continue evaluating K3 optimizations across the complete frozen workload set.

\- Use repeated measurements and statistical analysis when evaluating subsequent optimizations.



\## 8. Reproducibility: Files



\### Experiment script



`scripts/run\_k3\_small\_workload\_paired\_stability.bat`



\### Raw measurements



`experiments/raw\_results/k3\_small\_workload\_paired\_stability\_trials.txt`



\### Statistical analysis script



`analyze\_k3\_small\_workload\_paired\_stability.py`



\### Statistical summary



`experiments/raw\_results/k3\_small\_workload\_paired\_stability\_summary.csv`



\## 9. Conclusion



The paired experiment confirms that the apparent small-workload performance differences are not statistically significant at the 0.05 level.



This finding provides a more cautious and defensible interpretation of K3 register tiling. It also establishes a statistical baseline for evaluating future K3 optimizations.

