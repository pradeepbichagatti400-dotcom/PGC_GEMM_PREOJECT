\# K3 Register Tiling vs Vectorized B-Load: Paired Stability Analysis



\*\*Date:\*\* 19 December 2026  

\*\*Project:\*\* High Performance GEMM Operations for Transformer Workloads



\## 1. Objective



Evaluate whether vectorized B-matrix loading using `float2` provides a reliable performance improvement over the K3 register-tiling implementation.



The experiment focuses on four workloads where the preliminary five-trial comparison showed regressions or unusual performance differences.



\## 2. Implementations



\- \*\*Register Tiling:\*\* `gemm\_k3\_register\_tiling\_fp32.exe`

\- \*\*Vectorized B-Load:\*\* `gemm\_k3\_vectorized\_b\_load\_fp32.exe`



Both implementations use FP32 arithmetic and the same benchmark iteration count.



\## 3. Experimental Methodology



\- Four selected workloads.

\- 30 paired trials per workload.

\- 100 benchmark iterations per execution.

\- Alternating execution order between implementations.

\- 120 paired trials in total.

\- 240 benchmark executions.

\- Correctness checked for every execution.

\- Wilcoxon signed-rank test used for paired statistical analysis.

\- Significance threshold: p < 0.05.



\## 4. Results



| Workload | Dimensions | Register Mean (ms) | Vectorized Mean (ms) | Median Time Reduction | Vectorized Wins | p-value |

|---|---|---:|---:|---:|---:|---:|

| W01 | 128x128x128 | 0.00951259 | 0.00955115 | -1.65% | 13/30 | 0.640825 |

| W02 | 256x256x256 | 0.02062055 | 0.02067333 | -0.01% | 14/30 | 0.853135 |

| W05 | 128x128x64 | 0.00920967 | 0.00970918 | +1.85% | 16/30 | 0.807830 |

| W08 | 512x64x512 | 0.02276524 | 0.02269901 | -0.11% | 11/30 | 0.776569 |



Positive time reduction indicates that vectorized B-load was faster. Negative values indicate that register tiling was faster.



\## 5. Statistical Interpretation



None of the four workloads achieved statistical significance at the 0.05 level.



\- W01: No statistically significant improvement or regression.

\- W02: The implementations performed almost identically.

\- W05: The median showed a small apparent improvement, but the result was highly variable and statistically inconclusive.

\- W08: The implementations performed almost identically.



W01 and W05 exhibited substantial timing variability. Their results should therefore be interpreted cautiously.



The absence of statistical significance does not establish that the implementations are identical. It indicates that this experiment did not demonstrate a reliable performance difference.



\## 6. Conclusion



The paired stability experiment did not demonstrate a statistically significant performance improvement from vectorized B-load on the four selected workloads.



Register tiling remains the established K3 implementation. Vectorized B-load remains an experimental optimization whose benefits require further validation.



The preliminary improvements observed on other workloads must be reported separately and should not be treated as proof of a universal performance improvement.



\## 7. Reproducibility Artifacts



\*\*Benchmark source:\*\*

\- `src/custom\_cuda/gemm\_k3\_register\_tiling\_fp32.cu`

\- `src/custom\_cuda/gemm\_k3\_vectorized\_b\_load\_fp32.cu`



\*\*Benchmark executables:\*\*

\- `build/gemm\_k3\_register\_tiling\_fp32.exe`

\- `build/gemm\_k3\_vectorized\_b\_load\_fp32.exe`



\*\*Execution script:\*\*

\- `scripts/run\_k3\_register\_vs\_vectorized\_paired\_stability.bat`



\*\*Raw measurements:\*\*

\- `experiments/raw\_results/k3\_register\_vs\_vectorized\_paired\_stability\_trials.txt`



\*\*Statistical analysis script:\*\*

\- `analyze\_k3\_register\_vs\_vectorized\_paired\_stability.py`



\*\*Statistical summary:\*\*

\- `experiments/raw\_results/k3\_register\_vs\_vectorized\_paired\_stability\_summary.csv`



