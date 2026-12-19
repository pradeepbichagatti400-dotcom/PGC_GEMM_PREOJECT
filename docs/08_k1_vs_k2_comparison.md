\# K1 vs K2 Performance Comparison



\*\*Project:\*\* CUDA GEMM Research  

\*\*Comparison:\*\* Naive FP32 GEMM vs Shared-Memory Tiled FP32 GEMM  

\*\*Date:\*\* 19 December 2026  

\*\*Status:\*\* Completed



\## 1. Objective



The objective of this comparison is to evaluate the performance improvement achieved by K2 over the K1 naive CUDA GEMM implementation.



Both implementations were evaluated using the same frozen workload suite and repeated benchmark methodology.



\## 2. Implementations



\### K1 — Naive FP32 GEMM



\- One CUDA thread computes one output element.

\- 16×16 CUDA thread blocks.

\- Direct global-memory access.

\- FP32 accumulation.



\### K2 — Shared-Memory Tiled FP32 GEMM



\- 16×16 output tiles.

\- Shared-memory tiles for matrices A and B.

\- 256 CUDA threads per block.

\- Reuse of matrix data through shared memory.

\- FP32 accumulation.



\## 3. Comparison Methodology



Both implementations used:



\- The same 16 workloads.

\- Five independent process trials per workload.

\- 100 timed GPU iterations per execution.

\- 10 warm-up launches.

\- CUDA event-based kernel timing.

\- CPU reference correctness validation.



Each implementation completed 80 repeated benchmark executions successfully.



\## 4. Overall Results



| Metric | Result |

|---|---:|

| Total workloads | 16 |

| K2 faster | 11 |

| K2 slower | 5 |

| Equal performance | 0 |

| Geometric mean speedup | 1.1124× |



The geometric mean speedup was calculated using:



`Geometric Mean = exp(mean(ln(K1 mean time / K2 mean time)))`



The result indicates an overall geometric mean improvement of approximately 11.24%.



\## 5. Detailed Workload Comparison



| M | N | K | Speedup | Time Reduction |

|---:|---:|---:|---:|---:|

| 128 | 128 | 128 | 0.9850× | -1.52% |

| 256 | 256 | 256 | 1.2850× | 22.18% |

| 512 | 512 | 512 | 1.3502× | 25.94% |

| 1024 | 1024 | 1024 | 1.3501× | 25.93% |

| 128 | 128 | 64 | 0.8244× | -21.31% |

| 512 | 512 | 64 | 1.3005× | 23.11% |

| 1024 | 1024 | 64 | 1.3369× | 25.20% |

| 512 | 64 | 512 | 1.2388× | 19.28% |

| 1024 | 64 | 1024 | 1.3641× | 26.69% |

| 128 | 2048 | 512 | 1.3903× | 28.08% |

| 512 | 2048 | 512 | 1.4129× | 29.22% |

| 1024 | 4096 | 1024 | 1.3643× | 26.70% |

| 1 | 2048 | 512 | 0.6768× | -47.75% |

| 8 | 2048 | 512 | 0.7708× | -29.73% |

| 32 | 4096 | 1024 | 1.3541× | 26.15% |

| 1 | 4096 | 1024 | 0.5194× | -92.54% |



A speedup greater than 1.0× indicates K2 is faster. A speedup below 1.0× indicates K2 is slower.



\## 6. Positive Performance Findings



K2 achieved its strongest improvement on the 512×2048×512 workload.



\- K1 mean execution time: 0.7268 ms.

\- K2 mean execution time: 0.5144 ms.

\- Speedup: 1.4129×.

\- Execution-time reduction: approximately 29.22%.



Large and medium matrix workloads generally benefited from shared-memory tiling.



The results support the effectiveness of shared-memory data reuse for these workload shapes.



\## 7. Negative Performance Findings



Five workloads performed worse with K2.



The most significant degradation occurred in workloads with very small M dimensions:



\- 1×2048×512.

\- 8×2048×512.

\- 1×4096×1024.



The fixed 16×16 output tile can result in inefficient thread utilization when the output matrix contains very few rows.



The shared-memory loading and synchronization overhead can also outweigh the benefits of data reuse for small workloads.



\## 8. Performance Stability



K2 showed higher variability in two small workloads:



\- 128×128×128: K2 CV = 11.0534%.

\- 128×128×64: K2 CV = 27.8962%.



These measurements should be interpreted cautiously.



Most other workloads showed relatively low variability.



\## 9. Research Interpretation



The comparison demonstrates that shared-memory tiling is beneficial for many medium and large GEMM workloads, but a fixed tile configuration is not universally optimal.



The findings highlight three important considerations:



1\. Tile dimensions affect GPU thread utilization.

2\. Shared-memory reuse is more valuable for workloads with sufficient computation.

3\. Small output dimensions may require a different kernel strategy.



The results motivate workload-aware optimization rather than relying on a single kernel configuration.



\## 10. Proposed K3 Direction



K3 will investigate alternative strategies for workloads where K2 performs poorly.



The main research direction is to retain efficient tiled GEMM for larger workloads while investigating a more appropriate approach for small-M workloads.



K1 and K2 will remain preserved as experimental baselines.



\## 11. Reproducibility



The following files contain the comparison data and analysis:



\- `experiments/raw\_results/k1\_repeated\_trials.txt`

\- `experiments/raw\_results/k2\_repeated\_trials.txt`

\- `experiments/raw\_results/k1\_statistical\_summary.csv`

\- `experiments/raw\_results/k2\_statistical\_summary.csv`

\- `experiments/raw\_results/k1\_vs\_k2\_comparison.csv`

\- `compare\_k1\_k2.py`



\---



\*\*Comparison status:\*\* Completed  

\*\*K1 correctness:\*\* PASS  

\*\*K2 correctness:\*\* PASS  

\*\*K2 geometric mean speedup:\*\* 1.1124×  

\*\*Next experiment:\*\* K3

