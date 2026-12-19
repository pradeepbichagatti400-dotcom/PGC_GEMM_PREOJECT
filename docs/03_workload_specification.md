\# Document 03 — Workload Specification



\*\*Document ID:\*\* PGT-WORK-003  

\*\*Version:\*\* 1.0  

\*\*Status:\*\* APPROVED AND FROZEN  

\*\*Approval date:\*\* 2026-12-18



\## 1. Purpose



Define the fixed set of 16 matrix multiplication workloads for evaluating custom CUDA GEMM implementations under Transformer-shaped computational patterns.



All workloads use:



\\\[

C\_{M\\times N}=A\_{M\\times K}\\times B\_{K\\times N}

\\]



\## 2. Frozen workload catalogue



| ID | M | N | K | Category |

|---|---:|---:|---:|---|

| W01 | 128 | 128 | 128 | Small square |

| W02 | 256 | 256 | 256 | Medium square |

| W03 | 512 | 512 | 512 | Large square |

| W04 | 1024 | 1024 | 1024 | Very large square |

| W05 | 128 | 128 | 64 | Attention QKᵀ |

| W06 | 512 | 512 | 64 | Attention QKᵀ |

| W07 | 1024 | 1024 | 64 | Attention QKᵀ |

| W08 | 512 | 64 | 512 | Attention AV |

| W09 | 1024 | 64 | 1024 | Attention AV |

| W10 | 128 | 2048 | 512 | FFN projection |

| W11 | 512 | 2048 | 512 | FFN projection |

| W12 | 1024 | 4096 | 1024 | FFN projection |

| W13 | 1 | 2048 | 512 | Decode-style GEMM |

| W14 | 8 | 2048 | 512 | Decode-style GEMM |

| W15 | 32 | 4096 | 1024 | Decode-style GEMM |

| W16 | 1 | 4096 | 1024 | Decode-style GEMM |



\## 3. Workload categories



1\. Square GEMM: W01–W04.

2\. Attention QKᵀ: W05–W07.

3\. Attention AV: W08–W09.

4\. FFN projection: W10–W12.

5\. Decode-style GEMM: W13–W16.



\## 4. Matrix layout and precision



\- Matrix multiplication follows the approved technical specification in Document 02.

\- Matrix storage layout: row-major.

\- Precision: FP32, according to the approved precision decision.

\- This document does not authorize changing the precision or matrix layout.



\## 5. Freeze policy



The 16 workload IDs and their M, N, K dimensions are frozen.



No workload may be silently removed, replaced, or resized.



Any future change requires a separately documented revision and approval.



\## 6. Status



PGT-WORK-003 v1.0 is the approved workload specification for the CUDA GEMM research experiment.

