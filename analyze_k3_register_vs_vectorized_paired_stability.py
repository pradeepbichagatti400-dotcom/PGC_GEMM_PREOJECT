
import re
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

try:
    from scipy.stats import wilcoxon
except ImportError:
    raise SystemExit(
        "SciPy is required. Install it using: python -m pip install scipy"
    )

INPUT = Path(
    "experiments/raw_results/"
    "k3_register_vs_vectorized_paired_stability_trials.txt"
)

OUTPUT = Path(
    "experiments/raw_results/"
    "k3_register_vs_vectorized_paired_stability_summary.csv"
)

WORKLOADS = {
    "W01": "128x128x128",
    "W02": "256x256x256",
    "W05": "128x128x64",
    "W08": "512x64x512",
}

results = defaultdict(dict)
current = None

if not INPUT.exists():
    raise SystemExit(f"Input file not found: {INPUT}")

with INPUT.open("r") as file:
    for line in file:
        heading = re.search(
            r"===== (W01|W02|W05|W08) "
            r"(REGISTER|VECTORIZED) Trial (\d+) =====",
            line
        )

        if heading:
            current = (
                heading.group(1),
                heading.group(2),
                int(heading.group(3))
            )
            continue

        timing = re.search(
            r"Average GPU time:\s*([\d.]+)\s*ms", line
        )

        if timing and current:
            workload, version, trial = current

            if version in results[(workload, trial)]:
                raise ValueError(
                    f"Duplicate measurement: {workload}, "
                    f"{version}, trial {trial}"
                )

            results[(workload, trial)][version] = float(
                timing.group(1)
            )

rows = []

for workload, dimensions in WORKLOADS.items():
    register = []
    vectorized = []
    paired_speedups = []
    paired_reductions = []

    for trial in range(1, 31):
        pair = results.get((workload, trial), {})

        if "REGISTER" not in pair or "VECTORIZED" not in pair:
            raise ValueError(
                f"Missing measurement: {workload}, trial {trial}"
            )

        r = pair["REGISTER"]
        v = pair["VECTORIZED"]

        if r <= 0 or v <= 0:
            raise ValueError(
                f"Invalid timing: {workload}, trial {trial}"
            )

        register.append(r)
        vectorized.append(v)

        # Speedup > 1 means vectorized B-load is faster.
        paired_speedups.append(r / v)

        # Positive reduction means vectorized B-load is faster.
        paired_reductions.append((r - v) / r * 100)

    differences = [
        r - v for r, v in zip(register, vectorized)
    ]

    r_mean = statistics.mean(register)
    v_mean = statistics.mean(vectorized)

    geometric_speedup = math.exp(
        statistics.mean(math.log(x) for x in paired_speedups)
    )

    test = wilcoxon(
        differences,
        alternative="two-sided",
        method="auto"
    )

    rows.append({
        "Workload": workload,
        "Dimensions": dimensions,
        "Paired_Trials": 30,
        "Register_Mean_ms": round(r_mean, 8),
        "Vectorized_Mean_ms": round(v_mean, 8),
        "Register_Median_ms": round(
            statistics.median(register), 8
        ),
        "Vectorized_Median_ms": round(
            statistics.median(vectorized), 8
        ),
        "Register_CV_Percent": round(
            statistics.stdev(register) / r_mean * 100, 4
        ),
        "Vectorized_CV_Percent": round(
            statistics.stdev(vectorized) / v_mean * 100, 4
        ),
        "Mean_Paired_Speedup": round(
            statistics.mean(paired_speedups), 4
        ),
        "Median_Paired_Speedup": round(
            statistics.median(paired_speedups), 4
        ),
        "Geometric_Mean_Paired_Speedup": round(
            geometric_speedup, 4
        ),
        "Median_Paired_Time_Reduction_Percent": round(
            statistics.median(paired_reductions), 2
        ),
        "Vectorized_Faster_Pairs": sum(
            v < r for r, v in zip(register, vectorized)
        ),
        "Register_Faster_Pairs": sum(
            r < v for r, v in zip(register, vectorized)
        ),
        "Wilcoxon_Statistic": round(float(test.statistic), 4),
        "Wilcoxon_P_Value": round(float(test.pvalue), 6),
        "Significant_At_0_05": (
            "YES" if test.pvalue < 0.05 else "NO"
        )
    })

with OUTPUT.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("K3 register vs vectorized paired analysis completed.")
print("Measurements analyzed:", sum(len(v) for v in results.values()))
print("Workloads analyzed:", len(rows))
print("Paired trials per workload: 30")
print("Statistical test: Wilcoxon signed-rank")
print("Output:", OUTPUT)
