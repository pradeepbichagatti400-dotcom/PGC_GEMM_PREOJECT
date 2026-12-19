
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
    "k3_small_workload_paired_stability_trials.txt"
)

OUTPUT = Path(
    "experiments/raw_results/"
    "k3_small_workload_paired_stability_summary.csv"
)

results = defaultdict(dict)
current = None

with INPUT.open("r") as file:
    for line in file:
        heading = re.search(
            r"===== (W01|W05) (CONTROL|REGISTER) Trial (\d+) =====",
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
            results[(current[0], current[2])][current[1]] = float(
                timing.group(1)
            )

rows = []

for workload, dimensions in [
    ("W01", "128x128x128"),
    ("W05", "128x128x64")
]:
    control = []
    register = []
    paired_speedups = []
    paired_reductions = []

    for trial in range(1, 31):
        pair = results.get((workload, trial), {})

        if "CONTROL" not in pair or "REGISTER" not in pair:
            raise ValueError(
                f"Missing measurement: {workload}, trial {trial}"
            )

        c = pair["CONTROL"]
        r = pair["REGISTER"]

        control.append(c)
        register.append(r)
        paired_speedups.append(c / r)
        paired_reductions.append((c - r) / c * 100)

    differences = [
        c - r for c, r in zip(control, register)
    ]

    c_mean = statistics.mean(control)
    r_mean = statistics.mean(register)

    # Geometric mean of paired speedup ratios
    geometric_speedup = math.exp(
        statistics.mean(math.log(x) for x in paired_speedups)
    )

    # Wilcoxon signed-rank test on paired timing differences
    test = wilcoxon(
        differences,
        alternative="two-sided",
        method="auto"
    )

    rows.append({
        "Workload": workload,
        "Dimensions": dimensions,
        "Paired_Trials": 30,
        "Control_Mean_ms": round(c_mean, 8),
        "Register_Mean_ms": round(r_mean, 8),
        "Control_Median_ms": round(statistics.median(control), 8),
        "Register_Median_ms": round(statistics.median(register), 8),
        "Control_CV_Percent": round(
            statistics.stdev(control) / c_mean * 100, 4
        ),
        "Register_CV_Percent": round(
            statistics.stdev(register) / r_mean * 100, 4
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
        "Register_Faster_Pairs": sum(
            r < c for c, r in zip(control, register)
        ),
        "Control_Faster_Pairs": sum(
            c < r for c, r in zip(control, register)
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

print("K3 paired statistical analysis completed.")
print("Workloads analyzed:", len(rows))
print("Paired trials per workload: 30")
print("Statistical test: Wilcoxon signed-rank")
print("Output:", OUTPUT)
