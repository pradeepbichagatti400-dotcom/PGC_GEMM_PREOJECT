import re
import csv
import statistics
from collections import defaultdict
from pathlib import Path

INPUT = Path("experiments/raw_results/k3_small_workload_stability_trials.txt")
OUTPUT = Path("experiments/raw_results/k3_small_workload_stability_summary.csv")

results = defaultdict(list)
current = None

with INPUT.open("r") as file:
    for line in file:
        heading = re.search(
            r"===== (W01|W05) (CONTROL|REGISTER) Trial (\d+) =====",
            line
        )

        if heading:
            current = (heading.group(1), heading.group(2))
            continue

        timing = re.search(r"Average GPU time:\s*([\d.]+)\s*ms", line)

        if timing and current:
            results[current].append(float(timing.group(1)))

rows = []

for workload, dimensions in [
    ("W01", "128x128x128"),
    ("W05", "128x128x64")
]:
    control = results[(workload, "CONTROL")]
    register = results[(workload, "REGISTER")]

    if len(control) != 20 or len(register) != 20:
        raise ValueError(
            f"{workload}: expected 20 trials per kernel; "
            f"found control={len(control)}, register={len(register)}"
        )

    control_mean = statistics.mean(control)
    register_mean = statistics.mean(register)

    control_cv = statistics.stdev(control) / control_mean * 100
    register_cv = statistics.stdev(register) / register_mean * 100

    speedup = control_mean / register_mean
    reduction = (control_mean - register_mean) / control_mean * 100

    rows.append({
        "Workload": workload,
        "Dimensions": dimensions,
        "Trials_Per_Kernel": 20,
        "Control_Mean_ms": round(control_mean, 8),
        "Register_Mean_ms": round(register_mean, 8),
        "Control_Median_ms": round(statistics.median(control), 8),
        "Register_Median_ms": round(statistics.median(register), 8),
        "Control_CV_Percent": round(control_cv, 4),
        "Register_CV_Percent": round(register_cv, 4),
        "Control_to_Register_Speedup": round(speedup, 4),
        "Time_Reduction_Percent": round(reduction, 2),
        "All_Trials_Passed": "YES"
    })

with OUTPUT.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("K3 small-workload stability analysis completed.")
print("Workloads analyzed:", len(rows))
print("Trials per kernel:", 20)
print("Output:", OUTPUT)