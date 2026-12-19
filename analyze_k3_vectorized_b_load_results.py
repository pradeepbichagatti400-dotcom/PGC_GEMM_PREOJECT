
import re
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT = (
    ROOT / "experiments" / "raw_results" /
    "k3_vectorized_b_load_repeated_trials.txt"
)

OUTPUT = (
    ROOT / "experiments" / "raw_results" /
    "k3_vectorized_b_load_statistical_summary.csv"
)

text = INPUT.read_text(encoding="utf-8")

pattern = re.compile(
    r"^===== Trial \d+ - \w+: M=(\d+) N=(\d+) K=(\d+) =====\s*"
    r"(.*?)(?=^===== Trial|\Z)",
    re.M | re.S
)

records = []

for match in pattern.finditer(text):

    m, n, k = map(int, match.group(1, 2, 3))
    block = match.group(4)

    def get_value(label):
        result = re.search(
            rf"{re.escape(label)}:\s*([\d.]+)",
            block
        )

        if not result:
            raise ValueError(
                f"Missing {label} for M={m}, N={n}, K={k}"
            )

        return float(result.group(1))

    correctness = re.search(
        r"Correctness:\s*(PASS|FAIL)",
        block
    )

    if not correctness:
        raise SystemExit(
            f"Missing correctness result for M={m}, N={n}, K={k}"
        )

    records.append({
        "key": (m, n, k),
        "time": get_value("Average GPU time"),
        "gflops": get_value("GFLOPS"),
        "max_error": get_value("Max absolute error"),
        "rms_error": get_value("RMS error"),
        "correctness": correctness.group(1)
    })

# Validate total measurements.
if len(records) != 80:
    raise SystemExit(
        f"ERROR: Expected 80 measurements, found {len(records)}."
    )

groups = {}

for record in records:
    groups.setdefault(record["key"], []).append(record)

# Validate workload and trial counts.
if len(groups) != 16:
    raise SystemExit(
        f"ERROR: Expected 16 workloads, found {len(groups)}."
    )

if any(len(trials) != 5 for trials in groups.values()):
    raise SystemExit(
        "ERROR: Every workload must contain exactly 5 trials."
    )

with OUTPUT.open("w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "M", "N", "K", "Trials",
        "Mean_Time_ms",
        "Median_Time_ms",
        "StdDev_Time_ms",
        "CV_Time_Percent",
        "Mean_GFLOPS",
        "Median_GFLOPS",
        "Max_Absolute_Error",
        "RMS_Error",
        "Correctness"
    ])

    for (m, n, k), trials in sorted(groups.items()):

        times = [x["time"] for x in trials]
        gflops = [x["gflops"] for x in trials]

        mean_time = statistics.mean(times)
        std_time = statistics.stdev(times)

        cv = (
            (std_time / mean_time) * 100
            if mean_time else 0
        )

        writer.writerow([
            m,
            n,
            k,
            len(trials),
            f"{mean_time:.8f}",
            f"{statistics.median(times):.8f}",
            f"{std_time:.8f}",
            f"{cv:.4f}",
            f"{statistics.mean(gflops):.4f}",
            f"{statistics.median(gflops):.4f}",
            f"{max(x['max_error'] for x in trials):.8f}",
            f"{max(x['rms_error'] for x in trials):.8f}",
            "PASS" if all(
                x["correctness"] == "PASS"
                for x in trials
            ) else "FAIL"
        ])

print("K3 vectorized B-load statistical analysis completed.")
print(f"Measurements analyzed: {len(records)}")
print(f"Workloads analyzed: {len(groups)}")
print("Trials per workload: 5")
print(f"Output: {OUTPUT}")
