import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "experiments" / "raw_results"

K1_FILE = RAW / "k1_statistical_summary.csv"
K2_FILE = RAW / "k2_statistical_summary.csv"
OUTPUT = RAW / "k1_vs_k2_comparison.csv"


def load_summary(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    data = {}

    for row in rows:
        key = (int(row["M"]), int(row["N"]), int(row["K"]))

        if key in data:
            raise SystemExit(f"Duplicate workload in {path}: {key}")

        if int(row["Trials"]) != 5:
            raise SystemExit(f"Expected 5 trials for {key} in {path}")

        if row["Correctness"] != "PASS":
            raise SystemExit(f"Correctness failure for {key} in {path}")

        data[key] = row

    return data


k1 = load_summary(K1_FILE)
k2 = load_summary(K2_FILE)

if len(k1) != 16 or len(k2) != 16:
    raise SystemExit("ERROR: Both summaries must contain 16 workloads.")

if set(k1) != set(k2):
    raise SystemExit("ERROR: K1 and K2 workload dimensions do not match.")

results = []

for key in k1:
    a = k1[key]
    b = k2[key]

    k1_time = float(a["Mean_Time_ms"])
    k2_time = float(b["Mean_Time_ms"])

    speedup = k1_time / k2_time
    reduction = (1 - k2_time / k1_time) * 100

    results.append({
        "M": key[0],
        "N": key[1],
        "K": key[2],
        "K1_Mean_Time_ms": k1_time,
        "K2_Mean_Time_ms": k2_time,
        "Speedup_K1_over_K2": speedup,
        "Time_Reduction_Percent": reduction,
        "K1_CV_Percent": float(a["CV_Time_Percent"]),
        "K2_CV_Percent": float(b["CV_Time_Percent"]),
        "K1_GFLOPS": float(a["Mean_GFLOPS"]),
        "K2_GFLOPS": float(b["Mean_GFLOPS"]),
        "K1_Correctness": a["Correctness"],
        "K2_Correctness": b["Correctness"]
    })

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()

    for row in results:
        writer.writerow({
            key: f"{value:.4f}" if isinstance(value, float) else value
            for key, value in row.items()
        })

faster = sum(1 for r in results if r["Speedup_K1_over_K2"] > 1)
slower = sum(1 for r in results if r["Speedup_K1_over_K2"] < 1)
equal = len(results) - faster - slower

geomean = math.exp(
    sum(math.log(r["Speedup_K1_over_K2"]) for r in results)
    / len(results)
)

print("K1 vs K2 comparison completed.")
print(f"Workloads compared: {len(results)}")
print(f"K2 faster: {faster}")
print(f"K2 slower: {slower}")
print(f"Equal performance: {equal}")
print(f"Geometric mean speedup: {geomean:.4f}x")
print(f"Output: {OUTPUT}")