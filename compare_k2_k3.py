import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

K2_FILE = ROOT / "experiments" / "raw_results" / "k2_statistical_summary.csv"
K3_FILE = ROOT / "experiments" / "raw_results" / "k3_statistical_summary.csv"
OUTPUT = ROOT / "experiments" / "raw_results" / "k2_vs_k3_control_comparison.csv"

def load_results(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 16:
        raise SystemExit(f"ERROR: Expected 16 workloads in {path.name}, found {len(rows)}.")

    return {
        (int(row["M"]), int(row["N"]), int(row["K"])): row
        for row in rows
    }

k2 = load_results(K2_FILE)
k3 = load_results(K3_FILE)

if set(k2) != set(k3):
    raise SystemExit("ERROR: K2 and K3 workload sets do not match.")

results = []
speedups = []

for key in sorted(k2):
    m, n, k = key

    k2_time = float(k2[key]["Mean_Time_ms"])
    k3_time = float(k3[key]["Mean_Time_ms"])

    speedup = k2_time / k3_time if k3_time else 0

    if speedup > 0:
        speedups.append(speedup)

    results.append([
        m, n, k,
        f"{k2_time:.8f}",
        f"{k3_time:.8f}",
        f"{speedup:.4f}",
        f"{(speedup - 1) * 100:.2f}",
        k2[key]["Correctness"],
        k3[key]["Correctness"]
    ])

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "M", "N", "K",
        "K2_Mean_Time_ms",
        "K3_Control_Mean_Time_ms",
        "K2_to_K3_Control_Speedup",
        "Performance_Change_Percent",
        "K2_Correctness",
        "K3_Control_Correctness"
    ])

    writer.writerows(results)

faster = sum(1 for row in results if float(row[5]) > 1)
slower = sum(1 for row in results if float(row[5]) < 1)
equal = len(results) - faster - slower

geomean = (
    statistics.geometric_mean(speedups)
    if speedups else 0
)

print("==========================================")
print("K2 VS K3 CONTROL COMPARISON")
print("==========================================")
print(f"Workloads compared: {len(results)}")
print(f"K3 control faster: {faster}")
print(f"K3 control slower: {slower}")
print(f"Equal performance: {equal}")
print(f"Geometric mean speedup (K2/K3): {geomean:.4f}x")
print(f"Output: {OUTPUT}")
print()
print("NOTE: K3 is currently an unchanged copy of K2.")
print("This is a control comparison, not an optimization result.")