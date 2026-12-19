
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "experiments" / "raw_results"

CONTROL_FILE = RESULTS / "k3_statistical_summary.csv"
OPTIMIZED_FILE = RESULTS / "k3_register_tiling_statistical_summary.csv"

OUTPUT_FILE = RESULTS / "k3_control_vs_register_tiling.csv"


def load_results(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 16:
        raise SystemExit(
            f"ERROR: Expected 16 workloads in {path.name}, found {len(rows)}."
        )

    return {
        (int(row["M"]), int(row["N"]), int(row["K"])): row
        for row in rows
    }


control = load_results(CONTROL_FILE)
optimized = load_results(OPTIMIZED_FILE)

if set(control) != set(optimized):
    raise SystemExit("ERROR: Workload sets do not match.")

results = []
speedups = []

for key in sorted(control):

    m, n, k = key

    control_time = float(control[key]["Mean_Time_ms"])
    optimized_time = float(optimized[key]["Mean_Time_ms"])

    if optimized_time <= 0:
        raise SystemExit(f"ERROR: Invalid optimized time for {key}.")

    speedup = control_time / optimized_time

    time_reduction = (
        (control_time - optimized_time) / control_time * 100
        if control_time > 0 else 0
    )

    if control_time > 0:
        speedups.append(speedup)

    results.append([
        m, n, k,
        f"{control_time:.8f}",
        f"{optimized_time:.8f}",
        f"{speedup:.4f}",
        f"{time_reduction:.2f}",
        control[key]["CV_Time_Percent"],
        optimized[key]["CV_Time_Percent"],
        control[key]["Correctness"],
        optimized[key]["Correctness"]
    ])


with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "M", "N", "K",
        "K3_Control_Mean_Time_ms",
        "K3_Register_Tiling_Mean_Time_ms",
        "Control_to_Register_Speedup",
        "GPU_Time_Reduction_Percent",
        "Control_CV_Percent",
        "Register_Tiling_CV_Percent",
        "Control_Correctness",
        "Register_Tiling_Correctness"
    ])

    writer.writerows(results)


faster = sum(1 for row in results if float(row[5]) > 1)
slower = sum(1 for row in results if float(row[5]) < 1)
equal = len(results) - faster - slower

geomean = statistics.geometric_mean(speedups)

print("==========================================")
print("K3 CONTROL VS REGISTER-TILING COMPARISON")
print("==========================================")
print(f"Workloads compared: {len(results)}")
print(f"Register tiling faster: {faster}")
print(f"Register tiling slower: {slower}")
print(f"Equal performance: {equal}")
print(f"Geometric mean speedup: {geomean:.4f}x")
print(f"Output: {OUTPUT_FILE}")

print()
print("Correctness:")
print(
    "Control:",
    all(row[9] == "PASS" for row in results)
)
print(
    "Register tiling:",
    all(row[10] == "PASS" for row in results)
)
