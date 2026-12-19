
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "experiments" / "raw_results"

REGISTER_FILE = (
    RESULTS / "k3_register_tiling_statistical_summary.csv"
)

VECTORIZED_FILE = (
    RESULTS / "k3_vectorized_b_load_statistical_summary.csv"
)

OUTPUT_FILE = (
    RESULTS / "k3_register_vs_vectorized_b_load.csv"
)


def load_results(path):

    if not path.exists():
        raise SystemExit(
            f"ERROR: File not found: {path}"
        )

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 16:
        raise SystemExit(
            f"ERROR: Expected 16 workloads in {path.name}, "
            f"found {len(rows)}."
        )

    results = {}

    for row in rows:

        key = (
            int(row["M"]),
            int(row["N"]),
            int(row["K"])
        )

        if key in results:
            raise SystemExit(
                f"ERROR: Duplicate workload found: {key}"
            )

        results[key] = row

    return results


register = load_results(REGISTER_FILE)
vectorized = load_results(VECTORIZED_FILE)

if set(register) != set(vectorized):
    raise SystemExit("ERROR: Workload sets do not match.")

results = []
speedups = []

for key in sorted(register):

    m, n, k = key

    register_time = float(
        register[key]["Mean_Time_ms"]
    )

    vectorized_time = float(
        vectorized[key]["Mean_Time_ms"]
    )

    if register_time <= 0 or vectorized_time <= 0:
        raise SystemExit(
            f"ERROR: Invalid execution time for {key}."
        )

    speedup = register_time / vectorized_time

    time_reduction = (
        (register_time - vectorized_time)
        / register_time * 100
    )

    speedups.append(speedup)

    results.append([
        m,
        n,
        k,
        f"{register_time:.8f}",
        f"{vectorized_time:.8f}",
        f"{speedup:.4f}",
        f"{time_reduction:.2f}",
        register[key]["CV_Time_Percent"],
        vectorized[key]["CV_Time_Percent"],
        register[key]["Correctness"],
        vectorized[key]["Correctness"]
    ])


with OUTPUT_FILE.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "M",
        "N",
        "K",
        "K3_Register_Tiling_Mean_Time_ms",
        "K3_Vectorized_B_Load_Mean_Time_ms",
        "Register_to_Vectorized_Speedup",
        "GPU_Time_Reduction_Percent",
        "Register_Tiling_CV_Percent",
        "Vectorized_B_Load_CV_Percent",
        "Register_Tiling_Correctness",
        "Vectorized_B_Load_Correctness"
    ])

    writer.writerows(results)


faster = sum(
    1 for row in results
    if float(row[5]) > 1
)

slower = sum(
    1 for row in results
    if float(row[5]) < 1
)

equal = len(results) - faster - slower

geomean = statistics.geometric_mean(speedups)

print("==========================================")
print("K3 REGISTER VS VECTORIZED B-LOAD")
print("==========================================")

print(f"Workloads compared: {len(results)}")
print(f"Vectorized B-load faster: {faster}")
print(f"Vectorized B-load slower: {slower}")
print(f"Equal performance: {equal}")

print(
    f"Geometric mean speedup: {geomean:.4f}x"
)

print(f"Output: {OUTPUT_FILE}")

print()
print("Correctness:")

print(
    "Register tiling:",
    all(row[9] == "PASS" for row in results)
)

print(
    "Vectorized B-load:",
    all(row[10] == "PASS" for row in results)
)
