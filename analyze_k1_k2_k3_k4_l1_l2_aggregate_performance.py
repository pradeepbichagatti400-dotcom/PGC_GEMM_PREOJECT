
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "experiments" / "raw_results"

INPUT_FILE = RESULTS_DIR / "k1_k2_k3_k4_l1_l2_six_way_comparison.csv"

OVERALL_OUTPUT = RESULTS_DIR / "k1_k2_k3_k4_l1_l2_aggregate_performance_summary.csv"
CATEGORY_OUTPUT = RESULTS_DIR / "k1_k2_k3_k4_l1_l2_category_performance_summary.csv"

VERSIONS = ["K1", "K2", "K3", "K4", "L1", "L2"]
BASELINE = "K1"


def geometric_mean(values):
    if not values:
        raise ValueError("Cannot calculate geometric mean of empty data.")

    if any(value <= 0 or not math.isfinite(value) for value in values):
        raise ValueError("Speedup values must be positive and finite.")

    return math.exp(
        sum(math.log(value) for value in values) / len(values)
    )


def get_float(row, column):
    value = float(row[column])

    if not math.isfinite(value):
        raise ValueError(f"Invalid numeric value in column: {column}")

    return value


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    with INPUT_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 16:
        raise ValueError(f"Expected 16 workloads, found {len(rows)}.")

    required_columns = [
        "workload_id",
        "category",
        "fastest_implementation"
    ]

    for version in VERSIONS:
        required_columns.extend([
            f"{version}_trials",
            f"{version}_time_ms",
            f"{version}_gflops",
            f"{version}_cv_percent",
            f"{version}_max_error",
            f"{version}_rms_error",
            f"{version}_correctness"
        ])

    for column in required_columns:
        if column not in rows[0]:
            raise ValueError(f"Missing required column: {column}")

    speedups = defaultdict(list)
    category_speedups = defaultdict(lambda: defaultdict(list))

    faster = defaultdict(int)
    slower = defaultdict(int)
    tied = defaultdict(int)
    wins = defaultdict(int)

    for row in rows:
        workload = row["workload_id"]
        category = row["category"]

        baseline_time = get_float(row, "K1_time_ms")

        if baseline_time <= 0:
            raise ValueError(f"Invalid K1 time for {workload}")

        for version in VERSIONS:
            if row[f"{version}_correctness"].strip().upper() != "PASS":
                raise ValueError(
                    f"Correctness failure: {workload}, {version}"
                )

            trials = int(row[f"{version}_trials"])

            if trials != 5:
                raise ValueError(
                    f"Expected 5 trials: {workload}, {version}; found {trials}"
                )

            execution_time = get_float(row, f"{version}_time_ms")

            if execution_time <= 0:
                raise ValueError(
                    f"Invalid execution time: {workload}, {version}"
                )

            if version != BASELINE:
                speedup = baseline_time / execution_time

                speedups[version].append(speedup)
                category_speedups[category][version].append(speedup)

                if speedup > 1.000001:
                    faster[version] += 1
                elif speedup < 0.999999:
                    slower[version] += 1
                else:
                    tied[version] += 1

        fastest = min(
            VERSIONS,
            key=lambda version: get_float(
                row, f"{version}_time_ms"
            )
        )

        recorded_fastest = row["fastest_implementation"].strip().upper()

        if recorded_fastest != fastest:
            raise ValueError(
                f"Fastest implementation mismatch for {workload}: "
                f"CSV={recorded_fastest}, calculated={fastest}"
            )

        wins[fastest] += 1

    # Overall summary
    overall_rows = []

    for version in VERSIONS:
        values = [1.0] * len(rows) if version == BASELINE else speedups[version]

        overall_rows.append({
            "implementation": version,
            "workloads_analyzed": len(values),
            "geometric_mean_speedup_vs_K1": round(
                geometric_mean(values), 6
            ),
            "arithmetic_mean_speedup_vs_K1": round(
                statistics.mean(values), 6
            ),
            "median_speedup_vs_K1": round(
                statistics.median(values), 6
            ),
            "faster_than_K1": faster[version],
            "slower_than_K1": slower[version],
            "approximately_equal_to_K1": tied[version],
            "fastest_workload_count": wins[version]
        })

    with OVERALL_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=overall_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(overall_rows)

    # Category-wise summary
    category_rows = []

    for category in sorted(category_speedups):
        for version in VERSIONS:
            if version == BASELINE:
                continue

            values = category_speedups[category][version]

            category_rows.append({
                "category": category,
                "implementation": version,
                "workloads_analyzed": len(values),
                "geometric_mean_speedup_vs_K1": round(
                    geometric_mean(values), 6
                ),
                "arithmetic_mean_speedup_vs_K1": round(
                    statistics.mean(values), 6
                ),
                "median_speedup_vs_K1": round(
                    statistics.median(values), 6
                )
            })

    with CATEGORY_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=category_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(category_rows)

    print("SIX-WAY AGGREGATE PERFORMANCE ANALYSIS")
    print("--------------------------------------")
    print(f"Workloads analyzed: {len(rows)}")
    print(f"Implementations analyzed: {len(VERSIONS)}")
    print("Trials per workload: 5")
    print("Correctness validation: PASS")
    print()
    print("FASTEST WORKLOAD COUNTS")

    for version in VERSIONS:
        print(f"{version}: {wins[version]}")

    print()
    print("AGGREGATE SPEEDUP VS K1")

    for result in overall_rows:
        print(
            f"{result['implementation']}: "
            f"{result['geometric_mean_speedup_vs_K1']:.6f}x"
        )

    print()
    print("Aggregate analysis completed successfully.")
    print(f"Overall summary: {OVERALL_OUTPUT}")
    print(f"Category summary: {CATEGORY_OUTPUT}")


if __name__ == "__main__":
    main()
