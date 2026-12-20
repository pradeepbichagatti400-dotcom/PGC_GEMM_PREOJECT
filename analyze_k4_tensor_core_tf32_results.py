
import csv
import math
import os
import statistics
import sys
from collections import defaultdict

# ============================================================
# K4 TENSOR CORE TF32 - STATISTICAL ANALYSIS
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k4_tensor_core_tf32_repeated_trials.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k4_tensor_core_tf32_statistical_summary.csv"
)

EXPECTED_TRIALS = 5

# ============================================================
# LOAD BENCHMARK RESULTS
# ============================================================

def load_results():

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(
            f"Benchmark results not found: {INPUT_FILE}"
        )

    results = defaultdict(list)

    with open(
        INPUT_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "workload_id",
            "category",
            "M",
            "N",
            "K",
            "trial",
            "gpu_time_ms",
            "gflops",
            "max_error",
            "rms_error",
            "correctness",
            "status"
        }

        if reader.fieldnames is None:
            raise ValueError("Input CSV has no header.")

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing)}"
            )

        for row in reader:

            if row["status"] != "PASS":
                raise ValueError(
                    f"Non-PASS result found: "
                    f"{row['workload_id']} trial {row['trial']}"
                )

            if row["correctness"] != "PASS":
                raise ValueError(
                    f"Correctness failure: {row['workload_id']}"
                )

            workload_id = row["workload_id"]

            measurement = {
                "category": row["category"],
                "M": int(row["M"]),
                "N": int(row["N"]),
                "K": int(row["K"]),
                "trial": int(row["trial"]),
                "gpu_time_ms": float(row["gpu_time_ms"]),
                "gflops": float(row["gflops"]),
                "max_error": float(row["max_error"]),
                "rms_error": float(row["rms_error"])
            }

            numeric_values = [
                measurement["gpu_time_ms"],
                measurement["gflops"],
                measurement["max_error"],
                measurement["rms_error"]
            ]

            if not all(math.isfinite(x) for x in numeric_values):
                raise ValueError(
                    f"Non-finite measurement: {workload_id}"
                )

            if measurement["gpu_time_ms"] <= 0:
                raise ValueError(
                    f"Invalid GPU time: {workload_id}"
                )

            if measurement["gflops"] <= 0:
                raise ValueError(
                    f"Invalid GFLOPS: {workload_id}"
                )

            results[workload_id].append(measurement)

    if not results:
        raise ValueError("No benchmark measurements found.")

    return results


# ============================================================
# CALCULATE STATISTICS
# ============================================================

def calculate_statistics(values):

    mean_value = statistics.mean(values)
    median_value = statistics.median(values)

    std_value = (
        statistics.stdev(values)
        if len(values) > 1
        else 0.0
    )

    cv_percent = (
        (std_value / mean_value) * 100
        if mean_value != 0
        else 0.0
    )

    return {
        "mean": mean_value,
        "median": median_value,
        "std_dev": std_value,
        "min": min(values),
        "max": max(values),
        "cv_percent": cv_percent
    }


# ============================================================
# BUILD SUMMARY
# ============================================================

def analyze_results(results):

    summary = []

    for workload_id in sorted(results):

        measurements = results[workload_id]

        trial_count = len(measurements)

        if trial_count != EXPECTED_TRIALS:
            raise ValueError(
                f"{workload_id}: Expected {EXPECTED_TRIALS} "
                f"trials, found {trial_count}."
            )

        metadata = measurements[0]

        # Verify dimensions and category remain consistent.
        for item in measurements:

            if (
                item["M"] != metadata["M"]
                or item["N"] != metadata["N"]
                or item["K"] != metadata["K"]
                or item["category"] != metadata["category"]
            ):
                raise ValueError(
                    f"Inconsistent workload metadata: {workload_id}"
                )

        gpu_stats = calculate_statistics([
            item["gpu_time_ms"]
            for item in measurements
        ])

        gflops_stats = calculate_statistics([
            item["gflops"]
            for item in measurements
        ])

        max_error_stats = calculate_statistics([
            item["max_error"]
            for item in measurements
        ])

        rms_error_stats = calculate_statistics([
            item["rms_error"]
            for item in measurements
        ])

        summary.append({
            "workload_id": workload_id,
            "category": metadata["category"],
            "M": metadata["M"],
            "N": metadata["N"],
            "K": metadata["K"],
            "trials": trial_count,

            "mean_gpu_time_ms": gpu_stats["mean"],
            "median_gpu_time_ms": gpu_stats["median"],
            "std_gpu_time_ms": gpu_stats["std_dev"],
            "min_gpu_time_ms": gpu_stats["min"],
            "max_gpu_time_ms": gpu_stats["max"],
            "gpu_time_cv_percent": gpu_stats["cv_percent"],

            "mean_gflops": gflops_stats["mean"],
            "median_gflops": gflops_stats["median"],
            "std_gflops": gflops_stats["std_dev"],
            "gflops_cv_percent": gflops_stats["cv_percent"],

            "mean_max_error": max_error_stats["mean"],
            "worst_max_error": max_error_stats["max"],

            "mean_rms_error": rms_error_stats["mean"],
            "worst_rms_error": rms_error_stats["max"],

            "correctness": "PASS"
        })

    return summary


# ============================================================
# SAVE STATISTICAL SUMMARY
# ============================================================

def save_summary(summary):

    fieldnames = list(summary[0].keys())

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(summary)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")
    print("K4 TF32 STATISTICAL ANALYSIS")
    print("==========================================")

    try:

        results = load_results()

        total_measurements = sum(
            len(items)
            for items in results.values()
        )

        summary = analyze_results(results)

        save_summary(summary)

        print("\nStatistical analysis completed.")
        print(f"Workloads analyzed: {len(summary)}")
        print(f"Measurements analyzed: {total_measurements}")
        print(f"Trials per workload: {EXPECTED_TRIALS}")

        print("\nStatistics calculated:")
        print("- Mean GPU time")
        print("- Median GPU time")
        print("- Standard deviation")
        print("- Minimum and maximum GPU time")
        print("- GPU time coefficient of variation")
        print("- Mean and median GFLOPS")
        print("- GFLOPS standard deviation and CV")
        print("- Mean and worst maximum absolute error")
        print("- Mean and worst RMS error")

        print("\nOutput:")
        print(OUTPUT_FILE)

    except Exception as error:

        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
