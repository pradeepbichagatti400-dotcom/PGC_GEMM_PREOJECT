
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

# ============================================================
# K3 FP32 vs K4 TF32 PAIRED STATISTICAL ANALYSIS
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k3_fp32_vs_k4_tf32_paired_30_trials.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k3_fp32_vs_k4_tf32_paired_30_trials_statistical_summary.csv"
)

EXPECTED_TRIALS = 30
BOOTSTRAP_SAMPLES = 20000
RANDOM_SEED = 42

# ============================================================
# LOAD AND VALIDATE RAW DATA
# ============================================================

def load_data():

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(INPUT_FILE)

    workloads = {}

    with open(
        INPUT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required = [
            "workload_id",
            "pair",
            "K3_gpu_time_ms",
            "K4_gpu_time_ms",
            "K3_gflops",
            "K4_gflops",
            "K3_max_error",
            "K4_max_error",
            "K3_rms_error",
            "K4_rms_error",
            "K3_correctness",
            "K4_correctness",
            "status"
        ]

        missing = set(required) - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing)}"
            )

        for row in reader:

            workload_id = row["workload_id"]

            if workload_id not in workloads:
                workloads[workload_id] = []

            if row["status"] != "PASS":
                raise ValueError(
                    f"{workload_id}: failed benchmark record."
                )

            if (
                row["K3_correctness"] != "PASS"
                or row["K4_correctness"] != "PASS"
            ):
                raise ValueError(
                    f"{workload_id}: correctness failure."
                )

            k3_time = float(row["K3_gpu_time_ms"])
            k4_time = float(row["K4_gpu_time_ms"])

            if (
                not np.isfinite(k3_time)
                or not np.isfinite(k4_time)
                or k3_time <= 0
                or k4_time <= 0
            ):
                raise ValueError(
                    f"{workload_id}: invalid GPU timing."
                )

            workloads[workload_id].append({
                "pair": int(row["pair"]),
                "k3_time": k3_time,
                "k4_time": k4_time,
                "k3_gflops": float(row["K3_gflops"]),
                "k4_gflops": float(row["K4_gflops"]),
                "k3_max_error": float(row["K3_max_error"]),
                "k4_max_error": float(row["K4_max_error"]),
                "k3_rms_error": float(row["K3_rms_error"]),
                "k4_rms_error": float(row["K4_rms_error"])
            })

    if not workloads:
        raise ValueError("No benchmark records found.")

    for workload_id, records in workloads.items():

        if len(records) != EXPECTED_TRIALS:
            raise ValueError(
                f"{workload_id}: expected {EXPECTED_TRIALS} "
                f"pairs, found {len(records)}."
            )

        pair_numbers = sorted(
            record["pair"] for record in records
        )

        if pair_numbers != list(range(1, EXPECTED_TRIALS + 1)):
            raise ValueError(
                f"{workload_id}: missing or duplicate pair numbers."
            )

    return workloads


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_median_ci(values, rng):

    values = np.asarray(values, dtype=float)

    bootstrap_medians = np.empty(
        BOOTSTRAP_SAMPLES,
        dtype=float
    )

    for i in range(BOOTSTRAP_SAMPLES):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        bootstrap_medians[i] = np.median(sample)

    lower, upper = np.percentile(
        bootstrap_medians,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


# ============================================================
# PAIRED STATISTICAL ANALYSIS
# ============================================================

def analyze_workload(workload_id, records, rng):

    records = sorted(
        records,
        key=lambda item: item["pair"]
    )

    k3_times = np.array(
        [r["k3_time"] for r in records],
        dtype=float
    )

    k4_times = np.array(
        [r["k4_time"] for r in records],
        dtype=float
    )

    speedups = k3_times / k4_times

    time_reductions = (
        (k3_times - k4_times) / k3_times
    ) * 100.0

    differences = k3_times - k4_times

    # Positive difference means K4 is faster.
    faster_count = int(np.sum(differences > 0))
    slower_count = int(np.sum(differences < 0))
    tie_count = int(np.sum(differences == 0))

    # Paired, two-sided Wilcoxon signed-rank test.
    if np.all(differences == 0):
        statistic = 0.0
        p_value = 1.0
    else:
        test = wilcoxon(
            k3_times,
            k4_times,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto"
        )

        statistic = float(test.statistic)
        p_value = float(test.pvalue)

    speedup_ci = bootstrap_median_ci(
        speedups,
        rng
    )

    reduction_ci = bootstrap_median_ci(
        time_reductions,
        rng
    )

    return {
        "workload_id": workload_id,
        "pairs": len(records),

        "K3_mean_time_ms": float(np.mean(k3_times)),
        "K4_mean_time_ms": float(np.mean(k4_times)),

        "K3_median_time_ms": float(np.median(k3_times)),
        "K4_median_time_ms": float(np.median(k4_times)),

        "mean_paired_speedup": float(np.mean(speedups)),
        "median_paired_speedup": float(np.median(speedups)),
        "geometric_mean_paired_speedup": float(
            np.exp(np.mean(np.log(speedups)))
        ),

        "median_time_reduction_percent": float(
            np.median(time_reductions)
        ),

        "speedup_CI95_lower": speedup_ci[0],
        "speedup_CI95_upper": speedup_ci[1],

        "time_reduction_CI95_lower_percent": reduction_ci[0],
        "time_reduction_CI95_upper_percent": reduction_ci[1],

        "K4_faster_pairs": faster_count,
        "K4_slower_pairs": slower_count,
        "tied_pairs": tie_count,

        "K3_mean_gflops": float(np.mean([
            r["k3_gflops"] for r in records
        ])),

        "K4_mean_gflops": float(np.mean([
            r["k4_gflops"] for r in records
        ])),

        "K3_max_error_worst": float(np.max([
            r["k3_max_error"] for r in records
        ])),

        "K4_max_error_worst": float(np.max([
            r["k4_max_error"] for r in records
        ])),

        "K3_rms_error_worst": float(np.max([
            r["k3_rms_error"] for r in records
        ])),

        "K4_rms_error_worst": float(np.max([
            r["k4_rms_error"] for r in records
        ])),

        "wilcoxon_statistic": statistic,
        "wilcoxon_p_value": p_value
    }


# ============================================================
# HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def apply_holm_correction(results):

    ordered = sorted(
        range(len(results)),
        key=lambda i: results[i]["wilcoxon_p_value"]
    )

    number_of_tests = len(results)
    previous_adjusted = 0.0

    for rank, index in enumerate(ordered):

        raw_p = results[index]["wilcoxon_p_value"]

        adjusted = min(
            1.0,
            (number_of_tests - rank) * raw_p
        )

        adjusted = max(
            adjusted,
            previous_adjusted
        )

        previous_adjusted = adjusted

        results[index]["holm_adjusted_p_value"] = adjusted

        results[index]["significant_at_0_05"] = (
            "YES" if adjusted < 0.05 else "NO"
        )


# ============================================================
# SAVE SUMMARY
# ============================================================

def save_summary(results):

    fieldnames = list(results[0].keys())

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
        writer.writerows(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")
    print("K3 FP32 vs K4 TF32 PAIRED ANALYSIS")
    print("==========================================")

    print("\nLoading paired benchmark measurements...")

    workloads = load_data()

    rng = np.random.default_rng(RANDOM_SEED)

    results = []

    for workload_id in sorted(workloads):

        result = analyze_workload(
            workload_id,
            workloads[workload_id],
            rng
        )

        results.append(result)

    apply_holm_correction(results)

    save_summary(results)

    print("\nStatistical analysis completed.")
    print(f"Workloads analyzed: {len(results)}")
    print(f"Trials per workload: {EXPECTED_TRIALS}")
    print(f"Total paired measurements: "
          f"{len(results) * EXPECTED_TRIALS}")

    print("\nHolm-adjusted statistical results:")

    for result in results:

        print(
            f"{result['workload_id']}: "
            f"median speedup="
            f"{result['median_paired_speedup']:.4f}x, "
            f"adjusted p="
            f"{result['holm_adjusted_p_value']:.6f}, "
            f"significant="
            f"{result['significant_at_0_05']}"
        )

    print("\nOutput saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
