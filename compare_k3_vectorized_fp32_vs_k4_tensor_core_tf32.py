
import csv
import math
import os
import sys

# ============================================================
# K3 FP32 vs K4 TENSOR CORE TF32 COMPARISON
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

K3_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k3_vectorized_b_load_statistical_summary.csv"
)

K4_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k4_tensor_core_tf32_statistical_summary.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results",
    "k3_fp32_vs_k4_tf32_comparison.csv"
)

# ============================================================
# LOAD CSV DATA
# ============================================================

def load_csv(path):

    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


# ============================================================
# CONVERT AND VALIDATE DIMENSIONS
# ============================================================

def workload_key(row):

    return (
        int(row["M"]),
        int(row["N"]),
        int(row["K"])
    )


# ============================================================
# MAIN COMPARISON
# ============================================================

def main():

    print("\n==========================================")
    print("K3 FP32 vs K4 TF32 COMPARISON")
    print("==========================================")

    try:

        k3_rows = load_csv(K3_FILE)
        k4_rows = load_csv(K4_FILE)

        if len(k3_rows) != 16 or len(k4_rows) != 16:
            raise ValueError(
                "Expected 16 workloads in both datasets."
            )

        # Create dimension-based lookup.
        k3_lookup = {}

        for row in k3_rows:

            key = workload_key(row)

            if key in k3_lookup:
                raise ValueError(
                    f"Duplicate K3 workload dimensions: {key}"
                )

            k3_lookup[key] = row

        k4_lookup = {}

        for row in k4_rows:

            key = workload_key(row)

            if key in k4_lookup:
                raise ValueError(
                    f"Duplicate K4 workload dimensions: {key}"
                )

            k4_lookup[key] = row

        if set(k3_lookup) != set(k4_lookup):
            raise ValueError(
                "K3 and K4 workload dimensions do not match."
            )

        comparison = []

        faster_count = 0
        slower_count = 0
        equal_count = 0

        speedups = []

        # ====================================================
        # COMPARE EACH WORKLOAD
        # ====================================================

        for key in sorted(k4_lookup):

            k3 = k3_lookup[key]
            k4 = k4_lookup[key]

            M, N, K = key

            if k3["Correctness"] != "PASS":
                raise ValueError(
                    f"K3 correctness failure: {key}"
                )

            if k4["correctness"] != "PASS":
                raise ValueError(
                    f"K4 correctness failure: {key}"
                )

            if int(k3["Trials"]) != 5 or int(k4["trials"]) != 5:
                raise ValueError(
                    f"Unexpected trial count: {key}"
                )

            k3_time = float(k3["Mean_Time_ms"])
            k4_time = float(k4["mean_gpu_time_ms"])

            k3_gflops = float(k3["Mean_GFLOPS"])
            k4_gflops = float(k4["mean_gflops"])

            k3_max_error = float(k3["Max_Absolute_Error"])
            k4_max_error = float(k4["worst_max_error"])

            k3_rms_error = float(k3["RMS_Error"])
            k4_rms_error = float(k4["worst_rms_error"])

            if min(k3_time, k4_time, k3_gflops, k4_gflops) <= 0:
                raise ValueError(
                    f"Invalid performance measurement: {key}"
                )

            # Speedup > 1 means K4 is faster.
            speedup = k3_time / k4_time

            time_reduction = (
                (k3_time - k4_time) / k3_time
            ) * 100

            gflops_ratio = k4_gflops / k3_gflops

            if speedup > 1.000001:
                result = "K4_FASTER"
                faster_count += 1

            elif speedup < 0.999999:
                result = "K4_SLOWER"
                slower_count += 1

            else:
                result = "SIMILAR"
                equal_count += 1

            speedups.append(speedup)

            comparison.append({

                "M": M,
                "N": N,
                "K": K,

                "K3_FP32_mean_time_ms": k3_time,
                "K4_TF32_mean_time_ms": k4_time,

                "K3_FP32_mean_gflops": k3_gflops,
                "K4_TF32_mean_gflops": k4_gflops,

                "K4_speedup_vs_K3": speedup,
                "K4_time_reduction_percent": time_reduction,
                "K4_GFLOPS_ratio_vs_K3": gflops_ratio,

                "K3_FP32_max_error": k3_max_error,
                "K4_TF32_max_error": k4_max_error,

                "K3_FP32_rms_error": k3_rms_error,
                "K4_TF32_rms_error": k4_rms_error,

                "K3_time_CV_percent": float(
                    k3["CV_Time_Percent"]
                ),

                "K4_time_CV_percent": float(
                    k4["gpu_time_cv_percent"]
                ),

                "K3_correctness": k3["Correctness"],
                "K4_correctness": k4["correctness"],

                "comparison_result": result
            })

        # ====================================================
        # SAVE COMPARISON CSV
        # ====================================================

        fieldnames = list(comparison[0].keys())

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
            writer.writerows(comparison)

        # ====================================================
        # AGGREGATE RESULTS
        # ====================================================

        geometric_mean_speedup = math.exp(
            sum(math.log(value) for value in speedups)
            / len(speedups)
        )

        average_speedup = sum(speedups) / len(speedups)

        # ====================================================
        # FINAL SUMMARY
        # ====================================================

        print("\nComparison completed successfully.")

        print(f"\nWorkloads compared: {len(comparison)}")
        print("Trials per workload: 5")

        print("\nK4 vs K3 results:")
        print(f"K4 faster: {faster_count}")
        print(f"K4 slower: {slower_count}")
        print(f"Similar: {equal_count}")

        print(
            "\nGeometric mean speedup: "
            f"{geometric_mean_speedup:.4f}x"
        )

        print(
            "Arithmetic mean speedup: "
            f"{average_speedup:.4f}x"
        )

        print("\nOutput saved:")
        print(OUTPUT_FILE)

        print(
            "\nNOTE: K3 uses FP32 while K4 uses TF32. "
            "Performance and numerical accuracy must "
            "be evaluated separately."
        )

    except Exception as error:

        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
