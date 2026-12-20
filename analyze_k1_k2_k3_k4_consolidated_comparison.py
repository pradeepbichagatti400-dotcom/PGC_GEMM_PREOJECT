
import csv
import math
from pathlib import Path

BASE = Path("experiments/raw_results")
OUTPUT = BASE / "k1_k2_k3_k4_consolidated_comparison.csv"

FILES = {
    "K1": "k1_statistical_summary.csv",
    "K2": "k2_statistical_summary.csv",
    "K3": "k3_vectorized_b_load_statistical_summary.csv",
    "K4": "k4_tensor_core_tf32_statistical_summary.csv",
}


def load_summary(filename, version):
    path = BASE / filename

    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    results = {}

    for row in rows:
        m = int(row["M"])
        n = int(row["N"])
        k = int(row["K"])
        key = (m, n, k)

        if version == "K4":
            record = {
                "time": float(row["mean_gpu_time_ms"]),
                "gflops": float(row["mean_gflops"]),
                "cv": float(row["gpu_time_cv_percent"]),
                "max_error": float(row["worst_max_error"]),
                "rms_error": float(row["worst_rms_error"]),
                "correctness": row["correctness"],
                "trials": int(row["trials"]),
            }
        else:
            record = {
                "time": float(row["Mean_Time_ms"]),
                "gflops": float(row["Mean_GFLOPS"]),
                "cv": float(row["CV_Time_Percent"]),
                "max_error": float(row["Max_Absolute_Error"]),
                "rms_error": float(row["RMS_Error"]),
                "correctness": row["Correctness"],
                "trials": int(row["Trials"]),
            }

        if key in results:
            raise ValueError(f"Duplicate workload in {filename}: {key}")

        results[key] = record

    return results


def main():
    summaries = {
        version: load_summary(filename, version)
        for version, filename in FILES.items()
    }

    expected = set(summaries["K1"])

    if len(expected) != 16:
        raise ValueError(f"Expected 16 K1 workloads, found {len(expected)}")

    for version, records in summaries.items():
        if set(records) != expected:
            raise ValueError(
                f"{version} workload dimensions do not match K1."
            )

    columns = [
        "workload_id", "category", "M", "N", "K",
        "K1_trials", "K1_time_ms", "K1_gflops", "K1_cv_percent",
        "K1_max_error", "K1_rms_error", "K1_correctness",
        "K2_trials", "K2_time_ms", "K2_gflops", "K2_cv_percent",
        "K2_max_error", "K2_rms_error", "K2_correctness",
        "K3_trials", "K3_time_ms", "K3_gflops", "K3_cv_percent",
        "K3_max_error", "K3_rms_error", "K3_correctness",
        "K4_trials", "K4_time_ms", "K4_gflops", "K4_cv_percent",
        "K4_max_error", "K4_rms_error", "K4_correctness",
        "K2_speedup_vs_K1", "K3_speedup_vs_K1",
        "K4_speedup_vs_K1", "K3_speedup_vs_K2",
        "K4_speedup_vs_K3",
    ]

    category_by_id = {
        "W01": "small_square",
        "W02": "medium_square",
        "W03": "large_square",
        "W04": "very_large_square",
        "W05": "attention_qkt",
        "W06": "attention_qkt",
        "W07": "attention_qkt",
        "W08": "attention_av",
        "W09": "attention_av",
        "W10": "ffn_projection",
        "W11": "ffn_projection",
        "W12": "ffn_projection",
        "W13": "decode_style",
        "W14": "decode_style",
        "W15": "decode_style",
        "W16": "decode_style",
    }

    ordered_keys = sorted(
        expected,
        key=lambda key: (
            next(
                (int(w[1:]) for w in category_by_id
                 if key == tuple(
                     int(x) for x in (
                         # Workload IDs are assigned below by dimensions.
                         # Sorting by dimensions is only a fallback.
                         str(key[0]), str(key[1]), str(key[2])
                     )
                 )),
                999
            ),
            key
        )
    )

    # Use the frozen workload configuration order.
    workload_file = Path("experiments/configs/workloads.csv")
    workload_rows = list(csv.DictReader(workload_file.open("r", newline="")))
    ordered_keys = [
        (int(r["M"]), int(r["N"]), int(r["K"]))
        for r in workload_rows
    ]

    if set(ordered_keys) != expected or len(ordered_keys) != 16:
        raise ValueError("Frozen workload configuration does not match summaries.")

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        for index, key in enumerate(ordered_keys, start=1):
            row = {
                "workload_id": f"W{index:02d}",
                "category": category_by_id[f"W{index:02d}"],
                "M": key[0],
                "N": key[1],
                "K": key[2],
            }

            for version in ("K1", "K2", "K3", "K4"):
                data = summaries[version][key]

                row.update({
                    f"{version}_trials": data["trials"],
                    f"{version}_time_ms": data["time"],
                    f"{version}_gflops": data["gflops"],
                    f"{version}_cv_percent": data["cv"],
                    f"{version}_max_error": data["max_error"],
                    f"{version}_rms_error": data["rms_error"],
                    f"{version}_correctness": data["correctness"],
                })

            row.update({
                "K2_speedup_vs_K1":
                    row["K1_time_ms"] / row["K2_time_ms"],
                "K3_speedup_vs_K1":
                    row["K1_time_ms"] / row["K3_time_ms"],
                "K4_speedup_vs_K1":
                    row["K1_time_ms"] / row["K4_time_ms"],
                "K3_speedup_vs_K2":
                    row["K2_time_ms"] / row["K3_time_ms"],
                "K4_speedup_vs_K3":
                    row["K3_time_ms"] / row["K4_time_ms"],
            })

            writer.writerow(row)

    print("K1-K4 consolidated comparison completed.")
    print("Workloads analyzed: 16")
    print("Kernel versions: K1, K2, K3, K4")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
