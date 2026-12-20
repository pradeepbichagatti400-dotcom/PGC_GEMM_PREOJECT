
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "experiments" / "raw_results"

WORKLOAD_FILE = (
    ROOT / "experiments" / "configs" / "workloads.csv"
)

OUTPUT_FILE = (
    BASE / "k1_k2_k3_k4_l1_l2_six_way_comparison.csv"
)

FILES = {
    "K1": "k1_statistical_summary.csv",
    "K2": "k2_statistical_summary.csv",
    "K3": "k3_vectorized_b_load_statistical_summary.csv",
    "K4": "k4_tensor_core_tf32_statistical_summary.csv",
    "L1": "l1_cublas_fp32_statistical_summary.csv",
    "L2": "l2_cutlass_fp32_statistical_summary.csv",
}

VERSIONS = ("K1", "K2", "K3", "K4", "L1", "L2")


def load_summary(filename, version):
    path = BASE / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    results = {}

    for row in rows:
        key = (
            int(row["M"]),
            int(row["N"]),
            int(row["K"]),
        )

        if version in ("K4", "L1", "L2"):
            record = {
                "workload_id": row.get("workload_id", ""),
                "category": row.get("category", ""),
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
                "workload_id": row.get("workload_id", ""),
                "category": row.get("category", ""),
                "time": float(row["Mean_Time_ms"]),
                "gflops": float(row["Mean_GFLOPS"]),
                "cv": float(row["CV_Time_Percent"]),
                "max_error": float(row["Max_Absolute_Error"]),
                "rms_error": float(row["RMS_Error"]),
                "correctness": row["Correctness"],
                "trials": int(row["Trials"]),
            }

        if key in results:
            raise ValueError(
                f"Duplicate workload in {filename}: {key}"
            )

        results[key] = record

    return results


def load_workloads():
    if not WORKLOAD_FILE.exists():
        raise FileNotFoundError(WORKLOAD_FILE)

    with WORKLOAD_FILE.open("r", newline="") as file:
        rows = list(csv.DictReader(file))

    workloads = []

    for row in rows:
        workloads.append({
            "workload_id": row["workload_id"],
            "category": row["category"],
            "M": int(row["M"]),
            "N": int(row["N"]),
            "K": int(row["K"]),
        })

    if len(workloads) != 16:
        raise ValueError(
            f"Expected 16 workloads, found {len(workloads)}"
        )

    dimensions = [
        (w["M"], w["N"], w["K"])
        for w in workloads
    ]

    if len(set(dimensions)) != len(dimensions):
        raise ValueError("Duplicate workload dimensions found.")

    return workloads


def validate_summaries(summaries, workloads):
    expected = {
        (w["M"], w["N"], w["K"])
        for w in workloads
    }

    for version, records in summaries.items():
        if set(records) != expected:
            missing = expected - set(records)
            extra = set(records) - expected

            raise ValueError(
                f"{version} workload mismatch. "
                f"Missing: {missing}; Extra: {extra}"
            )

        for key, data in records.items():
            if data["trials"] != 5:
                raise ValueError(
                    f"{version} {key}: expected 5 trials, "
                    f"found {data['trials']}"
                )

            if data["correctness"] != "PASS":
                raise ValueError(
                    f"{version} {key}: correctness is "
                    f"{data['correctness']}"
                )

            numeric_values = (
                data["time"],
                data["gflops"],
                data["cv"],
                data["max_error"],
                data["rms_error"],
            )

            if not all(
                value >= 0 and value < float("inf")
                for value in numeric_values
            ):
                raise ValueError(
                    f"{version} {key}: invalid numeric result"
                )

            if data["time"] <= 0:
                raise ValueError(
                    f"{version} {key}: non-positive GPU time"
                )


def build_columns():
    columns = [
        "workload_id",
        "category",
        "M",
        "N",
        "K",
    ]

    for version in VERSIONS:
        columns.extend([
            f"{version}_trials",
            f"{version}_time_ms",
            f"{version}_gflops",
            f"{version}_cv_percent",
            f"{version}_max_error",
            f"{version}_rms_error",
            f"{version}_correctness",
        ])

    for version in VERSIONS:
        if version != "K1":
            columns.append(f"{version}_speedup_vs_K1")

    columns.extend([
        "fastest_implementation",
        "fastest_time_ms",
        "fastest_gflops",
    ])

    return columns


def main():
    summaries = {
        version: load_summary(filename, version)
        for version, filename in FILES.items()
    }

    workloads = load_workloads()

    validate_summaries(summaries, workloads)

    columns = build_columns()

    with OUTPUT_FILE.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        for workload in workloads:
            key = (
                workload["M"],
                workload["N"],
                workload["K"],
            )

            row = {
                "workload_id": workload["workload_id"],
                "category": workload["category"],
                "M": workload["M"],
                "N": workload["N"],
                "K": workload["K"],
            }

            for version in VERSIONS:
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

            baseline_time = summaries["K1"][key]["time"]

            for version in VERSIONS:
                if version == "K1":
                    continue

                row[f"{version}_speedup_vs_K1"] = (
                    baseline_time / summaries[version][key]["time"]
                )

            fastest = min(
                VERSIONS,
                key=lambda version: summaries[version][key]["time"]
            )

            row["fastest_implementation"] = fastest
            row["fastest_time_ms"] = summaries[fastest][key]["time"]
            row["fastest_gflops"] = summaries[fastest][key]["gflops"]

            writer.writerow(row)

    print("==========================================")
    print("SIX-WAY GEMM CONSOLIDATED COMPARISON")
    print("==========================================")
    print(f"Workloads analyzed: {len(workloads)}")
    print(f"Implementations analyzed: {len(VERSIONS)}")
    print("Trials per workload: 5")
    print("Correctness validation: PASS")
    print(f"Output: {OUTPUT_FILE.relative_to(ROOT)}")
    print("\nSix-way comparison completed successfully.")


if __name__ == "__main__":
    main()
