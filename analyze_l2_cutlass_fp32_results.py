import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "experiments" / "raw_results"
    / "l2_cutlass_fp32_repeated_trials.csv"
)

OUTPUT_FILE = (
    ROOT / "experiments" / "raw_results"
    / "l2_cutlass_fp32_statistical_summary.csv"
)


def load_results():
    results = []

    with open(INPUT_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        required_fields = {
            "workload_id",
            "category",
            "M",
            "N",
            "K",
            "trial",
            "average_gpu_time_ms",
            "gflops",
            "max_absolute_error",
            "rms_error",
            "correctness",
            "execution_status",
        }

        missing = required_fields - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing)}"
            )

        for row in reader:
            results.append({
                "workload_id": row["workload_id"],
                "category": row["category"],
                "M": int(row["M"]),
                "N": int(row["N"]),
                "K": int(row["K"]),
                "trial": int(row["trial"]),
                "gpu_time_ms": float(
                    row["average_gpu_time_ms"]
                ),
                "gflops": float(row["gflops"]),
                "max_absolute_error": float(
                    row["max_absolute_error"]
                ),
                "rms_error": float(row["rms_error"]),
                "correctness": row["correctness"],
                "execution_status": row["execution_status"],
            })

    return results


def analyze_workload(rows):
    times = [row["gpu_time_ms"] for row in rows]
    gflops = [row["gflops"] for row in rows]

    max_errors = [
        row["max_absolute_error"] for row in rows
    ]

    rms_errors = [
        row["rms_error"] for row in rows
    ]

    mean_time = statistics.mean(times)
    median_time = statistics.median(times)

    std_time = (
        statistics.stdev(times)
        if len(times) > 1 else 0.0
    )

    cv_time = (
        (std_time / mean_time) * 100.0
        if mean_time != 0 else 0.0
    )

    all_passed = all(
        row["correctness"] == "PASS"
        and row["execution_status"] == "PASS"
        for row in rows
    )

    return {
        "workload_id": rows[0]["workload_id"],
        "category": rows[0]["category"],
        "M": rows[0]["M"],
        "N": rows[0]["N"],
        "K": rows[0]["K"],
        "trials": len(rows),
        "mean_gpu_time_ms": mean_time,
        "median_gpu_time_ms": median_time,
        "std_gpu_time_ms": std_time,
        "gpu_time_cv_percent": cv_time,
        "mean_gflops": statistics.mean(gflops),
        "median_gflops": statistics.median(gflops),
        "mean_max_error": statistics.mean(max_errors),
        "worst_max_error": max(max_errors),
        "mean_rms_error": statistics.mean(rms_errors),
        "worst_rms_error": max(rms_errors),
        "correctness": "PASS" if all_passed else "FAIL",
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    results = load_results()

    if not results:
        raise ValueError("No benchmark measurements found.")

    grouped = {}

    for row in results:
        key = (
            row["workload_id"],
            row["M"],
            row["N"],
            row["K"],
        )

        grouped.setdefault(key, []).append(row)

    summaries = [
        analyze_workload(rows)
        for rows in grouped.values()
    ]

    fieldnames = list(summaries[0].keys())

    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(summaries)

    total_measurements = len(results)
    total_workloads = len(summaries)

    print("======================================")
    print("L2 CUTLASS FP32 STATISTICAL ANALYSIS")
    print("======================================")
    print(f"Measurements analyzed: {total_measurements}")
    print(f"Workloads analyzed: {total_workloads}")

    print(
        "Trials per workload: "
        f"{min(len(rows) for rows in grouped.values())}-"
        f"{max(len(rows) for rows in grouped.values())}"
    )

    print(
        "All workloads passed: "
        f"{all(s['correctness'] == 'PASS' for s in summaries)}"
    )

    print(f"Output: {OUTPUT_FILE.relative_to(ROOT)}")
    print("\nL2 statistical analysis completed.")


if __name__ == "__main__":
    main()