
import csv
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ============================================================
# L2 CUTLASS FP32 GEMM - REPEATED BENCHMARK
#
# Workloads: 16
# Trials per workload: 5
# GPU iterations per trial: 100
# Total executions: 80
#
# Detailed results are saved after every execution.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

EXECUTABLE = (
    PROJECT_ROOT / "build" / "gemm_l2_cutlass_fp32.exe"
)

WORKLOAD_FILE = (
    PROJECT_ROOT / "experiments" / "configs" / "workloads.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "experiments"
    / "raw_results"
    / "l2_cutlass_fp32_repeated_trials.csv"
)

TRIALS_PER_WORKLOAD = 5
GPU_ITERATIONS = 100


def load_workloads():
    """Load the fixed 16-workload experiment configuration."""

    if not WORKLOAD_FILE.exists():
        raise FileNotFoundError(
            f"Workload configuration not found: {WORKLOAD_FILE}"
        )

    workloads = []

    with WORKLOAD_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "workload_id", "M", "N", "K", "category"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Workload CSV is missing required columns."
            )

        for row in reader:
            workloads.append({
                "workload_id": row["workload_id"],
                "M": int(row["M"]),
                "N": int(row["N"]),
                "K": int(row["K"]),
                "category": row["category"]
            })

    if len(workloads) != 16:
        raise ValueError(
            f"Expected 16 workloads, found {len(workloads)}."
        )

    return workloads


def extract_value(pattern, output):
    """Extract a numerical measurement from executable output."""

    match = re.search(pattern, output, re.MULTILINE)

    if match:
        return match.group(1).strip()

    return ""


def run_benchmark(workload, trial):
    """Execute one CUTLASS benchmark trial."""

    M = workload["M"]
    N = workload["N"]
    K = workload["K"]

    command = [
        str(EXECUTABLE),
        str(M),
        str(N),
        str(K),
        str(GPU_ITERATIONS)
    ]

    start_time = time.perf_counter()

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=PROJECT_ROOT
        )

        elapsed_seconds = time.perf_counter() - start_time

        output = result.stdout + "\n" + result.stderr

        gpu_time = extract_value(
            r"Average GPU time:\s*([0-9.eE+-]+)",
            output
        )

        gflops = extract_value(
            r"GFLOPS:\s*([0-9.eE+-]+)",
            output
        )

        max_error = extract_value(
            r"Max absolute error:\s*([0-9.eE+-]+)",
            output
        )

        rms_error = extract_value(
            r"RMS error:\s*([0-9.eE+-]+)",
            output
        )

        correctness = extract_value(
            r"Correctness:\s*(PASS|FAIL)",
            output
        )

        passed = (
            result.returncode == 0
            and correctness == "PASS"
            and gpu_time != ""
            and gflops != ""
            and max_error != ""
            and rms_error != ""
        )

        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "workload_id": workload["workload_id"],
            "category": workload["category"],
            "M": M,
            "N": N,
            "K": K,
            "trial": trial,
            "iterations": GPU_ITERATIONS,
            "average_gpu_time_ms": gpu_time,
            "gflops": gflops,
            "max_absolute_error": max_error,
            "rms_error": rms_error,
            "correctness": correctness,
            "execution_status": "PASS" if passed else "FAIL",
            "return_code": result.returncode,
            "elapsed_seconds": f"{elapsed_seconds:.4f}",
            "program_output": output.strip()
        }

    except subprocess.TimeoutExpired as error:
        elapsed_seconds = time.perf_counter() - start_time

        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "workload_id": workload["workload_id"],
            "category": workload["category"],
            "M": M,
            "N": N,
            "K": K,
            "trial": trial,
            "iterations": GPU_ITERATIONS,
            "average_gpu_time_ms": "",
            "gflops": "",
            "max_absolute_error": "",
            "rms_error": "",
            "correctness": "",
            "execution_status": "FAIL",
            "return_code": "TIMEOUT",
            "elapsed_seconds": f"{elapsed_seconds:.4f}",
            "program_output": str(error)
        }

    except Exception as error:
        elapsed_seconds = time.perf_counter() - start_time

        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "workload_id": workload["workload_id"],
            "category": workload["category"],
            "M": M,
            "N": N,
            "K": K,
            "trial": trial,
            "iterations": GPU_ITERATIONS,
            "average_gpu_time_ms": "",
            "gflops": "",
            "max_absolute_error": "",
            "rms_error": "",
            "correctness": "",
            "execution_status": "FAIL",
            "return_code": "ERROR",
            "elapsed_seconds": f"{elapsed_seconds:.4f}",
            "program_output": str(error)
        }


def main():

    print("==========================================")
    print("L2 CUTLASS FP32 REPEATED BENCHMARK")
    print("==========================================")

    if not EXECUTABLE.exists():
        print(f"ERROR: Executable not found: {EXECUTABLE}")
        return 1

    workloads = load_workloads()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_executions = (
        len(workloads) * TRIALS_PER_WORKLOAD
    )

    completed = 0
    passed = 0
    failed = 0

    fieldnames = [
        "timestamp",
        "workload_id",
        "category",
        "M",
        "N",
        "K",
        "trial",
        "iterations",
        "average_gpu_time_ms",
        "gflops",
        "max_absolute_error",
        "rms_error",
        "correctness",
        "execution_status",
        "return_code",
        "elapsed_seconds",
        "program_output"
    ]

    print(f"Workloads: {len(workloads)}")
    print(f"Trials per workload: {TRIALS_PER_WORKLOAD}")
    print(f"Iterations per trial: {GPU_ITERATIONS}")
    print(f"Total executions: {total_executions}")
    print("Starting benchmark...\n")

    benchmark_start = time.perf_counter()

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        file.flush()

        for workload in workloads:

            for trial in range(1, TRIALS_PER_WORKLOAD + 1):

                row = run_benchmark(workload, trial)

                writer.writerow(row)

                # Preserve each completed measurement.
                file.flush()

                completed += 1

                if row["execution_status"] == "PASS":
                    passed += 1
                else:
                    failed += 1

                print(
                    f"[{completed}/{total_executions}] "
                    f"{workload['workload_id']} "
                    f"Trial {trial}/{TRIALS_PER_WORKLOAD}: "
                    f"{row['execution_status']}"
                )

    total_elapsed = (
        time.perf_counter() - benchmark_start
    )

    print("\n==========================================")
    print("L2 CUTLASS BENCHMARK SUMMARY")
    print("==========================================")

    print(f"Total executions: {completed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Elapsed time: {total_elapsed:.2f} seconds")

    print(f"\nResults saved to:")
    print(OUTPUT_FILE.relative_to(PROJECT_ROOT))

    if failed == 0 and completed == total_executions:
        print("\nAll L2 CUTLASS benchmark executions passed.")
        return 0

    print("\nWARNING: Some benchmark executions failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
