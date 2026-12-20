
import csv
import subprocess
import time
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

WORKLOAD_FILE = ROOT / "experiments" / "configs" / "workloads.csv"
EXECUTABLE = ROOT / "build" / "gemm_l1_cublas_fp32.exe"

OUTPUT_FILE = (
    ROOT / "experiments" / "raw_results"
    / "l1_cublas_fp32_repeated_trials.csv"
)

TRIALS = 5
ITERATIONS = 100

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


def load_workloads():
    workloads = []

    with open(WORKLOAD_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            workloads.append({
                "workload_id": row["workload_id"],
                "category": row["category"],
                "M": int(row["M"]),
                "N": int(row["N"]),
                "K": int(row["K"])
            })

    return workloads


def extract_value(pattern, output):
    match = re.search(pattern, output)

    if not match:
        raise ValueError(
            f"Could not find expected output field: {pattern}"
        )

    return float(match.group(1))


def run_benchmark(workload, trial):
    command = [
        str(EXECUTABLE),
        str(workload["M"]),
        str(workload["N"]),
        str(workload["K"]),
        str(ITERATIONS)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300
    )

    output = result.stdout + "\n" + result.stderr

    correctness_match = re.search(
        r"Correctness:\s*(PASS|FAIL)",
        output
    )

    if result.returncode != 0 or not correctness_match:
        raise RuntimeError(
            f"Benchmark failed for {workload['workload_id']}, "
            f"trial {trial}.\n{output}"
        )

    correctness = correctness_match.group(1)

    return {
        "workload_id": workload["workload_id"],
        "category": workload["category"],
        "M": workload["M"],
        "N": workload["N"],
        "K": workload["K"],
        "trial": trial,
        "iterations": ITERATIONS,
        "gpu_time_ms": extract_value(
            r"Average GPU time:\s*([0-9.eE+-]+)", output
        ),
        "gflops": extract_value(
            r"GFLOPS:\s*([0-9.eE+-]+)", output
        ),
        "max_absolute_error": extract_value(
            r"Max absolute error:\s*([0-9.eE+-]+)", output
        ),
        "rms_error": extract_value(
            r"RMS error:\s*([0-9.eE+-]+)", output
        ),
        "correctness": correctness
    }


def main():
    if not WORKLOAD_FILE.exists():
        raise FileNotFoundError(WORKLOAD_FILE)

    if not EXECUTABLE.exists():
        raise FileNotFoundError(EXECUTABLE)

    workloads = load_workloads()

    fieldnames = [
        "workload_id",
        "category",
        "M",
        "N",
        "K",
        "trial",
        "iterations",
        "gpu_time_ms",
        "gflops",
        "max_absolute_error",
        "rms_error",
        "correctness"
    ]

    total_runs = len(workloads) * TRIALS
    completed = 0
    passed = 0
    failed = 0

    start_time = time.time()

    # Write each completed measurement immediately so partial
    # benchmark results survive an interruption.
    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        file.flush()

        for workload_index, workload in enumerate(workloads, start=1):

            for trial in range(1, TRIALS + 1):

                try:
                    result = run_benchmark(workload, trial)
                    writer.writerow(result)
                    file.flush()

                    completed += 1

                    if result["correctness"] == "PASS":
                        passed += 1
                    else:
                        failed += 1

                except Exception as error:
                    failed += 1
                    completed += 1

                    print(
                        f"FAILED: {workload['workload_id']} "
                        f"trial {trial}: {error}"
                    )

                print(
                    f"Progress: {completed}/{total_runs} "
                    f"| Workload: {workload['workload_id']} "
                    f"| Trial: {trial}"
                )

    elapsed = time.time() - start_time

    print("\n======================================")
    print("L1 cuBLAS FP32 BENCHMARK SUMMARY")
    print("======================================")
    print(f"Workloads: {len(workloads)}")
    print(f"Total executions: {total_runs}")
    print(f"Completed executions: {completed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Output: {OUTPUT_FILE.relative_to(ROOT)}")

    if failed == 0 and completed == total_runs:
        print("\nAll L1 benchmark executions passed.")
    else:
        print("\nL1 benchmark completed with failures.")


if __name__ == "__main__":
    main()
