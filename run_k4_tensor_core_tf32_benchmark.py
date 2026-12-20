
import csv
import os
import re
import subprocess
import sys
from datetime import datetime

# ============================================================
# K4 TENSOR CORE TF32 - REPEATED BENCHMARK
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

WORKLOAD_FILE = os.path.join(
    PROJECT_DIR,
    "experiments",
    "configs",
    "workloads.csv"
)

EXECUTABLE = os.path.join(
    PROJECT_DIR,
    "build",
    "gemm_k4_tensor_core_tf32_padded.exe"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "experiments",
    "raw_results"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "k4_tensor_core_tf32_repeated_trials.csv"
)

TRIALS = 5
ITERATIONS = 100
ERROR_LIMIT = 0.01

# ============================================================
# LOAD WORKLOADS
# ============================================================

def load_workloads():

    with open(
        WORKLOAD_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("Workload CSV has no header.")

        reader.fieldnames = [
            name.strip().lstrip("\ufeff")
            for name in reader.fieldnames
        ]

        required = {
            "workload_id",
            "M",
            "N",
            "K",
            "category"
        }

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing)}. "
                f"Found: {reader.fieldnames}"
            )

        workloads = []

        for row in reader:

            cleaned = {
                key.strip(): value.strip()
                for key, value in row.items()
                if key is not None and value is not None
            }

            workload_id = cleaned["workload_id"]

            M = int(cleaned["M"])
            N = int(cleaned["N"])
            K = int(cleaned["K"])
            category = cleaned["category"]

            if not workload_id:
                raise ValueError("Empty workload ID found.")

            if M <= 0 or N <= 0 or K <= 0:
                raise ValueError(
                    f"Invalid dimensions in {workload_id}."
                )

            workloads.append({
                "id": workload_id,
                "M": M,
                "N": N,
                "K": K,
                "category": category
            })

        if not workloads:
            raise ValueError("No workloads found.")

        return workloads


# ============================================================
# PARSE CUDA EXECUTABLE OUTPUT
# ============================================================

def parse_output(output):

    patterns = {
        "gpu_time_ms": r"Average GPU time:\s*([0-9.eE+-]+)\s*ms",
        "gflops": r"GFLOPS:\s*([0-9.eE+-]+)",
        "max_error": r"Max absolute error:\s*([0-9.eE+-]+)",
        "rms_error": r"RMS error:\s*([0-9.eE+-]+)"
    }

    values = {}

    for key, pattern in patterns.items():

        match = re.search(pattern, output, re.IGNORECASE)

        if not match:
            raise ValueError(
                f"Could not parse {key} from executable output."
            )

        values[key] = float(match.group(1))

    if re.search(r"Correctness:\s*PASS", output, re.IGNORECASE):
        values["correctness"] = "PASS"
    elif re.search(r"Correctness:\s*FAIL", output, re.IGNORECASE):
        values["correctness"] = "FAIL"
    else:
        raise ValueError("Correctness status not found.")

    return values


# ============================================================
# SAVE RESULTS
# ============================================================

FIELDNAMES = [
    "workload_id",
    "category",
    "M",
    "N",
    "K",
    "trial",
    "iterations",
    "gpu_time_ms",
    "gflops",
    "max_error",
    "rms_error",
    "correctness",
    "status",
    "timestamp"
]


def save_record(record):

    file_exists = os.path.exists(OUTPUT_FILE)

    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        if not file_exists or os.path.getsize(OUTPUT_FILE) == 0:
            writer.writeheader()

        writer.writerow(record)


# ============================================================
# RUN ONE BENCHMARK
# ============================================================

def run_benchmark(workload, trial):

    command = [
        EXECUTABLE,
        str(workload["M"]),
        str(workload["N"]),
        str(workload["K"]),
        str(ITERATIONS)
    ]

    timestamp = datetime.now().isoformat(timespec="seconds")

    base_record = {
        "workload_id": workload["id"],
        "category": workload["category"],
        "M": workload["M"],
        "N": workload["N"],
        "K": workload["K"],
        "trial": trial,
        "iterations": ITERATIONS,
        "gpu_time_ms": "",
        "gflops": "",
        "max_error": "",
        "rms_error": "",
        "correctness": "",
        "status": "",
        "timestamp": timestamp
    }

    try:

        result = subprocess.run(
            command,
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=180,
            check=False
        )

        output = result.stdout + "\n" + result.stderr

        if result.returncode != 0:
            raise RuntimeError(
                f"Executable returned code {result.returncode}."
            )

        values = parse_output(output)

        base_record.update(values)

        if values["correctness"] != "PASS":
            base_record["status"] = "FAILED_CORRECTNESS"

        elif (
            values["max_error"] >= ERROR_LIMIT
            or values["max_error"] < 0
            or values["rms_error"] < 0
        ):
            base_record["status"] = "FAILED_ERROR_LIMIT"

        else:
            base_record["status"] = "PASS"

        save_record(base_record)

        return base_record["status"] == "PASS"

    except subprocess.TimeoutExpired:

        base_record["status"] = "TIMEOUT"
        save_record(base_record)

        return False

    except Exception as error:

        base_record["status"] = "ERROR"
        save_record(base_record)

        print(
            f"\nERROR: {workload['id']} trial {trial}: {error}"
        )

        return False


# ============================================================
# MAIN BENCHMARK EXECUTION
# ============================================================

def main():

    print("\n==========================================")
    print("K4 TENSOR CORE TF32 REPEATED BENCHMARK")
    print("==========================================")

    if not os.path.isfile(EXECUTABLE):
        print("\nERROR: K4 padded executable not found.")
        print(EXECUTABLE)
        sys.exit(1)

    if not os.path.isfile(WORKLOAD_FILE):
        print("\nERROR: Workload configuration not found.")
        print(WORKLOAD_FILE)
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        workloads = load_workloads()

    except Exception as error:
        print(f"\nERROR loading workloads: {error}")
        sys.exit(1)

    total_runs = len(workloads) * TRIALS
    completed = 0
    passed = 0
    failed = 0

    print(f"\nWorkloads: {len(workloads)}")
    print(f"Trials per workload: {TRIALS}")
    print(f"Iterations per trial: {ITERATIONS}")
    print(f"Total executions: {total_runs}")
    print("\nStarting benchmark...\n")

    # Start a fresh result file for this benchmark batch.
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )
        writer.writeheader()

    for workload in workloads:

        workload_passed = True

        for trial in range(1, TRIALS + 1):

            completed += 1

            success = run_benchmark(workload, trial)

            if success:
                passed += 1
            else:
                failed += 1
                workload_passed = False

            if not success:
                print(
                    f"FAILED: {workload['id']} "
                    f"(trial {trial}/{TRIALS}). "
                    "Stopping benchmark."
                )

                print(
                    f"Completed: {completed}/{total_runs}"
                )
                print(
                    f"Passed: {passed} | Failed: {failed}"
                )
                print(f"Results: {OUTPUT_FILE}")

                sys.exit(1)

        if workload_passed:
            print(
                f"{workload['id']}: PASS "
                f"({TRIALS}/{TRIALS} trials)"
            )

    print("\n==========================================")
    print("K4 BENCHMARK SUMMARY")
    print("==========================================")
    print(f"Total executions: {total_runs}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed == 0:
        print("\nAll K4 benchmark executions passed.")
    else:
        print("\nK4 benchmark completed with failures.")

    print(f"\nResults saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
