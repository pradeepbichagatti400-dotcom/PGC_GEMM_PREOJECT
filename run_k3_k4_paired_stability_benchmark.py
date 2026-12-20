
import csv
import math
import os
import re
import subprocess
import sys
from datetime import datetime

# ============================================================
# K3 FP32 vs K4 TF32 - PAIRED STABILITY BENCHMARK
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

K3_EXECUTABLE = os.path.join(
    PROJECT_DIR,
    "build",
    "gemm_k3_vectorized_b_load_fp32.exe"
)

K4_EXECUTABLE = os.path.join(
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
    "k3_fp32_vs_k4_tf32_paired_30_trials.csv"
)

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

TRIALS = 30
ITERATIONS = 100
TIMEOUT_SECONDS = 180

WORKLOADS = [
    {"id": "W01", "M": 128, "N": 128, "K": 128},
    {"id": "W02", "M": 256, "N": 256, "K": 256},
    {"id": "W05", "M": 128, "N": 128, "K": 64},
    {"id": "W06", "M": 512, "N": 512, "K": 64},
]

FIELDNAMES = [
    "workload_id",
    "M",
    "N",
    "K",
    "pair",
    "execution_order",
    "iterations",
    "K3_gpu_time_ms",
    "K4_gpu_time_ms",
    "K3_gflops",
    "K4_gflops",
    "K3_max_error",
    "K4_max_error",
    "K3_rms_error",
    "K4_rms_error",
    "paired_speedup_K4_vs_K3",
    "K3_correctness",
    "K4_correctness",
    "status",
    "timestamp"
]

# ============================================================
# PARSE EXECUTABLE OUTPUT
# ============================================================

def parse_output(output):

    patterns = {
        "gpu_time_ms": (
            r"Average GPU time:\s*([0-9.eE+-]+)\s*ms"
        ),
        "gflops": (
            r"GFLOPS:\s*([0-9.eE+-]+)"
        ),
        "max_error": (
            r"Max absolute error:\s*([0-9.eE+-]+)"
        ),
        "rms_error": (
            r"RMS error:\s*([0-9.eE+-]+)"
        )
    }

    values = {}

    for key, pattern in patterns.items():

        match = re.search(
            pattern,
            output,
            re.IGNORECASE
        )

        if not match:
            raise ValueError(
                f"Could not parse {key} from executable output."
            )

        values[key] = float(match.group(1))

        if not math.isfinite(values[key]):
            raise ValueError(
                f"Non-finite measurement: {key}"
            )

    if values["gpu_time_ms"] <= 0:
        raise ValueError("Invalid GPU execution time.")

    if values["gflops"] <= 0:
        raise ValueError("Invalid GFLOPS value.")

    if values["max_error"] < 0 or values["rms_error"] < 0:
        raise ValueError("Invalid numerical error.")

    if re.search(
        r"Correctness:\s*PASS",
        output,
        re.IGNORECASE
    ):
        values["correctness"] = "PASS"

    elif re.search(
        r"Correctness:\s*FAIL",
        output,
        re.IGNORECASE
    ):
        values["correctness"] = "FAIL"

    else:
        raise ValueError("Correctness status not found.")

    return values


# ============================================================
# EXECUTE ONE IMPLEMENTATION
# ============================================================

def execute_kernel(executable, workload):

    command = [
        executable,
        str(workload["M"]),
        str(workload["N"]),
        str(workload["K"]),
        str(ITERATIONS)
    ]

    result = subprocess.run(
        command,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False
    )

    output = result.stdout + "\n" + result.stderr

    if result.returncode != 0:
        raise RuntimeError(
            f"Executable failed with return code "
            f"{result.returncode}."
        )

    values = parse_output(output)

    if values["correctness"] != "PASS":
        raise RuntimeError("Numerical correctness check failed.")

    return values


# ============================================================
# SAVE ONE PAIRED RESULT
# ============================================================

def save_record(record):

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

        writer.writerow(record)


# ============================================================
# WARM-UP
# ============================================================

def warm_up(workload):

    print(f"Warm-up: {workload['id']}")

    execute_kernel(K3_EXECUTABLE, workload)
    execute_kernel(K4_EXECUTABLE, workload)


# ============================================================
# RUN PAIRED TRIALS
# ============================================================

def run_paired_trials(workload):

    print(
        f"\nStarting {workload['id']}: "
        f"{workload['M']}x{workload['N']}x{workload['K']}"
    )

    warm_up(workload)

    for pair in range(1, TRIALS + 1):

        # Alternate order to reduce systematic order bias.
        if pair % 2 == 1:
            execution_order = "K3_THEN_K4"
            first_kernel = "K3"
        else:
            execution_order = "K4_THEN_K3"
            first_kernel = "K4"

        if first_kernel == "K3":

            k3_result = execute_kernel(
                K3_EXECUTABLE,
                workload
            )

            k4_result = execute_kernel(
                K4_EXECUTABLE,
                workload
            )

        else:

            k4_result = execute_kernel(
                K4_EXECUTABLE,
                workload
            )

            k3_result = execute_kernel(
                K3_EXECUTABLE,
                workload
            )

        speedup = (
            k3_result["gpu_time_ms"]
            / k4_result["gpu_time_ms"]
        )

        record = {
            "workload_id": workload["id"],
            "M": workload["M"],
            "N": workload["N"],
            "K": workload["K"],
            "pair": pair,
            "execution_order": execution_order,
            "iterations": ITERATIONS,

            "K3_gpu_time_ms": k3_result["gpu_time_ms"],
            "K4_gpu_time_ms": k4_result["gpu_time_ms"],

            "K3_gflops": k3_result["gflops"],
            "K4_gflops": k4_result["gflops"],

            "K3_max_error": k3_result["max_error"],
            "K4_max_error": k4_result["max_error"],

            "K3_rms_error": k3_result["rms_error"],
            "K4_rms_error": k4_result["rms_error"],

            "paired_speedup_K4_vs_K3": speedup,

            "K3_correctness": k3_result["correctness"],
            "K4_correctness": k4_result["correctness"],

            "status": "PASS",
            "timestamp": datetime.now().isoformat(
                timespec="seconds"
            )
        }

        save_record(record)

    print(f"{workload['id']}: PASS ({TRIALS}/{TRIALS} pairs)")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==========================================")
    print("K3 FP32 vs K4 TF32 PAIRED BENCHMARK")
    print("==========================================")

    if not os.path.isfile(K3_EXECUTABLE):
        print("\nERROR: K3 executable not found.")
        print(K3_EXECUTABLE)
        sys.exit(1)

    if not os.path.isfile(K4_EXECUTABLE):
        print("\nERROR: K4 executable not found.")
        print(K4_EXECUTABLE)
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_pairs = len(WORKLOADS) * TRIALS

    print(f"\nWorkloads: {len(WORKLOADS)}")
    print(f"Pairs per workload: {TRIALS}")
    print(f"Iterations per execution: {ITERATIONS}")
    print(f"Total paired measurements: {total_pairs}")
    print(f"Measured executions: {total_pairs * 2}")
    print("\nExecution order: Alternating K3/K4 and K4/K3")
    print("Starting experiment...\n")

    # Start a fresh paired benchmark file.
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

    completed_workloads = 0

    try:

        for workload in WORKLOADS:

            run_paired_trials(workload)
            completed_workloads += 1

    except subprocess.TimeoutExpired:

        print("\nERROR: Benchmark execution timed out.")
        print("Partial results have been preserved.")
        print(OUTPUT_FILE)
        sys.exit(1)

    except Exception as error:

        print(f"\nERROR: {error}")
        print("Partial results have been preserved.")
        print(OUTPUT_FILE)
        sys.exit(1)

    print("\n==========================================")
    print("PAIRED BENCHMARK SUMMARY")
    print("==========================================")

    print(f"Workloads completed: {completed_workloads}/4")
    print(f"Paired measurements: {total_pairs}")
    print(f"Measured executions: {total_pairs * 2}")
    print("\nAll paired benchmark runs passed.")

    print("\nResults saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
