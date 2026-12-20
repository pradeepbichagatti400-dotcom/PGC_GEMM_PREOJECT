
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path("experiments/raw_results")
GRAPH_DIR = Path("experiments/graphs")

COMPARISON_FILE = BASE / "k1_k2_k3_k4_consolidated_comparison.csv"
PAIRED_FILE = BASE / "k3_fp32_vs_k4_tf32_paired_30_trials_statistical_summary.csv"

VERSIONS = ["K1", "K2", "K3", "K4"]
WORKLOADS = [f"W{i:02d}" for i in range(1, 17)]

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open("r", newline="") as file:
        return list(csv.DictReader(file))


def save_graph(filename):
    path = GRAPH_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def grouped_graph(data, field, title, ylabel, filename, log_scale=False):
    x = np.arange(len(data))
    width = 0.19

    plt.figure(figsize=(15, 7))

    for index, version in enumerate(VERSIONS):
        values = [float(row[f"{version}_{field}"]) for row in data]
        positions = x + (index - 1.5) * width
        plt.bar(positions, values, width, label=version)

    plt.title(title, fontsize=15)
    plt.xlabel("Workload")
    plt.ylabel(ylabel)
    plt.xticks(x, WORKLOADS, rotation=45)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    if log_scale:
        plt.yscale("log")

    save_graph(filename)


def main():
    data = read_csv(COMPARISON_FILE)

    if len(data) != 16:
        raise ValueError(f"Expected 16 comparison rows, found {len(data)}")

    workload_ids = [row["workload_id"] for row in data]

    if workload_ids != WORKLOADS:
        raise ValueError("Unexpected workload order in consolidated CSV.")

    # 1. Mean execution time
    grouped_graph(
        data,
        "time_ms",
        "K1-K4 Mean GPU Execution Time",
        "Mean execution time (ms, log scale)",
        "01_k1_k2_k3_k4_execution_time.png",
        log_scale=True,
    )

    # 2. Mean throughput
    grouped_graph(
        data,
        "gflops",
        "K1-K4 Mean GEMM Throughput",
        "Mean throughput (GFLOPS)",
        "02_k1_k2_k3_k4_gflops.png",
    )

    # 3. Speedup relative to K1
    plt.figure(figsize=(15, 7))

    for version in ["K2", "K3", "K4"]:
        values = [
            float(row[f"{version}_speedup_vs_K1"])
            for row in data
        ]
        plt.plot(WORKLOADS, values, marker="o", label=version)

    plt.axhline(1.0, linestyle="--", alpha=0.7)
    plt.title("Performance Speedup Relative to K1 FP32")
    plt.xlabel("Workload")
    plt.ylabel("Speedup (higher is better)")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.legend()
    save_graph("03_speedup_relative_to_k1.png")

    # 4. Stage-to-stage speedup
    stage_fields = [
        ("K2 vs K1", "K2_speedup_vs_K1"),
        ("K3 vs K2", "K3_speedup_vs_K2"),
        ("K4 vs K3", "K4_speedup_vs_K3"),
    ]

    x = np.arange(len(data))
    width = 0.24

    plt.figure(figsize=(15, 7))

    for index, (label, field) in enumerate(stage_fields):
        values = [float(row[field]) for row in data]
        positions = x + (index - 1) * width
        plt.bar(positions, values, width, label=label)

    plt.axhline(1.0, linestyle="--", alpha=0.7)
    plt.title("Stage-to-Stage GEMM Performance Speedup")
    plt.xlabel("Workload")
    plt.ylabel("Speedup")
    plt.xticks(x, WORKLOADS, rotation=45)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    save_graph("04_stage_to_stage_speedup.png")

    # 5. Maximum absolute numerical error
    grouped_graph(
        data,
        "max_error",
        "Maximum Absolute Numerical Error",
        "Worst maximum absolute error (log scale)",
        "05_maximum_absolute_error.png",
        log_scale=True,
    )

    # 6. RMS numerical error
    grouped_graph(
        data,
        "rms_error",
        "Root Mean Square Numerical Error",
        "Worst RMS error (log scale)",
        "06_rms_numerical_error.png",
        log_scale=True,
    )

    # 7. Timing stability
    grouped_graph(
        data,
        "cv_percent",
        "Benchmark Timing Variability",
        "Timing coefficient of variation (%)",
        "07_benchmark_timing_stability.png",
    )

    # 8. Paired K3 FP32 vs K4 TF32 results
    paired = read_csv(PAIRED_FILE)

    if len(paired) != 4:
        raise ValueError(f"Expected 4 paired workloads, found {len(paired)}")

    labels = [row["workload_id"] for row in paired]
    medians = [float(row["median_paired_speedup"]) for row in paired]
    lower = [float(row["speedup_CI95_lower"]) for row in paired]
    upper = [float(row["speedup_CI95_upper"]) for row in paired]

    lower_error = [m - lo for m, lo in zip(medians, lower)]
    upper_error = [hi - m for m, hi in zip(medians, upper)]

    x = np.arange(len(labels))

    plt.figure(figsize=(11, 7))

    plt.errorbar(
        x,
        medians,
        yerr=[lower_error, upper_error],
        fmt="o",
        capsize=7,
        markersize=8,
    )

    plt.axhline(1.0, linestyle="--", alpha=0.7)
    plt.xticks(x, labels)
    plt.xlabel("Workload")
    plt.ylabel("K3 time / K4 time (speedup)")
    plt.title("Paired K3 FP32 vs K4 TF32 Speedup with 95% Bootstrap CI")
    plt.grid(axis="y", alpha=0.3)

    for index, row in enumerate(paired):
        significance = row["significant_at_0_05"]
        label = "Significant" if significance == "YES" else "Not significant"
        plt.annotate(
            label,
            (x[index], medians[index]),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    save_graph("08_paired_k3_fp32_vs_k4_tf32_speedup_ci.png")

    print("\n======================================")
    print("RESEARCH GRAPH GENERATION COMPLETED")
    print("======================================")
    print("Graphs generated: 8")
    print(f"Output directory: {GRAPH_DIR}")


if __name__ == "__main__":
    main()
