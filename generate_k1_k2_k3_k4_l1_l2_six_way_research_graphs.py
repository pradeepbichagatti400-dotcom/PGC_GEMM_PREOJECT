
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "experiments" / "raw_results"
GRAPH_DIR = ROOT / "experiments" / "graphs" / "six_way"

SIX_WAY_FILE = (
    RESULTS_DIR / "k1_k2_k3_k4_l1_l2_six_way_comparison.csv"
)

AGGREGATE_FILE = (
    RESULTS_DIR / "k1_k2_k3_k4_l1_l2_aggregate_performance_summary.csv"
)

CATEGORY_FILE = (
    RESULTS_DIR / "k1_k2_k3_k4_l1_l2_category_performance_summary.csv"
)

VERSIONS = ["K1", "K2", "K3", "K4", "L1", "L2"]

VERSION_LABELS = {
    "K1": "K1 Naive FP32",
    "K2": "K2 Tiled FP32",
    "K3": "K3 Optimized FP32",
    "K4": "K4 TF32 WMMA",
    "L1": "L1 cuBLAS FP32",
    "L2": "L2 CUTLASS FP32"
}

GRAPH_DPI = 300


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


def number(row, column):
    value = float(row[column])

    if not math.isfinite(value):
        raise ValueError(f"Invalid value in column {column}")

    return value


def load_data():
    rows = read_csv(SIX_WAY_FILE)
    aggregate_rows = read_csv(AGGREGATE_FILE)
    category_rows = read_csv(CATEGORY_FILE)

    if len(rows) != 16:
        raise ValueError(
            f"Expected 16 workloads, found {len(rows)}"
        )

    if len(aggregate_rows) != 6:
        raise ValueError("Expected six aggregate implementation rows.")

    for row in rows:
        for version in VERSIONS:
            if row[f"{version}_correctness"].upper() != "PASS":
                raise ValueError(
                    f"Correctness failure: {row['workload_id']} {version}"
                )

    return rows, aggregate_rows, category_rows


# --------------------------------------------------
# COMMON GRAPH UTILITIES
# --------------------------------------------------

def save_graph(filename):
    plt.tight_layout()
    plt.savefig(
        GRAPH_DIR / filename,
        dpi=GRAPH_DPI,
        bbox_inches="tight"
    )
    plt.close()


def version_labels():
    return [VERSION_LABELS[v] for v in VERSIONS]


# --------------------------------------------------
# GRAPH 1: EXECUTION TIME
# --------------------------------------------------

def graph_execution_time(rows):
    workloads = [row["workload_id"] for row in rows]

    x = np.arange(len(workloads))
    width = 0.13

    plt.figure(figsize=(16, 7))

    for index, version in enumerate(VERSIONS):
        values = [
            number(row, f"{version}_time_ms")
            for row in rows
        ]

        offset = (index - 2.5) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.xticks(x, workloads)
    plt.xlabel("Workload")
    plt.ylabel("Average GPU Execution Time (ms)")
    plt.title("Six-Way GEMM Execution Time Comparison")
    plt.yscale("log")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("01_six_way_execution_time.png")


# --------------------------------------------------
# GRAPH 2: GFLOPS
# --------------------------------------------------

def graph_gflops(rows):
    workloads = [row["workload_id"] for row in rows]

    x = np.arange(len(workloads))
    width = 0.13

    plt.figure(figsize=(16, 7))

    for index, version in enumerate(VERSIONS):
        values = [
            number(row, f"{version}_gflops")
            for row in rows
        ]

        offset = (index - 2.5) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.xticks(x, workloads)
    plt.xlabel("Workload")
    plt.ylabel("Performance (GFLOPS)")
    plt.title("Six-Way GEMM Throughput Comparison")
    plt.yscale("log")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("02_six_way_gflops.png")


# --------------------------------------------------
# GRAPH 3: SPEEDUP RELATIVE TO K1
# --------------------------------------------------

def graph_speedup(rows):
    workloads = [row["workload_id"] for row in rows]

    x = np.arange(len(workloads))
    width = 0.15

    plt.figure(figsize=(16, 7))

    for index, version in enumerate(VERSIONS):
        values = [
            number(row, "K1_time_ms")
            / number(row, f"{version}_time_ms")
            for row in rows
        ]

        offset = (index - 2.5) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2,
        label="K1 Baseline"
    )

    plt.xticks(x, workloads)
    plt.xlabel("Workload")
    plt.ylabel("Speedup Relative to K1")
    plt.title("Six-Way GEMM Speedup Comparison")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("03_six_way_speedup_vs_k1.png")


# --------------------------------------------------
# GRAPH 4: GEOMETRIC MEAN SPEEDUP
# --------------------------------------------------

def graph_aggregate_speedup(aggregate_rows):
    versions = [row["implementation"] for row in aggregate_rows]

    values = [
        number(row, "geometric_mean_speedup_vs_K1")
        for row in aggregate_rows
    ]

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        [VERSION_LABELS[v] for v in versions],
        values
    )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2,
        label="K1 Baseline"
    )

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}x",
            ha="center",
            va="bottom"
        )

    plt.ylabel("Geometric Mean Speedup")
    plt.title("Overall Six-Way GEMM Aggregate Performance")
    plt.xticks(rotation=15)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_graph("04_six_way_geometric_mean_speedup.png")


# --------------------------------------------------
# GRAPH 5: FASTEST WORKLOAD COUNTS
# --------------------------------------------------

def graph_winner_counts(aggregate_rows):
    versions = [row["implementation"] for row in aggregate_rows]

    values = [
        int(row["fastest_workload_count"])
        for row in aggregate_rows
    ]

    plt.figure(figsize=(11, 6))

    bars = plt.bar(
        [VERSION_LABELS[v] for v in versions],
        values
    )

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom"
        )

    plt.xlabel("Implementation")
    plt.ylabel("Number of Fastest Workloads")
    plt.title("Fastest Observed Implementation per Workload")
    plt.ylim(0, max(values) + 2)
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_graph("05_six_way_fastest_workload_counts.png")


# --------------------------------------------------
# GRAPH 6: CATEGORY-WISE SPEEDUP
# --------------------------------------------------

def graph_category_speedup(category_rows):
    categories = sorted(
        set(row["category"] for row in category_rows)
    )

    implementations = [
        version for version in VERSIONS if version != "K1"
    ]

    x = np.arange(len(categories))
    width = 0.16

    lookup = {
        (row["category"], row["implementation"]):
            number(row, "geometric_mean_speedup_vs_K1")
        for row in category_rows
    }

    plt.figure(figsize=(15, 7))

    for index, version in enumerate(implementations):
        values = [
            lookup[(category, version)]
            for category in categories
        ]

        offset = (index - 2) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2,
        label="K1 Baseline"
    )

    plt.xticks(x, categories, rotation=20, ha="right")
    plt.xlabel("Transformer Workload Category")
    plt.ylabel("Geometric Mean Speedup Relative to K1")
    plt.title("Category-Wise Six-Way GEMM Performance")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("06_six_way_category_speedup.png")


# --------------------------------------------------
# GRAPH 7: MAXIMUM ABSOLUTE ERROR
# --------------------------------------------------

def graph_max_error(rows):
    workloads = [row["workload_id"] for row in rows]

    x = np.arange(len(workloads))
    width = 0.13

    plt.figure(figsize=(16, 7))

    for index, version in enumerate(VERSIONS):
        values = [
            number(row, f"{version}_max_error")
            for row in rows
        ]

        offset = (index - 2.5) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.xticks(x, workloads)
    plt.xlabel("Workload")
    plt.ylabel("Maximum Absolute Error")
    plt.title("Six-Way GEMM Maximum Absolute Numerical Error")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("07_six_way_maximum_absolute_error.png")


# --------------------------------------------------
# GRAPH 8: RMS ERROR
# --------------------------------------------------

def graph_rms_error(rows):
    workloads = [row["workload_id"] for row in rows]

    x = np.arange(len(workloads))
    width = 0.13

    plt.figure(figsize=(16, 7))

    for index, version in enumerate(VERSIONS):
        values = [
            number(row, f"{version}_rms_error")
            for row in rows
        ]

        offset = (index - 2.5) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.xticks(x, workloads)
    plt.xlabel("Workload")
    plt.ylabel("RMS Numerical Error")
    plt.title("Six-Way GEMM RMS Numerical Error")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("08_six_way_rms_error.png")


# --------------------------------------------------
# GRAPH 9: TIMING STABILITY
# --------------------------------------------------

def graph_timing_stability(rows):
    workloads = [row["workload_id"] for row in rows]

    x = np.arange(len(workloads))
    width = 0.13

    plt.figure(figsize=(16, 7))

    for index, version in enumerate(VERSIONS):
        values = [
            number(row, f"{version}_cv_percent")
            for row in rows
        ]

        offset = (index - 2.5) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=VERSION_LABELS[version]
        )

    plt.xticks(x, workloads)
    plt.xlabel("Workload")
    plt.ylabel("Timing Coefficient of Variation (%)")
    plt.title("Six-Way GEMM Benchmark Timing Stability")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)

    save_graph("09_six_way_timing_stability_cv.png")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    rows, aggregate_rows, category_rows = load_data()

    graph_execution_time(rows)
    graph_gflops(rows)
    graph_speedup(rows)
    graph_aggregate_speedup(aggregate_rows)
    graph_winner_counts(aggregate_rows)
    graph_category_speedup(category_rows)
    graph_max_error(rows)
    graph_rms_error(rows)
    graph_timing_stability(rows)

    generated = sorted(GRAPH_DIR.glob("*.png"))

    if len(generated) != 9:
        raise RuntimeError(
            f"Expected 9 graphs, generated {len(generated)}."
        )

    print("SIX-WAY RESEARCH GRAPH GENERATION")
    print("--------------------------------")
    print(f"Workloads analyzed: {len(rows)}")
    print(f"Implementations analyzed: {len(VERSIONS)}")
    print(f"Graphs generated: {len(generated)}")
    print("Graph resolution: 300 DPI")
    print()
    print(f"Output directory: {GRAPH_DIR}")
    print("Graph generation completed successfully.")


if __name__ == "__main__":
    main()
