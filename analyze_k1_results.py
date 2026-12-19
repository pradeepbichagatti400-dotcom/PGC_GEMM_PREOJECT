import re
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "experiments" / "raw_results" / "k1_repeated_trials.txt"
OUTPUT = ROOT / "experiments" / "raw_results" / "k1_statistical_summary.csv"

text = INPUT.read_text(encoding="utf-8")

pattern = re.compile(
    r"M\s*=\s*(\d+),\s*N\s*=\s*(\d+),\s*K\s*=\s*(\d+).*?"
    r"Average GPU time:\s*([\d.]+)\s*ms.*?"
    r"GFLOPS:\s*([\d.]+).*?"
    r"Max absolute error:\s*([\d.]+).*?"
    r"RMS error:\s*([\d.]+).*?"
    r"Correctness:\s*(PASS|FAIL)",
    re.S
)

records = pattern.findall(text)

if len(records) != 80:
    raise SystemExit(
        f"ERROR: Expected 80 measurements, found {len(records)}. "
        "No summary file was written."
    )

groups = {}

for m, n, k, time_ms, gflops, max_error, rms_error, correctness in records:
    key = (int(m), int(n), int(k))
    groups.setdefault(key, []).append({
        "time": float(time_ms),
        "gflops": float(gflops),
        "max_error": float(max_error),
        "rms_error": float(rms_error),
        "correctness": correctness
    })

if len(groups) != 16 or any(len(v) != 5 for v in groups.values()):
    raise SystemExit("ERROR: Expected 16 workloads with exactly 5 trials each.")

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "M", "N", "K", "Trials",
        "Mean_Time_ms", "Median_Time_ms", "StdDev_Time_ms", "CV_Time_Percent",
        "Mean_GFLOPS", "Median_GFLOPS",
        "Max_Absolute_Error", "RMS_Error",
        "Correctness"
    ])

    for (m, n, k), trials in groups.items():
        times = [x["time"] for x in trials]
        gflops = [x["gflops"] for x in trials]

        mean_time = statistics.mean(times)
        std_time = statistics.stdev(times)
        cv = (std_time / mean_time) * 100 if mean_time else 0

        writer.writerow([
            m, n, k, len(trials),
            f"{mean_time:.8f}",
            f"{statistics.median(times):.8f}",
            f"{std_time:.8f}",
            f"{cv:.4f}",
            f"{statistics.mean(gflops):.4f}",
            f"{statistics.median(gflops):.4f}",
            f"{max(x['max_error'] for x in trials):.8f}",
            f"{max(x['rms_error'] for x in trials):.8f}",
            "PASS" if all(x["correctness"] == "PASS" for x in trials) else "FAIL"
        ])

print("K1 statistical analysis completed.")
print(f"Measurements analyzed: {len(records)}")
print(f"Workloads analyzed: {len(groups)}")
print(f"Trials per workload: 5")
print(f"Output: {OUTPUT}")