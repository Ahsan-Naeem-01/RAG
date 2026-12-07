"""Comparative scaling graphs from loadtest/results/<mode>_matrix.csv.  python loadtest/plot.py --mode mock"""
import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="mock")
mode = ap.parse_args().mode
res = Path(__file__).parent / "results"
df = pd.read_csv(res / f"{mode}_matrix.csv").drop_duplicates(["replicas", "users"], keep="last")
# run_matrix stores the mean per container; the four scaled services run `replicas` containers each
SCALED = {"query-api", "retrieval", "embedding", "generation"}


def total(row, col):
    return sum(v * (row["replicas"] if k in SCALED else 1) for k, v in ast.literal_eval(row[col]).items())


df["cpu_total"] = df.apply(lambda r: total(r, "cpu_by_service"), axis=1)
df["mem_total_gib"] = df.apply(lambda r: total(r, "mem_mib_by_service"), axis=1) / 1024

fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for (col, title, ax) in [("rps", "Throughput (req/s)", axes[0, 0]), ("avg_ms", "Average latency (ms)", axes[0, 1]),
                         ("p95_ms", "P95 latency (ms)", axes[0, 2]), ("error_rate", "Error rate", axes[1, 0]),
                         ("cpu_total", "Total CPU, all containers (100% = one core)", axes[1, 1]),
                         ("mem_total_gib", "Total memory (GiB)", axes[1, 2])]:
    for rep, g in df.groupby("replicas"):
        g = g.sort_values("users")
        ax.plot(g["users"], g[col], marker="o", label=f"{rep} replica(s)")
    ax.set_title(title)
    ax.set_xlabel("concurrent users")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 25, 50, 100], ["1", "10", "25", "50", "100"])
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle(f"Horizontal scaling — {'simulated LLM (infrastructure)' if mode == 'mock' else 'real LLM end-to-end'}")
plt.tight_layout()
plt.savefig(res / f"{mode}_scaling.png", dpi=130)

# per-service CPU at peak load, per replica count (bottleneck view)
peak = df[df["users"] == df["users"].max()]
cpu = pd.DataFrame({r: ast.literal_eval(s) for r, s in zip(peak["replicas"], peak["cpu_by_service"])}).fillna(0)
cpu.columns = [f"{c} replica(s)" for c in cpu.columns]
cpu.plot.bar(figsize=(12, 5), rot=30,
             title=f"CPU% per container by service at {df['users'].max()} users (100% = one core; bottleneck analysis)")
plt.tight_layout()
plt.savefig(res / f"{mode}_cpu_by_service.png", dpi=130)
print("saved graphs to", res)
