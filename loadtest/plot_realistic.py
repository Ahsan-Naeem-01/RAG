"""Graph for the realistic-user load test (real LLM, 10–15 s think time).

  python loadtest/plot_realistic.py [--tag think10-15]

Reads loadtest/results/real_<tag>_matrix.csv and writes real_<tag>_results.png.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="think10-15")
ap.add_argument("--cycle-s", type=float, default=14.0, help="think (avg 12.5 s) + response (~1.5 s), for the reference line")
args = ap.parse_args()

res = Path(__file__).parent / "results"
df = pd.read_csv(res / f"real_{args.tag}_matrix.csv").drop_duplicates("users", keep="last").sort_values("users")
for c in ("p50_ms", "p95_ms", "p99_ms"):
    df[c.replace("_ms", "_s")] = df[c] / 1000

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"p50": "#257de0", "p95": "#f47230", "p99": "#00b894"}  # categorical slots 1-3
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})

users = df["users"].tolist()
labels = [f"{u}\n{s}" for u, s in zip(df["users"], df["scenario"].str.capitalize())]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

# Latency percentiles
for key, color in SERIES.items():
    y = df[f"{key}_s"]
    ax1.plot(users, y, color=color, lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5,
             label=key.upper())
    ax1.annotate(f"{key.upper()} {y.iloc[-1]:.1f} s", (users[-1], y.iloc[-1]), xytext=(8, 0),
                 textcoords="offset points", va="center", fontsize=9, color=TEXT)
ax1.set_title("Response time by load", loc="left", fontsize=12, color=TEXT)
ax1.set_ylabel("seconds")
ax1.set_ylim(0, max(12, df["p99_s"].max() * 1.1))

# Throughput vs. what the users can generate
ax2.plot(users, df["rps"], color=SERIES["p50"], lw=2, marker="o", ms=7, markeredgecolor="white",
         markeredgewidth=1.5, label="measured")
ref = [u / args.cycle_s for u in users]
ax2.plot(users, ref, color=MUTED, lw=1.5, ls="--", label=f"users ÷ {args.cycle_s:.0f} s cycle")
for i, (u, r, n) in enumerate(zip(users, df["rps"], df["requests"])):  # right of each point, clear of the line
    ax2.annotate(f"{r:.2f}/s ({n} req)", (u, r), xytext=(10, -10 if i else 8), textcoords="offset points",
                 ha="left", va="center", fontsize=8.5, color=TEXT)
ax2.set_title("Throughput (req/s)", loc="left", fontsize=12, color=TEXT)
ax2.set_ylabel("requests per second")
ax2.set_ylim(0, max(ref) * 1.3)

for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_xticks(users, labels)
    ax.minorticks_off()
    ax.set_xlim(users[0] * 0.75, users[-1] * 2.2)
    ax.set_xlabel("concurrent users")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="upper left")

total, fails = int(df["requests"].sum()), int(df["failures"].sum())
fig.suptitle(f"Realistic-user load test: real LLM (gpt-6-luna), 2 replicas, 10–15 s think time, 60 s per level",
             x=0.01, ha="left", fontsize=13, color=TEXT)
fig.text(0.01, 0.005, f"{total} requests, {fails} errors. Baseline (1 user) has only {int(df['requests'].iloc[0])} "
         "requests, so its percentiles are not reliable. The rise at 100 users is OpenAI response time "
         "(LLM p95 4.1 s → 8.8 s); our services stayed below 20% CPU.", fontsize=8.5, color=MUTED)
plt.tight_layout(rect=(0, 0.04, 1, 0.95))
out = res / f"real_{args.tag}_results.png"
plt.savefig(out, dpi=130, facecolor="white")
print("saved", out)
