"""Plot experiment results: quality metrics + latency per config.  python eval/plot_results.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

res = Path(__file__).parent / "results"
df = pd.read_csv(res / "summary_latest.csv")
metrics = [m for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness",
                       "abstention_accuracy") if m in df]

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
df.set_index("config")[metrics].plot.bar(ax=axes[0], rot=30, ylim=(0, 1))
axes[0].set_title("RAG quality by configuration")
axes[0].legend(fontsize=8, loc="lower right")
df.set_index("config")[["avg_latency_s", "p95_latency_s"]].plot.bar(ax=axes[1], rot=30)
axes[1].set_title("Latency (s)")
plt.tight_layout()
plt.savefig(res / "experiments.png", dpi=130)
print("saved", res / "experiments.png")
