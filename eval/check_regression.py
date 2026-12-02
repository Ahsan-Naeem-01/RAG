"""Fail CI if evaluation quality regresses below thresholds (eval/thresholds.json)."""
import csv
import json
import sys
from pathlib import Path

summary = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/results/summary_latest.csv")
thresholds = json.loads((Path(__file__).parent / "thresholds.json").read_text())
row = next(r for r in csv.DictReader(summary.open()) if r["config"] == "baseline")
failed = []
for metric, minimum in thresholds.items():
    val = row.get(metric)
    if val in (None, ""):
        continue
    status = "OK" if float(val) >= minimum else "REGRESSION"
    print(f"{metric:<24} {float(val):.3f}  (min {minimum})  {status}")
    if status != "OK":
        failed.append(metric)
sys.exit(1 if failed else 0)
