"""Ask every eval question through the gateway with the real LLM and save the answers.

  python eval/run_answers.py                  # all questions
  python eval/run_answers.py --ids SF01,UA03  # a subset

Sequential; --tpm paces it under a provider's tokens-per-minute limit. Writes
eval/results/answers_<timestamp>.jsonl and prints an abstention/citation summary.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
API = os.getenv("RAG_API_URL", "http://localhost:8081")


def ask(client: httpx.Client, q: str, retries: int = 5) -> tuple[int, dict]:
    for attempt in range(retries):
        r = client.post(f"{API}/query", json={"question": q, "use_cache": False})
        if r.status_code in (429, 502, 503) and attempt < retries - 1:
            wait = 20 * (attempt + 1)
            print(f"    HTTP {r.status_code}, waiting {wait}s", flush=True)
            time.sleep(wait)
            continue
        return r.status_code, r.json()
    return r.status_code, r.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--tpm", type=int, default=0, help="tokens/minute to pace against (0 = none; ~7000 for Groq free tier)")
    args = ap.parse_args()
    qs = [json.loads(line) for line in open(HERE / "questions.jsonl", encoding="utf-8")]
    if args.ids:
        keep = set(args.ids.split(","))
        qs = [q for q in qs if q["id"] in keep]

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"answers_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    client = httpx.Client(timeout=120)
    rows = []
    with open(out, "w", encoding="utf-8") as fh:
        for n, q in enumerate(qs, 1):
            t0 = time.time()
            status, r = ask(client, q["question"])
            usage = r.get("usage") or {}
            row = {
                "id": q["id"], "category": q["category"], "answerable": q["answerable"], "http": status,
                "abstained": r.get("abstained"), "abstain_reason": r.get("abstain_reason"),
                "answer": r.get("answer") or r.get("detail"),
                "cited_files": sorted({c["file"] for c in r.get("citations") or []}),
                "expected_files": sorted({s["file"] for s in q.get("sources", [])}),
                "citations": [{"ref": c["ref"], "file": c["file"], "page": c["page_start"]} for c in r.get("citations") or []],
                "usage": usage, "cost_usd": r.get("cost_usd"), "timings_ms": r.get("timings_ms"),
            }
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{n:>2}/{len(qs)} {q['id']:<5} http={status} abstained={row['abstained']} "
                  f"reason={row['abstain_reason']} tokens={sum(usage.values()) if usage else 0}", flush=True)
            tokens = sum(usage.values()) if usage else 0
            pause = tokens / args.tpm * 60 - (time.time() - t0) if args.tpm else 0
            if pause > 0:
                time.sleep(pause)

    print(f"\nsaved {out}")
    summarize(rows)


def summarize(rows: list[dict]) -> None:
    by_cat: dict[str, Counter] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], Counter())
        c["n"] += 1
        c["abstained"] += bool(r["abstained"])
        c["errors"] += r["http"] != 200
        if r["answerable"] and not r["abstained"] and r["expected_files"]:
            c["right_doc_cited"] += bool(set(r["cited_files"]) & set(r["expected_files"]))
    print(f"{'category':<24} n  abstained  errors  right-doc-cited")
    for cat, c in by_cat.items():
        print(f"{cat:<24} {c['n']:<2} {c['abstained']:<10} {c['errors']:<7} {c['right_doc_cited']}")
    cost = sum(r["cost_usd"] or 0 for r in rows)
    print(f"total cost ${cost:.4f}")


if __name__ == "__main__":
    main()
