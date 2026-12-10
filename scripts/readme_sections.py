"""Regenerate the generated parts of README.md from the source data, so they never drift:

  python scripts/readme_sections.py

- dataset table          <- data/manifest.json
- evaluation questions   <- eval/questions_sample10.jsonl and eval/questions.jsonl (reference answers + sources)

Each block sits between <!-- name:start --> and <!-- name:end --> markers in README.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

LABELS = {"travel_domestic": "Domestic Air Travel", "home": "Home", "motor": "Motor (Private Car)",
          "personal_accident": "Personal Accident (\"Muhafiz\")", "travel_international": "International Air Travel"}
CATS = {"simple_factual": "Simple factual", "complex_conditional": "Complex / conditional",
        "cross_document": "Cross-document", "exclusions_limitations": "Exclusions / limitations",
        "unanswerable": "Unanswerable", "irrelevant": "Irrelevant"}


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ").strip()


def short_file(f: str) -> str:
    return f.replace("-Policy-Wording", "").replace("Policy-Wording-ScheduleEx.-Countries", "International").replace(".pdf", "")


def sources(q: dict) -> str:
    return "; ".join(f"{short_file(s['file'])} p.{','.join(map(str, s['pages']))}" for s in q.get("sources", [])) or "none"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def dataset_block() -> str:
    m = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    rows = ["| File | Policy | Pages | Scanned pages (OCR) | Characters | SHA-256 (first 12) |", "|---|---|---|---|---|---|"]
    for d in m["documents"]:
        rows.append(f"| `{d['file']}` | {LABELS.get(d['policy_type'], d['policy_type'])} | {d['pages']} | "
                    f"{d['ocr_pages']} | {d['chars']:,} | `{d['doc_id'][:12]}` |")
    docs = m["documents"]
    return (f"Source: {m['source']} · snapshot {m['snapshot_date']} · {len(docs)} PDFs, "
            f"{sum(d['pages'] for d in docs)} pages, {sum(d['chars'] for d in docs):,} characters of text "
            f"(character counts from the snapshot's extraction).\n\n" + "\n".join(rows))


def questions_block() -> str:
    s10, full = load("questions_sample10.jsonl"), load("questions.jsonl")
    out = ["### Sample queries used for the experiments (10)",
           "The assignment's 10 sample queries (section 4.1); 8 answerable, 1 unanswerable, 1 irrelevant.", "",
           "| ID | Category | Question | Reference answer | Sources |", "|---|---|---|---|---|"]
    out += [f"| {q['id']} | {CATS[q['category']]} | {cell(q['question'])} | {cell(q['reference'])} | {sources(q)} |" for q in s10]
    counts = {c: sum(q["category"] == c for q in full) for c in CATS}
    verified = sum(bool(q.get("verified")) for q in full)
    out += ["", f"### Full evaluation set ({len(full)} questions)",
            ", ".join(f"{CATS[c]} {n}" for c, n in counts.items()) +
            f". All {verified} checked against the PDF pages (verdicts and evidence in `eval/verification.json`).", "",
            "<details><summary>Show all questions with reference answers</summary>", "",
            "| ID | Category | Question | Reference answer | Sources |", "|---|---|---|---|---|"]
    out += [f"| {q['id']} | {CATS[q['category']]} | {cell(q['question'])} | {cell(q['reference'])} | {sources(q)} |" for q in full]
    out += ["", "</details>"]
    return "\n".join(out)


def main() -> None:
    text = README.read_text(encoding="utf-8")
    for name, block in (("dataset", dataset_block()), ("questions", questions_block())):
        pat = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"README.md has no <!-- {name}:start/end --> markers")
        text = pat.sub(lambda m: m.group(1) + block + "\n" + m.group(2), text)
    README.write_text(text, encoding="utf-8", newline="\n")
    print("README.md updated")


if __name__ == "__main__":
    main()
