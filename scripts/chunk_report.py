"""Sanity-check chunking on the real dataset: chunk counts / token stats per config.

python scripts/chunk_report.py [--show N]
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from ragcommon.chunking import chunk_pages, get_token_counter  # noqa: E402
from ragcommon.parsing import Page, cache_filename  # noqa: E402

show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
manifest = json.load(open("data/manifest.json"))
count = get_token_counter()
print(f"{'config':<12}{'doc':<48}{'chunks':>7}{'avg_tok':>9}{'max_tok':>9}")
for size in (256, 512, 1024):
    for ov in (0.0, 0.1, 0.2):
        total = 0
        for d in manifest["documents"]:
            pages = [Page(**p) for p in json.load(open(f"data/extracted/{cache_filename(d['doc_id'])}", encoding="utf-8"))["pages"]]
            ch = chunk_pages(pages, size, ov, count)
            total += len(ch)
            if ov == 0.1:
                toks = [c.n_tokens for c in ch]
                print(f"c{size}_o{int(ov*100):<6}{d['file'][:46]:<48}{len(ch):>7}{statistics.mean(toks):>9.0f}{max(toks):>9}")
                for c in ch[:show]:
                    print(f"   --- chunk {c.chunk_idx} p{c.page_start}-{c.page_end} [{c.section}]\n   {c.text[:300]!r}")
        print(f"c{size}_o{int(ov*100)}: total chunks = {total}")
