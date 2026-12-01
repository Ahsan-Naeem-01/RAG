"""Pre-extract (OCR where needed) all PDFs in data/raw into data/extracted/<sha256>.json
and write data/manifest.json. The ingestion service reuses this cache, so OCR runs once.

Usage: python scripts/extract_text.py [raw_dir] [out_dir]
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from ragcommon.ids import sha256_bytes  # noqa: E402
from ragcommon.parsing import extract_pages_cached, policy_type_from_name  # noqa: E402

raw_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/extracted"

manifest = {"source": "https://ublinsurers.com/media/policy-wordings", "snapshot_date": str(dt.date.today()), "documents": []}
for name in sorted(os.listdir(raw_dir)):
    if not name.lower().endswith(".pdf"):
        continue
    data = open(os.path.join(raw_dir, name), "rb").read()
    doc_id = sha256_bytes(data)
    t = time.time()
    pages = extract_pages_cached(data, doc_id, out_dir)
    chars = sum(len(p.text) for p in pages)
    print(f"{name}: {len(pages)} pages, {sum(p.ocr for p in pages)} OCR, {chars} chars, {time.time()-t:.1f}s", flush=True)
    manifest["documents"].append(
        {"file": name, "doc_id": doc_id, "policy_type": policy_type_from_name(name), "pages": len(pages),
         "ocr_pages": sum(p.ocr for p in pages), "bytes": len(data), "chars": chars}
    )
with open(os.path.join(os.path.dirname(raw_dir.rstrip("/\\")), "manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=2)
print("done")
