"""Write human-readable text of each extracted document to data/text/<file>.txt (page markers included).
Useful for writing/verifying evaluation reference answers."""
import json
import os

m = json.load(open("data/manifest.json", encoding="utf-8"))
os.makedirs("data/text", exist_ok=True)
for d in m["documents"]:
    pages = json.load(open(f"data/extracted/{d['doc_id']}.json", encoding="utf-8"))["pages"]
    with open(f"data/text/{d['file'][:-4]}.txt", "w", encoding="utf-8") as fh:
        for p in pages:
            fh.write(f"\n\n===== PAGE {p['page']} {'(OCR)' if p['ocr'] else ''} =====\n{p['text']}")
    print("wrote", d["file"])
