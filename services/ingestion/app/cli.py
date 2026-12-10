"""Synchronous ingestion CLI (used for experiments: build one collection per chunking config).

docker compose --profile tools run --rm ingestion-cli --chunk-size 256 --overlap 0.1
docker compose --profile tools run --rm ingestion-cli --force     # re-index the default collection in place
"""
from __future__ import annotations

import argparse
import json
import os

import redis

from ragcommon.config import get_settings
from ragcommon.logging_setup import setup_logging

from .pipeline import Ingestor
from .worker import seed_ocr_cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.getenv("RAW_DIR", "/data/raw"))
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--overlap", type=float, default=None)
    ap.add_argument("--force", action="store_true", help="re-index documents that are already up to date")
    args = ap.parse_args()

    S = get_settings()
    setup_logging("ingestion-cli", S.log_level)
    seed_ocr_cache()
    try:
        reg = redis.Redis.from_url(S.redis_url)
        reg.ping()
    except Exception:
        reg = None
    ing = Ingestor(S, registry=reg)
    results = []
    for name in sorted(os.listdir(args.dir)):
        if name.lower().endswith(".pdf"):
            with open(os.path.join(args.dir, name), "rb") as fh:
                results.append(ing.ingest_bytes(fh.read(), name, args.chunk_size, args.overlap,
                                               force=args.force).__dict__)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
