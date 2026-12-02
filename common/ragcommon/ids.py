"""Deterministic IDs used for duplicate prevention and idempotent upserts."""
from __future__ import annotations

import hashlib
import uuid

_NS = uuid.UUID("6f1c3a52-2c1b-4c7e-9a4e-6d0b6b1f0a11")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def point_id(doc_id: str, chunk_idx: int) -> str:
    """Same document + same chunk index -> same point id (re-ingest overwrites, never duplicates)."""
    return str(uuid.uuid5(_NS, f"{doc_id}:{chunk_idx}"))


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()
