"""BM25 sparse vectors for hybrid retrieval (shared by ingestion and retrieval, pure Python, no model download).

Documents get BM25 term weights tf*(k1+1) / (tf + k1*(1 - b + b*len/avg_len)); queries get weight 1 per unique term.
Qdrant multiplies by IDF itself (sparse vector config `modifier=IDF`), so the dot product is the BM25 score.
Term ids are CRC32 hashes, so the vocabulary never has to be stored or shared.

Why: on the 44 answerable eval questions, dense-only bge-small ranked the answer chunk first in about 7 of 10
questions (MRR 0.80); BM25 fused with dense by reciprocal rank (RRF) reached 0.88 and raised a lexical proxy for
context recall@5 from 0.82 to 0.91. Policy wordings are full of exact terms ("flood", "passport", "deductible").
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

SPARSE_NAME = "bm25"
K1, B = 1.2, 0.75

_STOP = frozenset("""a an the of to and or in on for by with is are be as at from that this any its it their his her not
no such other than under per which who whom will shall may must if then also into each all only within without has
have been was were does do can what when where how there these those they them he she you your our we i""".split())
_WORD = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    """Light suffix stripping: flooding/flooded -> flood, cars -> car (not 'loss' or 'gas')."""
    for suf in ("ing", "ed", "es"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def terms(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in _STOP]


def _tid(term: str) -> int:
    return zlib.crc32(term.encode()) & 0x7FFFFFFF


def doc_vector(text: str, avg_len: float) -> tuple[list[int], list[float]]:
    tf = Counter(terms(text))
    n = sum(tf.values())
    norm = K1 * (1 - B + B * n / max(avg_len, 1.0))
    weights: dict[int, float] = {}
    for t, f in tf.items():  # crc32 collisions are rare; add rather than overwrite
        tid = _tid(t)
        weights[tid] = weights.get(tid, 0.0) + f * (K1 + 1) / (f + norm)
    return list(weights), list(weights.values())


def query_vector(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({_tid(t) for t in terms(text)})
    return ids, [1.0] * len(ids)


def avg_len_for(chunk_size: int) -> float:
    """Typical number of BM25 terms in a chunk of `chunk_size` model tokens (stop words removed; ~0.45 per token)."""
    return max(16.0, 0.45 * chunk_size)


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal-rank fusion of ranked id lists -> fused score per id."""
    out: dict[str, float] = {}
    for ranking in rankings:
        for pos, pid in enumerate(ranking):
            out[pid] = out.get(pid, 0.0) + 1.0 / (k + pos + 1)
    return out
