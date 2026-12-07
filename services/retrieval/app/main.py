"""Retrieval service: query -> embedding service -> Qdrant (failover across nodes) -> optional rerank."""
from __future__ import annotations

import os
import socket

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from ragcommon.chunking import POLICY_LABELS
from ragcommon.config import get_settings
from ragcommon.http import ServiceError, post_json
from ragcommon.logging_setup import setup_logging
from ragcommon.metrics import RETRIEVED_CHUNKS, TOP_SCORE, StageTimer, instrument_app
from ragcommon.qdrant_store import QdrantPool

S = get_settings()
log = setup_logging("retrieval", S.log_level)
app = FastAPI(title="Retrieval Service", version="1.0")
instrument_app(app, "retrieval")

pool = QdrantPool(S.qdrant_urls, timeout=int(os.getenv("QDRANT_TIMEOUT_S", "10")))
# no keep-alive: every call re-resolves Docker DNS -> requests spread across all embedding replicas,
# and a dead replica is dropped from DNS (failover) instead of pinning a stale connection.
client = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=0))

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _reranker = TextCrossEncoder(S.rerank_model, cache_dir=os.getenv("MODEL_CACHE", "/models"))
    return _reranker


if S.rerank:  # warm up at start when enabled by default
    get_reranker()


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    collection: str | None = None
    rerank: bool | None = None
    policy_type: str | None = None


class RetrievedChunk(BaseModel):
    id: str
    score: float
    rerank_score: float | None = None
    text: str
    doc_id: str
    file: str
    policy_type: str
    policy_label: str
    page_start: int
    page_end: int
    section: str
    chunk_idx: int


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]
    collection: str
    top_score: float
    timings_ms: dict[str, float]
    replica: str


def _search(collection: str, vector: list[float], limit: int, policy_type: str | None):
    from qdrant_client import models

    flt = None
    if policy_type:
        flt = models.Filter(must=[models.FieldCondition(key="policy_type", match=models.MatchValue(value=policy_type))])
    return pool.call("query_points", collection_name=collection, query=vector, limit=limit,
                     with_payload=True, query_filter=flt).points


_known_collections: set[str] = set()


async def _check_collection(name: str) -> None:
    """404 for a collection that doesn't exist. Refreshes the cached list on a miss, so new
    collections are picked up; if Qdrant can't be listed, let the search itself report the outage."""
    if name in _known_collections:
        return
    try:
        res = await run_in_threadpool(pool.call, "get_collections")
    except Exception:
        return
    _known_collections.clear()
    _known_collections.update(c.name for c in res.collections)
    if name not in _known_collections:
        log.warning("unknown collection", extra={"collection": name})
        raise HTTPException(404, f"unknown collection '{name}'; available: {', '.join(sorted(_known_collections))}")


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    collection = req.collection or S.collection_name()
    await _check_collection(collection)
    top_k = req.top_k or S.top_k
    do_rerank = S.rerank if req.rerank is None else req.rerank
    timings: dict[str, float] = {}

    try:
        with StageTimer("embed") as t:
            emb = await post_json(client, f"{S.embedding_url}/embed", {"texts": [req.query], "kind": "query"},
                                  service="embedding", retries=S.http_retries, timeout=10)
        timings["embed_ms"] = round(t.seconds * 1000, 1)
    except ServiceError as exc:
        log.error("embedding failed", extra={"error": str(exc)})
        raise HTTPException(exc.status, str(exc))

    fetch = top_k * 4 if do_rerank else top_k
    try:
        with StageTimer("retrieve") as t:
            points = await run_in_threadpool(_search, collection, emb["vectors"][0], fetch, req.policy_type)
        timings["retrieve_ms"] = round(t.seconds * 1000, 1)
    except Exception as exc:
        log.error("qdrant search failed", extra={"error": str(exc)[:300], "collection": collection})
        raise HTTPException(503, f"vector store unavailable: {str(exc)[:200]}")

    chunks = []
    for p in points:
        pl = p.payload or {}
        chunks.append(RetrievedChunk(
            id=str(p.id), score=float(p.score), text=pl.get("text", ""), doc_id=pl.get("doc_id", ""),
            file=pl.get("file", ""), policy_type=pl.get("policy_type", ""),
            policy_label=POLICY_LABELS.get(pl.get("policy_type", ""), pl.get("policy_type", "")),
            page_start=int(pl.get("page_start", 0)), page_end=int(pl.get("page_end", 0)),
            section=pl.get("section", ""), chunk_idx=int(pl.get("chunk_idx", 0)),
        ))

    if do_rerank and chunks:
        with StageTimer("rerank") as t:
            scores = await run_in_threadpool(lambda: list(get_reranker().rerank(req.query, [c.text for c in chunks])))
        for c, s in zip(chunks, scores):
            c.rerank_score = float(s)
        chunks.sort(key=lambda c: c.rerank_score, reverse=True)
        timings["rerank_ms"] = round(t.seconds * 1000, 1)
    chunks = chunks[:top_k]

    top = max((c.score for c in chunks), default=0.0)
    RETRIEVED_CHUNKS.observe(len(chunks))
    TOP_SCORE.observe(top)
    log.info("retrieved", extra={"collection": collection, "n": len(chunks), "top_score": round(top, 4),
                                 "doc_ids": sorted({c.doc_id[:12] for c in chunks}), **timings})
    return RetrieveResponse(chunks=chunks, collection=collection, top_score=top, timings_ms=timings,
                            replica=socket.gethostname())


@app.get("/collections")
async def collections() -> dict:
    res = await run_in_threadpool(pool.call, "get_collections")
    out = {}
    for c in res.collections:
        info = await run_in_threadpool(pool.call, "get_collection", c.name)
        out[c.name] = {"points": info.points_count, "status": str(info.status)}
    return out


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "replica": socket.gethostname(), "qdrant_nodes": list(S.qdrant_urls)}
