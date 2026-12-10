"""Query API: the online pipeline orchestrator.
question -> (Redis cache) -> retrieval -> abstention gate -> generation -> answer + source citations.
Applies controlled backpressure (bounded concurrency, fast 503 when saturated)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import time

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ragcommon.config import get_settings
from ragcommon.http import ServiceError, post_json
from ragcommon.logging_setup import request_id_var, setup_logging
from ragcommon.metrics import ABSTENTIONS, CACHE, POLICY_ROUTING, REQUEST_LATENCY, REQUESTS, instrument_app
from ragcommon.prompting import ABSTAIN_MESSAGE, context_with_source, should_abstain_on_retrieval
from ragcommon.routing import detect_policy_type

S = get_settings()
log = setup_logging("query-api", S.log_level)
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "32"))
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", "10"))
GEN_TIMEOUT_S = float(os.getenv("GENERATION_TIMEOUT_S", "60"))

app = FastAPI(title="Insurance RAG Query API", version="1.0",
              description="Ask questions about UBL Insurers policy wordings. Answers cite source documents.")
instrument_app(app, "query-api")
# no keep-alive so each call re-resolves Docker DNS and load-balances across replicas
client = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=0))
redis = aioredis.from_url(S.redis_url, socket_timeout=0.5, socket_connect_timeout=0.5) if S.cache_enabled else None
sem = asyncio.Semaphore(MAX_CONCURRENCY)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["Does motor insurance cover flood damage?"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    collection: str | None = Field(default=None, description="Override collection (experiments)")
    rerank: bool | None = None
    use_cache: bool = True
    include_contexts: bool = Field(default=False, description="Return retrieved excerpts with their source header, as the LLM saw them (used by evaluation)")
    policy_filter: bool | None = Field(default=None, description="Override POLICY_FILTER (experiments)")
    hybrid: bool | None = Field(default=None, description="Override HYBRID: dense + BM25 fusion (experiments)")


class Citation(BaseModel):
    ref: int
    file: str
    policy: str
    page_start: int
    page_end: int
    section: str
    score: float
    doc_id: str


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation]
    contexts: list[str] | None = None
    timings_ms: dict[str, float]
    usage: dict = {}
    cost_usd: float = 0.0
    cached: bool = False
    policy_filter: str | None = Field(default=None, description="Policy the search was restricted to, if any")
    replica: str


def _filter_enabled(req: QueryRequest) -> bool:
    return S.policy_filter if req.policy_filter is None else req.policy_filter


def _cache_key(req: QueryRequest) -> str:
    norm = " ".join(req.question.lower().split())
    cfg = (f"{req.collection or S.collection_name()}|{req.top_k or S.top_k}|"
           f"{S.rerank if req.rerank is None else req.rerank}|pf={_filter_enabled(req)}|hy={req.hybrid}")
    return "rag:q:" + hashlib.sha256(f"{cfg}|{norm}".encode()).hexdigest()


async def _cache_get(key: str) -> dict | None:
    if redis is None:
        return None
    try:
        raw = await redis.get(key)
        CACHE.labels("hit" if raw else "miss").inc()
        return json.loads(raw) if raw else None
    except Exception as exc:  # cache is optional: never fail a query because of it
        CACHE.labels("error").inc()
        log.warning("cache unavailable", extra={"error": str(exc)[:200]})
        return None


async def _cache_set(key: str, value: dict) -> None:
    if redis is None:
        return
    try:
        await redis.set(key, json.dumps(value), ex=S.cache_ttl_s)
    except Exception:
        CACHE.labels("error").inc()


async def _answer(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    rid = request_id_var.get()
    timings: dict[str, float] = {}

    key = _cache_key(req)
    if req.use_cache and not req.include_contexts:
        hit = await _cache_get(key)
        if hit:
            REQUESTS.labels("cache_hit").inc()
            hit.update(request_id=rid, cached=True, replica=socket.gethostname(),
                       timings_ms={"total_ms": round((time.perf_counter() - t0) * 1000, 1)})
            return QueryResponse(**hit)

    async def retrieve(policy_type: str | None) -> dict:
        return await post_json(client, f"{S.retrieval_url}/retrieve",
                               {"query": req.question, "top_k": req.top_k, "collection": req.collection,
                                "rerank": req.rerank, "policy_type": policy_type, "hybrid": req.hybrid},
                               service="retrieval", retries=S.http_retries, timeout=S.http_timeout_s)

    policy = detect_policy_type(req.question) if _filter_enabled(req) else None
    ret = await retrieve(policy)
    if policy and should_abstain_on_retrieval([c["score"] for c in ret["chunks"]], S.abstain_threshold)[0]:
        # nothing relevant inside the named policy: search everything rather than abstain on a routing guess
        log.info("policy filter dropped", extra={"policy_type": policy, "top_score": ret.get("top_score")})
        POLICY_ROUTING.labels("fallback").inc()
        policy = None
        ret = await retrieve(None)
    else:
        POLICY_ROUTING.labels(policy or "none").inc()
    timings.update(ret.get("timings_ms", {}))
    chunks = ret["chunks"]
    citations_all = [
        Citation(ref=i + 1, file=c["file"], policy=c["policy_label"], page_start=c["page_start"],
                 page_end=c["page_end"], section=c["section"], score=round(c["score"], 4), doc_id=c["doc_id"])
        for i, c in enumerate(chunks)
    ]
    # evaluation judges against the excerpts as the LLM saw them (policy/file/page/section header included)
    contexts = [context_with_source(c) for c in chunks] if req.include_contexts else None

    abstain, reason = should_abstain_on_retrieval([c["score"] for c in chunks], S.abstain_threshold)
    if abstain:
        ABSTENTIONS.labels(reason).inc()
        REQUESTS.labels("abstain").inc()
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        log.info("abstained before generation", extra={"reason": reason, "top_score": ret.get("top_score")})
        return QueryResponse(request_id=rid, answer=ABSTAIN_MESSAGE, abstained=True, abstain_reason=reason,
                             citations=[], contexts=contexts, timings_ms=timings, policy_filter=policy,
                             replica=socket.gethostname())

    gen = await post_json(client, f"{S.generation_url}/generate", {"question": req.question, "contexts": chunks},
                          service="generation", retries=1, timeout=GEN_TIMEOUT_S)  # generation retries internally
    timings["llm_ms"] = gen["latency_ms"]
    if gen["abstained"]:
        ABSTENTIONS.labels("llm").inc()
        REQUESTS.labels("abstain").inc()
        answer, citations, reason = ABSTAIN_MESSAGE, [], "llm_insufficient_context"
    else:
        REQUESTS.labels("ok").inc()
        answer, reason = gen["answer"], None
        cited = gen["cited"] or list(range(len(citations_all)))
        citations = [citations_all[i] for i in cited]
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    resp = QueryResponse(request_id=rid, answer=answer, abstained=reason is not None, abstain_reason=reason,
                         citations=citations, contexts=contexts, timings_ms=timings, usage=gen["usage"],
                         cost_usd=gen["cost_usd"], policy_filter=policy, replica=socket.gethostname())
    log.info("answered", extra={"abstained": resp.abstained, "doc_ids": sorted({c.doc_id[:12] for c in citations}),
                                "policy_filter": policy,
                                "total_ms": timings["total_ms"], "llm_ms": timings.get("llm_ms")})
    if req.use_cache:
        await _cache_set(key, resp.model_dump(exclude={"request_id", "timings_ms", "replica", "cached", "contexts"}))
    return resp


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    try:
        await asyncio.wait_for(sem.acquire(), timeout=QUEUE_TIMEOUT_S)
    except asyncio.TimeoutError:
        REQUESTS.labels("rejected").inc()
        log.warning("backpressure: rejecting request", extra={"max_concurrency": MAX_CONCURRENCY})
        return JSONResponse({"detail": "server busy, retry later"}, status_code=503, headers={"Retry-After": "2"})
    t0 = time.perf_counter()
    try:
        return await _answer(req)
    except ServiceError as exc:
        if 400 <= exc.status < 500 and exc.status != 429:
            # the request itself is wrong (e.g. unknown collection): say why, don't count it as an outage
            REQUESTS.labels("bad_request").inc()
            log.warning("bad request", extra={"failed_service": exc.service, "error": str(exc)[:300]})
            raise HTTPException(400, exc.detail or f"{exc.service} rejected the request")
        REQUESTS.labels("error").inc()
        log.error("query failed", extra={"failed_service": exc.service, "error": str(exc)[:300]})
        raise HTTPException(exc.status if exc.status in (429, 503) else 502,
                            f"{exc.service} unavailable; please retry later")
    except Exception:
        REQUESTS.labels("error").inc()
        log.exception("query failed unexpectedly")
        raise HTTPException(500, "internal error")
    finally:
        REQUEST_LATENCY.observe(time.perf_counter() - t0)
        sem.release()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "replica": socket.gethostname()}


@app.get("/ready")
async def ready() -> dict:
    """Deep check: downstream services reachable."""
    out = {}
    for name, url in (("retrieval", S.retrieval_url), ("generation", S.generation_url), ("embedding", S.embedding_url)):
        try:
            r = await client.get(f"{url}/health", timeout=2)
            out[name] = r.json().get("status", "ok") if r.status_code == 200 else f"http {r.status_code}"
        except Exception as exc:
            out[name] = f"down ({type(exc).__name__})"
    ok = all(v == "ok" for v in out.values())
    return JSONResponse({"ready": ok, "services": out}, status_code=200 if ok else 503)
