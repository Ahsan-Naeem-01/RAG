"""Prometheus metrics + FastAPI middleware (request id, latency, errors) shared by all services."""
from __future__ import annotations

import logging
import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .logging_setup import new_request_id, request_id_var

LAT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 60)

HTTP_REQUESTS = Counter("rag_http_requests_total", "HTTP requests", ["service", "path", "method", "status"])
HTTP_LATENCY = Histogram("rag_http_request_duration_seconds", "HTTP latency", ["service", "path"], buckets=LAT_BUCKETS)
IN_FLIGHT = Gauge("rag_http_in_flight", "In-flight requests", ["service"])

# pipeline metrics (used by query/retrieval/generation/embedding)
REQUESTS = Counter("rag_requests_total", "RAG queries", ["status"])  # ok|abstain|error|cache_hit
REQUEST_LATENCY = Histogram("rag_request_latency_seconds", "End-to-end query latency", buckets=LAT_BUCKETS)
STAGE_LATENCY = Histogram("rag_stage_latency_seconds", "Per-stage latency", ["stage"], buckets=LAT_BUCKETS)
STAGE_ERRORS = Counter("rag_stage_errors_total", "Per-stage errors", ["stage", "kind"])
RETRIEVED_CHUNKS = Histogram("rag_retrieved_chunks", "Chunks returned", buckets=(0, 1, 2, 3, 5, 8, 10, 20))
TOP_SCORE = Histogram("rag_retrieval_top_score", "Top similarity score", buckets=[i / 20 for i in range(21)])
ABSTENTIONS = Counter("rag_abstentions_total", "Abstentions", ["reason"])
# policy routing: <policy_type> = filter applied | none = no single policy named | fallback = filter dropped
POLICY_ROUTING = Counter("rag_policy_routing_total", "Policy filter decisions", ["decision"])
CACHE = Counter("rag_cache_total", "Cache lookups", ["result"])  # hit|miss|error
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens", ["type", "model"])  # prompt|completion
LLM_COST = Counter("rag_llm_cost_usd_total", "Estimated LLM cost (USD)", ["model"])
LLM_CALLS = Counter("rag_llm_calls_total", "LLM API calls", ["model", "status"])  # ok|retry|error
EMBED_TEXTS = Counter("rag_embedded_texts_total", "Texts embedded", ["kind"])

# ingestion
INGEST_DOCS = Counter("ingest_documents_total", "Documents processed", ["status"])  # indexed|duplicate|failed
INGEST_CHUNKS = Counter("ingest_chunks_total", "Chunks indexed")
INGEST_FAILURES = Counter("ingest_failures_total", "Ingestion failures", ["reason"])
INGEST_DURATION = Histogram("ingest_document_seconds", "Per-document ingestion time", buckets=(1, 2, 5, 10, 30, 60, 120, 300, 600))
INGEST_QUEUE = Gauge("ingest_queue_depth", "Pending ingestion jobs")


def instrument_app(app, service: str) -> None:
    """Attach request-id + metrics middleware and /metrics endpoint to a FastAPI app."""
    from fastapi import Request, Response

    log = logging.getLogger(service)

    @app.middleware("http")
    async def _mw(request: Request, call_next):
        path = request.url.path
        if path in ("/metrics", "/health"):
            return await call_next(request)
        rid = request.headers.get("x-request-id") or new_request_id()
        token = request_id_var.set(rid)
        IN_FLIGHT.labels(service).inc()
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = rid
            return response
        except Exception:
            log.exception("unhandled error", extra={"path": path})
            raise
        finally:
            dur = time.perf_counter() - start
            IN_FLIGHT.labels(service).dec()
            HTTP_REQUESTS.labels(service, path, request.method, str(status)).inc()
            HTTP_LATENCY.labels(service, path).observe(dur)
            log.info("request", extra={"path": path, "method": request.method, "status": status,
                                       "latency_ms": round(dur * 1000, 1)})
            request_id_var.reset(token)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class StageTimer:
    """with StageTimer("retrieve") as t: ... ; t.seconds"""

    def __init__(self, stage: str):
        self.stage = stage
        self.seconds = 0.0

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.seconds = time.perf_counter() - self._t
        STAGE_LATENCY.labels(self.stage).observe(self.seconds)
        if exc_type is not None:
            STAGE_ERRORS.labels(self.stage, exc_type.__name__).inc()
        return False
