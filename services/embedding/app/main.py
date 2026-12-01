"""Embedding service: stateless, horizontally scalable. Same model for passages (ingestion) and queries."""
from __future__ import annotations

import os
import socket
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastembed import TextEmbedding
from pydantic import BaseModel, Field

from ragcommon.config import get_settings
from ragcommon.logging_setup import setup_logging
from ragcommon.metrics import EMBED_TEXTS, StageTimer, instrument_app

S = get_settings()
log = setup_logging("embedding", S.log_level)
MAX_BATCH = int(os.getenv("EMBED_MAX_BATCH", "128"))
THREADS = int(os.getenv("EMBED_THREADS", "2"))

model = TextEmbedding(S.embed_model, cache_dir=os.getenv("MODEL_CACHE", "/models"), threads=THREADS)
DIM = len(next(iter(model.embed(["warmup"]))))
log.info("model loaded", extra={"model": S.embed_model, "dim": DIM})

app = FastAPI(title="Embedding Service", version="1.0")
instrument_app(app, "embedding")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    kind: Literal["query", "passage"] = "passage"


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    model: str
    dim: int
    replica: str


def _embed(texts: list[str], kind: str) -> list[list[float]]:
    gen = model.query_embed(texts) if kind == "query" else model.passage_embed(texts)
    return [v.tolist() for v in gen]


@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest) -> EmbedResponse:
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"batch too large (max {MAX_BATCH})")
    with StageTimer("embed_" + req.kind):
        vectors = await run_in_threadpool(_embed, req.texts, req.kind)
    EMBED_TEXTS.labels(req.kind).inc(len(req.texts))
    return EmbedResponse(vectors=vectors, model=S.embed_model, dim=DIM, replica=socket.gethostname())


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": S.embed_model, "dim": DIM, "replica": socket.gethostname()}
