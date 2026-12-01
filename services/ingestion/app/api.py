"""Ingestion API: accepts uploads / scan requests and enqueues jobs on Redis.
Work is done asynchronously by `worker.py` replicas, so the online pipeline is never blocked."""
from __future__ import annotations

import json
import os
import re
import time
import uuid

import redis
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from ragcommon.config import get_settings
from ragcommon.logging_setup import setup_logging
from ragcommon.metrics import INGEST_QUEUE, instrument_app

S = get_settings()
log = setup_logging("ingestion-api", S.log_level)
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/uploads")
RAW_DIR = os.getenv("RAW_DIR", "/data/raw")
QUEUE = "ingest:queue"
r = redis.Redis.from_url(S.redis_url)

app = FastAPI(title="Ingestion API", version="1.0")
instrument_app(app, "ingestion-api")


class ScanRequest(BaseModel):
    chunk_size: int | None = None
    overlap: float | None = None


def _enqueue(path: str, filename: str, chunk_size=None, overlap=None) -> str:
    job_id = uuid.uuid4().hex[:12]
    job = {"job_id": job_id, "path": path, "file": filename, "chunk_size": chunk_size, "overlap": overlap,
           "enqueued_at": time.time()}
    r.hset("ingest:jobs", job_id, json.dumps({**job, "status": "queued"}))
    r.rpush(QUEUE, json.dumps(job))
    INGEST_QUEUE.set(r.llen(QUEUE))
    log.info("job enqueued", extra={"job_id": job_id, "file_name": filename})
    return job_id


@app.post("/ingest/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(file.filename or "upload.pdf"))
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}_{safe}")
    with open(path, "wb") as fh:
        fh.write(data)
    return {"job_id": _enqueue(path, safe), "file": safe, "bytes": len(data)}


@app.post("/ingest/scan")
def scan(req: ScanRequest | None = None) -> dict:
    """Enqueue every PDF in the dataset directory (duplicates are skipped by workers)."""
    req = req or ScanRequest()
    jobs = []
    for name in sorted(os.listdir(RAW_DIR)):
        if name.lower().endswith(".pdf"):
            jobs.append(_enqueue(os.path.join(RAW_DIR, name), name, req.chunk_size, req.overlap))
    return {"enqueued": len(jobs), "job_ids": jobs}


@app.get("/ingest/jobs")
def jobs(limit: int = 50) -> dict:
    items = [json.loads(v) for v in r.hvals("ingest:jobs")]
    items.sort(key=lambda j: j.get("enqueued_at", 0), reverse=True)
    INGEST_QUEUE.set(r.llen(QUEUE))
    return {"queue_depth": r.llen(QUEUE), "jobs": items[:limit]}


@app.get("/ingest/jobs/{job_id}")
def job(job_id: str) -> dict:
    v = r.hget("ingest:jobs", job_id)
    if not v:
        raise HTTPException(404, "job not found")
    return json.loads(v)


@app.get("/health")
def health() -> dict:
    try:
        r.ping()
        return {"status": "ok"}
    except Exception:
        raise HTTPException(503, "redis unavailable")
