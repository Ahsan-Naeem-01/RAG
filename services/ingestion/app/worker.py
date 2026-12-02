"""Ingestion worker: BLPOP jobs from Redis and run the pipeline. Scale with `--scale ingestion-worker=N`.
Exposes Prometheus metrics on :9100 and a tiny health file for the Docker healthcheck."""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import time

import redis
from prometheus_client import start_http_server

from ragcommon.config import get_settings
from ragcommon.logging_setup import request_id_var, setup_logging
from ragcommon.metrics import INGEST_FAILURES, INGEST_QUEUE

from .pipeline import OCR_CACHE_DIR, Ingestor

S = get_settings()
log = setup_logging("ingestion-worker", S.log_level)
QUEUE = "ingest:queue"
_running = True


def _stop(*_):
    global _running
    _running = False
    log.info("shutdown requested; finishing current job")


def seed_ocr_cache() -> None:
    """Copy pre-extracted OCR text baked into the image into the shared cache volume."""
    src = os.getenv("PREEXTRACTED_DIR", "/data/extracted")
    if os.path.isdir(src):
        os.makedirs(OCR_CACHE_DIR, exist_ok=True)
        for name in os.listdir(src):
            dst = os.path.join(OCR_CACHE_DIR, name)
            if not os.path.exists(dst):
                shutil.copy(os.path.join(src, name), dst)


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    INGEST_FAILURES.labels("invalid_document")  # export at 0 so increase() sees the first failure
    start_http_server(int(os.getenv("METRICS_PORT", "9100")))
    seed_ocr_cache()
    r = redis.Redis.from_url(S.redis_url)
    ing = Ingestor(S, registry=r)
    worker = socket.gethostname()
    log.info("worker started", extra={"worker": worker})
    while _running:
        try:
            item = r.blpop(QUEUE, timeout=2)
            open("/tmp/healthy", "w").close()
        except redis.RedisError as exc:
            log.error("redis unavailable", extra={"error": str(exc)[:200]})
            time.sleep(2)
            continue
        INGEST_QUEUE.set(r.llen(QUEUE))
        if not item:
            continue
        job = json.loads(item[1])
        request_id_var.set(job["job_id"])
        r.hset("ingest:jobs", job["job_id"], json.dumps({**job, "status": "running", "worker": worker}))
        try:
            with open(job["path"], "rb") as fh:
                data = fh.read()
        except OSError as exc:
            data = b""
            log.error("cannot read job file", extra={"error": str(exc)})
        res = ing.ingest_bytes(data, job["file"], job.get("chunk_size"), job.get("overlap"))
        r.hset("ingest:jobs", job["job_id"], json.dumps({**job, **res.__dict__, "worker": worker,
                                                         "finished_at": time.time()}))
        if res.status == "failed":
            r.rpush("ingest:failed", json.dumps({**job, "error": res.error}))


if __name__ == "__main__":
    main()
