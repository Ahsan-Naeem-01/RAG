"""Reliability / fault-tolerance tests (assignment section 9). Run from the host with the stack up:

  python faults/run_faults.py                 # all scenarios
  python faults/run_faults.py --only qdrant,llm

Writes faults/results/faults_<timestamp>.json and a markdown summary.
Scenarios that need the simulated LLM switch the generation service to mock mode and restore it afterwards.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
API = os.getenv("RAG_API_URL", "http://localhost:8081")
RES = ROOT / "faults" / "results"
Q = "Does motor insurance cover damage caused by flooding?"


def sh(*cmd: str, env: dict | None = None, check: bool = False) -> str:
    p = subprocess.run(list(cmd), cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if check and p.returncode:
        raise RuntimeError(p.stderr)
    return p.stdout.strip()


def containers(service: str) -> list[str]:
    return sh("docker", "compose", "ps", "-q", service).split()


def query(q: str = Q, **kw) -> tuple[int, dict]:
    try:
        r = httpx.post(f"{API}/query", json={"question": q, "use_cache": False, **kw}, timeout=120)
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else {})
    except httpx.HTTPError as exc:
        return 0, {"error": str(exc)}


class Traffic(threading.Thread):
    """Background query stream; records (t, status) to compute availability during a fault.

    `questions` rotate; `self.detail` keeps (t, status, latency_s, abstained, cited files) per request."""

    def __init__(self, rate_s: float = 0.2, questions: list[str] | None = None):
        super().__init__(daemon=True)
        self.rate, self.log, self.detail, self._stop = rate_s, [], [], threading.Event()
        self.questions = questions or [Q]

    def run(self):
        i = 0
        while not self._stop.is_set():
            t = time.time()
            q = self.questions[i % len(self.questions)]
            status, body = query(q)
            self.log.append((t, status))
            self.detail.append((t, status, time.time() - t, body.get("abstained"), q,
                                sorted({c["file"] for c in body.get("citations") or []})))
            i += 1
            time.sleep(self.rate)

    def stop(self) -> dict:
        self._stop.set()
        self.join(timeout=150)
        ok = sum(1 for _, s in self.log if s == 200)
        return {"requests": len(self.log), "ok": ok, "availability": round(ok / max(1, len(self.log)), 3),
                "statuses": {str(s): sum(1 for _, x in self.log if x == s) for s in {x for _, x in self.log}}}


def set_mock(on: bool, **admin) -> None:
    env = {"LLM_PROVIDER": "mock"} if on else {}  # real provider: let compose read it from .env
    sh("docker", "compose", "up", "-d", "--wait", "generation", env=env)
    if admin:
        sh("docker", "compose", "exec", "-T", "mock-llm", "curl", "-s", "-X", "POST", "localhost:8000/admin",
           "-H", "content-type: application/json", "-d", json.dumps(admin))


# ------------------------------------------------------------------ scenarios
def embedding_replica_fails() -> dict:
    set_mock(True, failure_rate=0.0, latency_ms=300)  # isolate infra behaviour, no API quota used
    sh("docker", "compose", "up", "-d", "--wait", "--scale", "embedding=2", "embedding")
    ids = containers("embedding")
    tr = Traffic()
    tr.start()
    time.sleep(10)
    sh("docker", "kill", ids[0])
    time.sleep(30)
    res = tr.stop()
    sh("docker", "compose", "up", "-d", "--scale", "embedding=2", "embedding")
    set_mock(False)
    res["expected"] = "requests routed to the surviving replica (availability ~1.0)"
    res["passed"] = res["availability"] >= 0.95
    return res


def qdrant_node_fails() -> dict:
    set_mock(True, failure_rate=0.0, latency_ms=300)
    tr = Traffic()
    tr.start()
    time.sleep(10)
    sh("docker", "compose", "stop", "qdrant-3")
    time.sleep(30)
    res = tr.stop()
    sh("docker", "compose", "start", "qdrant-3")
    set_mock(False)
    res["expected"] = "retrieval continues (replication_factor=2 keeps every shard on >=1 live node)"
    res["passed"] = res["availability"] >= 0.9
    return res


# question -> the file its answer must cite (both documents are re-indexed during the test)
INGEST_QS = {Q: "Motor-Insurance-Policy-Wording.pdf",
             "What is the limit for loss of passport under the international travel policy?":
                 "Policy-Wording-ScheduleEx.-Countries.pdf"}


def _window(detail: list, t0: float, t1: float, expected: dict) -> dict:
    rows = [d for d in detail if t0 <= d[0] < t1]
    lat = sorted(d[2] for d in rows if d[1] == 200)
    ok = [d for d in rows if d[1] == 200]
    return {"requests": len(rows), "ok": len(ok), "availability": round(len(ok) / max(1, len(rows)), 3),
            "abstained": sum(1 for d in ok if d[3]),
            "wrong_or_missing_source": sum(1 for d in ok if not d[3] and expected[d[4]] not in d[5]),
            "p50_s": round(lat[len(lat) // 2], 3) if lat else None,
            "p95_s": round(lat[int(0.95 * (len(lat) - 1))], 3) if lat else None}


def ingestion_under_traffic() -> dict:
    """Section 5.1: online availability during ingestion. Queries run before, during and after a forced re-index
    of all five documents in the live collection (the documents being queried are among those rewritten)."""
    set_mock(True, failure_rate=0.0, latency_ms=300)  # infra behaviour only, no API quota used
    tr = Traffic(rate_s=0.2, questions=list(INGEST_QS))
    tr.start()
    time.sleep(20)
    t_start = time.time()
    out = sh("docker", "compose", "--profile", "tools", "run", "--rm", "ingestion-cli", "--force")
    t_end = time.time()
    time.sleep(20)
    tr.stop()
    set_mock(False)
    jobs = []  # one JSON log line per document ("msg": "ingest result"); the CLI's own JSON dump follows them
    for line in out.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("msg") == "ingest result":
            jobs.append(rec)
    statuses = [j.get("status") for j in jobs]
    first = min((d[0] for d in tr.detail), default=t_start)
    windows = {"before": _window(tr.detail, first, t_start, INGEST_QS),
               "during": _window(tr.detail, t_start, t_end, INGEST_QS),
               "after": _window(tr.detail, t_end, time.time() + 1, INGEST_QS)}
    during = windows["during"]
    return {"ingestion_s": round(t_end - t_start, 1), "documents": len(jobs), "ingest_statuses": statuses,
            "chunks": sum(j.get("chunks", 0) for j in jobs), "windows": windows,
            "availability": during["availability"],
            "expected": "queries keep succeeding with the right source while all documents are re-indexed",
            "passed": len(jobs) == 5 and all(s == "reindexed" for s in statuses) and during["requests"] > 0
                      and during["availability"] >= 0.99 and during["abstained"] == 0
                      and during["wrong_or_missing_source"] == 0}


def llm_unavailable() -> dict:
    set_mock(True, failure_rate=1.0, latency_ms=50)
    t0 = time.time()
    status, body = query()
    elapsed = time.time() - t0
    logs = sh("docker", "compose", "logs", "--since", "2m", "generation")
    retries = logs.count("LLM retry")
    set_mock(True, failure_rate=0.0, latency_ms=800)
    set_mock(False)
    return {"status": status, "detail": body.get("detail"), "elapsed_s": round(elapsed, 2), "retry_log_lines": retries,
            "expected": "bounded retries (LLM_MAX_RETRIES) then graceful 503 with message, no hang",
            "passed": status in (502, 503) and elapsed < 60}


def invalid_document() -> dict:
    fake = RES / "invalid.pdf"
    fake.write_bytes(b"this is definitely not a pdf")
    corrupt = RES / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\n%garbage\x00\x01\x02 truncated")
    out = {}
    for f in (fake, corrupt):
        r = httpx.post(f"{API}/ingest/upload", files={"file": (f.name, f.read_bytes(), "application/pdf")}, timeout=30)
        job = r.json()["job_id"]
        out[f.name] = _wait_job(job)
    workers_up = len(containers("ingestion-worker"))
    return {"jobs": out, "workers_running": workers_up,
            "expected": "job status=failed with error logged; workers keep running",
            "passed": all(j.get("status") == "failed" for j in out.values()) and workers_up > 0}


def duplicate_document() -> dict:
    pdf = ROOT / "data" / "raw" / "Motor-Insurance-Policy-Wording.pdf"
    jobs = []
    for _ in range(2):
        r = httpx.post(f"{API}/ingest/upload", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}, timeout=60)
        jobs.append(_wait_job(r.json()["job_id"], timeout=600))
    return {"first": jobs[0].get("status"), "second": jobs[1].get("status"),
            "expected": "second upload (same bytes) -> duplicate, nothing re-indexed",
            "passed": jobs[1].get("status") == "duplicate"}


def high_load() -> dict:
    async def burst(n: int):
        async with httpx.AsyncClient(timeout=120) as c:
            async def one(i):
                try:
                    r = await c.post(f"{API}/query", json={"question": f"{Q} ({i})", "use_cache": False})
                    return r.status_code
                except httpx.HTTPError:
                    return 0
            return await asyncio.gather(*(one(i) for i in range(n)))

    set_mock(True, failure_rate=0.0, latency_ms=800)
    t0 = time.time()
    codes = asyncio.run(burst(400))
    set_mock(False)
    dist = {str(c): codes.count(c) for c in set(codes)}
    healthy = httpx.get(f"{API}/health", timeout=5).status_code == 200
    return {"requests": 400, "status_codes": dist, "elapsed_s": round(time.time() - t0, 1), "healthy_after": healthy,
            "expected": "all served or rejected fast with 429/503 (backpressure); no crash, healthy afterwards",
            "passed": healthy and dist.get("0", 0) == 0 and set(dist) <= {"200", "429", "503"}}


def no_relevant_context() -> dict:
    qs = ["Does travel insurance cover damage to a spacecraft?", "What is the price of Bitcoin today?",
          "Who won the cricket world cup in 2011?", "What is the premium for a life insurance policy for a 30 year old?"]
    out = {}
    for q in qs:
        s, b = query(q)
        out[q] = {"status": s, "abstained": b.get("abstained"), "reason": b.get("abstain_reason")}
    return {"answers": out, "expected": "abstain instead of answering",
            "passed": all(v["abstained"] for v in out.values())}


def _wait_job(job_id: str, timeout: int = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = httpx.get(f"{API}/ingest/jobs/{job_id}", timeout=10).json()
        if j.get("status") in ("indexed", "duplicate", "failed"):
            return {k: j.get(k) for k in ("status", "error", "chunks", "seconds", "worker")}
        time.sleep(2)
    return {"status": "timeout"}


def restore() -> None:
    """Whatever a scenario left behind: real LLM provider, mock LLM healthy, all Qdrant nodes and default replicas."""
    sh("docker", "compose", "exec", "-T", "mock-llm", "curl", "-s", "-X", "POST", "localhost:8000/admin",
       "-H", "content-type: application/json", "-d", json.dumps({"failure_rate": 0.0, "latency_ms": 800}))
    sh("docker", "compose", "up", "-d", "--wait", "qdrant-1", "qdrant-2", "qdrant-3",
       "embedding", "retrieval", "generation", "query-api", "gateway")


SCENARIOS = {
    "embedding": embedding_replica_fails, "qdrant": qdrant_node_fails, "llm": llm_unavailable,
    "invalid": invalid_document, "duplicate": duplicate_document, "load": high_load, "abstain": no_relevant_context,
    "ingest": ingestion_under_traffic,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    chosen = args.only.split(",") if args.only else list(SCENARIOS)
    results = {}
    try:
        for name in chosen:
            print(f"== {name}", flush=True)
            try:
                results[name] = SCENARIOS[name]()
            except Exception as exc:
                results[name] = {"passed": False, "error": repr(exc)}
            print(json.dumps(results[name], indent=2), flush=True)
    finally:
        restore()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RES / f"faults_{stamp}.json").write_text(json.dumps(results, indent=2))
    md = ["| Scenario | Expected | Passed | Key numbers |", "|---|---|---|---|"]
    for k, v in results.items():
        nums = {x: v[x] for x in ("availability", "status", "status_codes", "elapsed_s", "first", "second",
                                  "ingestion_s") if x in v}
        md.append(f"| {k} | {v.get('expected', '')} | {'PASS' if v.get('passed') else 'FAIL'} | {nums} |")
    (RES / "faults_latest.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
