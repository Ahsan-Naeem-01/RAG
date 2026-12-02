"""Fire every Prometheus alert rule on purpose and confirm it reaches Alertmanager.

  python faults/alert_test.py            # needs the stack up; uses the mock LLM (no API quota)

Writes faults/results/alerts_<timestamp>.json. Restores generation to the .env provider at the end.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx

from run_faults import API, ROOT, set_mock, sh

PROM, AM = "http://localhost:9090", "http://localhost:9093"
RES = ROOT / "faults" / "results"
Q = "Does motor insurance cover damage caused by flooding?"


class Load(threading.Thread):
    def __init__(self, threads: int = 4):
        super().__init__(daemon=True)
        self.n, self.stop, self.codes = threads, threading.Event(), {}

    def _one(self):
        c = httpx.Client(timeout=60)
        while not self.stop.is_set():
            try:
                k = c.post(f"{API}/query", json={"question": Q, "use_cache": False}).status_code
            except httpx.HTTPError as exc:
                k = type(exc).__name__
            self.codes[k] = self.codes.get(k, 0) + 1

    def run(self):
        ts = [threading.Thread(target=self._one, daemon=True) for _ in range(self.n)]
        [t.start() for t in ts]
        [t.join() for t in ts]


def states() -> tuple[dict, set]:
    prom = {a["labels"]["alertname"]: a["state"] for a in httpx.get(f"{PROM}/api/v1/alerts").json()["data"]["alerts"]}
    am = {a["labels"]["alertname"] for a in httpx.get(f"{AM}/api/v2/alerts", params={"active": "true"}).json()}
    return prom, am


def wait_for(expected: list[str], timeout_s: int, log: list) -> dict:
    t0, first_pending, fired = time.time(), {}, {}
    while time.time() - t0 < timeout_s and len(fired) < len(expected):
        prom, am = states()
        for name in expected:
            if name in prom and name not in first_pending:
                first_pending[name] = round(time.time() - t0)
            if prom.get(name) == "firing" and name in am and name not in fired:
                fired[name] = round(time.time() - t0)
                print(f"  {name} firing + in Alertmanager after {fired[name]}s", flush=True)
        time.sleep(10)
    log.append({"expected": expected, "pending_after_s": first_pending, "fired_after_s": fired,
                "missing": [n for n in expected if n not in fired]})
    return fired


def scenario(name: str, expected: list[str], setup, teardown, results: list, threads: int = 4, timeout_s: int = 330):
    print(f"== {name}: expecting {expected}", flush=True)
    setup()
    load = Load(threads)
    load.start()
    try:
        wait_for(expected, timeout_s, results)
    finally:
        load.stop.set()
        teardown()
    results[-1].update(scenario=name, http_codes=load.codes)


def upload_junk():
    r = httpx.post(f"{API}/ingest/upload", files={"file": ("alert-test-junk.pdf", b"this is not a pdf", "application/pdf")})
    print("  junk upload:", r.status_code, r.text[:120], flush=True)


def main():
    results: list[dict] = []
    scenario("llm_failures_and_bad_upload", ["LLMApiFailures", "HighErrorRate", "IngestionFailures"],
             lambda: (set_mock(True, failure_rate=1.0, latency_ms=50), upload_junk()),
             lambda: set_mock(True, failure_rate=0.0, latency_ms=800), results)
    scenario("slow_llm", ["HighP95Latency"],
             lambda: set_mock(True, failure_rate=0.0, latency_ms=6000),
             lambda: set_mock(True, failure_rate=0.0, latency_ms=800), results, threads=8)
    scenario("generation_down", ["NoHealthyReplicas", "ServiceDown"],
             lambda: sh("docker", "compose", "stop", "generation"),
             lambda: set_mock(True), results, timeout_s=240)
    set_mock(False)  # back to the .env provider
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"alerts_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=2))
    print("missing:", [m for r in results for m in r["missing"]], "->", out)


if __name__ == "__main__":
    main()
