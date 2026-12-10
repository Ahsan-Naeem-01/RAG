"""Scalability matrix: replicas {1,2,4} x users {1,10,25,50,100}, with mock or real LLM.

Runs Locust in a container on the stack network, samples `docker stats` for CPU/memory during each run,
and appends one row per run to loadtest/results/<mode>_matrix.csv.

  python loadtest/run_matrix.py --mode mock                  # infrastructure test (simulated LLM)
  python loadtest/run_matrix.py --mode real --users 1,10 --duration 60   # real end-to-end (rate limited!)
  python loadtest/run_matrix.py --mode real --replicas 2 --think 10,15 --tag think10-15 --out loadtest/results/real_think10-15_matrix.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "loadtest" / "results"
SCALED = ["query-api", "retrieval", "embedding", "generation"]
SCENARIOS = {1: "baseline", 10: "light", 25: "moderate", 50: "high", 100: "peak"}


def sh(cmd: list[str], env: dict | None = None, check=True) -> str:
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    if check and p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit(p.returncode)
    return p.stdout


def scale(replicas: int, mode: str) -> None:
    env = {"LLM_PROVIDER": "mock"} if mode == "mock" else {}  # real provider: let compose read it from .env
    args = ["docker", "compose", "up", "-d", "--wait"]
    for s in SCALED:
        args += ["--scale", f"{s}={replicas}"]
    sh(args + SCALED + ["gateway"], env=env)
    time.sleep(10)  # let Prometheus DNS-SD + nginx resolver pick up replicas


class StatsSampler(threading.Thread):
    """Samples docker stats every ~2s; aggregates mean CPU% and mean memory per compose service."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[tuple[str, float, float]] = []
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"],
                                 capture_output=True, text=True).stdout
            for line in out.splitlines():
                try:
                    name, cpu, mem = line.split("|")
                    if not name.startswith("insurance-rag-"):
                        continue
                    svc = name.removeprefix("insurance-rag-").rsplit("-", 1)[0]
                    used = mem.split("/")[0].strip()
                    mib = float(used[:-3]) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[used[-3:]]
                    self.samples.append((svc, float(cpu.rstrip("%")), mib))
                except (ValueError, KeyError):
                    continue

    def stop(self) -> dict:
        self._stop.set()
        self.join(timeout=15)
        agg: dict[str, dict] = {}
        for svc, cpu, mem in self.samples:
            a = agg.setdefault(svc, {"cpu": [], "mem": []})
            a["cpu"].append(cpu)
            a["mem"].append(mem)
        return agg


def run_locust(users: int, duration: int, prefix: str, think: tuple[float, float]) -> dict:
    sh(["docker", "run", "--rm", "--network", "rag-net", "-v", f"{ROOT}:/mnt/repo", "-w", "/mnt/repo/loadtest",
        "-e", f"THINK_MIN={think[0]}", "-e", f"THINK_MAX={think[1]}",
        "locustio/locust:2.32.5", "-f", "locustfile.py", "--headless", "-u", str(users), "-r", str(max(1, users // 5)),
        "-t", f"{duration}s", "--host", "http://gateway:8080", "--csv", f"results/raw/{prefix}", "--only-summary"],
       check=False)
    with open(RES / "raw" / f"{prefix}_stats.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["Name"] == "Aggregated":
                return row
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mock", "real"], default="mock")
    ap.add_argument("--replicas", default="1,2,4")
    ap.add_argument("--users", default="1,10,25,50,100")
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--out", default="", help="results CSV (default: results/<mode>_matrix.csv)")
    ap.add_argument("--think", default="0.5,1.5", help="min,max seconds a user waits between questions")
    ap.add_argument("--tag", default="", help="suffix for raw result file names, e.g. think10-15")
    args = ap.parse_args()
    (RES / "raw").mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else RES / f"{args.mode}_matrix.csv"
    new = not out.exists()

    try:
        run_matrix(args, out, new)
    finally:
        restore()


def restore() -> None:
    """Back to the compose defaults: replica counts from docker-compose.yml, LLM provider from .env."""
    sh(["docker", "compose", "up", "-d", "--wait", *SCALED, "gateway"], check=False)


def run_matrix(args, out: Path, new: bool) -> None:
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["mode", "replicas", "users", "scenario", "requests", "failures", "error_rate", "rps",
                        "avg_ms", "p50_ms", "p95_ms", "p99_ms", "cpu_by_service", "mem_mib_by_service", "ts"])
        for rep in map(int, args.replicas.split(",")):
            scale(rep, args.mode)
            for users in map(int, args.users.split(",")):
                prefix = f"{args.mode}{'_' + args.tag if args.tag else ''}_r{rep}_u{users}"
                sampler = StatsSampler()
                sampler.start()
                row = run_locust(users, args.duration, prefix, tuple(map(float, args.think.split(","))))
                agg = sampler.stop()
                cpu = {k: round(sum(v["cpu"]) / len(v["cpu"]), 1) for k, v in agg.items()}
                mem = {k: round(sum(v["mem"]) / len(v["mem"]), 0) for k, v in agg.items()}
                reqs, fails = int(row.get("Request Count", 0)), int(row.get("Failure Count", 0))
                w.writerow([args.mode, rep, users, SCENARIOS.get(users, ""), reqs, fails,
                            round(fails / max(1, reqs), 4), round(float(row.get("Requests/s", 0)), 2),
                            round(float(row.get("Average Response Time", 0)), 1), row.get("50%"), row.get("95%"),
                            row.get("99%"), cpu, mem, time.strftime("%Y-%m-%dT%H:%M:%S")])
                fh.flush()
                print(f"  r={rep} u={users}: rps={row.get('Requests/s')} p95={row.get('95%')}ms fails={fails}/{reqs}", flush=True)
                time.sleep(5)


if __name__ == "__main__":
    main()
