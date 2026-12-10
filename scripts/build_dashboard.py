"""Generate monitoring/grafana/dashboards/rag-overview.json (run after editing panels).

python scripts/build_dashboard.py
"""
from __future__ import annotations

import json
import os

PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
_id = 0
_y = 0
panels: list[dict] = []


def _next_id() -> int:
    global _id
    _id += 1
    return _id


def row(title: str) -> None:
    global _y
    panels.append({"type": "row", "title": title, "id": _next_id(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": _y}})
    _y += 1


_x = 0


def panel(title: str, targets: list[tuple[str, str]], kind: str = "timeseries", unit: str = "short",
          w: int = 8, h: int = 8, ds=PROM, extra: dict | None = None) -> None:
    global _x, _y
    if _x + w > 24:
        _x = 0
        _y += h
    p = {
        "type": kind, "title": title, "id": _next_id(), "datasource": ds,
        "gridPos": {"h": h, "w": w, "x": _x, "y": _y},
        "targets": [{"expr": e, "legendFormat": leg, "refId": chr(65 + i), "datasource": ds}
                    for i, (e, leg) in enumerate(targets)],
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
    }
    if extra:
        p.update(extra)
    panels.append(p)
    _x += w
    if _x >= 24:
        _x = 0
        _y += h


def newline(h: int = 8) -> None:
    global _x, _y
    if _x:
        _x = 0
        _y += h


# ------------------------------------------------------------------ Overview
row("Query traffic & SLOs")
panel("Throughput (req/s)", [("sum(rate(rag_requests_total[1m]))", "total"),
                             ("sum by (status) (rate(rag_requests_total[1m]))", "{{status}}")], unit="reqps")
panel("Latency P50 / P95 / P99", [
    (f"histogram_quantile({q}, sum by (le) (rate(rag_request_latency_seconds_bucket[1m])))", f"P{int(q*100)}")
    for q in (0.5, 0.95, 0.99)], unit="s")
panel("Error rate", [("sum(rate(rag_requests_total{status=~\"error|rejected\"}[1m])) / clamp_min(sum(rate(rag_requests_total[1m])),1e-9)", "error %")],
      unit="percentunit", extra={"fieldConfig": {"defaults": {"unit": "percentunit", "min": 0, "max": 1}, "overrides": []}})
panel("Abstention rate", [("sum(rate(rag_requests_total{status=\"abstain\"}[5m])) / clamp_min(sum(rate(rag_requests_total[5m])),1e-9)", "abstain %"),
                          ("sum by (reason) (rate(rag_abstentions_total[5m]))", "{{reason}} /s")], unit="short")
panel("Cache hit ratio", [("sum(rate(rag_cache_total{result=\"hit\"}[5m])) / clamp_min(sum(rate(rag_cache_total[5m])),1e-9)", "hit ratio")],
      unit="percentunit")
panel("In-flight requests per service", [("sum by (service) (rag_http_in_flight)", "{{service}}")])

row("Pipeline stages")
panel("Stage latency P95", [("histogram_quantile(0.95, sum by (le, stage) (rate(rag_stage_latency_seconds_bucket[1m])))", "{{stage}}")], unit="s")
panel("Stage latency avg", [("sum by (stage) (rate(rag_stage_latency_seconds_sum[1m])) / clamp_min(sum by (stage) (rate(rag_stage_latency_seconds_count[1m])),1e-9)", "{{stage}}")], unit="s")
panel("Stage errors", [("sum by (stage, kind) (rate(rag_stage_errors_total[1m])) or vector(0)", "{{stage}} {{kind}}")], unit="reqps")
panel("Retrieval top score (avg)", [("sum by (instance) (rate(rag_retrieval_top_score_sum{job=\"retrieval\"}[5m])) / clamp_min(sum by (instance) (rate(rag_retrieval_top_score_count{job=\"retrieval\"}[5m])),1e-9)", "{{instance}}")])
panel("Requests per replica (load balancing)", [("sum by (service, instance) (rate(rag_http_requests_total{path!~\"/health|/metrics\"}[1m]))", "{{service}} {{instance}}")], unit="reqps", w=16)

row("LLM usage & cost")
panel("Tokens / s", [("sum by (type) (rate(rag_llm_tokens_total[1m]))", "{{type}}")])
panel("Total tokens", [("sum by (type) (rag_llm_tokens_total)", "{{type}}")], kind="stat")
panel("Estimated LLM cost (USD)", [("sum(rag_llm_cost_usd_total)", "USD")], kind="stat", unit="currencyUSD",
      extra={"options": {"reduceOptions": {"calcs": ["lastNotNull"]}}})
panel("LLM calls by status", [("sum by (status) (rate(rag_llm_calls_total[1m]))", "{{status}}")], unit="reqps", w=12)
panel("LLM latency P95", [("histogram_quantile(0.95, sum by (le) (rate(rag_stage_latency_seconds_bucket{stage=\"llm\"}[1m])))", "llm P95")], unit="s", w=12)

row("Resources (cAdvisor)")
CPU = "sum by (container_label_com_docker_compose_service) (rate(container_cpu_usage_seconds_total{container_label_com_docker_compose_project=\"insurance-rag\"}[1m]))"
MEM = "sum by (container_label_com_docker_compose_service) (container_memory_working_set_bytes{container_label_com_docker_compose_project=\"insurance-rag\"})"
panel("CPU cores by service", [(CPU, "{{container_label_com_docker_compose_service}}")], w=12)
panel("Memory by service", [(MEM, "{{container_label_com_docker_compose_service}}")], unit="bytes", w=12)

row("Qdrant")
panel("Vectors per collection", [("max by (collection) (collections_vector_total)", "{{collection}}"),
                                 ("sum(collections_vector_total) by (instance)", "{{instance}} total")])
panel("Qdrant REST latency (avg)", [("avg by (instance) (rest_responses_avg_duration_seconds)", "{{instance}}")], unit="s")
panel("Qdrant memory / up", [("memory_resident_bytes", "{{instance}} resident"), ("up{job=\"qdrant\"}", "{{instance}} up")], unit="bytes")

row("Offline ingestion")
panel("Chunks indexed / s", [("sum(rate(ingest_chunks_total[1m]))", "chunks/s")], unit="short")
panel("Documents by status", [("sum by (status) (ingest_documents_total)", "{{status}}")], kind="bargauge")
panel("Failures & queue depth", [("sum by (reason) (ingest_failures_total) or vector(0)", "fail {{reason}}"), ("max(ingest_queue_depth)", "queue")])

row("Logs (Loki)")
panel("Errors (all services)", [("{compose_service=~\".+\"} | json | level=~\"ERROR|CRITICAL\"", "")], kind="logs", ds=LOKI, w=24, h=10)
panel("Query API logs", [("{compose_service=\"query-api\"} | json", "")], kind="logs", ds=LOKI, w=24, h=10)
newline()

dash = {
    "uid": "rag-overview", "title": "Insurance RAG - Overview", "tags": ["rag"], "timezone": "browser",
    "schemaVersion": 39, "version": 1, "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
    "panels": panels, "templating": {"list": []}, "annotations": {"list": []},
}
out = os.path.join(os.path.dirname(__file__), "..", "monitoring", "grafana", "dashboards", "rag-overview.json")
with open(out, "w") as fh:
    json.dump(dash, fh, indent=1)
print("wrote", os.path.normpath(out), len(panels), "panels")

# Grafana Cloud copy (imported by hand or by scripts/grafana_cloud_import.py): same panels, pointed at
# the stack's default datasources, and a longer default range so the public link shows recent runs.
CLOUD_PROM = os.environ.get("GC_PROM_DS_UID", "grafanacloud-prom")
CLOUD_LOKI = os.environ.get("GC_LOKI_DS_UID", "grafanacloud-logs")
txt = json.dumps(dash).replace('"uid": "prometheus"', f'"uid": "{CLOUD_PROM}"').replace('"uid": "loki"', f'"uid": "{CLOUD_LOKI}"')
cloud = json.loads(txt)
cloud.update({"refresh": "1m", "time": {"from": "now-24h", "to": "now"}})
out = os.path.join(os.path.dirname(__file__), "..", "monitoring", "grafana", "cloud", "rag-overview.cloud.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as fh:
    json.dump(cloud, fh, indent=1)
print("wrote", os.path.normpath(out), f"(datasources {CLOUD_PROM}, {CLOUD_LOKI})")
