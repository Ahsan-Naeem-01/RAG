"""Import the RAG dashboard into a Grafana Cloud stack.

  python scripts/grafana_cloud_import.py

Reads GC_GRAFANA_URL (https://<stack>.grafana.net) and GC_GRAFANA_SA_TOKEN (service account token,
Editor role) from .env. Looks up the stack's Prometheus and Loki datasources, points every panel at
them and creates/overwrites the dashboard (uid rag-overview). Making it public is done in the UI
(Share -> Share externally), so it stays an explicit choice.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "monitoring" / "grafana" / "cloud" / "rag-overview.cloud.json"


def load_env() -> None:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def pick(sources: list[dict], kind: str) -> dict:
    cands = [d for d in sources if d["type"] == kind]
    if not cands:
        sys.exit(f"no {kind} datasource in the stack")
    # the stack's own data lives in grafanacloud-prom / grafanacloud-logs; skip usage, billing
    # and alert-state-history datasources that share the type
    preferred = {"prometheus": "grafanacloud-prom", "loki": "grafanacloud-logs"}[kind]
    skip = ("usage", "alert-state", "billing", "ml-metrics")
    cands.sort(key=lambda d: (d["uid"] != preferred, any(w in d["name"].lower() for w in skip)))
    return cands[0]


def main() -> None:
    load_env()
    url, token = os.environ.get("GC_GRAFANA_URL", "").rstrip("/"), os.environ.get("GC_GRAFANA_SA_TOKEN", "")
    if not url or not token:
        sys.exit("set GC_GRAFANA_URL and GC_GRAFANA_SA_TOKEN in .env")
    c = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=30)
    r = c.get("/api/datasources")
    r.raise_for_status()
    prom, loki = pick(r.json(), "prometheus"), pick(r.json(), "loki")
    print(f"datasources: prometheus={prom['name']} ({prom['uid']}), loki={loki['name']} ({loki['uid']})")

    txt = SRC.read_text(encoding="utf-8")
    dash = json.loads(txt)
    old_prom = next(p["datasource"]["uid"] for p in dash["panels"] if p.get("datasource", {}).get("type") == "prometheus")
    old_loki = next(p["datasource"]["uid"] for p in dash["panels"] if p.get("datasource", {}).get("type") == "loki")
    txt = txt.replace(f'"uid": "{old_prom}"', f'"uid": "{prom["uid"]}"').replace(f'"uid": "{old_loki}"', f'"uid": "{loki["uid"]}"')
    dash = json.loads(txt)
    dash.pop("id", None)

    r = c.post("/api/dashboards/db", json={"dashboard": dash, "overwrite": True, "message": "import from repo"})
    if r.status_code >= 300:
        sys.exit(f"import failed: {r.status_code} {r.text[:300]}")
    print("imported:", url + r.json()["url"])


if __name__ == "__main__":
    main()
