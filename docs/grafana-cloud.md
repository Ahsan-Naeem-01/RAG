# Live dashboard on Grafana Cloud

The local stack (Prometheus, Loki, Grafana) runs as before. An extra Grafana Alloy container
(`monitoring/alloy/config.alloy`, compose profile `cloud`) copies the dashboard's metrics and all
service logs to a free Grafana Cloud stack. The public dashboard link there never changes and stays
up when this machine is off, showing the last 14 days of data (free-tier retention).

What is sent: only the series the dashboard uses (`rag_*`, `ingest_*`, `up`, Qdrant and cAdvisor
container CPU/memory), about 1.5k active series, measured, and the JSON container logs (which never contain
API keys). The RAG API itself is not exposed.

## One-time setup

1. Sign up at grafana.com (free tier) and create a stack. Its name becomes the URL
   `https://<stack>.grafana.net`.
2. On grafana.com, open the stack's **Details** for **Prometheus** and for **Loki** and copy into `.env`:
   - `GC_PROM_URL`: the remote write endpoint, ending in `/api/prom/push`
   - `GC_PROM_USER`: the Prometheus user / instance ID (a number)
   - `GC_LOKI_URL`: the Loki URL plus `/loki/api/v1/push`
   - `GC_LOKI_USER`: the Loki user ID (a number)
3. Create an **access policy** token with scopes `metrics:write` and `logs:write` → `GC_TOKEN`.
4. In the stack's Grafana: **Administration → Users and access → Service accounts**, add one with the
   Editor role and create a token → `GC_GRAFANA_SA_TOKEN`; set `GC_GRAFANA_URL=https://<stack>.grafana.net`.

## Start forwarding and import the dashboard

```
docker compose --profile cloud up -d alloy
python scripts/grafana_cloud_import.py
```

Alloy's own status page: `docker compose exec alloy wget -qO- localhost:12345/-/ready`.

## Public link

In the stack's Grafana open **Insurance RAG — Overview → Share → Share externally**, choose
"Anyone with the link", enable the time picker, and copy the link. That URL is what gets submitted.
Before a demo or grading window, send some traffic so the default range (last 24 h) has data.
