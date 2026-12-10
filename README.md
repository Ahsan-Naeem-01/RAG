# Scalable Insurance RAG System (RAGOps)

A production-style Retrieval-Augmented Generation system that answers questions about **UBL Insurers policy wordings**
(motor, home, personal accident, domestic and international air travel). It has separately deployable offline (ingestion) and online (query) pipelines sharing a 3-node
Qdrant cluster, plus horizontally scalable microservices, full observability (Prometheus, Grafana, Loki, Alertmanager), automated Ragas evaluation, Locust load testing and fault-injection tests.

> MLOps Assignment 03. Architecture details: [docs/architecture.md](docs/architecture.md) · Report: [docs/report.md](docs/report.md) · API: [docs/api.md](docs/api.md)

## Stack
| Component | Technology |
|---|---|
| Vector DB | Qdrant v1.12 — 3-node cluster, 3 shards × replication factor 2 |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d) via fastembed/ONNX, CPU |
| LLM | OpenAI `gpt-6-luna`, reasoning effort low; Ragas judge `gpt-4.1-mini` (Groq or Gemini via env; `mock-llm` for infra tests) |
| API | FastAPI microservices behind an nginx gateway |
| Orchestration | Docker Compose (`--scale` for replicas) |
| Monitoring | Prometheus, Grafana, Alertmanager, cAdvisor, redis-exporter |
| Logging | Structured JSON logs → Promtail → Loki |
| Load testing | Locust |
| Evaluation | Ragas (faithfulness, answer relevancy, context precision and recall, answer correctness) |
| Cache / queue | Redis (answer cache and ingestion job queue) |

## Repository layout
```
common/ragcommon/     shared library: config, JSON logging, metrics, parsing+OCR, chunking, prompts, qdrant, http retries
services/embedding    POST /embed          (stateless, scalable)
services/retrieval    POST /retrieve       (query embed → Qdrant search w/ node failover → optional rerank)
services/generation   POST /generate       (LLM call, bounded retries, tokens + cost)
services/query-api    POST /query          (orchestrator: cache → retrieval → abstain gate → generation → citations)
services/ingestion    api (/ingest/*), worker (Redis queue consumer), cli (experiment collections)
services/mock-llm     OpenAI-compatible simulated LLM (configurable latency / failure rate)
gateway/nginx.conf    load balancer, rate limiting, request-id; serves the chatbot UI
frontend/             chatbot UI (plain HTML/CSS/JS, no build step): chat with citations, sample questions, PDF upload
monitoring/           prometheus, alert rules, alertmanager, grafana provisioning + dashboard, loki, promtail
data/raw              dataset snapshot (5 PDFs)   data/extracted  cached OCR/text   data/manifest.json
eval/                 questions (56), Ragas runner, experiment grid, results
loadtest/             locustfile, scaling matrix runner, plots, results
faults/               fault-injection scenarios + results
scripts/              text extraction, chunk report, dashboard generator, collection builder
tests/                unit tests (pytest)
```

## Prerequisites
- Docker Desktop (Windows/macOS, WSL2 backend on Windows) or Docker Engine with the Compose v2 plugin (Linux).
  Give Docker **≥ 8 GB RAM**; 10 GB is recommended for 4-replica load tests. On Windows, set this in `%UserProfile%\.wslconfig`: `[wsl2] memory=10GB processors=6`.
- An OpenAI API key (https://platform.openai.com/api-keys). Groq or Gemini also work via `LLM_PROVIDER`.
- Optional for host-side scripts: Python 3.11+ (`pip install httpx matplotlib pandas` for the load/fault scripts and plots).

## Deploy
```bash
cp .env.example .env          # then set OPENAI_API_KEY (and GRAFANA_ADMIN_PASSWORD)
docker compose up --build -d  # first build downloads models (~5-10 min)
docker compose ps             # all services healthy
```
Index the dataset (offline pipeline, asynchronous via the Redis queue and workers):
```bash
curl -X POST localhost:8081/ingest/scan
curl localhost:8081/ingest/jobs        # status per file: indexed | duplicate | failed
```
Ask a question in the chatbot UI at **http://localhost:8081** (answers with cited sources, sample questions, PDF upload), or from the command line:
```bash
curl -s localhost:8081/query -H "content-type: application/json" \
  -d '{"question":"Does motor insurance cover damage caused by flooding?"}'
```
PowerShell: `Invoke-RestMethod localhost:8081/query -Method Post -ContentType application/json -Body '{"question":"Does motor insurance cover flood damage?"}'`

| URL | What |
|---|---|
| http://localhost:8081 | Chatbot UI (static `frontend/`, served by the gateway at `/ui/`) |
| http://localhost:8081/docs | Query API (Swagger) |
| http://localhost:3000 | Grafana, dashboard "Insurance RAG - Overview" (anonymous viewer enabled) |
| https://scarletwheat733.grafana.net/public-dashboards/5c2b7d20cfd94c69ba2d3a9ea01c0f48 | Live public copy of that dashboard on Grafana Cloud (needs the `cloud` profile running) |
| http://localhost:9090 | Prometheus (targets, alert rules) |
| http://localhost:9093 | Alertmanager |
| http://localhost:6333/dashboard | Qdrant cluster UI |

Live dashboard: metrics and logs are copied to Grafana Cloud by an opt-in Alloy container (`docker compose --profile cloud up -d alloy`); setup in [docs/grafana-cloud.md](docs/grafana-cloud.md).

## Scaling
Stateless services have no fixed container names or host ports, so they scale directly:
```bash
docker compose up -d --scale query-api=4 --scale retrieval=4 --scale embedding=4 --scale generation=4
docker compose up -d --scale ingestion-worker=4
```
Or set `QUERY_API_REPLICAS`, `EMBEDDING_REPLICAS` and the other `*_REPLICAS` variables in `.env`. Nginx and the internal clients re-resolve Docker DNS, so new replicas get traffic within seconds. Prometheus discovers every replica through DNS service discovery.

## Evaluation
```bash
bash scripts/build_collections.sh          # or scripts/build_collections.ps1 (chunk-size / overlap variants)
docker compose --profile tools run --rm evaluator --configs baseline --limit 10   # smoke test
docker compose --profile tools run --rm evaluator                                 # full grid (eval/experiments.yaml)
python eval/plot_results.py
```
The experiment grid uses the assignment's 10 sample queries ([eval/questions_sample10.md](eval/questions_sample10.md); the professor set 10 as the minimum). A larger verified set of 56 questions with reference answers and page sources is in [eval/questions.md](eval/questions.md) (`run_ragas.py --questions eval/questions.jsonl`). Both are generated from `eval/build_questions.py`; verification details are in `eval/verification.json`. Abstention is scored separately for the unanswerable and irrelevant categories.

## Load testing
```bash
python loadtest/run_matrix.py --mode mock            # 1/2/4 replicas × 1/10/25/50/100 users, simulated LLM
python loadtest/run_matrix.py --mode real --users 1,10 --duration 60   # real LLM (respect rate limits)
python loadtest/plot.py --mode mock
```

## Fault tolerance
```bash
python faults/run_faults.py           # embedding replica kill, Qdrant node stop, LLM outage, invalid/duplicate docs, burst load, abstention
```

## Tests
```bash
pip install pytest pymupdf wordninja tokenizers prometheus-client tenacity httpx
pytest -q tests
```

## Security
- API keys come only from environment variables (`.env`, which is git-ignored). `.env.example` contains no secrets.
- The log formatter redacts anything shaped like an API key or bearer token. Prompts, credentials and request bodies are never logged.
- Grafana anonymous access is read-only (Viewer role).

## Dataset
UBL Insurers policy wordings, downloaded from https://ublinsurers.com/media/policy-wordings. The snapshot date and SHA-256 of each file are recorded in [data/manifest.json](data/manifest.json). Home, Motor and Personal Accident are **scanned PDFs**, so their text comes from OCR (RapidOCR); the extracted text is cached in `data/extracted/` (fused 200/300/400 DPI OCR, `EXTRACTION_VERSION` 2; regenerate with `python scripts/extract_text.py`).
