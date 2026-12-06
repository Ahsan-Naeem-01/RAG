# Plan: Scalable Insurance RAG System (MLOps Assignment 03)

## Context
`D:\Projects\MLOPS-Project` contains only `MLOps_RAGOps_Assignment-03.pdf`. Goal: build the full RAGOps system
(Qdrant, FastAPI microservices, Docker Compose, Prometheus/Grafana/Loki, Locust, Ragas) deployable with
`docker compose up --build -d`. Docker Desktop is still installing, so work is split into:
**Part A (now, no Docker needed)** — write all code/config/docs, download dataset, unit-test Python locally.
**Part B (after Docker is up)** — run, verify, measure, report.

Machine: Windows 11, 16 GB RAM, 12 threads, Python 3.13, Git 2.56. Defaults chosen:
- LLM: **OpenAI** `gpt-6-luna` for answers (gpt-5-nano was too cautious on cross-policy questions), `gpt-4.1-mini` as Ragas judge, via env `OPENAI_API_KEY` (switched from Groq on 2026-12-03 because of its rate limits); provider pluggable (Groq/Gemini via env).
- Embeddings: **BAAI/bge-small-en-v1.5** (384-d, CPU, via `fastembed` — no torch, small images).
- Reranker (bonus): fastembed cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2`.
- Load test: **Locust**. Eval: **Ragas**. Cache: **Redis**. Gateway LB: **Nginx**.
- Named volumes for Qdrant/Prometheus/Grafana/Loki/Redis data (fast on WSL2).

## Repository layout
```
docker-compose.yml          # full stack
docker-compose.scale.yml    # replica overrides for load tests
.env.example  .gitignore  .dockerignore  Makefile  README.md  CLAUDE.md  PROGRESS.md
common/ragcommon/           # shared pkg: logging (JSON), metrics helpers, chunking, config, http retry client
services/
  embedding/   (FastAPI: POST /embed, /health, /metrics)
  ingestion/   (worker: parse PDF → clean → chunk → embed → upsert; POST /ingest, /health, /metrics)
  retrieval/   (FastAPI: POST /retrieve → embed query → Qdrant search → optional rerank)
  generation/  (FastAPI: POST /generate → LLM w/ timeout + bounded retries, tokens & cost metrics)
  query-api/   (orchestrator: POST /query → retrieval → abstain check → generation → citations; Redis cache)
  mock-llm/    (OpenAI-compatible fake with configurable latency/failure rate)
gateway/nginx.conf          # round-robin LB over query-api replicas, rate limit/backpressure (429)
qdrant/config.yaml          # cluster mode, 3 nodes
monitoring/
  prometheus/prometheus.yml, alerts.yml
  alertmanager/alertmanager.yml
  grafana/provisioning/{datasources,dashboards,alerting}/ + dashboards/*.json
  loki/loki.yml  promtail/promtail.yml
data/raw/  (UBL policy PDFs)  data/manifest.json (download date + sha256)
eval/
  questions.jsonl           # 50+ Q (15/10/10/5/5/5) with reference answer + source doc/page
  run_ragas.py  experiments.yaml  results/
loadtest/locustfile.py  run_matrix.ps1 / run_matrix.sh  collect_stats.py  plot.py  results/
faults/  run_faults.ps1 (+ .sh)  invalid.pdf  results/
docs/architecture.md (mermaid)  docs/report.md  docs/api.md
.github/workflows/ci.yml    # lint + unit tests + small eval regression gate
tests/                      # pytest unit tests (chunking, dedupe, abstention, prompt build)
```

## Key design decisions
- **Offline vs online separation**: ingestion is its own service + compose profile (`--profile ingest`); writes to Qdrant only, never blocks query path. Multiple ingestion workers pull from a Redis list queue (bonus async ingestion) — files claimed atomically.
- **Dedupe / incremental indexing**: doc_id = sha256(file bytes); point IDs = uuid5(doc_id + chunk_idx); before indexing, check a `documents` payload index / Redis set; same hash → skip; changed file with same name → new version, old points deleted (versioning bonus).
- **Metadata**: doc_id, file name, policy type (motor/home/travel/…), page, section heading, chunk_idx, version.
- **Chunking**: token-based (tokenizer of bge) with configurable size/overlap, collection name encodes config (`policies_c512_o10`) so experiments coexist.
- **Qdrant**: 3 nodes, collection `shard_number=3, replication_factor=2, write_consistency_factor=1`; retrieval uses fallback across node URLs.
- **Abstention**: if top score < threshold (tuned on eval) or no chunks → return fixed abstain message without calling LLM; prompt also instructs LLM to answer "I don't know" if context insufficient.
- **Reliability**: httpx with timeouts, tenacity bounded retries (3, exp backoff) on embedding/LLM calls; Docker healthchecks on all services; `depends_on: condition: service_healthy`; Nginx `limit_conn` + `proxy_next_upstream` for failover; secrets only via env, log filter redacts keys.
- **Scaling**: stateless services have no `container_name`/fixed host ports → `docker compose up --scale embedding=4 --scale query-api=4`; Docker DNS round-robin for internal calls, Nginx for external.
- **Metrics (prometheus_client)**: `rag_requests_total{status}`, `rag_request_latency_seconds` (histogram → P50/95/99), `rag_stage_latency_seconds{stage=embed|retrieve|rerank|llm}`, `rag_llm_tokens_total{type}`, `rag_llm_cost_usd_total`, `rag_retrieved_chunks`, `rag_top_score`, `rag_abstentions_total`, `ingest_chunks_total`, `ingest_failures_total`, cache hits. cAdvisor for CPU/mem, Qdrant native `/metrics`.
- **Logging**: JSON lines (ts, service, level, request_id, latency_ms, doc_ids, error); `X-Request-ID` generated at gateway and propagated; Promtail scrapes Docker logs → Loki.
- **Alerts (≥3)**: P95 latency > 5s for 2m; error rate > 5% for 2m; `up == 0` for 1m; plus LLM failure spike & ingestion failures.

## Part A — do now (no Docker)
1. `git init`, layout, `.gitignore`, `.env.example`, `CLAUDE.md`, `PROGRESS.md`.
2. Download UBL policy PDFs to `data/raw/` (fetch page, list PDF links, save + manifest with sha256/date). If site blocks automated fetch, tell user to download manually.
3. Write `common/ragcommon` + all 6 services + Dockerfiles (python:3.11-slim, non-root, healthcheck).
4. Write `docker-compose.yml` (Qdrant×3, Redis, services, Nginx, Prometheus, Alertmanager, Grafana, Loki, Promtail, cAdvisor) + scale override.
5. Monitoring configs + provisioned Grafana dashboard (latency percentiles, throughput, stage latency, errors, tokens/cost, CPU/mem, Qdrant, ingestion) + alerts.
6. Local venv: pytest unit tests for chunking/dedupe/prompt/abstention; run ingestion parsing on real PDFs locally to sanity-check chunks.
7. Eval set: extract text from PDFs, draft 50+ questions with reference answers + doc/page refs → `eval/questions.jsonl` marked `verified: false` for user review.
8. Ragas runner (parallel via asyncio semaphore, caches answers, separate abstention accuracy for unanswerable/irrelevant), experiments grid: chunk size 256/512/1024, overlap 0/10/20%, top-k 3/5/10, rerank on/off.
9. Locust file + matrix runner (replicas 1/2/4 × users 1/10/25/50/100, mock vs real LLM), docker stats collector, plotting script.
10. Fault scripts for all 7 Section-9 scenarios.
11. CI workflow, README (install, deploy, API, dataset, eval Qs), `docs/architecture.md` (mermaid), report skeleton.
12. Commit.

## Part B — after Docker is ready
1. `docker compose up --build -d`; fix build/health issues; ingest all PDFs (+ re-run to prove dedupe).
2. Run the 10 sample questions; tune abstention threshold.
3. Verify Grafana dashboards, Loki logs, fire test alerts.
4. User verifies eval answers → run experiments → results tables/plots.
5. Load test matrix (mock LLM first, then small real-LLM run; document LLM rate limits).
6. Fault tests → results.
7. Fill report with measured numbers; live URL via Cloudflare Tunnel (or cloud VM); push to GitHub.

## User actions
- Finish Docker Desktop install (WSL2 backend, `.wslconfig` memory=10GB).
- Put `OPENAI_API_KEY` in `.env`; create GitHub repo.
- Review/verify `eval/questions.jsonl` reference answers.
- Confirm dataset snapshot with instructor.

## Verification
- Part A: `pytest` passes; `docker compose config` validates once Docker exists; chunking script prints sensible chunks per PDF.
- Part B: `curl localhost:8081/query` returns cited answer; Bitcoin/spacecraft → abstain; `docker compose up --scale query-api=4` shows traffic spread in Grafana; killing `qdrant-2` keeps queries working; Ragas + Locust results files and plots produced.
