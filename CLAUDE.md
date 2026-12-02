# Project: Scalable Insurance RAG (MLOps Assignment 03)

Assignment spec: `MLOps_RAGOps_Assignment-03.pdf`. Full plan: `PLAN.md`. Status: `PROGRESS.md` (update it at the end of every work session).

## Environment
- Host: Windows 11 + Docker Desktop (WSL2). All services run as Linux containers.
- Deploy: `docker compose up --build -d`. Ingest: `docker compose --profile ingest run --rm ingestion-cli`.
- Use named volumes for stateful data (Qdrant/Prometheus/Grafana/Loki/Redis), never bind mounts from D:\ for those.

## Stack decisions
- Embeddings: fastembed `BAAI/bge-small-en-v1.5` (384-d). Same model + `ragcommon.chunking` for ingest and query.
- LLM: OpenAI `gpt-5-nano` (reasoning effort minimal, no temperature) via `services/generation`; Ragas judge `gpt-4.1-mini`. Groq/Gemini still selectable via `LLM_PROVIDER`. `mock-llm` for infra load tests.
- Qdrant: 3-node cluster, shards=3, replication=2.
- Services talk REST (httpx + tenacity bounded retries). Shared code in `common/ragcommon` (copied into every image).

## Conventions
- JSON logs via `ragcommon.logging_setup`; always include `request_id`. Never log secrets.
- Prometheus metrics names prefixed `rag_` / `ingest_`; every service exposes `/metrics` and `/health`.
- Stateless services: no `container_name`, no host ports (so `--scale` works). Only gateway, grafana, prometheus expose ports.
