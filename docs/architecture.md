# Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline pipeline — ingestion"]
    PDF[(UBL policy PDFs<br/>data/raw)] --> IAPI[ingestion-api<br/>/ingest/upload, /ingest/scan]
    IAPI -- job queue --> RQ[(Redis list<br/>ingest:queue)]
    RQ --> W1[ingestion-worker ×N]
    W1 -- parse + OCR cache<br/>clean + chunk --> W1
    W1 -- POST /embed passage --> EMB
    W1 -- upsert + dedupe by sha256 --> QD
  end

  subgraph Online["Online pipeline — query"]
    U([User]) --> GW[nginx gateway :8081 host / :8080 in network<br/>LB, rate limit, request-id]
    GW --> QA[query-api ×N<br/>orchestrator, cache, backpressure]
    QA <-- exact cache --> RC[(Redis)]
    QA -- POST /retrieve --> RET[retrieval ×N<br/>+ optional reranker]
    RET -- POST /embed query --> EMB[embedding ×N<br/>bge-small-en-v1.5]
    RET -- search, node failover --> QD
    QA -- abstain gate<br/>top score < τ --> QA
    QA -- POST /generate --> GEN[generation ×N<br/>prompt, retries, tokens, cost]
    GEN -- chat.completions --> LLM{{Groq / OpenAI / Gemini<br/>or mock-llm}}
  end

  subgraph Qdrant["Qdrant cluster (shared)"]
    QD[(qdrant-1 · qdrant-2 · qdrant-3<br/>3 shards × replication 2)]
  end

  subgraph Obs["Observability (independent stack)"]
    PROM[Prometheus] --> GRAF[Grafana]
    LOKI[Loki] --> GRAF
    PT[Promtail] --> LOKI
    CA[cAdvisor] --> PROM
    PROM --> AM[Alertmanager]
  end

  QA & RET & EMB & GEN & IAPI & W1 -. /metrics .-> PROM
  QD -. /metrics .-> PROM
  QA & RET & EMB & GEN & W1 -. JSON logs .-> PT
```

## Request flow (online)
1. **Gateway** (nginx) serves the static chatbot UI at `/ui/`, assigns/propagates `X-Request-ID`, rate-limits, and round-robins across `query-api` replicas (Docker DNS, re-resolved every 5 s). It retries another replica on connect errors or 502/503/504.
2. **query-api** takes a concurrency slot (`MAX_CONCURRENCY`; if none frees up within `QUEUE_TIMEOUT_S` it returns 503 + `Retry-After`) and checks the Redis cache.
3. **Policy routing** (`ragcommon.routing`): if the question names exactly one policy (e.g. "home", "car", "Muhafiz", "abroad"), query-api restricts retrieval to that `policy_type` (a Qdrant payload index, so no extra latency). Questions naming several policies, or just "travel", are not filtered. If the filtered top score is below `ABSTAIN_THRESHOLD`, it searches all policies instead. Switch: `POLICY_FILTER`; metric `rag_policy_routing_total{decision}`.
4. **retrieval** embeds the query through **embedding** and searches Qdrant. It round-robins across the 3 nodes and fails over to the next node on error. When reranking is on, it fetches 4×k candidates and reranks them with a cross-encoder.
5. **Abstention gate:** if there are no hits, or the top cosine score is below `ABSTAIN_THRESHOLD`, query-api answers with a fixed abstention message and never calls the LLM. That saves cost and prevents hallucination.
6. **generation** builds a numbered-excerpt prompt that requires citations and calls the LLM. Timeouts are bounded and retries use exponential backoff (`LLM_MAX_RETRIES`). It counts tokens and cost. If the LLM replies `INSUFFICIENT_CONTEXT`, that becomes a second-stage abstention.
6. The response carries the answer plus **citations** (file, policy, pages, section, score) and per-stage timings.

## Offline flow
- Each `doc_id` is the `sha256` of the file bytes. If any point with that `doc_id` already exists, the upload is a **duplicate and is skipped**. Point ids are `uuid5(doc_id, chunk_idx)`, so a retried job overwrites points instead of duplicating them.
- **Versioning:** a Redis registry maps `file → doc_id`. When a file is re-uploaded with changed content, the new version is indexed first, and only then are the old version's points deleted. The collection stays queryable throughout.
- **Scanned PDFs** (the Home, Motor and Personal Accident wordings are images) are OCR'd with RapidOCR (ONNX). RapidOCR's detector skips different whole lines at different resolutions, so each scanned page is OCR'd at 200, 300 and 400 DPI and the text boxes are fused (duplicates of the same region removed, reading order rebuilt). The extracted text is cached per `doc_id` and `EXTRACTION_VERSION` (`<doc_id>.v<N>.json`), so OCR runs once and is reused by every chunking experiment. Chunks record their extraction version; when it is bumped, ingestion re-indexes the same PDF (status `reindexed`) instead of skipping it as a duplicate, writing new chunks before deleting stale ones.
- **Chunking** is token-accurate (bge tokenizer) and structure-aware: it tracks section headings and page spans. Every chunk gets a policy/section header before embedding.
- Ingestion runs in separate containers with their own resource limits and writes to Qdrant with `wait=true`. Queries keep being served while documents are indexed.

## Scaling & resilience matrix
| Component | Scaling | Failure handling |
|---|---|---|
| gateway | single nginx (stateless, could be replicated behind host LB) | `proxy_next_upstream` across replicas |
| query-api / retrieval / embedding / generation | `--scale svc=N`, no fixed ports/names | Docker healthchecks, DNS-based LB, bounded retries, timeouts |
| Qdrant | 3 nodes, `shard_number=3`, `replication_factor=2` | client-side node failover; each shard survives one node loss |
| ingestion-worker | `--scale ingestion-worker=N` (Redis BLPOP = competing consumers) | invalid files → `failed` job + log, worker continues |
| LLM API | provider switch via env; mock for infra tests | retries on 408/429/5xx, graceful 503/429 to client |
| Redis cache | optional | cache errors are swallowed (query still served) |

## Why these choices
- **fastembed (ONNX) instead of torch:** images are about 5× smaller and start faster on CPU, which makes scaling out cheap.
- **REST plus a Redis queue:** synchronous REST keeps the online path simple to trace. The queue decouples the offline path and gives workers backpressure.
- **No keep-alive on internal clients:** every call re-resolves DNS, so traffic spreads across replicas and dead replicas drop out.
- **Two abstention stages:** a cheap retrieval-score gate, plus an LLM refusal token for cases where retrieval looks relevant but doesn't hold the answer.
