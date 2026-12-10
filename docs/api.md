# API

All external traffic goes through the gateway at `http://localhost:8081` (host port `GATEWAY_PORT`, default 8081; `gateway:8080` inside the Docker network). Every response carries an `X-Request-ID` header; send your own to correlate client logs with Loki.

The gateway also serves the chatbot UI (`frontend/`) at `/ui/` (`/` redirects there). It is a static page that calls `POST /query`, `POST /ingest/upload` and `GET /ingest/jobs/{id}` on the same origin, so it needs no CORS and no extra service.

## POST /query
Ask a question.

Request
```json
{
  "question": "Does home insurance cover theft? What conditions apply?",
  "top_k": 8,              // optional, default TOP_K (8)
  "rerank": false,         // optional, default RERANK
  "collection": null,      // optional, e.g. "policies_c256_o10" (experiments)
  "use_cache": true,       // optional
  "include_contexts": false,
  "hybrid": null,          // optional, override HYBRID (dense + BM25 fusion)
  "policy_filter": null    // optional, default POLICY_FILTER (true): restrict search to a single named policy
}
```
Response `200`
```json
{
  "request_id": "3f2a9c1e7b4d4e21",
  "answer": "Yes, under the Burglary and Housebreaking endorsement ... [1]",
  "abstained": false,
  "abstain_reason": null,
  "citations": [
    {"ref": 1, "file": "Home-Insurance-Policy-Wording.pdf", "policy": "Home Insurance Policy",
     "page_start": 12, "page_end": 12, "section": "BURGLARY AND HOUSEBREAKING ENDORSEMENT", "score": 0.81, "doc_id": "…"}
  ],
  "timings_ms": {"embed_ms": 14.2, "retrieve_ms": 9.8, "llm_ms": 812.0, "total_ms": 861.5},
  "usage": {"prompt_tokens": 1830, "completion_tokens": 142},
  "cost_usd": 0.000103,
  "policy_filter": "home",  // policy the search was restricted to, or null
  "cached": false,
  "replica": "insurance-rag-query-api-2"
}
```
Abstention (no relevant context, or the question is off-topic): `abstained: true`, `abstain_reason` is one of `no_results | low_score | llm_insufficient_context`, and `citations: []`.

Errors: `400` bad request, with the reason in `detail` (e.g. `unknown collection 'x'; available: ...`; not retried, not counted as an error in the SLO metrics) · `429` rate limited · `503` busy (backpressure; honour `Retry-After`) or an upstream service/LLM is unavailable · `502` upstream error · `422` invalid input.

## GET /health · GET /ready
`/health` is the liveness check for the replica that answers. `/ready` checks that retrieval, generation and embedding are reachable (returns `503` if any is down).

## Ingestion
| Method | Path | Description |
|---|---|---|
| POST | `/ingest/upload` (multipart `file`) | Upload a PDF. Returns `{job_id}`. It is processed asynchronously by a worker. |
| POST | `/ingest/scan` | Enqueue every PDF in the dataset directory. Body (optional): `{"chunk_size": 512, "overlap": 0.1}` |
| GET | `/ingest/jobs` | Queue depth and recent jobs |
| GET | `/ingest/jobs/{job_id}` | `status`: `queued, running, indexed, duplicate, failed` (with `error`) |

## Internal service APIs (not exposed)
- `embedding:8000` `POST /embed {"texts": [...], "kind": "query"|"passage"}` → `{vectors, dim, model, replica}`
- `retrieval:8000` `POST /retrieve {"query", "top_k", "collection", "rerank", "policy_type", "hybrid"}` → `{chunks[], top_score, mode, timings_ms}` (hybrid = dense + BM25 sparse vectors fused by RRF; `score` stays the dense cosine); `GET /collections`
- `generation:8000` `POST /generate {"question", "contexts": [...]}` → `{answer, abstained, cited, usage, cost_usd, attempts}`
- `mock-llm:8000` `POST /v1/chat/completions` (OpenAI-compatible), `POST /admin {"latency_ms", "failure_rate"}`
- All services: `GET /metrics` (Prometheus), `GET /health`
