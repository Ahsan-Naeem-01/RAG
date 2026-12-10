# Technical Report: Scalable Insurance RAG System

MLOps Assignment 03. All numbers below were measured on the deployed stack (Docker Desktop on Windows 11, WSL2, 6 CPUs, 10 GB RAM) between 2026-12-02 and 2026-12-10. Raw results are in `eval/results/`, `loadtest/results/` and `faults/results/`.

## 1. Problem and scope
The system answers questions about UBL Insurers policy wordings (motor, home, personal accident, domestic and international air travel): coverage, exclusions, eligibility and claim procedures. Every answer cites its source excerpts, and the system abstains when the documents don't support an answer. The focus is engineering: independently scalable services, observability, reliability and measured quality.

## 2. Dataset
- Source: https://ublinsurers.com/media/policy-wordings, snapshot 2026-12-01. File hashes are in `data/manifest.json`.
- 5 PDFs, 62 pages, about 143K characters of text after extraction.

| Document | Pages | Scanned (OCR) | Characters |
|---|---|---|---|
| Domestic Air Travel | 19 | 0 | 30,104 |
| Home | 14 | 14 | 32,680 |
| Motor (Private Car) | 3 | 3 | 16,900 |
| Personal Accident ("Muhafiz") | 3 | 3 | 9,019 |
| International Air Travel | 23 | 0 | 54,673 |

### 2.1 Data-quality problems found and fixed
- **OCR dropped whole lines.** RapidOCR's text detector skips different lines at different resolutions: at 200 DPI it found no text at all where the Personal Accident policy excludes "polo, steeplechasing, professional football, mountaineering". Each scanned page is now OCR'd at 200, 300 and 400 DPI and the text boxes are fused (duplicates of the same region removed, reading order rebuilt). Lines that another variant found but a variant lacks: 200 DPI 36, 300 DPI 27, 400 DPI 36, **fused 22**, and those 22 are mostly misreadings rather than missing lines. All five gaps found during verification are present after the fix.
- **Merged words** from OCR (`accidentalexternalmeans`) are split with a camel-case rule plus wordninja segmentation, with a whitelist for legal terms such as *hereinafter*.
- Repeated letterhead and address lines are removed. The Domestic Travel PDF also has a PDF-editor watermark and a garbled right-to-left Urdu text layer; both are removed.

### 2.2 Evaluation questions
- **Experiment set:** the assignment's 10 sample queries (section 4.1; the professor set 10 as the minimum), `eval/questions_sample10.md`: 8 answerable, 1 unanswerable (spacecraft), 1 irrelevant (Bitcoin).
- **Full verified set:** 56 questions (16 simple factual, 11 complex/conditional, 10 cross-document, 7 exclusions, 6 unanswerable, 6 irrelevant) with reference answers and page sources, `eval/questions.md`.
- **Verification:** every reference was checked against the PDF pages (rendered images for the scanned documents, since OCR text can be wrong). Result: 40 correct, 13 minor fixes, 2 wrong (one claimed jewellery is excluded from burglary cover; one missed four sports exclusions), 1 question reworded. Verdicts, issues and evidence quotes are in `eval/verification.json`, and `eval/build_questions.py` applies the corrections.

## 3. Architecture
Diagram, request flow and resilience matrix: `docs/architecture.md`. Summary:

| Service | Role | Scaling |
|---|---|---|
| gateway (nginx) | Load balancing over query-api replicas, rate limit, request IDs | 1 (host port 8081) |
| query-api | Orchestrator: cache, policy routing, abstention gate, backpressure | replicas (2 default) |
| embedding | fastembed `BAAI/bge-small-en-v1.5`, 384-d | replicas (2) |
| retrieval | Query embedding + Qdrant search with node failover, optional reranker | replicas (2) |
| generation | LLM call with bounded retries, token and cost accounting | replicas (2) |
| qdrant-1..3 | Vector store: 3 nodes, 3 shards, replication factor 2 | cluster |
| ingestion-api / ingestion-worker | Upload/scan API and Redis-queue workers | workers (2) |
| redis | Ingestion queue, document registry, answer cache | 1 |
| Prometheus, Grafana, Loki, Promtail, Alertmanager, cAdvisor | Monitoring stack, deployable on its own | 1 each |

Services talk over REST with timeouts and bounded retries (httpx + tenacity). Stateless services have no fixed container names or host ports, so `docker compose up --scale` works. API keys come only from `.env`.

**LLM.** Generation uses OpenAI `gpt-6-luna` (reasoning effort low; $0.10/$0.50 per 1M input/output tokens). The project started on Groq, but the planned Llama 3.x models had been retired there and the free tier's rate limits were too tight. `gpt-5-nano` was tried first: cheaper, but it declined cross-policy questions even when it had the right excerpts. The Ragas judge is `gpt-4.1-mini`, a non-reasoning model, because Ragas sets the temperature on every call and the reasoning models reject that.

## 4. Offline pipeline
PDF → text (native layer, or fused OCR for scanned pages) → cleaning → structure-aware token chunking (bge tokenizer; size and overlap configurable) → embedding service → Qdrant upsert with metadata (document ID, file, policy type, pages, section, chunk index, extraction version).
- **Duplicate prevention:** document ID = SHA-256 of the file. Re-uploading the same bytes is skipped (`duplicate`, about 10 ms).
- **Versioning:** a Redis registry maps file name → document ID. A new version of a file replaces the old chunks.
- **Extraction versioning:** `EXTRACTION_VERSION` (now 3) and `CHUNKING_VERSION` (now 2) are part of a document's identity. The OCR cache is `<doc_id>.v<N>.json`, and chunks carry the version, so after an extraction change the same PDF is re-indexed (`reindexed`) rather than skipped. New chunks are written before stale ones are deleted, so the document never drops out of search.
- **Online/offline separation:** ingestion runs in its own workers behind a Redis queue, and the online pipeline keeps serving throughout. Measured in section 8: during a forced re-index of all five documents, 58 of 58 queries succeeded with the correct source.
- **Measured throughput** (2 workers, OCR cached): the full corpus of 5 documents and 65 chunks indexed in 34.4 s (1.9 chunks/s, 8.7 docs/min); re-indexing took 25.7 s (2.5 chunks/s). OCR of the 20 scanned pages takes about 11 minutes once (3 resolutions per page) and is cached. Scaling across 1/2/4 workers was not measured.

## 5. Online pipeline
gateway → query-api (Redis cache, concurrency limit with fast 503) → **policy routing** → retrieval (query embedding, Qdrant search with failover, optional reranker) → **abstention gate** → generation (numbered excerpts, required citations, bounded retries) → answer with citations and per-stage timings.

- **Abstention, two stages.** (1) If the top retrieval score is below `ABSTAIN_THRESHOLD`, answer with a fixed message without calling the LLM. The threshold of 0.60 was set from the 56 questions: off-topic questions score at most 0.52 and answerable ones at least 0.69. (2) In-domain unanswerable questions score 0.65–0.76, inside the answerable range, so the prompt tells the LLM to reply `INSUFFICIENT_CONTEXT`. Some models decline in prose ("The excerpts do not specify…"); replies of at most 300 characters that open that way are also treated as declines, with no real answer mis-flagged in a 56-question re-run.
- **Partial answers.** The prompt asks the model to answer the parts of a question the excerpts cover instead of declining a whole multi-policy question. Since prompt v2 (section 6.7), the first sentence answers directly, and a missing item is stated once, as a fact about the policy, not as a remark about "the excerpts".
- **Hybrid retrieval.** Each chunk has a dense vector and a BM25 sparse vector, and Qdrant applies IDF. The two ranked lists are fused by reciprocal rank (top-8). Exact policy terms such as "flood", "passport" and "deductible" now count, and the dense cosine is still what the abstention gate checks.
- **Policy routing.** The five policies share vocabulary ("exclusions", "claims"), so pure vector search often returned the right topic from the wrong policy: "home insurance exclusions" got 4 Air Travel chunks. When a question names exactly one policy ("home", "car", "Muhafiz", "abroad"…), retrieval is filtered to that policy's chunks, using a Qdrant payload index. On the 44 answerable questions: applied to 34, never to a cross-policy question; chunks from the right policy rose from 192 to 215 of 220; mean rank of the first correct chunk improved from 1.62 to 1.43. Added latency is effectively none: 24 µs for detection, and the Qdrant search went from 5.3 to 4.8 ms. If the filtered search scores below the threshold, it falls back to all policies.
- **Context cap.** Excerpts in the prompt are capped at `CONTEXT_MAX_CHARS` (30,000), enough for top-10 512-token chunks or top-5 1,024-token chunks.

## 6. Evaluation

### 6.1 Method
- Runner: `eval/run_ragas.py` in the `evaluator` container queries the live gateway with 4 parallel workers, cache off and contexts returned.
- Ragas 0.2.10 metrics on the answerable questions: faithfulness, answer relevancy, context precision (with reference), context recall and answer correctness. The judge is `gpt-4.1-mini`; judge calls, tokens and cost are recorded per configuration.
- Abstention accuracy and false-abstention rate are computed directly, without the judge, on the unanswerable/irrelevant and answerable questions respectively.
- Latency is the API's own instrumentation (`timings_ms.total_ms`).

### 6.2 Results (10 sample queries; one factor varied at a time around the baseline: 512 tokens, 10% overlap, top-5, no reranker)

| Config | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Abstention | Avg latency | P95 latency | Prompt tokens |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.882 | 0.392 | 0.557 | 0.580 | 0.591 | 1.00 | 2.49 s | 3.63 s | 2,676 |
| chunk 256 | 0.896 | 0.304 | 0.460 | 0.660 | 0.586 | 1.00 | 1.85 s | 2.55 s | 1,406 |
| chunk 1024 | **0.968** | 0.616 | **0.727** | 0.743 | 0.553 | 1.00 | 2.05 s | 2.86 s | 4,646 |
| overlap 0% | 0.758 | 0.381 | 0.623 | 0.602 | 0.508 | 1.00 (1 false decline) | 1.83 s | 2.57 s | 2,624 |
| overlap 20% | 0.950 | **0.620** | 0.692 | 0.631 | 0.557 | 1.00 | 1.98 s | 2.56 s | 2,631 |
| top-k 3 | 0.901 | 0.523 | 0.562 | 0.501 | 0.535 | 1.00 | **1.49 s** | **2.23 s** | 1,703 |
| top-k 10 | 0.856 | 0.406 | 0.561 | **0.899** | **0.646** | 1.00 | 1.94 s | 2.93 s | 4,743 |
| reranker | 0.900 | 0.514 | 0.696 | 0.692 | 0.549 | 1.00 | 28.3 s | 41.3 s | 2,656 |

Plot: `eval/results/experiments.png`. Cost of the grid: judge $1.09, generation $0.03.

### 6.3 Discussion
- **Top-k is the clearest lever.** Top-10 has the best context recall (0.90) and answer correctness (0.65) for 77% more prompt tokens. At $0.10 per 1M input tokens that is about $0.0002 more per query, so it is worth it. Top-3 is the fastest configuration but loses the most recall (0.50).
- **Chunk size trades precision for coverage.** 1,024-token chunks give the cleanest context (faithfulness 0.97, precision 0.73). 256-token chunks have the lowest precision (0.46) and the fewest tokens.
- **Overlap matters.** No overlap is the weakest configuration (faithfulness 0.76 and one wrongly declined question); 20% overlap is among the best.
- **The reranker is not worth it on CPU.** It raises precision (0.70 vs 0.56), but the cross-encoder takes about 13 s to score 20 candidates on a 1-CPU retrieval container, and 28 s on average under the evaluator's concurrent load.
- **Abstention was perfect in every configuration.** The spacecraft and Bitcoin questions were declined, by the LLM and by the score threshold respectively.
- **Caveats.** With 8 answerable questions, each one is 12.5% of an average, so differences under about 0.1 are within noise. The baseline's relevancy moved from 0.52 to 0.39 between two runs once all five chunks reached the prompt. Ragas also scores answer relevancy 0 for answers it judges non-committal, which includes honest "the excerpts do not cover X" caveats; four of the eight baseline answers (SF02, CC03, XD01, XD02) score 0 for this reason, which pulls relevancy down across all configurations.
- **Recommended configuration (first grid):** 512-token chunks with 20% overlap and top-10. Not run as a combination; this follows from the one-factor results above. Superseded by section 6.7 (hybrid retrieval, top-8).

### 6.4 Bugs the evaluation exposed
1. The prompt originally capped excerpts at 12,000 characters, so the LLM saw only 4 of 5 chunks at baseline, 2 of 5 with 1,024-token chunks, and 4 of 9 at top-10, while Ragas scored all of them. That made the first grid run invalid (archived in `eval/results/grid_v1_capped/`); the cap is now 30,000.
2. The reranker tried to download its pre-installed model from HuggingFace at startup and failed on this network (HTTP 503). Embedding and retrieval now run with `HF_HUB_OFFLINE=1`.

### 6.5 Results on the full 56-question set (direct answers, no Ragas)
Before policy routing and the OCR fix, 39 of 44 answerable questions were answered. After both (and after verification reworded CC03): **41 of 44** answered (`eval/results/answers_20261206_214138.jsonl`), with all 12 unanswerable and irrelevant questions declined. The three still declined (SF05, SF07, SF14) have their answer in a single line inside a 2,600-character definitions chunk that ranks 7th–11th; smaller chunks or top-10 retrieval address this.

### 6.6 Regression gate
`.github/workflows/ci.yml` runs the baseline evaluation on demand and `eval/check_regression.py` fails the build if a metric drops below `eval/thresholds.json`. Thresholds are about 0.1 below the measured baseline (the noise level of an 8-question set): faithfulness 0.75, answer relevancy 0.30, context recall 0.45, answer correctness 0.45, abstention accuracy 1.0.

### 6.7 Second grid: answer prompt, evaluation fixes and hybrid retrieval (2026-12-10)
An analysis of the first grid found three causes of lost points (details in `PROGRESS.md`):
1. **Answer wording.** 27 of the 64 relevancy scores were exactly 0. Ragas 0.2.10 multiplies relevancy by 0 when its judge calls an answer noncommittal, and 24 of those answers opened with "The excerpts do not…" (prompt rule 3). The ~200-word cap also cut list answers short of the references, while the "mention exclusions" rule added claims nobody asked for.
2. **Retrieval.** Dense-only bge-small often ranked the answer chunk 3rd or lower. On the 44 answerable questions, an offline benchmark with no LLM calls (gold pages plus a word-overlap proxy for context recall) gave dense MRR 0.80 and proxy recall@5 0.82. Fusing BM25 with dense gave 0.88 and 0.91.
3. **Evaluation harness.** Ragas received chunk text without the source header (policy, file, page, section) that the LLM saw, and relevancy used strictness 1.

**Changes.**
- **Prompt v2** (`PROMPT_VERSION=2`; v1 is kept for comparison). The first sentence answers the question, and list questions are answered completely. The answer adds nothing unasked and never talks about "the excerpts". A missing item is stated once, as a fact about the policy. `LLM_MAX_TOKENS` 600 → 1,500, because it also counts reasoning tokens.
- **Evaluation contexts** now include the source header the LLM saw. Ragas strictness is back to its default of 3.
- **Hybrid retrieval.**
  - Each chunk also gets a BM25 sparse vector (`ragcommon.sparse`, pure Python), and Qdrant applies IDF.
  - Dense and BM25 results are fused by reciprocal rank (k = 60) in collection `policies_c512_o10_hy`.
  - `score` stays the dense cosine, so the abstention threshold is unchanged. Default `TOP_K` 5 → 8.
- **Reranker** now runs with `threads=1`. Under the 1-CPU limit, 20 candidates took 12–17 s with onnxruntime's default threads and 5–6 s with one thread.

**Results** (same 10 sample queries, same judge; `eval/results/grid_v2_sample10/`):

| Config | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Abstention | Avg latency | Prompt tokens |
|---|---|---|---|---|---|---|---|---|
| first grid baseline (prompt v1, dense, top-5) | 0.882 | 0.392 | 0.557 | 0.580 | 0.591 | 1.00 | 2.49 s | 2,676 |
| prompt v2, dense, top-5 | 0.914 | 0.676 | 0.659 | **0.811** | 0.653 | 1.00 | 7.83 s | 2,810 |
| prompt v2, hybrid, top-5 | 0.925 | **0.771** | **0.673** | 0.670 | 0.632 | 1.00 | 3.95 s | 2,820 |
| **prompt v2, hybrid, top-8** | 0.952 | 0.762 | 0.663 | 0.757 | **0.783** | 1.00 | 4.12 s | 4,237 |
| prompt v2, dense, top-8 | **0.969** | 0.675 | 0.610 | 0.850 | 0.678 | 1.00 | 5.31 s | 4,218 |

- **Relevancy.** It rose from 0.39 to 0.68–0.77, and zero scores fell from 27 of 64 to 6 of 32. CC03 is still 0 in every config: the correct answer has to open with "The motor policy does not list specific claim documents", and the judge reads that as noncommittal. XD01 is 0 with dense retrieval only. Hybrid search brings in the international chunks, and then the comparison is answered (0.91–0.93).
- **Correctness.** Hybrid top-8 is best at 0.78, against 0.68 for dense top-8 and 0.59 in the first grid, with gains on SF02, XD02 and SF01. Dense top-8 has the best faithfulness and recall but weaker correctness on EX01 and XD02.
- **Recommended configuration: hybrid, top-8, 512-token chunks** (now the default).
- **Latency.** The higher latencies are OpenAI's, not the pipeline's. Median LLM time was 2.5 s in the first grid and 3.5–7.5 s on this run, with the same answer length (~145 completion tokens). Hybrid retrieval itself adds about 6 ms (median 15 ms vs 9 ms).
- **Caveats.**
  - Recall and precision moved with retrieval unchanged (dense top-5: recall 0.58 → 0.81), so part of the gain is the evaluation fix (headed contexts, strictness 3), not the system.
  - With 8 answerable questions, differences below ~0.1 are noise. Hybrid top-5 recall (0.67) came out below dense top-5 (0.81), which contradicts the offline benchmark.
  - Prompt v2 was not run with the old evaluation settings, so the prompt and evaluation effects are not separated.

### 6.8 Heading-aware chunking and table rows (2026-12-10)
**Problems.**
- The heading detector only recognised ALL-CAPS lines. The travel policies' benefit titles ("1) Medical expenses and Hospitalization abroad", "8) Loss of Passport:") were therefore missed, and 14 of 24 International chunks carried the label "CONDITIONS AND LIMITATIONS FOR DELAYED DEPARTURE".
- Tables were flattened one cell per line, so the COVID-19 premium table became a column of loose numbers.

**Changes.**
- **Headings** (`parsing.is_heading`). Numbered titles and short "Title:" lines now count as headings; sentences ending in a colon do not.
- **Chunking** (`CHUNKING_VERSION = 2`).
  - A heading starts a new chunk once the current chunk is at least 80% of the chunk size, and no overlap is carried across that break.
  - A chunk's label lists every section it covers (`Serious illness / Injury / Cover trip`).
- **Tables** (`EXTRACTION_VERSION = 3`).
  - On pages with a text layer, the words inside each table PyMuPDF detects are regrouped into visual rows, with ` | ` between cells.
  - Example row: "Loss of one eye | 50%".
  - Scanned pages reuse their cached OCR, so nothing is re-OCR'd.
- **Re-indexing.** Ingestion re-indexes a document when its stored extraction or chunking version is older. It then deletes leftover chunks by `chunk_idx`.

**Minimum fill.** The fill before a heading may close a chunk was chosen with the offline retrieval benchmark: hybrid search, word-overlap proxy for context recall at top-8, 44 answerable questions / 8 sample questions.

| Chunking | Chunks | Mean tokens | MRR (44) | Recall@8 proxy (44) | Recall@8 proxy (8) |
|---|---|---|---|---|---|
| v1 (current) | 65 | 504 | 0.877 | 0.946 | 0.859 |
| v2, fill 0.35 | 89 | 364 | 0.892 | 0.935 | 0.714 |
| v2, fill 0.60 | 71 | 460 | 0.877 | 0.915 | 0.764 |
| **v2, fill 0.80** | 66 | 499 | 0.866 | **0.973** | **0.882** |

A low fill ranks better but makes smaller chunks, and 8 of them cover less of a long reference.

**Ragas, 10 sample queries, hybrid top-8** (`eval/results/grid_v3_sample10/`):

| Chunking | Faithfulness | Relevancy | Precision | Recall | Correctness |
|---|---|---|---|---|---|
| v1 | 0.952 | 0.762 | 0.663 | 0.757 | 0.783 |
| v2, fill 0.80 | 0.938 | 0.764 | 0.622 | 0.756 | 0.681 |

- **No measurable Ragas gain.** The differences are within the judge's noise. SF01 received almost the same one-sentence answer from both collections ("Yes. The motor policy covers loss of or damage to the car… caused by flood [1]"), yet scored correctness 0.96 vs 0.71 and faithfulness 1.0 vs 0.5. Per-question recall was equal or higher for 7 of 8 questions.
- **Where it does help: table questions.** "What COVID-19 premium applies for a 14-day international trip with a USD 50,000 medical limit?" is now answered correctly (PKR 1,973.25). With v1 chunks the model said the policy lists no 14-day rate.

## 7. Load testing and scalability
Locust (`loadtest/run_matrix.py`), 60 s per cell, think time 0.5–1.5 s per user, cache off. query-api, retrieval, embedding and generation were scaled together to 1, 2 and 4 replicas. CPU and memory were sampled from `docker stats` during each run.

### 7.1 Simulated LLM (infrastructure only; mock LLM, 800 ms per answer)
15 runs, 15,944 requests, **0 errors**. Graphs: `loadtest/results/mock_scaling.png`, `mock_cpu_by_service.png`.

| Users | 1 replica: req/s · p95 | 2 replicas: req/s · p95 | 4 replicas: req/s · p95 |
|---|---|---|---|
| 1 | 0.56 · 1.1 s | 0.56 · 1.2 s | 0.60 · 1.1 s |
| 10 | 5.59 · 1.1 s | 5.61 · 1.1 s | 5.56 · 1.1 s |
| 25 | 12.87 · 1.2 s | 13.70 · 1.2 s | 13.87 · 1.2 s |
| 50 | 26.46 · 1.2 s | 27.27 · 1.2 s | 26.82 · 1.2 s |
| 100 | 34.90 · **2.3 s** | **47.40** · 1.6 s | 46.94 · 1.6 s |

- **Bottleneck: the embedding service.** At 100 users with 1 replica it runs at 96% of its one-core limit, latency doubles and throughput caps at 35 req/s. A second replica removes the bottleneck: +36% throughput and 30% lower p95.
- **4 replicas add nothing here** because of the workload, not the system: 100 users each waiting about 1 s plus about 1 s per response cannot exceed roughly 50 req/s, and embedding was at only 58% per replica. Showing a gain from 4 replicas needs more users (an open-loop workload).
- Below 50 users, throughput grows linearly and p95 stays at 1.1–1.2 s, which is mostly the mock LLM's 800 ms.
- Total memory: about 3.1 GiB (1 replica), 3.6 GiB (2) and 4.6 GiB (4).

### 7.2 Real LLM end-to-end (gpt-6-luna, 2 replicas)
839 requests, **0 errors**, cost at most $0.25 (list price, see 7.5). Graphs: `loadtest/results/real_scaling.png`.

| Users | req/s | p50 | p95 | p99 |
|---|---|---|---|---|
| 1 | 0.37 | 1.8 s | 2.6 s | 3.3 s |
| 10 | 3.97 | 1.4 s | 2.5 s | 2.7 s |
| 25 | 9.86 | 1.4 s | 2.6 s | 3.2 s |

Latency stays flat as load grows, because the LLM call dominates (embedding was at 27% CPU at 25 users).

### 7.3 External LLM rate limits
Read from OpenAI response headers on 2026-12-07 for this account: `gpt-6-luna` and `gpt-4.1-mini` each allow **5,000 requests and 2,000,000 tokens per minute**. At about 2,700 tokens per query, the token limit caps real traffic at about 740 queries per minute (about 12/s), so the real-LLM test stopped at 25 users; 50–100 real users would get HTTP 429. Earlier, on Groq's free tier, the limit was about 8,000 tokens per minute, fewer than three queries a minute.

### 7.4 Realistic users (real LLM, 10–15 s think time)
Same setup as 7.2 (2 replicas, 60 s per level, cache off), but each user waits 10–15 s between questions, like a person reading the answer. 724 requests, **0 errors**, 4 LLM retries, cost about $0.06 (list price $0.24, see 7.5). Results: `loadtest/results/real_think10-15_matrix.csv`; graph: `loadtest/results/real_think10-15_results.png` (`loadtest/plot_realistic.py`).

| Scenario | Users | Requests | req/s | p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| Baseline | 1 | 4 | 0.08 | 2.6 s | 3.0 s | 3.0 s |
| Light | 10 | 41 | 0.72 | 1.9 s | 4.1 s | 5.4 s |
| Moderate | 25 | 103 | 1.75 | 2.2 s | 4.0 s | 5.4 s |
| High | 50 | 206 | 3.51 | 2.1 s | 4.1 s | 5.5 s |
| Peak | 100 | 370 | 6.37 | 2.6 s | **9.3 s** | 11.0 s |

- Up to 50 users, latency is flat (p95 about 4 s).
- At 100 users p95 rises to 9.3 s. The slowdown is in the OpenAI call itself: generation's own LLM latency went from p95 4.1 s at 50 users to 8.8 s at 100. Our services were nearly idle (embedding below 20% CPU) and query-api never rejected a request. At about 6.4 req/s the test used roughly 1.1M of the 2M tokens per minute, so this was not the rate limit; OpenAI simply responds more slowly at that volume. Latency was worst in the first 20 s, when all 100 users started within 5 s and asked at once.
- Baseline has only 4 requests, so its percentiles are not reliable.

### 7.5 Cost accounting and prompt caching
OpenAI caches long prompt prefixes automatically and bills cached input tokens at a discount: gpt-6-luna $0.01 instead of $0.10 per 1M, and the gpt-4.1-mini judge $0.10 instead of $0.40 (OpenAI API pricing page, 2026-12-10). Until 2026-12-10 the generation service priced every prompt token at the full rate, so the costs in 7.1–7.4 and the eval tables are **upper bounds**. The load tests repeat the same ~66 questions, and retrieval is deterministic, so almost every prompt is identical to an earlier one: the 7.4 run's 2.08M prompt tokens cost $0.21 at list price but only about $0.02 if cached, and the OpenAI dashboard showed about $0.06 for the whole run. The service now reads `prompt_tokens_details.cached_tokens` from each response and prices those tokens at `LLM_PRICE_CACHED_INPUT_PER_M` (judge: `JUDGE_PRICE_CACHED_INPUT_PER_M`); cached tokens are also logged and exported as `rag_llm_tokens_total{type="prompt_cached"}`. A repeated question now records about $0.00015 instead of $0.00041. Real users repeat themselves less than the test does, so for capacity planning the list price remains the safe estimate.

## 8. Reliability and fault tolerance
`faults/run_faults.py`; results in `faults/results/faults_20261207-054517.json`, plus the ingestion scenario in `faults/results/faults_20261210-213955.json` (all 8 scenarios re-run and passing). Scenarios that don't need a real LLM use the mock. The script restores the stack afterwards even if a scenario fails.

| Scenario | Expected | Result |
|---|---|---|
| Embedding replica killed under traffic | Traffic moves to the surviving replica | **PASS**: 55/55 requests OK |
| Qdrant node (qdrant-3) stopped under traffic | Retrieval continues (RF=2) | **PASS**: 33/33 OK |
| LLM API unavailable (100% failures) | Bounded retries, graceful error | **PASS**: 4 retries, then 502 "generation unavailable; please retry later" after 6.3 s |
| Invalid document (non-PDF, corrupt PDF) | Job fails and is logged; worker survives | **PASS**: both `failed` with a clear error; both workers still running |
| Duplicate document | Not re-indexed | **PASS**: `duplicate` |
| 400 concurrent requests | Served, or rejected fast with 429/503; no crash | **PASS**: all 400 answered in 22.8 s; healthy afterwards |
| No relevant context | Abstain | **PASS**: 4/4 declined (2 by the threshold, 2 by the LLM) |
| Ingestion under traffic (section 5.1) | Queries keep succeeding, with the right source, while documents are re-indexed | **PASS**: forced re-index of all 5 documents (66 chunks, 45.9 s) in the live collection while 2 questions alternated, one for a Motor clause and one for an International clause. During the re-index: 58/58 OK, 0 abstentions, 0 answers citing the wrong document. Median/p95 latency 0.63/0.86 s, vs 0.59/0.92 s before and 0.53/0.73 s after |

Notes: the ingestion scenario uses `ingestion-cli --force`, which re-indexes documents that are already up to date. Chunks are overwritten in place (deterministic point IDs), and leftovers are deleted only afterwards, so the documents being queried never leave the index. The embedding service is shared by both pipelines, so the small latency rise during the re-index is query embeddings queuing behind batch embedding. The duplicate upload was of a PDF already indexed by the initial scan, which itself showed `indexed` and then `duplicate`. The 400-request burst stayed within capacity, so the 429/503 backpressure paths (nginx `limit_req`/`limit_conn`, query-api's concurrency limit) were not triggered by this test.

## 9. Monitoring, logging and alerting
- **Grafana** (`monitoring/grafana/dashboards/rag-overview.json`, generated by `scripts/build_dashboard.py`): throughput; P50/P95/P99 latency; per-stage latency and errors; error, abstention and cache-hit rates; requests per replica; tokens, cost and LLM calls; CPU and memory per service (cAdvisor); Qdrant vectors, latency and memory; ingestion; Loki log panels. All 26 data panels were checked to return data.
- **cAdvisor** had to be upgraded to v0.57.0: v0.49.1 cannot read Docker 29's containerd image store and saw no containers.
- **Logs:** JSON lines with timestamp, service, level, request ID, timings, document IDs and errors. One request ID can be followed through gateway → query-api → embedding → retrieval → generation in Loki. API keys are redacted, and none appeared in the logs.
- **Alerts** (Prometheus → Alertmanager): HighP95Latency, HighErrorRate, ServiceDown, NoHealthyReplicas, LLMApiFailures, IngestionFailures. Each was triggered on purpose (`faults/alert_test.py`). Time to firing in Alertmanager: NoHealthyReplicas 32 s, ServiceDown 74 s, HighP95Latency 136 s, LLMApiFailures 178 s, HighErrorRate 178 s, IngestionFailures 20 s. The last needed a fix: a new counter series starts at 1, so `increase()` reported 0.
- **Screenshots** (`docs/screenshots/`, taken 2026-12-07 during a 4-minute run of 420 real queries with 3 clients, 0 errors; every third request allowed to use the cache):

![Grafana: query traffic, SLOs and pipeline stages](screenshots/grafana_overview.png)
*Throughput, latency percentiles, error, abstention and cache-hit rates, stage latency, and requests spread evenly across the 2 replicas of each service.*

![Grafana: LLM usage, cost and container resources](screenshots/grafana_llm_resources.png)
*Tokens, estimated cost and LLM latency (gpt-6-luna), and per-service CPU and memory from cAdvisor. The cost counter is cumulative since the generation containers last started.*

![Grafana: Qdrant and offline ingestion](screenshots/grafana_qdrant_ingestion.png)
*Vectors per Qdrant node, REST latency and memory; ingestion documents by status and failures.*

![Loki: structured query-api logs](screenshots/loki_query_api_logs.png)
*JSON log lines with `request_id`, outcome (answered, or abstained with a reason) and retrieved document IDs.*

![Prometheus alert rules](screenshots/prometheus_alerts.png)
![Alertmanager: ServiceDown firing](screenshots/alertmanager_firing.png)
*`qdrant-3` was stopped on purpose: ServiceDown fired and reached Alertmanager; HighP95Latency was pending at the same time because of real-LLM latency. The node was restarted afterwards.*

![Qdrant cluster state](screenshots/qdrant_cluster.png)
*Rendered from the live `/cluster` and `/collections/<name>/cluster` API responses after qdrant-3 rejoined: 3 peers, and every collection has 3 shards with 2 active replicas each on different nodes.*
- **Live URL:** https://scarletwheat733.grafana.net/public-dashboards/5c2b7d20cfd94c69ba2d3a9ea01c0f48 (Grafana Cloud public dashboard "Insurance RAG - Overview", read-only, no login). Metrics and logs are forwarded by Grafana Alloy (`monitoring/alloy/config.alloy`, compose profile `cloud`); setup in `docs/grafana-cloud.md`.

## 10. Bonus features implemented
- **Redis caching** of answers (normalised question + configuration as key).
- **Reranking** (cross-encoder, optional per request) and **policy-filtered retrieval**.
- **Document versioning and incremental indexing**: per-file version registry, content-hash dedupe, extraction versioning with automatic re-indexing.
- **CI with an automated RAG regression gate** (section 6.6).

## 11. Limitations and improvements
**Addressed during the project** (sections 6.7, 6.8):
- **Relevancy vs caveats.** Prompt v2 answers first and states a missing item as a fact about the policy, not as a remark about "the excerpts". Zero relevancy scores fell from 27 of 64 to 6 of 32.
- **Long definition chunks.** Hybrid (BM25 + dense) search and heading-aware chunking now retrieve facts stated in one line of a long section. Example: the International medical-expenses benefit, which dense search alone never ranked in the top 5.
- **Tables** are extracted row by row, so amounts stay next to what they pay for.
- **Reranker latency** fell from 12–17 s to 5–6 s for 20 candidates (`threads=1`). That is still too slow to enable on 1 CPU, and hybrid search reaches similar ranking quality in about 6 ms.

**Remaining:**
- **Small evaluation set.** The Ragas grids use 8 answerable questions, so differences under ~0.1 are noise (SF01 scored correctness 0.96 vs 0.71 on near-identical answers). The 44 verified answerable questions were not scored with Ragas, which would cost about $0.75 per configuration.
- **Prompt and evaluation effects not separated.** Prompt v2 was never run under the old evaluation settings, so part of the section 6.7 gain is the evaluation fix.
- **Noncommittal scoring.** CC03 still scores relevancy 0 in every configuration. Its correct answer must say the policy lists no claim documents, and the Ragas judge reads that as noncommittal. A custom relevancy metric would separate honest gaps from evasion.
- **Cross-document comparisons** (XD01, XD02) need the relevant sections of several policies at once. One retrieval per policy or aspect (query decomposition) would cover them better than a single top-8.
- **OCR** is still imperfect, with misread characters and glued words on scanned pages. Human-corrected text or a stronger OCR model would raise recall further.
- **Shared embedding service.** Ingestion and queries use the same embedding replicas: during a full re-index, median query latency rose from 0.59 to 0.63 s. A separate embedding pool for ingestion would isolate them.
- **Exact-match cache.** A semantic cache would raise the hit rate.
- **Single nginx gateway** is a single point of failure. In production it would sit behind a cloud load balancer or a Kubernetes ingress.
- **No autoscaling** in Docker Compose. Kubernetes with horizontal pod autoscaling is the next step.
- **Not measured:** ingestion scaling across 1/2/4 workers, and load beyond 100 users (needed to show gains from 4 replicas).
