# Technical Report: Scalable Insurance RAG System

> Skeleton. Sections marked **[TODO: measured]** are filled in from `eval/results`, `loadtest/results` and `faults/results` after the experiments run (Part B).

## 1. Problem and scope
The system answers questions about UBL Insurers policy wordings (motor, home, personal accident, domestic and international air travel): coverage, exclusions, eligibility and claim procedures. It cites its sources and abstains when the documents don't support an answer. The focus is on engineering: independent scaling, observability, reliability and measured quality.

## 2. Dataset
- Source: https://ublinsurers.com/media/policy-wordings. The snapshot date and SHA-256 of each file are in `data/manifest.json`.
- 5 PDFs and 62 pages. **20 pages are scanned images** (Home 14, Motor 3, Personal Accident 3), so their text comes from OCR.
- Data-quality issues found and handled:
  - OCR merges words together, such as `accidentalexternalmeans`. This is fixed with a camel-case split plus wordninja segmentation, with a whitelist for legal terms like *hereinafter*.
  - Repeated letterhead and address lines are filtered out.
  - The Domestic Travel PDF has a PDF-editor watermark and a garbled right-to-left Urdu text layer; both are removed.
  - Some scanned pages lose lines at the margins. This is a known limitation that affects recall on those pages.

## 3. Architecture
See `docs/architecture.md` (diagram, request flow, scaling and resilience matrix, design rationale).

## 4. Offline pipeline
Parsing, OCR cache, cleaning, structure-aware token chunking, embedding, upsert. Duplicates are prevented by hashing file content, and versioning works through a Redis registry. A Redis queue with competing workers lets ingestion run without touching the online path.
**[TODO: measured]** ingestion throughput (chunks/s) at 1, 2 and 4 workers; OCR vs cached run time.

## 5. Online pipeline
Gateway → query-api (cache, backpressure) → retrieval (embedding, Qdrant failover, optional rerank) → abstention gate → generation (prompt with numbered excerpts, citations, bounded retries) → response with citations and per-stage timings.

## 6. Evaluation
- Grid dataset: the assignment's 10 sample queries (`eval/questions_sample10.md`; 10 is the professor's minimum): 8 answerable, 1 unanswerable (spacecraft), 1 irrelevant (Bitcoin). References are verified against the PDFs.
- Also available: 56 verified questions (16 simple factual, 11 complex/conditional, 10 cross-document, 7 exclusions, 6 unanswerable, 6 irrelevant), each with a reference answer and page sources (`eval/questions.md`, `eval/verification.json`).
- Metrics: Ragas faithfulness, answer relevancy, context precision (with reference), context recall, and answer correctness. Latency comes from the API's own timing data. Abstention accuracy is reported separately.
- Judge LLM: **[TODO]** (model, provider, rate-limit notes).

### 6.1 Experiments (one factor at a time around the baseline c512/o10/k5)
| Config | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Abstention acc. | Avg latency | P95 latency |
|---|---|---|---|---|---|---|---|---|
| **[TODO: measured]** | | | | | | | | |

Discussion: **[TODO]** quality vs latency vs tokens/cost for each of chunk size, overlap, top-k and reranking.

## 7. Load testing and scalability
Workloads of 1, 10, 25, 50 and 100 users, each run against 1, 2 and 4 replicas of query-api, retrieval, embedding and generation.
- Simulated LLM (infrastructure only): **[TODO: graphs `loadtest/results/mock_scaling.png`, table]**
- Real LLM end-to-end: **[TODO]**. OpenAI rate limits: **[TODO: RPM/TPM for gpt-6-luna on this account's tier]**.
- Bottleneck analysis: **[TODO]**. The expected bottleneck is CPU-bound embedding under a mocked LLM, and LLM latency and rate limits with the real one.

## 8. Reliability and fault tolerance
| Scenario | Expected | Result |
|---|---|---|
| Embedding replica killed | traffic moves to the surviving replica | **[TODO]** |
| Qdrant node stopped | retrieval continues (RF=2) | **[TODO]** |
| LLM API unavailable | bounded retries, graceful 503 | **[TODO]** |
| Invalid document | job failed and logged, worker alive | **[TODO]** |
| Duplicate document | skipped | **[TODO]** |
| Burst of 400 concurrent requests | 429/503 backpressure, no crash | **[TODO]** |
| No relevant context | abstain | **[TODO]** |

## 9. Monitoring and alerting
The Grafana dashboard covers throughput, P50/P95/P99 latency, per-stage latency, error rate, abstention rate, cache hit ratio, requests per replica, tokens and cost, CPU and memory per service, Qdrant vectors/latency/memory, ingestion, and Loki log panels. Alerts: HighP95Latency, HighErrorRate, ServiceDown, NoHealthyReplicas, LLMApiFailures and IngestionFailures. **[TODO: screenshots]**

## 10. Limitations and improvements
- OCR quality on scanned PDFs: a better OCR engine or human-corrected text would raise recall.
- The cache only matches exact (normalised) questions. A semantic cache would raise the hit rate.
- A single nginx gateway is a single point of failure. In production it would sit behind a cloud LB or a Kubernetes ingress.
- Docker Compose has no autoscaling. Kubernetes HPA is the next step.
- Hybrid (BM25 + dense) search would likely help with exact clause and number lookups.
