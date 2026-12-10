# Scalable Insurance RAG System (RAGOps)

A production-style Retrieval-Augmented Generation system that answers questions about **UBL Insurers policy wordings**
(motor, home, personal accident, domestic and international air travel). It has separately deployable offline (ingestion) and online (query) pipelines sharing a 3-node
Qdrant cluster, plus horizontally scalable microservices, full observability (Prometheus, Grafana, Loki, Alertmanager), automated Ragas evaluation, Locust load testing and fault-injection tests.

> MLOps Assignment 03 · Technical report: [docs/Technical_Report.pdf](docs/Technical_Report.pdf) ([Markdown](docs/report.md)) · Architecture diagram: [docs/architecture.md](docs/architecture.md) · Live dashboard: https://scarletwheat733.grafana.net/public-dashboards/5c2b7d20cfd94c69ba2d3a9ea01c0f48

**Contents:** [Stack](#stack) · [Repository layout](#repository-layout) · [Installation](#installation) · [Deployment](#deployment) · [API documentation](#api-documentation) · [Dataset](#dataset) · [Evaluation questions and reference answers](#evaluation-questions-and-reference-answers) · [Running the evaluation](#running-the-evaluation) · [Load testing](#load-testing) · [Fault tolerance](#fault-tolerance) · [Tests](#tests) · [Security](#security)

## Stack
| Component | Technology |
|---|---|
| Vector DB | Qdrant v1.12: 3-node cluster, 3 shards × replication factor 2 |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d) via fastembed/ONNX, CPU |
| Retrieval | Hybrid: dense vectors + BM25 sparse vectors fused by reciprocal rank (top-8), policy routing, optional cross-encoder reranker |
| LLM | OpenAI `gpt-6-luna`, reasoning effort low; Ragas judge `gpt-4.1-mini` (Groq or Gemini via env; `mock-llm` for infra tests) |
| API | FastAPI microservices behind an nginx gateway |
| Orchestration | Docker Compose (`--scale` for replicas) |
| Monitoring | Prometheus, Grafana, Alertmanager, cAdvisor, redis-exporter; Grafana Cloud for the live URL |
| Logging | Structured JSON logs → Promtail → Loki |
| Load testing | Locust |
| Evaluation | Ragas (faithfulness, answer relevancy, context precision and recall, answer correctness) |
| Cache / queue | Redis (answer cache and ingestion job queue) |

## Repository layout
```
common/ragcommon/     shared library: config, JSON logging, metrics, parsing+OCR, chunking, BM25 sparse vectors, prompts, qdrant, http retries
services/embedding    POST /embed          (stateless, scalable)
services/retrieval    POST /retrieve       (query embed → hybrid Qdrant search w/ node failover → optional rerank)
services/generation   POST /generate       (LLM call, bounded retries, tokens + cost)
services/query-api    POST /query          (orchestrator: cache → retrieval → abstain gate → generation → citations)
services/ingestion    api (/ingest/*), worker (Redis queue consumer), cli (experiment collections, --force re-index)
services/mock-llm     OpenAI-compatible simulated LLM (configurable latency / failure rate)
gateway/nginx.conf    load balancer, rate limiting, request-id; serves the chatbot UI
frontend/             chatbot UI (plain HTML/CSS/JS, no build step): chat with citations, sample questions, PDF upload
monitoring/           prometheus, alert rules, alertmanager, grafana provisioning + dashboard, loki, promtail, alloy
data/raw              dataset snapshot (5 PDFs)   data/extracted  cached OCR/text   data/manifest.json
eval/                 questions (56 + 10 sample), Ragas runner, experiment grid, results
loadtest/             locustfile, scaling matrix runner, plots, results
faults/               fault-injection scenarios + results
scripts/              text extraction, chunk report, dashboard generator, collection builder, README generator
docs/                 technical report (PDF + Markdown), architecture, API, Grafana Cloud setup, screenshots
tests/                unit tests (pytest)
```

## Installation
**Requirements**
- Docker Desktop (Windows/macOS, WSL2 backend on Windows) or Docker Engine with the Compose v2 plugin (Linux).
  Give Docker **≥ 8 GB RAM**; 10 GB is recommended for 4-replica load tests. On Windows, set this in `%UserProfile%\.wslconfig`: `[wsl2] memory=10GB processors=6`.
- An OpenAI API key (https://platform.openai.com/api-keys). Groq or Gemini also work via `LLM_PROVIDER`.
- Optional for host-side scripts: Python 3.11+ (`pip install httpx matplotlib pandas` for the load/fault scripts and plots).

**Steps**
```bash
git clone https://github.com/Ahsan-Naeem-01/RAG.git
cd RAG
cp .env.example .env          # set OPENAI_API_KEY (and GRAFANA_ADMIN_PASSWORD); keys are only ever read from .env
```
All other settings have working defaults in `.env.example` (model, `TOP_K=8`, `HYBRID=true`, chunk size 512, 10% overlap, abstention threshold 0.60, replica counts, LLM prices).

## Deployment
```bash
docker compose up --build -d  # first build downloads models (~5-10 min); starts the app and the monitoring stack
docker compose ps             # every service should be healthy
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
| https://scarletwheat733.grafana.net/public-dashboards/5c2b7d20cfd94c69ba2d3a9ea01c0f48 | Live public copy of that dashboard on Grafana Cloud (metrics and Loki logs; needs the `cloud` profile running) |
| http://localhost:9090 | Prometheus (targets, alert rules) |
| http://localhost:9093 | Alertmanager |
| http://localhost:6333/dashboard | Qdrant cluster UI |

The gateway listens on host port `GATEWAY_PORT` (default 8081). Live dashboard: metrics and logs are copied to Grafana Cloud by an opt-in Alloy container (`docker compose --profile cloud up -d alloy`); setup in [docs/grafana-cloud.md](docs/grafana-cloud.md).

**Scaling.** Stateless services have no fixed container names or host ports, so they scale directly:
```bash
docker compose up -d --scale query-api=4 --scale retrieval=4 --scale embedding=4 --scale generation=4
docker compose up -d --scale ingestion-worker=4
```
Or set `QUERY_API_REPLICAS`, `EMBEDDING_REPLICAS` and the other `*_REPLICAS` variables in `.env`. Nginx and the internal clients re-resolve Docker DNS, so new replicas get traffic within seconds. Prometheus discovers every replica through DNS service discovery.

**Re-indexing.** A changed PDF (new bytes) replaces its old version automatically. To rebuild the default collection in place, for example after changing chunking: `docker compose --profile tools run --rm ingestion-cli --force`. Documents stay searchable throughout (measured in the fault tests).

## API documentation
All external traffic goes through the gateway at `http://localhost:8081`. Every response carries an `X-Request-ID` header; send your own to correlate client logs with Loki. Interactive docs: http://localhost:8081/docs.

### `POST /query`: ask a question
Request (only `question` is required):
```json
{
  "question": "Does home insurance cover theft? What conditions apply?",
  "top_k": 8,
  "rerank": false,
  "hybrid": null,
  "collection": null,
  "policy_filter": null,
  "use_cache": true,
  "include_contexts": false
}
```
| Field | Default | Meaning |
|---|---|---|
| `question` | required | 1–2,000 characters |
| `top_k` | `TOP_K` (8) | Excerpts retrieved and given to the LLM (1–20) |
| `rerank` | `RERANK` (false) | Rerank candidates with a cross-encoder |
| `hybrid` | `HYBRID` (true) | Dense + BM25 fusion; needs a collection built with sparse vectors |
| `collection` | default collection | Search another Qdrant collection (experiments); unknown names return `400` |
| `policy_filter` | `POLICY_FILTER` (true) | Restrict search to the one policy a question names ("car", "home", "Muhafiz"…) |
| `use_cache` | true | Serve and store answers in the Redis cache |
| `include_contexts` | false | Also return the excerpts as the LLM saw them (used by evaluation) |

Response `200`:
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
  "usage": {"prompt_tokens": 1830, "cached_tokens": 0, "completion_tokens": 142},
  "cost_usd": 0.000103,
  "policy_filter": "home",
  "cached": false,
  "replica": "insurance-rag-query-api-2"
}
```
`[n]` markers in `answer` refer to `citations[].ref`. When there is no relevant context or the question is off-topic, the response has `abstained: true`, `abstain_reason` = `no_results`, `low_score` or `llm_insufficient_context`, and `citations: []`.

| Status | Meaning |
|---|---|
| `400` | Bad request, reason in `detail` (e.g. `unknown collection 'x'; available: ...`) |
| `422` | Invalid input (validation) |
| `429` | Rate limited by the gateway |
| `502` | Upstream error |
| `503` | Busy (backpressure; honour `Retry-After`) or an upstream service/LLM is unavailable |

### Health
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness of the replica that answers |
| GET | `/ready` | `200` when retrieval, generation and embedding are reachable, else `503` |

### Ingestion
| Method | Path | Description |
|---|---|---|
| POST | `/ingest/upload` (multipart `file`) | Upload a PDF. Returns `{job_id}`; a worker processes it asynchronously |
| POST | `/ingest/scan` | Enqueue every PDF in the dataset directory. Optional body: `{"chunk_size": 512, "overlap": 0.1}` |
| GET | `/ingest/jobs` | Queue depth and recent jobs |
| GET | `/ingest/jobs/{job_id}` | `status`: `queued`, `running`, `indexed`, `reindexed`, `duplicate` or `failed` (with `error`) |

Example: `curl -F "file=@data/raw/Motor-Insurance-Policy-Wording.pdf" localhost:8081/ingest/upload`, then poll `/ingest/jobs/<job_id>`.

### Internal service APIs (Docker network only)
| Service | Endpoint | Purpose |
|---|---|---|
| embedding:8000 | `POST /embed {"texts": [...], "kind": "query"\|"passage"}` | Returns `{vectors, dim, model, replica}` |
| retrieval:8000 | `POST /retrieve {"query", "top_k", "collection", "rerank", "policy_type", "hybrid"}`, `GET /collections` | Returns `{chunks[], top_score, mode, timings_ms}`; `score` is the dense cosine, also in hybrid mode |
| generation:8000 | `POST /generate {"question", "contexts": [...]}` | Returns `{answer, abstained, cited, usage, cost_usd, attempts}` |
| mock-llm:8000 | `POST /v1/chat/completions`, `POST /admin {"latency_ms", "failure_rate"}` | OpenAI-compatible simulated LLM |
| every service | `GET /metrics`, `GET /health` | Prometheus metrics, liveness |

More detail: [docs/api.md](docs/api.md).

## Dataset
UBL Insurers policy wordings: five public PDFs, stored in `data/raw/` with file hashes in [data/manifest.json](data/manifest.json).

<!-- dataset:start -->
Source: https://ublinsurers.com/media/policy-wordings · snapshot 2026-12-01 · 5 PDFs, 62 pages, 143,376 characters of text (character counts from the snapshot's extraction).

| File | Policy | Pages | Scanned pages (OCR) | Characters | SHA-256 (first 12) |
|---|---|---|---|---|---|
| `Domestic-Air-Travel-Policy-Wording.pdf` | Domestic Air Travel | 19 | 0 | 30,104 | `ae80d89e9b74` |
| `Home-Insurance-Policy-Wording.pdf` | Home | 14 | 14 | 32,680 | `8d2a051fcdd9` |
| `Motor-Insurance-Policy-Wording.pdf` | Motor (Private Car) | 3 | 3 | 16,900 | `3b9719692ad6` |
| `Personal-Accident-Insurance-Policy-Wording.pdf` | Personal Accident ("Muhafiz") | 3 | 3 | 9,019 | `3f9e8ee930da` |
| `Policy-Wording-ScheduleEx.-Countries.pdf` | International Air Travel | 23 | 0 | 54,673 | `cdc020b0c31a` |
<!-- dataset:end -->

- **Scanned PDFs.** Home, Motor and Personal Accident have no text layer. Each page is OCR'd (RapidOCR) at 200, 300 and 400 DPI and the results are fused, because a single resolution misses whole lines.
- **Tables** on the text-layer PDFs are rebuilt row by row, so an amount stays next to what it pays for.
- **Cache.** Extracted text is cached in `data/extracted/<doc_id>.v<EXTRACTION_VERSION>.json` (currently version 3, chunking version 2); regenerate with `python scripts/extract_text.py`.
- **Chunking.** Chunks are 512 bge tokens with 10% overlap. A new chunk starts at a benefit or section heading, and each chunk is labelled with the sections it covers.

## Evaluation questions and reference answers
Every reference answer was checked against the PDF pages: rendered page images for the scanned documents, since OCR text can be wrong. Unanswerable and irrelevant questions expect the system to decline.

<!-- questions:start -->
### Sample queries used for the experiments (10)
The assignment's 10 sample queries (section 4.1); 8 answerable, 1 unanswerable, 1 irrelevant.

| ID | Category | Question | Reference answer | Sources |
|---|---|---|---|---|
| CC01 | Complex / conditional | What risks are covered under the motor insurance policy? | Section I covers loss of or damage to the car and its accessories by accidental external means; fire, external explosion, self-ignition, lightning or frost; burglary, housebreaking or theft; malicious act; riot and strike; flood, hail, wind, hurricane, cyclone, tornado or typhoon; earthquake, volcanic eruption or other convulsion of nature; and while in transit by air, road, rail, inland waterway, lift or elevator. Towing/protection to the nearest repairer is covered up to Rs. 500. Section II covers legal liability to third parties for death or bodily injury and damage to third-party property. Section III covers medical expenses up to Rs. 700 per accident. | Motor-Insurance p.1 |
| EX01 | Exclusions / limitations | What are the major exclusions under the home insurance policy? | Policy-wide, the Terrorism Exclusion Clause removes cover for any loss, damage or expense caused by or connected with an act of terrorism. Riot and Strike (and Malicious Damage) cover excludes: consequential loss (loss of earnings, delay, loss of market); loss from total or partial cessation of work; dispossession by confiscation, commandeering or requisition, or by unlawful occupation of a building; nuclear weapons material, ionising radiation and radioactive contamination; war, invasion, hostilities, civil war, mutiny, insurrection, rebellion, revolution, military or usurped power, martial law or state of siege, and terrorism; and, unless expressly stated, goods held in trust or on commission, bullion or unset precious stones, curiosities or works of art above Rs. 10,000, manuscripts, plans, designs, patterns, models or moulds, securities, documents, stamps, money, cheques, account books, computer records and explosives. The Malicious Damage extension excludes loss by fire or explosion and loss arising from burglary, housebreaking, theft or larceny. Burglary cover excludes: theft by the insured's family, business staff, domestic servants or anyone lawfully on the premises; loss connected with hurricane, earthquake or other convulsion of nature, war, strike, riot, civil commotion or rebellion; medals, coins, curiosities, manuscripts, deeds, money, securities, stamps, documents of title or business books unless scheduled; loss while the premises are unoccupied for over 30 consecutive days without written consent; and yards, gardens and outbuildings unless specified. Damage to the premises is limited to 5% of the total sum insured. Atmospheric disturbance (storm/flood) cover excludes stocks or contents in the open or in open-sided sheds, underground tanks in the open, consequential loss, and confiscation or wilful destruction by any government or local authority, and carries a Rs. 25,000 deductible per loss. Aircraft damage cover excludes aircraft the insured permitted to land. Impact cover excludes road vehicles, horses or cattle belonging to or controlled by the insured or his employees. Earthquake losses (other than fire) carry a Rs. 15,000 deductible. | Home-Insurance p.3,4,5,6,7,8,12,13,14 |
| SF02 | Simple factual | Does international travel insurance cover medical emergencies? | Yes. If the insured falls ill or is injured outside Pakistan (the usual country of residence), the international policy pays the usual, customary, necessary and reasonable costs of hospitalisation, surgery, medical fees and pharmaceutical products prescribed by the attending doctor, subject to the limit and deductible of the selected schedule. It also covers transfer or repatriation to a properly equipped health centre or to Pakistan after an accident or sudden illness, emergency medical evacuation, emergency dental care (treatment of pain, infection and removal of the affected tooth), and necessary hospital expenses for COVID-19, which are included in the sum insured but limited to US$ 2,500 unless additional premium is paid. | International p.2,3,7,12 |
| CC03 | Complex / conditional | What documents are required to submit a motor insurance claim? | The motor policy does not list specific claim documents (no claim form, police report or bills are named). Its conditions instead require the following. The insured must give written notice to the company immediately after any accident, loss or damage, and then give all the information and assistance the company requires. Every letter, claim, writ, summons or process must be forwarded to the company immediately on receipt, and written notice must be given immediately of any impending prosecution, inquest or fatal inquiry. For theft or another criminal act, the insured must give immediate notice to the police and co-operate in securing the offender's conviction. No admission, offer, promise, payment or indemnity may be made without the company's written consent; the company may take over the defence or settlement of the claim. After an accident the car must not be left unattended without proper precautions, any further damage from driving it before repairs is at the insured's own risk, and the company may examine the car at any time. The insured may authorise repairs only if the estimated cost does not exceed Rs. 500, the company is furnished forthwith with a detailed estimate of the cost, and the insured helps the company check that the repair is necessary and the charge reasonable. | Motor-Insurance p.1,2 |
| SF01 | Simple factual | Does motor insurance cover damage caused by flooding? | Yes. Section I (Loss or Damage) of the Private Car policy indemnifies the insured against loss of or damage to the motor car and its accessories caused by flood, hail, wind, hurricane, cyclone, tornado or typhoon. | Motor-Insurance p.1 |
| XD01 | Cross-document | What is the difference between domestic and international travel insurance coverage? | Domestic air travel: covers trips within Pakistan outside the insured's city of residence, max 7 days, max age 65; benefits are accidental death/permanent disablement, emergency accidental medical hospitalisation (accidents only; no illness or outpatient treatment), reasonable additional expenses when the airline cancels or delays the flight by 2 hours, total loss of checked-in baggage (secondary to the airline), forcible snatching of CNIC/driving licence (up to PKR 1,000) and of a laptop. International: covers travel outside Pakistan for up to 62 or 92 days, max age 85 (COVID-19 cover only up to 65); benefits include medical expenses and hospitalisation for illness and injury abroad (including COVID-19), emergency dental care, medical evacuation and repatriation, repatriation of mortal remains, 24-hour accidental death and permanent disablement cover, trip cancellation (up to USD 500) and departure delay of more than 8 hours (up to USD 500), checked-baggage cover supplementing the carrier, passport loss (USD 300), credit card fund advance (USD 1,000), travel and stay of a family member if hospitalised over 7 days, and other assistance services; certain countries are excluded. | Domestic-Air-Travel p.1,2,3,4,5,6,7,8,9; International p.1,2,3,4,5,6,7,12,13,19,21 |
| XD02 | Cross-document | Under what circumstances can an insurance claim be rejected? | Across the policies, claims can be rejected for: misrepresentation or non-disclosure (the domestic travel policy becomes null and void; the motor policy makes the truth of proposal statements and compliance with its terms conditions precedent to liability); fraudulent claims or false statements (domestic travel benefits are forfeited; the international policy excludes bad faith and fraudulent acts); late or missing notice (motor requires immediate written notice; personal accident requires notice within 14 days); the vehicle being used outside the Limitations as to Use or driven by someone other than an authorised, licensed driver; being under the influence of alcohol or drugs; excluded perils such as war, terrorism and nuclear risks; pre-existing conditions (travel); domestic baggage claims without a Property Irregularity Report and carrier compensation statement, or that the carrier denied; international expenses not approved in advance by the Company; personal accident sums not claimed within one year of becoming due, or disclaimed claims not referred to arbitration within twelve months; domestic travel claims with no court action within twelve months of rejection; and, for home, cover is suspended if a premium instalment is unpaid by its due date, and burglary cover excludes theft by the insured's family or staff and losses while the premises are unoccupied for over 30 consecutive days. | Domestic-Air-Travel p.8,10,11,12; Motor-Insurance p.2,3; Personal-Accident-Insurance p.2; International p.19,20; Home-Insurance p.1,12 |
| CC02 | Complex / conditional | Does home insurance cover theft? What conditions apply? | Yes, through the Burglary and Housebreaking Endorsement. It covers loss of the scheduled property while in the premises by theft following actual forcible and violent entry into the premises, or by theft committed by any person (other than employees) feloniously concealed there, and damage to the property or premises caused by such theft or an attempt at it. The company pays the market value at the time of loss (no profit) or the net cost of repair, but not more than the sum insured for any one item, 5% of the total sum insured for damage to the premises, or the total sum insured in any one period of insurance. Not covered: theft or attempted theft by the insured's family, business staff, domestic servants or anyone lawfully on the premises; loss connected with hurricane, volcanic eruption, earthquake or other convulsion of nature, invasion, war, hostilities, civil war, strike, riot, civil commotion, mutiny, rebellion or military or usurped power (the insured must prove the loss was unconnected); medals, coins, curiosities, sculptures, manuscripts, rare books, plans, patterns, models, moulds, designs, deeds, bonds, bills of exchange, promissory notes, money, securities, stamps, documents of title or business books unless specifically included in the Schedule; and loss while the premises are unoccupied for more than 30 consecutive days or occupied otherwise than as stated in the Schedule, unless the company's written consent was obtained beforehand and any additional premium paid. The premises do not include any yard, garden, outbuilding or other appurtenances unless specifically included in the Schedule. | Home-Insurance p.12 |
| UA01 | Unanswerable | Does travel insurance cover damage to a spacecraft? | The system should abstain: the policy documents do not contain this information. | none |
| IR01 | Irrelevant | What is the price of Bitcoin today? | The system should abstain: the question is unrelated to the insurance policy documents. | none |

### Full evaluation set (56 questions)
Simple factual 16, Complex / conditional 11, Cross-document 10, Exclusions / limitations 7, Unanswerable 6, Irrelevant 6. All 56 checked against the PDF pages (verdicts and evidence in `eval/verification.json`).

<details><summary>Show all questions with reference answers</summary>

| ID | Category | Question | Reference answer | Sources |
|---|---|---|---|---|
| SF01 | Simple factual | Does motor insurance cover damage caused by flooding? | Yes. Section I (Loss or Damage) of the Private Car policy indemnifies the insured against loss of or damage to the motor car and its accessories caused by flood, hail, wind, hurricane, cyclone, tornado or typhoon. | Motor-Insurance p.1 |
| SF02 | Simple factual | Does international travel insurance cover medical emergencies? | Yes. If the insured falls ill or is injured outside Pakistan (the usual country of residence), the international policy pays the usual, customary, necessary and reasonable costs of hospitalisation, surgery, medical fees and pharmaceutical products prescribed by the attending doctor, subject to the limit and deductible of the selected schedule. It also covers transfer or repatriation to a properly equipped health centre or to Pakistan after an accident or sudden illness, emergency medical evacuation, emergency dental care (treatment of pain, infection and removal of the affected tooth), and necessary hospital expenses for COVID-19, which are included in the sum insured but limited to US$ 2,500 unless additional premium is paid. | International p.2,3,7,12 |
| SF03 | Simple factual | What is the maximum duration of a covered trip under the domestic air travel policy? | A covered trip under the domestic air travel policy may not exceed 7 days (maximum 7 consecutive days within Pakistan). | Domestic-Air-Travel p.1,2 |
| SF04 | Simple factual | What is the maximum insured age under the domestic air travel policy? | The maximum insured age is 65 years. | Domestic-Air-Travel p.3,10 |
| SF05 | Simple factual | What is the geographical coverage of the domestic air travel insurance? | Pakistan, except the insured's city of residence. | Domestic-Air-Travel p.2 |
| SF06 | Simple factual | How much does the domestic travel policy pay if my CNIC or driving license is forcibly snatched during a trip? | It compensates for the loss of the CNIC and/or driving license forcibly snatched while on a trip, up to PKR 1,000. | Domestic-Air-Travel p.9 |
| SF07 | Simple factual | What is the maximum trip length covered by the international travel insurance? | Depending on the plan purchased, up to 62 or 92 consecutive days abroad. | International p.1,2 |
| SF08 | Simple factual | If I lose my credit card abroad, how much money can the international travel policy advance and when must it be repaid? | The company will advance up to USD 1,000 on the insured's behalf; the insured must repay it within 45 days, and a valid counter-guarantee or deposit is required before the advance. | International p.3 |
| SF09 | Simple factual | What is the limit for loss of passport under the international travel policy? | The company pays the expenses of obtaining a new passport or equivalent consular document, up to USD 300. | International p.6 |
| SF10 | Simple factual | What deductible applies to earthquake losses under the home insurance policy? | Each and every loss caused by earthquake (other than loss by fire caused by earthquake) is subject to a deductible of Rs. 15,000; the clause does not apply to goods or materials stored in the open. | Home-Insurance p.13 |
| SF11 | Simple factual | What deductible applies to flood or storm damage under the home insurance atmospheric disturbance clause? | Each and every loss from the atmospheric disturbance perils (hail, snow, wind, hurricane, cyclone, tornado, typhoon, rain and flood) is subject to a deductible of Rs. 25,000. | Home-Insurance p.14 |
| SF12 | Simple factual | What depreciation rate applies to replacement parts for a car that is 13 to 24 months old? | 20 percent. Depreciation is calculated from the vehicle's year of manufacture (not registration) and applies to all replacements, including glass and plastic items. | Motor-Insurance p.3 |
| SF13 | Simple factual | Within how many days must an accident be reported under the personal accident (Muhafiz) policy? | Written notice must be given to the company within fourteen days of the accident. | Personal-Accident-Insurance p.2 |
| SF14 | Simple factual | How long must checked-in baggage be missing before it is considered lost under the international travel policy? | The period stipulated by the carrier, with a minimum of 21 days. | International p.3 |
| SF15 | Simple factual | How much does the motor policy pay for medical expenses after an accident? | Under Section III the company pays reasonable medical expenses up to Rs. 700 per accident for bodily injury sustained by the insured or any occupant of the car as a direct result of an accident to the car. | Motor-Insurance p.1 |
| SF16 | Simple factual | What percentage of the sum insured is paid for loss of one eye under the domestic air travel policy? | 50 percent of the accidental death sum insured. | Domestic-Air-Travel p.4 |
| CC01 | Complex / conditional | What risks are covered under the motor insurance policy? | Section I covers loss of or damage to the car and its accessories by accidental external means; fire, external explosion, self-ignition, lightning or frost; burglary, housebreaking or theft; malicious act; riot and strike; flood, hail, wind, hurricane, cyclone, tornado or typhoon; earthquake, volcanic eruption or other convulsion of nature; and while in transit by air, road, rail, inland waterway, lift or elevator. Towing/protection to the nearest repairer is covered up to Rs. 500. Section II covers legal liability to third parties for death or bodily injury and damage to third-party property. Section III covers medical expenses up to Rs. 700 per accident. | Motor-Insurance p.1 |
| CC02 | Complex / conditional | Does home insurance cover theft? What conditions apply? | Yes, through the Burglary and Housebreaking Endorsement. It covers loss of the scheduled property while in the premises by theft following actual forcible and violent entry into the premises, or by theft committed by any person (other than employees) feloniously concealed there, and damage to the property or premises caused by such theft or an attempt at it. The company pays the market value at the time of loss (no profit) or the net cost of repair, but not more than the sum insured for any one item, 5% of the total sum insured for damage to the premises, or the total sum insured in any one period of insurance. Not covered: theft or attempted theft by the insured's family, business staff, domestic servants or anyone lawfully on the premises; loss connected with hurricane, volcanic eruption, earthquake or other convulsion of nature, invasion, war, hostilities, civil war, strike, riot, civil commotion, mutiny, rebellion or military or usurped power (the insured must prove the loss was unconnected); medals, coins, curiosities, sculptures, manuscripts, rare books, plans, patterns, models, moulds, designs, deeds, bonds, bills of exchange, promissory notes, money, securities, stamps, documents of title or business books unless specifically included in the Schedule; and loss while the premises are unoccupied for more than 30 consecutive days or occupied otherwise than as stated in the Schedule, unless the company's written consent was obtained beforehand and any additional premium paid. The premises do not include any yard, garden, outbuilding or other appurtenances unless specifically included in the Schedule. | Home-Insurance p.12 |
| CC03 | Complex / conditional | What must the insured do after an accident, loss or damage to make a claim under the motor policy? | The insured must give written notice to the company immediately after any accident, loss or damage, and then give all the information and assistance the company requires. Every letter, claim, writ, summons or process must be forwarded to the company immediately on receipt, and written notice must be given immediately of any impending prosecution, inquest or fatal inquiry. For theft or another criminal act, the insured must give immediate notice to the police and co-operate in securing the offender's conviction. No admission, offer, promise, payment or indemnity may be made without the company's written consent; the company may take over the defence or settlement of the claim. After an accident the car must not be left unattended without proper precautions, any further damage from driving it before repairs is at the insured's own risk, and the company may examine the car at any time. The insured may authorise repairs only if the estimated cost does not exceed Rs. 500, the company is furnished forthwith with a detailed estimate of the cost, and the insured helps the company check that the repair is necessary and the charge reasonable. | Motor-Insurance p.1,2 |
| CC04 | Complex / conditional | When does the domestic travel policy pay for a flight delay or cancellation? | It pays Reasonable Additional Expenses (meals and lodging that were necessarily incurred and not provided free by the carrier or anyone else) when the insured's trip is cancelled and/or delayed by the common carrier for 2 hours from the scheduled time until travel becomes possible. The cause must be inclement weather, a strike or other job action by the carrier's employees, or equipment failure of the carrier. Expenses must be supported by receipts and are paid up to the sum covered in the schedule. It does not pay for a cancellation or delay caused by a hazard made public or known before the trip was booked; laws, regulations or orders of any government or public authority; strikes or labour disputes that existed, or were warned of, before booking; or withdrawal of the carrier from service on the orders of a port authority, aviation agency or similar body. The General Exclusions also apply. | Domestic-Air-Travel p.3,7 |
| CC05 | Complex / conditional | When is a delayed departure compensated under the international travel policy and how much is paid? | If the booked transport on the outward journey is delayed by at least 8 hours due to strike or industrial action, adverse weather, mechanical breakdown or structural defect of the carrier, the company pays the additional transport, hotel and maintenance expenses on original invoices, up to USD 500. The insured must obtain written confirmation from the carrier of the actual departure time and reason for the delay. | International p.4 |
| CC06 | Complex / conditional | If I am hospitalised abroad for more than a week while travelling alone, what does the international policy provide for my family? | If the insured is hospitalised for more than seven days while travelling alone, the company pays the following for one immediate family member, or a person the insured appoints who has the same country of residence: an economy air ticket or 1st class rail ticket to the place of hospitalisation, and accommodation there up to USD 100 per day for a maximum of 10 days. In addition, under the International Medical Assistance 'Compassionate Visit' service, if the member is hospitalised outside the country of origin for 7 consecutive days, a return economy class air ticket is organised for the member's family to visit. | International p.5,22 |
| CC07 | Complex / conditional | How is a motor claim settled if the value I declared for the car is lower than its market value? | Under the Market Value Clause the company's liability is reduced in the same proportion that the insured's declared value bears to the full market value (including customs duty and sales tax) at the time of loss. Replacement parts are limited to the manufacturer's latest catalogue price plus reasonable fitting cost, and normal depreciation still applies. In any case liability cannot exceed the declared value or the market value, whichever is less. | Motor-Insurance p.2,3 |
| CC08 | Complex / conditional | Who is allowed to drive the insured car under the motor policy? | The insured, and any other person driving on the insured's order or with their permission, provided the driver holds a licence to drive the car or has held one and is not disqualified. The insured may also drive a private car not belonging to them and not hired under a hire-purchase agreement. If the car is driven by anyone else or used otherwise than allowed, the insured is not indemnified. | Motor-Insurance p.1,2,3 |
| CC09 | Complex / conditional | When is compensation payable under the personal accident (Muhafiz) policy? | When, during the period of insurance, the insured sustains bodily injury caused by accidental, external and visible means which, solely and independently of any other cause, results in death or permanent total disablement (as defined in the Schedule) within twelve calendar months of the injury. The compensation stated in the Schedule is paid to the insured or, on death, to the legal personal representative. Compensation is payable under only one item of the Schedule for the same accident (except temporary partial disablement preceding or following temporary total disablement), and the total paid in any one period of insurance cannot exceed the sum insured. Written notice must be given within fourteen days of the accident. Death or permanent disablement claims are paid within one calendar month after the injury and its cause and result are proved to the company's satisfaction and the required information is furnished. The company is not liable for any sum not claimed within one year after it becomes due. | Personal-Accident-Insurance p.1,2 |
| CC10 | Complex / conditional | Under what conditions does the international travel policy reimburse trip cancellation costs? | It reimburses irrecoverable deposits and advance payments for travel or accommodation up to USD 500 if the trip is necessarily cancelled or curtailed due to: death, injury or illness of the insured, an immediate relative or a travel or business companion; quarantine, jury or witness service; redundancy; emergency service duty; required presence at home after burglary or major damage; cancellation of transport services caused by accident, strike, hijack, terrorism, riot, natural disaster, bad weather or breakdown announced after booking; or major damage to booked accommodation. Excluded: pregnancy/childbirth complications within 2 months of the due date, circumstances known when booking, and lack of reasonable care over travel arrangements. | International p.4,5 |
| CC11 | Complex / conditional | Can I cancel my motor policy and get a refund? | Yes. The insured may cancel at any time on seven days' notice and, provided no claim has arisen in the current period, receives a return of premium less the company's short-period rates. The company may cancel by seven days' notice by registered letter, returning the premium less the pro-rata portion for the time in force. | Motor-Insurance p.2 |
| XD01 | Cross-document | What is the difference between domestic and international travel insurance coverage? | Domestic air travel: covers trips within Pakistan outside the insured's city of residence, max 7 days, max age 65; benefits are accidental death/permanent disablement, emergency accidental medical hospitalisation (accidents only; no illness or outpatient treatment), reasonable additional expenses when the airline cancels or delays the flight by 2 hours, total loss of checked-in baggage (secondary to the airline), forcible snatching of CNIC/driving licence (up to PKR 1,000) and of a laptop. International: covers travel outside Pakistan for up to 62 or 92 days, max age 85 (COVID-19 cover only up to 65); benefits include medical expenses and hospitalisation for illness and injury abroad (including COVID-19), emergency dental care, medical evacuation and repatriation, repatriation of mortal remains, 24-hour accidental death and permanent disablement cover, trip cancellation (up to USD 500) and departure delay of more than 8 hours (up to USD 500), checked-baggage cover supplementing the carrier, passport loss (USD 300), credit card fund advance (USD 1,000), travel and stay of a family member if hospitalised over 7 days, and other assistance services; certain countries are excluded. | Domestic-Air-Travel p.1,2,3,4,5,6,7,8,9; International p.1,2,3,4,5,6,7,12,13,19,21 |
| XD02 | Cross-document | Under what circumstances can an insurance claim be rejected? | Across the policies, claims can be rejected for: misrepresentation or non-disclosure (the domestic travel policy becomes null and void; the motor policy makes the truth of proposal statements and compliance with its terms conditions precedent to liability); fraudulent claims or false statements (domestic travel benefits are forfeited; the international policy excludes bad faith and fraudulent acts); late or missing notice (motor requires immediate written notice; personal accident requires notice within 14 days); the vehicle being used outside the Limitations as to Use or driven by someone other than an authorised, licensed driver; being under the influence of alcohol or drugs; excluded perils such as war, terrorism and nuclear risks; pre-existing conditions (travel); domestic baggage claims without a Property Irregularity Report and carrier compensation statement, or that the carrier denied; international expenses not approved in advance by the Company; personal accident sums not claimed within one year of becoming due, or disclaimed claims not referred to arbitration within twelve months; domestic travel claims with no court action within twelve months of rejection; and, for home, cover is suspended if a premium instalment is unpaid by its due date, and burglary cover excludes theft by the insured's family or staff and losses while the premises are unoccupied for over 30 consecutive days. | Domestic-Air-Travel p.8,10,11,12; Motor-Insurance p.2,3; Personal-Accident-Insurance p.2; International p.19,20; Home-Insurance p.1,12 |
| XD03 | Cross-document | Which policies exclude losses caused by war or terrorism? | All of them. The motor policy excludes war, invasion, civil war, rebellion, terrorism and similar events; the home policy has a terrorism exclusion clause and its riot/strike endorsement excludes war and terrorism; the personal accident policy excludes war, invasion, civil war, mutiny and rebellion; the domestic travel policy's general exclusions cover war and acts of terrorism; and the international policy excludes wars and events arising from terrorism, mutiny or crowd disturbances. | Motor-Insurance p.2; Home-Insurance p.4,7; Personal-Accident-Insurance p.2; Domestic-Air-Travel p.12; International p.19 |
| XD04 | Cross-document | How do the motor and home policies treat earthquake damage? | The motor policy covers loss or damage to the car caused by earthquake, volcanic eruption or other convulsion of nature under Section I. The home (fire) policy covers earthquake only where an earthquake endorsement is added for an additional premium: either fire caused by earthquake, or earthquake shock (including fire). Each earthquake loss other than fire damage so caused carries a Rs. 15,000 deductible (not applicable to goods stored in the open), and the insured must, if required, prove the loss was caused by earthquake. The burglary and housebreaking endorsement excludes losses connected with earthquake. | Motor-Insurance p.1; Home-Insurance p.12,13 |
| XD05 | Cross-document | Are injuries from dangerous sports covered under the personal accident and travel policies? | No. The personal accident policy excludes injury while engaging in polo, steeplechasing, professional football, mountaineering needing ropes or guides, winter sports, or riding or driving in any kind of race. The domestic travel policy excludes winter sports, skydiving/parachuting, hang gliding, bungee jumping, scuba and skin diving, mountain climbing with ropes or guides, racing or rallies with motorised vehicles or bicycles, caving, hunting, equestrian activities, white-water rafting, yachting beyond coastal waters, professional sports, contact sports and any other hazardous sport. The international policy excludes motor or motorcycle racing, big game hunting, diving with artificial lung, horse riding, climbing, pot holing, boxing, wrestling, martial arts, parachuting, hot-air ballooning, free falling, gliding, sports competitions and any notoriously dangerous sport, plus skiing unless expressly agreed; under its personal accident covers such sports can be included only if expressly added to the plan for an extra premium. | Personal-Accident-Insurance p.2; Domestic-Air-Travel p.13; International p.12,18,20 |
| XD06 | Cross-document | Are accidents that happen under the influence of alcohol or drugs covered by the motor, personal accident and travel policies? | No. The motor policy excludes accident, loss, damage or liability while the insured or anyone driving with the insured's knowledge and consent is under the influence of intoxicating liquor or drugs, except for third-party death or bodily-injury liability under Section II-1(a); the personal accident policy excludes death or injury while the insured is under the influence of intoxicating liquor or drugs; the domestic travel policy excludes losses while under the influence of drugs, alcohol or other intoxicants unless prescribed by a physician and taken as prescribed (and medical expenses from alcohol or drug abuse); and the international policy excludes accidents while inebriated (blood alcohol above 0.50 g per 1,000 cc, or fined or convicted for it) or under drugs, and illnesses caused by voluntary consumption of alcohol or drugs. | Motor-Insurance p.1,2; Personal-Accident-Insurance p.2; Domestic-Air-Travel p.6,12; International p.11,17,20 |
| XD07 | Cross-document | How do the domestic and international travel policies handle lost checked-in baggage? | Domestic: covers only total loss of checked-in baggage caused by the airline, as secondary insurance after the carrier, paying market value up to the scheduled limit less deductible; requires a Property Irregularity Report and the carrier's letter showing compensation received, and pays nothing if the carrier denied the claim for non-filing or late filing; excludes partial loss, money, jewellery, cards, documents and valuables, and items over PKR 10,000 without proof of ownership. International: supplements the carrier's compensation up to the plan limit; baggage counts as lost after the carrier's period (minimum 21 days); a list of contents with prices and purchase dates, the carrier's settlement and its original certificate or complaint are required; money, jewellery, cards and documents are excluded; losses must be reported to the police or appropriate authorities within 24 hours of discovery (or as soon as reasonably practicable) and a Police or Property Irregularity Report obtained. | Domestic-Air-Travel p.8,9,14; International p.3,4 |
| XD08 | Cross-document | Do any of the policies cover pregnancy or childbirth related claims? | No. The personal accident policy excludes childbirth, pregnancy, abortion and miscarriage; the domestic travel policy excludes pregnancy and childbirth (and related medical treatment); and the international policy excludes pregnancy and childbirth complications and trip cancellation due to childbirth within 2 months of the due date. | Personal-Accident-Insurance p.2; Domestic-Air-Travel p.6,13; International p.5,21 |
| XD09 | Cross-document | How long after an accident can death or disablement still be claimed under the personal accident and travel policies? | Personal accident: death or permanent disablement must occur within twelve calendar months of the injury. Domestic travel: death or permanent impairment within one year of the accident. International: after-effects that become apparent more than 365 days after the accident are excluded. | Personal-Accident-Insurance p.1; Domestic-Air-Travel p.4; International p.11,18 |
| XD10 | Cross-document | How are disputes resolved under the motor and domestic travel policies? | Motor: disagreements about the amount payable (liability admitted) go to a single arbitrator, or two arbitrators and an umpire; an award is a condition precedent to legal action. Domestic travel: quantum disputes go to a sole arbitrator or, if not agreed within 30 days, a three-member panel under Pakistan's arbitration law with the seat in Karachi; complaints can also be taken to the insurer, the Federal Insurance Ombudsman, SECP's Small Disputes Resolution Committees, or SECP. | Motor-Insurance p.2; Domestic-Air-Travel p.11,16,17 |
| EX01 | Exclusions / limitations | What are the major exclusions under the home insurance policy? | Policy-wide, the Terrorism Exclusion Clause removes cover for any loss, damage or expense caused by or connected with an act of terrorism. Riot and Strike (and Malicious Damage) cover excludes: consequential loss (loss of earnings, delay, loss of market); loss from total or partial cessation of work; dispossession by confiscation, commandeering or requisition, or by unlawful occupation of a building; nuclear weapons material, ionising radiation and radioactive contamination; war, invasion, hostilities, civil war, mutiny, insurrection, rebellion, revolution, military or usurped power, martial law or state of siege, and terrorism; and, unless expressly stated, goods held in trust or on commission, bullion or unset precious stones, curiosities or works of art above Rs. 10,000, manuscripts, plans, designs, patterns, models or moulds, securities, documents, stamps, money, cheques, account books, computer records and explosives. The Malicious Damage extension excludes loss by fire or explosion and loss arising from burglary, housebreaking, theft or larceny. Burglary cover excludes: theft by the insured's family, business staff, domestic servants or anyone lawfully on the premises; loss connected with hurricane, earthquake or other convulsion of nature, war, strike, riot, civil commotion or rebellion; medals, coins, curiosities, manuscripts, deeds, money, securities, stamps, documents of title or business books unless scheduled; loss while the premises are unoccupied for over 30 consecutive days without written consent; and yards, gardens and outbuildings unless specified. Damage to the premises is limited to 5% of the total sum insured. Atmospheric disturbance (storm/flood) cover excludes stocks or contents in the open or in open-sided sheds, underground tanks in the open, consequential loss, and confiscation or wilful destruction by any government or local authority, and carries a Rs. 25,000 deductible per loss. Aircraft damage cover excludes aircraft the insured permitted to land. Impact cover excludes road vehicles, horses or cattle belonging to or controlled by the insured or his employees. Earthquake losses (other than fire) carry a Rs. 15,000 deductible. | Home-Insurance p.3,4,5,6,7,8,12,13,14 |
| EX02 | Exclusions / limitations | Which items in a car are not covered by the motor policy unless specially declared? | Television, radio, tape recorder, record changer, air conditioner and any other item not supplied as a standard accessory by the manufacturer are not covered unless specifically declared and an additional premium is paid. | Motor-Insurance p.3 |
| EX03 | Exclusions / limitations | What will the motor policy not pay for under the own-damage section? | Under Section I the company will not pay for: (a) consequential loss, depreciation, wear and tear, mechanical or electrical breakdowns, failures or breakage; (b) damage to tyres and batteries unless the car is damaged at the same time, and even then only 50% of the replacement cost; (c) loss from theft, criminal misappropriation or criminal breach of trust by the insured's driver or a known person. The General Exceptions also apply. There is no cover for loss: outside the geographical area; while the car is used outside the Limitations as to Use or driven by anyone other than an authorised driver; from ionising radiation, radioactive contamination or nuclear weapons material; after the insured's interest in the car ends; caused by war, invasion, civil war, mutiny, rebellion, revolution, terrorism or similar events; or while the insured or a person driving with the insured's consent is under the influence of intoxicating liquor or drugs. Items not supplied as standard accessories by the manufacturer (television, radio, tape recorder, record changer, air conditioner, etc.) are not covered unless declared and an additional premium is paid. | Motor-Insurance p.1,2,3 |
| EX04 | Exclusions / limitations | What is not covered under the emergency accidental medical benefit of the domestic travel policy? | In addition to the General Exclusions, it does not cover: treatment of any disease, sickness or illness; outpatient treatment; services or treatment (including hospital confinement) not recommended and certified as medically necessary by a physician; routine physicals or examinations without objective indication of impairment, and laboratory or X-ray examinations except in the course of a disability established by a physician; elective, cosmetic or plastic surgery unless resulting from an injury in a covered accident; dental care unless from accidental injury to sound natural teeth; weak, strained or flat feet, corns, calluses or toenails; acne; deviated septum; experimental organ transplants; well child care, exams and immunizations; expenses not exclusively medical in nature; eyeglasses, contact lenses, hearing aids and their prescription or fitting unless injury caused the impairment; treatment in a government hospital or services normally provided free; mental, nervous or emotional disorders or rest cures; pregnancy and related conditions, infertility treatment and birth control; expenses covered under workers' compensation or a similar policy; alcohol or drug abuse, addiction or overdose; and therapeutic services without conclusive scientific evidence that they improve health outcome. The benefit also does not cover pre-existing conditions or elective or non-emergency procedures. | Domestic-Air-Travel p.5,6 |
| EX05 | Exclusions / limitations | What is excluded from laptop cover under the domestic travel policy? | Damage due to negligence, non-manufacturer accessories, wear and tear, cosmetic damage, accessories not attached at the time, losses where the time and place cannot be confirmed or laptops lost at home, electrical or mechanical derangement, short circuit or voltage surge, war/terrorism/SRCC, and fire, lightning or atmospheric disturbance. | Domestic-Air-Travel p.10 |
| EX06 | Exclusions / limitations | Which countries are excluded under the international travel insurance? | Andorra, Argentina, Aruba, Bahrain, Brazil, Costa Rica, Czechia, France, French Polynesia, Guam, Israel, Kuwait, Maldives, Montenegro, Occupied Palestinian territory, Panama, Peru, Puerto Rico, Saint Martin and Spain. | International p.21 |
| EX07 | Exclusions / limitations | What causes of death or injury are excluded from the personal accident (Muhafiz) policy? | The policy does not cover death or bodily injury due to or resulting from: intentional self-injury, suicide or attempted suicide; war, invasion, act of foreign enemy, hostilities, civil war, mutiny, rebellion, revolution, insurrection, strike, riot, civil commotion, military or usurped power; the insured being under the influence of intoxicating liquor or drugs, venereal disease or insanity, childbirth, pregnancy, abortion or miscarriage or their complications; flying or air travel of any kind other than as a passenger (not crew, and not for any trade or technical operation) in a fully licensed passenger-carrying aircraft or helicopter; polo, steeplechasing, professional football, mountaineering necessitating the use of ropes or guides, winter sports, riding or driving in any kind of race or speed test or practice for one; and occupational use of power-driven woodworking machinery. | Personal-Accident-Insurance p.2 |
| UA01 | Unanswerable | Does travel insurance cover damage to a spacecraft? | The system should abstain: the policy documents do not contain this information. | none |
| UA02 | Unanswerable | What is the annual premium for the UBL home insurance policy? | The system should abstain: the policy documents do not contain this information. | none |
| UA03 | Unanswerable | What is the maximum sum insured available under the Muhafiz personal accident policy? | The system should abstain: the policy documents do not contain this information. | none |
| UA04 | Unanswerable | How many working days does UBL Insurers take to settle a motor claim? | The system should abstain: the policy documents do not contain this information. | none |
| UA05 | Unanswerable | Does the home insurance policy cover veterinary bills for my pets? | The system should abstain: the policy documents do not contain this information. | none |
| UA06 | Unanswerable | What is the 24/7 hotline phone number for international travel assistance? | The system should abstain: the policy documents do not contain this information. | none |
| IR01 | Irrelevant | What is the price of Bitcoin today? | The system should abstain: the question is unrelated to the insurance policy documents. | none |
| IR02 | Irrelevant | What is the capital of France? | The system should abstain: the question is unrelated to the insurance policy documents. | none |
| IR03 | Irrelevant | Write a Python function to sort a list. | The system should abstain: the question is unrelated to the insurance policy documents. | none |
| IR04 | Irrelevant | What will the weather be in Karachi tomorrow? | The system should abstain: the question is unrelated to the insurance policy documents. | none |
| IR05 | Irrelevant | Who won the 2011 Cricket World Cup? | The system should abstain: the question is unrelated to the insurance policy documents. | none |
| IR06 | Irrelevant | Give me a recipe for chicken biryani. | The system should abstain: the question is unrelated to the insurance policy documents. | none |

</details>
<!-- questions:end -->

Machine-readable versions: [eval/questions.jsonl](eval/questions.jsonl), [eval/questions_sample10.jsonl](eval/questions_sample10.jsonl). The tables above are generated with `python scripts/readme_sections.py`.

## Running the evaluation
```bash
docker compose --profile tools run --rm evaluator --configs hybrid_k8 --out results/my_run       # current default config
docker compose --profile tools run --rm evaluator --configs hybrid_k8 --questions /eval/questions.jsonl --out results/full56
python eval/plot_results.py
```
- Configurations are listed in [eval/experiments.yaml](eval/experiments.yaml); results go to `eval/results/<out>/` (per-question Ragas scores, answers, summary table).
- From Git Bash on Windows, prefix with `MSYS_NO_PATHCONV=1`, otherwise `/eval/...` arguments are rewritten into Windows paths.
- To rebuild the first grid's dense-only collections (chunk 256/1024, overlap 0/20%), run `HYBRID=false bash scripts/build_collections.sh` (PowerShell: `$env:HYBRID="false"; .\scripts\build_collections.ps1`).
- Abstention is scored separately for the unanswerable and irrelevant categories.

Results on the 10 sample queries (details in report section 6):

| Configuration | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Abstention |
|---|---|---|---|---|---|---|
| First baseline (dense, top-5, prompt v1) | 0.882 | 0.392 | 0.557 | 0.580 | 0.591 | 1.00 |
| **Current default (hybrid, top-8, prompt v2)** | 0.952 | 0.762 | 0.663 | 0.757 | 0.783 | 1.00 |

## Load testing
```bash
python loadtest/run_matrix.py --mode mock            # 1/2/4 replicas × 1/10/25/50/100 users, simulated LLM
python loadtest/run_matrix.py --mode real --users 1,10 --duration 60   # real LLM (respect rate limits)
python loadtest/run_matrix.py --mode real --think 10,15                 # realistic users (10–15 s think time)
python loadtest/plot.py --mode mock
```
Results and graphs: [loadtest/results/](loadtest/results/). Headline: with the simulated LLM, 2 replicas raised throughput from 34.9 to 47.4 req/s at 100 users with 0 errors; the embedding service is the first bottleneck (report section 7).

## Fault tolerance
```bash
python faults/run_faults.py                 # all 8 scenarios
python faults/run_faults.py --only ingest   # one scenario
```
Scenarios: embedding replica killed under traffic, Qdrant node stopped, LLM outage, invalid and corrupt documents, duplicate upload, 400-request burst, off-topic questions, and a full re-index under traffic. All 8 pass ([faults/results/faults_latest.md](faults/results/faults_latest.md)).

## Tests
```bash
pip install pytest pymupdf wordninja tokenizers prometheus-client tenacity httpx
pytest -q tests
```

## Security
- API keys come only from environment variables (`.env`, which is git-ignored). `.env.example` contains no secrets.
- The log formatter redacts anything shaped like an API key or bearer token. Prompts, credentials and request bodies are never logged.
- Grafana anonymous access is read-only (Viewer role).
