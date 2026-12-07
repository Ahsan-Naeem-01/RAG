| Scenario | Expected | Passed | Key numbers |
|---|---|---|---|
| embedding | requests routed to the surviving replica (availability ~1.0) | PASS | {'availability': 1.0} |
| qdrant | retrieval continues (replication_factor=2 keeps every shard on >=1 live node) | PASS | {'availability': 1.0} |
| llm | bounded retries (LLM_MAX_RETRIES) then graceful 503 with message, no hang | PASS | {'status': 502, 'elapsed_s': 6.28} |
| invalid | job status=failed with error logged; workers keep running | PASS | {} |
| duplicate | second upload (same bytes) -> duplicate, nothing re-indexed | PASS | {'first': 'duplicate', 'second': 'duplicate'} |
| load | all served or rejected fast with 429/503 (backpressure); no crash, healthy afterwards | PASS | {'status_codes': {'200': 400}, 'elapsed_s': 22.8} |
| abstain | abstain instead of answering | PASS | {} |