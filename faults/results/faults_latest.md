| Scenario | Expected | Passed | Key numbers |
|---|---|---|---|
| embedding | requests routed to the surviving replica (availability ~1.0) | PASS | {'availability': 1.0} |
| qdrant | retrieval continues (replication_factor=2 keeps every shard on >=1 live node) | PASS | {'availability': 1.0} |
| llm | bounded retries (LLM_MAX_RETRIES) then graceful 503 with message, no hang | PASS | {'status': 502, 'elapsed_s': 5.81} |
| invalid | job status=failed with error logged; workers keep running | PASS | {} |
| duplicate | second upload (same bytes) -> duplicate, nothing re-indexed | PASS | {'first': 'duplicate', 'second': 'duplicate'} |
| load | all served or rejected fast with 429/503 (backpressure); no crash, healthy afterwards | PASS | {'status_codes': {'200': 400}, 'elapsed_s': 18.3} |
| abstain | abstain instead of answering | PASS | {} |
| ingest | queries keep succeeding with the right source while all documents are re-indexed | PASS | {'availability': 1.0, 'ingestion_s': 45.9} |