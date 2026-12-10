"""Offline ingestion pipeline: PDF -> parse/OCR (cached) -> chunk -> embed (embedding service) -> Qdrant.

Duplicate prevention: doc_id = sha256(file bytes); if any point with that doc_id exists the file is skipped.
Versioning: a registry (Redis hash file -> doc_id) detects a *changed* file with the same name; the old
version's points are deleted after the new version is indexed. Point ids are deterministic so a retried
job overwrites rather than duplicates.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import httpx
from qdrant_client import models
from ragcommon.chunking import CHUNKING_VERSION, chunk_pages, embedding_text, get_token_counter
from ragcommon.config import Settings
from ragcommon.ids import point_id, sha256_bytes
from ragcommon.metrics import (
    INGEST_CHUNKS,
    INGEST_DOCS,
    INGEST_DURATION,
    INGEST_FAILURES,
)
from ragcommon.parsing import (
    EXTRACTION_VERSION,
    InvalidDocumentError,
    extract_pages_cached,
    policy_type_from_name,
)
from ragcommon.qdrant_store import QdrantPool
from ragcommon.sparse import SPARSE_NAME, avg_len_for, doc_vector
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

log = logging.getLogger("ingestion")
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))
UPSERT_BATCH = int(os.getenv("UPSERT_BATCH", "64"))
OCR_CACHE_DIR = os.getenv("OCR_CACHE_DIR", "/cache/extracted")
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "50"))


@dataclass
class IngestResult:
    file: str
    doc_id: str
    status: str  # indexed | duplicate | failed
    chunks: int = 0
    seconds: float = 0.0
    error: str = ""
    collection: str = ""
    replaced_doc_id: str = ""


class Ingestor:
    def __init__(self, settings: Settings, registry=None):
        self.s = settings
        self.pool = QdrantPool(settings.qdrant_urls, timeout=30)
        self.http = httpx.Client(timeout=60, limits=httpx.Limits(max_keepalive_connections=0))
        self.registry = registry  # redis.Redis or None
        self.count = get_token_counter(settings.embed_model)
        self._dim: int | None = None

    # ------------------------------------------------------------ embedding
    @retry(stop=stop_after_attempt(4), wait=wait_exponential_jitter(initial=0.5, max=8),
           retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)), reraise=True)
    def _embed(self, texts: list[str]) -> list[list[float]]:
        r = self.http.post(f"{self.s.embedding_url}/embed", json={"texts": texts, "kind": "passage"})
        r.raise_for_status()
        data = r.json()
        self._dim = data["dim"]
        return data["vectors"]

    def dim(self) -> int:
        if self._dim is None:
            self._embed(["dimension probe"])
        return self._dim  # type: ignore[return-value]

    # ------------------------------------------------------------ main entry
    def ingest_bytes(self, data: bytes, filename: str, chunk_size: int | None = None,
                     overlap: float | None = None, force: bool = False) -> IngestResult:
        """force: re-index even when the document is already indexed at the current versions (used by the
        ingestion-under-traffic fault test; chunks are overwritten in place, so the document stays searchable)."""
        cs = chunk_size or self.s.chunk_size
        ov = self.s.chunk_overlap if overlap is None else overlap
        collection = self.s.collection_name(cs, ov) if (chunk_size or overlap is not None) else self.s.collection_name()
        t0 = time.perf_counter()
        doc_id = sha256_bytes(data) if data else ""
        res = IngestResult(file=filename, doc_id=doc_id, status="failed", collection=collection)
        try:
            if not data:
                raise InvalidDocumentError("empty file")
            if len(data) > MAX_FILE_MB * 1e6:
                raise InvalidDocumentError(f"file larger than {MAX_FILE_MB} MB")
            indexed_version = self.pool.doc_versions(collection, doc_id)
            if not force and indexed_version is not None and indexed_version >= (EXTRACTION_VERSION, CHUNKING_VERSION):
                res.status = "duplicate"
                INGEST_DOCS.labels("duplicate").inc()
                log.info("duplicate document skipped", extra={"file": filename, "doc_id": doc_id[:12], "collection": collection})
                return res

            pages = extract_pages_cached(data, doc_id, OCR_CACHE_DIR)
            chunks = chunk_pages(pages, cs, ov, self.count)
            if not chunks:
                raise InvalidDocumentError("no chunks produced")
            policy_type = policy_type_from_name(filename)
            self.pool.ensure_collection(collection, self.dim(), self.s.qdrant_shards, self.s.qdrant_replicas,
                                        sparse=self.s.hybrid)
            sparse = self.pool.has_sparse(collection)
            avg_len = avg_len_for(cs)

            prev_doc = self._registry_get(collection, filename)
            version = self._registry_version(collection, filename) + 1

            points: list[models.PointStruct] = []
            for i in range(0, len(chunks), EMBED_BATCH):
                batch = chunks[i : i + EMBED_BATCH]
                texts = [embedding_text(c.text, policy_type, c.section) for c in batch]
                vecs = self._embed(texts)
                for c, v, t in zip(batch, vecs, texts):
                    vector: list[float] | dict = v
                    if sparse:  # dense (unnamed) + BM25 term weights of the same text
                        idx, val = doc_vector(t, avg_len)
                        vector = {"": v, SPARSE_NAME: models.SparseVector(indices=idx, values=val)}
                    points.append(models.PointStruct(
                        id=point_id(doc_id, c.chunk_idx), vector=vector,
                        payload={"text": c.text, "doc_id": doc_id, "file": filename, "policy_type": policy_type,
                                 "page_start": c.page_start, "page_end": c.page_end, "pages": c.pages,
                                 "section": c.section, "chunk_idx": c.chunk_idx, "n_tokens": c.n_tokens,
                                 "chunk_size": cs, "overlap": ov, "version": version,
                                 "extraction_version": EXTRACTION_VERSION, "chunking_version": CHUNKING_VERSION,
                                 "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                    ))
            for i in range(0, len(points), UPSERT_BATCH):
                self.pool.call("upsert", collection_name=collection, points=points[i : i + UPSERT_BATCH], wait=True)

            if indexed_version is not None:  # same PDF, older extraction/chunking: drop chunks not overwritten
                self.pool.delete_stale_chunks(collection, doc_id, len(points))
                log.info("re-indexed document", extra={"file": filename, "doc_id": doc_id[:12],
                                                       "from_version": list(indexed_version),
                                                       "to_version": [EXTRACTION_VERSION, CHUNKING_VERSION]})
            if prev_doc and prev_doc != doc_id:  # new version of an existing file: retire old points
                self.pool.delete_doc(collection, prev_doc)
                res.replaced_doc_id = prev_doc
                log.info("replaced previous document version", extra={"file": filename, "old_doc_id": prev_doc[:12]})
            self._registry_set(collection, filename, doc_id, version)

            res.status = "reindexed" if indexed_version is not None else "indexed"
            res.chunks = len(points)
            INGEST_DOCS.labels(res.status).inc()
            INGEST_CHUNKS.inc(len(points))
            return res
        except InvalidDocumentError as exc:
            res.error = str(exc)
            INGEST_DOCS.labels("failed").inc()
            INGEST_FAILURES.labels("invalid_document").inc()
            log.error("invalid document", extra={"file": filename, "error": res.error})
            return res
        except Exception as exc:
            res.error = f"{type(exc).__name__}: {str(exc)[:300]}"
            INGEST_DOCS.labels("failed").inc()
            INGEST_FAILURES.labels(type(exc).__name__).inc()
            log.exception("ingestion failed", extra={"file": filename})
            return res
        finally:
            res.seconds = round(time.perf_counter() - t0, 2)
            INGEST_DURATION.observe(res.seconds)
            log.info("ingest result", extra={k: v for k, v in res.__dict__.items() if k != "file"} | {"file_name": filename})

    # ------------------------------------------------------------ registry (versioning)
    def _registry_get(self, collection: str, filename: str) -> str | None:
        if not self.registry:
            return None
        v = self.registry.hget(f"docs:{collection}", filename)
        return v.decode() if v else None

    def _registry_version(self, collection: str, filename: str) -> int:
        if not self.registry:
            return 0
        v = self.registry.hget(f"docver:{collection}", filename)
        return int(v) if v else 0

    def _registry_set(self, collection: str, filename: str, doc_id: str, version: int) -> None:
        if self.registry:
            self.registry.hset(f"docs:{collection}", filename, doc_id)
            self.registry.hset(f"docver:{collection}", filename, version)
