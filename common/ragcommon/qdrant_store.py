"""Qdrant helpers: collection bootstrap (sharding + replication) and node failover."""
from __future__ import annotations

import itertools
import logging
import threading

from qdrant_client import QdrantClient, models

from .sparse import SPARSE_NAME

log = logging.getLogger(__name__)


class QdrantPool:
    """Round-robins across cluster nodes; on failure tries the next node (node-failure tolerance)."""

    def __init__(self, urls: tuple[str, ...], timeout: int = 10):
        self.clients = [QdrantClient(url=u, timeout=timeout, prefer_grpc=False) for u in urls]
        self.urls = urls
        self._rr = itertools.cycle(range(len(self.clients)))
        self._lock = threading.Lock()

    def call(self, fn_name: str, *args, **kwargs):
        with self._lock:
            start = next(self._rr)
        last_exc: Exception | None = None
        for k in range(len(self.clients)):
            idx = (start + k) % len(self.clients)
            try:
                return getattr(self.clients[idx], fn_name)(*args, **kwargs)
            except Exception as exc:  # connection refused, timeout, 5xx from dead node
                last_exc = exc
                log.warning("qdrant node failed, trying next", extra={"node": self.urls[idx], "op": fn_name,
                                                                       "error": str(exc)[:200]})
        assert last_exc is not None
        raise last_exc

    def ensure_collection(self, name: str, dim: int, shards: int, replicas: int, sparse: bool = False) -> None:
        if self.call("collection_exists", name):
            return
        try:
            self.call(
                "create_collection",
                collection_name=name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE, on_disk=False),
                sparse_vectors_config=(
                    {SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)} if sparse else None),
                shard_number=shards,
                replication_factor=replicas,
                write_consistency_factor=1,
                on_disk_payload=True,
            )
            for field, schema in (("doc_id", models.PayloadSchemaType.KEYWORD),
                                  ("policy_type", models.PayloadSchemaType.KEYWORD),
                                  ("file", models.PayloadSchemaType.KEYWORD)):
                self.call("create_payload_index", collection_name=name, field_name=field, field_schema=schema)
            log.info("collection created", extra={"collection": name, "shards": shards, "replicas": replicas})
        except Exception as exc:
            if "already exists" in str(exc).lower():
                return
            raise

    def has_sparse(self, collection: str) -> bool:
        """True when the collection was created with the BM25 sparse vector (hybrid search possible)."""
        info = self.call("get_collection", collection)
        return SPARSE_NAME in (info.config.params.sparse_vectors or {})

    def doc_exists(self, collection: str, doc_id: str) -> bool:
        if not self.call("collection_exists", collection):
            return False
        res = self.call(
            "count",
            collection_name=collection,
            count_filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]),
            exact=True,
        )
        return res.count > 0

    def doc_versions(self, collection: str, doc_id: str) -> tuple[int, int] | None:
        """(extraction_version, chunking_version) of an indexed document; 1 for versions written before they were
        recorded. None if the document is not in the collection."""
        if not self.call("collection_exists", collection):
            return None
        points, _ = self.call(
            "scroll",
            collection_name=collection,
            scroll_filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]),
            limit=1,
            with_payload=["extraction_version", "chunking_version"],
            with_vectors=False,
        )
        if not points:
            return None
        pl = points[0].payload or {}
        return int(pl.get("extraction_version", 1)), int(pl.get("chunking_version", 1))

    def delete_stale_chunks(self, collection: str, doc_id: str, n_chunks: int) -> None:
        """After a re-index wrote chunks 0..n_chunks-1 (point ids are deterministic, so those overwrote the old
        ones), delete the document's chunks with a higher index left over from the previous version."""
        self.call(
            "delete",
            collection_name=collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[
                    models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                    models.FieldCondition(key="chunk_idx", range=models.Range(gte=n_chunks)),
                ])
            ),
            wait=True,
        )

    def delete_doc(self, collection: str, doc_id: str) -> None:
        self.call(
            "delete",
            collection_name=collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
            ),
            wait=True,
        )
