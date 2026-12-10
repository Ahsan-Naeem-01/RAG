"""Environment-driven settings shared by every service."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _b(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    service_name: str = field(default_factory=lambda: os.getenv("SERVICE_NAME", "rag"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # embeddings / chunking
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    chunk_size: int = field(default_factory=lambda: _i("CHUNK_SIZE", 512))
    chunk_overlap: float = field(default_factory=lambda: _f("CHUNK_OVERLAP", 0.10))

    # retrieval
    top_k: int = field(default_factory=lambda: _i("TOP_K", 8))
    rerank: bool = field(default_factory=lambda: _b("RERANK"))
    rerank_model: str = field(default_factory=lambda: os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))
    abstain_threshold: float = field(default_factory=lambda: _f("ABSTAIN_THRESHOLD", 0.60))
    policy_filter: bool = field(default_factory=lambda: _b("POLICY_FILTER", "true"))  # see ragcommon.routing
    # BM25 sparse vectors + dense, fused by RRF (ragcommon.sparse). New collections get the sparse vector and a "_hy"
    # suffix; dense-only collections (the first experiment grid) keep working and are searched dense-only.
    hybrid: bool = field(default_factory=lambda: _b("HYBRID", "true"))

    # qdrant
    qdrant_urls: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            u.strip() for u in os.getenv("QDRANT_URLS", "http://qdrant-1:6333").split(",") if u.strip()
        )
    )
    qdrant_shards: int = field(default_factory=lambda: _i("QDRANT_SHARDS", 3))
    qdrant_replicas: int = field(default_factory=lambda: _i("QDRANT_REPLICAS", 2))
    collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", ""))

    # downstream service urls
    embedding_url: str = field(default_factory=lambda: os.getenv("EMBEDDING_URL", "http://embedding:8000"))
    retrieval_url: str = field(default_factory=lambda: os.getenv("RETRIEVAL_URL", "http://retrieval:8000"))
    generation_url: str = field(default_factory=lambda: os.getenv("GENERATION_URL", "http://generation:8000"))
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://redis:6379/0"))

    # http behaviour
    http_timeout_s: float = field(default_factory=lambda: _f("HTTP_TIMEOUT_S", 30))
    http_retries: int = field(default_factory=lambda: _i("HTTP_RETRIES", 3))

    # cache
    cache_enabled: bool = field(default_factory=lambda: _b("CACHE_ENABLED", "true"))
    cache_ttl_s: int = field(default_factory=lambda: _i("CACHE_TTL_S", 3600))

    def collection_name(self, chunk_size: int | None = None, overlap: float | None = None) -> str:
        """Collection name encodes the chunking config so experiments can coexist."""
        if self.collection and chunk_size is None and overlap is None:
            return self.collection
        cs = chunk_size or self.chunk_size
        ov = self.chunk_overlap if overlap is None else overlap
        return f"policies_c{cs}_o{int(round(ov * 100))}" + ("_hy" if self.hybrid else "")


def get_settings() -> Settings:
    return Settings()
