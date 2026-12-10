"""Token-aware, structure-aware chunking shared by ingestion (and evaluation experiments).

Pages -> units (lines/sentences tagged with page + current section) -> packed into chunks of
`chunk_size` tokens with `overlap` fraction carried over. Token counts use the embedding model's
tokenizer so "512 tokens" means 512 model tokens; falls back to a word-based estimate offline.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable

from .parsing import Page, is_heading

log = logging.getLogger(__name__)

# Bump when chunk boundaries or labels change; stored in each chunk so ingestion re-indexes older chunks.
#   1: pack lines up to chunk_size, label = section of the first line.
#   2: also start a new chunk at a heading once the current one is MIN_FILL full (no overlap across that break);
#      label = every section the chunk touches. MIN_FILL 0.80 (0.35 and 0.60 made more, smaller chunks and lower
#      recall at top-8 in the offline benchmark). Numbered/titled benefit headings are detected (parsing.is_heading).
CHUNKING_VERSION = 2
MIN_FILL = float(os.getenv("CHUNK_MIN_FILL", "0.80"))  # fraction of chunk_size a chunk must reach before a heading may close it
MAX_LABEL = 120

POLICY_LABELS = {
    "motor": "Motor (Private Car) Insurance Policy",
    "home": "Home Insurance Policy",
    "personal_accident": "Personal Accident Insurance Policy",
    "travel_domestic": "Domestic Air Travel Insurance Policy",
    "travel_international": "International Air Travel Insurance Policy",
}


@dataclass
class Chunk:
    chunk_idx: int
    text: str
    page_start: int
    page_end: int
    section: str
    n_tokens: int
    pages: list[int] = field(default_factory=list)


@dataclass
class _Unit:
    text: str
    page: int
    section: str
    n_tokens: int
    heading: bool = False


@lru_cache(maxsize=4)
def get_token_counter(model_name: str = "BAAI/bge-small-en-v1.5") -> Callable[[str], int]:
    try:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_pretrained(model_name)
        tok.no_truncation()
        return lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    except Exception as exc:  # offline / missing lib -> approximation (~1.3 tokens per word)
        log.warning("tokenizer unavailable, using word estimate", extra={"reason": str(exc)[:200]})
        return lambda s: int(len(s.split()) * 1.3) + 1


_SENT_RE = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\d])")


def _units(pages: Iterable[Page], count: Callable[[str], int], max_unit: int) -> list[_Unit]:
    units: list[_Unit] = []
    section = ""
    for pg in pages:
        for line in pg.text.split("\n"):
            line = line.strip()
            if not line:
                continue
            heading = is_heading(line)
            if heading:
                section = line[:80]
                units.append(_Unit(line, pg.page, section, count(line), heading=True))
                continue
            pieces = _SENT_RE.split(line) if count(line) > max_unit else [line]
            for piece in pieces:
                n = count(piece)
                if n > max_unit:  # hard split very long sentences by words
                    words = piece.split()
                    step = max(1, int(len(words) * max_unit / n))
                    for i in range(0, len(words), step):
                        sub = " ".join(words[i : i + step])
                        units.append(_Unit(sub, pg.page, section, count(sub)))
                else:
                    units.append(_Unit(piece, pg.page, section, n))
    return units


def chunk_pages(
    pages: list[Page],
    chunk_size: int = 512,
    overlap: float = 0.10,
    count: Callable[[str], int] | None = None,
) -> list[Chunk]:
    if chunk_size < 32:
        raise ValueError("chunk_size too small")
    if not 0 <= overlap < 0.5:
        raise ValueError("overlap must be in [0, 0.5)")
    count = count or get_token_counter()
    overlap_tokens = int(chunk_size * overlap)
    units = _units(pages, count, max_unit=max(16, chunk_size // 2))

    chunks: list[Chunk] = []
    buf: list[_Unit] = []
    buf_tokens = 0

    def emit() -> None:
        text = "\n".join(u.text for u in buf).strip()
        if not text:
            return
        pgs = sorted({u.page for u in buf})
        chunks.append(Chunk(len(chunks), text, pgs[0], pgs[-1], _label(buf), buf_tokens, pgs))

    for u in units:
        if u.heading and buf and buf_tokens >= MIN_FILL * chunk_size:
            emit()  # a new section starts a new chunk; no overlap carried across the section break
            buf, buf_tokens = [], 0
        elif buf and buf_tokens + u.n_tokens > chunk_size:
            emit()
            # carry trailing units as overlap
            carry: list[_Unit] = []
            carried = 0
            for prev in reversed(buf):
                if carried + prev.n_tokens > overlap_tokens:
                    break
                carry.insert(0, prev)
                carried += prev.n_tokens
            buf, buf_tokens = carry, carried
        buf.append(u)
        buf_tokens += u.n_tokens
    if buf and (not chunks or buf_tokens > overlap_tokens):
        emit()
    return chunks


def _label(buf: list[_Unit]) -> str:
    """Sections a chunk covers, in order ('A / B / C'), so the label is true for every part of the chunk."""
    seen: list[str] = []
    for u in buf:
        if u.section and u.section not in seen:
            seen.append(u.section)
    label = " / ".join(s.rstrip(":").strip() for s in seen)
    return label if len(label) <= MAX_LABEL else label[: MAX_LABEL - 1].rstrip() + "…"


def embedding_text(chunk_text: str, policy_type: str, section: str = "") -> str:
    """Text actually embedded: a short context header improves retrieval for terse chunks."""
    label = POLICY_LABELS.get(policy_type, policy_type)
    header = f"{label}" + (f" | {section}" if section else "")
    return f"{header}\n{chunk_text}"
