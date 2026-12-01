"""Token-aware, structure-aware chunking shared by ingestion (and evaluation experiments).

Pages -> units (lines/sentences tagged with page + current section) -> packed into chunks of
`chunk_size` tokens with `overlap` fraction carried over. Token counts use the embedding model's
tokenizer so "512 tokens" means 512 model tokens; falls back to a word-based estimate offline.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable

from .parsing import Page, is_heading

log = logging.getLogger(__name__)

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
            if is_heading(line):
                section = line[:80]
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
        # section of the first unit that has one (chunk may start mid-section)
        section = next((u.section for u in buf if u.section), "")
        chunks.append(Chunk(len(chunks), text, pgs[0], pgs[-1], section, buf_tokens, pgs))

    for u in units:
        if buf and buf_tokens + u.n_tokens > chunk_size:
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


def embedding_text(chunk_text: str, policy_type: str, section: str = "") -> str:
    """Text actually embedded: a short context header improves retrieval for terse chunks."""
    label = POLICY_LABELS.get(policy_type, policy_type)
    header = f"{label}" + (f" | {section}" if section else "")
    return f"{header}\n{chunk_text}"
