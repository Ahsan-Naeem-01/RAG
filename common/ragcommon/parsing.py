"""PDF parsing: native text extraction with OCR fallback for scanned pages, text cleaning,
section-heading detection, and an on-disk cache keyed by document hash (OCR runs once per file)."""
from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from dataclasses import asdict, dataclass

log = logging.getLogger(__name__)

POLICY_TYPES = {
    "motor": "motor",
    "home": "home",
    "personal-accident": "personal_accident",
    "domestic-air-travel": "travel_domestic",
    "ex.-countries": "travel_international",
    "international": "travel_international",
}

MIN_NATIVE_CHARS = 80  # below this a page is treated as scanned and OCR'd

# Bump when extraction output changes (OCR settings, cleaning). It is part of a document's identity: caches are
# named <doc_id>.v<N>.json, chunks carry it in their payload, and ingestion re-indexes documents with an older one.
#   1: OCR at 200 DPI. Missed whole lines on scanned pages (e.g. the polo/steeplechasing exclusion, PA p.2).
#   2: OCR at several resolutions, boxes fused (each single resolution misses different lines).
EXTRACTION_VERSION = 2
OCR_DPIS: tuple[int, ...] = tuple(int(d) for d in os.getenv("OCR_DPIS", "200,300,400").split(","))


class InvalidDocumentError(ValueError):
    """Raised for unreadable / empty / non-PDF uploads."""


@dataclass
class Page:
    page: int  # 1-based
    text: str
    ocr: bool


def policy_type_from_name(filename: str) -> str:
    name = filename.lower()
    for key, value in POLICY_TYPES.items():
        if key in name:
            return value
    return "other"


# ---------------------------------------------------------------- cleaning
_HEADER_PATTERNS = [
    re.compile(r"^\s*(head office:?.*|uan:.*|www\.ublinsurers\.com.*|.*@ublinsurers\.com.*)$", re.I),
    re.compile(r"^\s*(ubl\s*insurers(\s*limited)?|(lim)?ited|.*jami\s*commercial.*|.*phase-?\s*v[il1]+.*dha.*)\s*$", re.I),
    re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*this pdf document was edited with .*$", re.I),  # PDF-editor watermark
    re.compile(r"^\s*\d+\s*$"),
]

_wordninja = None
_LEGAL_WORDS = {
    "hereinafter", "hereinbefore", "hereunder", "heretofore", "hereinabove", "thereunder", "therefrom",
    "thereafter", "whatsoever", "whomsoever", "notwithstanding", "aforesaid", "aforementioned", "wheresoever",
    "howsoever", "whensoever", "therewith", "herewith", "policyholder", "policyholders", "endorsement",
    "endorsements", "underwriters", "indemnified", "indemnifiable", "beneficiary", "beneficiaries",
}


def _split_glued(token: str) -> str:
    """OCR often glues words ('accidentalexternalmeans'). Split long pure-alpha tokens."""
    global _wordninja
    m = re.match(r"^([(\"']*)([A-Za-z]+)([.,;:)\"'-]*)$", token)
    if not m or len(m.group(2)) < 9:
        return token
    pre, core, post = m.groups()
    if core.lower() in _LEGAL_WORDS:
        return token
    if _wordninja is None:
        try:
            import wordninja  # type: ignore

            _wordninja = wordninja
        except ImportError:  # pragma: no cover
            _wordninja = False
    if not _wordninja:
        return token
    parts = _wordninja.split(core.lower())
    # accept the split only if it looks like real words (avoid shredding legit long words / codes)
    if len(parts) < 2 or any(len(p) == 1 and p not in ("a", "i") for p in parts):
        return token
    if core.isupper():
        parts = [p.upper() for p in parts]
    elif core[0].isupper():
        parts[0] = parts[0].capitalize()
    return pre + " ".join(parts) + post


def clean_text(text: str, fix_glued: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "").replace("\t", " ")
    lines = []
    for line in text.splitlines():
        if any(p.match(line) for p in _HEADER_PATTERNS):
            continue
        # drop garbled right-to-left (Urdu) extraction: text layer is reversed/unusable
        letters = [c for c in line if c.isalpha()]
        if letters and sum("؀" <= c <= "ۿ" or "ﭐ" <= c <= "﻿" for c in letters) / len(letters) > 0.3:
            continue
        line = re.sub(r"[ ]{2,}", " ", line).strip()
        if fix_glued:
            line = re.sub(r"(?<=[a-z]{2})(?=[A-Z][a-z])", " ", line)  # 'TheInsured' -> 'The Insured'
            line = re.sub(r"(?<=[,;])(?=[A-Za-z])", " ", line)  # 'theft,riot' -> 'theft, riot'
            line = " ".join(_split_glued(t) for t in line.split(" "))
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_HEADING_KEYWORDS = re.compile(
    r"^(section\s*[ivx\d]+\b.*|part\s+[a-z\d]+\b.*|general\s+(exclusions|conditions)\b.*|exclusions?:?|"
    r"special\s+conditions?:?|conditions?:?|definitions?:?|claims?(\s+procedure)?:?|schedule\s+of\s+(benefits|compensation).*|"
    r"(what\s+is\s+)?(not\s+)?covered:?|table\s+of\s+benefits:?)$",
    re.I,
)


def is_heading(line: str) -> bool:
    s = line.strip()
    if not 4 <= len(s) <= 80 or s.endswith((",", ";")) or len(s.split()) > 10:
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 4:
        return False
    upper_ratio = sum(c.isupper() for c in letters) / len(letters)
    return upper_ratio > 0.8 or bool(_HEADING_KEYWORDS.match(s))


# ---------------------------------------------------------------- extraction
_ocr_engine = None


@dataclass
class _Box:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    text: str

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


def _ocr_boxes(png: bytes, scale: float) -> list[_Box]:
    """Text boxes found by RapidOCR, in page coordinates (pixel coordinates * scale)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR  # lazy: heavy import

        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(png)
    boxes = []
    for box, text, score in result or []:
        if float(score) < 0.5:
            continue
        xs, ys = [pt[0] * scale for pt in box], [pt[1] * scale for pt in box]
        boxes.append(_Box(min(xs), min(ys), max(xs), max(ys), float(score), text))
    return boxes


def _same_text_region(a: _Box, b: _Box) -> bool:
    """True when two boxes cover mostly the same stretch of the same line."""
    oy = min(a.y1, b.y1) - max(a.y0, b.y0)
    ox = min(a.x1, b.x1) - max(a.x0, b.x0)
    return oy > 0.5 * min(a.h, b.h) and ox > 0.5 * min(a.w, b.w)


def _fuse_boxes(passes: list[list[_Box]]) -> list[_Box]:
    """Union of boxes from several OCR passes, dropping duplicates of the same text region.

    The detector misses different whole lines at different resolutions, so one pass is not enough. Wider boxes win
    (they cover more of the line), then higher scores; boxes much taller than a text line (two lines merged) go last.
    """
    allb = [b for p in passes for b in p]
    if not allb:
        return []
    med_h = sorted(b.h for b in allb)[len(allb) // 2]
    kept: list[_Box] = []
    for b in sorted(allb, key=lambda b: (b.h > 1.6 * med_h, -b.w, -b.score)):
        if not any(_same_text_region(b, k) for k in kept):
            kept.append(b)
    return kept


def _assemble_lines(boxes: list[_Box]) -> str:
    """Reading order: group boxes into visual rows by y-centre, left to right inside a row."""
    items = sorted(((b.y0 + b.y1) / 2, b.h, b.x0, b.text) for b in boxes)
    lines: list[list[tuple[float, str]]] = []
    last_y, last_h = None, 0.0
    for y, h, x, text in items:
        if last_y is not None and abs(y - last_y) <= max(h, last_h) * 0.5:
            lines[-1].append((x, text))
        else:
            lines.append([(x, text)])
            last_y, last_h = y, h
    return "\n".join(" ".join(t for _, t in sorted(line)) for line in lines)


def _ocr_page(page, dpis: tuple[int, ...]) -> str:
    """OCR one PDF page at each resolution in `dpis` and fuse the results."""
    passes = [_ocr_boxes(page.get_pixmap(dpi=d).tobytes("png"), 72 / d) for d in dpis]
    return _assemble_lines(_fuse_boxes(passes))


def extract_pages(data: bytes, ocr_dpis: tuple[int, ...] = OCR_DPIS, enable_ocr: bool = True) -> list[Page]:
    import pymupdf

    if not data.startswith(b"%PDF"):
        raise InvalidDocumentError("not a PDF (missing %PDF header)")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted file
        raise InvalidDocumentError(f"cannot open PDF: {exc}") from exc
    if doc.page_count == 0:
        raise InvalidDocumentError("PDF has no pages")

    pages: list[Page] = []
    for i, p in enumerate(doc, start=1):
        native = p.get_text("text") or ""
        if len(native.strip()) >= MIN_NATIVE_CHARS or not enable_ocr:
            pages.append(Page(i, clean_text(native), ocr=False))
            continue
        pages.append(Page(i, clean_text(_ocr_page(p, ocr_dpis), fix_glued=True), ocr=True))
    if not any(pg.text.strip() for pg in pages):
        raise InvalidDocumentError("no extractable text (even after OCR)")
    return pages


def cache_filename(doc_id: str) -> str:
    return f"{doc_id}.v{EXTRACTION_VERSION}.json"


def extract_pages_cached(data: bytes, doc_id: str, cache_dir: str | None) -> list[Page]:
    """Extract pages, reusing `<cache_dir>/<doc_id>.v<EXTRACTION_VERSION>.json` if present."""
    if cache_dir:
        path = os.path.join(cache_dir, cache_filename(doc_id))
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                return [Page(**p) for p in json.load(fh)["pages"]]
    pages = extract_pages(data)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"doc_id": doc_id, "extraction_version": EXTRACTION_VERSION, "ocr_dpis": list(OCR_DPIS),
                       "pages": [asdict(p) for p in pages]}, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    return pages
