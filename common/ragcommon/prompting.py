"""Prompt construction and abstention logic (shared so they are unit-testable)."""
from __future__ import annotations

import re

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"
ABSTAIN_MESSAGE = (
    "I could not find enough information in the UBL Insurers policy documents to answer this question. "
    "Please rephrase it or contact UBL Insurers directly."
)

SYSTEM_PROMPT = f"""You are an insurance policy assistant for UBL Insurers. Answer ONLY from the numbered
policy excerpts provided. Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge, never guess.
2. Cite every claim with the excerpt number in square brackets, e.g. [1] or [2][3].
3. If the excerpts do not contain the information needed, reply with exactly: {ABSTAIN_TOKEN}
4. If the question is unrelated to insurance policies, reply with exactly: {ABSTAIN_TOKEN}
5. Mention relevant conditions, limits and exclusions. Be concise (max ~200 words)."""


def build_context(contexts: list[dict], max_chars: int = 12000) -> str:
    parts, used = [], 0
    for i, c in enumerate(contexts, start=1):
        src = f"{c.get('policy_label') or c.get('policy_type', '')}, {c.get('file', '')} p.{c.get('page_start', '?')}"
        if c.get("section"):
            src += f", {c['section']}"
        block = f"[{i}] ({src})\n{c['text'].strip()}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def build_messages(question: str, contexts: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Policy excerpts:\n\n{build_context(contexts)}\n\nQuestion: {question}\nAnswer:"},
    ]


def is_abstention(answer: str) -> bool:
    a = answer.strip()
    return ABSTAIN_TOKEN in a or a.lower().startswith(("i don't know", "i do not know"))


def should_abstain_on_retrieval(scores: list[float], threshold: float) -> tuple[bool, str]:
    if not scores:
        return True, "no_results"
    if max(scores) < threshold:
        return True, "low_score"
    return False, ""


_CITE_RE = re.compile(r"\[(\d+)\]")


def cited_indices(answer: str, n_contexts: int) -> list[int]:
    """0-based indices of contexts cited in the answer (in first-cited order)."""
    seen: list[int] = []
    for m in _CITE_RE.finditer(answer):
        i = int(m.group(1)) - 1
        if 0 <= i < n_contexts and i not in seen:
            seen.append(i)
    return seen
