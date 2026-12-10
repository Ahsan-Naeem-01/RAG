"""Prompt construction and abstention logic (shared so they are unit-testable)."""
from __future__ import annotations

import os
import re

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"
ABSTAIN_MESSAGE = (
    "I could not find enough information in the UBL Insurers policy documents to answer this question. "
    "Please rephrase it or contact UBL Insurers directly."
)

# v1: the prompt used for the first experiment grid (kept for comparisons via PROMPT_VERSION=1). Its rule 3 made the
# model open partial answers with "The excerpts do not ...", which Ragas scores as noncommittal (answer relevancy 0),
# and its ~200-word cap plus "mention exclusions" rule produced answers shorter than list questions need but padded
# with material nobody asked for.
SYSTEM_PROMPT_V1 = f"""You are an insurance policy assistant for UBL Insurers. Answer ONLY from the numbered
policy excerpts provided. Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge, never guess. Do not stretch a clause
   to a case it does not name: if no excerpt mentions the thing asked about, that counts as no information.
2. Cite every claim with the excerpt number in square brackets, e.g. [1] or [2][3].
3. If the excerpts answer only part of the question (for example one policy out of several), answer that
   part and say plainly which part the excerpts do not cover. Do not write {ABSTAIN_TOKEN} in such an answer.
4. If no excerpt contains information that answers the question, reply with exactly {ABSTAIN_TOKEN} and nothing
   else. Do not explain what the excerpts lack: a reply that would only say the excerpts do not cover the
   question must be {ABSTAIN_TOKEN}.
5. If the question is unrelated to insurance policies, reply with exactly: {ABSTAIN_TOKEN}
6. Mention relevant conditions, limits and exclusions. Be concise (max ~200 words)."""

# v2: direct answer first, complete for list questions, nothing unasked, no talk about "the excerpts".
SYSTEM_PROMPT_V2 = f"""You are an insurance policy assistant for UBL Insurers. Answer ONLY from the numbered
policy excerpts provided. Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge, never guess. Do not stretch a clause to a
   case it does not name.
2. Cite every claim with the excerpt number in square brackets, e.g. [1] or [2][3].
3. The first sentence answers the question directly (start yes/no questions with "Yes" or "No").
4. Answer exactly what was asked, and completely. When the question asks what is covered, excluded or required,
   which conditions apply, or how policies differ, list every relevant item the excerpts give, grouped by section
   or policy, with the amounts and limits stated. Do not add exclusions, conditions or other material the question
   did not ask about unless it directly limits the answer.
5. Write about the policies, never about "the excerpts", "the context" or "the documents provided". No preamble,
   no disclaimers about completeness, no repetition.
6. If the policy wording does not contain exactly what was asked but contains closely related provisions (for
   example claim conditions when asked for claim documents), say so in one short clause stated as a fact about the
   policy, e.g. "The motor policy does not list specific claim documents; it requires: ...", then give those
   provisions in full. If the question names several policies or items and only some are addressed, answer those;
   mention a named policy or item that is not addressed in at most one final sentence, stated as a fact about the
   policy wording.
7. If no excerpt answers any part of the question, or the question is unrelated to insurance policies, reply with
   exactly {ABSTAIN_TOKEN} and nothing else.
8. Use short bullet points for lists of three or more items."""

PROMPTS = {"1": SYSTEM_PROMPT_V1, "2": SYSTEM_PROMPT_V2}
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "2").strip() or "2"
SYSTEM_PROMPT = PROMPTS.get(PROMPT_VERSION, SYSTEM_PROMPT_V2)


# Large enough for 10 chunks of 512 tokens or 5 of 1,024, so top_k / chunk_size experiments send the LLM everything they
# retrieve (the old 12,000 cap silently dropped chunks: 1,024-token chunks were cut to 2 of 5).
CONTEXT_MAX_CHARS = 30000


def source_label(c: dict) -> str:
    """'Policy label, file p.N, section' header shown with each excerpt."""
    src = f"{c.get('policy_label') or c.get('policy_type', '')}, {c.get('file', '')} p.{c.get('page_start', '?')}"
    if c.get("section"):
        src += f", {c['section']}"
    return src


def context_with_source(c: dict) -> str:
    """An excerpt exactly as the LLM sees it, minus the [n] number. Evaluation judges faithfulness against this, so
    claims that attribute a fact to a policy can be checked against the policy named in the header."""
    return f"({source_label(c)})\n{c['text'].strip()}"


def build_context(contexts: list[dict], max_chars: int = CONTEXT_MAX_CHARS) -> str:
    parts, used = [], 0
    for i, c in enumerate(contexts, start=1):
        block = f"[{i}] {context_with_source(c)}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def build_messages(question: str, contexts: list[dict], max_chars: int = CONTEXT_MAX_CHARS,
                   system_prompt: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
        {"role": "user", "content": f"Policy excerpts:\n\n{build_context(contexts, max_chars)}\n\nQuestion: {question}\nAnswer:"},
    ]


# Some models decline in prose ("The excerpts do not specify X.") instead of writing the token.
_PROSE_DECLINE_RE = re.compile(
    r"^(the\s+)?((provided|given|above|policy|available)\s+)*(excerpts?|documents?|text|context|policy wording)\s+"
    r"(do|does)\s+not\s+(specify|state|provide|mention|contain|include|say|list|address|cover|establish|give|"
    r"indicate|describe|define|set out|explain)\b",
    re.IGNORECASE,
)
_PROSE_DECLINE_MAX_CHARS = 300  # longer replies carry real content after the caveat (partial answers)


def is_abstention(answer: str) -> bool:
    a = answer.strip()
    if ABSTAIN_TOKEN in a or a.lower().startswith(("i don't know", "i do not know")):
        return True
    body = re.sub(r"\s*\[\d+\]", "", a).strip()  # drop citation markers
    return len(body) <= _PROSE_DECLINE_MAX_CHARS and bool(_PROSE_DECLINE_RE.match(body))


def should_abstain_on_retrieval(scores: list[float], threshold: float) -> tuple[bool, str]:
    if not scores:
        return True, "no_results"
    if max(scores) < threshold:
        return True, "low_score"
    return False, ""


_CITE_RE = re.compile(r"\[(\d+)\]")
# gpt-oss models often cite as 【1】 or 【1†L3-L5】 instead of [1]
_ALT_CITE_RE = re.compile(r"【\s*(\d+)[^】]*】")


def normalize_citations(answer: str) -> str:
    """Rewrite non-standard citation markers to the [n] form the prompt asks for."""
    return _ALT_CITE_RE.sub(r"[\1]", answer)


def cited_indices(answer: str, n_contexts: int) -> list[int]:
    """0-based indices of contexts cited in the answer (in first-cited order)."""
    seen: list[int] = []
    for m in _CITE_RE.finditer(answer):
        i = int(m.group(1)) - 1
        if 0 <= i < n_contexts and i not in seen:
            seen.append(i)
    return seen
