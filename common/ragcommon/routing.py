"""Query routing: restrict retrieval to one policy when the question names exactly one.

The five policy wordings share a lot of vocabulary ("exclusions", "claims", "sum insured"), so pure vector search
often returns the right topic from the wrong policy. When a question names a single policy, filtering on the
`policy_type` payload (indexed in Qdrant) keeps all top-k chunks inside that policy.

The detector is deliberately conservative: it returns None (no filter) when no policy or more than one policy is
mentioned, including a bare "travel" that could mean either travel policy. A miss only means no filter.
"""
from __future__ import annotations

import re

# values must match ragcommon.parsing.POLICY_TYPES (the `policy_type` payload written at ingestion)
_POLICY_PATTERNS: dict[str, re.Pattern[str]] = {
    "motor": re.compile(r"\bmotor\b|\bcars?\b|\bvehicles?\b", re.IGNORECASE),
    "home": re.compile(r"\bhomes?\b|\bhouses?\b|\bhousehold\b", re.IGNORECASE),
    "personal_accident": re.compile(r"\bpersonal[\s-]+accident\b|\bmuhafiz\b", re.IGNORECASE),
    "travel_domestic": re.compile(r"\bdomestic\b", re.IGNORECASE),
    "travel_international": re.compile(r"\binternational\b|\babroad\b|\boverseas\b", re.IGNORECASE),
}
_TRAVEL = re.compile(r"\btravel\b", re.IGNORECASE)
_TRAVEL_TYPES = {"travel_domestic", "travel_international"}


def mentioned_policies(question: str) -> set[str]:
    """Policy types named in the question; 'travel_any' for a bare mention of travel cover."""
    found = {name for name, pat in _POLICY_PATTERNS.items() if pat.search(question)}
    if _TRAVEL.search(question) and not found & _TRAVEL_TYPES:
        found.add("travel_any")
    return found


def detect_policy_type(question: str) -> str | None:
    """The single policy type the question is about, or None when it names zero or several."""
    found = mentioned_policies(question)
    if len(found) == 1 and "travel_any" not in found:
        return next(iter(found))
    return None
