import json
import logging

import pytest

from ragcommon.chunking import chunk_pages, embedding_text
from ragcommon.ids import point_id, sha256_bytes
from ragcommon.logging_setup import JsonFormatter, redact
from ragcommon.parsing import InvalidDocumentError, Page, clean_text, extract_pages, is_heading, policy_type_from_name
from ragcommon.prompting import (
    ABSTAIN_TOKEN,
    build_messages,
    cited_indices,
    normalize_citations,
    is_abstention,
    should_abstain_on_retrieval,
)

words = lambda s: len(s.split())  # noqa: E731  deterministic token counter for tests


def _pages(n_pages=3, lines=60):
    return [Page(p, "\n".join(f"Line {p}-{i} the insured shall notify the company promptly." for i in range(lines)), False)
            for p in range(1, n_pages + 1)]


# ------------------------------------------------------------------ chunking
@pytest.mark.parametrize("size", [64, 128, 256])
def test_chunks_respect_size(size):
    chunks = chunk_pages(_pages(), size, 0.1, words)
    assert chunks
    assert all(c.n_tokens <= size for c in chunks)


def test_overlap_carries_text():
    no = chunk_pages(_pages(), 100, 0.0, words)
    ov = chunk_pages(_pages(), 100, 0.2, words)
    assert len(ov) > len(no)
    # last line of chunk 0 reappears at the start of chunk 1
    assert ov[0].text.split("\n")[-1] in ov[1].text


def test_chunk_page_metadata_and_sections():
    filler = "The company will indemnify the insured against accidental loss or damage to the car."
    pages = [Page(1, "SECTION I - LOSS OR DAMAGE\n" + "\n".join([filler] * 2), False),
             Page(2, "GENERAL EXCLUSIONS\n" + "War and nuclear risks are excluded from this policy.", False)]
    chunks = chunk_pages(pages, 40, 0.0, words)
    assert chunks[0].page_start == 1 and chunks[0].section.startswith("SECTION I")
    assert chunks[-1].page_end == 2 and chunks[-1].section == "GENERAL EXCLUSIONS"


def test_chunking_is_deterministic():
    a = [c.text for c in chunk_pages(_pages(), 128, 0.1, words)]
    b = [c.text for c in chunk_pages(_pages(), 128, 0.1, words)]
    assert a == b


def test_bad_chunk_params():
    with pytest.raises(ValueError):
        chunk_pages(_pages(), 8, 0.1, words)
    with pytest.raises(ValueError):
        chunk_pages(_pages(), 256, 0.6, words)


def test_embedding_text_has_policy_header():
    assert embedding_text("x", "motor", "SECTION I").startswith("Motor (Private Car) Insurance Policy | SECTION I")


# ------------------------------------------------------------------ ids / dedupe
def test_ids_are_deterministic():
    d = sha256_bytes(b"pdf bytes")
    assert d == sha256_bytes(b"pdf bytes") and d != sha256_bytes(b"other")
    assert point_id(d, 3) == point_id(d, 3) and point_id(d, 3) != point_id(d, 4)


# ------------------------------------------------------------------ parsing
def test_invalid_documents_raise():
    with pytest.raises(InvalidDocumentError):
        extract_pages(b"this is not a pdf")
    with pytest.raises(InvalidDocumentError):
        extract_pages(b"%PDF-1.4 garbage that is not a real pdf")


def test_policy_type_mapping():
    assert policy_type_from_name("Motor-Insurance-Policy-Wording.pdf") == "motor"
    assert policy_type_from_name("Policy-Wording-ScheduleEx.-Countries.pdf") == "travel_international"
    assert policy_type_from_name("Domestic-Air-Travel-Policy-Wording.pdf") == "travel_domestic"


def test_clean_text_removes_headers_and_fixes_glued_words():
    raw = "Head Office: 126-C Jami Commercial\nwww.ublinsurers.com\nthepaymentby the Insuredtothe Company\n12"
    out = clean_text(raw, fix_glued=True)
    assert "Head Office" not in out and "ublinsurers" not in out
    assert "the payment by" in out and "Insured to the" in out


def test_heading_detection():
    assert is_heading("SECTION II - LIABILITY TO THIRD PARTIES")
    assert is_heading("GENERAL EXCLUSIONS")
    assert not is_heading("The company will indemnify the insured against loss of or damage to the car,")


# ------------------------------------------------------------------ prompting / abstention
def test_abstain_gate():
    assert should_abstain_on_retrieval([], 0.5) == (True, "no_results")
    assert should_abstain_on_retrieval([0.3, 0.2], 0.5) == (True, "low_score")
    assert should_abstain_on_retrieval([0.7], 0.5) == (False, "")


def test_llm_abstention_detection_and_citations():
    assert is_abstention(ABSTAIN_TOKEN)
    assert not is_abstention("Flood is covered [1].")
    assert cited_indices("Covered [2] and [1][2], not [9].", 3) == [1, 0]


def test_prompt_contains_numbered_context():
    msgs = build_messages("Is theft covered?", [{"text": "Theft is covered.", "policy_type": "home", "file": "h.pdf", "page_start": 2}])
    assert msgs[0]["role"] == "system" and ABSTAIN_TOKEN in msgs[0]["content"]
    assert "[1]" in msgs[1]["content"] and "Theft is covered." in msgs[1]["content"]


# ------------------------------------------------------------------ logging
def test_secrets_are_redacted():
    assert "gsk_" not in redact("key=gsk_abcdefghijklmnopqrstuvwxyz123")
    rec = logging.makeLogRecord({"msg": "auth Bearer abc.def.ghi", "levelname": "INFO", "name": "t"})
    out = json.loads(JsonFormatter("svc").format(rec))
    assert out["service"] == "svc" and "abc.def" not in out["msg"]


def test_normalize_citations_fullwidth():
    a = normalize_citations("Flood is covered【1】 and【3†L4-L9】, see [2].")
    assert a == "Flood is covered[1] and[3], see [2]."
    assert cited_indices(a, 3) == [0, 2, 1]


# Real gpt-6-luna replies (eval/results/answers_20261203_040856.jsonl)
PROSE_DECLINES = [
    "The excerpts do not specify which documents are required to submit a motor insurance claim. [1][3][4]",
    "The excerpts do not specify the geographical coverage of the domestic air travel insurance. [1][2][3]",
    "The excerpts do not state a maximum sum insured available under the Muhafiz personal accident policy. "
    "They say only that total payments for claims in one insurance period cannot exceed the Sum Insured shown "
    "in the Schedule. [1]",
    "The provided excerpts do not mention coverage for spacecraft.",
]
REAL_ANSWERS = [
    "Under the personal accident policy, death or permanent disablement must occur within 12 calendar months of "
    "the accident. [2] The excerpts do not specify a time limit for death or disablement claims under the travel policy. [3]",
    "No. The excerpts exclude accidents under the influence of alcohol or drugs from the International Air Travel "
    "policy. [1][2] The excerpts do not provide information about a motor policy.",
    "The excerpts show different details, but do not provide enough information for a full comparison.\n\n"
    "- Domestic: Coverage applies in Pakistan except the insured's city of residence. [1]",
    "The excerpts do not list every exclusion, but the home policy excludes terrorism, war, nuclear radiation, "
    "consequential loss under the riot and strike cover, goods held in trust, bullion, unset precious stones, "
    "curios and works of art unless expressly stated, and loss from cessation of work or dispossession. [1][2][4]",
]


@pytest.mark.parametrize("answer", PROSE_DECLINES)
def test_prose_decline_is_abstention(answer):
    assert is_abstention(answer)


@pytest.mark.parametrize("answer", REAL_ANSWERS)
def test_partial_or_caveated_answer_is_not_abstention(answer):
    assert not is_abstention(answer)


# ---------------------------------------------------------------- policy routing
from ragcommon.parsing import POLICY_TYPES  # noqa: E402
from ragcommon.routing import detect_policy_type, mentioned_policies  # noqa: E402


@pytest.mark.parametrize("question,expected", [
    ("Does motor insurance cover damage caused by flooding?", "motor"),
    ("What depreciation rate applies to replacement parts for a car that is 13 to 24 months old?", "motor"),
    ("What are the major exclusions under the home insurance policy?", "home"),
    ("When is compensation payable under the personal accident (Muhafiz) policy?", "personal_accident"),
    ("What is the maximum sum insured under Muhafiz?", "personal_accident"),
    ("What is the maximum insured age under the domestic air travel policy?", "travel_domestic"),
    ("Does international travel insurance cover medical emergencies?", "travel_international"),
    ("If I lose my credit card abroad, how much can be advanced?", "travel_international"),
])
def test_single_policy_is_detected(question, expected):
    assert detect_policy_type(question) == expected


@pytest.mark.parametrize("question", [
    # several policies: filtering would drop half the answer
    "Are injuries from dangerous sports covered under the personal accident and travel policies?",
    "How do the motor and home policies treat earthquake damage?",
    "How do the domestic and international travel policies handle lost checked-in baggage?",
    "Is my car covered if I drive abroad?",
    # bare "travel" could be either travel policy
    "Does travel insurance cover damage to a spacecraft?",
    # no policy named
    "Under what circumstances can an insurance claim be rejected?",
    "What is the current price of Bitcoin?",
])
def test_no_filter_when_zero_or_several_policies(question):
    assert detect_policy_type(question) is None


def test_detected_types_exist_in_the_index():
    indexed = set(POLICY_TYPES.values())
    for q in ("motor", "home", "personal accident", "domestic", "international"):
        assert mentioned_policies(q) <= indexed
