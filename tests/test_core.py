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


def test_prompt_v2_rules_and_versions():
    from ragcommon.prompting import PROMPTS, SYSTEM_PROMPT_V2, context_with_source

    assert PROMPTS["1"] != PROMPTS["2"] and ABSTAIN_TOKEN in SYSTEM_PROMPT_V2
    assert "max ~200 words" not in SYSTEM_PROMPT_V2  # list questions need complete answers
    msgs = build_messages("q", [{"text": "t", "file": "f.pdf", "page_start": 1}], system_prompt=PROMPTS["1"])
    assert msgs[0]["content"] == PROMPTS["1"]
    c = {"text": " Flood is covered. ", "policy_label": "Motor", "file": "m.pdf", "page_start": 1, "section": "SECTION I"}
    assert context_with_source(c) == "(Motor, m.pdf p.1, SECTION I)\nFlood is covered."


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


# ---------------------------------------------------------------- multi-resolution OCR fusion
from ragcommon.parsing import EXTRACTION_VERSION, _assemble_lines, _Box, _fuse_boxes, cache_filename  # noqa: E402


def _b(y, text, x0=100, x1=570, score=0.9, h=10):
    return _Box(x0, y, x1, y + h, score, text)


def test_fusion_keeps_a_line_only_one_pass_found():
    pass_a = [_b(250, "carrying aircraft"), _b(272, "of ropes or guides")]           # missed the polo line
    pass_b = [_b(250, "carrying aircraft"), _b(261, "polo, steeplechasing"), _b(272, "of ropes or guides")]
    text = _assemble_lines(_fuse_boxes([pass_a, pass_b]))
    assert text.splitlines() == ["carrying aircraft", "polo, steeplechasing", "of ropes or guides"]


def test_fusion_drops_duplicates_and_prefers_the_wider_box():
    full = _b(100, "full line text here", x0=100, x1=570, score=0.85)
    left = _b(101, "full line", x0=100, x1=300, score=0.97)  # same region, only half the line
    assert [b.text for b in _fuse_boxes([[left], [full]])] == ["full line text here"]


def test_fusion_keeps_two_halves_of_a_split_line():
    left, right = _b(100, "left half", x0=100, x1=300), _b(100, "right half", x0=320, x1=570)
    assert _assemble_lines(_fuse_boxes([[left, right]])) == "left half right half"


def test_tall_merged_box_does_not_hide_separate_lines():
    merged = _Box(100, 100, 570, 122, 0.95, "line one")         # two lines detected as one box, one recognised
    one, two = _b(100, "line one"), _b(112, "line two")
    lines = _assemble_lines(_fuse_boxes([[merged], [one, two], [_b(300, "x y z")]])).splitlines()
    assert "line one" in lines and "line two" in lines


def test_cache_filename_carries_extraction_version():
    assert cache_filename("abc") == f"abc.v{EXTRACTION_VERSION}.json"


# ------------------------------------------------------------------ hybrid retrieval (BM25 sparse vectors)
def test_sparse_vectors_and_rrf():
    from ragcommon.sparse import doc_vector, query_vector, rrf, terms

    assert terms("The Flooding of the cars") == ["flood", "car"]
    qi, qv = query_vector("Does motor insurance cover flooding?")
    di, dv = doc_vector("Loss by flood, hail or wind. Flood damage to the motor car.", avg_len=10)
    assert set(qv) == {1.0} and len(qi) == len(set(qi))
    w = dict(zip(di, dv))
    flood = query_vector("flood")[0][0]
    assert flood in qi and flood in w and w[flood] > w[query_vector("hail")[0][0]]  # tf 2 beats tf 1
    assert query_vector("the of and") == ([], [])
    fused = rrf([["a", "b", "c"], ["c", "a"]])
    assert sorted(fused, key=lambda k: -fused[k]) == ["a", "c", "b"]


def test_hybrid_collection_name():
    from ragcommon.config import Settings

    s = Settings()
    assert s.collection_name(512, 0.1).endswith("_hy") == s.hybrid


# ------------------------------------------------------------------ chunking v2: headings and tables
def test_numbered_and_titled_headings():
    for s in ("1) Medical expenses and Hospitalization abroad", "8) Loss of Passport:",
              "Loss of Checked in Baggage (Airline only):", "GENERAL EXCLUSIONS"):
        assert is_heading(s), s
    for s in ("The Company shall not be liable for:", "What It Covers?", "1. Accidental Death | 100%",
              "(2) any claim arising out of any contractual liability", "3) The insured shall notify us."):
        assert not is_heading(s), s


def test_chunk_breaks_at_heading_and_labels_sections(monkeypatch):
    import ragcommon.chunking as chunking

    monkeypatch.setattr(chunking, "MIN_FILL", 0.35)
    body = "\n".join(f"the insured shall notify the company of claim {i}." for i in range(12))  # 12 x 9 words
    pages = [Page(1, f"1) Medical expenses\n{body}\n2) Loss of credit card\n{body}", False)]
    chunks = chunk_pages(pages, 300, 0.1, words)
    assert len(chunks) == 2  # 224 words fit in 300, but the second benefit starts a new chunk
    assert chunks[0].section == "1) Medical expenses" and chunks[1].text.startswith("2) Loss of credit card")
    assert "Medical" not in chunks[1].text  # no overlap carried across a section break
    small = chunk_pages([Page(1, "Period of cover:\nshort line\nMaximum Insured Age:\nshort line", False)], 400, 0.1, words)
    assert len(small) == 1 and small[0].section == "Period of cover / Maximum Insured Age"  # tiny sections are packed together


def test_table_rows_keep_cells_together():
    import pymupdf

    from ragcommon.parsing import _table_rows

    page = pymupdf.open().new_page()
    for y, (a, b) in enumerate([("Loss of one eye", "50%"), ("Loss of thumb", "17.5%")]):
        page.insert_text((50, 100 + 20 * y), a)
        page.insert_text((300, 100 + 20 * y), b)
    assert _table_rows(page, (0, 0, 600, 800)) == ["Loss of one eye | 50%", "Loss of thumb | 17.5%"]
