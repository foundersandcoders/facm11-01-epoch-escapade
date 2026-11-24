"""Confidentiality gate (#12): enforces ADR 0001 before the LLM sees anything."""

from pathlib import Path

import pytest

from metadata_assistant.document import Document, load_document
from metadata_assistant.gates import ReasonCode, check_confidentiality
from metadata_assistant.policy import (
    DOCUMENT_TOOLS,
    POLICY,
    Classification,
    find_markings,
)
from metadata_assistant.tools import make_document_tools

GOLD = Path(__file__).resolve().parent / "gold"
BODY = "We report a cohort study of 1,200 patients treated for ovarian cancer. "


def doc(*pages: str) -> Document:
    return Document(path=Path("memo.txt"), pages=pages)


# ---- the policy table ----------------------------------------------------------------------


def test_policy_covers_every_level():
    assert set(POLICY) == set(Classification)


def test_only_public_is_allowed_and_sees_the_full_text():
    assert {level for level, p in POLICY.items() if p.allowed} == {Classification.PUBLIC}
    assert POLICY[Classification.PUBLIC].llm_sees == "full text"
    assert POLICY[Classification.PUBLIC].tools == DOCUMENT_TOOLS


@pytest.mark.parametrize("level", ["internal", "confidential", "restricted"])
def test_blocked_levels_see_nothing_and_have_no_tools(level):
    policy = POLICY[Classification(level)]

    assert policy.llm_sees == "nothing"
    assert policy.tools == frozenset()


def test_policy_tool_names_match_the_real_tools():
    tools = make_document_tools(doc("text"))

    assert {t.name for t in tools} == DOCUMENT_TOOLS


# ---- declarations --------------------------------------------------------------------------


def test_public_unmarked_document_passes():
    result = check_confidentiality("public", doc(BODY))

    assert result.passed
    assert result.details["llm_sees"] == "full text"
    assert result.details["tools"] == ["read_pages", "search_document"]
    assert result.details["markings"] == []


def test_declaration_ignores_case_and_spaces():
    assert check_confidentiality("  Public ", doc(BODY)).passed


@pytest.mark.parametrize("declared", [None, "", "   "])
def test_missing_declaration_is_blocked(declared):
    result = check_confidentiality(declared, doc(BODY))

    assert result.reason is ReasonCode.MISSING_CLASSIFICATION


@pytest.mark.parametrize("declared", ["open", "secret", "publik"])
def test_unknown_declaration_is_blocked(declared):
    result = check_confidentiality(declared, doc(BODY))

    assert result.reason is ReasonCode.UNKNOWN_CLASSIFICATION
    assert "public, internal, confidential, restricted" in result.message


@pytest.mark.parametrize("declared", ["internal", "confidential", "restricted"])
def test_non_public_levels_are_blocked(declared):
    result = check_confidentiality(declared, doc(BODY))

    assert result.reason is ReasonCode.CLASSIFICATION_NOT_ALLOWED
    assert result.details["level"] == declared


# ---- markings ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "implies"),
    [
        ("CONFIDENTIAL", "confidential"),
        ("  ** STRICTLY CONFIDENTIAL **", "confidential"),
        ("INTERNAL USE ONLY", "internal"),
        ("RESTRICTED", "restricted"),
        ("This report is for internal use only.", "internal"),
        ("Draft. Not for distribution.", "confidential"),
        ("Please do not forward this email.", "confidential"),
        ("Commercial-in-confidence", "confidential"),
        ("Private and Confidential", "confidential"),
        ("OFFICIAL-SENSITIVE", "restricted"),
        ("Contains patient identifiable data.", "restricted"),
    ],
)
def test_markings_are_found(text, implies):
    markings = find_markings([BODY, text + "\n" + BODY])

    assert markings, text
    assert markings[0].page == 2
    assert str(markings[0].implies) == implies


@pytest.mark.parametrize(
    "text",
    [
        "All outcome data were kept confidential until unmasking.",
        "to protect the confidentiality of the data",
        "Restricted\nUnrestricted",  # table cells, not a header marking
        "Confidential",  # a capitalised word on its own line, not in capitals
        "internal validation cohort",
        "restricted to patients over 18",
        "the internal use of resources",
    ],
)
def test_ordinary_wording_is_not_a_marking(text):
    assert find_markings([text]) == []


def test_marked_document_declared_public_is_blocked():
    result = check_confidentiality("public", doc(BODY, "CONFIDENTIAL\n" + BODY))

    assert result.reason is ReasonCode.MARKING_CONTRADICTS_DECLARATION
    assert "page 2: 'CONFIDENTIAL'" in result.message
    assert result.details["markings"] == [
        {"page": 2, "text": "CONFIDENTIAL", "implies": "confidential"}
    ]


def test_a_marking_is_reported_once():
    markings = find_markings(["STRICTLY CONFIDENTIAL"])

    assert len(markings) == 1


def test_many_markings_are_summarised():
    result = check_confidentiality("public", doc(*["INTERNAL USE ONLY\n" + BODY] * 5))

    assert result.message.endswith("and 2 more")


# ---- the gold set --------------------------------------------------------------------------

GOLD_PDFS = sorted(GOLD.glob("*/pdf/*.pdf"))


@pytest.mark.skipif(not GOLD_PDFS, reason="gold PDFs not present")
@pytest.mark.parametrize("path", GOLD_PDFS, ids=lambda p: p.stem)
def test_every_gold_pdf_passes_as_public(path):
    result = check_confidentiality("public", load_document(path))

    assert result.passed, result.message
