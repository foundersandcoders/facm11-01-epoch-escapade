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
    find_publication_evidence,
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
def test_every_gold_pdf_passes_declared_public_and_with_no_declaration(path):
    document = load_document(path)  # slow: extract once, check both ways

    declared = check_confidentiality("public", document)
    inferred = check_confidentiality(None, document)

    assert declared.passed, declared.message
    assert inferred.passed, inferred.message
    assert inferred.details["source"] == "evidence of publication"
    assert inferred.details["evidence"]


# ---- evidence of publication (ADR 0002) ----------------------------------------------------

RAIB_NOTICE = (
    "Crown copyright 2026\nYou may reuse this document/publication (not including departmental "
    "or agency logos) free of charge in any format or medium. This document/publication is "
    "also available at www.gov.uk/raib."
)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("https://doi.org/10.1016/j.ejtl.2025.100161", "doi"),
        ("DOI: 10.1038/s41586-020-2649-2.", "doi"),
        ("arXiv:2308.02572v5 [eess.SY] 2 Jul 2025", "arxiv"),
        (
            "This article is licensed under a Creative Commons Attribution 4.0 licence.",
            "open_licence",
        ),
        ("Published under CC BY-NC-ND 4.0", "open_licence"),
        ("Licensed under the Open Government Licence v3.0.", "open_licence"),
        ("You may reuse this information free of charge.", "open_licence"),
        ("The full report is available at https://www.example.org/report.pdf", "public_url"),
        ("Also available from: www.gov.uk/raib", "public_url"),
    ],
)
def test_evidence_of_publication_is_found(text, kind):
    evidence = find_publication_evidence([BODY, text])

    assert [e.kind for e in evidence] == [kind]
    assert evidence[0].page == 2


@pytest.mark.parametrize(
    "text",
    [
        "© Crown copyright 2026",
        "Copyright © 2026 Network Rail. All rights reserved.",
        "The minutes are available at https://intranet.example.org/minutes",
        "The draft is available on https://example.sharepoint.com/sites/team",
        "This information is not available at present.",
    ],
)
def test_copyright_and_private_links_are_not_evidence(text):
    assert find_publication_evidence([text]) == []


def test_evidence_after_page_3_is_ignored():
    pages = [BODY, BODY, BODY, "DOI: 10.1038/s41586-020-2649-2"]

    assert find_publication_evidence(pages) == []


def test_no_declaration_with_evidence_passes_as_public():
    result = check_confidentiality(None, doc("A cohort study.", RAIB_NOTICE))

    assert result.passed
    assert result.details["source"] == "evidence of publication"
    assert result.details["level"] == "public"
    assert result.details["tools"] == ["read_pages", "search_document"]
    assert {(e["page"], e["kind"]) for e in result.details["evidence"]} == {
        (2, "open_licence"),
        (2, "public_url"),
    }


def test_crown_copyright_alone_is_not_enough():
    result = check_confidentiality(None, doc(BODY, "© Crown copyright 2026\n" + BODY))

    assert result.reason is ReasonCode.MISSING_CLASSIFICATION
    assert "DOI" in result.message and "--classification" in result.message


def test_evidence_does_not_override_a_marking():
    result = check_confidentiality(None, doc("DOI: 10.1038/s41586-020-2649-2", "INTERNAL USE ONLY"))

    assert result.reason is ReasonCode.MARKING_CONTRADICTS_DECLARATION
    assert result.message.startswith("no classification declared but the document is marked")


def test_a_declaration_is_used_even_when_evidence_exists():
    result = check_confidentiality("confidential", doc("DOI: 10.1038/s41586-020-2649-2"))

    assert result.reason is ReasonCode.CLASSIFICATION_NOT_ALLOWED
    assert result.details["source"] == "declared"
