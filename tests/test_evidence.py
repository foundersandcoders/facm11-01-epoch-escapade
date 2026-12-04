"""Evidence verification (#16): quotes on their pages, stated values in their quotes."""

import json
from pathlib import Path

import pytest

from metadata_assistant.document import Document, load_document
from metadata_assistant.domains import load_packs
from metadata_assistant.evidence import (
    pages_with_quote,
    quote_on_page,
    redact_emails,
    value_in_quote,
    verify_evidence,
)
from metadata_assistant.validator import Rule

GOLD = Path(__file__).resolve().parent / "gold"


# ---- the quote is on its page ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("quote", "page"),
    [
        ("Breast cancer risk", "breast   cancer\nrisk"),  # case and whitespace
        ("Breastcancer risk", "Breast cancer risk"),  # pypdf drops a space
        ("first-line treatment", "first-line treat-\nment"),  # line-end hyphen dropped
        ("follow-up visits", "follow-\nup visits"),  # line-end hyphen kept
        ("efficient filter", "eﬃcient ﬁlter"),  # ligatures ffi and fi
        ("Sääksjärvi, Finland", "S¨a¨aksj¨arvi, Finland"),  # accent before letter
        ("the “open” data – here", 'the "open" data - here'),  # quotes and dashes
        ("Data are available ... on request", "Data are available from the authors on request"),
        ("on request ... Data are available", "Data are available from the authors on request"),
        ("Data available … request", "Data available on request"),
    ],
)
def test_quote_is_found_despite_pdf_extraction(quote, page):
    assert quote_on_page(quote, page)


@pytest.mark.parametrize(
    ("quote", "page"),
    [
        ("lung cancer", "breast cancer"),
        ("", "anything"),
        ("...", "anything"),
        ("open ... closed", "open access"),  # one part missing
    ],
)
def test_quote_not_on_the_page_is_not_found(quote, page):
    assert not quote_on_page(quote, page)


def test_pages_with_quote_lists_every_page_it_is_on():
    document = Document(path=Path("x.txt"), pages=("alpha beta", "gamma", "beta alpha beta"))

    assert pages_with_quote("alpha beta", document) == [1, 3]
    assert pages_with_quote("delta", document) == []


def gold_quotes():
    for path in sorted(GOLD.glob("*/*.json")):
        for name, entry in json.loads(path.read_text())["evidence"].items():
            if entry.get("quote"):
                yield pytest.param(path, entry["quote"], id=f"{path.stem}-{name}")


# Quotes in the gold labels that join text from two pages: the check is right to fail them.
ACROSS_PAGES = {"railway-08-organisation"}


@pytest.fixture(scope="module")
def gold_documents():
    cache = {}

    def get(path):
        if path not in cache:
            cache[path] = load_document(path.parent / "pdf" / f"{path.stem}.pdf")
        return cache[path]

    return get


@pytest.mark.parametrize(("path", "quote"), list(gold_quotes()))
def test_gold_quotes_are_found_in_their_pdfs(request, gold_documents, path, quote):
    """The real test of the normalisation: quotes a person copied from a PDF viewer,
    looked up in the text pypdf extracts."""
    pages = pages_with_quote(quote, gold_documents(path))

    if request.node.callspec.id in ACROSS_PAGES:
        assert pages == []
    else:
        assert pages, f"not found: {quote!r}"


# ---- a stated value is in its quote ---------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "quote"),
    [
        ("Breast", "women with breast cancer"),
        ("10.1016/S0140-6736(21)00353-0", "doi: 10.1016/s0140-6736(21)00353-0"),
        (["Usha Menon", "Aleksandra Gentry-Maharaj"], "Usha Menon, Aleksandra Gentry-Maharaj"),
        (202562, "202 562 women were randomly assigned"),
        (202562, "202,562 women"),
        (202562, "202 562 women"),  # narrow no-break space
        (30, "30 patients were enrolled"),
        (2021, "Published online May 12, 2021"),
        (0.5, "a dose of 0.5 mg"),
        (
            ["Iain D C Tullis", "D P Connolly"],
            "Iain D. C. Tullis and D.P. Connolly",
        ),  # no full stops
    ],
)
def test_stated_value_found_in_its_quote(value, quote):
    assert value_in_quote(value, quote)


@pytest.mark.parametrize(
    ("value", "quote"),
    [
        ("Lung", "women with breast cancer"),
        (["Usha Menon", "Ian Jacobs"], "Usha Menon and colleagues"),  # one item missing
        ([], "anything"),
        (30, "300 patients"),
        (30, "2030 patients"),
        (202562, "202 5620 women"),
        (True, "true"),  # a yes/no value is never stated
        (None, "anything"),
    ],
)
def test_stated_value_not_in_its_quote(value, quote):
    assert not value_in_quote(value, quote)


# ---- verify_evidence ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cancer():
    return load_packs()["cancer"]


def test_verify_evidence_fails_only_the_fields_with_bad_evidence(cancer):
    document = Document(
        path=Path("x.txt"),
        pages=("A trial in 1 200 women with breast cancer", "Randomised controlled trial"),
    )
    manifest = {
        "sample_size": 1200,
        "cancer_types": ["Breast"],
        "study_design": "randomised controlled trial",
        "title": "Ovarian screening",
    }
    evidence = {
        "sample_size": {"quote": "1 200 women", "page": 1, "basis": "stated"},
        "cancer_types": {"quote": "Randomised controlled trial", "page": 1, "basis": "inferred"},
        "study_design": {"quote": "Randomised controlled trial", "page": 2, "basis": "stated"},
        "title": {"quote": "breast cancer", "page": 1, "basis": "stated"},
        "doi": None,
    }

    violations, facts = verify_evidence(manifest, evidence, cancer.fields, document)

    assert [(v.field, v.rule) for v in violations] == [
        ("title", Rule.NOT_IN_QUOTE),
        ("cancer_types", Rule.QUOTE_NOT_FOUND),
    ]
    assert "it is on page 2" in violations[1].message
    assert facts["sample_size"] == {"quote_found": True, "value_in_quote": True}
    assert facts["cancer_types"] == {"quote_found": False, "value_in_quote": None}
    assert "doi" not in facts


def test_quote_found_nowhere_says_so(cancer):
    document = Document(path=Path("x.txt"), pages=("text",))
    evidence = {"title": {"quote": "Made up", "page": 1, "basis": "inferred"}}

    violations, _ = verify_evidence({"title": "A"}, evidence, cancer.fields, document)

    assert "not found anywhere in the document" in violations[0].message


# ---- redaction ------------------------------------------------------------------------------


def test_email_addresses_are_redacted():
    quote = "Correspondence to: u.menon@ucl.ac.uk or first.last+x@nhs.net."

    assert redact_emails(quote) == "Correspondence to: [email] or [email]."
    assert redact_emails("no address @ here") == "no address @ here"
