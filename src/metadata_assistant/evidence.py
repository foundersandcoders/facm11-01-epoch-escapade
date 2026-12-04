"""Evidence verification (#16): does each quote say what the agent claims, where it claims?

Two checks, both in code:

* **The quote is on its page.** The text extracted from a PDF differs from what a reader
  sees, so both sides are normalised first: Unicode compatibility forms (the ligature
  ``ﬁ`` becomes ``fi``), accents that pypdf extracts before their letter (``S¨a¨aksj¨arvi``
  for ``Sääksjärvi``), curly quotes and dashes, case, and all whitespace, which pypdf adds
  or drops between words. A word hyphenated at a line end matches with or without its
  hyphen. A quote that skips text with ``...`` matches when every part is on the page, in
  any order: people shorten quotes that way, as the gold set shows.
* **A stated value is in its quote.** Each entry says whether its value is ``stated``
  (written in the quote: a title, a sample size, a DOI) or ``inferred`` (a judgement from
  the quote: a study design, a CSO area). A stated value must appear in its quote after the
  same normalisation: each item of a list, and a number with or without digit grouping
  ("202 562" for 202562). Full stops are ignored in text, so a name written by the
  convention ("Iain D C Tullis") matches the byline ("Iain D. C. Tullis"). An inferred
  value cannot be checked this way; the review status (#18) treats it as weaker evidence.

A failed check fails that field, never the whole manifest. The agent sees the failures in
``check_manifest`` and ``submit_manifest`` and can fix them; what is left goes to review.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from metadata_assistant.document import Document
from metadata_assistant.fields import FieldSpec
from metadata_assistant.validator import Rule, Violation

BASES = ("stated", "inferred")

_PUNCTUATION = str.maketrans(
    {
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": "-",  # em dash
        "−": "-",  # minus sign
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "­": None,  # soft hyphen
    }
)
# A spacing accent extracted before its letter, as LaTeX-made PDFs often give it, and the
# combining accent it stands for.
_SPACING_ACCENTS = {
    "\u00a8": "\u0308",  # diaeresis
    "\u00b4": "\u0301",  # acute
    "\u02c6": "\u0302",  # circumflex
    "\u02dc": "\u0303",  # tilde
    "\u00b8": "\u0327",  # cedilla
    "\u02da": "\u030a",  # ring
    "\u02c7": "\u030c",  # caron
}
_ACCENT_BEFORE_LETTER = re.compile(f"([{''.join(_SPACING_ACCENTS)}])\\s*([^\\W\\d_])")
_LINE_END_HYPHEN = re.compile(r"(?<=\w)-[ \t]*\r?\n\s*(?=\w)")
_WHITESPACE = re.compile(r"\s+")
_ELLIPSIS = re.compile(r"\.\.\.|…|\[\.\.\.\]")
# Digit grouping in numbers: "202 562", "202,562", "202 562" (thin space after NFKC).
_DIGIT_GROUP = re.compile(r"(?<=\d)[ ,.'](?=\d{3}(?!\d))")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _clean(text: str) -> str:
    text = _ACCENT_BEFORE_LETTER.sub(lambda m: m[2] + _SPACING_ACCENTS[m[1]], text)
    return unicodedata.normalize("NFKC", text).translate(_PUNCTUATION)


def _compact(text: str) -> str:
    """Case-folded, with every whitespace character removed."""
    return _WHITESPACE.sub("", text).casefold()


def page_variants(page: str) -> tuple[str, str]:
    """A page's text in comparable form, twice: a word broken at a line end joined without
    its hyphen ("treat-\\nment" -> "treatment") and with it ("follow-\\nup" -> "follow-up")."""
    text = _clean(page)
    return (
        _compact(_LINE_END_HYPHEN.sub("", text)),
        _compact(_LINE_END_HYPHEN.sub("-", text)),
    )


def _parts(quote: str) -> list[str]:
    """The pieces of a quote between any ``...``, compacted; empty pieces dropped."""
    return [p for p in (_compact(piece) for piece in _ELLIPSIS.split(_clean(quote))) if p]


def quote_on_page(quote: str, page: str) -> bool:
    """Whether ``quote`` appears on ``page``, allowing for PDF text extraction."""
    parts = _parts(quote)
    return bool(parts) and any(all(p in text for p in parts) for text in page_variants(page))


def pages_with_quote(quote: str, document: Document) -> list[int]:
    """Every page of ``document`` the quote appears on, numbered from 1."""
    return [n for n, page in enumerate(document.pages, start=1) if quote_on_page(quote, page)]


def _number_in(value: int | float, quote: str) -> bool:
    text = _DIGIT_GROUP.sub("", _clean(quote))
    written = str(value) if isinstance(value, int) else f"{value:g}"
    return re.search(rf"(?<![\d.]){re.escape(written)}(?![\d])", text) is not None


def value_in_quote(value: Any, quote: str) -> bool:
    """Whether a stated ``value`` is written in its ``quote``: each item of a list, any
    number with or without digit grouping, and text after normalisation. A yes/no value is
    never written as such, so it is never stated."""
    if isinstance(value, list):
        return bool(value) and all(value_in_quote(item, quote) for item in value)
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int | float):
        return _number_in(value, quote)
    needle = _compact(_clean(str(value))).replace(".", "")
    return bool(needle) and needle in _compact(_clean(quote)).replace(".", "")


def redact_emails(text: str) -> str:
    """Replace email addresses with ``[email]``: quotes are stored and shown to reviewers,
    and the manifest holds no personal data beyond author names."""
    return _EMAIL.sub("[email]", text)


def verify_evidence(
    manifest: Mapping[str, Any],
    evidence: Mapping[str, Mapping[str, Any] | None],
    fields: Sequence[FieldSpec],
    document: Document,
) -> tuple[list[Violation], dict[str, dict[str, Any]]]:
    """Check every filled field's quote and, when its value is stated, the value.

    Returns the violations, one per failed check, and the facts per filled field
    (``quote_found``, ``value_in_quote``) for the evidence record and the review status
    (#18). ``value_in_quote`` is ``None`` for an inferred value.
    """
    violations: list[Violation] = []
    facts: dict[str, dict[str, Any]] = {}
    for spec in fields:
        entry = evidence.get(spec.name)
        if entry is None:
            continue
        quote, page, basis = entry["quote"], entry["page"], entry.get("basis")
        found = quote_on_page(quote, document.page(page))
        if not found:
            elsewhere = pages_with_quote(quote, document)
            where = (
                f"it is on page {', '.join(map(str, elsewhere))}"
                if elsewhere
                else "it is not found anywhere in the document; copy it exactly"
            )
            violations.append(
                Violation(
                    spec.name, Rule.QUOTE_NOT_FOUND, f"the quote is not on page {page}: {where}"
                )
            )
        in_quote = None
        if basis == "stated":
            in_quote = value_in_quote(manifest[spec.name], quote)
            if not in_quote:
                violations.append(
                    Violation(
                        spec.name,
                        Rule.NOT_IN_QUOTE,
                        f"the value is marked stated but {manifest[spec.name]!r} is not written "
                        "in its quote: quote the text that shows it, or mark it inferred if it "
                        "is your judgement",
                    )
                )
        facts[spec.name] = {"quote_found": found, "value_in_quote": in_quote}
    return violations, facts
