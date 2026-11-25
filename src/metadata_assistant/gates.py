"""Pre-flight gates: plain Python checks that run before the LLM sees anything.

Each gate returns a ``GateResult``. A failed result carries a named reason code, so callers,
tests and the audit trace (#19) can tell failures apart without parsing messages.

Gates, in the order they run:

1. Request validation (#9): ``check_request``. Does the request make sense?
2. Document validation (#10): ``check_document``. Is the file intact, readable and small
   enough?
3. Confidentiality (#12): ``check_confidentiality``. May the LLM see it? Enforces the
   policy table in ``policy.py`` (ADR 0001).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import pypdf

from metadata_assistant.config import DocumentLimits
from metadata_assistant.document import Document, quiet_pypdf
from metadata_assistant.policy import (
    EVIDENCE_PAGES,
    POLICY,
    Classification,
    Marking,
    find_markings,
    find_publication_evidence,
)

# File types the pipeline accepts, by extension. Content checks (does a .pdf really hold a
# PDF?) belong to the document gate (#10). Data files such as BAM are out of scope (ADR 0001).
ALLOWED_SUFFIXES = frozenset({".pdf", ".txt"})

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"


class ReasonCode(StrEnum):
    FILE_NOT_FOUND = "file_not_found"
    NOT_A_FILE = "not_a_file"
    UNSUPPORTED_FILE_TYPE = "unsupported_file_type"
    UNSUPPORTED_DOMAIN = "unsupported_domain"
    # document gate (#10)
    UNREADABLE = "unreadable"
    EMPTY_FILE = "empty_file"
    FILE_TOO_LARGE = "file_too_large"
    SIGNATURE_MISMATCH = "signature_mismatch"
    CORRUPTED = "corrupted"
    ENCRYPTED = "encrypted"
    TOO_MANY_PAGES = "too_many_pages"
    INVALID_TEXT_ENCODING = "invalid_text_encoding"
    NO_TEXT = "no_text"
    # confidentiality gate (#12)
    MISSING_CLASSIFICATION = "missing_classification"
    UNKNOWN_CLASSIFICATION = "unknown_classification"
    CLASSIFICATION_NOT_ALLOWED = "classification_not_allowed"
    MARKING_CONTRADICTS_DECLARATION = "marking_contradicts_declaration"


PDF_SIGNATURE = b"%PDF-"
# The PDF spec allows junk before the header; readers look in the first 1024 bytes.
PDF_HEADER_WINDOW = 1024
# A document with less extractable text than this is treated as having none (e.g. a scan).
MIN_TEXT_CHARS = 100


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    reason: ReasonCode | None = None
    message: str = ""
    # Facts behind the decision, for the audit trace (#19). Not used to decide anything.
    details: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def ok(cls, gate: str, **details: Any) -> GateResult:
        return cls(gate=gate, passed=True, details=details)

    @classmethod
    def fail(cls, gate: str, reason: ReasonCode, message: str, **details: Any) -> GateResult:
        return cls(gate=gate, passed=False, reason=reason, message=message, details=details)


def supported_domains(domains_dir: Path = DOMAINS_DIR) -> frozenset[str]:
    """Domain packs found on disk: folders holding a ``fields.yaml``.

    Folders whose name starts with ``_`` (such as ``_example``) are reference material for
    tests, not domains. Adding a domain means adding a folder, not editing this list.
    """
    if not domains_dir.is_dir():
        return frozenset()
    return frozenset(
        p.name
        for p in domains_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "fields.yaml").is_file()
    )


def check_request(
    path: Path,
    domain: str | None = None,
    *,
    allowed_suffixes: frozenset[str] = ALLOWED_SUFFIXES,
    domains_dir: Path = DOMAINS_DIR,
) -> GateResult:
    """Gate 1: the file exists, is a regular file of an allowed type, and the requested
    domain, if any, is supported. Returns the first failure found.

    ``domain=None`` means the user did not name one; the domain router (#13) decides later.
    """
    gate = "request"

    if not path.exists():
        return GateResult.fail(gate, ReasonCode.FILE_NOT_FOUND, f"{path} does not exist")
    if not path.is_file():
        return GateResult.fail(gate, ReasonCode.NOT_A_FILE, f"{path} is not a regular file")

    suffix = path.suffix.lower()
    if suffix not in allowed_suffixes:
        allowed = ", ".join(sorted(allowed_suffixes))
        shown = suffix or "no extension"
        return GateResult.fail(
            gate,
            ReasonCode.UNSUPPORTED_FILE_TYPE,
            f"{path.name}: file type {shown} is not supported (allowed: {allowed})",
        )

    if domain is not None:
        domains = supported_domains(domains_dir)
        if domain not in domains:
            known = ", ".join(sorted(domains)) or "none found"
            return GateResult.fail(
                gate,
                ReasonCode.UNSUPPORTED_DOMAIN,
                f"domain '{domain}' is not supported (supported: {known})",
            )

    return GateResult.ok(gate)


def check_document(path: Path, limits: DocumentLimits | None = None) -> GateResult:
    """Gate 2: the file is intact, readable, within limits and has text to extract.

    Run after ``check_request``, which has already checked the file exists and has an
    allowed extension. Returns the first failure found; nothing here calls the LLM.
    """
    gate = "document"
    limits = limits or DocumentLimits()

    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            head = f.read(PDF_HEADER_WINDOW)
    except OSError as e:
        return GateResult.fail(gate, ReasonCode.UNREADABLE, f"{path.name}: cannot be read ({e})")

    if size == 0:
        return GateResult.fail(gate, ReasonCode.EMPTY_FILE, f"{path.name} is empty")
    if size > limits.max_bytes:
        return GateResult.fail(
            gate,
            ReasonCode.FILE_TOO_LARGE,
            f"{path.name} is {size / 1024 / 1024:.1f} MB (limit {limits.max_file_mb:g} MB)",
        )

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _check_pdf(gate, path, head, limits)
    if suffix == ".txt":
        return _check_text(gate, path, head)
    return GateResult.fail(
        gate, ReasonCode.UNSUPPORTED_FILE_TYPE, f"{path.name}: no document check for {suffix}"
    )


def _check_pdf(gate: str, path: Path, head: bytes, limits: DocumentLimits) -> GateResult:
    if PDF_SIGNATURE not in head:
        return GateResult.fail(
            gate, ReasonCode.SIGNATURE_MISMATCH, f"{path.name} does not start like a PDF file"
        )

    try:
        with quiet_pypdf():
            reader = pypdf.PdfReader(path)
            if reader.is_encrypted and not reader.decrypt(""):
                # An empty user password only restricts permissions; the text is readable.
                return GateResult.fail(
                    gate, ReasonCode.ENCRYPTED, f"{path.name} is password-protected"
                )
            pages = len(reader.pages)
            if pages > limits.max_pages:
                return GateResult.fail(
                    gate,
                    ReasonCode.TOO_MANY_PAGES,
                    f"{path.name} has {pages} pages (limit {limits.max_pages})",
                )
            chars = 0
            for page in reader.pages:
                chars += len("".join((page.extract_text() or "").split()))
                if chars >= MIN_TEXT_CHARS:
                    return GateResult.ok(gate)
    except Exception as e:  # noqa: BLE001 - any parser failure means the file is unusable
        return GateResult.fail(
            gate, ReasonCode.CORRUPTED, f"{path.name} could not be parsed ({type(e).__name__})"
        )

    return GateResult.fail(
        gate,
        ReasonCode.NO_TEXT,
        f"{path.name} has no extractable text (scanned or image-only PDF?)",
    )


def _check_text(gate: str, path: Path, head: bytes) -> GateResult:
    data = path.read_bytes()
    if head.startswith(PDF_SIGNATURE) or b"\x00" in data:
        return GateResult.fail(
            gate, ReasonCode.SIGNATURE_MISMATCH, f"{path.name} holds binary data, not text"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return GateResult.fail(
            gate,
            ReasonCode.INVALID_TEXT_ENCODING,
            f"{path.name} is not valid UTF-8 (byte {e.start})",
        )
    if len("".join(text.split())) < MIN_TEXT_CHARS:
        return GateResult.fail(gate, ReasonCode.NO_TEXT, f"{path.name} has almost no text")
    return GateResult.ok(gate)


def check_confidentiality(
    declared: str | None, document: Document, *, declared_via: str = "--classification"
) -> GateResult:
    """Gate 3: the document's classification allows the run, and nothing in the text
    contradicts it.

    The classification is the user's declaration or, when there is none, ``public`` inferred
    from evidence of publication on the first pages (ADR 0002). Fails closed: no declaration
    and no evidence, an unknown level, any level other than ``public``, or any
    confidentiality marking blocks the run (ADR 0001).

    ``declared_via`` records how the declaration was given: the ``--classification`` flag,
    or the user's answer when the CLI asked (``"prompt"``).

    On success, ``details`` says where the classification came from, what the LLM may see
    and which tools are enabled.
    """
    gate = "confidentiality"
    markings = find_markings(document.pages)
    facts: dict[str, Any] = {
        "declared": declared,
        "markings": [{"page": m.page, "text": m.text, "implies": str(m.implies)} for m in markings],
    }

    if declared is None or not declared.strip():
        return _infer_public(gate, document, markings, facts)

    facts["source"] = "declared"
    facts["declared_via"] = declared_via
    try:
        level = Classification(declared.strip().lower())
    except ValueError:
        return GateResult.fail(
            gate,
            ReasonCode.UNKNOWN_CLASSIFICATION,
            f"unknown classification '{declared}' (known: {_LEVELS})",
            **facts,
        )
    facts["level"] = str(level)

    policy = POLICY[level]
    if not policy.allowed:
        return GateResult.fail(
            gate,
            ReasonCode.CLASSIFICATION_NOT_ALLOWED,
            f"documents classified '{level}' may not be sent to the LLM (ADR 0001)",
            **facts,
        )
    if markings:
        return _marked(gate, f"declared '{level}'", markings, facts)

    return GateResult.ok(gate, **facts, llm_sees=policy.llm_sees, tools=sorted(policy.tools))


_LEVELS = ", ".join(c.value for c in Classification)


def _infer_public(
    gate: str, document: Document, markings: list[Marking], facts: dict[str, Any]
) -> GateResult:
    """No declaration: the document counts as public only with evidence of publication on
    its first pages and no marking anywhere (ADR 0002)."""
    if markings:
        return _marked(gate, "no classification declared", markings, facts)

    evidence = find_publication_evidence(document.pages)
    facts["evidence"] = [{"page": e.page, "kind": e.kind, "text": e.text} for e in evidence]
    if not evidence:
        return GateResult.fail(
            gate,
            ReasonCode.MISSING_CLASSIFICATION,
            "no classification declared and no evidence of publication on the first "
            f"{EVIDENCE_PAGES} pages (looked for a DOI, an arXiv identifier, an open licence "
            f"or an 'available at' public URL); pass --classification ({_LEVELS})",
            **facts,
        )

    level = Classification.PUBLIC
    policy = POLICY[level]
    facts.update(source="evidence of publication", level=str(level))
    return GateResult.ok(gate, **facts, llm_sees=policy.llm_sees, tools=sorted(policy.tools))


def _marked(gate: str, why: str, markings: list[Marking], facts: dict[str, Any]) -> GateResult:
    shown = "; ".join(f"page {m.page}: '{m.text}'" for m in markings[:3])
    more = f" and {len(markings) - 3} more" if len(markings) > 3 else ""
    return GateResult.fail(
        gate,
        ReasonCode.MARKING_CONTRADICTS_DECLARATION,
        f"{why} but the document is marked: {shown}{more}",
        **facts,
    )
