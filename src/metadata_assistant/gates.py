"""Pre-flight gates: plain Python checks that run before the LLM sees anything.

Each gate returns a ``GateResult``. A failed result carries a named reason code, so callers,
tests and the audit trace (#19) can tell failures apart without parsing messages.

Gates, in the order they run:

1. Request validation (#9): ``check_request``. Does the request make sense?
2. Document validation (#10): ``check_document``. Is the file intact, readable and small
   enough?
3. Confidentiality (#12): may the LLM see it? (not yet implemented)
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pypdf

from metadata_assistant.config import DocumentLimits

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

    @classmethod
    def ok(cls, gate: str) -> GateResult:
        return cls(gate=gate, passed=True)

    @classmethod
    def fail(cls, gate: str, reason: ReasonCode, message: str) -> GateResult:
        return cls(gate=gate, passed=False, reason=reason, message=message)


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
        with _quiet_pypdf():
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


@contextmanager
def _quiet_pypdf() -> Iterator[None]:
    """pypdf logs font warnings while extracting text; they are noise for a gate."""
    logger = logging.getLogger("pypdf")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(level)
