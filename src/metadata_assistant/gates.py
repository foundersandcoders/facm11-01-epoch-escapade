"""Pre-flight gates: plain Python checks that run before the LLM sees anything.

Each gate returns a ``GateResult``. A failed result carries a named reason code, so callers,
tests and the audit trace (#19) can tell failures apart without parsing messages.

Gates, in the order they run:

1. Request validation (#9): ``check_request``. Does the request make sense?
2. Document validation (#10): is the file intact and readable? (not yet implemented)
3. Confidentiality (#12): may the LLM see it? (not yet implemented)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

# File types the pipeline accepts, by extension. Content checks (does a .pdf really hold a
# PDF?) belong to the document gate (#10). Data files such as BAM are out of scope (ADR 0001).
ALLOWED_SUFFIXES = frozenset({".pdf", ".txt"})

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"


class ReasonCode(StrEnum):
    FILE_NOT_FOUND = "file_not_found"
    NOT_A_FILE = "not_a_file"
    UNSUPPORTED_FILE_TYPE = "unsupported_file_type"
    UNSUPPORTED_DOMAIN = "unsupported_domain"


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
