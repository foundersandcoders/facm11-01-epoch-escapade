"""Review status (#18): how far each field can be trusted, and whether a person must look.

Everything here is computed in code from facts the checks established. The model never
rates its own confidence. Per field:

* ``high``: the value is stated, its quote is on its page, the value is written in the
  quote, and no check failed. Code has verified it end to end.
* ``medium``: the value is inferred, its quote is on its page, and no check failed. The
  quote is real, but whether it supports the judgement is not something code can check,
  so an inferred field never passes without review on its own.
* ``low``: some check failed: the value, a domain rule, the quote or the stated value.
* ``none``: the field is empty. Fine for an optional field; a required one needs review.

A field needs review unless it is ``high``, or ``none`` and optional. No field value comes
from the user: the agent never asks (#17), so that fact plays no part yet.

The overall status:

* ``rejected``: more than half of the required fields are empty or ``low``. The
  extraction failed (an unreadable scan, a document of another kind): run it again or
  label it by hand, rather than review it field by field.
* ``auto_accept``: no field needs review, and the domain was declared or chosen by the
  rules. A domain the LLM chose (#13) always needs a person to confirm it.
* ``needs_review``: everything else, with the fields to look at listed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from metadata_assistant.fields import FieldSpec
from metadata_assistant.validator import Violation


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class Status(StrEnum):
    AUTO_ACCEPT = "auto_accept"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


def field_confidence(
    evidence: Mapping[str, Any] | None, problems: Sequence[Violation]
) -> Confidence:
    """One field's confidence, from its evidence record and the problems left in it."""
    if evidence is None:  # empty; a required one carries a missing_required problem
        return Confidence.NONE
    if problems or not evidence.get("quote_found"):
        return Confidence.LOW
    if evidence.get("basis") == "stated" and evidence.get("value_in_quote"):
        return Confidence.HIGH
    return Confidence.MEDIUM


def build_review(
    fields: Sequence[FieldSpec],
    evidence: Mapping[str, Mapping[str, Any] | None],
    violations: Sequence[Violation],
    domain_source: str,
) -> dict[str, Any]:
    """The review: each field's confidence, the overall status with its reasons, and the
    vocabulary terms the agent proposed, for the domain owner."""
    by_field: dict[str | None, list[Violation]] = {}
    for v in violations:
        by_field.setdefault(v.field, []).append(v)

    reviewed: dict[str, dict[str, Any]] = {}
    for spec in fields:
        problems = by_field.get(spec.name, [])
        confidence = field_confidence(evidence.get(spec.name), problems)
        needs = confidence is not Confidence.HIGH and not (
            confidence is Confidence.NONE and not spec.required
        )
        reviewed[spec.name] = {
            "confidence": str(confidence),
            "needs_review": needs,
            "required": spec.required,
            "problems": [v.as_dict() for v in problems],
        }

    to_review = [name for name, r in reviewed.items() if r["needs_review"]]
    required = [spec.name for spec in fields if spec.required]
    unusable = [
        n for n in required if reviewed[n]["confidence"] in (Confidence.NONE, Confidence.LOW)
    ]

    reasons = []
    if len(unusable) * 2 > len(required):
        status = Status.REJECTED
        reasons.append(
            f"{len(unusable)} of {len(required)} required fields are empty or failed a check: "
            + ", ".join(unusable)
        )
    else:
        if to_review:
            reasons.append(f"{len(to_review)} field(s) to check: {', '.join(to_review)}")
        if domain_source == "llm":
            reasons.append("the domain was chosen by the LLM")
        if None in by_field:
            reasons.append("problems with the manifest as a whole")
        status = Status.NEEDS_REVIEW if reasons else Status.AUTO_ACCEPT

    proposed = [
        {"field": name, **entry["proposed_term"]}
        for name, entry in evidence.items()
        if entry is not None and entry.get("proposed_term")
    ]
    return {
        "status": str(status),
        "reasons": reasons,
        "fields_to_review": to_review,
        "fields": reviewed,
        "proposed_terms": proposed,
    }
