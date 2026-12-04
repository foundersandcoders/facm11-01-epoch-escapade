"""Review status (#18): per-field confidence and the overall status, computed in code."""

import pytest

from metadata_assistant.fields import FieldSpec
from metadata_assistant.review import Confidence, Status, build_review, field_confidence
from metadata_assistant.validator import Rule, Violation


def spec(name, required=True):
    return FieldSpec(
        name=name, question="?", description="d", evidence="e", type="string", required=required
    )


def entry(basis="stated", quote_found=True, value_in_quote=True):
    return {
        "quote": "q",
        "page": 1,
        "basis": basis,
        "quote_found": quote_found,
        "value_in_quote": value_in_quote if basis == "stated" else None,
    }


PROBLEM = Violation("a", Rule.NOT_ALLOWED, "'x' is not an allowed value")


# ---- per field ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("evidence", "problems", "confidence"),
    [
        (entry(), [], Confidence.HIGH),
        (entry("inferred"), [], Confidence.MEDIUM),
        (entry(quote_found=False), [], Confidence.LOW),
        (entry(value_in_quote=False), [], Confidence.MEDIUM),  # flagged by its violation
        (entry(), [PROBLEM], Confidence.LOW),
        (entry("inferred"), [PROBLEM], Confidence.LOW),
        (None, [], Confidence.NONE),
        (None, [Violation("a", Rule.MISSING_REQUIRED, "required field is null")], Confidence.NONE),
    ],
)
def test_field_confidence(evidence, problems, confidence):
    assert field_confidence(evidence, problems) is confidence


# ---- overall --------------------------------------------------------------------------------

FIELDS = [spec("a"), spec("b"), spec("c"), spec("d", required=False)]


def review(evidence, violations=(), domain_source="rules"):
    return build_review(FIELDS, {"d": None, **evidence}, list(violations), domain_source)


def test_verified_stated_values_are_auto_accepted():
    result = review({"a": entry(), "b": entry(), "c": entry()})

    assert result["status"] == Status.AUTO_ACCEPT
    assert result["reasons"] == [] and result["fields_to_review"] == []
    assert result["fields"]["d"] == {
        "confidence": "none",
        "needs_review": False,  # an empty optional field is fine
        "required": False,
        "problems": [],
    }


def test_an_inferred_field_cannot_be_accepted_on_its_own():
    result = review({"a": entry(), "b": entry("inferred"), "c": entry()})

    assert result["status"] == Status.NEEDS_REVIEW
    assert result["fields_to_review"] == ["b"]
    assert result["fields"]["b"]["confidence"] == "medium"
    assert result["reasons"] == ["1 field(s) to check: b"]


def test_a_domain_chosen_by_the_llm_rules_out_auto_accept():
    result = review({"a": entry(), "b": entry(), "c": entry()}, domain_source="llm")

    assert result["status"] == Status.NEEDS_REVIEW
    assert result["reasons"] == ["the domain was chosen by the LLM"]


def test_a_failed_check_flags_its_field_with_the_problem():
    result = review({"a": entry(), "b": entry(), "c": entry()}, [PROBLEM])

    assert result["status"] == Status.NEEDS_REVIEW
    assert result["fields"]["a"]["confidence"] == "low"
    assert result["fields"]["a"]["problems"] == [PROBLEM.as_dict()]


def test_a_problem_with_the_whole_manifest_needs_review():
    whole = Violation(None, Rule.NOT_AN_OBJECT, "not an object")

    result = review({"a": entry(), "b": entry(), "c": entry()}, [whole])

    assert result["status"] == Status.NEEDS_REVIEW
    assert "problems with the manifest as a whole" in result["reasons"]


def test_an_empty_required_field_needs_review():
    missing = Violation("c", Rule.MISSING_REQUIRED, "required field is null")

    result = review({"a": entry(), "b": entry(), "c": None}, [missing])

    assert result["status"] == Status.NEEDS_REVIEW
    assert result["fields_to_review"] == ["c"]


def test_most_required_fields_unusable_is_rejected():
    result = review({"a": entry(), "b": None, "c": entry(quote_found=False)})

    assert result["status"] == Status.REJECTED
    assert result["reasons"] == ["2 of 3 required fields are empty or failed a check: b, c"]


def test_half_the_required_fields_unusable_is_not_rejected():
    fields = [spec("a"), spec("b")]

    result = build_review(fields, {"a": entry(), "b": None}, [], "rules")

    assert result["status"] == Status.NEEDS_REVIEW


def test_proposed_terms_are_listed_for_the_domain_owner():
    proposed = {"term": "Kaposi sarcoma", "quote": "q", "page": 2, "quote_found": True}

    result = review(
        {"a": {**entry("inferred"), "proposed_term": proposed}, "b": entry(), "c": entry()}
    )

    assert result["proposed_terms"] == [{"field": "a", **proposed}]
