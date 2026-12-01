"""Manifest validator (C1, #15): deliberately wrong manifests, checked with no LLM."""

import json
from pathlib import Path

import pytest

from metadata_assistant.domains import load_packs
from metadata_assistant.fields import load_fields
from metadata_assistant.validator import (
    Rule,
    Violation,
    report,
    validate_json,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "tests" / "gold"
EXAMPLE = load_fields(ROOT / "domains" / "_example" / "fields.yaml")

# A valid manifest for the _example pack: every field, required and optional.
VALID = {
    "title": "A cohort study",
    "publication_year": 2024,
    "study_type": "cohort",
    "keywords": ["breast cancer"],
    "license": "CC BY 4.0",
    "data_url": "https://zenodo.org/records/1",
}


@pytest.fixture(scope="module")
def packs():
    return load_packs()


def rules(manifest, fields=EXAMPLE):
    return [(v.field, v.rule) for v in validate_manifest(manifest, fields)]


def with_(**changes):
    manifest = dict(VALID)
    for name, value in changes.items():
        if value is ...:
            del manifest[name]
        else:
            manifest[name] = value
    return manifest


# ---- valid manifests ----------------------------------------------------------------------


def test_valid_manifest_has_no_violations():
    assert validate_manifest(VALID, EXAMPLE) == []


def test_optional_fields_may_be_null_or_absent():
    assert rules(with_(license=None, data_url=...)) == []


@pytest.mark.parametrize("path", sorted(GOLD.glob("*/*.json")), ids=lambda p: p.stem)
def test_every_gold_manifest_is_valid(packs, path):
    manifest = json.loads(path.read_text())["manifest"]

    assert validate_manifest(manifest, packs[path.parent.name].fields) == []


@pytest.mark.parametrize("domain", ["cancer", "railway"])
def test_example_manifests_are_valid(packs, domain):
    text = (ROOT / "domains" / domain / "example_manifest.json").read_text()

    assert validate_json(text, packs[domain].fields) == []


# ---- the manifest as a whole --------------------------------------------------------------


def test_invalid_json_is_reported():
    [violation] = validate_json('{"title": "A",', EXAMPLE)

    assert violation.field is None
    assert violation.rule is Rule.INVALID_JSON
    assert "line 1" in violation.message


@pytest.mark.parametrize("manifest", [[], "A title", None, 3])
def test_manifest_must_be_an_object(manifest):
    assert rules(manifest) == [(None, Rule.NOT_AN_OBJECT)]


# ---- one wrong field at a time ------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"title": ...}, ("title", Rule.MISSING_REQUIRED)),
        ({"title": None}, ("title", Rule.MISSING_REQUIRED)),
        ({"keywords": []}, ("keywords", Rule.TOO_FEW)),
        ({"invented": "x"}, ("invented", Rule.UNKNOWN_FIELD)),
        ({"study_type": "anecdote"}, ("study_type", Rule.NOT_ALLOWED)),
        ({"study_type": "Cohort"}, ("study_type", Rule.NOT_ALLOWED)),  # never case-folded
        ({"publication_year": "2024"}, ("publication_year", Rule.WRONG_TYPE)),
        ({"publication_year": 2024.0}, ("publication_year", Rule.WRONG_TYPE)),
        ({"publication_year": True}, ("publication_year", Rule.WRONG_TYPE)),
        ({"publication_year": 1700}, ("publication_year", Rule.OUT_OF_RANGE)),
        ({"keywords": "breast cancer"}, ("keywords", Rule.WRONG_TYPE)),
        ({"keywords": ["a", "a"]}, ("keywords", Rule.DUPLICATE)),
        ({"keywords": ["a"] + [f"k{i}" for i in range(8)]}, ("keywords", Rule.TOO_MANY)),
        ({"keywords": ["a", 3]}, ("keywords", Rule.WRONG_TYPE)),
        ({"keywords": ["a", ""]}, ("keywords", Rule.BLANK)),
        ({"keywords": ["a", "   "]}, ("keywords", Rule.BLANK)),
        ({"title": ""}, ("title", Rule.BLANK)),
        ({"title": " \n "}, ("title", Rule.BLANK)),
        ({"title": "x" * 1001}, ("title", Rule.TOO_LONG)),
        ({"data_url": "www.zenodo.org"}, ("data_url", Rule.BAD_FORMAT)),
        ({"data_url": 42}, ("data_url", Rule.WRONG_TYPE)),
        ({"license": "Apache-2.0"}, ("license", Rule.NOT_ALLOWED)),
    ],
)
def test_each_wrong_value_gives_one_violation(changes, expected):
    assert rules(with_(**changes)) == [expected]


def test_doi_and_date_formats(tmp_path):
    path = tmp_path / "fields.yaml"
    path.write_text(
        "doi: {question: Q, description: D, evidence: E, type: doi, required: false}\n"
        "issued: {question: Q, description: D, evidence: E, type: date, required: false}\n"
    )
    fields = load_fields(path)

    assert rules({"doi": "10.1016/S0140-6736(21)00731-5", "issued": "2024-02-29"}, fields) == []
    assert rules({"doi": "https://doi.org/10.1/x"}, fields) == [("doi", Rule.BAD_FORMAT)]
    assert rules({"issued": "29/02/2024"}, fields) == [("issued", Rule.BAD_FORMAT)]
    assert rules({"issued": "2023-02-29"}, fields) == [("issued", Rule.BAD_FORMAT)]


# ---- reporting ----------------------------------------------------------------------------


def test_every_violation_is_reported_in_field_order():
    manifest = with_(title=..., study_type="anecdote", keywords=["a", "a"], invented=1)

    assert rules(manifest) == [
        ("title", Rule.MISSING_REQUIRED),
        ("study_type", Rule.NOT_ALLOWED),
        ("keywords", Rule.DUPLICATE),
        ("invented", Rule.UNKNOWN_FIELD),
    ]


def test_messages_say_what_is_allowed():
    [violation] = validate_manifest(with_(study_type="anecdote"), EXAMPLE)

    assert "'anecdote' is not an allowed value" in violation.message
    assert "cohort" in violation.message


def test_list_item_messages_name_the_item():
    [violation] = validate_manifest(with_(keywords=["a", 3]), EXAMPLE)

    assert violation.message.startswith("item 2:")


def test_report_is_machine_readable():
    violations = [Violation("title", Rule.MISSING_REQUIRED, "required field is missing")]

    result = report(violations)

    assert json.loads(json.dumps(result)) == {
        "valid": False,
        "errors": [
            {"field": "title", "rule": "missing_required", "message": "required field is missing"}
        ],
    }
    assert report([]) == {"valid": True, "errors": []}
