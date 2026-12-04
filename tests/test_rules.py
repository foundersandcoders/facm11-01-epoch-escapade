"""Domain rules (#16): each pack's ``rules.py``, run by the validator."""

import json
from pathlib import Path

import pytest

from metadata_assistant.domains import load_packs
from metadata_assistant.validator import Rule, validate_manifest

GOLD = Path(__file__).resolve().parent / "gold"


@pytest.fixture(scope="module")
def packs():
    return load_packs()


def gold(domain, doc):
    return json.loads((GOLD / domain / f"{doc}.json").read_text())["manifest"]


def rule_problems(pack, manifest):
    return [
        (v.field, v.message)
        for v in validate_manifest(manifest, pack.fields, pack.rules)
        if v.rule is Rule.DOMAIN_RULE
    ]


def test_both_packs_have_rules(packs):
    assert packs["cancer"].rules and packs["railway"].rules


@pytest.mark.parametrize("path", sorted(GOLD.glob("*/*.json")), ids=lambda p: p.stem)
def test_gold_manifests_break_no_rule(packs, path):
    pack = packs[path.parent.name]

    assert rule_problems(pack, json.loads(path.read_text())["manifest"]) == []


# ---- cancer ---------------------------------------------------------------------------------


def test_review_design_is_a_review_without_participants(packs):
    manifest = {
        **gold("cancer", "cancer-08"),
        "document_type": "research article",
        "sample_size": 40,
    }

    assert rule_problems(packs["cancer"], manifest) == [
        (
            "document_type",
            "is 'research article' but study_design is 'systematic review or meta-analysis'",
        ),
        ("sample_size", "must be null for a systematic review or meta-analysis"),
    ]


def test_sample_size_needs_human_participants(packs):
    manifest = {**gold("cancer", "cancer-07"), "sample_size": 12}  # a mouse study

    assert rule_problems(packs["cancer"], manifest) == [
        ("sample_size", "counts human participants, but organisms has no Homo sapiens")
    ]


def test_unavailable_data_has_no_url(packs):
    manifest = {**gold("cancer", "cancer-03"), "data_url": "https://example.org/data"}

    assert [f for f, _ in rule_problems(packs["cancer"], manifest)] == ["data_url"]


@pytest.mark.parametrize(
    ("trial_id", "broken"),
    [
        ("NCT03829111", False),
        ("NCT0382911", True),
        ("ISRCTN22488978", False),
        ("ISRCTN224", True),
        ("EudraCT 2004-000123-45", False),
    ],
)
def test_trial_id_format(packs, trial_id, broken):
    manifest = {**gold("cancer", "cancer-02"), "clinical_trial_id": trial_id}

    assert bool(rule_problems(packs["cancer"], manifest)) is broken


def test_rules_see_null_for_a_value_that_failed_its_field_check(packs):
    # sample_size is the wrong type: the field check reports it, and the rule that would
    # compare it with organisms sees null instead of crashing on a string.
    manifest = {**gold("cancer", "cancer-07"), "sample_size": "twelve"}

    violations = validate_manifest(manifest, packs["cancer"].fields, packs["cancer"].rules)

    assert [(v.field, v.rule) for v in violations] == [("sample_size", Rule.WRONG_TYPE)]


# ---- railway --------------------------------------------------------------------------------


def test_investigation_report_is_an_incident_investigation(packs):
    manifest = {**gold("railway", "railway-08"), "research_method": "field measurement"}

    assert [f for f, _ in rule_problems(packs["railway"], manifest)] == ["research_method"]


def test_incident_investigation_names_its_event(packs):
    manifest = {**gold("railway", "railway-09"), "event_type": None}

    assert rule_problems(packs["railway"], manifest) == [
        ("event_type", "is null but research_method is 'incident investigation'")
    ]


def test_same_standard_written_twice(packs):
    manifest = {**gold("railway", "railway-01"), "standards_referenced": ["EN 50126", "EN50126"]}

    assert rule_problems(packs["railway"], manifest) == [
        ("standards_referenced", "'EN50126' and 'EN 50126' are the same standard")
    ]


# ---- both domains ---------------------------------------------------------------------------


@pytest.mark.parametrize(("domain", "doc"), [("cancer", "cancer-05"), ("railway", "railway-02")])
def test_author_names_have_no_full_stops(packs, domain, doc):
    authors = gold(domain, doc)["authors"]
    manifest = {**gold(domain, doc), "authors": ["D.P. Connolly", *authors[1:]]}

    assert rule_problems(packs[domain], manifest) == [
        ("authors", "'D.P. Connolly' has full stops; write initials separated by spaces")
    ]


def test_hyphens_and_apostrophes_stay_in_names(packs):
    manifest = {
        **gold("cancer", "cancer-05"),
        "authors": ["Miriam O'Hanlon", "Alex Chehrazi-Raffle"],
    }

    assert rule_problems(packs["cancer"], manifest) == []
