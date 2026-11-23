"""The gold set must stay consistent with the domain packs (format in tests/gold/README.md)."""

import json
import re
from pathlib import Path

import jsonschema
import pytest
import yaml

from metadata_assistant.fields import load_fields, manifest_json_schema

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "tests" / "gold"
DOMAINS = ("cancer", "railway")
LABELS = sorted(GOLD.glob("*/*.json"))


def label_id(path):
    return f"{path.parent.name}/{path.stem}"


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_listed_document_has_a_label_and_vice_versa(domain):
    listed = {d["id"] for d in yaml.safe_load((GOLD / domain / "documents.yaml").read_text())}
    labelled = {p.stem for p in (GOLD / domain).glob("*.json")}

    assert len(listed) == 10
    assert listed == labelled


@pytest.mark.parametrize("path", LABELS, ids=label_id)
def test_label_is_well_formed(path):
    label = json.loads(path.read_text())
    fields = load_fields(ROOT / "domains" / path.parent.name / "fields.yaml")
    schema = manifest_json_schema(fields)

    assert label["id"] == path.stem
    assert label["review"]["status"] in ("draft", "checked")

    manifest = label["manifest"]
    assert set(manifest) == {f.name for f in fields}, "manifest must list every field"
    errors = [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(manifest)]
    assert errors == []

    assert set(label["evidence"]) == set(manifest), "one evidence entry per field"
    for name, ev in label["evidence"].items():
        assert isinstance(ev["present"], bool), name
        if ev["present"]:
            assert ev.get("location"), f"{name}: present values need a location"
        else:
            assert ev.get("note"), f"{name}: absent values need a note"


# Names that mean the reviewer was not a person.
NOT_A_PERSON = re.compile(
    r"claude|llm|gpt|gemini|copilot|\bai\b|\bbot\b|model|assistant|automat", re.IGNORECASE
)


@pytest.mark.parametrize("path", LABELS, ids=label_id)
def test_review_record_is_consistent(path):
    review = json.loads(path.read_text())["review"]
    checked_by = (review.get("checked_by") or "").strip()

    if review["status"] == "draft":
        assert not checked_by, "a draft must not name a reviewer; set status to 'checked'"
        return

    assert checked_by, "a checked label must name the person who checked it"
    assert not NOT_A_PERSON.search(checked_by), (
        f"checked_by {checked_by!r} is not a person; the second check must be done by a human"
    )
    assert checked_by.casefold() != (review.get("labelled_by") or "").strip().casefold(), (
        "the reviewer must be a different person from the labeller"
    )


@pytest.mark.parametrize("path", LABELS, ids=label_id)
def test_label_has_been_checked_by_a_human(path):
    # Draft labels are allowed while the gold set is being reviewed, but they are
    # reported as expected failures so the remaining work stays visible.
    # To block merging until every label is checked, replace pytest.xfail with pytest.fail.
    review = json.loads(path.read_text())["review"]
    if review["status"] != "checked":
        pytest.xfail("draft: awaiting human review")


@pytest.mark.parametrize(("domain", "doc_id"), [("cancer", "cancer-01"), ("railway", "railway-03")])
def test_example_manifest_matches_its_gold_label(domain, doc_id):
    example = json.loads((ROOT / "domains" / domain / "example_manifest.json").read_text())
    gold = json.loads((GOLD / domain / f"{doc_id}.json").read_text())["manifest"]

    assert example == gold
