"""Every real domain pack must load and its hand-written example manifest must validate."""

import json
from pathlib import Path

import jsonschema
import pytest

from metadata_assistant.fields import load_fields, manifest_json_schema

DOMAINS = Path(__file__).resolve().parents[1] / "domains"
PACKS = sorted(
    p.name for p in DOMAINS.iterdir() if (p / "fields.yaml").exists() and p.name != "_example"
)


def test_both_planned_packs_exist():
    assert PACKS == ["cancer", "railway"]


@pytest.mark.parametrize("pack", PACKS)
def test_pack_has_10_to_15_fields(pack):
    assert 10 <= len(load_fields(DOMAINS / pack / "fields.yaml")) <= 15


@pytest.mark.parametrize("pack", PACKS)
def test_example_manifest_validates(pack):
    schema = manifest_json_schema(load_fields(DOMAINS / pack / "fields.yaml"))
    manifest = json.loads((DOMAINS / pack / "example_manifest.json").read_text())

    errors = [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(manifest)]

    assert errors == []
