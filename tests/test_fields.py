import json
from pathlib import Path

import jsonschema
import pytest

from metadata_assistant.fields import (
    FieldSpecError,
    load_fields,
    manifest_json_schema,
    render_field_instructions,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "domains" / "_example" / "fields.yaml"


def write(tmp_path, text):
    path = tmp_path / "fields.yaml"
    path.write_text(text)
    return path


def minimal(**overrides):
    spec = {
        "question": "What is the title?",
        "description": "The document title.",
        "evidence": "The title on the first page.",
        "type": "string",
        "required": True,
        "group": "identification",
    }
    spec.update(overrides)
    return spec


def write_spec(tmp_path, **overrides):
    return write(tmp_path, json.dumps({"title": minimal(**overrides)}))


@pytest.fixture
def schema():
    return manifest_json_schema(load_fields(EXAMPLE))


def is_valid(schema, manifest):
    return jsonschema.Draft202012Validator(schema).is_valid(manifest)


VALID = {
    "title": "A cohort study",
    "publication_year": 2024,
    "study_type": "cohort",
    "keywords": ["breast cancer"],
}


# --- loading -----------------------------------------------------------------------------


def test_example_pack_loads():
    fields = load_fields(EXAMPLE)

    assert [f.name for f in fields][:2] == ["title", "publication_year"]
    assert all(f.question and f.evidence for f in fields)


def test_missing_keys_are_named(tmp_path):
    path = write(tmp_path, json.dumps({"title": {"question": "What is the title?"}}))

    with pytest.raises(FieldSpecError, match="field 'title': missing keys: description"):
        load_fields(path)


def test_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(FieldSpecError, match="unknown keys: answer_min"):
        load_fields(write_spec(tmp_path, answer_min=1))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"type": "str"}, "type 'str' is not one of"),
        ({"group": "misc"}, "group 'misc' is not one of"),
        ({"required": "yes"}, "'required' must be true or false"),
        ({"type": "year", "options": ["2024"]}, "options are only allowed"),
        ({"options": ["a", "a"]}, "duplicates"),
        ({"options": ["a"], "option_descriptions": {"b": "?"}}, "unknown options: b"),
        ({"min_items": 1}, "only allowed for list"),
        ({"type": "list[string]", "min_items": 3, "max_items": 2}, "greater than"),
        ({"type": "list[string]", "min_items": 0}, "required list needs min_items"),
        ({"type": "year", "max_length": 4}, "max_length is only allowed"),
        ({"max_length": True}, "must be an integer"),
        ({"question": "  "}, "'question' must be a non-empty string"),
    ],
)
def test_malformed_specs_are_rejected(tmp_path, overrides, message):
    with pytest.raises(FieldSpecError, match=message):
        load_fields(write_spec(tmp_path, **overrides))


def test_group_is_optional(tmp_path):
    spec = minimal()
    del spec["group"]

    [field] = load_fields(write(tmp_path, json.dumps({"title": spec})))

    assert field.group is None


def test_field_names_must_be_identifiers(tmp_path):
    with pytest.raises(FieldSpecError, match="snake_case"):
        load_fields(write(tmp_path, json.dumps({"study type": minimal()})))


def test_empty_or_invalid_yaml_is_rejected(tmp_path):
    with pytest.raises(FieldSpecError, match="mapping"):
        load_fields(write(tmp_path, ""))
    with pytest.raises(FieldSpecError, match="not valid YAML"):
        load_fields(write(tmp_path, "title: [unclosed"))


# --- generated JSON Schema ---------------------------------------------------------------


def test_generated_schema_is_itself_valid(schema):
    jsonschema.Draft202012Validator.check_schema(schema)


def test_valid_manifest_passes(schema):
    assert is_valid(schema, VALID)


def test_required_field_must_be_present_and_not_null(schema):
    assert not is_valid(schema, {k: v for k, v in VALID.items() if k != "title"})
    assert not is_valid(schema, {**VALID, "title": None})


def test_optional_field_may_be_null_or_omitted(schema):
    assert is_valid(schema, {**VALID, "license": None})
    assert "license" not in VALID


def test_values_outside_options_are_errors_not_coerced(schema):
    assert not is_valid(schema, {**VALID, "study_type": "Cohort study"})
    assert not is_valid(schema, {**VALID, "keywords": ["breast cancer", "breast cancer"]})


def test_types_are_enforced(schema):
    assert not is_valid(schema, {**VALID, "publication_year": "2024"})
    assert not is_valid(schema, {**VALID, "publication_year": 24})
    assert not is_valid(schema, {**VALID, "data_url": "example.org/data"})
    assert is_valid(schema, {**VALID, "data_url": "https://example.org/data"})


def test_list_bounds_are_enforced(schema):
    assert not is_valid(schema, {**VALID, "keywords": []})
    assert not is_valid(schema, {**VALID, "keywords": [f"k{i}" for i in range(9)]})


def test_unknown_fields_are_rejected(schema):
    assert not is_valid(schema, {**VALID, "invented_field": "x"})


# --- prompt rendering --------------------------------------------------------------------


def test_instructions_list_questions_options_and_null_rule():
    text = render_field_instructions(load_fields(EXAMPLE))

    assert "### study_type (required, string)" in text
    assert "Question: What is the design of the study?" in text
    assert "- cohort: Participants followed over time" in text
    assert "If the document does not establish this, use null." in text
    assert "Number of items: 1 to 8" in text


def test_conventions_are_optional_and_rendered_after_the_evidence(tmp_path):
    rule = "Use the year of the version of record,\n  not the accepted date."
    fields = load_fields(write_spec(tmp_path, conventions=rule))

    assert fields[0].conventions == "Use the year of the version of record, not the accepted date."
    text = render_field_instructions(fields)
    assert text.index("Evidence:") < text.index("Conventions: Use the year")
    assert "Conventions:" not in render_field_instructions(load_fields(write_spec(tmp_path)))


@pytest.mark.parametrize("value", ["  ", 3, ["a"]])
def test_conventions_must_be_text(tmp_path, value):
    with pytest.raises(FieldSpecError, match="'conventions' must be a non-empty string"):
        load_fields(write_spec(tmp_path, conventions=value))
