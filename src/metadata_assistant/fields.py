"""Per-field schema for domain packs, inspired by MOLE (arXiv:2505.19800).

Each domain pack describes its manifest fields once, in ``fields.yaml``. Every other view
of a field is generated from that one file, so they cannot drift apart:

* ``manifest_json_schema()`` gives the JSON Schema the validator checks (C1, #15).
* ``render_field_instructions()`` gives the field list put in the extraction prompt (B6, #14).

A field spec looks like this::

    license:
      question: Under which license is the dataset released?
      description: The licence of the released data, not of the code.
      evidence: A licence statement in the paper or the repository README.
      conventions: Only a licence the document names; a reuse statement is not enough.
      type: string
      required: false
      options: [CC BY 4.0, CC0, MIT, custom, other]
      option_descriptions:
        custom: A licence written for this dataset only.
      group: access

``conventions`` (optional) holds the labelling rules for hard cases, the same rules the gold
set is labelled by (``tests/gold/README.md``).

Compared with MOLE, ``required`` is an explicit flag instead of ``answer_min = 0``, each
field states what counts as evidence, and nothing is coerced: a wrong value is an error
the agent has to fix, never silently cast or snapped to the nearest option.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

FIELD_TYPES = (
    "string",
    "url",
    "doi",
    "year",
    "date",
    "integer",
    "number",
    "boolean",
    "list[string]",
)
GROUPS = ("identification", "content", "provenance", "access")

_REQUIRED_KEYS = {"question", "description", "evidence", "type", "required"}
_OPTIONAL_KEYS = {
    "conventions",
    "group",
    "options",
    "option_descriptions",
    "min_items",
    "max_items",
    "max_length",
}

_TYPES_WITH_OPTIONS = ("string", "list[string]")
_YEAR_RANGE = (1800, 2100)


class FieldSpecError(ValueError):
    """A ``fields.yaml`` file is malformed. The message names the file and the field."""


@dataclass(frozen=True)
class FieldSpec:
    name: str
    question: str
    description: str
    evidence: str
    type: str
    required: bool
    conventions: str | None = None  # labelling rules for hard cases
    group: str | None = None  # label for reporting results by group (#20); no effect on checks
    options: tuple[str, ...] = ()
    option_descriptions: dict[str, str] = field(default_factory=dict)
    min_items: int | None = None
    max_items: int | None = None
    max_length: int | None = None

    @property
    def is_list(self) -> bool:
        return self.type == "list[string]"


def load_fields(path: Path) -> list[FieldSpec]:
    """Load and check a ``fields.yaml`` file. Raises ``FieldSpecError`` on any problem."""
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise FieldSpecError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(raw, dict) or not raw:
        raise FieldSpecError(f"{path}: expected a mapping of field name to field spec")
    return [_parse_field(path, name, spec) for name, spec in raw.items()]


def _parse_field(path: Path, name: Any, spec: Any) -> FieldSpec:
    def fail(message: str) -> FieldSpecError:
        return FieldSpecError(f"{path}: field '{name}': {message}")

    if not isinstance(name, str) or not name.isidentifier():
        raise fail("names must be snake_case identifiers")
    if not isinstance(spec, dict):
        raise fail("spec must be a mapping")

    missing = _REQUIRED_KEYS - spec.keys()
    if missing:
        raise fail(f"missing keys: {', '.join(sorted(missing))}")
    unknown = spec.keys() - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise fail(f"unknown keys: {', '.join(sorted(unknown))}")

    for key in ("question", "description", "evidence"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise fail(f"'{key}' must be a non-empty string")
    conventions = spec.get("conventions")
    if conventions is not None and (not isinstance(conventions, str) or not conventions.strip()):
        raise fail("'conventions' must be a non-empty string")
    if spec["type"] not in FIELD_TYPES:
        raise fail(f"type '{spec['type']}' is not one of {', '.join(FIELD_TYPES)}")
    if not isinstance(spec["required"], bool):
        raise fail("'required' must be true or false")
    if "group" in spec and spec["group"] not in GROUPS:
        raise fail(f"group '{spec['group']}' is not one of {', '.join(GROUPS)}")

    field_type = spec["type"]
    options = spec.get("options", [])
    if options:
        if field_type not in _TYPES_WITH_OPTIONS:
            raise fail(f"options are only allowed for {' and '.join(_TYPES_WITH_OPTIONS)}")
        if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
            raise fail("'options' must be a list of strings")
        if len(set(options)) != len(options):
            raise fail("'options' contains duplicates")

    option_descriptions = spec.get("option_descriptions", {})
    if not isinstance(option_descriptions, dict):
        raise fail("'option_descriptions' must be a mapping")
    stray = set(option_descriptions) - set(options)
    if stray:
        raise fail(f"option_descriptions for unknown options: {', '.join(sorted(stray))}")

    list_keys = {"min_items", "max_items"} & spec.keys()
    if list_keys and field_type != "list[string]":
        raise fail("min_items and max_items are only allowed for list[string]")
    if "max_length" in spec and field_type != "string":
        raise fail("max_length is only allowed for string")
    for key in ("min_items", "max_items", "max_length"):
        value = spec.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise fail(f"'{key}' must be an integer")
        if value is not None and value < (0 if key == "min_items" else 1):
            raise fail(f"'{key}' is out of range")
    min_items, max_items = spec.get("min_items"), spec.get("max_items")
    if min_items is not None and max_items is not None and min_items > max_items:
        raise fail("min_items is greater than max_items")
    if spec["required"] and min_items == 0:
        raise fail("a required list needs min_items of at least 1")

    return FieldSpec(
        name=name,
        question=spec["question"].strip(),
        description=spec["description"].strip(),
        evidence=spec["evidence"].strip(),
        type=field_type,
        required=spec["required"],
        conventions=" ".join(conventions.split()) if conventions else None,
        group=spec.get("group"),
        options=tuple(options),
        option_descriptions=dict(option_descriptions),
        min_items=min_items,
        max_items=max_items,
        max_length=spec.get("max_length"),
    )


def value_schema(spec: FieldSpec) -> dict[str, Any]:
    """JSON Schema for one present, non-empty value of the field."""
    if spec.type == "string":
        schema: dict[str, Any] = {"type": "string", "minLength": 1}
        if spec.max_length is not None:
            schema["maxLength"] = spec.max_length
        if spec.options:
            schema = {"enum": list(spec.options)}
        return schema
    if spec.type == "url":
        return {"type": "string", "pattern": r"^https?://\S+$"}
    if spec.type == "doi":
        # The bare DOI, e.g. 10.1016/S0140-6736(21)00731-5, without https://doi.org/
        return {"type": "string", "pattern": r"^10\.\d{4,9}/\S+$"}
    if spec.type == "year":
        return {"type": "integer", "minimum": _YEAR_RANGE[0], "maximum": _YEAR_RANGE[1]}
    if spec.type == "date":
        return {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
    if spec.type in ("integer", "number", "boolean"):
        return {"type": spec.type}
    # list[string]
    item: dict[str, Any] = {"type": "string", "minLength": 1}
    if spec.options:
        item = {"enum": list(spec.options)}
    schema = {"type": "array", "items": item, "uniqueItems": True}
    min_items = spec.min_items if spec.min_items is not None else (1 if spec.required else 0)
    if min_items:
        schema["minItems"] = min_items
    if spec.max_items is not None:
        schema["maxItems"] = spec.max_items
    return schema


def manifest_json_schema(fields: list[FieldSpec], title: str = "Manifest") -> dict[str, Any]:
    """The JSON Schema for the manifest's metadata object.

    Required fields must be present and non-null. Optional fields may be omitted or null,
    which is how the agent says "not established from the document".
    """
    properties = {}
    for spec in fields:
        value = value_schema(spec)
        properties[spec.name] = value if spec.required else {"anyOf": [value, {"type": "null"}]}
        properties[spec.name]["description"] = spec.description
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": title,
        "type": "object",
        "properties": properties,
        "required": [spec.name for spec in fields if spec.required],
        "additionalProperties": False,
    }


def render_field_instructions(fields: list[FieldSpec]) -> str:
    """The field list for the extraction prompt, one block per field (MOLE-style questions)."""
    blocks = []
    for spec in fields:
        lines = [
            f"### {spec.name} ({'required' if spec.required else 'optional'}, {spec.type})",
            f"Question: {spec.question}",
            f"Meaning: {spec.description}",
            f"Evidence: {spec.evidence}",
        ]
        if spec.conventions:
            lines.append(f"Conventions: {spec.conventions}")
        if spec.options:
            lines.append("Allowed values (use exactly one of these strings):")
            for option in spec.options:
                note = spec.option_descriptions.get(option)
                lines.append(f"- {option}" + (f": {note}" if note else ""))
        if spec.is_list and (spec.min_items is not None or spec.max_items is not None):
            lines.append(f"Number of items: {spec.min_items or 0} to {spec.max_items or 'any'}")
        if spec.max_length is not None:
            lines.append(f"Maximum length: {spec.max_length} characters")
        if not spec.required:
            lines.append("If the document does not establish this, use null.")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
