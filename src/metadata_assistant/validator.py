"""Manifest validator (C1, #15): checks a manifest against its domain pack, with no LLM.

The JSON Schema generated from ``fields.yaml`` does most of the work. This module runs it
and turns each schema error into a machine-readable ``Violation`` (field, rule, message),
then adds the checks a schema cannot express: a date that exists on the calendar, text
that is not only whitespace, and a whole number written without a decimal point.

Last come the domain's own rules (#16), from the pack's ``rules.py``: checks across fields,
such as "a review has no sample size". A rule sees only the values that passed the checks
above (a wrong value is replaced by null), so it can rely on their types.

Nothing is coerced or repaired here: a wrong value is reported, and fixing it is the
agent's job (#17) or a reviewer's.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import jsonschema

from metadata_assistant.fields import FieldSpec, manifest_json_schema


class Rule(StrEnum):
    """What a violation broke. Stable codes for the agent's review (#16) and reports (#20)."""

    INVALID_JSON = "invalid_json"
    NOT_AN_OBJECT = "not_an_object"
    MISSING_REQUIRED = "missing_required"  # absent, or null, for a required field
    UNKNOWN_FIELD = "unknown_field"
    WRONG_TYPE = "wrong_type"
    NOT_ALLOWED = "not_allowed"  # a value outside the field's options
    BAD_FORMAT = "bad_format"  # URL, DOI or date that does not match its format
    OUT_OF_RANGE = "out_of_range"  # a year outside 1800-2100
    TOO_LONG = "too_long"
    TOO_FEW = "too_few"
    TOO_MANY = "too_many"
    DUPLICATE = "duplicate"  # the same item twice in a list
    BLANK = "blank"  # empty or only whitespace
    DOMAIN_RULE = "domain_rule"  # broke a rule from the pack's rules.py (#16)
    QUOTE_NOT_FOUND = "quote_not_found"  # the quote is not on its cited page (#16)
    NOT_IN_QUOTE = "not_in_quote"  # a stated value that its quote does not show (#16)


# A domain rule (``rules.py``, #16) takes the manifest and yields ``(field, message)`` for
# each problem it finds.
DomainRule = Callable[[Mapping[str, Any]], Iterable[tuple[str, str]]]


@dataclass(frozen=True)
class Violation:
    field: str | None  # None for problems with the manifest as a whole
    rule: Rule
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "rule": str(self.rule)}


# jsonschema keyword -> rule
_KEYWORD_RULES = {
    "type": Rule.WRONG_TYPE,
    "enum": Rule.NOT_ALLOWED,
    "pattern": Rule.BAD_FORMAT,
    "minimum": Rule.OUT_OF_RANGE,
    "maximum": Rule.OUT_OF_RANGE,
    "maxLength": Rule.TOO_LONG,
    "minLength": Rule.BLANK,
    "minItems": Rule.TOO_FEW,
    "maxItems": Rule.TOO_MANY,
    "uniqueItems": Rule.DUPLICATE,
}

_FORMAT_HINTS = {
    "url": "a URL starting with http:// or https://",
    "doi": "a bare DOI such as 10.1000/xyz123, without https://doi.org/",
    "date": "a date written YYYY-MM-DD",
}


def validate_json(
    text: str, fields: Sequence[FieldSpec], rules: Sequence[DomainRule] = ()
) -> list[Violation]:
    """Parse ``text`` as JSON, then validate the manifest it holds."""
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as e:
        return [Violation(None, Rule.INVALID_JSON, f"not valid JSON: {e}")]
    return validate_manifest(manifest, fields, rules)


def validate_manifest(
    manifest: Any, fields: Sequence[FieldSpec], rules: Sequence[DomainRule] = ()
) -> list[Violation]:
    """Every violation in ``manifest``, in field order. An empty list means it is valid.

    Optional fields may be absent or null: that is how the agent says "not established
    from the document". A required field that is null counts as missing. ``rules`` are the
    domain's rules (``DomainPack.rules``), run last.
    """
    if not isinstance(manifest, dict):
        return [Violation(None, Rule.NOT_AN_OBJECT, "the manifest must be a JSON object of fields")]

    specs = {spec.name: spec for spec in fields}
    violations = [
        Violation(name, Rule.UNKNOWN_FIELD, f"'{name}' is not a field of this domain")
        for name in manifest
        if name not in specs
    ]
    for spec in fields:
        if spec.name not in manifest or (manifest[spec.name] is None and spec.required):
            if spec.required:
                state = "missing" if spec.name not in manifest else "null"
                violations.append(
                    Violation(spec.name, Rule.MISSING_REQUIRED, f"required field is {state}")
                )
            continue
        violations += _check_value(spec, manifest[spec.name])

    if rules:
        failed = {v.field for v in violations}
        checked = {n: (None if n in failed else manifest.get(n)) for n in specs}
        for rule in rules:
            violations += [
                Violation(name, Rule.DOMAIN_RULE, message) for name, message in rule(checked)
            ]

    order = {name: i for i, name in enumerate(specs)}
    violations.sort(key=lambda v: order.get(v.field, len(order)))
    return _unique(violations)


def _check_value(spec: FieldSpec, value: Any) -> list[Violation]:
    """Schema errors for one present value, then the checks the schema cannot make."""
    schema = manifest_json_schema([spec])["properties"][spec.name]
    validator = jsonschema.Draft202012Validator(schema)
    found = [
        _violation(spec, error)
        for top in validator.iter_errors(value)
        for error in _leaf_errors(top)
    ]
    if found or value is None:
        return found

    if spec.type in ("year", "integer") and isinstance(value, float):
        # JSON Schema accepts 2024.0 as an integer; a manifest should say 2024.
        return [Violation(spec.name, Rule.WRONG_TYPE, f"expected {spec.type}, got number")]
    texts = value if isinstance(value, list) else [value]
    for text in texts:
        if isinstance(text, str) and not text.strip():
            found.append(Violation(spec.name, Rule.BLANK, "a value is only whitespace"))
    if spec.type == "date":
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            found.append(Violation(spec.name, Rule.BAD_FORMAT, f"{value!r} is not a real date"))
    return found


def _leaf_errors(error: jsonschema.ValidationError) -> Iterator[jsonschema.ValidationError]:
    """An optional field's schema is ``anyOf: [value, null]``. Report what is wrong with the
    value branch, not that the value is also not null."""
    if error.validator != "anyOf":
        yield error
        return
    for sub in error.context or []:
        if sub.relative_schema_path and sub.relative_schema_path[0] == 0:
            yield from _leaf_errors(sub)


def _violation(spec: FieldSpec, error: jsonschema.ValidationError) -> Violation:
    rule = _KEYWORD_RULES.get(str(error.validator), Rule.WRONG_TYPE)
    where = f"item {error.path[0] + 1}: " if error.path else ""
    value = error.instance
    if rule is Rule.NOT_ALLOWED:
        message = f"{value!r} is not an allowed value (allowed: {', '.join(spec.options)})"
    elif rule is Rule.BAD_FORMAT:
        message = f"{value!r} is not {_FORMAT_HINTS.get(spec.type, 'in the expected format')}"
    elif rule is Rule.WRONG_TYPE:
        message = f"expected {spec.type}, got {_json_type(value)}"
    elif rule is Rule.OUT_OF_RANGE:
        low, high = error.schema.get("minimum"), error.schema.get("maximum")
        message = f"{value!r} is not between {low} and {high}"
    elif rule is Rule.TOO_LONG:
        message = f"longer than {spec.max_length} characters"
    elif rule is Rule.TOO_FEW:
        message = f"needs at least {error.validator_value} item(s), got {len(value)}"
    elif rule is Rule.TOO_MANY:
        message = f"allows at most {error.validator_value} item(s), got {len(value)}"
    elif rule is Rule.DUPLICATE:
        message = "the list contains the same item more than once"
    else:  # BLANK
        message = "a value is empty"
    return Violation(spec.name, rule, where + message)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    return {int: "integer", float: "number", str: "string", list: "list", dict: "object"}.get(
        type(value), type(value).__name__
    )


def _unique(violations: list[Violation]) -> list[Violation]:
    seen: set[Violation] = set()
    return [v for v in violations if not (v in seen or seen.add(v))]


def report(violations: Sequence[Violation]) -> dict[str, Any]:
    """The validation result as JSON-ready data."""
    return {"valid": not violations, "errors": [v.as_dict() for v in violations]}
