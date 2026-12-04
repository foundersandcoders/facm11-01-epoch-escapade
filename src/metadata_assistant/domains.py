"""Domain packs (#13): one folder per domain under ``domains/``.

A pack is a folder holding ``fields.yaml`` (the manifest fields with their labelling
conventions, ``fields.py``) and ``domain.yaml`` (what the router needs: a one-line
description and keywords), and optionally ``rules.py`` (checks across fields, run by the
validator, #16). Adding a domain means adding a folder, not changing code.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from metadata_assistant.fields import (
    FieldSpec,
    load_fields,
    manifest_json_schema,
    render_field_instructions,
)
from metadata_assistant.validator import DomainRule

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"

PACK_FILES = ("fields.yaml", "domain.yaml")
RULES_FILE = "rules.py"  # optional
_DOMAIN_KEYS = {"description", "keywords"}


class DomainPackError(ValueError):
    """A domain pack is missing or malformed. The message names the file."""


@dataclass(frozen=True)
class DomainPack:
    name: str
    description: str
    keywords: tuple[str, ...]
    fields: tuple[FieldSpec, ...]
    rules: tuple[DomainRule, ...] = ()

    @property
    def schema(self) -> dict[str, Any]:
        """The JSON Schema of this domain's manifest, generated from ``fields.yaml``."""
        return manifest_json_schema(list(self.fields), title=f"{self.name} manifest")

    def instructions(self) -> str:
        """The domain and its field list, as the extraction agent sees them."""
        return (
            f"<domain_description>\n{self.name}: {self.description}\n</domain_description>\n\n"
            f"<fields>\n{render_field_instructions(list(self.fields))}\n</fields>"
        )


def supported_domains(domains_dir: Path = DOMAINS_DIR) -> frozenset[str]:
    """Domain packs found on disk: folders holding every file in ``PACK_FILES``.

    Folders whose name starts with ``_`` (such as ``_example``) are reference material for
    tests, not domains.
    """
    if not domains_dir.is_dir():
        return frozenset()
    return frozenset(
        p.name
        for p in domains_dir.iterdir()
        if p.is_dir()
        and not p.name.startswith("_")
        and all((p / name).is_file() for name in PACK_FILES)
    )


def load_pack(name: str, domains_dir: Path = DOMAINS_DIR) -> DomainPack:
    """Load and check one pack. Raises ``DomainPackError`` on any problem."""
    folder = domains_dir / name
    if name not in supported_domains(domains_dir):
        raise DomainPackError(f"{folder}: not a domain pack (needs {', '.join(PACK_FILES)})")

    path = folder / "domain.yaml"
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise DomainPackError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise DomainPackError(f"{path}: expected a mapping with {', '.join(sorted(_DOMAIN_KEYS))}")
    missing, unknown = _DOMAIN_KEYS - raw.keys(), raw.keys() - _DOMAIN_KEYS
    if missing:
        raise DomainPackError(f"{path}: missing keys: {', '.join(sorted(missing))}")
    if unknown:
        raise DomainPackError(f"{path}: unknown keys: {', '.join(sorted(unknown))}")

    description = raw["description"]
    if not isinstance(description, str) or not description.strip():
        raise DomainPackError(f"{path}: 'description' must be a non-empty string")
    keywords = raw["keywords"]
    if (
        not isinstance(keywords, list)
        or not keywords
        or not all(isinstance(k, str) and k.strip() for k in keywords)
    ):
        raise DomainPackError(f"{path}: 'keywords' must be a non-empty list of strings")
    normalised = [" ".join(k.split()).lower() for k in keywords]
    if len(set(normalised)) != len(normalised):
        raise DomainPackError(f"{path}: 'keywords' contains duplicates")

    return DomainPack(
        name=name,
        description=" ".join(description.split()),
        keywords=tuple(" ".join(k.split()) for k in keywords),
        fields=tuple(load_fields(folder / "fields.yaml")),
        rules=load_rules(folder / RULES_FILE),
    )


def load_rules(path: Path) -> tuple[DomainRule, ...]:
    """The ``RULES`` list of a pack's ``rules.py``; none when the file does not exist."""
    if not path.is_file():
        return ()
    spec = importlib.util.spec_from_file_location(f"domain_rules_{path.parent.name}", path)
    if spec is None or spec.loader is None:
        raise DomainPackError(f"{path}: cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:  # noqa: BLE001 - any error in the file is a broken pack
        raise DomainPackError(f"{path}: {type(e).__name__}: {e}") from e
    rules = getattr(module, "RULES", None)
    if not isinstance(rules, list | tuple) or not all(callable(r) for r in rules):
        raise DomainPackError(f"{path}: must define RULES, a list of functions")
    return tuple(rules)


def load_packs(domains_dir: Path = DOMAINS_DIR) -> dict[str, DomainPack]:
    """Every supported pack, by name, in alphabetical order."""
    return {name: load_pack(name, domains_dir) for name in sorted(supported_domains(domains_dir))}
