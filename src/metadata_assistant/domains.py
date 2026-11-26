"""Domain packs (#13): one folder per domain under ``domains/``.

A pack is a folder holding ``fields.yaml`` (the manifest fields, ``fields.py``),
``domain.yaml`` (what the router needs: a one-line description and keywords) and
``prompt.md`` (domain guidance for the extraction agent, #14). Adding a domain means adding
a folder, not changing code.
"""

from __future__ import annotations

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

DOMAINS_DIR = Path(__file__).resolve().parents[2] / "domains"

PACK_FILES = ("fields.yaml", "domain.yaml", "prompt.md")
_DOMAIN_KEYS = {"description", "keywords"}


class DomainPackError(ValueError):
    """A domain pack is missing or malformed. The message names the file."""


@dataclass(frozen=True)
class DomainPack:
    name: str
    description: str
    keywords: tuple[str, ...]
    fields: tuple[FieldSpec, ...]
    guidance: str  # prompt.md

    @property
    def schema(self) -> dict[str, Any]:
        """The JSON Schema of this domain's manifest, generated from ``fields.yaml``."""
        return manifest_json_schema(list(self.fields), title=f"{self.name} manifest")

    def instructions(self) -> str:
        """The domain guidance and the field list, as the extraction agent sees them."""
        return (
            f"<domain_guidance>\n{self.guidance}\n</domain_guidance>\n\n"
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

    guidance = (folder / "prompt.md").read_text().strip()
    if not guidance:
        raise DomainPackError(f"{folder / 'prompt.md'}: is empty")

    return DomainPack(
        name=name,
        description=" ".join(description.split()),
        keywords=tuple(" ".join(k.split()) for k in keywords),
        fields=tuple(load_fields(folder / "fields.yaml")),
        guidance=guidance,
    )


def load_packs(domains_dir: Path = DOMAINS_DIR) -> dict[str, DomainPack]:
    """Every supported pack, by name, in alphabetical order."""
    return {name: load_pack(name, domains_dir) for name in sorted(supported_domains(domains_dir))}
