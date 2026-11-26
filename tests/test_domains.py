"""Domain packs (#13): loading ``domain.yaml`` next to ``fields.yaml``."""

import shutil
from pathlib import Path

import pytest

from metadata_assistant.domains import (
    DomainPackError,
    load_pack,
    load_packs,
    supported_domains,
)

DOMAINS = Path(__file__).resolve().parents[1] / "domains"
EXAMPLE_FIELDS = DOMAINS / "_example" / "fields.yaml"


def test_real_packs_load():
    packs = load_packs()

    assert list(packs) == ["cancer", "railway"]
    for name, pack in packs.items():
        assert pack.name == name
        assert pack.description
        assert pack.keywords
        assert pack.fields
        assert set(pack.schema["properties"]) == {f.name for f in pack.fields}


def test_supported_domains_are_the_real_packs():
    assert supported_domains() == {"cancer", "railway"}


def test_reference_pack_is_not_a_domain():
    with pytest.raises(DomainPackError, match="not a domain pack"):
        load_pack("_example")


@pytest.fixture
def make_pack(tmp_path):
    """Write a pack named ``demo`` with the example fields and the given ``domain.yaml``."""

    def make(domain_yaml: str | None, prompt: str = "Demo guidance.") -> Path:
        folder = tmp_path / "demo"
        folder.mkdir(exist_ok=True)
        shutil.copy(EXAMPLE_FIELDS, folder / "fields.yaml")
        (folder / "prompt.md").write_text(prompt)
        if domain_yaml is not None:
            (folder / "domain.yaml").write_text(domain_yaml)
        return tmp_path

    return make


def test_valid_pack_loads(make_pack):
    root = make_pack("description: A demo.\nkeywords: [alpha, Rolling   Stock]\n")

    pack = load_pack("demo", root)

    assert pack.description == "A demo."
    assert pack.keywords == ("alpha", "Rolling Stock")
    assert pack.guidance == "Demo guidance."


def test_instructions_hold_the_guidance_and_the_fields(make_pack):
    pack = load_pack("demo", make_pack("description: A demo.\nkeywords: [alpha]\n"))

    instructions = pack.instructions()

    assert "<domain_guidance>\nDemo guidance.\n</domain_guidance>" in instructions
    assert "### title (required, string)" in instructions


def test_empty_prompt_is_rejected(make_pack):
    root = make_pack("description: A demo.\nkeywords: [alpha]\n", prompt="  \n")

    with pytest.raises(DomainPackError, match="prompt.md: is empty"):
        load_pack("demo", root)


def test_pack_without_domain_yaml_is_not_a_domain(make_pack):
    root = make_pack(None)

    assert supported_domains(root) == frozenset()
    with pytest.raises(DomainPackError, match="not a domain pack"):
        load_pack("demo", root)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("description: [unclosed", "not valid YAML"),
        ("- a list", "expected a mapping"),
        ("description: A demo.", "missing keys: keywords"),
        ("description: A demo.\nkeywords: [a]\nweights: {}", "unknown keys: weights"),
        ("description: ' '\nkeywords: [a]", "'description' must be"),
        ("description: A demo.\nkeywords: []", "'keywords' must be"),
        ("description: A demo.\nkeywords: [a, 3]", "'keywords' must be"),
        ("description: A demo.\nkeywords: [Train, train]", "duplicates"),
    ],
)
def test_malformed_domain_yaml_is_rejected(make_pack, content, message):
    root = make_pack(content)

    with pytest.raises(DomainPackError, match=message):
        load_pack("demo", root)
