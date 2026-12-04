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

    def make(domain_yaml: str | None) -> Path:
        folder = tmp_path / "demo"
        folder.mkdir(exist_ok=True)
        shutil.copy(EXAMPLE_FIELDS, folder / "fields.yaml")
        if domain_yaml is not None:
            (folder / "domain.yaml").write_text(domain_yaml)
        return tmp_path

    return make


def test_valid_pack_loads(make_pack):
    root = make_pack("description: A demo.\nkeywords: [alpha, Rolling   Stock]\n")

    pack = load_pack("demo", root)

    assert pack.description == "A demo."
    assert pack.keywords == ("alpha", "Rolling Stock")


def test_instructions_hold_the_description_and_the_fields(make_pack):
    pack = load_pack("demo", make_pack("description: A demo.\nkeywords: [alpha]\n"))

    instructions = pack.instructions()

    assert "<domain_description>\ndemo: A demo.\n</domain_description>" in instructions
    assert "### title (required, string)" in instructions


def test_real_packs_carry_their_conventions_in_fields_yaml():
    packs = load_packs()

    for pack in packs.values():
        assert any(f.conventions for f in pack.fields)
    countries = next(f for f in packs["railway"].fields if f.name == "countries")
    assert "validate a generic method does not count" in countries.conventions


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


# ---- rules.py (#16) -------------------------------------------------------------------------

DEMO_YAML = "description: A demo.\nkeywords: [alpha]\n"


def test_pack_without_rules_has_none(make_pack):
    assert load_pack("demo", make_pack(DEMO_YAML)).rules == ()


def test_rules_py_is_loaded(make_pack):
    root = make_pack(DEMO_YAML)
    (root / "demo" / "rules.py").write_text(
        "def no_x(m):\n"
        "    if m.get('title') == 'x':\n"
        "        yield ('title', 'is x')\n"
        "\n"
        "RULES = [no_x]\n"
    )

    pack = load_pack("demo", root)

    assert [r.__name__ for r in pack.rules] == ["no_x"]
    assert list(pack.rules[0]({"title": "x"})) == [("title", "is x")]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("RULES = 'not a list'\n", "must define RULES"),
        ("RULES = [1]\n", "must define RULES"),
        ("x = 1\n", "must define RULES"),
        ("raise RuntimeError('broken')\n", "RuntimeError: broken"),
    ],
)
def test_malformed_rules_py_is_rejected(make_pack, source, message):
    root = make_pack(DEMO_YAML)
    (root / "demo" / "rules.py").write_text(source)

    with pytest.raises(DomainPackError, match=message):
        load_pack("demo", root)
