"""Domain router (#13): keyword rules first, the agent's choice when they cannot decide."""

from pathlib import Path

import pytest
from fakes import FakeClient, reply, text, tool_use

from metadata_assistant.agent import run_agent
from metadata_assistant.document import Document, load_document
from metadata_assistant.domains import load_packs
from metadata_assistant.gates import GateResult, ReasonCode
from metadata_assistant.router import (
    MIN_HITS,
    NONE,
    DomainSelection,
    keyword_scores,
    make_select_domain_tool,
    resolve_selection,
    route,
)
from metadata_assistant.tools import ToolRegistry, make_document_tools

GOLD = Path(__file__).resolve().parent / "gold"
GOLD_PDFS = sorted(GOLD.glob("*/pdf/*.pdf"))

# One hit for each domain per sentence.
MIXED = "Cancer risk among railway workers. "


@pytest.fixture(scope="module")
def packs():
    return load_packs()


def doc(*pages: str) -> Document:
    return Document(path=Path("paper.txt"), pages=pages)


# ---- the rules -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", GOLD_PDFS, ids=lambda p: p.stem)
def test_every_gold_document_routes_to_its_domain(path, packs):
    result = route(load_document(path), None, packs)

    scores = result.details["scores"]
    print(f"{path.stem}: {scores}")  # shown with pytest -s: the margin of each document
    assert result.passed, result.message
    assert result.details["domain"] == path.parent.parent.name
    assert result.details["domain_source"] == "rules"


def test_gold_set_covers_both_domains():
    assert {p.parent.parent.name for p in GOLD_PDFS} == {"cancer", "railway"}
    assert len(GOLD_PDFS) == 20


def test_declared_domain_wins_over_the_keywords(packs):
    result = route(doc("Railway signalling and train control. " * 5), "cancer", packs)

    assert result.passed
    assert result.details["domain"] == "cancer"
    assert result.details["domain_source"] == "declared"
    assert result.details["scores"]["railway"] >= MIN_HITS  # still recorded for the trace


def test_unknown_declared_domain_is_rejected(packs):
    result = route(doc("text"), "genomics", packs)

    assert result.reason is ReasonCode.UNSUPPORTED_DOMAIN


def test_off_topic_document_is_out_of_domain(packs):
    result = route(doc("A recipe for sourdough bread with a long, slow rise. " * 5), None, packs)

    assert not result.passed
    assert result.reason is ReasonCode.OUT_OF_DOMAIN
    assert result.details["candidates"] == []


def test_minimum_number_of_hits(packs):
    below = route(doc("The railway. " * (MIN_HITS - 1)), None, packs)
    at = route(doc("The railway. " * MIN_HITS), None, packs)

    assert below.reason is ReasonCode.OUT_OF_DOMAIN
    assert at.passed and at.details["domain"] == "railway"


def test_clear_lead_routes_even_when_both_domains_match(packs):
    result = route(doc(MIXED * 5 + "Tumour biology. " * 10), None, packs)

    assert result.details["scores"] == {"cancer": 15, "railway": 5}
    assert result.passed
    assert result.details["domain"] == "cancer"


def test_close_scores_are_ambiguous(packs):
    result = route(doc(MIXED * 6), None, packs)

    assert not result.passed
    assert result.reason is ReasonCode.AMBIGUOUS_DOMAIN
    assert sorted(result.details["candidates"]) == ["cancer", "railway"]


def test_only_the_first_five_pages_are_scored(packs):
    pages = ["Introduction."] * 5 + ["Railway signalling. " * 10]

    assert route(doc(*pages), None, packs).reason is ReasonCode.OUT_OF_DOMAIN


def test_keywords_match_whole_words_in_any_case(packs):
    scores = keyword_scores(["Training, strain and constrained trainees."], packs)
    counted = keyword_scores(["TRAIN, train. Rail-based (rail)"], packs)

    assert scores["railway"] == 0
    assert counted["railway"] == 4


def test_phrase_keywords_match_across_a_line_break(packs):
    assert keyword_scores(["the rolling\n  stock fleet"], packs)["railway"] == 1


# ---- the agent's choice --------------------------------------------------------------------


@pytest.fixture
def selection():
    return DomainSelection(candidates=("cancer", "railway"))


def registry_with(selection, packs) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(make_select_domain_tool(selection, packs))
    return registry


def test_tool_offers_only_the_candidates_and_none(selection, packs):
    schema = make_select_domain_tool(selection, packs).input_schema

    assert schema["properties"]["name"]["enum"] == ["cancer", "railway", NONE]


def test_no_taxonomy_before_the_choice(selection, packs):
    description = make_select_domain_tool(selection, packs).description

    assert packs["cancer"].description in description
    assert "###" not in description  # the field instructions come only with the choice


def test_valid_choice_returns_the_fields(selection, packs):
    result = registry_with(selection, packs).run(
        "select_domain", {"name": "railway", "reason": "Train drivers."}
    )

    assert result.ok
    assert "### subsystems" in result.content
    assert selection.require() == "railway"


@pytest.mark.parametrize("name", ["genomics", "Railway", ""])
def test_choice_outside_the_candidates_is_rejected(selection, packs, name):
    result = registry_with(selection, packs).run("select_domain", {"name": name, "reason": "x"})

    assert not result.ok
    assert selection.chosen is None


def test_choice_is_final(selection, packs):
    registry = registry_with(selection, packs)
    registry.run("select_domain", {"name": "cancer", "reason": "Tumour registry."})

    second = registry.run("select_domain", {"name": "railway", "reason": "Changed my mind."})

    assert not second.ok
    assert "already called" in second.content
    assert selection.chosen == "cancer"
    assert selection.attempts == ["cancer", "railway"]


def test_choice_needs_a_reason(selection, packs):
    result = registry_with(selection, packs).run("select_domain", {"name": "cancer", "reason": " "})

    assert not result.ok
    assert selection.chosen is None


def test_tools_that_need_a_domain_cannot_run_before_the_choice(selection):
    with pytest.raises(ValueError, match="call select_domain first"):
        selection.require()


def test_none_blocks_the_run(selection, packs):
    registry_with(selection, packs).run("select_domain", {"name": NONE, "reason": "A recipe."})
    ambiguous = GateResult.fail("domain", ReasonCode.AMBIGUOUS_DOMAIN, "close", scores={})

    with pytest.raises(ValueError, match="no supported domain"):
        selection.require()
    assert resolve_selection(selection, ambiguous).reason is ReasonCode.OUT_OF_DOMAIN


def test_no_choice_stays_ambiguous(selection):
    ambiguous = GateResult.fail("domain", ReasonCode.AMBIGUOUS_DOMAIN, "close", scores={})

    assert resolve_selection(selection, ambiguous).reason is ReasonCode.AMBIGUOUS_DOMAIN


def test_valid_choice_is_recorded_as_the_llms(selection, packs):
    routing = route(doc(MIXED * 6), None, packs)
    registry_with(selection, packs).run("select_domain", {"name": "cancer", "reason": "Tumours."})

    result = resolve_selection(selection, routing)

    assert result.passed
    assert result.details["domain"] == "cancer"
    assert result.details["domain_source"] == "llm"
    assert result.details["agent_reason"] == "Tumours."
    assert result.details["scores"] == routing.details["scores"]


def test_agent_reads_then_chooses(selection, packs):
    document = doc(MIXED * 6)
    registry = registry_with(selection, packs)
    for tool in make_document_tools(document):
        registry.register(tool)
    client = FakeClient(
        [
            reply(tool_use("read_pages", {"start": 1}, "c1"), stop_reason="tool_use"),
            reply(
                tool_use("select_domain", {"name": "cancer", "reason": "Cancer risk."}, "c2"),
                stop_reason="tool_use",
            ),
            reply(text("Chosen.")),
        ]
    )

    run_agent(client, "Extract.", registry, on_event=lambda e: None)

    assert selection.chosen == "cancer"
    last_results = client.requests[-1]["messages"][-1]["content"]
    assert "### cancer_types" in last_results[0]["content"]
