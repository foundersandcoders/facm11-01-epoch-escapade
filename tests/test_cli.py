import importlib
import json
import sys
from pathlib import Path

import pytest

from metadata_assistant import cli
from metadata_assistant.config import AgentConfig
from metadata_assistant.document import Document
from metadata_assistant.policy import DOCUMENT_TOOLS


def test_package_imports_without_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name in [m for m in sys.modules if m.startswith("metadata_assistant")]:
        monkeypatch.delitem(sys.modules, name)

    for module in (
        "agent",
        "tools",
        "config",
        "cli",
        "document",
        "gates",
        "domains",
        "router",
        "extraction",
        "evidence",
        "pipeline",
        "review",
    ):
        importlib.import_module(f"metadata_assistant.{module}")


def test_agent_has_only_the_document_tools(tmp_path):
    document = Document(path=tmp_path / "paper.txt", pages=("text",))

    assert cli.build_registry(document, DOCUMENT_TOOLS).names() == [
        "read_pages",
        "search_document",
    ]


def test_registry_holds_only_the_tools_the_policy_enables(tmp_path):
    document = Document(path=tmp_path / "paper.txt", pages=("text",))

    assert cli.build_registry(document, {"search_document"}).names() == ["search_document"]
    assert cli.build_registry(document, set()).names() == []


def test_no_tool_accepts_a_file_path(tmp_path):
    document = Document(path=tmp_path / "paper.txt", pages=("text",))

    for schema in cli.build_registry(document, DOCUMENT_TOOLS).schemas():
        assert "path" not in schema["input_schema"]["properties"]


def test_missing_file_exits_with_code_2(tmp_path, capsys):
    code = cli.main(["extract", str(tmp_path / "nope.txt")])

    assert code == 2
    err = capsys.readouterr().err
    assert "file_not_found" in err
    assert "does not exist" in err


def test_unsupported_file_type_exits_with_code_2(tmp_path, capsys):
    document = tmp_path / "reads.bam"
    document.write_bytes(b"data")

    code = cli.main(["extract", str(document)])

    assert code == 2
    assert "unsupported_file_type" in capsys.readouterr().err


def test_unsupported_domain_exits_with_code_2(tmp_path, capsys):
    document = tmp_path / "paper.txt"
    document.write_text("text")

    code = cli.main(["extract", str(document), "--domain", "genomics"])

    assert code == 2
    assert "unsupported_domain" in capsys.readouterr().err


def test_missing_api_key_exits_with_code_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    code = cli.main(["extract", str(document), "--classification", "public"])

    assert code == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_missing_classification_blocks_before_the_api_key_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    code = cli.main(["extract", str(document)])

    assert code == 2
    assert "missing_classification" in capsys.readouterr().err


def test_marked_document_is_blocked(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    document = tmp_path / "memo.txt"
    document.write_text("CONFIDENTIAL\n" + "Quarterly signalling budget review. " * 5)

    code = cli.main(["extract", str(document), "--classification", "public"])

    assert code == 2
    assert "marking_contradicts_declaration" in capsys.readouterr().err


def test_config_reads_overrides_from_the_environment(monkeypatch):
    monkeypatch.setenv("METADATA_ASSISTANT_MODEL", "another-model")
    monkeypatch.setenv("METADATA_ASSISTANT_MAX_TURNS", "4")

    config = AgentConfig.from_env()

    assert config.model == "another-model"
    assert config.max_turns == 4
    assert config.max_tokens == 16384


def test_document_gate_runs_before_the_api_key_check(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    document = tmp_path / "scan.pdf"
    document.write_bytes(b"%PDF-1.7\n" + b"\x00" * 100)

    code = cli.main(["extract", str(document)])

    assert code == 2
    assert "corrupted" in capsys.readouterr().err


def test_published_document_needs_no_classification(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    document = tmp_path / "paper.txt"
    document.write_text(
        "A cohort study of ovarian cancer outcomes. " * 5 + "https://doi.org/10.1038/abc123"
    )

    code = cli.main(["extract", str(document)])

    assert code == 2  # passed every gate and stopped only at the missing API key
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


# ---- asking for a classification -----------------------------------------------------------

UNPROVEN = "Board paper on the railway signalling renewal budget, for the committee. " * 3


def unproven_document(tmp_path):
    document = tmp_path / "board.txt"
    document.write_text(UNPROVEN)
    return document


def answer(monkeypatch, *replies):
    """Pretend a person is at the terminal and types ``replies`` in turn."""
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    queue = list(replies)

    def fake_input(prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)


def test_user_who_chooses_public_gets_past_the_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    answer(monkeypatch, "1")

    code = cli.main(["extract", str(unproven_document(tmp_path))])

    err = capsys.readouterr().err
    assert "could not be established" in err
    assert "ANTHROPIC_API_KEY" in err  # passed the gate, stopped at the key check
    assert code == 2


@pytest.mark.parametrize("reply", ["2", "confidential", "4"])
def test_user_who_chooses_a_non_public_level_is_blocked(tmp_path, monkeypatch, capsys, reply):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    answer(monkeypatch, reply)

    code = cli.main(["extract", str(unproven_document(tmp_path))])

    assert code == 2
    assert "classification_not_allowed" in capsys.readouterr().err


@pytest.mark.parametrize("replies", [("5",), ("cancel",), ("x", "y", "z"), ()])
def test_cancel_invalid_answers_or_end_of_input_block(tmp_path, monkeypatch, capsys, replies):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    answer(monkeypatch, *replies)

    code = cli.main(["extract", str(unproven_document(tmp_path))])

    assert code == 2
    assert "missing_classification" in capsys.readouterr().err


def test_invalid_answer_is_asked_again(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    answer(monkeypatch, "7", "public")

    cli.main(["extract", str(unproven_document(tmp_path))])

    err = capsys.readouterr().err
    assert "Please answer a number from 1 to 5" in err
    assert "ANTHROPIC_API_KEY" in err


def test_no_input_flag_blocks_without_asking(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    answer(monkeypatch, "1")

    code = cli.main(["extract", str(unproven_document(tmp_path)), "--no-input"])

    err = capsys.readouterr().err
    assert code == 2
    assert "missing_classification" in err
    assert "could not be established" not in err


def test_batch_run_never_asks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    monkeypatch.setattr(cli, "is_interactive", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked in batch mode"))

    assert cli.main(["extract", str(unproven_document(tmp_path))]) == 2


def test_marked_document_is_blocked_without_asking(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked about a marked doc"))
    document = tmp_path / "memo.txt"
    document.write_text("INTERNAL USE ONLY\n" + UNPROVEN)

    code = cli.main(["extract", str(document)])

    assert code == 2
    assert "marking_contradicts_declaration" in capsys.readouterr().err


def test_prompted_choice_is_recorded_as_such(tmp_path):
    from metadata_assistant.document import load_document
    from metadata_assistant.gates import check_confidentiality

    document = load_document(unproven_document(tmp_path))

    result = check_confidentiality("public", document, declared_via="prompt")

    assert result.passed
    assert result.details["declared_via"] == "prompt"


# ---- routing the domain (#13) ---------------------------------------------------------------

# One keyword hit for each domain per sentence, so the rules cannot decide.
MIXED = "Cancer risk among railway workers, followed for twenty years. " * 6


def fake_agent(monkeypatch, *replies):
    """Run the CLI's agent against scripted replies instead of the API."""
    from fakes import FakeClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    client = FakeClient(list(replies))
    monkeypatch.setattr(cli, "make_client", lambda: client)
    return client


def choose(name, reason="Railway workers are the population studied."):
    from fakes import reply, tool_use

    return reply(
        tool_use("select_domain", {"name": name, "reason": reason}), stop_reason="tool_use"
    )


def done(value="All done."):
    from fakes import reply, text

    return reply(text(value))


def submit(domain, title="Cancer risk among railway workers", call_id="submit"):
    """A submit_manifest call for ``domain`` with the title filled and every other field null."""
    from fakes import reply, tool_use

    from metadata_assistant.domains import load_packs

    arguments = {
        f.name: {"value": None, "quote": None, "page": None, "basis": None}
        for f in load_packs()[domain].fields
    }
    arguments["title"] = {"value": title, "quote": title, "page": 1, "basis": "stated"}
    return reply(tool_use("submit_manifest", arguments, call_id), stop_reason="tool_use")


def mixed_document(tmp_path):
    document = tmp_path / "mixed.txt"
    document.write_text(MIXED)
    return document


def tool_names(request):
    return [t["name"] for t in request["tools"]]


def test_off_topic_document_is_blocked_before_any_llm_call(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    document = tmp_path / "recipe.txt"
    document.write_text("A recipe for sourdough bread with a long, slow rise. " * 5)

    code = cli.main(["extract", str(document), "--classification", "public"])

    assert code == 2
    assert "out_of_domain" in capsys.readouterr().err


def test_clear_document_is_routed_by_the_rules(tmp_path, monkeypatch, capsys):
    client = fake_agent(monkeypatch, submit("railway", title="Railway signalling"))
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    code = cli.main(["extract", str(document), "--classification", "public"])

    out, err = capsys.readouterr()
    assert code == 0
    assert "domain: railway (rules)" in err
    assert json.loads(out)["domain_source"] == "rules"
    assert "select_domain" not in tool_names(client.requests[0])


def test_declared_domain_skips_the_agents_choice(tmp_path, monkeypatch, capsys):
    client = fake_agent(monkeypatch, submit("cancer"))

    code = cli.main(
        [
            "extract",
            str(mixed_document(tmp_path)),
            "--classification",
            "public",
            "--domain",
            "cancer",
        ]
    )

    out, err = capsys.readouterr()
    assert code == 0
    assert "domain: cancer (declared)" in err
    assert json.loads(out)["domain"] == "cancer"
    assert "select_domain" not in tool_names(client.requests[0])


@pytest.mark.parametrize("interactive", [True, False])
def test_ambiguous_document_goes_to_the_agent_without_asking(
    tmp_path, monkeypatch, capsys, interactive
):
    client = fake_agent(monkeypatch, choose("railway"), submit("railway"))
    monkeypatch.setattr(cli, "is_interactive", lambda: interactive)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked about the domain"))

    code = cli.main(["extract", str(mixed_document(tmp_path)), "--classification", "public"])

    out, err = capsys.readouterr()
    assert code == 0
    assert "the agent will choose" in err
    assert "domain: railway (chosen by the agent: Railway workers" in err
    result = json.loads(out)
    assert (result["domain"], result["domain_source"]) == ("railway", "llm")
    assert "select_domain" in tool_names(client.requests[0])
    assert "call select_domain once" in client.requests[0]["system"][0]["text"]
    assert "<fields>" not in client.requests[0]["system"][0]["text"]  # no default taxonomy


def test_agent_choosing_none_blocks_the_run(tmp_path, monkeypatch, capsys):
    fake_agent(monkeypatch, choose("none", "A study of neither."), done("Neither."))

    code = cli.main(["extract", str(mixed_document(tmp_path)), "--classification", "public"])

    out, err = capsys.readouterr()
    assert code == 2
    assert "out_of_domain" in err
    assert out == ""


def test_agent_that_never_chooses_blocks_the_run(tmp_path, monkeypatch, capsys):
    fake_agent(monkeypatch, done())

    code = cli.main(["extract", str(mixed_document(tmp_path)), "--classification", "public"])

    assert code == 2
    assert "ambiguous_domain" in capsys.readouterr().err


def test_choice_outside_the_candidates_is_refused_and_reported(tmp_path, monkeypatch, capsys):
    client = fake_agent(monkeypatch, choose("genomics"), done())

    code = cli.main(["extract", str(mixed_document(tmp_path)), "--classification", "public"])

    assert code == 2
    assert "ambiguous_domain" in capsys.readouterr().err
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True


# ---- extracting the manifest (#14) ----------------------------------------------------------


def test_prompt_and_tool_come_from_the_domain_pack(tmp_path, monkeypatch, capsys):
    client = fake_agent(monkeypatch, submit("railway", title="Railway signalling"))
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    cli.main(["extract", str(document), "--classification", "public"])

    request = client.requests[0]
    assert "<domain_description>" in request["system"][0]["text"]
    assert "### subsystems" in request["system"][0]["text"]
    submit_tool = next(t for t in request["tools"] if t["name"] == "submit_manifest")
    assert "subsystems" in submit_tool["input_schema"]["properties"]


def test_stdout_holds_only_the_manifest_json(tmp_path, monkeypatch, capsys):
    fake_agent(monkeypatch, submit("railway", title="Railway signalling"))
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    cli.main(["extract", str(document), "--classification", "public"])

    result = json.loads(capsys.readouterr().out)
    assert result["document"] == "paper.txt"
    assert result["manifest"]["title"] == "Railway signalling"
    assert result["evidence"]["title"] == {
        "quote": "Railway signalling",
        "page": 1,
        "basis": "stated",
        "quote_found": True,
        "value_in_quote": True,
    }
    assert result["evidence"]["subsystems"] is None


def test_agent_that_never_submits_exits_with_code_1(tmp_path, monkeypatch, capsys):
    fake_agent(monkeypatch, done("Here is the metadata as a table."))
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    code = cli.main(["extract", str(document), "--classification", "public"])

    out, err = capsys.readouterr()
    assert code == 1
    assert "without submitting a manifest" in err
    assert out == ""


def test_submitting_before_choosing_the_domain_is_refused(tmp_path, monkeypatch, capsys):
    client = fake_agent(
        monkeypatch, submit("railway", call_id="early"), choose("railway"), submit("railway")
    )

    code = cli.main(["extract", str(mixed_document(tmp_path)), "--classification", "public"])

    assert code == 0
    early = client.requests[1]["messages"][-1]["content"][0]
    assert early["is_error"] is True
    assert "call select_domain first" in early["content"]


# ---- validation (#15) -----------------------------------------------------------------------

GOLD_RAILWAY = Path(__file__).resolve().parent / "gold" / "railway" / "railway-01.json"


def test_extract_output_carries_the_validation_report(tmp_path, monkeypatch, capsys):
    # Only the title is filled, so the other required railway fields are reported missing.
    fake_agent(monkeypatch, submit("railway", title="Railway signalling"))
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)

    code = cli.main(["extract", str(document), "--classification", "public"])

    validation = json.loads(capsys.readouterr().out)["validation"]
    assert code == 0  # an invalid manifest is still printed, for repair or review
    assert validation["valid"] is False
    missing = {"field": "publication_year", "rule": "missing_required"}
    assert {**missing, "message": "required field is null"} in validation["errors"]
    assert all(e["field"] != "title" for e in validation["errors"])


def write_json(tmp_path, data, name="manifest.json"):
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def test_validate_accepts_a_valid_manifest(tmp_path, capsys):
    manifest = json.loads(GOLD_RAILWAY.read_text())["manifest"]

    code = cli.main(["validate", str(write_json(tmp_path, manifest)), "--domain", "railway"])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"domain": "railway", "valid": True, "errors": []}


def test_validate_reads_the_domain_from_extract_output(tmp_path, capsys):
    manifest = json.loads(GOLD_RAILWAY.read_text())["manifest"]
    manifest["rams_aspects"] = ["punctuality"]
    path = write_json(tmp_path, {"document": "x.pdf", "domain": "railway", "manifest": manifest})

    code = cli.main(["validate", str(path)])

    result = json.loads(capsys.readouterr().out)
    assert code == 1
    assert result["domain"] == "railway"
    assert [(e["field"], e["rule"]) for e in result["errors"]] == [("rams_aspects", "not_allowed")]


def test_validate_reports_invalid_json(tmp_path, capsys):
    code = cli.main(["validate", str(write_json(tmp_path, '{"title": ')), "--domain", "cancer"])

    result = json.loads(capsys.readouterr().out)
    assert code == 1
    assert result["errors"][0]["rule"] == "invalid_json"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "give --domain"),
        (["--domain", "astronomy"], "not supported"),
    ],
)
def test_validate_without_a_known_domain_exits_with_code_2(tmp_path, capsys, args, message):
    path = write_json(tmp_path, {"title": "A"})

    code = cli.main(["validate", str(path), *args])

    assert code == 2
    assert message in capsys.readouterr().err


def test_validate_missing_file_exits_with_code_2(tmp_path, capsys):
    code = cli.main(["validate", str(tmp_path / "nope.json"), "--domain", "cancer"])

    assert code == 2
    assert "cannot read" in capsys.readouterr().err


# ---- submission (#15, #16) -----------------------------------------------------------------


def railway_paper(tmp_path):
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)
    return document


def test_missing_required_fields_end_in_review_without_asking(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "is_interactive", lambda: True)  # even with someone at a terminal
    client = fake_agent(monkeypatch, submit("railway", title="Railway signalling"))

    code = cli.main(["extract", str(railway_paper(tmp_path)), "--classification", "public"])

    result = json.loads(capsys.readouterr().out)
    assert code == 0
    assert tool_names(client.requests[0]) == [
        "read_pages",
        "search_document",
        "check_manifest",
        "submit_manifest",
    ]
    assert result["status"] == "rejected"  # only the title is filled
    assert "repairs" not in result
    assert "clarifications" not in result


def test_wrong_value_is_accepted_and_sent_to_review(tmp_path, monkeypatch, capsys):
    from fakes import reply, tool_use

    manifest = json.loads(GOLD_RAILWAY.read_text())["manifest"]
    quote = "A readable abstract"  # on page 1; every value is marked as a judgement from it
    bad = {
        name: {"value": None, "quote": None, "page": None, "basis": None}
        if value is None
        else {"value": value, "quote": quote, "page": 1, "basis": "inferred"}
        for name, value in manifest.items()
    }
    bad["rams_aspects"] = {
        "value": ["punctuality"],
        "quote": quote,
        "page": 1,
        "basis": "inferred",
    }
    client = fake_agent(
        monkeypatch, reply(tool_use("submit_manifest", bad, "only"), stop_reason="tool_use")
    )

    code = cli.main(["extract", str(railway_paper(tmp_path)), "--classification", "public"])

    result = json.loads(capsys.readouterr().out)
    assert code == 0 and len(client.requests) == 1  # never sent back
    assert result["manifest"]["rams_aspects"] == ["punctuality"]
    assert result["failed_fields"] == ["rams_aspects"]
    assert result["status"] == "needs_review"


# ---- self-review and evidence (#16) ---------------------------------------------------------


def test_agent_reviews_its_draft_then_submits(tmp_path, monkeypatch, capsys):
    from fakes import reply, tool_use

    draft = submit("railway", title="Railway signalling").content[0].input
    draft["title"]["quote"] = "Railway signals"  # not in the document
    fixed = submit("railway", title="Railway signalling").content[0].input
    client = fake_agent(
        monkeypatch,
        reply(tool_use("read_pages", {"start": 1}, "read"), stop_reason="tool_use"),
        reply(tool_use("check_manifest", draft, "check"), stop_reason="tool_use"),
        reply(tool_use("submit_manifest", fixed, "submit"), stop_reason="tool_use"),
    )

    code = cli.main(["extract", str(railway_paper(tmp_path)), "--classification", "public"])

    result = json.loads(capsys.readouterr().out)
    report = client.requests[2]["messages"][-1]["content"][0]
    assert code == 0
    assert report["is_error"] is False
    assert "Review of draft 1. Nothing is submitted yet." in report["content"]
    assert "'title': the quote is not on page 1" in report["content"]
    assert "Coverage of the 1 pages: read in full: 1;" in report["content"]
    assert result["drafts_checked"] == 1
    assert result["coverage"] == {"page_count": 1, "pages_read": [1], "searches": []}
    assert result["turns"] == 3
    assert result["usage"]["input_tokens"] == 30


def test_quote_not_on_its_page_fails_the_field_not_the_manifest(tmp_path, monkeypatch, capsys):
    wrong = submit("railway", title="Railway timetables", call_id="s")
    client = fake_agent(monkeypatch, wrong)

    code = cli.main(["extract", str(railway_paper(tmp_path)), "--classification", "public"])

    result = json.loads(capsys.readouterr().out)
    assert code == 0
    assert result["manifest"]["title"] == "Railway timetables"
    assert len(client.requests) == 1  # accepted on the first call, for review
    assert "title" in result["failed_fields"]
    assert result["evidence"]["title"]["quote_found"] is False
    rules = {(e["field"], e["rule"]) for e in result["validation"]["errors"]}
    assert ("title", "quote_not_found") in rules


def test_email_addresses_are_removed_from_stored_quotes(tmp_path, monkeypatch, capsys):
    from fakes import reply, tool_use

    document = tmp_path / "paper.txt"
    document.write_text(
        "Railway signalling. " * 5 + "Correspondence: Ada Lovelace, ada@example.org"
    )
    arguments = submit("railway", title="Railway signalling").content[0].input
    arguments["authors"] = {
        "value": ["Ada Lovelace"],
        "quote": "Correspondence: Ada Lovelace, ada@example.org",
        "page": 1,
        "basis": "stated",
    }
    fake_agent(monkeypatch, reply(tool_use("submit_manifest", arguments), stop_reason="tool_use"))

    cli.main(["extract", str(document), "--classification", "public"])

    result = json.loads(capsys.readouterr().out)
    assert result["evidence"]["authors"]["quote"] == "Correspondence: Ada Lovelace, [email]"
    assert result["evidence"]["authors"]["quote_found"] is True


def test_validate_applies_the_domain_rules(tmp_path, capsys):
    manifest = json.loads(GOLD_RAILWAY.read_text())["manifest"]
    manifest["research_method"] = "incident investigation"  # but event_type is null

    code = cli.main(["validate", str(write_json(tmp_path, manifest)), "--domain", "railway"])

    result = json.loads(capsys.readouterr().out)
    assert code == 1
    assert [(e["field"], e["rule"]) for e in result["errors"]] == [("event_type", "domain_rule")]


def test_bad_effort_setting_exits_with_code_2(tmp_path, monkeypatch, capsys):
    fake_agent(monkeypatch)
    monkeypatch.setenv("METADATA_ASSISTANT_EFFORT", "extreme")

    code = cli.main(["extract", str(railway_paper(tmp_path)), "--classification", "public"])

    assert code == 2
    assert "METADATA_ASSISTANT_EFFORT" in capsys.readouterr().err


# ---- review status and output files (#18) ---------------------------------------------------


def test_extract_reports_the_review_and_writes_the_outputs(tmp_path, monkeypatch, capsys):
    fake_agent(monkeypatch, submit("railway", title="Railway signalling"))
    out = tmp_path / "out"

    code = cli.main(
        ["extract", str(railway_paper(tmp_path)), "--classification", "public", "--out", str(out)]
    )

    result = json.loads(capsys.readouterr().out)
    assert code == 0
    assert result["status"] == result["review"]["status"] == "rejected"
    assert result["review"]["fields"]["title"]["confidence"] == "high"
    assert sorted(p.name for p in out.iterdir()) == [
        "evidence.json",
        "manifest.json",
        "review.json",
        "trace.jsonl",
    ]
    assert json.loads((out / "manifest.json").read_text()) == result["manifest"]
    assert json.loads((out / "evidence.json").read_text())["evidence"] == result["evidence"]
    review = json.loads((out / "review.json").read_text())
    assert review["status"] == "rejected"
    assert review["domain_source"] == "rules"
    assert review["proposed_terms"] == []
    assert review["validation"] == result["validation"]
