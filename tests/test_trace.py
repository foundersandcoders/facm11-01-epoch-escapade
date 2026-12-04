"""Audit trace (#19): the event schema, a full run against requirement §6, and the viewer."""

import datetime
import json

import pytest
from fakes import FakeClient, reply, text, tool_use

from metadata_assistant import cli
from metadata_assistant.domains import load_packs
from metadata_assistant.trace import EVENT_KEYS, STEPS, Trace, format_trace, read_trace

# ---- the event schema -----------------------------------------------------------------------


def test_every_event_has_the_schema_keys_in_order(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")

    trace.event("run_start", None, command="extract")
    trace.event("gate", 12.345, gate="request", passed=True)

    events = read_trace(tmp_path / "t.jsonl")
    assert [list(e) for e in events] == [list(EVENT_KEYS)] * 2
    assert [e["seq"] for e in events] == [1, 2]
    assert {e["run_id"] for e in events} == {trace.run_id}
    assert events[1]["duration_ms"] == 12.3 and events[0]["duration_ms"] is None
    assert events[1]["data"] == {"gate": "request", "passed": True}
    assert datetime.datetime.fromisoformat(events[0]["time"]).tzinfo is not None


def test_an_unknown_step_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown trace step"):
        Trace(tmp_path / "t.jsonl").event("thinking", None)


def test_each_event_is_written_as_it_happens(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")

    trace.event("run_start", None)

    assert len(read_trace(trace.path)) == 1  # on disk before the run ends


def test_a_trace_in_a_folder_is_named_by_its_run(tmp_path):
    trace = Trace.in_folder(tmp_path / "traces")

    assert trace.path.parent == tmp_path / "traces"
    assert trace.path.name.endswith(f"-{trace.run_id}.trace.jsonl")


def test_values_json_cannot_hold_are_written_as_text(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")

    trace.event("output", None, written=[tmp_path / "out"])

    assert read_trace(trace.path)[0]["data"]["written"] == [str(tmp_path / "out")]


def test_agent_events_map_to_steps_and_add_up_tokens(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    usage = {"input_tokens": 10, "output_tokens": 5}

    trace.agent_event({"type": "turn_start", "turn": 1})
    trace.agent_event({"type": "stop", "turn": 1, "usage": usage, "duration_ms": 900.0})
    trace.agent_event({"type": "tool_call", "name": "read_pages", "input": {"start": 1}})
    trace.agent_event({"type": "cache_miss", "turn": 2})
    trace.agent_event({"type": "stop", "turn": 2, "usage": usage, "duration_ms": 100.0})

    events = read_trace(trace.path)
    assert [e["step"] for e in events] == ["llm_turn", "tool_call", "warning", "llm_turn"]
    assert events[0]["duration_ms"] == 900.0 and "duration_ms" not in events[0]["data"]
    assert trace.usage == {"input_tokens": 20, "output_tokens": 10}


# ---- a whole run, against requirement §6 ---------------------------------------------------


def railway_paper(tmp_path):
    document = tmp_path / "paper.txt"
    document.write_text("A readable abstract about railway signalling. " * 5)
    return document


def submission():
    arguments = {
        f.name: {"value": None, "quote": None, "page": None, "basis": None}
        for f in load_packs()["railway"].fields
    }
    title = "A readable abstract"
    arguments["title"] = {"value": title, "quote": title, "page": 1, "basis": "stated"}
    return arguments


def run_extract(tmp_path, monkeypatch, *args):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    client = FakeClient(
        [
            reply(
                text("I will read the first page."),
                tool_use("read_pages", {"start": 1}, "r"),
                stop_reason="tool_use",
            ),
            reply(tool_use("submit_manifest", submission(), "s"), stop_reason="tool_use"),
        ]
    )
    monkeypatch.setattr(cli, "make_client", lambda: client)
    out = tmp_path / "out"
    path = str(railway_paper(tmp_path))
    code = cli.main(["extract", path, "--classification", "public", "--out", str(out), *args])
    return code, read_trace(out / "trace.jsonl")


def by_step(events, step):
    return [e for e in events if e["step"] == step]


def test_a_run_traces_every_item_of_requirement_6(tmp_path, monkeypatch, capsys):
    code, events = run_extract(tmp_path, monkeypatch)
    printed = json.loads(capsys.readouterr().out)

    assert code == 0
    steps = [e["step"] for e in events]
    assert steps[0] == "run_start" and steps[-1] == "run_end"
    assert {e["run_id"] for e in events} == {printed["run_id"]}

    # Tool calls and their arguments.
    calls = by_step(events, "tool_call")
    assert [(c["data"]["name"], c["data"]["input"].get("start")) for c in calls] == [
        ("read_pages", 1),
        ("submit_manifest", None),
    ]
    # Decisions made by the agent at each stage: the gates, the route, the agent's words.
    gates = [(g["data"]["gate"], g["data"]["passed"]) for g in by_step(events, "gate")]
    assert gates == [("request", True), ("document", True), ("confidentiality", True)]
    assert by_step(events, "route")[0]["data"]["domain"] == "railway"
    assert by_step(events, "assistant_text")[0]["data"]["text"] == "I will read the first page."
    # Inputs and outputs at each step.
    start = by_step(events, "run_start")[0]["data"]
    assert start["document"]["name"] == "paper.txt" and len(start["document"]["sha256"]) == 64
    assert "readable abstract" in by_step(events, "tool_result")[0]["data"]["content"]
    output = by_step(events, "output")[0]["data"]
    assert output["manifest"] == printed["manifest"]
    # Validation results and errors.
    problems = by_step(events, "validation")[0]["data"]["problems"]
    assert ("research_method", "missing_required") in {(p["field"], p["rule"]) for p in problems}
    assert by_step(events, "review")[0]["data"]["status"] == printed["status"]
    # Execution timings.
    for step in ("gate", "route", "llm_turn", "tool_result", "run_end"):
        assert all(e["duration_ms"] is not None for e in by_step(events, step)), step
    # Selected taxonomy and manifest template.
    taxonomy = by_step(events, "taxonomy")[0]["data"]
    assert (taxonomy["domain"], taxonomy["source"]) == ("railway", "domains/railway")
    assert set(taxonomy["files"]) == {"fields.yaml", "domain.yaml", "rules.py"}
    # The end: outcome and tokens.
    end = by_step(events, "run_end")[0]["data"]
    assert (end["outcome"], end["exit_code"]) == ("completed", 0)
    assert end["usage"]["input_tokens"] == 20 and end["usage"]["output_tokens"] == 10


def test_trace_goes_where_asked(tmp_path, monkeypatch, capsys):
    target = tmp_path / "audit" / "run.jsonl"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    monkeypatch.setattr(cli, "make_client", lambda: FakeClient([]))

    cli.main(["extract", str(tmp_path / "missing.pdf"), "--trace", str(target)])

    assert f"trace: {target}" in capsys.readouterr().err
    assert read_trace(target)[-1]["data"]["outcome"] == "blocked"


def test_without_out_the_trace_goes_to_the_traces_folder(tmp_path, traces_in_tmp, capsys):
    cli.main(["extract", str(tmp_path / "missing.pdf")])

    [path] = traces_in_tmp.iterdir()
    assert path.name.endswith(".trace.jsonl")


def test_a_blocked_document_leaves_only_gate_decisions(tmp_path, monkeypatch, traces_in_tmp):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")

    code = cli.main(["extract", str(railway_paper(tmp_path)), "--classification", "confidential"])

    [path] = traces_in_tmp.iterdir()
    events = read_trace(path)
    assert code == 2
    assert [e["step"] for e in events] == ["run_start", "gate", "gate", "gate", "run_end"]
    confidentiality = events[3]["data"]
    assert confidentiality["passed"] is False
    assert confidentiality["details"]["declared"] == "confidential"
    assert "readable abstract" not in path.read_text()  # no document content
    assert events[-1]["data"]["outcome"] == "blocked"


def test_a_classification_asked_of_the_user_is_traced(tmp_path, monkeypatch, traces_in_tmp):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    document = tmp_path / "board.txt"
    document.write_text("Board paper on the signalling renewal budget, for the committee. " * 3)

    cli.main(["extract", str(document)])

    [path] = traces_in_tmp.iterdir()
    events = read_trace(path)
    [asked] = by_step(events, "user_input")
    assert asked["data"]["answer"] == "public"
    first, second = [g for g in by_step(events, "gate") if g["data"]["gate"] == "confidentiality"]
    assert first["data"]["passed"] is False and second["data"]["passed"] is True
    assert second["data"]["details"]["declared_via"] == "prompt"


def test_a_failed_agent_run_is_traced_with_its_error(tmp_path, monkeypatch, capsys):
    code, events = run_extract(tmp_path, monkeypatch)  # warm-up: a normal run
    assert code == 0
    monkeypatch.setattr(
        cli, "make_client", lambda: FakeClient([reply(text("done"), stop_reason="max_tokens")])
    )
    target = tmp_path / "failed.jsonl"

    code = cli.main(
        [
            "extract",
            str(railway_paper(tmp_path)),
            "--classification",
            "public",
            "--trace",
            str(target),
        ]
    )

    events = read_trace(target)
    assert code == 1
    assert "max_tokens" in by_step(events, "error")[0]["data"]["message"]
    assert events[-1]["data"]["outcome"] == "failed"


# ---- the viewer -----------------------------------------------------------------------------


def test_trace_command_prints_one_line_per_event(tmp_path, monkeypatch, capsys):
    run_extract(tmp_path, monkeypatch)
    capsys.readouterr()

    code = cli.main(["trace", str(tmp_path / "out" / "trace.jsonl")])

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert lines[0].startswith("run ")
    assert any("gate" in line and "confidentiality: passed" in line for line in lines)
    assert any("tool_call" in line and "read_pages" in line for line in lines)
    assert any("llm_turn" in line and "turn 1: tool_use" in line for line in lines)
    assert lines[-1].split()[1] == "run_end" and "completed (exit 0)" in lines[-1]


def test_viewer_shortens_long_values_unless_full(tmp_path):
    trace = Trace(tmp_path / "t.jsonl")
    trace.event("tool_result", 5.0, name="read_pages", ok=True, content="x" * 500)
    events = read_trace(trace.path)

    assert "x" * 500 not in format_trace(events)
    assert "x" * 500 in format_trace(events, limit=100_000)


def test_trace_command_without_a_file_exits_with_code_2(tmp_path, capsys):
    assert cli.main(["trace", str(tmp_path / "none.jsonl")]) == 2
    assert "no trace at" in capsys.readouterr().err


def test_steps_are_documented_in_the_module():
    from metadata_assistant import trace

    for step in STEPS:
        assert f"``{step}``" in trace.__doc__
