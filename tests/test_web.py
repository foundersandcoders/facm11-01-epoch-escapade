"""The demo web app (#23): every run goes through the CLI's own extract, so the same gates
block the same files; replays read saved results only. No key, no network."""

import json

import pytest
from fakes import FakeClient, reply, tool_use
from fastapi.testclient import TestClient

from metadata_assistant import cli
from metadata_assistant.domains import load_packs
from metadata_assistant.web.app import create_app
from metadata_assistant.web.runner import safe_name
from metadata_assistant.web.samples import SAMPLES

PAPER = (
    "A readable abstract about railway signalling and interlocking on the rail network. "
    "https://doi.org/10.5555/demo.1\n"
) * 3


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return TestClient(
        create_app(replays=tmp_path / "saved", work=tmp_path / "web", background=False)
    )


def run_of(app, **data):
    files = data.pop("files", None)
    started = app.post("/api/runs", data=data, files=files)
    assert started.status_code == 200, started.text
    return app.get(f"/api/runs/{started.json()['run_id']}").json()


def last(events, *steps):
    return [e for e in events if e["step"] in steps][-1]["data"]


def submit_railway():
    arguments = {
        f.name: {"value": None, "quote": None, "page": None, "basis": None}
        for f in load_packs()["railway"].fields
    }
    title = "A readable abstract about railway signalling"
    arguments["title"] = {"value": title, "quote": title, "page": 1, "basis": "stated"}
    return reply(tool_use("submit_manifest", arguments, "submit"), stop_reason="tool_use")


def test_page_and_status_are_served(app):
    assert "Metadata Assistant" in app.get("/").text
    status = app.get("/api/status").json()
    assert status["live"] is False
    assert {"cancer", "railway"} <= set(status["domains"])
    assert "public" in status["classifications"]


@pytest.mark.parametrize("sample", [s for s in SAMPLES if not s.needs_llm], ids=lambda s: s.name)
def test_each_guardrail_sample_stops_before_the_llm_as_described(app, sample):
    run = run_of(app, sample=sample.name)

    assert run["outcome"] == "blocked"
    decision = last(run["events"], "gate", "route")
    assert decision["passed"] is False
    assert decision["reason"] in sample.expected or (
        decision["reason"] == "missing_classification" and "asks" in sample.expected
    )
    assert not [e for e in run["events"] if e["step"] == "llm_turn"]


@pytest.mark.parametrize("sample", [s for s in SAMPLES if s.needs_llm], ids=lambda s: s.name)
def test_agent_samples_pass_the_gates_and_stop_without_a_key(app, sample):
    run = run_of(app, sample=sample.name)

    assert all(e["data"]["passed"] for e in run["events"] if e["step"] == "gate")
    assert "ANTHROPIC_API_KEY" in last(run["events"], "error")["message"]


def test_ambiguous_sample_is_left_to_the_agent(app):
    run = run_of(app, sample="railway-workers.txt")
    assert last(run["events"], "route")["reason"] == "ambiguous_domain"


def test_answering_the_classification_question_runs_the_same_document_again(app):
    first = run_of(app, sample="internal-note.txt")
    assert last(first["events"], "gate")["reason"] == "missing_classification"

    second = run_of(app, rerun=first["run_id"], classification="internal")

    assert second["document"] == "internal-note.txt"
    assert last(second["events"], "gate")["reason"] == "classification_not_allowed"


def test_live_run_goes_through_extract_and_returns_the_review(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    client = FakeClient([submit_railway()])
    monkeypatch.setattr(cli, "make_client", lambda: client)

    run = run_of(app, files={"file": ("../../paper.txt", PAPER.encode(), "text/plain")})

    assert run["outcome"] == "completed"
    assert run["document"] == "paper.txt"  # the path in the upload's name is dropped
    result = run["result"]
    assert result["domain"] == "railway"
    assert result["review"]["fields"]["title"]["confidence"] == "high"
    assert result["status"] in {"needs_review", "rejected"}
    steps = [e["step"] for e in run["events"]]
    assert steps[0] == "run_start" and steps[-1] == "run_end"
    assert {"gate", "route", "llm_turn", "tool_call", "validation", "review"} <= set(steps)

    pages = app.get(f"/api/runs/{run['run_id']}/pages").json()["pages"]
    assert "railway signalling" in pages[0]
    trace = app.get(f"/api/runs/{run['run_id']}/trace").text.splitlines()
    assert [json.loads(line)["step"] for line in trace] == steps


def test_events_stream_ends_with_done(app):
    run = run_of(app, sample="empty.txt")
    body = app.get(f"/api/runs/{run['run_id']}/events").text
    assert body.count("data: {") == len(run["events"]) + 1
    assert "event: done" in body


def test_a_run_needs_a_document(app):
    assert app.post("/api/runs", data={}).status_code == 400
    assert app.post("/api/runs", data={"sample": "../etc/passwd"}).status_code == 400
    assert app.post("/api/runs", data={"rerun": "nope"}).status_code == 404


def test_replays_list_and_load_saved_runs_only(tmp_path, monkeypatch):
    saved = tmp_path / "saved"
    (saved / "results").mkdir(parents=True)
    (saved / "traces").mkdir()
    result = {
        "id": "cancer-01",
        "domain": "cancer",
        "status": "needs_review",
        "manifest": {"title": "T"},
    }
    (saved / "results" / "cancer-01.json").write_text(json.dumps(result))
    event = {
        "run_id": "r",
        "seq": 1,
        "time": "t",
        "step": "run_start",
        "duration_ms": None,
        "data": {},
    }
    (saved / "traces" / "cancer-01.trace.jsonl").write_text(json.dumps(event) + "\n")
    (saved / "results" / "notes.json").write_text("{}")  # not a gold id: ignored
    app = TestClient(create_app(replays=saved, work=tmp_path / "web", background=False))

    listed = app.get("/api/replays").json()
    assert [r["id"] for r in listed] == ["cancer-01"]
    assert listed[0]["traced"] is True
    loaded = app.get("/api/replays/cancer-01").json()
    assert loaded["result"]["manifest"]["title"] == "T"
    assert loaded["events"][0]["step"] == "run_start"
    assert app.get("/api/replays/cancer-99").status_code == 404
    assert app.get("/api/replays/..%2Fsaved").status_code == 404


def test_upload_names_are_made_safe():
    assert safe_name("../../etc/passwd") == "passwd"
    assert safe_name("my paper (final).pdf") == "my_paper_final_.pdf"
    assert safe_name("") == "document"
