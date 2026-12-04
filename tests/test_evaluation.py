"""Evaluation harness (D1, #20): comparison rules, scoring, and the evaluate command."""

import json
from pathlib import Path

import pytest
from fakes import FakeClient, reply, tool_use

from metadata_assistant import cli
from metadata_assistant.config import AgentConfig
from metadata_assistant.domains import load_packs
from metadata_assistant.evaluation import (
    GOLD_DIR,
    compare_field,
    format_report,
    gold_documents,
    rule_for,
    run_document,
    same_text,
    score_results,
)
from metadata_assistant.trace import Trace, read_trace


@pytest.fixture(scope="module")
def packs():
    return load_packs()


def spec_of(packs, domain, name):
    return next(f for f in packs[domain].fields if f.name == name)


def label(doc):
    domain = doc.split("-")[0]
    return json.loads((GOLD_DIR / domain / f"{doc}.json").read_text())


def perfect(doc, **extra):
    """A result whose manifest is the gold manifest."""
    return {
        "id": doc,
        "gold_domain": doc.split("-")[0],
        "manifest": label(doc)["manifest"],
        **extra,
    }


# ---- comparison rules -----------------------------------------------------------------------


def test_each_field_type_gets_its_rule(packs):
    rules = {f.name: rule_for(f) for f in packs["cancer"].fields}

    assert rules["title"] == "text"
    assert rules["authors"] == rules["cancer_types"] == "set"
    assert rules["publication_year"] == rules["doi"] == rules["study_design"] == "exact"


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("Ovarian cancer screening", "ovarian  cancer screening.", True),
        ("Sääksjärvi", "Saaksjarvi", True),
        ("Iain D. C. Tullis", "Iain D C Tullis", True),
        ("Ovarian cancer screening and mortality", "Ovarian cancer screening and mortalty", True),
        ("Breast cancer risk", "Lung cancer risk", False),
    ],
)
def test_text_matching(a, b, same):
    assert same_text(a, b) is same


@pytest.mark.parametrize(
    ("name", "got", "want", "counts"),
    [
        ("publication_year", 2021, 2021, (1, 0, 0)),
        ("publication_year", 2020, 2021, (0, 1, 1)),
        ("publication_year", None, 2021, (0, 0, 1)),
        ("doi", "10.1016/X", None, (0, 1, 0)),
        ("doi", None, None, (0, 0, 0)),
        ("doi", "10.1016/S0140-6736(21)00731-5", "10.1016/s0140-6736(21)00731-5", (1, 0, 0)),
        ("data_url", "https://ega.org/x/", "https://ega.org/x", (1, 0, 0)),
        ("cancer_types", ["Breast", "Ovary"], ["Ovary"], (1, 1, 0)),
        ("cancer_types", ["Breast"], ["Breast", "Lung"], (1, 0, 1)),
        ("authors", ["Usha Menon", "A Gentry-Maharaj"], ["Usha Menon"], (1, 1, 0)),
        ("title", "A study of X.", "A study of X", (1, 0, 0)),
    ],
)
def test_compare_field(packs, name, got, want, counts):
    c = compare_field(spec_of(packs, "cancer", name), got, want)

    assert (c.tp, c.fp, c.fn) == counts


def test_null_is_not_penalised_when_the_document_does_not_establish_the_value(packs):
    license_ = spec_of(packs, "railway", "license")

    assert compare_field(license_, None, "Open Government Licence v3.0", null_allowed=True).correct
    wrong = compare_field(license_, "CC BY 4.0", "Open Government Licence v3.0", null_allowed=True)
    assert (wrong.fp, wrong.fn) == (1, 1)


# ---- scoring --------------------------------------------------------------------------------


def test_gold_manifests_score_perfectly(packs):
    results = [perfect(doc) for _, doc in gold_documents()]

    report = score_results(results, packs)

    for domain in ("cancer", "railway"):
        assert report[domain]["overall"]["precision"] == 1.0
        assert report[domain]["overall"]["recall"] == 1.0
        assert len(report[domain]["documents"]) == 10


def test_report_counts_errors_per_field_and_scores_the_review(packs):
    manifest = {**label("cancer-01")["manifest"], "publication_year": 1999}
    fields = {name: {"needs_review": name == "study_design"} for name in manifest}
    result = {**perfect("cancer-01"), "manifest": manifest, "review": {"fields": fields}}
    result["status"] = "needs_review"

    report = score_results([result], packs)["cancer"]

    assert report["fields"]["publication_year"] == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
        "precision": 0.0,
        "recall": 0.0,
    }
    assert report["documents"] == [
        {"id": "cancer-01", "status": "needs_review", "wrong": ["publication_year"], "error": None}
    ]
    # study_design was flagged but right; publication_year was wrong and not flagged.
    assert report["review"]["flagged"] == 1 and report["review"]["flagged_wrong"] == 0
    assert report["review"]["missed"] == 1 and report["review"]["unflagged"] == 14
    assert report["status"] == {"needs_review": 1}


def test_failed_run_counts_every_expected_value_missed(packs):
    result = {"id": "cancer-01", "gold_domain": "cancer", "error": "boom"}

    report = score_results([result], packs)["cancer"]

    assert report["overall"]["tp"] == 0 and report["overall"]["fn"] > 0
    assert report["status"] == {"failed": 1}
    assert "cancer-01: run failed: boom" in format_report({"cancer": report})


def test_wrong_domain_counts_nothing(packs):
    result = {**perfect("cancer-01"), "domain": "railway"}

    assert score_results([result], packs)["cancer"]["overall"]["tp"] == 0


def test_format_report_has_a_row_per_field(packs):
    text = format_report(score_results([perfect("railway-01")], packs))

    assert text.startswith("railway (1 documents)")
    assert "  standards_referenced    1.00  1.00" in text
    assert "all fields" in text


# ---- running a gold document ----------------------------------------------------------------


def all_null_submission(pack):
    arguments = {
        f.name: {"value": None, "quote": None, "page": None, "basis": None} for f in pack.fields
    }
    return reply(tool_use("submit_manifest", arguments), stop_reason="tool_use")


def test_run_document_runs_the_pipeline_and_reviews(packs):
    client = FakeClient([all_null_submission(packs["railway"])])

    result = run_document(
        client, "railway", "railway-01", packs, AgentConfig(), on_event=lambda e: None
    )

    assert result["domain"] == "railway" and result["domain_source"] == "rules"
    assert result["status"] == "rejected"
    assert result["turns"] == 1 and result["usage"]["input_tokens"] == 10
    assert "check_manifest" in [t["name"] for t in client.requests[0]["tools"]]


def test_run_document_without_self_review(packs):
    client = FakeClient([all_null_submission(packs["railway"])])

    result = run_document(
        client,
        "railway",
        "railway-01",
        packs,
        AgentConfig(),
        self_review=False,
        on_event=lambda e: None,
    )

    request = client.requests[0]
    assert result["self_review"] is False
    assert "check_manifest" not in [t["name"] for t in request["tools"]]
    assert "check_manifest" not in request["system"][0]["text"]
    submit = next(t for t in request["tools"] if t["name"] == "submit_manifest")
    assert "check_manifest" not in submit["description"]


def test_run_document_records_every_step_in_its_trace(tmp_path, packs):
    client = FakeClient([all_null_submission(packs["railway"])])
    trace = Trace(tmp_path / "railway-01.trace.jsonl")

    result = run_document(
        client, "railway", "railway-01", packs, AgentConfig(), trace=trace, on_event=lambda e: None
    )

    events = read_trace(trace.path)
    assert result["run_id"] == trace.run_id
    assert [e["step"] for e in events] == [
        "run_start",
        "gate",
        "route",
        "taxonomy",
        "llm_turn",
        "tool_call",
        "tool_result",
        "validation",
        "review",
        "output",
        "run_end",
    ]
    start = events[0]["data"]
    assert start["command"] == "evaluate" and start["arguments"]["gold_id"] == "railway-01"
    assert start["document"]["name"] == "railway-01.pdf"
    assert events[1]["data"]["gate"] == "confidentiality"
    assert events[8]["data"]["status"] == result["status"] == "rejected"
    assert events[-1]["data"]["outcome"] == "completed"


def test_a_failed_gold_run_is_traced_with_its_error(tmp_path, packs):
    client = FakeClient([reply(tool_use("read_pages", {"start": 1}), stop_reason="tool_use")])
    trace = Trace(tmp_path / "t.jsonl")

    run_document(
        client,
        "railway",
        "railway-01",
        packs,
        AgentConfig(max_turns=1),
        trace=trace,
        on_event=lambda e: None,
    )

    events = read_trace(trace.path)
    assert "did not finish within 1 turns" in events[-2]["data"]["message"]
    assert events[-1]["data"]["outcome"] == "failed"


def test_run_document_records_a_failed_run(packs):
    client = FakeClient([reply(tool_use("read_pages", {"start": 1}), stop_reason="tool_use")])

    result = run_document(
        client, "railway", "railway-01", packs, AgentConfig(max_turns=1), on_event=lambda e: None
    )

    assert "did not finish within 1 turns" in result["error"]
    assert "manifest" not in result


# ---- the evaluate command -------------------------------------------------------------------


def test_evaluate_runs_the_chosen_documents_and_saves_everything(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    client = FakeClient([all_null_submission(load_packs()["railway"])])
    monkeypatch.setattr(cli, "make_client", lambda: client)
    out = tmp_path / "eval"

    code = cli.main(["evaluate", "--only", "railway-01", "--out", str(out)])

    printed = capsys.readouterr().out
    assert code == 0
    assert printed.startswith("railway (1 documents)")
    assert json.loads((out / "run.json").read_text())["documents"] == ["railway-01"]
    saved = json.loads((out / "results" / "railway-01.json").read_text())
    assert saved["status"] == "rejected"
    assert "railway" in json.loads((out / "report.json").read_text())
    events = read_trace(out / "traces" / "railway-01.trace.jsonl")
    assert {e["run_id"] for e in events} == {saved["run_id"]}


def test_evaluate_rescores_a_saved_run_without_the_api(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    results = tmp_path / "results"
    results.mkdir()
    (results / "cancer-01.json").write_text(json.dumps(perfect("cancer-01", status="auto_accept")))

    code = cli.main(["evaluate", "--rescore", str(tmp_path)])

    assert code == 0
    assert "cancer (1 documents)" in capsys.readouterr().out
    assert (tmp_path / "report.json").exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--only", "cancer-99"], "no gold document matches"),
        (["--rescore", "nowhere"], "no results in"),
    ],
)
def test_evaluate_with_nothing_to_do_exits_with_code_2(monkeypatch, capsys, args, message):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")

    assert cli.main(["evaluate", *args]) == 2
    assert message in capsys.readouterr().err


def test_evaluate_needs_an_api_key_to_run(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert cli.main(["evaluate", "--only", "cancer-01"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_gold_documents_lists_all_twenty():
    documents = gold_documents()

    assert len(documents) == 20
    assert ("cancer", "cancer-01") in documents
    assert gold_documents(only=["railway-08"]) == [("railway", "railway-08")]


def test_gold_dir_is_the_repository_gold_set():
    assert GOLD_DIR == Path(__file__).resolve().parent / "gold"
