import importlib
import sys

import pytest

from metadata_assistant import cli
from metadata_assistant.config import AgentConfig
from metadata_assistant.document import Document
from metadata_assistant.policy import DOCUMENT_TOOLS


def test_package_imports_without_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name in [m for m in sys.modules if m.startswith("metadata_assistant")]:
        monkeypatch.delitem(sys.modules, name)

    for module in ("agent", "tools", "config", "cli", "document", "gates"):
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
        "A cohort study of ovarian cancer outcomes. " * 3 + "https://doi.org/10.1038/abc123"
    )

    code = cli.main(["extract", str(document)])

    assert code == 2  # passed every gate and stopped only at the missing API key
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


# ---- asking for a classification -----------------------------------------------------------

UNPROVEN = "Board paper on the signalling renewal budget, prepared for the committee. " * 3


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
