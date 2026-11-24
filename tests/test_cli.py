import importlib
import sys

from metadata_assistant import cli
from metadata_assistant.config import AgentConfig
from metadata_assistant.document import Document


def test_package_imports_without_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name in [m for m in sys.modules if m.startswith("metadata_assistant")]:
        monkeypatch.delitem(sys.modules, name)

    for module in ("agent", "tools", "config", "cli", "document", "gates"):
        importlib.import_module(f"metadata_assistant.{module}")


def test_agent_has_only_the_document_tools(tmp_path):
    document = Document(path=tmp_path / "paper.txt", pages=("text",))

    assert cli.build_registry(document).names() == ["read_pages", "search_document"]


def test_no_tool_accepts_a_file_path(tmp_path):
    document = Document(path=tmp_path / "paper.txt", pages=("text",))

    for schema in cli.build_registry(document).schemas():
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

    code = cli.main(["extract", str(document)])

    assert code == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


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
