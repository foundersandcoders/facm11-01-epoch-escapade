import pytest

from metadata_assistant.tools import Tool, ToolRegistry, ToolResult, make_read_file_tool

SCHEMA = {"type": "object", "properties": {}, "required": []}


def test_schemas_and_dispatch_come_from_the_same_registration():
    registry = ToolRegistry()
    registry.register(Tool("ping", "Reply pong.", SCHEMA, lambda: "pong"))

    assert registry.schemas() == [
        {"name": "ping", "description": "Reply pong.", "input_schema": SCHEMA}
    ]
    assert registry.run("ping", {}) == ToolResult(ok=True, content="pong")


def test_registering_the_same_name_twice_is_rejected():
    registry = ToolRegistry()
    registry.register(Tool("ping", "Reply pong.", SCHEMA, lambda: "pong"))

    with pytest.raises(ValueError, match="already registered"):
        registry.register(Tool("ping", "Again.", SCHEMA, lambda: "pong"))


def test_wrong_arguments_become_an_error_result_not_an_exception():
    registry = ToolRegistry()
    registry.register(Tool("ping", "Reply pong.", SCHEMA, lambda: "pong"))

    result = registry.run("ping", {"unexpected": 1})

    assert result.ok is False
    assert result.content.startswith("TypeError")


def test_read_file_reads_the_allowed_document(tmp_path):
    document = tmp_path / "paper.txt"
    document.write_text("Title: A study")
    registry = ToolRegistry()
    registry.register(make_read_file_tool(document))

    assert registry.run("read_file", {"path": str(document)}) == ToolResult(True, "Title: A study")


def test_read_file_refuses_any_other_path(tmp_path):
    document = tmp_path / "paper.txt"
    document.write_text("Title: A study")
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read")
    registry = ToolRegistry()
    registry.register(make_read_file_tool(document))

    result = registry.run("read_file", {"path": str(secret)})

    assert result.ok is False
    assert "do not read" not in result.content


def test_read_file_truncates_large_files(tmp_path):
    document = tmp_path / "big.txt"
    document.write_text("x" * 500)
    registry = ToolRegistry()
    registry.register(make_read_file_tool(document, max_chars=100))

    result = registry.run("read_file", {"path": str(document)})

    assert result.ok is True
    assert result.content.startswith("x" * 100 + "\n[truncated")
    assert "100 of 500" in result.content


def test_read_file_reports_binary_files_as_an_error(tmp_path):
    document = tmp_path / "reads.bam"
    document.write_bytes(b"\x1f\x8b\x08\x04\xff\xfe\x00")
    registry = ToolRegistry()
    registry.register(make_read_file_tool(document))

    assert registry.run("read_file", {"path": str(document)}).ok is False
