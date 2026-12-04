import pytest

from metadata_assistant.tools import Tool, ToolRegistry, ToolResult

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


# ---- coverage of the document (#16) ---------------------------------------------------------

from pathlib import Path  # noqa: E402

from metadata_assistant.document import Document  # noqa: E402
from metadata_assistant.tools import ReadLog, make_document_tools, page_ranges  # noqa: E402


def test_document_tools_record_what_the_agent_saw():
    document = Document(path=Path("x.txt"), pages=("alpha", "beta", "alpha beta", "gamma"))
    log = ReadLog()
    read, search = make_document_tools(document, log=log)

    read.func(start=1, end=2)
    search.func(query="Alpha")
    search.func(query="delta")

    assert log.pages_read == {1, 2}
    assert log.searches == [("alpha", [1, 3]), ("delta", [])]
    assert log.pages_in_search_results == {3}
    assert log.as_dict() == {
        "pages_read": [1, 2],
        "searches": [{"query": "alpha", "pages": [1, 3]}, {"query": "delta", "pages": []}],
    }


def test_a_page_cut_at_the_size_limit_is_not_counted_as_read():
    document = Document(path=Path("x.txt"), pages=("x" * 1000,))
    log = ReadLog()
    read, _ = make_document_tools(document, max_chars=500, log=log)

    assert "truncated" in read.func(start=1)
    assert log.pages_read == set()


@pytest.mark.parametrize(
    ("pages", "text"),
    [(set(), "none"), ({4}, "4"), ({1, 2, 3, 7}, "1-3, 7"), ({9, 1, 2, 5, 6}, "1-2, 5-6, 9")],
)
def test_page_ranges(pages, text):
    assert page_ranges(pages) == text
