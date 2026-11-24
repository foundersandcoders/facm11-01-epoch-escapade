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
