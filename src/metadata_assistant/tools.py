"""Tool registry: each tool's name, schema and function live together.

The first skeleton kept the schemas in one list and the dispatch in an if-chain, which can
drift apart. Here a tool is registered once, and the registry produces both the schema list
sent to the model and the dispatch.

Tools return a ``ToolResult`` so that success or failure is an explicit flag, never guessed
from the text of the result.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_READ_CHARS = 50_000


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    func: Callable[..., str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """The tool definitions in the shape the Messages API expects."""
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self._tools.values()
        ]

    def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run a tool. Never raises: every failure becomes ``ToolResult(ok=False, ...)``
        so the model can see what went wrong and the loop keeps going."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, content=f"Unknown tool '{name}'")
        try:
            return ToolResult(ok=True, content=tool.func(**arguments))
        except Exception as e:  # noqa: BLE001 - a tool failure must not crash the agent
            return ToolResult(ok=False, content=f"{type(e).__name__}: {e}")


def make_read_file_tool(allowed_path: Path, max_chars: int = MAX_READ_CHARS) -> Tool:
    """A ``read_file`` tool confined to one file.

    Temporary: issue #11 replaces it with page-aware ``read_pages`` / ``search_document``.
    The agent can read only the file the user passed in, and never more than ``max_chars``
    characters, so a huge file cannot fill the model's context.
    """
    allowed = allowed_path.resolve()

    def read_file(path: str) -> str:
        if Path(path).resolve() != allowed:
            raise PermissionError(f"Only {allowed.name} may be read in this run")
        text = allowed.read_text()
        if len(text) > max_chars:
            return (
                text[:max_chars] + f"\n[truncated: showing {max_chars} of {len(text)} characters]"
            )
        return text

    return Tool(
        name="read_file",
        description=f"Read the text of the document for this run. The only path is: {allowed}",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        func=read_file,
    )
