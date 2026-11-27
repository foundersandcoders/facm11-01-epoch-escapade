"""Tool registry: each tool's name, schema and function live together.

The first skeleton kept the schemas in one list and the dispatch in an if-chain, which can
drift apart. Here a tool is registered once, and the registry produces both the schema list
sent to the model and the dispatch.

Tools return a ``ToolResult`` so that success or failure is an explicit flag, never guessed
from the text of the result.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from metadata_assistant.document import Document

MAX_READ_CHARS = 50_000
SNIPPET_CONTEXT = 120  # characters of context on each side of a search match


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
    # The run ends as soon as this tool succeeds (``submit_manifest``, #14).
    terminal: bool = False


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def is_terminal(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and tool.terminal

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


def make_document_tools(document: Document, max_chars: int = MAX_READ_CHARS) -> list[Tool]:
    """``read_pages`` and ``search_document``, both bound to one loaded document.

    Neither tool takes a path, so the agent cannot read any other file. Every result is
    capped at ``max_chars`` characters, so a long document cannot fill the model's context.
    """
    n = document.page_count

    def read_pages(start: int, end: int | None = None) -> str:
        end = start if end is None else end
        if start > end:
            raise ValueError(f"start ({start}) is after end ({end})")
        document.page(start)  # raises if out of range
        document.page(end)
        parts: list[str] = []
        used = 0
        for number in range(start, end + 1):
            block = f"=== Page {number} of {n} ===\n{document.page(number).strip()}\n"
            if used + len(block) > max_chars:
                if not parts:  # a single page larger than the cap: send its beginning
                    shown = max_chars - 200
                    parts.append(
                        block[:shown] + f"\n[page {number} truncated: showing {shown} of "
                        f"{len(block)} characters; use search_document to find the rest]\n"
                    )
                else:
                    parts.append(
                        f"[stopped before page {number}: size limit reached; "
                        f"call read_pages(start={number}) to continue]\n"
                    )
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts)

    def search_document(query: str, max_results: int = 10) -> str:
        needle = " ".join(query.split()).lower()
        if not needle:
            raise ValueError("query is empty")
        hits: list[str] = []
        total = 0
        for number, text in enumerate(document.pages, start=1):
            flat = " ".join(text.split())
            lower = flat.lower()
            at = lower.find(needle)
            while at != -1:
                total += 1
                if len(hits) < max_results:
                    lo, hi = max(0, at - SNIPPET_CONTEXT), at + len(needle) + SNIPPET_CONTEXT
                    snippet = (
                        ("..." if lo else "") + flat[lo:hi] + ("..." if hi < len(flat) else "")
                    )
                    hits.append(f"[page {number}] {snippet}")
                at = lower.find(needle, at + len(needle))
        if not hits:
            return f"No matches for {query!r} in {n} pages."
        header = f"{total} match(es) for {query!r}"
        if total > len(hits):
            header += f", showing the first {len(hits)}"
        result = header + ":\n" + "\n".join(hits)
        return result[:max_chars]

    return [
        Tool(
            name="read_pages",
            description=(
                f"Read the text of pages start to end (inclusive) of the document for this run. "
                f"The document has {n} page(s), numbered from 1. Each page is headed "
                f"'=== Page N of {n} ==='; cite these page numbers as evidence. Long ranges are "
                f"cut at a size limit, with a note saying where to continue."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "minimum": 1, "maximum": n},
                    "end": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": n,
                        "description": "Last page to read; defaults to start.",
                    },
                },
                "required": ["start"],
            },
            func=read_pages,
        ),
        Tool(
            name="search_document",
            description=(
                "Find a word or phrase in the document (case-insensitive, exact phrase). "
                "Returns each match with its page number and the surrounding text."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["query"],
            },
            func=search_document,
        ),
    ]
