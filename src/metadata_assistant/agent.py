"""The agent loop.

The loop sends the conversation to the model, runs any tools the model asks for, sends the
results back, and repeats until the model finishes.

Nothing here runs on import and nothing here creates an API client: the client is passed in.
That is what lets the tests drive the loop with a fake client and no API key.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from metadata_assistant.config import AgentConfig
from metadata_assistant.tools import ToolRegistry

Event = dict[str, Any]
EventHandler = Callable[[Event], None]


class AgentError(RuntimeError):
    """The loop could not finish normally. ``stop_reason`` says why, when the model said."""

    def __init__(self, message: str, stop_reason: str | None = None) -> None:
        super().__init__(message)
        self.stop_reason = stop_reason


@dataclass(frozen=True)
class AgentResult:
    text: str
    stop_reason: str
    turns: int
    ended_by: str | None = None  # the terminal tool that ended the run, if one did


def print_event(event: Event) -> None:
    """Default event handler: a readable line per event, on stderr so that stdout carries
    only the result. Issue #19 adds a JSONL trace."""
    kind = event["type"]
    if kind == "turn_start":
        print(f"\n--- Turn {event['turn']} ---", file=sys.stderr)
    elif kind == "assistant_text":
        print(f"[assistant] {event['text']}", file=sys.stderr)
    elif kind == "tool_call":
        print(f"[tool call] {event['name']}({event['input']})", file=sys.stderr)
    elif kind == "tool_result":
        content = event["content"]
        status = "ok" if event["ok"] else "error"
        print(
            f"[tool result: {status}] {content[:200]}{'...' if len(content) > 200 else ''}",
            file=sys.stderr,
        )
    elif kind == "stop":
        print(f"[stop] {event['stop_reason']}", file=sys.stderr)
    elif kind == "ended_by_tool":
        print(f"[done] {event['name']} accepted", file=sys.stderr)


def _text_of(content: list[Any]) -> str:
    return "\n".join(block.text for block in content if block.type == "text")


def run_agent(
    client: Any,
    prompt: str,
    registry: ToolRegistry,
    config: AgentConfig | None = None,
    system: str | None = None,
    on_event: EventHandler = print_event,
) -> AgentResult:
    """Run the loop until the model finishes, and return its final text.

    ``client`` is anything with ``client.messages.create(...)``: the real Anthropic client,
    or a fake in tests.

    The run also ends as soon as a terminal tool (``Tool.terminal``) succeeds; the result
    then names it in ``ended_by``.

    Raises ``AgentError`` when the reply is cut off, the model stops for a reason we do not
    handle, or the turn limit is reached.
    """
    config = config or AgentConfig()
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

    for turn in range(1, config.max_turns + 1):
        on_event({"type": "turn_start", "turn": turn})

        request: dict[str, Any] = {
            "model": config.model,
            "max_tokens": config.max_tokens,
            "tools": registry.schemas(),
            "messages": messages,
        }
        if system:
            request["system"] = system
        response = client.messages.create(**request)

        for block in response.content:
            if block.type == "text":
                on_event({"type": "assistant_text", "text": block.text})
        stop_reason = response.stop_reason
        on_event({"type": "stop", "turn": turn, "stop_reason": stop_reason})

        # Decide what to do from the stop reason *before* running any tool: a reply cut off
        # at max_tokens may contain a half-written tool call that must not be executed.
        if stop_reason in ("end_turn", "stop_sequence"):
            return AgentResult(text=_text_of(response.content), stop_reason=stop_reason, turns=turn)

        if stop_reason == "max_tokens":
            raise AgentError(
                f"The model's reply was cut off at max_tokens={config.max_tokens}. "
                "Raise max_tokens or ask for a shorter answer.",
                stop_reason,
            )

        if stop_reason != "tool_use":
            raise AgentError(
                f"The model stopped for an unhandled reason: {stop_reason}", stop_reason
            )

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        ended_by = None
        for block in response.content:
            if block.type != "tool_use":
                continue
            on_event({"type": "tool_call", "name": block.name, "input": block.input})
            result = registry.run(block.name, block.input)
            on_event(
                {
                    "type": "tool_result",
                    "name": block.name,
                    "ok": result.ok,
                    "content": result.content,
                }
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result.content,
                    "is_error": not result.ok,
                }
            )
            if result.ok and ended_by is None and registry.is_terminal(block.name):
                ended_by = block.name
        if not tool_results:
            raise AgentError("The model reported tool_use but sent no tool calls", stop_reason)
        if ended_by is not None:
            on_event({"type": "ended_by_tool", "turn": turn, "name": ended_by})
            return AgentResult(
                text=_text_of(response.content),
                stop_reason=stop_reason,
                turns=turn,
                ended_by=ended_by,
            )
        # All results for one assistant turn go back together in a single user message.
        messages.append({"role": "user", "content": tool_results})

    raise AgentError(f"The agent did not finish within {config.max_turns} turns")
