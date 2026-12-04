"""The agent loop.

The loop sends the conversation to the model, runs any tools the model asks for, sends the
results back, and repeats until the model finishes.

Nothing here runs on import and nothing here creates an API client: the client is passed in.
That is what lets the tests drive the loop with a fake client and no API key.

Cost and budget (#16):

* The whole conversation is sent again every turn, and page reads make it long. Prompt
  caching (top-level ``cache_control``) caches the prefix up to the last block, so each
  turn pays full price only for what is new.
  The system prompt has its own cache mark too, so the tools and the system prompt are
  still read from the cache if the rest of the conversation misses.
* The tokens of every turn are added up in ``Usage``, returned with the result or the
  error, so a run's cost is known (#19, #20). From turn 2, a turn that reads nothing from
  the cache emits a ``cache_miss`` event: a broken cache fails nothing, it only costs more.
* The agent sees its turn budget after every tool result, so it can pace its reading and
  its self-review and still submit before the limit.
"""

import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from metadata_assistant.config import AgentConfig
from metadata_assistant.tools import ToolRegistry

Event = dict[str, Any]
EventHandler = Callable[[Event], None]

FALLBACK_BETA = "server-side-fallback-2026-07-01"
LOW_TURNS = 3  # from this many turns left, the budget note asks the agent to finish


@dataclass
class Usage:
    """Tokens used over a run, from each response's ``usage``."""

    input_tokens: int = 0  # not served from the cache
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, usage: Any) -> None:
        for name in asdict(self):
            setattr(self, name, getattr(self, name) + (getattr(usage, name, 0) or 0))

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class AgentError(RuntimeError):
    """The loop could not finish normally. ``stop_reason`` says why, when the model said."""

    def __init__(
        self,
        message: str,
        stop_reason: str | None = None,
        turns: int = 0,
        usage: Usage | None = None,
    ) -> None:
        super().__init__(message)
        self.stop_reason = stop_reason
        self.turns = turns
        self.usage = usage or Usage()


@dataclass(frozen=True)
class AgentResult:
    text: str
    stop_reason: str
    turns: int
    ended_by: str | None = None  # the terminal tool that ended the run, if one did
    usage: Usage = field(default_factory=Usage)


def print_event(event: Event) -> None:
    """Default event handler: a readable line per event, on stderr so that stdout carries
    only the result. The audit trace (#19) records the same events in a file."""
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
        usage = event.get("usage") or {}
        tokens = (
            f" (in {usage.get('input_tokens', 0)}, cached {usage.get('cache_read_input_tokens', 0)}"
            f", out {usage.get('output_tokens', 0)})"
            if usage
            else ""
        )
        print(f"[stop] {event['stop_reason']}{tokens}", file=sys.stderr)
    elif kind == "cache_miss":
        print(f"[warning] turn {event['turn']} read nothing from the prompt cache", file=sys.stderr)
    elif kind == "ended_by_tool":
        print(f"[done] {event['name']} accepted", file=sys.stderr)


def _text_of(content: list[Any]) -> str:
    return "\n".join(block.text for block in content if block.type == "text")


def budget_note(turn: int, max_turns: int, terminal: list[str]) -> str:
    """The line sent with each turn's tool results, so the agent can pace itself."""
    left = max_turns - turn
    note = f"[Turn {turn} of {max_turns} used; {left} left.]"
    if left <= LOW_TURNS and terminal:
        note += f" Finish now: call {' or '.join(terminal)} with what you have."
    return note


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

    Raises ``AgentError`` when the reply is cut off, the model declines, stops for a reason
    we do not handle, or the turn limit is reached.
    """
    config = config or AgentConfig()
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    usage = Usage()
    terminal = [name for name in registry.names() if registry.is_terminal(name)]
    # The refusal fallback is a beta parameter, so it goes through the beta endpoint.
    create = client.beta.messages.create if config.uses_fallbacks else client.messages.create

    for turn in range(1, config.max_turns + 1):
        on_event({"type": "turn_start", "turn": turn})

        request: dict[str, Any] = {
            "model": config.model,
            "max_tokens": config.max_tokens,
            "tools": registry.schemas(),
            "messages": messages,
            # Cache the conversation up to its last block: the tools, the system prompt
            # and every page already read are not paid in full again next turn.
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            request["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]
        if config.effort:
            request["output_config"] = {"effort": config.effort}
        if config.uses_fallbacks:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"
        started = time.monotonic()
        response = create(**request)
        call_ms = (time.monotonic() - started) * 1000
        turn_usage = Usage()
        turn_usage.add(getattr(response, "usage", None))
        usage.add(getattr(response, "usage", None))
        if turn > 1 and turn_usage.cache_read_input_tokens == 0:
            on_event({"type": "cache_miss", "turn": turn})

        for block in response.content:
            if block.type == "text":
                on_event({"type": "assistant_text", "text": block.text})
        stop_reason = response.stop_reason
        on_event(
            {
                "type": "stop",
                "turn": turn,
                "stop_reason": stop_reason,
                # The model that answered: the refusal fallback may switch to another one.
                "model": getattr(response, "model", None),
                "usage": turn_usage.as_dict(),
                "duration_ms": call_ms,
            }
        )

        def fail(message: str, stop_reason: str = stop_reason, turn: int = turn) -> AgentError:
            return AgentError(message, stop_reason, turns=turn, usage=usage)

        # Decide what to do from the stop reason *before* running any tool: a reply cut off
        # at max_tokens may contain a half-written tool call that must not be executed.
        if stop_reason in ("end_turn", "stop_sequence"):
            return AgentResult(
                text=_text_of(response.content), stop_reason=stop_reason, turns=turn, usage=usage
            )

        if stop_reason == "max_tokens":
            raise fail(
                f"The model's reply was cut off at max_tokens={config.max_tokens}. "
                "Raise max_tokens or ask for a shorter answer."
            )

        if stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise fail(f"The model declined the request (category: {category or 'not given'})")

        if stop_reason != "tool_use":
            raise fail(f"The model stopped for an unhandled reason: {stop_reason}")

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        ended_by = None
        for block in response.content:
            if block.type != "tool_use":
                continue
            on_event({"type": "tool_call", "name": block.name, "input": block.input})
            started = time.monotonic()
            result = registry.run(block.name, block.input)
            on_event(
                {
                    "type": "tool_result",
                    "name": block.name,
                    "ok": result.ok,
                    "content": result.content,
                    "duration_ms": (time.monotonic() - started) * 1000,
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
            raise fail("The model reported tool_use but sent no tool calls")
        if ended_by is not None:
            on_event({"type": "ended_by_tool", "turn": turn, "name": ended_by})
            return AgentResult(
                text=_text_of(response.content),
                stop_reason=stop_reason,
                turns=turn,
                ended_by=ended_by,
                usage=usage,
            )
        # All results for one assistant turn go back together in a single user message,
        # followed by the turn budget.
        note = {"type": "text", "text": budget_note(turn, config.max_turns, terminal)}
        messages.append({"role": "user", "content": [*tool_results, note]})

    raise AgentError(
        f"The agent did not finish within {config.max_turns} turns",
        turns=config.max_turns,
        usage=usage,
    )
