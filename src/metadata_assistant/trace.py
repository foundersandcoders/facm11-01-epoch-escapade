"""Audit trace (#19): a complete record of one run, one JSON object per line.

Every event has the same keys (``EVENT_KEYS``):

* ``run_id``: the same for every event of a run, and in the file name.
* ``seq``: 1, 2, 3... in the order things happened.
* ``time``: when the event was recorded, ISO 8601 in UTC.
* ``step``: what happened, one of ``STEPS``.
* ``duration_ms``: how long the step took, or ``null`` when it is not timed.
* ``data``: the inputs, outputs and decisions of the step.

The steps cover requirement §6 and ADR 0001:

==================  ==========================================================================
``run_start``       the command, the document (name, size, SHA-256), the model and its settings
``gate``            each gate: request, document, confidentiality (declared level, how it was
                    declared, markings found, evidence of publication) and its decision
``user_input``      anything the user was asked, and the answer (the classification prompt)
``route``           the domain the rules chose, or the candidates left to the agent
``taxonomy``        the domain pack used: its taxonomy and manifest template, with their hashes
``llm_turn``        one model call: stop reason, model that answered, tokens, duration
``assistant_text``  what the agent said between tool calls: its decisions, in its words
``tool_call``       a tool the agent called, with its arguments
``tool_result``     what the tool returned, whether it succeeded, and its duration
``warning``         something that fails nothing but should be seen (a prompt-cache miss)
``validation``      the problems code found in the submitted manifest
``review``          the review status, its reasons and the fields to check
``output``          the files written
``error``           why the run stopped early
``run_end``         the outcome, the exit code, the total duration and tokens
==================  ==========================================================================

The trace quotes the document (tool results hold page text, the manifest holds quotes), so
it inherits the document's confidentiality, like the evidence. A blocked document never
reaches the LLM, so its trace holds only the gate decisions.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from metadata_assistant.domains import DOMAINS_DIR, PACK_FILES, RULES_FILE

EVENT_KEYS = ("run_id", "seq", "time", "step", "duration_ms", "data")
STEPS = (
    "run_start",
    "gate",
    "user_input",
    "route",
    "taxonomy",
    "llm_turn",
    "assistant_text",
    "tool_call",
    "tool_result",
    "warning",
    "validation",
    "review",
    "output",
    "error",
    "run_end",
)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def document_info(path: Path) -> dict[str, Any]:
    """Name, size and SHA-256 of the input file, or ``None`` for what cannot be read."""
    readable = path.is_file()
    return {
        "name": path.name,
        "size_bytes": path.stat().st_size if readable else None,
        "sha256": sha256_of(path) if readable else None,
    }


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")


class Trace:
    """Writes the events of one run to ``path``, one line each, as they happen: a run that
    crashes still leaves the trace of what it did."""

    def __init__(self, path: Path, run_id: str | None = None) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.path = path
        self.seq = 0
        self.started = time.monotonic()
        self.usage: dict[str, int] = {}  # tokens of every model call so far
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    @classmethod
    def in_folder(cls, folder: Path) -> Trace:
        """A new trace in ``folder``, named by its start time and run ID."""
        run_id = uuid.uuid4().hex[:12]
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
        return cls(folder / f"{stamp}-{run_id}.trace.jsonl", run_id)

    def event(self, step: str, duration_ms: float | None = None, **data: Any) -> dict[str, Any]:
        if step not in STEPS:
            raise ValueError(f"unknown trace step: {step!r}")
        self.seq += 1
        event = {
            "run_id": self.run_id,
            "seq": self.seq,
            "time": _now(),
            "step": step,
            "duration_ms": None if duration_ms is None else round(duration_ms, 1),
            "data": data,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return event

    @contextmanager
    def timed(self) -> Iterator[dict[str, float]]:
        """Measures a block: ``with trace.timed() as t: ...`` then ``t["ms"]``."""
        timer = {"ms": 0.0}
        start = time.monotonic()
        try:
            yield timer
        finally:
            timer["ms"] = (time.monotonic() - start) * 1000

    def elapsed_ms(self) -> float:
        return (time.monotonic() - self.started) * 1000

    # ---- the steps that ``extract`` and ``evaluate`` both record ----------------------

    def gate(self, result: Any, ms: float) -> None:
        """A ``GateResult``: the gate, its decision and the facts behind it."""
        self.event(
            "gate",
            ms,
            gate=result.gate,
            passed=result.passed,
            reason=result.reason,
            message=result.message,
            details=result.details,
        )

    def route(self, routing: Any, ms: float) -> None:
        """The router's decision: a domain, or the candidates left to the agent."""
        self.event(
            "route",
            ms,
            passed=routing.passed,
            domain=routing.details.get("domain"),
            source=routing.details.get("domain_source"),
            reason=routing.reason,
            message=routing.message,
            details=routing.details,
        )

    def taxonomy(self, domain: str, field_count: int) -> None:
        """The taxonomy and manifest template used, with a hash of each file, so the exact
        version behind a manifest can be found again."""
        folder = DOMAINS_DIR / domain
        files = [folder / n for n in (*PACK_FILES, RULES_FILE) if (folder / n).exists()]
        self.event(
            "taxonomy",
            None,
            domain=domain,
            fields=field_count,
            source=str(folder.relative_to(DOMAINS_DIR.parent)),  # no local path in the trace
            files={f.name: sha256_of(f) for f in files},
        )

    def result(self, violations: list[Any], review: dict[str, Any]) -> None:
        """What code found in the submitted manifest, and the review status (#18)."""
        self.event("validation", None, problems=[v.as_dict() for v in violations])
        self.event(
            "review",
            None,
            status=review["status"],
            reasons=review["reasons"],
            fields_to_review=review["fields_to_review"],
            confidence={name: f["confidence"] for name, f in review["fields"].items()},
            proposed_terms=review["proposed_terms"],
        )

    def end(self, outcome: str, exit_code: int | None = None) -> None:
        self.event(
            "run_end", self.elapsed_ms(), outcome=outcome, exit_code=exit_code, usage=self.usage
        )

    def agent_event(self, event: dict[str, Any]) -> None:
        """Record an event of the agent loop (``agent.run_agent``'s ``on_event``)."""
        kind = event["type"]
        data = {k: v for k, v in event.items() if k not in ("type", "duration_ms")}
        duration = event.get("duration_ms")
        if kind == "stop":
            for key, value in (event.get("usage") or {}).items():
                self.usage[key] = self.usage.get(key, 0) + value
            self.event("llm_turn", duration, **data)
        elif kind in ("assistant_text", "tool_call", "tool_result"):
            self.event(kind, duration, **data)
        elif kind == "cache_miss":
            self.event("warning", None, message="the prompt cache was not read", **data)
        # turn_start and ended_by_tool add nothing: llm_turn carries the turn number, and
        # the tool_result of the terminal tool shows it was accepted.


def read_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _short(value: Any, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _describe(event: dict[str, Any], limit: int) -> str:
    step, d = event["step"], event["data"]
    if step == "run_start":
        doc = d.get("document", {})
        return f"{doc.get('name')} ({doc.get('size_bytes')} bytes), model {d.get('model')}"
    if step == "gate":
        verdict = "passed" if d.get("passed") else f"BLOCKED [{d.get('reason')}] {d.get('message')}"
        return f"{d.get('gate')}: {verdict} {_short(d.get('details', {}), limit)}"
    if step == "user_input":
        return f"asked: {d.get('question')} -> {d.get('answer')}"
    if step == "route":
        return f"{d.get('domain') or 'undecided'} ({d.get('source') or d.get('message')})"
    if step == "taxonomy":
        return f"{d.get('domain')} pack, {d.get('fields')} fields, from {d.get('source')}"
    if step == "llm_turn":
        u = d.get("usage") or {}
        return (
            f"turn {d.get('turn')}: {d.get('stop_reason')} ({d.get('model') or '?'}; in "
            f"{u.get('input_tokens', 0)}, cached {u.get('cache_read_input_tokens', 0)}, out "
            f"{u.get('output_tokens', 0)})"
        )
    if step == "assistant_text":
        return _short(d.get("text", ""), limit)
    if step == "tool_call":
        return f"{d.get('name')}({_short(d.get('input', {}), limit)})"
    if step == "tool_result":
        status = "ok" if d.get("ok") else "error"
        return f"{d.get('name')} {status}: {_short(d.get('content', ''), limit)}"
    if step == "validation":
        problems = d.get("problems", [])
        if not problems:
            return "no problems"
        return f"{len(problems)} problem(s): " + _short(
            [f"{p.get('field')}: {p.get('message')}" for p in problems], limit
        )
    if step == "review":
        fields = ", ".join(d.get("fields_to_review", [])) or "none"
        return f"{d.get('status')}; fields to check: {fields}"
    if step == "run_end":
        usage = _short(d.get("usage", {}), limit)
        return f"{d.get('outcome')} (exit {d.get('exit_code')}), tokens {usage}"
    return _short(d, limit)


def format_trace(events: list[dict[str, Any]], limit: int = 160) -> str:
    """A readable view: one line per event, with the time since the run started."""
    if not events:
        return "empty trace"
    start = datetime.datetime.fromisoformat(events[0]["time"])
    lines = [f"run {events[0]['run_id']}, started {events[0]['time']}"]
    for e in events:
        offset = (datetime.datetime.fromisoformat(e["time"]) - start).total_seconds()
        took = f" ({e['duration_ms'] / 1000:.1f}s)" if e["duration_ms"] is not None else ""
        lines.append(f"{offset:7.1f}s  {e['step']:<14} {_describe(e, limit)}{took}")
    return "\n".join(lines)
