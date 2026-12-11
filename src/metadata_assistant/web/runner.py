"""Runs for the demo web app (#23): live runs of ``extract`` and replays of saved runs.

A live run calls the CLI's own ``extract`` in a background thread, so the web app goes
through exactly the same gates, router, agent and review as the command line, and writes
the same audit trace and output files. The only difference is that it never asks a
question: a document with no classification is blocked, and the page offers the choice
and starts a new run with the answer.

The trace is the event stream: every event written to it is also kept in memory, and the
page polls for the new ones.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metadata_assistant import cli
from metadata_assistant.document import load_document
from metadata_assistant.evaluation import GOLD_DIR
from metadata_assistant.trace import Trace, read_trace

OUTCOMES = {0: "completed", 1: "failed", 2: "blocked"}
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
GOLD_ID = re.compile(r"^[a-z]+-\d{2}$")


class LiveTrace(Trace):
    """A trace that also keeps its events in memory, for the page to read as they happen."""

    def __init__(self, path: Path, run_id: str, sink: Callable[[dict[str, Any]], None]) -> None:
        super().__init__(path, run_id)
        self._sink = sink

    def event(self, step: str, duration_ms: float | None = None, **data: Any) -> dict[str, Any]:
        event = super().event(step, duration_ms, **data)
        # Through JSON, as in the file: paths and enums become strings.
        self._sink(json.loads(json.dumps(event, ensure_ascii=False, default=str)))
        return event


@dataclass
class LiveRun:
    run_id: str
    folder: Path
    document: Path
    domain: str | None
    classification: str | None
    events: list[dict[str, Any]] = field(default_factory=list)
    outcome: str | None = None  # completed, failed or blocked, once finished
    thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        return self.outcome is not None

    @property
    def trace_path(self) -> Path:
        return self.folder / "trace.jsonl"

    @property
    def out(self) -> Path:
        return self.folder / "out"

    def result(self) -> dict[str, Any] | None:
        """The output files of a completed run, merged into one object."""
        if not (self.out / "manifest.json").is_file():
            return None
        review = json.loads((self.out / "review.json").read_text())
        evidence = json.loads((self.out / "evidence.json").read_text())
        return {
            "document": evidence["document"],
            "domain": evidence["domain"],
            "domain_source": evidence["domain_source"],
            "status": review["status"],
            "manifest": json.loads((self.out / "manifest.json").read_text()),
            "evidence": evidence["evidence"],
            "validation": review["validation"],
            "review": {
                k: review[k]
                for k in ("status", "reasons", "fields_to_review", "fields", "proposed_terms")
            },
            "model": review.get("model"),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "document": self.document.name,
            "domain": self.domain,
            "classification": self.classification,
            "outcome": self.outcome,
        }


class Runs:
    """The live runs started since the server started, each in its own folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._runs: dict[str, LiveRun] = {}

    def get(self, run_id: str) -> LiveRun | None:
        return self._runs.get(run_id)

    def all(self) -> list[LiveRun]:
        return list(self._runs.values())

    def new_folder(self) -> tuple[str, Path]:
        run_id = uuid.uuid4().hex[:12]
        folder = self.folder / run_id
        folder.mkdir(parents=True, exist_ok=True)
        return run_id, folder

    def start(
        self,
        run_id: str,
        folder: Path,
        document: Path,
        domain: str | None,
        classification: str | None,
        background: bool = True,
    ) -> LiveRun:
        run = LiveRun(run_id, folder, document, domain or None, classification or None)
        self._runs[run_id] = run
        if background:
            run.thread = threading.Thread(target=execute, args=(run,), daemon=True)
            run.thread.start()
        else:
            execute(run)
        return run


def execute(run: LiveRun) -> None:
    """Run ``extract`` as the CLI does with ``--no-input --out``, recording every event."""
    args = argparse.Namespace(
        path=run.document,
        domain=run.domain,
        classification=run.classification,
        no_input=True,
        out=run.out,
        trace=run.trace_path,
    )
    trace = LiveTrace(run.trace_path, run.run_id, run.events.append)
    code = 1
    try:
        code = cli.extract(args, trace)
    except Exception as e:  # noqa: BLE001 - recorded in the trace and shown on the page
        trace.event("error", None, message=f"{type(e).__name__}: {e}")
    finally:
        trace.end(OUTCOMES.get(code, "failed"), code)
        run.outcome = OUTCOMES.get(code, "failed")


def safe_name(name: str) -> str:
    """An uploaded file's name, reduced to its base name and safe characters."""
    base = SAFE_NAME.sub("_", Path(name or "document").name).strip("._") or "document"
    return base[:100]


# ---- replays of saved gold runs ----------------------------------------------------------


def list_replays(folder: Path) -> list[dict[str, Any]]:
    """The saved gold results in ``folder`` (an ``evaluate`` output), one line each."""
    replays = []
    for path in sorted((folder / "results").glob("*.json")):
        if not GOLD_ID.match(path.stem):
            continue
        result = json.loads(path.read_text())
        replays.append(
            {
                "id": path.stem,
                "domain": result.get("domain") or result.get("gold_domain"),
                "title": (result.get("manifest") or {}).get("title"),
                "status": result.get("status"),
                "error": result.get("error"),
                "traced": (folder / "traces" / f"{path.stem}.trace.jsonl").is_file(),
            }
        )
    return replays


def load_replay(folder: Path, gold_id: str) -> dict[str, Any] | None:
    """One saved result with its trace, or ``None`` for an unknown id."""
    if not GOLD_ID.match(gold_id):
        return None
    path = folder / "results" / f"{gold_id}.json"
    if not path.is_file():
        return None
    trace = folder / "traces" / f"{gold_id}.trace.jsonl"
    return {
        "result": json.loads(path.read_text()),
        "events": read_trace(trace) if trace.is_file() else [],
    }


def gold_pdf(gold_id: str, gold_dir: Path = GOLD_DIR) -> Path | None:
    if not GOLD_ID.match(gold_id):
        return None
    path = gold_dir / gold_id.split("-")[0] / "pdf" / f"{gold_id}.pdf"
    return path if path.is_file() else None


def page_texts(path: Path) -> list[str] | None:
    """The text of each page, as the agent saw it, or ``None`` if it cannot be loaded."""
    try:
        return list(load_document(path).pages)
    except Exception:  # noqa: BLE001 - a blocked file may not load at all
        return None
