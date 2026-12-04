"""Evaluation harness (D1, #20): run the pipeline over the gold set and score each field.

``run_gold`` runs the whole pipeline (gates, router, agent, review) on each gold document
and saves one result per document. ``score_results`` compares the saved results with the
gold labels; it needs no API, so a run can be scored again after a change to the rules.

Comparison rules per field, with no LLM judge:

* **Exact** for allowed values, years, DOIs, numbers, URLs and dates (DOIs and URLs
  compared without case; a URL without its trailing slash).
* **Text** for free text (a string field without allowed values, such as a title):
  equal after normalisation (case, accents, punctuation and spacing ignored), or similar
  above ``TEXT_THRESHOLD``.
* **Sets** for list fields: each item matched once, by the rule for one item (exact for
  allowed values, text for names and identifiers); true positives are the matched items.

A single-value field counts one true positive when right, one false positive and one
false negative when wrong, one false positive when gold is null, one false negative when
the agent left it null. Two nulls count nothing, and are correct. A null is not penalised
when the gold label says the document does not establish the value (``present: false``),
as ``tests/gold/README.md`` says.

The review status is scored per field: a field flagged for review should be one that is
wrong, and a field not flagged should be right. ``missed`` counts the wrong fields that
were not flagged: the errors that would reach the catalogue unseen.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from metadata_assistant import __version__
from metadata_assistant.agent import EventHandler, print_event
from metadata_assistant.config import AgentConfig
from metadata_assistant.document import load_document
from metadata_assistant.domains import DomainPack
from metadata_assistant.fields import FieldSpec
from metadata_assistant.gates import ReasonCode, check_confidentiality
from metadata_assistant.pipeline import run_extraction
from metadata_assistant.review import build_review
from metadata_assistant.router import resolve_selection, route
from metadata_assistant.trace import Trace, document_info
from metadata_assistant.validator import report

GOLD_DIR = Path(__file__).resolve().parents[2] / "tests" / "gold"
TEXT_THRESHOLD = 0.9


# ---- comparing one field --------------------------------------------------------------------


def _normalise_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", text.casefold())


def same_text(a: Any, b: Any) -> bool:
    na, nb = _normalise_text(a), _normalise_text(b)
    return na == nb or SequenceMatcher(None, na, nb).ratio() >= TEXT_THRESHOLD


def same_exact(spec: FieldSpec, a: Any, b: Any) -> bool:
    if spec.type in ("doi", "url") and isinstance(a, str) and isinstance(b, str):
        return a.strip().rstrip("/").casefold() == b.strip().rstrip("/").casefold()
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def rule_for(spec: FieldSpec) -> str:
    """``set``, ``text`` or ``exact``: how a field is compared."""
    if spec.type == "list[string]":
        return "set"
    if spec.type == "string" and not spec.options:
        return "text"
    return "exact"


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __iadd__(self, other: Counts) -> Counts:
        self.tp, self.fp, self.fn = self.tp + other.tp, self.fp + other.fp, self.fn + other.fn
        return self

    @property
    def correct(self) -> bool:
        return self.fp == 0 and self.fn == 0

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
        }


def compare_field(spec: FieldSpec, got: Any, want: Any, null_allowed: bool = False) -> Counts:
    """True and false positives and negatives for one field of one document.
    ``null_allowed``: the gold label says the document does not establish the value, so a
    null answer is not a miss."""
    got_items = [] if got is None else (got if isinstance(got, list) else [got])
    want_items = [] if want is None else (want if isinstance(want, list) else [want])
    if not got_items and null_allowed:
        return Counts()

    rule = rule_for(spec)
    if rule == "set":
        same: Callable[[Any, Any], bool] = (lambda a, b: a == b) if spec.options else same_text
    elif rule == "text":
        same = same_text
    else:
        same = lambda a, b: same_exact(spec, a, b)  # noqa: E731

    unmatched = list(want_items)
    tp = 0
    for item in got_items:
        match = next((w for w in unmatched if same(item, w)), None)
        if match is not None:
            unmatched.remove(match)
            tp += 1
    return Counts(tp=tp, fp=len(got_items) - tp, fn=len(unmatched))


def score_document(
    fields: Sequence[FieldSpec], result: Mapping[str, Any], label: Mapping[str, Any]
) -> dict[str, Counts]:
    """Counts per field for one document's result against its gold label."""
    manifest = result.get("manifest") or {}
    absent = {
        name for name, entry in label.get("evidence", {}).items() if entry.get("present") is False
    }
    return {
        spec.name: compare_field(
            spec, manifest.get(spec.name), label["manifest"].get(spec.name), spec.name in absent
        )
        for spec in fields
    }


# ---- the report -----------------------------------------------------------------------------


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def score_results(
    results: Iterable[Mapping[str, Any]],
    packs: Mapping[str, DomainPack],
    gold_dir: Path = GOLD_DIR,
) -> dict[str, Any]:
    """The report: per domain, per field precision and recall, how right the review was,
    and what the runs cost. Results whose run failed count every expected value missed."""
    domains: dict[str, dict[str, Any]] = {}
    for result in results:
        doc_id = result["id"]
        domain = result["gold_domain"]
        label = json.loads((gold_dir / domain / f"{doc_id}.json").read_text())
        fields = packs[domain].fields
        d = domains.setdefault(
            domain,
            {
                "documents": [],
                "fields": {spec.name: Counts() for spec in fields},
                "review": {"flagged": 0, "flagged_wrong": 0, "unflagged": 0, "missed": 0},
                "status": {},
                "cost": {"turns": 0, "drafts_checked": 0, "usage": {}},
            },
        )
        if result.get("domain") not in (None, domain):
            result = {**result, "manifest": {}}  # routed to the wrong domain: nothing counts
        per_field = score_document(fields, result, label)
        wrong = [name for name, c in per_field.items() if not c.correct]
        for name, counts in per_field.items():
            d["fields"][name] += counts

        review = result.get("review") or {}
        flags = {n: f["needs_review"] for n, f in (review.get("fields") or {}).items()}
        if flags:
            for name in per_field:
                if flags.get(name):
                    d["review"]["flagged"] += 1
                    d["review"]["flagged_wrong"] += name in wrong
                else:
                    d["review"]["unflagged"] += 1
                    d["review"]["missed"] += name in wrong
        status = result.get("status") or ("failed" if result.get("error") else "unknown")
        d["status"][status] = d["status"].get(status, 0) + 1
        for key in ("turns", "drafts_checked"):
            d["cost"][key] += result.get(key) or 0
        for key, value in (result.get("usage") or {}).items():
            d["cost"]["usage"][key] = d["cost"]["usage"].get(key, 0) + value
        d["documents"].append(
            {"id": doc_id, "status": status, "wrong": wrong, "error": result.get("error")}
        )

    report_: dict[str, Any] = {}
    for domain, d in sorted(domains.items()):
        total = Counts()
        for counts in d["fields"].values():
            total += counts
        r = d["review"]
        report_[domain] = {
            "documents": d["documents"],
            "fields": {name: c.as_dict() for name, c in d["fields"].items()},
            "overall": total.as_dict(),
            "review": {
                **r,
                "flagged_were_wrong": _ratio(r["flagged_wrong"], r["flagged"]),
                "unflagged_were_wrong": _ratio(r["missed"], r["unflagged"]),
            },
            "status": d["status"],
            "cost": d["cost"],
        }
    return report_


def format_report(report_: Mapping[str, Any]) -> str:
    """The report as a table per domain."""

    def pct(x: float | None) -> str:
        return "  -  " if x is None else f"{x:5.2f}"

    lines: list[str] = []
    for domain, d in report_.items():
        docs = d["documents"]
        lines.append(f"\n{domain} ({len(docs)} documents)")
        lines.append(f"  {'field':<22} {'P':>5} {'R':>5}   tp  fp  fn")
        for name, c in d["fields"].items():
            lines.append(
                f"  {name:<22} {pct(c['precision'])} {pct(c['recall'])}  "
                f"{c['tp']:3} {c['fp']:3} {c['fn']:3}"
            )
        o = d["overall"]
        lines.append(f"  {'all fields':<22} {pct(o['precision'])} {pct(o['recall'])}")
        r = d["review"]
        lines.append(
            f"  review: {r['flagged_wrong']}/{r['flagged']} flagged fields were wrong; "
            f"{r['missed']}/{r['unflagged']} unflagged fields were wrong (missed)"
        )
        lines.append("  status: " + ", ".join(f"{k} {v}" for k, v in sorted(d["status"].items())))
        c = d["cost"]
        u = c["usage"]
        lines.append(
            f"  cost: {c['turns']} turns, {c['drafts_checked']} drafts checked; "
            f"tokens in {u.get('input_tokens', 0)}, cached "
            f"{u.get('cache_read_input_tokens', 0)}, written to cache "
            f"{u.get('cache_creation_input_tokens', 0)}, out {u.get('output_tokens', 0)}"
        )
        for doc in docs:
            if doc["error"]:
                lines.append(f"  {doc['id']}: run failed: {doc['error']}")
    return "\n".join(lines).lstrip("\n")


# ---- running the gold set -------------------------------------------------------------------


def gold_documents(gold_dir: Path = GOLD_DIR, only: Sequence[str] = ()) -> list[tuple[str, str]]:
    """``(domain, id)`` of every gold document, or of those whose id is in ``only``."""
    found = [(p.parent.name, p.stem) for p in sorted(gold_dir.glob("*/*.json"))]
    return [(domain, doc) for domain, doc in found if not only or doc in only]


def run_document(
    client: Any,
    domain: str,
    doc_id: str,
    packs: Mapping[str, DomainPack],
    config: AgentConfig,
    self_review: bool = True,
    gold_dir: Path = GOLD_DIR,
    on_event: EventHandler | None = None,
    trace: Trace | None = None,
) -> dict[str, Any]:
    """Run the pipeline on one gold document, as ``extract`` would, and return its result.
    Every gold document is openly licensed (``documents.yaml``), so it is declared public;
    the confidentiality gate still checks it for markings.

    With ``trace``, every step is recorded in it, as ``extract`` does (#19), and the result
    carries its ``run_id``."""
    path = gold_dir / domain / "pdf" / f"{doc_id}.pdf"
    if trace is None:
        return _run_document(client, domain, doc_id, path, packs, config, self_review, on_event)
    trace.event(
        "run_start",
        None,
        command="evaluate",
        arguments={"gold_id": doc_id, "gold_domain": domain, "self_review": self_review},
        document=document_info(path),
        model=config.model,
        version=__version__,
    )

    def both(event: dict[str, Any]) -> None:
        (on_event or print_event)(event)
        trace.agent_event(event)

    result = {"run_id": trace.run_id}
    try:
        result |= _run_document(
            client, domain, doc_id, path, packs, config, self_review, both, trace
        )
    except Exception as e:  # recorded, then raised as before
        trace.event("error", None, message=f"{type(e).__name__}: {e}")
        trace.end("failed")
        raise
    if result.get("error"):
        trace.event("error", None, message=result["error"])
        trace.end("failed")
    else:
        trace.event("output", None, written=["results"], manifest=result["manifest"])
        trace.end("completed")
    return result


def _run_document(
    client: Any,
    domain: str,
    doc_id: str,
    path: Path,
    packs: Mapping[str, DomainPack],
    config: AgentConfig,
    self_review: bool,
    on_event: EventHandler | None,
    trace: Trace | None = None,
) -> dict[str, Any]:
    timer = trace.timed if trace is not None else nullcontext
    document = load_document(path)
    result: dict[str, Any] = {"id": doc_id, "gold_domain": domain, "self_review": self_review}
    with timer() as t:
        gate = check_confidentiality("public", document)
    if trace is not None:
        trace.gate(gate, t["ms"])
    if not gate.passed:
        return {**result, "error": f"{gate.reason}: {gate.message}"}
    with timer() as t:
        routing = route(document, None, packs)
    if trace is not None:
        trace.route(routing, t["ms"])
        if routing.passed:
            trace.taxonomy(routing.details["domain"], len(packs[routing.details["domain"]].fields))
    if not routing.passed and routing.reason is not ReasonCode.AMBIGUOUS_DOMAIN:
        return {**result, "error": f"{routing.reason}: {routing.message}"}

    kwargs = {"on_event": on_event} if on_event is not None else {}
    run = run_extraction(
        client,
        document,
        routing,
        packs,
        set(gate.details["tools"]),
        config,
        self_review=self_review,
        **kwargs,
    )
    result.update(
        turns=run.turns,
        usage=run.usage.as_dict(),
        drafts_checked=run.submission.drafts,
        coverage={"page_count": document.page_count, **run.read_log.as_dict()},
    )
    if run.error is not None:
        return {**result, "error": str(run.error)}
    if run.selection is not None:
        routing = resolve_selection(run.selection, routing)
        if not routing.passed:
            return {**result, "error": f"{routing.reason}: {routing.message}"}
        if trace is not None:
            trace.taxonomy(routing.details["domain"], len(packs[routing.details["domain"]].fields))
    submission = run.submission
    if not submission.submitted:
        return {**result, "error": "the agent finished without submitting a manifest"}
    review = build_review(
        packs[submission.domain].fields,
        submission.evidence,
        submission.violations,
        routing.details["domain_source"],
    )
    if trace is not None:
        trace.result(submission.violations, review)
    return {
        **result,
        "domain": submission.domain,
        "domain_source": routing.details["domain_source"],
        "status": review["status"],
        "manifest": submission.manifest,
        "evidence": submission.evidence,
        "validation": report(submission.violations),
        "review": review,
    }


def load_results(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((folder / "results").glob("*.json"))]


def save(folder: Path, name: str, data: Any) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
