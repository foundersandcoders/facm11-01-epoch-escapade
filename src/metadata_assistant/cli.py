"""Command-line entry point: ``metadata-assistant extract <file>``,
``metadata-assistant validate <manifest.json>``, ``metadata-assistant evaluate`` and
``metadata-assistant trace <file>``.

This is the only place that creates the real API client.
"""

import argparse
import datetime
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from metadata_assistant import __version__
from metadata_assistant.agent import print_event
from metadata_assistant.config import AgentConfig, DocumentLimits
from metadata_assistant.document import load_document
from metadata_assistant.domains import DOMAINS_DIR, PACK_FILES, RULES_FILE, load_packs
from metadata_assistant.gates import (
    GateResult,
    ReasonCode,
    check_confidentiality,
    check_document,
    check_request,
)
from metadata_assistant.pipeline import build_registry, run_extraction
from metadata_assistant.policy import EVIDENCE_PAGES, Classification
from metadata_assistant.review import build_review
from metadata_assistant.router import resolve_selection, route
from metadata_assistant.trace import Trace, format_trace, read_trace, sha256_of
from metadata_assistant.validator import report, validate_json, validate_manifest

__all__ = ["build_registry", "main"]


def make_client() -> Any:
    """The real API client. Tests replace this with a fake."""
    import anthropic  # imported here so the rest of the package never needs it

    return anthropic.Anthropic()


def is_interactive() -> bool:
    """Ask questions only when someone is at a terminal; a batch run must never block."""
    return sys.stdin.isatty()


# What each choice means for this run, shown to the user (ADR 0001).
_CHOICE_HELP = {
    Classification.PUBLIC: "published without access restrictions: the text is sent to the "
    "Anthropic API",
    Classification.INTERNAL: "for staff only, not published: the run stops",
    Classification.CONFIDENTIAL: "restricted distribution: the run stops",
    Classification.RESTRICTED: "personal, patient or sample-level data: the run stops",
}
MAX_ATTEMPTS = 3


def ask_classification(
    path: Path, page_count: int, ask: Callable[[str], str] | None = None
) -> str | GateResult:
    """The code could neither prove the document public nor find a marking: let the user
    decide. Returns the chosen level, or a blocking ``GateResult`` if the user cancels or
    gives no valid answer."""
    ask = ask or input
    levels = list(Classification)
    print(
        f"\nThe confidentiality of {path.name} ({page_count} page(s)) could not be established:"
        f"\n  - no evidence of publication on the first {EVIDENCE_PAGES} pages (DOI, arXiv "
        "identifier, open licence or 'available at' public URL)"
        "\n  - no confidentiality markings"
        "\nOnly public documents may be sent to the LLM. How is this document classified?",
        file=sys.stderr,
    )
    for number, level in enumerate(levels, start=1):
        print(f"  {number}. {level}: {_CHOICE_HELP[level]}", file=sys.stderr)
    print(f"  {len(levels) + 1}. cancel", file=sys.stderr)

    names = {str(level): str(level) for level in levels}
    for _ in range(MAX_ATTEMPTS):
        try:
            answer = ask(f"Choose 1-{len(levels) + 1}: ").strip().lower()
        except EOFError:
            break
        if answer.isdigit() and 1 <= int(answer) <= len(levels):
            return str(levels[int(answer) - 1])
        if answer in names:
            return names[answer]
        if answer in {str(len(levels) + 1), "cancel", "q"}:
            return GateResult.fail(
                "confidentiality",
                ReasonCode.MISSING_CLASSIFICATION,
                "cancelled: no classification chosen",
                declared=None,
                declared_via="prompt",
            )
        print(f"Please answer a number from 1 to {len(levels) + 1}.", file=sys.stderr)
    return GateResult.fail(
        "confidentiality",
        ReasonCode.MISSING_CLASSIFICATION,
        "no valid classification chosen",
        declared=None,
        declared_via="prompt",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="metadata-assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Extract metadata from one document")
    extract.add_argument("path", type=Path, help="Path to the document")
    extract.add_argument(
        "--domain",
        help="Domain pack to use (e.g. cancer, railway). Optional; checked by the request gate",
    )
    extract.add_argument(
        "--classification",
        help="Confidentiality of the document: public, internal, confidential or restricted. "
        "Only public documents may be sent to the LLM (ADR 0001). Optional when the document "
        "shows evidence of publication, such as a DOI or an open licence (ADR 0002). If it "
        "can be neither proved public nor found to be marked, you are asked to choose",
    )
    extract.add_argument(
        "--no-input",
        action="store_true",
        help="Never ask questions; block instead. Implied when input is not a terminal",
    )
    extract.add_argument(
        "--out",
        type=Path,
        help="Folder to write manifest.json, evidence.json, review.json and the audit trace "
        "(trace.jsonl) to. The evidence and the trace quote the document, so the folder "
        "inherits its confidentiality",
    )
    extract.add_argument(
        "--trace",
        type=Path,
        metavar="FILE",
        help="Where to write the audit trace (default: trace.jsonl in --out, else a new file "
        "in traces/)",
    )
    validate = commands.add_parser(
        "validate", help="Check a manifest against its domain pack, with no LLM"
    )
    validate.add_argument(
        "path",
        type=Path,
        help="A manifest JSON file, or the JSON printed by 'extract' (its domain is then read "
        "from the file)",
    )
    validate.add_argument("--domain", help="Domain pack to check against (e.g. cancer)")
    evaluate = commands.add_parser(
        "evaluate", help="Run the pipeline over the gold set and score each field (#20)"
    )
    evaluate.add_argument(
        "--only", nargs="+", default=(), metavar="ID", help="Gold documents to run, e.g. cancer-01"
    )
    evaluate.add_argument(
        "--out", type=Path, help="Folder for the results and report (default runs/eval-<time>)"
    )
    evaluate.add_argument(
        "--no-self-review",
        action="store_true",
        help="Run without check_manifest, to measure what the self-review is worth",
    )
    evaluate.add_argument(
        "--rescore",
        type=Path,
        metavar="FOLDER",
        help="Score the saved results of an earlier run again, with no API call",
    )
    show = commands.add_parser("trace", help="Print a saved audit trace, one line per event")
    show.add_argument("path", type=Path, help="A trace file (.jsonl)")
    show.add_argument("--full", action="store_true", help="Do not shorten long values")
    return parser


def validate_file(path: Path, domain: str | None) -> int:
    """``validate``: print the validation report as JSON. Exit 0 when the manifest is
    valid, 1 when it is not, 2 when it cannot be checked (no file, unknown domain)."""
    try:
        text = path.read_text()
    except OSError as e:
        print(f"error: cannot read {path}: {e.strerror}", file=sys.stderr)
        return 2
    packs = load_packs()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    # The output of 'extract' wraps the manifest and names its domain.
    if isinstance(data, dict) and isinstance(data.get("manifest"), dict):
        domain = domain or data.get("domain")
        data = data["manifest"]
    if domain is None:
        print("error: give --domain (the file does not name its domain)", file=sys.stderr)
        return 2
    if domain not in packs:
        known = ", ".join(sorted(packs))
        print(f"error: domain '{domain}' is not supported (supported: {known})", file=sys.stderr)
        return 2

    fields, rules = packs[domain].fields, packs[domain].rules
    violations = (
        validate_json(text, fields, rules)
        if data is None
        else validate_manifest(data, fields, rules)
    )
    print(json.dumps({"domain": domain, **report(violations)}, indent=2, ensure_ascii=False))
    return 0 if not violations else 1


def evaluate_gold(args: argparse.Namespace) -> int:
    """``evaluate``: run the gold set (or score a saved run again) and print the report.
    Exit 0 when every document ran, 1 when some failed, 2 when nothing could run."""
    from metadata_assistant import evaluation

    packs = load_packs()
    if args.rescore is not None:
        folder = args.rescore
        results = evaluation.load_results(folder)
        if not results:
            print(f"error: no results in {folder / 'results'}", file=sys.stderr)
            return 2
    else:
        documents = evaluation.gold_documents(only=args.only)
        if not documents:
            print("error: no gold document matches --only", file=sys.stderr)
            return 2
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("error: ANTHROPIC_API_KEY is not set (see README, Setup)", file=sys.stderr)
            return 2
        try:
            config = AgentConfig.from_env()
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
        folder = args.out or Path("runs") / f"eval-{stamp}"
        self_review = not args.no_self_review
        evaluation.save(
            folder,
            "run.json",
            {
                "started": stamp,
                "model": config.model,
                "effort": config.effort,
                "self_review": self_review,
                "documents": [doc for _, doc in documents],
            },
        )
        client = make_client()
        results = []
        for number, (domain, doc_id) in enumerate(documents, start=1):
            print(f"\n=== {doc_id} ({number} of {len(documents)}) ===", file=sys.stderr)
            result = evaluation.run_document(
                client, domain, doc_id, packs, config, self_review=self_review
            )
            evaluation.save(folder / "results", f"{doc_id}.json", result)
            results.append(result)

    report_ = evaluation.score_results(results, packs)
    evaluation.save(folder, "report.json", report_)
    print(evaluation.format_report(report_))
    print(f"\nsaved to {folder}", file=sys.stderr)
    return 1 if any(r.get("error") for r in results) else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        return validate_file(args.path, args.domain)
    if args.command == "evaluate":
        return evaluate_gold(args)
    if args.command == "trace":
        return show_trace(args.path, args.full)

    trace = open_trace(args)
    code = 1
    try:
        code = extract(args, trace)
    except Exception as e:  # recorded, then raised as before
        trace.event("error", None, message=f"{type(e).__name__}: {e}")
        raise
    finally:
        trace.event(
            "run_end",
            trace.elapsed_ms(),
            outcome={0: "completed", 1: "failed", 2: "blocked"}.get(code, "failed"),
            exit_code=code,
            usage=trace.usage,
        )
        print(f"trace: {trace.path}", file=sys.stderr)
    return code


def open_trace(args: argparse.Namespace) -> Trace:
    """The run's audit trace (#19): ``--trace``, else ``trace.jsonl`` in ``--out``, else a
    new file in ``METADATA_ASSISTANT_TRACE_DIR`` (default ``traces/``)."""
    if args.trace is not None:
        return Trace(args.trace)
    if args.out is not None:
        return Trace(args.out / "trace.jsonl")
    return Trace.in_folder(Path(os.environ.get("METADATA_ASSISTANT_TRACE_DIR", "traces")))


def gate_event(trace: Trace, result: GateResult, ms: float) -> None:
    trace.event(
        "gate",
        ms,
        gate=result.gate,
        passed=result.passed,
        reason=result.reason,
        message=result.message,
        details=result.details,
    )


def taxonomy_event(trace: Trace, packs: dict[str, Any], domain: str) -> None:
    """The taxonomy and manifest template used, with a hash of each file, so the exact
    version behind a manifest can be found again."""
    folder = DOMAINS_DIR / domain
    files = [folder / name for name in (*PACK_FILES, RULES_FILE) if (folder / name).exists()]
    trace.event(
        "taxonomy",
        None,
        domain=domain,
        fields=len(packs[domain].fields),
        source=str(folder.relative_to(DOMAINS_DIR.parent)),  # no local path in the trace
        files={f.name: sha256_of(f) for f in files},
    )


def extract(args: argparse.Namespace, trace: Trace) -> int:
    """``extract``: every step is recorded in ``trace``. Returns the exit code."""
    path: Path = args.path
    trace.event(
        "run_start",
        None,
        command="extract",
        arguments={
            "domain": args.domain,
            "classification": args.classification,
            "no_input": args.no_input,
            "out": args.out,
        },
        document={
            "name": path.name,
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256_of(path) if path.is_file() else None,
        },
        model=os.environ.get("METADATA_ASSISTANT_MODEL") or AgentConfig().model,
        version=__version__,
    )
    for gate in (
        lambda: check_request(path, args.domain),
        lambda: check_document(path, DocumentLimits.from_env()),
    ):
        with trace.timed() as t:
            result = gate()
        gate_event(trace, result, t["ms"])
        if not result.passed:
            print(f"error [{result.reason}]: {result.message}", file=sys.stderr)
            return 2

    with trace.timed() as t:
        document = load_document(path)
        confidentiality = check_confidentiality(args.classification, document)
    if (
        confidentiality.reason is ReasonCode.MISSING_CLASSIFICATION
        and not args.no_input
        and is_interactive()
    ):
        gate_event(trace, confidentiality, t["ms"])  # the first decision, before asking
        choice = ask_classification(path, document.page_count)
        trace.event(
            "user_input",
            None,
            question="classification of the document",
            answer=choice if isinstance(choice, str) else None,
        )
        if isinstance(choice, GateResult):
            confidentiality = choice
        else:
            confidentiality = check_confidentiality(choice, document, declared_via="prompt")
    gate_event(trace, confidentiality, t["ms"])
    if not confidentiality.passed:
        print(f"error [{confidentiality.reason}]: {confidentiality.message}", file=sys.stderr)
        return 2

    # The rules decide clear cases with no LLM call; a document between two domains goes
    # to the agent, in interactive and batch runs alike (#13).
    packs = load_packs()
    with trace.timed() as t:
        routing = route(document, args.domain, packs)
    trace.event(
        "route",
        t["ms"],
        passed=routing.passed,
        domain=routing.details.get("domain"),
        source=routing.details.get("domain_source"),
        reason=routing.reason,
        message=routing.message,
        details=routing.details,
    )
    if not routing.passed and routing.reason is not ReasonCode.AMBIGUOUS_DOMAIN:
        print(f"error [{routing.reason}]: {routing.message}", file=sys.stderr)
        return 2

    if not os.environ.get("ANTHROPIC_API_KEY"):
        message = "ANTHROPIC_API_KEY is not set (see README, Setup)"
        trace.event("error", None, message=message)
        print(f"error: {message}", file=sys.stderr)
        return 2

    if routing.passed:
        taxonomy_event(trace, packs, routing.details["domain"])
        print(
            f"domain: {routing.details['domain']} ({routing.details['domain_source']})",
            file=sys.stderr,
        )
    else:
        print(f"note: {routing.message}; the agent will choose", file=sys.stderr)

    try:
        config = AgentConfig.from_env()
    except ValueError as e:
        trace.event("error", None, message=str(e))
        print(f"error: {e}", file=sys.stderr)
        return 2

    def on_event(event: dict[str, Any]) -> None:
        print_event(event)
        trace.agent_event(event)

    run = run_extraction(
        client=make_client(),
        document=document,
        routing=routing,
        packs=packs,
        allowed_tools=set(confidentiality.details["tools"]),
        config=config,
        on_event=on_event,
    )
    usage = run.usage.as_dict()
    print(f"turns: {run.turns}, tokens: {usage}", file=sys.stderr)
    if run.error is not None:
        trace.event("error", None, message=str(run.error), turns=run.turns)
        print(f"error: {run.error}", file=sys.stderr)
        return 1

    selection, submission = run.selection, run.submission
    if selection is not None:
        routing = resolve_selection(selection, routing)
        if not routing.passed:
            trace.event("error", None, message=routing.message, reason=routing.reason)
            print(f"error [{routing.reason}]: {routing.message}", file=sys.stderr)
            return 2
        taxonomy_event(trace, packs, routing.details["domain"])
        print(
            f"domain: {routing.details['domain']} (chosen by the agent: {selection.reason})",
            file=sys.stderr,
        )
    if not submission.submitted:
        message = "the agent finished without submitting a manifest"
        trace.event("error", None, message=message)
        print(f"error: {message}", file=sys.stderr)
        return 1

    # Computed in code from the evidence and validation facts (#18).
    review = build_review(
        packs[submission.domain].fields,
        submission.evidence,
        submission.violations,
        routing.details["domain_source"],
    )
    trace.event("validation", None, problems=[v.as_dict() for v in submission.violations])
    trace.event(
        "review",
        None,
        status=review["status"],
        reasons=review["reasons"],
        fields_to_review=review["fields_to_review"],
        confidence={name: f["confidence"] for name, f in review["fields"].items()},
        proposed_terms=review["proposed_terms"],
    )
    output = {
        "document": path.name,
        "run_id": trace.run_id,
        "domain": submission.domain,
        "domain_source": routing.details["domain_source"],
        "status": review["status"],
        "manifest": submission.manifest,
        "evidence": submission.evidence,
        # Checked by code inside submit_manifest (#15, #16): what is left at submission.
        # A field with a problem fails; the rest of the manifest stands.
        "validation": report(submission.violations),
        "failed_fields": submission.failed_fields,
        "review": review,
        # How the agent worked: its self-reviews, what it read, what it cost.
        "drafts_checked": submission.drafts,
        "coverage": {"page_count": document.page_count, **run.read_log.as_dict()},
        "model": config.model,
        "turns": run.turns,
        "usage": usage,
    }
    written = ["stdout"]
    if args.out is not None:
        write_outputs(args.out, output)
        written += [str(args.out / name) for name in OUTPUT_FILES]
        print(f"wrote manifest.json, evidence.json and review.json to {args.out}", file=sys.stderr)
    trace.event("output", None, written=written, manifest=submission.manifest)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def show_trace(path: Path, full: bool) -> int:
    """``trace``: print a saved trace, one line per event."""
    if not path.is_file():
        print(f"error: no trace at {path}", file=sys.stderr)
        return 2
    print(format_trace(read_trace(path), limit=100_000 if full else 160))
    return 0


OUTPUT_FILES = ("manifest.json", "evidence.json", "review.json")


def write_outputs(folder: Path, output: dict[str, Any]) -> None:
    """The three outputs of requirement §5, one file each (#18)."""
    about = {k: output[k] for k in ("document", "run_id", "domain", "domain_source")}
    files = {
        "manifest.json": output["manifest"],
        "evidence.json": {**about, "evidence": output["evidence"]},
        "review.json": {
            **about,
            **output["review"],
            "validation": output["validation"],
            "model": output["model"],
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
