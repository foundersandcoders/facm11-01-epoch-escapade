"""Command-line entry point: ``metadata-assistant extract <file>`` and
``metadata-assistant validate <manifest.json>``.

This is the only place that creates the real API client.
"""

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from metadata_assistant.agent import AgentError, run_agent
from metadata_assistant.config import AgentConfig, DocumentLimits
from metadata_assistant.document import Document, load_document
from metadata_assistant.domains import load_packs
from metadata_assistant.extraction import (
    Submission,
    build_system_prompt,
    make_submit_manifest_tool,
)
from metadata_assistant.gates import (
    GateResult,
    ReasonCode,
    check_confidentiality,
    check_document,
    check_request,
)
from metadata_assistant.policy import EVIDENCE_PAGES, Classification
from metadata_assistant.router import (
    DomainSelection,
    make_select_domain_tool,
    resolve_selection,
    route,
)
from metadata_assistant.tools import ToolRegistry, make_document_tools
from metadata_assistant.validator import report, validate_json, validate_manifest


def build_registry(document: Document, allowed: frozenset[str] | set[str]) -> ToolRegistry:
    """The tools the agent may use: the document tools that the confidentiality policy
    enables for this run. They read this one document only; no file paths, no shell and
    no file writing."""
    registry = ToolRegistry()
    for tool in make_document_tools(document):
        if tool.name in allowed:
            registry.register(tool)
    return registry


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

    fields = packs[domain].fields
    violations = validate_json(text, fields) if data is None else validate_manifest(data, fields)
    print(json.dumps({"domain": domain, **report(violations)}, indent=2, ensure_ascii=False))
    return 0 if not violations else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        return validate_file(args.path, args.domain)

    path: Path = args.path
    for gate in (
        lambda: check_request(path, args.domain),
        lambda: check_document(path, DocumentLimits.from_env()),
    ):
        result = gate()
        if not result.passed:
            print(f"error [{result.reason}]: {result.message}", file=sys.stderr)
            return 2

    document = load_document(path)
    confidentiality = check_confidentiality(args.classification, document)
    if (
        confidentiality.reason is ReasonCode.MISSING_CLASSIFICATION
        and not args.no_input
        and is_interactive()
    ):
        choice = ask_classification(path, document.page_count)
        if isinstance(choice, GateResult):
            confidentiality = choice
        else:
            confidentiality = check_confidentiality(choice, document, declared_via="prompt")
    if not confidentiality.passed:
        print(f"error [{confidentiality.reason}]: {confidentiality.message}", file=sys.stderr)
        return 2

    # The rules decide clear cases with no LLM call; a document between two domains goes
    # to the agent, in interactive and batch runs alike (#13).
    packs = load_packs()
    routing = route(document, args.domain, packs)
    if not routing.passed and routing.reason is not ReasonCode.AMBIGUOUS_DOMAIN:
        print(f"error [{routing.reason}]: {routing.message}", file=sys.stderr)
        return 2

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("error: ANTHROPIC_API_KEY is not set (see README, Setup)", file=sys.stderr)
        return 2

    registry = build_registry(document, set(confidentiality.details["tools"]))
    submission = Submission()
    selection = None
    if routing.passed:
        pack = packs[routing.details["domain"]]
        print(f"domain: {pack.name} ({routing.details['domain_source']})", file=sys.stderr)
        registry.register(make_submit_manifest_tool(document, submission, lambda: pack, pack))
    else:
        pack = None
        selection = DomainSelection(candidates=tuple(routing.details["candidates"]))
        registry.register(make_select_domain_tool(selection, packs))
        # Fails until the agent has chosen a domain (DomainSelection.require).
        registry.register(
            make_submit_manifest_tool(document, submission, lambda: packs[selection.require()])
        )
        print(f"note: {routing.message}; the agent will choose", file=sys.stderr)

    try:
        run_agent(
            client=make_client(),
            prompt=(
                f"Extract the metadata of the document {path.name} ({document.page_count} page(s))."
            ),
            registry=registry,
            config=AgentConfig.from_env(),
            system=build_system_prompt(pack),
        )
    except AgentError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if selection is not None:
        routing = resolve_selection(selection, routing)
        if not routing.passed:
            print(f"error [{routing.reason}]: {routing.message}", file=sys.stderr)
            return 2
        print(
            f"domain: {routing.details['domain']} (chosen by the agent: {selection.reason})",
            file=sys.stderr,
        )
    if not submission.submitted:
        print("error: the agent finished without submitting a manifest", file=sys.stderr)
        return 1

    output = {
        "document": path.name,
        "domain": submission.domain,
        "domain_source": routing.details["domain_source"],
        "manifest": submission.manifest,
        "evidence": submission.evidence,
        # Checked by code against the domain pack (#15). An invalid manifest is still
        # printed: fixing it is the repair loop's job (#17), or a reviewer's.
        "validation": report(
            validate_manifest(submission.manifest, packs[submission.domain].fields)
        ),
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
