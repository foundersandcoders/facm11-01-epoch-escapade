"""One extraction run, from a routed document to an accepted manifest.

The CLI runs the gates and the router, then calls ``run_extraction``. The evaluation
harness (#20) calls it the same way, with no command line in between. Nothing here creates
an API client or prints a result: the client is passed in, and the caller reads the
``ExtractionRun``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from metadata_assistant.agent import (
    AgentError,
    AgentResult,
    EventHandler,
    Usage,
    print_event,
    run_agent,
)
from metadata_assistant.config import AgentConfig
from metadata_assistant.document import Document
from metadata_assistant.domains import DomainPack
from metadata_assistant.extraction import (
    Submission,
    build_system_prompt,
    make_check_manifest_tool,
    make_submit_manifest_tool,
)
from metadata_assistant.gates import GateResult
from metadata_assistant.router import DomainSelection, make_select_domain_tool
from metadata_assistant.tools import ReadLog, ToolRegistry, make_document_tools


def build_registry(
    document: Document, allowed: frozenset[str] | set[str], log: ReadLog | None = None
) -> ToolRegistry:
    """The tools the agent may use: the document tools that the confidentiality policy
    enables for this run. They read this one document only; no file paths, no shell and
    no file writing."""
    registry = ToolRegistry()
    for tool in make_document_tools(document, log=log):
        if tool.name in allowed:
            registry.register(tool)
    return registry


@dataclass
class ExtractionRun:
    """What one run produced. ``agent`` is ``None`` when the loop failed; ``error`` then
    says why."""

    submission: Submission
    read_log: ReadLog
    selection: DomainSelection | None = None  # set when the agent chose the domain
    agent: AgentResult | None = None
    error: AgentError | None = None
    usage: Usage = field(default_factory=Usage)
    turns: int = 0


def run_extraction(
    client: object,
    document: Document,
    routing: GateResult,
    packs: Mapping[str, DomainPack],
    allowed_tools: frozenset[str] | set[str],
    config: AgentConfig | None = None,
    on_event: EventHandler = print_event,
    self_review: bool = True,
) -> ExtractionRun:
    """Run the agent on ``document``.

    ``routing`` is the router's decision: passed with a domain, or failed with
    ``AMBIGUOUS_DOMAIN`` and candidates, in which case the agent chooses with
    ``select_domain``. An ``AgentError`` is caught and returned in ``ExtractionRun.error``,
    with the turns and tokens used so far. ``self_review=False`` runs without
    ``check_manifest``, to measure what the self-review is worth (#20).
    """
    log = ReadLog()
    registry = build_registry(document, allowed_tools, log)
    submission = Submission()
    selection = None
    if routing.passed:
        pack: DomainPack | None = packs[routing.details["domain"]]

        def resolve_pack() -> DomainPack:
            return pack
    else:
        pack = None
        selection = DomainSelection(candidates=tuple(routing.details["candidates"]))
        registry.register(make_select_domain_tool(selection, packs))

        def resolve_pack() -> DomainPack:
            # Fails until the agent has chosen a domain (DomainSelection.require).
            return packs[selection.require()]

    if self_review:
        registry.register(make_check_manifest_tool(document, submission, resolve_pack, log, pack))
    registry.register(
        make_submit_manifest_tool(document, submission, resolve_pack, pack, self_review=self_review)
    )

    run = ExtractionRun(submission=submission, read_log=log, selection=selection)
    try:
        run.agent = run_agent(
            client=client,
            prompt=(
                f"Extract the metadata of the document {document.path.name} "
                f"({document.page_count} page(s))."
            ),
            registry=registry,
            config=config,
            system=build_system_prompt(pack, self_review),
            on_event=on_event,
        )
        run.usage, run.turns = run.agent.usage, run.agent.turns
    except AgentError as e:
        run.error, run.usage, run.turns = e, e.usage, e.turns
    return run
