"""Domain router (#13): which domain pack a run uses.

A declared ``--domain`` always wins. Otherwise each pack's keywords are counted on the
first pages of the document:

* no domain reaches ``MIN_HITS``: the run is blocked as out of domain, before any LLM call;
* one domain is clearly ahead: the rules route the run;
* two or more are close: the agent chooses among them with the ``select_domain`` tool, and
  the code checks its choice. Clear cases are something code can prove; a document between
  two domains is a judgement call. No default domain is loaded: until it chooses, the agent
  sees only each candidate's name and description.

Every decision records ``domain_source`` (``declared``, ``rules`` or ``llm``) and the scores,
for the audit trace (#19) and the review status (#18).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from metadata_assistant.document import Document
from metadata_assistant.domains import DomainPack
from metadata_assistant.fields import render_field_instructions
from metadata_assistant.gates import GateResult, ReasonCode
from metadata_assistant.tools import Tool

# Calibrated on the gold set (first 5 pages): the lowest score for a document's own domain
# is 10 (railway-10), the highest for the other domain is 4 (cancer-09), and the smallest
# ratio between them is 7.
ROUTING_PAGES = 5
MIN_HITS = 5
MIN_RATIO = 3.0

NONE = "none"  # the agent's answer when the document belongs to no candidate domain
GATE = "domain"


def keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Whole words, any case; the words of a phrase may be split by any whitespace."""
    words = r"\s+".join(re.escape(word) for word in keyword.split())
    return re.compile(rf"(?<!\w){words}(?!\w)", re.I)


def keyword_scores(pages: Sequence[str], packs: Mapping[str, DomainPack]) -> dict[str, int]:
    """Keyword hits per domain, counted over ``pages``."""
    scores = {}
    for name, pack in packs.items():
        patterns = [keyword_pattern(k) for k in pack.keywords]
        scores[name] = sum(len(p.findall(text)) for text in pages for p in patterns)
    return scores


def route(document: Document, declared: str | None, packs: Mapping[str, DomainPack]) -> GateResult:
    """Choose the domain by the rules, or say why they cannot.

    Passes with ``details["domain"]`` set. Fails with ``OUT_OF_DOMAIN`` when nothing
    matches, or ``AMBIGUOUS_DOMAIN`` with ``details["candidates"]`` for the agent to choose
    from. The scores are recorded even when the domain was declared.
    """
    scores = keyword_scores(document.pages[:ROUTING_PAGES], packs)
    facts = {"declared": declared, "scores": scores, "pages_scored": ROUTING_PAGES}

    if declared is not None:
        if declared not in packs:
            known = ", ".join(sorted(packs)) or "none found"
            return GateResult.fail(
                GATE,
                ReasonCode.UNSUPPORTED_DOMAIN,
                f"domain '{declared}' is not supported (supported: {known})",
                **facts,
            )
        return GateResult.ok(GATE, domain=declared, domain_source="declared", **facts)

    candidates = sorted((n for n, s in scores.items() if s >= MIN_HITS), key=lambda n: -scores[n])
    facts["candidates"] = candidates
    if not candidates:
        shown = ", ".join(f"{n} {s}" for n, s in sorted(scores.items())) or "no packs"
        return GateResult.fail(
            GATE,
            ReasonCode.OUT_OF_DOMAIN,
            f"the document matches no supported domain (keyword hits on the first "
            f"{ROUTING_PAGES} pages: {shown}; {MIN_HITS} needed)",
            **facts,
        )

    top = candidates[0]
    if len(candidates) == 1 or scores[top] >= MIN_RATIO * scores[candidates[1]]:
        return GateResult.ok(GATE, domain=top, domain_source="rules", **facts)

    shown = ", ".join(f"{n} {scores[n]}" for n in candidates)
    return GateResult.fail(
        GATE,
        ReasonCode.AMBIGUOUS_DOMAIN,
        f"the document matches more than one domain (keyword hits: {shown})",
        **facts,
    )


# ---- the agent chooses when the rules cannot --------------------------------------------


@dataclass
class DomainSelection:
    """The agent's choice of domain, filled in by the ``select_domain`` tool."""

    candidates: tuple[str, ...]
    chosen: str | None = None  # a candidate's name, or NONE
    reason: str | None = None
    attempts: list[str] = field(default_factory=list)  # every name asked for, for the trace

    def require(self) -> str:
        """The chosen domain. Tools that need a domain (``submit_manifest``, #14) call this
        first, so they cannot run before a domain is chosen."""
        if self.chosen is None:
            raise ValueError("no domain chosen yet: call select_domain first")
        if self.chosen == NONE:
            raise ValueError("the document belongs to no supported domain; stop here")
        return self.chosen


def make_select_domain_tool(selection: DomainSelection, packs: Mapping[str, DomainPack]) -> Tool:
    """``select_domain``: the agent picks one candidate, or ``none``, exactly once."""
    choices = list(selection.candidates) + [NONE]
    listed = "\n".join(f"- {n}: {packs[n].description}" for n in selection.candidates)

    def select_domain(name: str, reason: str) -> str:
        selection.attempts.append(name)
        if selection.chosen is not None:
            raise ValueError(f"select_domain was already called (chose '{selection.chosen}')")
        if name not in choices:
            raise ValueError(f"'{name}' is not one of: {', '.join(choices)}")
        if not reason.strip():
            raise ValueError("give a reason for the choice")
        selection.chosen, selection.reason = name, " ".join(reason.split())
        if name == NONE:
            return "No domain chosen: the run stops here. Reply with one sentence saying why."
        fields = render_field_instructions(list(packs[name].fields))
        return f"Domain '{name}' chosen. The fields to extract:\n\n{fields}"

    return Tool(
        name="select_domain",
        description=(
            "Choose the domain of this document. The keyword rules could not decide between "
            "these candidates:\n"
            f"{listed}\n"
            "Read enough of the document to decide, then call this tool once, before anything "
            "else. The choice is final. Its result lists the fields to extract. If the "
            f"document belongs to none of them, choose '{NONE}'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": choices},
                "reason": {
                    "type": "string",
                    "description": "One sentence on what in the document decided it.",
                },
            },
            "required": ["name", "reason"],
        },
        func=select_domain,
    )


def resolve_selection(selection: DomainSelection, routing: GateResult) -> GateResult:
    """Turn the agent's choice into the final routing decision."""
    facts = {
        **routing.details,
        "domain_source": "llm",
        "agent_choice": selection.chosen,
        "agent_reason": selection.reason,
        "agent_attempts": list(selection.attempts),
    }
    listed = ", ".join(selection.candidates)
    if selection.chosen is None:
        return GateResult.fail(
            GATE,
            ReasonCode.AMBIGUOUS_DOMAIN,
            f"the agent did not choose a domain (candidates: {listed})",
            **facts,
        )
    if selection.chosen == NONE:
        return GateResult.fail(
            GATE,
            ReasonCode.OUT_OF_DOMAIN,
            f"the agent found the document belongs to none of: {listed} ({selection.reason})",
            **facts,
        )
    return GateResult.ok(GATE, domain=selection.chosen, **facts)
