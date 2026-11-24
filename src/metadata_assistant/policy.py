"""Confidentiality policy from ADR 0001 (docs/adr/0001-data-policy.md), as data.

The confidentiality gate (#12, ``gates.check_confidentiality``) enforces this table. Changing
what a level allows means changing the ADR first, then this file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

# The agent's tools (tools.make_document_tools). A test checks the names match.
DOCUMENT_TOOLS = frozenset({"read_pages", "search_document"})


class Classification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


@dataclass(frozen=True)
class LevelPolicy:
    allowed: bool  # may the run go ahead at all?
    llm_sees: str  # what of the document is sent to the LLM
    tools: frozenset[str]  # tools the agent may use


# ADR 0001, section 3. Anything not in this table (including no declaration) is blocked.
POLICY: dict[Classification, LevelPolicy] = {
    Classification.PUBLIC: LevelPolicy(True, "full text", DOCUMENT_TOOLS),
    Classification.INTERNAL: LevelPolicy(False, "nothing", frozenset()),
    Classification.CONFIDENTIAL: LevelPolicy(False, "nothing", frozenset()),
    Classification.RESTRICTED: LevelPolicy(False, "nothing", frozenset()),
}


@dataclass(frozen=True)
class Marking:
    """A confidentiality marking found in the text, and the level it implies."""

    page: int
    text: str
    implies: Classification


# Markings are matched as phrases, never the bare word "confidential": public papers say
# things like "outcome data were kept confidential", which is not a marking.
_SPACE = r"[\s-]+"
_LINE_MARKINGS: list[tuple[str, Classification]] = [
    # A line holding nothing but the marking, in capitals, as in a header or footer.
    # Case-sensitive, so a table cell reading "Restricted" or "Confidential" does not count.
    (r"(STRICTLY\s+)?CONFIDENTIAL", Classification.CONFIDENTIAL),
    (r"INTERNAL(\s+USE)?\s+ONLY", Classification.INTERNAL),
    (r"RESTRICTED", Classification.RESTRICTED),
]
_PHRASE_MARKINGS: list[tuple[str, Classification]] = [
    (r"strictly\s+confidential", Classification.CONFIDENTIAL),
    (r"(company|private|proprietary)\s+(and\s+)?confidential", Classification.CONFIDENTIAL),
    (rf"commercial{_SPACE}in{_SPACE}confidence", Classification.CONFIDENTIAL),
    (r"not\s+for\s+(public\s+)?(distribution|release|circulation)", Classification.CONFIDENTIAL),
    (r"do\s+not\s+(distribute|forward|circulate)", Classification.CONFIDENTIAL),
    (r"internal\s+use\s+only|for\s+internal\s+use", Classification.INTERNAL),
    (rf"official{_SPACE}sensitive", Classification.RESTRICTED),
    (r"patient[\s-]+identifiable", Classification.RESTRICTED),
]

_LINE_RE = [
    (re.compile(rf"^[ \t*#_-]*{p}[ \t*#_:.!-]*$", re.M), level) for p, level in _LINE_MARKINGS
]
_PHRASE_RE = [(re.compile(rf"\b({p})\b", re.I), level) for p, level in _PHRASE_MARKINGS]


def find_markings(pages: tuple[str, ...] | list[str]) -> list[Marking]:
    """Every confidentiality marking in the document, with its page number (1-based)."""
    found: list[Marking] = []
    for number, text in enumerate(pages, start=1):
        seen: set[tuple[int, int]] = set()
        for pattern, level in _LINE_RE + _PHRASE_RE:
            for m in pattern.finditer(text):
                if any(s <= m.start() < e for s, e in seen):
                    continue  # already reported as part of a longer marking
                seen.add((m.start(), m.end()))
                found.append(Marking(number, " ".join(m.group(0).split()), level))
    return found
