"""Railway domain rules (#16), v0 DRAFT: not yet signed off by the domain owner.

Each rule takes the manifest and yields ``(field, message)`` for each problem. It sees
only values that passed the field checks; a wrong value arrives as None. The messages go
back to the agent, so each one says what is inconsistent, not what to change it to.
"""


def investigation_report_method(m):
    """An accident investigation report is an incident investigation."""
    method = m.get("research_method")
    is_report = m.get("document_type") == "accident investigation report"
    if is_report and method not in (None, "incident investigation"):
        yield (
            "research_method",
            f"is {method!r} but the document is an accident investigation report",
        )


def investigation_has_an_event(m):
    """An incident investigation is about a specific event."""
    if m.get("research_method") == "incident investigation" and m.get("event_type") is None:
        yield ("event_type", "is null but research_method is 'incident investigation'")


def standards_listed_once(m):
    """The same standard written twice ("EN 50126" and "EN50126") is one standard."""
    seen = {}
    for standard in m.get("standards_referenced") or []:
        key = "".join(standard.split()).casefold()
        if key in seen:
            yield (
                "standards_referenced",
                f"{standard!r} and {seen[key]!r} are the same standard",
            )
        seen.setdefault(key, standard)


def authors_without_full_stops(m):
    """Author names are written without full stops: "Iain D C Tullis", not "Iain D. C. Tullis"."""
    for name in m.get("authors") or []:
        if "." in name:
            yield ("authors", f"{name!r} has full stops; write initials separated by spaces")


RULES = [
    authors_without_full_stops,
    investigation_report_method,
    investigation_has_an_event,
    standards_listed_once,
]
