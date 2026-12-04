"""Cancer research domain rules (#16), v0 DRAFT: not yet signed off by the domain owner.

Each rule takes the manifest and yields ``(field, message)`` for each problem. It sees
only values that passed the field checks; a wrong value arrives as None. The messages go
back to the agent, so each one says what is inconsistent, not what to change it to.
"""

import re

REVIEW_DESIGNS = {"systematic review or meta-analysis", "narrative review"}
REGISTRY_FORMATS = {
    "NCT": re.compile(r"NCT\d{8}"),
    "ISRCTN": re.compile(r"ISRCTN\d{8}"),
}


def review_is_a_review(m):
    """A review design is a review document, with no participants of its own."""
    if m.get("study_design") in REVIEW_DESIGNS:
        if m.get("document_type") not in (None, "review"):
            yield (
                "document_type",
                f"is {m['document_type']!r} but study_design is {m['study_design']!r}",
            )
        if m.get("sample_size") is not None:
            yield ("sample_size", f"must be null for a {m['study_design']}")


def sample_size_needs_people(m):
    """sample_size counts human participants."""
    organisms = m.get("organisms")
    if m.get("sample_size") is not None and organisms and "Homo sapiens" not in organisms:
        yield ("sample_size", "counts human participants, but organisms has no Homo sapiens")


def no_url_for_unavailable_data(m):
    if m.get("data_availability") == "not available" and m.get("data_url") is not None:
        yield ("data_url", "is given but data_availability is 'not available'")


def trial_id_format(m):
    """Known registries have fixed formats: NCT and ISRCTN are followed by 8 digits."""
    value = m.get("clinical_trial_id")
    if not value:
        return
    for prefix, pattern in REGISTRY_FORMATS.items():
        if value.upper().startswith(prefix) and not pattern.fullmatch(value):
            yield ("clinical_trial_id", f"{value!r} is not {prefix} followed by 8 digits")


def authors_without_full_stops(m):
    """Author names are written without full stops: "Iain D C Tullis", not "Iain D. C. Tullis"."""
    for name in m.get("authors") or []:
        if "." in name:
            yield ("authors", f"{name!r} has full stops; write initials separated by spaces")


RULES = [
    authors_without_full_stops,
    review_is_a_review,
    sample_size_needs_people,
    no_url_for_unavailable_data,
    trial_id_format,
]
