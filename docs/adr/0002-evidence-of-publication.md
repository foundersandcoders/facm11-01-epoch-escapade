# 0002 · Evidence of publication may stand in for a declaration; otherwise ask

- **Status:** Accepted (approved 2026-11-25)
- **Date:** 2026-11-25
- **Issue:** #27 (B7) · Requirement §2
- **Amends:** [ADR 0001](0001-data-policy.md), section 3 ("unknown / missing → block")
- **Enforced by:** the confidentiality gate, #12 (B3)

## Context

ADR 0001 requires the user to declare a classification with every request and blocks the run
when there is none. The reason is sound: scanning the text for markings can show that a
document is confidential, but the absence of markings never shows that it is public. An
unpublished draft usually carries no marking at all.

For published documents, though, the declaration adds friction without adding much safety,
because most published documents say so in the text. Every document in the gold set (#7)
carries at least one statement of publication on its first pages: a DOI, an arXiv identifier,
an open licence, or a notice that it is available at a public URL. The RAIB reports
(railway-08 to -10), for example, state "You may reuse this document/publication … free of
charge" and "This document/publication is also available at www.gov.uk/raib".

## Decision

When the user declares no classification, the confidentiality gate treats the document as
`public` **only if** both of these hold:

1. **Evidence of publication** is found on the first 3 pages, where publication notices sit
   (title page, its reverse, or the first page of an article).
2. **No confidentiality marking** is found on any page. Markings always win, as in ADR 0001.

If a marking is found, the run is blocked: the code has shown the document is not public.

### When the code can prove neither

If there is no declaration, no evidence of publication and no marking, the code cannot tell
whether the document is public or not. Then:

- **Interactive run** (a person at a terminal): the user is asked to choose a level, with what
  each choice means for the run (only `public` lets it go ahead), or to cancel. The answer is
  treated as a declaration and goes through the same policy, so choosing `internal`,
  `confidential` or `restricted` stops the run. Cancelling, giving no valid answer after 3
  tries, or closing the input blocks it.
- **Batch run** (input is not a terminal, or `--no-input` is given): nobody is asked. The run
  is blocked with `missing_classification`, and the message says what was looked for. A batch
  run must never wait for an answer (#17).

### What counts as evidence

| Evidence | Example | Counts on its own? |
| --- | --- | --- |
| DOI | `10.1016/j.ejtl.2025.100161` | Yes |
| arXiv identifier | `arXiv:2308.02572v5` | Yes |
| Open licence | Creative Commons / CC BY, Open Government Licence, "You may reuse this … free of charge" | Yes |
| "Available at" a public URL | "also available at www.gov.uk/raib" | Yes, unless the host is private (intranet, SharePoint, `.local`, …) |
| Crown copyright, or © alone | "© Crown copyright 2026" | **No**: internal documents carry it too |

A declaration, when given, is always used, even if evidence is also present. A document
declared `confidential` is blocked whatever its text says.

Every decision records where the classification came from (`declared` or `evidence of
publication`), how a declaration was given (`--classification` or `prompt`) and, when
inferred, each piece of evidence with its page number, in the gate's audit details (#19).

## Consequences

- Published papers and reports run without `--classification`. For grey literature with no
  publication notice, an interactive user answers one question; a batch run still needs the
  flag.
- The answer to the question is the user's declaration, with the same weight as the flag.
  Showing what each choice means is meant to keep it a decision rather than a reflex.
- A draft that already prints its future DOI, or cites another paper's DOI on its first
  pages, would be treated as public if it carries no marking. This is the main residual risk.
  It is accepted for a PoC that handles public documents only. The user's declaration stays
  available, and is the right control for anything not clearly published.
- The evidence patterns are literal text patterns. Adding a new kind of evidence (an ISBN, a
  publisher's URL) widens what passes, so each addition should be weighed against that risk
  and recorded here.
