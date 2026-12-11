# Metadata Assistant

A proof-of-concept agent that extracts metadata from scientific and technical documents and
returns a validated JSON manifest, the evidence behind each field, and a review status.

Two domains are supported initially: **cancer research** and the **railway industry**.

The design rule is simple: the LLM interprets and extracts; Python checks. File validation,
schema validation, mandatory fields and allowed values are all deterministic code that can be
tested without an API key. The full requirements are in
[issue #2](https://github.com/foundersandcoders/facm11-01-epoch-escapade/issues/2).

## Status

Week 1 of a 4-week proof of concept. The repository is scaffolded; the pipeline stages are
tracked as sub-issues of #2 and grouped into one milestone per week.

## Setup

Requires Python 3.11 or newer.

```bash
git clone git@github.com:foundersandcoders/facm11-01-epoch-escapade.git
cd facm11-01-epoch-escapade
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

To call the LLM you also need an API key. Copy `.env.example` to `.env`, add your key, and
export it in your shell:

```bash
export ANTHROPIC_API_KEY=...
```

Never commit `.env`. Tests do not need a key.

## Run

```bash
metadata-assistant extract path/to/document.pdf [--classification public] [--domain cancer|railway] [--no-input] [--out folder]
```

Three gates run first: request, document and confidentiality. A file that fails any of them
is rejected with a reason code and exit status 2, before any API call. Only `public` documents
may be sent to the LLM ([ADR 0001](docs/adr/0001-data-policy.md)). `--classification` can be
left out when the first 3 pages show evidence of publication: a DOI, an arXiv identifier, an
open licence or an "available at" public URL
([ADR 0002](docs/adr/0002-evidence-of-publication.md)). When the code can prove the
document neither public nor marked, it asks you to choose a classification; with `--no-input`,
or when input is not a terminal, it blocks instead. A document that carries a confidentiality
marking (such as a `CONFIDENTIAL` header or "Internal use only") is always blocked. The policy table, markings and evidence patterns are in
`src/metadata_assistant/policy.py`.

The domain router then chooses the domain pack. `--domain` always wins. Otherwise keywords
from each pack's `domain.yaml` are counted on the first 5 pages. A document that matches no
domain is blocked with `out_of_domain`, before any API call. When one domain is clearly
ahead, the rules choose it. When two are close, the agent chooses between them with a
`select_domain` tool, in interactive and batch runs alike. The run prints where the domain
came from: `declared`, `rules` or the agent's choice and reason.

The agent then reads the document through two tools, `read_pages` and `search_document`.
Its system prompt holds every field of the domain from `fields.yaml`: its question, the
evidence to look for, the labelling conventions for hard cases and the allowed values. For
each field it gives a value, a quote copied from the document, the page number and a
`basis`: `stated` when the value is written in the quote (a title, a number, a DOI),
`inferred` when it is a judgement from the quote (a study design). A field the document
does not establish is null.

**The agent reviews its own work before it submits.** `check_manifest` takes a draft and
reports, without ending the run, everything code can check:

- each quote is on its cited page, allowing for PDF text extraction (whitespace, case,
  ligatures, hyphenation at line ends, accents pypdf puts before their letter);
- each `stated` value is written in its quote: each item of a list, and numbers with or
  without digit grouping ("202 562" for 202562);
- the values are allowed, and consistent with the domain's rules (`domains/<name>/rules.py`);
- which fields are empty, which values are judgements, and which pages the agent has read
  in full, seen only in search results, or never seen.

The agent decides what to do with the report: fix a value, read or search where an empty
field could be, check again, or submit. Each turn it sees how many turns it has left.

`submit_manifest` ends the run. It runs the same checks and accepts the manifest as it is:
code never sends the work back, since deciding when it is finished is the agent's call,
made with `check_manifest`. A problem left at submission fails its field, not the
manifest: the field is listed in `failed_fields` and the run is marked `needs_review`. A
required field the document does not establish stays null, and the agent never asks you
about it: the run is marked `needs_review`, for a reviewer. Email addresses in quotes are replaced
with `[email]` before they are stored.

When a field's value is `other`, the agent may propose the missing term with
`proposed_term` (`{term, quote, page}`). Code checks that the term is new and its quote is
on its page. Proposed terms are listed in the review for the domain owner and never added
to `fields.yaml` automatically.

**The review status is computed in code, never by the model** (`review.py`). Each field
gets a confidence:

| Confidence | When | Needs review |
| --- | --- | --- |
| `high` | stated, quote on its page, value written in the quote, no failed check | no |
| `medium` | inferred, quote on its page, no failed check | yes: code cannot check a judgement |
| `low` | a check failed (value, domain rule, quote, stated value) | yes |
| `none` | empty | only if the field is required |

The overall `status` is `rejected` when more than half of the required fields are empty
or `low` (the extraction failed: run it again or label by hand), `auto_accept` when no
field needs review and the domain was not chosen by the LLM, and `needs_review`
otherwise, with the reasons and the fields to check.

The result is printed to stdout as JSON, so it can be piped or saved with `> result.json`:
the document, the domain and where it came from, the `status`, the manifest, the evidence
(quote, page, basis, and whether the quote was found and the value is in it), validation,
`failed_fields`, the review, how many drafts the agent checked, its coverage of the document, the model, the turns and the tokens used. With
`--out folder`, the three outputs are also written as `manifest.json`, `evidence.json` and
`review.json`, with the audit trace as `trace.jsonl`; the evidence quotes the document,
so the folder inherits its confidentiality. The turn-by-turn log goes to stderr. A run where the agent never submits
a manifest exits with status 1.

The `validation` block comes from the validator, which checks the manifest against the
domain pack with no LLM: required fields, allowed values, types, formats (URL, DOI, date),
lengths, list sizes and the domain's rules. Each problem is reported as `{field, rule, message}`; the block
shows what is left at submission. The same check runs on its own, for a manifest file or
a saved `extract` result:

```bash
metadata-assistant validate result.json            # domain read from the file
metadata-assistant validate manifest.json --domain cancer
```

It prints `{domain, valid, errors}` and exits with 0 when the manifest is valid, 1 when it
is not, and 2 when it cannot be checked.

### Audit trace

Every `extract` run, blocked or not, writes an audit trace: one JSON line per event, written
as it happens, so a run that crashes still leaves its trace. Each event has the same keys,
`run_id`, `seq`, `time`, `step`, `duration_ms` and `data`, and the steps cover requirement
§6: the document and settings, each gate's decision (with the declared classification and
any markings, as ADR 0001 asks), anything the user was asked, the domain chosen and the
taxonomy files used (with their SHA-256), every model call (tokens, duration, the model
that answered), what the agent said, every tool call with its arguments and result,
validation, the review status, the files written, any error, and the outcome. The run ID
is also in the printed result and the `--out` files.

The trace goes to `--trace FILE`, else `trace.jsonl` in the `--out` folder, else a new file
in `traces/` (`METADATA_ASSISTANT_TRACE_DIR`). It quotes the document, so it inherits the
document's confidentiality; `traces/` is gitignored. A blocked document never reaches the
LLM, so its trace holds only the gate decisions. To read one:

```bash
metadata-assistant trace traces/20261204-172243-b96b6354b093.trace.jsonl
metadata-assistant trace out/trace.jsonl --full    # without shortening long values
```

Each request caches the conversation so far (prompt caching), so pages already read are
not paid in full again on later turns. With Claude Opus 5.5 and the other models that
support it, a request the model declines is retried on another model by the API
(server-side refusal fallback).

### Evaluate on the gold set

```bash
metadata-assistant evaluate                          # all 20 gold documents
metadata-assistant evaluate --only cancer-01 railway-08
metadata-assistant evaluate --no-self-review         # the same run without check_manifest
metadata-assistant evaluate --rescore runs/eval-<time>  # score saved results again, no API
```

Each gold document runs through the whole pipeline: gates, router, agent and review. The
results are saved in `runs/eval-<time>/results/`, with `run.json` (model, effort,
self-review) and `report.json`, so runs can be compared. Each document also gets its audit
trace, `traces/<id>.trace.jsonl`, to see how the agent reached a wrong value
(`metadata-assistant trace runs/eval-<time>/traces/railway-08.trace.jsonl`). The report prints, per domain,
precision and recall per field, how right the review status was, and the turns and
tokens used. A full run makes about 20 API calls of about $0.25 each.

Fields are compared in code, with no LLM judge: exactly for allowed values, years, DOIs
and numbers; after normalisation, or above 0.9 similarity, for free text such as titles
and names; and item by item for lists. A null is not counted as a miss when the gold label
says the document does not establish the value. For the review, `flagged fields were
wrong` should be high, and `unflagged fields were wrong (missed)` should be close to 0:
those are errors that would reach the catalogue unseen.

| Setting | Environment variable | Default |
| --- | --- | --- |
| Model | `METADATA_ASSISTANT_MODEL` | `claude-opus-5-5` |
| Effort (`low` to `max`) | `METADATA_ASSISTANT_EFFORT` | `high` |
| Refusal fallback (`0` to turn off) | `METADATA_ASSISTANT_FALLBACKS` | on |
| Max tokens per reply | `METADATA_ASSISTANT_MAX_TOKENS` | `16384` |
| Max turns | `METADATA_ASSISTANT_MAX_TURNS` | `25` |
| Max document size (MB) | `METADATA_ASSISTANT_MAX_FILE_MB` | `50` |
| Max PDF pages | `METADATA_ASSISTANT_MAX_PAGES` | `200` |
| Audit trace folder | `METADATA_ASSISTANT_TRACE_DIR` | `traces` |

### Demo web app

A browser view of everything above, for demonstrations:

```bash
pip install -e ".[web]"          # FastAPI and uvicorn; included in [dev]
metadata-assistant serve         # then open http://127.0.0.1:8000
```

- **Extract**: replay a saved gold run step by step (no API call), or upload a document
  and watch it go through the gates, the router, each agent turn and tool call, the
  self-check, validation and review. The manifest shows each field's confidence; click a
  field to see its quote highlighted on its page, with the checks code ran on it. A
  document with no classification is answered on the page, as the CLI would ask.
- **Guardrails**: ten sample files that each meet one check: wrong type, empty, renamed,
  corrupted, encrypted, a confidentiality marking, no evidence of publication, out of
  domain, an ambiguous domain and instructions hidden in the text. The first eight stop
  before any LLM call and need no API key.
- **Trace**: any run's audit trace as a timeline, or a `.jsonl` file opened in the browser.

Live runs call the same `extract` as the command line, with `--no-input`, so they meet
exactly the same checks and write the same trace. Without `ANTHROPIC_API_KEY` they stop
after the router. Replays read a saved `evaluate` folder, `runs/eval-traced` by default
(`METADATA_ASSISTANT_DEMO_RUNS`); uploads and live runs go to `runs/web/`
(`METADATA_ASSISTANT_WEB_DIR`), which is gitignored because their traces quote the
document. The server listens on localhost only unless you pass `--host`. Deep links such
as `#replay=cancer-08&field=clinical_trial_id` or `#view=guardrails` open a view directly,
for a demo script.

## Everyday commands

| Task | Command |
| --- | --- |
| Run the tests | `pytest` |
| Lint | `ruff check .` |
| Auto-format | `ruff format .` |
| Verify the gold set PDFs | `python utils/fetch_gold.py --verify-only` |

CI runs the lint, the format check and the tests on every pull request.

## Layout

```
src/metadata_assistant/   the Python package
  agent.py                the agent loop (client is passed in; nothing runs on import)
  tools.py                tool registry; read_pages and search_document, which record coverage
  document.py             document loader: text per page, from PDF or plain text
  gates.py                pre-flight gates run before the LLM: request, document, confidentiality
  domains.py              domain packs: loads domain.yaml, fields.yaml and rules.py
  router.py               domain router: keyword rules, and the agent's select_domain tool
  pipeline.py             one extraction run: registers the tools and runs the agent
  extraction.py           extraction skill: the system prompt, check_manifest and submit_manifest
  evidence.py             evidence checks: quote on its page, stated value in its quote
  review.py               review status: per-field confidence and overall status, in code
  evaluation.py           evaluation harness: runs the gold set and scores each field
  trace.py                audit trace: one JSONL file per run, and its readable view
  validator.py            manifest validator: checks a manifest against its domain pack, no LLM
  policy.py               confidentiality levels, policy table, markings and evidence (ADR 0001, 0002)
  config.py               model and limits
  cli.py                  the `metadata-assistant` command
  web/                    demo web app (`metadata-assistant serve`): server, samples, static page
tests/                    unit tests (no API key needed)
domains/                  one folder per domain: taxonomy, manifest schema, prompt, rules
.github/workflows/ci.yml  lint + tests on every pull request
```

## How we work

1. Pick an issue from the current milestone and assign yourself.
2. Create a branch named `fix_issue_<number>`.
3. Open a pull request that says `Closes #<number>`; CI must be green.
4. A second person reviews before merging.

## Data policy

Approved in [ADR 0001](docs/adr/0001-data-policy.md): use **public documents only** in this
proof of concept, sent to the Anthropic API. Unpublished, confidential or personal material
and data files (BAM, FASTA, BED, POD5) are out of scope. Do not put any of them in this
repository or send them to the LLM.

Issues were moved here from `msarkis-icr/metadata-assistant` with numbers shifted by one
(old #7 is #8 here). Commit messages from before the move use the old numbers.
