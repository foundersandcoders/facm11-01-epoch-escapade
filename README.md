# Metadata Assistant

A proof-of-concept agent that extracts metadata from scientific and technical documents and
returns a validated JSON manifest, the evidence behind each field, and a review status.

Two domains are supported initially: **cancer research** and the **railway industry**.

The design rule is simple: the LLM interprets and extracts; Python checks. File validation,
schema validation, mandatory fields and allowed values are all deterministic code that can be
tested without an API key. The full requirements are in
[issue #1](https://github.com/msarkis-icr/metadata-assistant/issues/1).

## Status

Week 1 of a 4-week proof of concept. The repository is scaffolded; the pipeline stages are
tracked as sub-issues of #1 and grouped into one milestone per week.

## Setup

Requires Python 3.11 or newer.

```bash
git clone git@github.com:msarkis-icr/metadata-assistant.git
cd metadata-assistant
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
metadata-assistant extract path/to/document.txt
```

For now this runs the agent loop on a plain-text file and prints the metadata it finds. PDF
support, validation gates and the JSON manifest arrive with the week-2 and week-3 issues.

| Setting | Environment variable | Default |
| --- | --- | --- |
| Model | `METADATA_ASSISTANT_MODEL` | `claude-sonnet-4-6` |
| Max tokens per reply | `METADATA_ASSISTANT_MAX_TOKENS` | `16384` |
| Max turns | `METADATA_ASSISTANT_MAX_TURNS` | `10` |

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
  tools.py                tool registry and structured tool results
  gates.py                pre-flight gates run before the LLM (request gate so far)
  config.py               model and limits
  cli.py                  the `metadata-assistant` command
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

Interim rule until the decision record in issue #7 is merged: use **public documents and public datasets only** in this proof of concept. Do not put patient
data, unpublished results or confidential documents in this repository or send them to the LLM.
