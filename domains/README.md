# Domain packs

One folder per supported domain. Adding a domain means adding a folder here, not changing code.

Each pack holds these files. A folder is a domain once it has `fields.yaml` and
`domain.yaml`; `rules.py` is optional.

| File | Purpose |
| --- | --- |
| `domain.yaml` | A one-line description and the keywords the domain router uses (#13) |
| `fields.yaml` | One spec per manifest field: question, meaning, evidence, labelling conventions, type, allowed values. The single source of truth for the fields |
| `rules.py` | Checks across fields, run by the validator (#16) |

The manifest's JSON Schema and the per-field part of the prompt are **generated** from
`fields.yaml` (`metadata_assistant.fields`), so a field is defined once and the validator
and the prompt cannot disagree.

A field's optional `conventions` say how to decide hard cases, for example which year counts
or which countries a study is about. They go into the prompt under the field. Keep them in
line with the labelling conventions in `tests/gold/README.md`, which the results are
measured against.

Packs: `cancer/` (issue #5) and `railway/` (issue #6), both v0 drafts awaiting sign-off by
their domain owners. Each has an `example_manifest.json` that CI validates against the
generated schema. `_example/` is a reference pack used by the tests; it is not a real domain.

## Writing `domain.yaml`

```yaml
description: Cancer research, from basic biology to clinical trials and epidemiology.
keywords: [cancer, tumour, carcinoma, rolling stock]
```

When no `--domain` is given, the router (`metadata_assistant.router`) counts keyword hits on
the first 5 pages of the document. Keywords match whole words in any case, so `train` does
not match "training". A keyword of several words also matches across a line break.

- No domain reaches 5 hits: the run is blocked with `out_of_domain`, before any LLM call.
- One domain has at least 3 times the hits of the next: the rules choose it.
- Otherwise the agent chooses among the domains that reached 5 hits, with the
  `select_domain` tool. It sees only each candidate's `description` until it chooses.

Keep keywords specific to the domain. A common word such as "patients" or "track" would
pull documents from other domains towards this one. After changing keywords, run
`pytest tests/test_router.py -s` to see each gold document's scores.

## Writing `fields.yaml`

The format is adapted from MOLE ([arXiv:2505.19800](https://arxiv.org/abs/2505.19800)),
where each field is a question with typed, constrained answers.

```yaml
study_type:
  question: What is the design of the study?        # asked to the LLM
  description: The primary study design reported.   # what the field means
  evidence: A sentence in the abstract or methods.  # what counts as evidence
  type: string
  required: true
  options: [cohort, case-control, review, other]    # allowed values
  option_descriptions:                              # explain ambiguous values
    cohort: Participants followed over time.
  group: content
```

| Key | Required | Meaning |
| --- | --- | --- |
| `question` | yes | The question the LLM answers for this field |
| `description` | yes | What the field means, in one line |
| `evidence` | yes | What in the document counts as evidence for a value |
| `type` | yes | `string`, `url`, `doi` (bare, e.g. `10.1000/xyz`), `year`, `date` (YYYY-MM-DD), `integer`, `number`, `boolean` or `list[string]` |
| `required` | yes | `true` if the manifest is incomplete without it. Optional fields are `null` when the document does not establish them |
| `group` | no | `identification`, `content`, `provenance` or `access`. Only a label for reporting evaluation results by group (#20); it does not affect extraction or validation |
| `options` | no | Allowed values, for `string` and `list[string]` |
| `option_descriptions` | no | Short explanations for options that could be misread |
| `min_items`, `max_items` | no | Bounds on the number of items in a `list[string]` |
| `max_length` | no | Maximum characters for a `string` |

Differences from MOLE:

- **No coercion.** MOLE casts wrong types and snaps invalid answers to the nearest option.
  Here a wrong value is a validation error that goes back to the agent (#17), and ends in
  `needs_review` if it is still wrong.
- **`required` is explicit** instead of being implied by `answer_min = 0`.
- **Every field states its evidence**, because the manifest reports evidence for each value.

## Writing `rules.py`

Rules are checks that span fields, which `fields.yaml` cannot express, such as "a review has
no sample size". The file defines `RULES`, a list of functions. Each takes the manifest (a
dict of field name to value) and yields `(field, message)` for each problem it finds:

```python
def review_has_no_sample_size(m):
    if m.get("study_design") == "narrative review" and m.get("sample_size") is not None:
        yield ("sample_size", "must be null for a narrative review")


RULES = [review_has_no_sample_size]
```

- A rule sees only values that passed the field checks; a wrong value arrives as `None`,
  so a rule can rely on each value's type.
- The message goes back to the agent, which fixes the value or leaves it for review. Say
  what is inconsistent, not what to change it to: the document decides that.
- Every gold manifest must break no rule (`tests/test_rules.py`). Add a test for each rule.

Both packs' rules are v0 drafts, to be signed off by their domain owners.
