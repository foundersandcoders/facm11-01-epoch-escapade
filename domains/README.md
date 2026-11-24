# Domain packs

One folder per supported domain. Adding a domain means adding a folder here, not changing code.

Each pack will hold three files:

| File | Purpose |
| --- | --- |
| `fields.yaml` | One spec per manifest field: question, meaning, evidence, type, allowed values. The single source of truth for the fields |
| `prompt.md` | Domain-level extraction instructions given to the LLM |
| `rules.py` | Domain-specific checks run by the validator |

The manifest's JSON Schema and the per-field part of the prompt are **generated** from
`fields.yaml` (`metadata_assistant.fields`), so a field is defined once and the validator
and the prompt cannot disagree.

Packs: `cancer/` (issue #5) and `railway/` (issue #6), both v0 drafts awaiting sign-off by
their domain owners. Each has an `example_manifest.json` that CI validates against the
generated schema. `_example/` is a reference pack used by the tests; it is not a real domain.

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
