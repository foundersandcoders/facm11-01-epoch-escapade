# Domain packs

One folder per supported domain. Adding a domain means adding a folder here, not changing code.

Each pack will hold four files:

| File | Purpose |
| --- | --- |
| `taxonomy.yaml` | Allowed values for each classified field |
| `manifest.schema.json` | JSON Schema of the output manifest, including mandatory fields |
| `prompt.md` | Extraction instructions given to the LLM |
| `rules.py` | Domain-specific checks run by the validator |

Planned packs: `cancer/` (issue #4) and `railway/` (issue #5).
