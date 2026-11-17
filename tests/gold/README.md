# Gold set

The documents and expected manifests used to evaluate the agent (issue #6). The fields
are defined in `domains/<domain>/fields.yaml`.

```
tests/gold/
  cancer/documents.yaml     # the 10 documents: link, source, licence
  cancer/cancer-01.json     # expected manifest + evidence for one document
  railway/...
```

The documents themselves are not stored here. Download them from the links in
`documents.yaml`.

## Label file format

```json
{
  "id": "cancer-01",
  "review": {"status": "draft", "labelled_by": "...", "checked_by": null, "source_read": "..."},
  "manifest": { "title": "...", "license": "CC BY 4.0", "data_url": null },
  "evidence": {
    "license": {"present": true, "quote": "open access article under the CC BY license", "location": "First page"},
    "data_url": {"present": false, "note": "No dataset link; data are available on application."}
  }
}
```

- `manifest` is the expected agent output. It has every field and must validate against
  the domain's schema (checked in CI).
- `evidence` has one entry per field:
  - `present: true` means the value can be established from the document itself, and
    `quote` / `location` show where.
  - `present: false` means it cannot. The value is then usually `null`. If the value is
    known from outside the document (e.g. a licence shown only on the arXiv page), it is
    still recorded, but the agent should not be penalised for leaving it `null`.
  - `note` explains judgement calls a reviewer should look at.
- `review.status` is `draft` until a second person has checked every field, then
  `checked`, with their name in `checked_by`.

## Labelling conventions

- **Authors:** as printed in the byline, given names first, with group authors included
  in byline order.
- **`data_url`:** the canonical record URL of the primary dataset accession (e.g.
  `https://ega-archive.org/datasets/EGAD…`), even if the document prints only the
  accession number.
- **`data_availability`:** describes the primary (raw) data. If processed data are open
  but raw data are controlled, use `controlled access`.
- **`sample_size`:** the number of people in the main analysis. Use `null` for studies
  without human participants, and for reviews.
- **`standards_referenced`:** up to 10 standards, most frequently cited first. Laws and
  regulations (e.g. ROGS) are not standards.

## Reviewing a draft (second person)

For each field, open the document at `location` and check:

1. The value is correct and uses the allowed option that best fits.
2. `present` is right: could someone find this value in the document alone?
3. Every `note` is resolved. Change the value if you disagree, and delete the note once
   it is settled.

When every field is done, set `review.status` to `checked` and `checked_by` to your name.
