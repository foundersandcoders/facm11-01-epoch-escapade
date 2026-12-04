# Gold set

The documents and expected manifests used to evaluate the agent (issue #7). The fields
are defined in `domains/<domain>/fields.yaml`.

```
tests/gold/
  cancer/documents.yaml     # the 10 documents: PDF link, sha256, source, licence
  cancer/pdf/cancer-01.pdf  # the document itself
  cancer/cancer-01.json     # expected manifest + evidence for one document
  railway/...
```

The PDFs are committed. All are openly licensed (CC BY, CC BY-NC-ND or the Open
Government Licence), which allows sharing them unchanged. `utils/fetch_gold.py`
downloads them again from the `pdf` links and checks each against its recorded `sha256`:

```bash
python utils/fetch_gold.py --verify-only   # check the committed files (no network)
python utils/fetch_gold.py                 # download any that are missing
```

If a source starts serving a different file, the checksum check fails. Check that the
labels still hold for the new file before you update the `sha256`.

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
  in byline order. No full stops: initials are separated by spaces ("D P Connolly" for
  "D.P. Connolly"). Hyphens and apostrophes are part of the name and stay.
- **`data_url`:** the canonical record URL of the primary dataset accession (e.g.
  `https://ega-archive.org/datasets/EGAD…`), even if the document prints only the
  accession number.
- **`data_availability`:** describes the primary (raw) data. If processed data are open
  but raw data are controlled, use `controlled access`. A proposal or a data access
  agreement makes it `controlled access`, even when requests go to the authors.
- **`cso_areas`:** the areas of the study's aim and primary outcome, usually one or two.
- **`data_types`:** the data the main results rest on, not every source mentioned. `other`
  only for a main data type that no listed value covers.
- **`organisation`** (railway): the top-level institution (university, company, agency),
  not a centre or department; the first author's for articles, the issuing body for
  reports.
- **`countries`** (railway): the countries whose railways are studied. Not a site used
  only to validate a generic method, not author affiliations, not a simulator's location.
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

The tests enforce this:

- A `checked` label must name a person in `checked_by`, not an LLM or tool (e.g. "Claude"),
  and that person must be different from `labelled_by`.
- A `draft` label must have `checked_by: null`.
- Each draft label is reported as an expected failure ("awaiting human review"), so
  `pytest -rx` lists the labels still to check.
