# 0001 · PoC data policy and approved LLM endpoint

- **Status:** Accepted (approved 2026-11-24)
- **Date:** 2026-11-24
- **Issue:** #8 (A6) · Requirement §2
- **Enforced by:** the confidentiality gate, #12 (B3)

## Context

The agent sends document text to an external LLM. Once text has been sent it cannot be
recalled, so the decision about what may be sent has to be made in code, before the LLM sees
anything. The confidentiality gate (#12) makes that decision, and it needs a policy to enforce.

This is a 4-week proof of concept. Its purpose is to show that taxonomy-guided extraction and
deterministic validation work, not to process real institutional data.

## Decision

### 1. Data the PoC may use

Only **public documents**: material already published without access restrictions, such as
open-access journal articles, public preprints, and published industry or regulator reports.
The gold set (#7) is made of documents of this kind.

The following are **out of scope** for the PoC:

- Unpublished manuscripts, internal reports, grant applications and anything marked
  confidential.
- Documents containing personal data, including patient or sample identifiers.
- Data files such as BAM, FASTA, BED and POD5. Header extraction for these was descoped (#22).

### 2. Approved LLM endpoint

The **Anthropic API** (`api.anthropic.com`), called with the official `anthropic` Python
client and a key read from `ANTHROPIC_API_KEY`. It is approved for **public** documents only.

No other endpoint is approved. Using a different provider or route (for example a cloud
provider's hosted Claude) would need a new ADR.

### 3. Confidentiality levels

The gate recognises four levels plus "unknown". The user declares a level with each request;
the gate also scans the extracted text for confidentiality markings (#12).

| Level | Meaning | Sent to the LLM? | Tools enabled | Gate result |
| --- | --- | --- | --- | --- |
| `public` | Published without access restrictions | Yes, full text | All extraction tools | Allow |
| `internal` | For staff only, not published | No | None | Block |
| `confidential` | Restricted distribution, or marked confidential | No | None | Block |
| `restricted` | Personal, patient or sample-level data | No | None | Block |
| unknown / missing | No declaration, or a value not in this table | No | None | Block |

Additional rules:

- **Fail closed.** Any level other than `public` blocks the run before the LLM is called.
- **Markings override the declaration.** If a document declared `public` contains a marking
  such as "Confidential", "Internal use only" or "Not for distribution", the run is blocked
  and the reason is logged.
- **Every decision is logged** in the audit trace (#19): the declared level, any markings
  found, and the result.

## Consequences

- The gate (#12) is a simple allow-list: one level passes, everything else is blocked. This is
  easy to test without an API key.
- The `internal`, `confidential` and `restricted` levels exist so that the gate recognises
  and blocks them by name, rather than treating them as unknown values. That keeps the audit
  trace clear and leaves room for a later policy.
- The PoC cannot be demonstrated on real ICR or industry documents. Results from the gold
  set may not carry over to internal material.
- Allowing non-public documents later would need a new ADR covering an endpoint approved for
  that data (for example one with a data processing agreement and no retention), a review by
  information governance, and possibly redaction before sending.
