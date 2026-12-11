# Licensing — MemROI

| Layer | License |
|---|---|
| `harness/`, `tools/` | Apache-2.0 (`LICENSE`) |
| Documentation, `rubric.json` files | CC BY 4.0 |
| Configuration `configs/` | Apache-2.0 (`LICENSE`) |
| Real corpus `data/memory-lifecycle-2026-11-22/corpus.json` and its derived `sessions.json` | CC BY 4.0 |
| Synthetic `examples/mini-15-rounds/{corpus.json,sessions.json,rubric.json}` | CC0 1.0 |

Code uses Apache-2.0: an OSI/FSF-approved license with an explicit patent
grant. MPL-2.0 is an acceptable alternative but is not adopted here. Variants
that restrict reuse are not used anywhere in this repository.

Attribution for the real corpus goes to the author of the underlying work
sessions; see `DATA_PROVENANCE.md`. Redistribution of the corpus must retain
attribution and this license notice.

## Trademark

"MemROI" is a project name, not a grant of brand rights. Apache-2.0 does not
grant permission to use trade names or product names. Descriptive,
non-endorsing references are fine; using the name to imply affiliation or
endorsement is not.

## Contributions

Inbound contributions are Apache-2.0 under the Developer Certificate of
Origin; no separate contributor agreement. See `CONTRIBUTING.md`.

## Why this split

Code is open source so it can be audited and reused. Content and the real
corpus are Creative Commons so they can be cited and shared with attribution.
Third-party components are referenced, not vendored. The Supermemory server
binary (proprietary/lite) and LedgerMind's BUSL-1.1 `local/` plus closed Core
are separate services: neither is linked into, nor redistributed as part of,
this Apache-2.0 harness. BUSL and lite restrictions apply to those services,
not to the benchmark code or results.
