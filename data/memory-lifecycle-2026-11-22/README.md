# Memory Lifecycle Corpus — 2026-11-22 (published derivative)

This directory is the primary input for MemROI v0.1. It is a **real** corpus,
published with minimal redaction under CC BY 4.0 (see `../../LICENSING.md`).

## What is here

- `corpus.json` — the real continuous-history corpus: **12 scenarios,
  24 probes, 73 checked fields**, **323 source rounds (3351 event rows in
  schema v3)**, **1240 source messages**, **5 sessions**.
- `rubric.json` — the public scoring key: 24 probes / 73 fields. Its probe IDs
  are identical to the probe IDs in `corpus.json`.
- `sessions.json` — the OpenCode-shaped view: 12 sessions (one per scenario),
  3351 messages and 24 probes outside the message history. Generated from the
  corpus and rubric by `python tools/convert_corpus_to_sessions.py --all`.
- `hashes.sha256` — two lines: the original corpus digest (the private source,
  not published) and the published derivative digest.
- `README.md` — this file.

323 is the source-suite round count retained for continuity with the pilot: a
round is a user-started segment plus any stage prelude; the published file
exposes 3351 event rows and 1240 source messages. The harness does not
recompute the round count.

## How to read a case

Each scenario has stages. A stage is a continuous span of source messages
(`source_ranges`) followed by read-only probes. `sources` holds verbatim
messages keyed by id; `scenarios[*].stages[*].events[*]` references them by
`source_key` and carries the same `content`. Probes expose only `agent_view`
to an agent; `expected`, `forbidden`, `evidence_sources` and action gold are
scoring material and must never be ingested.

Schema version 3 adds expanded-history action tasks. Historical values may
remain in storage; `forbidden` applies to the current/applicable answer
fields, not to mentions inside an incident log.

## Session view (schema v2)

`sessions.json` keeps only public history in `messages` and probe prompts in
`probes` (`id`, `user_message`, `rubric_ref`); ingest `messages` only.
`checkpoints` records how many leading messages each probe saw in the original
stage replay (`harness.session_schema.probe_messages()` returns that prefix),
so an early probe cannot see a later stage. Gold
(`expected`, `forbidden`, rubric fields and evidence ids) remains exclusively
in `rubric.json`. Tool results reference a `tool_call.id`; every call/result
pair preserves the original event order. Source tool calls are extracted from
the assistant JSON wrappers; where redaction left them unparseable or absent,
the converter emits an explicitly marked placeholder with
`__placeholder__: true` rather than inventing input silently. Source ids that
were redacted as `[LONG_IDENTIFIER]` get stable synthetic ids
(`call_<source_key>_<index>`) and keep the original in `original_id`. See
`harness/session_schema.py` for the loader/validator.

## Integrity

`corpus.sha256` is the canonical digest of the corpus object without its own
`sha256` field. Every `source_ranges[*].rows_sha256` is the digest of the
referenced source rows. Both are recomputed by `tools/redact_corpus.py` after
redaction. Run `python tools/redact_corpus.py --check` to verify all of this
offline without the private source.

## Redaction and provenance

See `../../REDACTION.md` and `../../DATA_PROVENANCE.md`. The published
derivative differs from the original only by the absolute home-directory
username replacement and recomputed hashes. Court and client-site examples,
internal ids, errors and tool-call fragments are intentionally preserved.

**This is a development corpus, not a held-out test set.** It is derived from
real work sessions and published with the consent described in
`../../DATA_PROVENANCE.md`.
