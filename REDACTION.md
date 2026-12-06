# Redaction policy — MemROI v0.1

Policy: **maximum realism, minimum redaction**. The corpus is the value of
this benchmark; over-cleaning would destroy the task. Exactly two rules are
applied by `tools/redact_corpus.py`.

## Rule 1 — home-directory username

An absolute path of the form `/home/<username>/...` becomes
`/home/<user>/...`. Only the username segment changes. The rest of the path
structure is preserved byte-for-byte, and `~/` paths are not touched.

The rule is applied synchronously to:

- `sources[*].content`
- `scenarios[*].stages[*].events[*].content`

Event content always mirrors the referenced source content after redaction.

## Rule 2 — real live secrets

If a real live secret is found, its **value** becomes `<secret>`, and the
credential must be rotated before publication. Verified placeholders such as
`[SECRET]`, `***`, `[REDACTED]` and `[LONG_IDENTIFIER]` are never modified.

The v0.1 scan found no live secret values. The only pattern-shaped matches
were environment-variable names inside a code transcript; no replacement was
made. `tools/redaction_map.json` records zero live-secret replacements and
contains no original values.

## What is deliberately NOT redacted

- paths other than the username segment;
- internal session, request and message ids;
- provider calls, errors, corrupted/truncated tool calls;
- long contexts, vision/image and web_search fragments;
- technical names (`Groq`, `NeMo`, `TitaNet`, `audiople`, `Niches`);
- the court-template example (`Zotov V.N.`, `...`) — a synthetic template,
  not a real case;
- the Spanish client-site example (`Soluciones`) — author's project, consent
  confirmed;
- the author's email and IP fragments — consent confirmed.

No third-party name lists, client lists or case lists appear in the rules.
There is no context-level scrubbing.

## Hash recomputation

After replacement the tool recomputes, deterministically:

1. `source_ranges[*].rows_sha256` from the redacted source rows;
2. `corpus["sha256"]` as the canonical digest of the corpus without `sha256`;
3. `hashes.sha256` with exactly two lines — original digest and published
   derivative file digest.

`validate_corpus` must return PASS; otherwise the tool fails.

## Verification

```bash
python tools/redact_corpus.py --check
rg -n '/home/[[:alpha:]]+/' .    # inspect; the original username must not appear
rg -q 'Soluciones' data/memory-lifecycle-2026-11-22/corpus.json
rg -q 'Zotov' data/memory-lifecycle-2026-11-22/corpus.json
```

If a real live secret is ever discovered before publication: stop, rotate,
record file/line/variable name (never the value) and regenerate the corpus.
