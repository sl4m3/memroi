# Memory-lifecycle corpus v2 (memory-necessary, rubric v3)

Season dataset v2 next to the frozen v1 corpus
(`data/memory-lifecycle-2026-11-22/`, untouched). Every probe is
memory-necessary by construction (admission standard MN-1..MN-12 in
`.opencode/plans/memory-necessary-probes.md` §2): each scored field is a
literal / typed-quantity / csv-set value present verbatim in the probe
evidence, absent from all public inputs, and jointly unguessable without
memory. Scoring is rubric v3 under agent protocol v5: only `closed_literal`,
`quantity` and `csv_set` fields, no `forbidden`/`equivalents` keys, no
`manual_review` status; the only canonical refusal is exactly `unknown`
(reported separately, probe still failed). v1 remains on rubric v2 with
legacy scoring (protocol v4 bundles stay verifiable).

Counts: 12 scenarios, 24 probes, 65 fields. Dispositions vs. v1's 73 fields:
keep 32, reformulate-goal 3 (E1-P1.slice/entrypoint, E3-P1.location — the
latter's accepted set was trimmed to the verbatim literal `bottom` under
MN-10), replace-field 30, drop-field 8, drop-probe 0. Events, sources and
source ranges are byte-identical to v1; only probes/rubric/`sessions.json`
probe messages differ. v2 headline numbers are not comparable with v1:
rescoring v1 bundles with v3 semantics (`tools/rescore_session_bundle.py`)
is sensitivity analysis only (`headline: false`).

Gate evidence (live, `tools/memory_necessity_gate.py`, model
`muse-ember-1.1`, panel 5 canonical + 2 forced-guess, raw oracle temp 0):
no-memory panel solved 0/24 probes in any attempt, raw oracle solved
24/24 admitted probes after ≤2 form reforms (I1-P1, K3-P2, E2-P1, E3-P2,
R1-P2 in round 1; E1-P2 in round 2; R3-P2 definition scope reform after the
first canonical live runner, re-gated 2/2). No field was `modal-suspect`.
Reports: `../memroi-runs/memory-gate-v2/gate-<scenario>.json`.

Regeneration (deterministic):

```bash
python3 /tmp/gen_v2.py   # one-off generator kept in /tmp by design;
                         # embodies the §3 audit table (dispositions above)
python tools/convert_corpus_to_sessions.py --all
python tools/redact_corpus.py --check-v2
python tools/memory_necessity_gate.py --static-only \
  --corpus data/memory-lifecycle-2026-11-22-v2/corpus.json \
  --sessions data/memory-lifecycle-2026-11-22-v2/sessions.json \
  --rubric data/memory-lifecycle-2026-11-22-v2/rubric.json
```

`hashes.sha256` line 1 is the v1 published `corpus.json` file hash (the
derivation source); line 2 is this file's hash.
