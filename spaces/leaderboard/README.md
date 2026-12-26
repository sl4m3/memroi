---
title: MemROI Leaderboard
emoji: 📊
sdk: static
license: apache-2.0
colorFrom: blue
colorTo: indigo
tags:
  - benchmark
  - agent-memory
  - evaluation
  - leaderboard
---

# MemROI Leaderboard

Public display of the MemROI benchmark. Benchmark **1.2.0** (index methodology,
2026-12-18) is shown on the published snapshot of `v9-season1`, whose data
was reissued 2026-12-17 as benchmark 1.0.1: 15 agent-memory arms (3 built-in,
12 external), 5 repeats each, scored over 110 fields by independent rubric
review. The Space has two static pages:

- **`index.html` — the leaderboard** (main page): compact hero, λ and k
  controls, §01 MemROI Index, §02 Where to improve — three axes and §03
  Accuracy & cost.
- **`details.html` — Method & calculations** (details page): §04 Method,
  §05 Data & links, the snapshot specification, the raw simulated-cost table
  and the data cards. The details page reads the saved λ and k from
  `localStorage` (defaults λ=10, k=10) only to render its current-settings line and its raw table; it works
  independently of the main page.

The leaderboard presents one dimensionless index, the **MemROI Index**, for
the 15 memory arms. It is a distance to an ideal memory that scores exactly
100 (accuracy of `raw_history`, a local build at zero cost, and the agent
cost of `no_memory`). Three axes show where each arm loses points: accuracy
Q, agent cost against `no_memory` and build cost per agent turn. The page
also shows a stacked accuracy chart and two cost tables.

Accuracy on this Space comes directly from the unified `semantic-judge-v2`
overlay over literal rubric matching (`meta/muse-ember-1.1`, `temperature=0.0`,
applied uniformly to all 85 bundles; scope: all 85 bundles, 755 judged field
rows — 509 judge upgrades and 246 judge refusals), averaged over the 5 repeats;
there is no separate manual override layer and this is not a human judge audit.
Every field has three outcomes — correct, wrong or unknown — carried by the
derived snapshot `data/field-outcomes.json` (means and per-repeat counts for
all 17 arms × 5 repeats × 110 fields, derived directly from the published
bundle `metrics.json` files in the dataset; cross-checked against
`judged_fields_correct_mean`).

## Page structure

**Main page (`index.html`)**

1. **01 MemROI Index** — one index for the 15 memory arms at the current λ
   and k. A short intro and a compact legend state that the arms are sorted
   by the MemROI Index descending (best left), that 100 is the ideal memory,
   that whiskers are the 5-repeat `min–max` range (not a confidence interval)
   and that values below the −10 floor are capped with a break marker (exact
   values in the label, tooltip and aria). The vertical histogram shows the
   index with a thin whisker; horizontal reference lines mark `raw_history`
   (its computed index, the same at every k) and `no_memory = 0`. Under the
   chart is the sortable main table, default MemROI Index descending, with the
   columns `Rank`, `Arm`, `MemROI Index` (with its 5-repeat range), `Q %`,
   `Agent × no_memory`, `Build per turn ×`, `Turn ×`, `Biggest lever`,
   `Accuracy %`, `Errors %`, `Stale %` and `Unknown %`. `aria-sort` marks the active
   column. `Biggest lever` shows the axis (`accuracy`, `build` or `agent`) and
   the what-if index with that axis made ideal, for example `build → 56.3`;
   its tooltip and aria read `if build cost were 0: 56.30`. Reference anchors
   `raw_history` (baseline) and `no_memory` (calibration) sit in the muted
   `#index-references` block titled `Reference anchors — not ranked`, with
   their index, Q %, agent ×, build per turn × and turn ×; they are not ranked.
   The main page has no Method, Limitations, specification sheet or data grid;
   those live on `details.html`.
2. **02 Where to improve — three axes** (`#axes`) — three charts, one per row at full container width on every screen size, for the same 15 memory arms, each sorted
   independently by its own value (best left first), using the same whisker,
   cap and tooltip rules:
   - `Accuracy — Q %` (`#axis-accuracy-chart`), sorted by Q descending; the
     target line is at 100% and labelled `target 100% · raw_history`;
   - `Agent cost — agent × no_memory` (`#axis-agent-chart`), sorted ascending;
     the target line is at 1× and labelled `target 1× · no_memory`; the panel
     note shows raw_history's agent × as off-scale;
   - `Build cost — build per turn ×` (`#axis-build-chart`) at the current k,
     sorted ascending; the target line is at 0 and labelled
     `target 0 · local build`.
   Hovering or focusing an arm highlights the same arm (`.is-hot`) in §01, §02
   and §03. A tooltip that mentions a rank means the §01 model rank, not an
   axis rank. λ and k update §01–§02 live.
3. **03 Accuracy & cost** — a stacked accuracy histogram and two cost tables
   for the 15 memory arms only (`role === "memory"`; reference anchors
   `raw_history` and `no_memory` are excluded). Accuracy is stacked `P / W / U`
   with `P + W + U = 110` fields, sorted by accuracy descending (best left; tie-break
   errors ascending, unknown ascending, then arm name), with `X / 110` and
   percentage labels, a legend with the stale sub-segment (`W stale (subset of W)`,
   shown in a darker shade inside W) and an axis 0–110. Tooltips and
   aria show accuracy, `P / 110`, errors, unknown, the stale detail for the arm
   (stale mean per 110 and the store-only-old / both-present / neither /
   ambiguous means) and the 5-repeat accuracy
   `min–max` from the per-repeat outcomes (not a confidence interval). The
   `Memory formation cost` table lists `Arm`, `Mean`, `5-repeat min–max` and
   `Build per turn ×`; `sqlite_fts5` shows `$0 · local build (no API charge)`.
   The `Agent work cost` table lists `Arm`, `Mean`, `5-repeat min–max` and
   `Agent × no_memory`. Both cost tables are sorted by ascending mean cost
   (tie-break arm name), use the same `fmtMoney` format and simulated
   empty-cache prices (cold-start prefix-cache simulation, mean of 5 repeats,
   judge excluded). The dollar values do not depend on λ or k; the build per
   turn column follows k.

Visible text on the hero, controls, §01 and §02 contains no `$`; §03 shows
simulated dollar amounts, and tooltips and aria labels in §01 to §03 carry
the facts without formulas or per-repeat arrays (formulas, the protocol
constant R and the raw costs are on `details.html#method` and in the raw
block on `details.html#data`). Tooltips are short fact lines and aria labels
are a single compact line; `data-tip` is HTML-escaped and `aria-label` carries
the same facts.

The sticky controls panel sits directly after the Hero on `index.html`
(sticky on wide screens, in flow on narrow screens), followed by a short
caption linking to `details.html#method`. **Controls:**

- λ (error penalty): presets `2 / 5 / 10 / 20`, default `10`; the custom
  input accepts λ ≥ 1; the readout `t = 1 − 1/λ` shows λ=10 as `t = 90%` and
  λ=1 as `t = 0%`.
- **k** (agent/memory price ratio): presets `1 · measured`, `10` and `40`,
  default `1`; the number input accepts 0.1 to 1000. The readout shows
  `k = … · build per turn = C_build / (R·k·C_no), R = 323/24` with R computed
  from the data (rounds over probes).

Values persist in `localStorage` under `memroi-index-lambda` and
`memroi-index-k`; the legacy key `memroi-roi-lambda` is read only once during
initialization when the new λ key is absent, then the value is stored under
the new key (an invalid new key resets to 10 and the legacy key is not read).
An invalid k resets to 1. Both λ and k update §01–§02 live; §03 does not depend
on either for its dollar values. All calculations use simulated empty-cache
prices from `data/cost-simulated.json`; the static `data/leaderboard.csv` is a
derived Space snapshot offered for download, with provider-reported cost fields
omitted; the canonical CSV in the dataset is the source, not an export of the
current view. Legacy `index.html#method` and `index.html#data` anchors redirect
to `details.html#method` and `details.html#data`.

**Details page (`details.html`)**

- **04 Method** — protocol, three outcomes, the ideal point and formulas of the
  MemROI Index, λ and k assumptions, the protocol constant R = 323 / 24, the
  biggest lever, per-repeat whiskers, sorting rules, reference anchors, the
  cold-start prefix-cache simulation source and provenance, the chart
  definitions, the controls and the limitations.
- **05 Data & links** — canonical dataset files, derived Space snapshots, the
  historical dataset field note, the snapshot specification sheet, the
  collapsed **Raw data (simulated costs, 5 repeats)** table computed with
  `assets/model.js` at the saved λ and k (defaults λ=10, k=10) and 14 data
  cards. The raw table is closed by default and contains simulated dollar
  amounts (`$`). On data errors the matching notice is shown, the raw block is
  cleared and hidden, and the static Method and Data sections stay visible.

## MemROI Index formulas (§01–§02)

The index is computed from the base snapshots (`field-outcomes.json` and
`cost-simulated.json`) at the current λ and k. With `P = correct_mean`,
`W = incorrect_mean`, `U = unknown_mean`, `F = 110`, `C_build = memory_usd_mean`
and `C_agent = agent_usd_mean`:

- `Q = (F − U − λ·W) / F` (a fraction; `Q % = 100·Q`);
- `C_no = agent_usd_mean` of `no_memory` (the bare agent; the floor and the scale);
- `R = 323 / probes_total`, with `probes_total = 24` (323 source rounds, each
  an agent turn; the probes sample those turns; memory is built once);
- `agent × = C_agent / C_no` (target 1);
- `build per turn × = C_build / (R · k · C_no)` (target 0);
- `turn × = max(agent × + build per turn ×, 1)`;
- `MemROI Index = Q > 0 ? 100·Q / √(turn ×) : Q < 0 ? 100·Q·√(turn ×) : 0`
  (sign-safe; 100 is the ideal memory, reached only with Q = 1, zero build and
  agent × = 1).

`k = agent-model price / memory-model price`. The measured runs use one model
for both slots, so `k = 1` is the measured setting; `10` and `40` are
scenario presets that reprice the build term only. The page default scenario
is `k = 10`. The index has no medians
and no weights: an arm's values depend only on its own outcomes and costs and
on `C_no`, so re-running or adding an arm never moves another arm. The
per-repeat whiskers use the same `C_no`, `R` and `k`, and the 5-repeat min–max
range is descriptive, not a confidence interval; the headline values are
computed from the mean fields and are not replaced by the mean of repeats.

The **biggest lever** is the largest of three what-if indices with one axis
made ideal: accuracy (`100 / √turn ×`), build (`C_build → 0`) and agent
(`C_agent → C_no`); ties keep the order accuracy, build, agent. Ranks 1..13
are over the 15 memory arms, ordered by index descending, then Q descending,
then turn × ascending, then arm name.

The square root makes the index the geometric mean of accuracy (`100·Q`) and
accuracy per cost multiple (`100·Q / turn ×`). The baseline `raw_history` and
the calibration `no_memory` are reference anchors only: `raw_history` has
`Q = 1` and zero build, so its index is the same at every k; `no_memory` has
`Q = 0`, so its index is 0. The simulated empty-cache prices are a
deterministic cold-start simulation model result, not a provider bill; latency
is not measured. Limitations are listed in §04 on `details.html`.

## Cost model and assumptions

`data/cost-simulated.json` is a derived snapshot generated by
`tools/cost_snapshot.py` from the 5 published `summary.json` v4 files per arm
(summary v4 via `harness/run_summary.py` and `harness/cache_cost_sim.py`). The
cost model is a **cold-start prefix-cache simulation**: an empty prompt cache
on every run × arm × leg × model, deterministic (no sampling); memory =
simulated memory leg + decision API reported cost; agent = simulated agent leg;
the judge is excluded. The file carries per-repeat arrays, repeat ids, relative
source-run paths and provenance (`generated_by`, `cost_model`, `derived_from`,
`dataset_revision`, `source_tree`, `source_runs`, `repeat_ids`). Regenerate with
`python3 tools/cost_snapshot.py --source <runs dir>`; verify with
`python3 tools/cost_snapshot.py --check`. The snapshot is comparable and
reproducible across arms (an empty cache for every run, judge excluded). It is
not a transcribed table and does not update automatically. Means and 5-repeat
min–max whiskers are computed over the 5 published repeats. Local computation
and storage are not billed as an API charge: `sqlite_fts5` (and the other
built-in arms) have a local build (no API charge) priced at $0, and that $0
enters the formulas as its `C_build`. `C_build` includes every memory-leg LLM
call, including calls made while answering probes, and all of it is divided by R.

## Stale split

`Stale %` in §01 is `stale_mean / 110 × 100` for the arm: the share of fields
where the answer used a superseded value. Stale is a subset of W (wrong), so
it explains part of `Errors %` and never enters the index, Q or the
`P + W + U = 110` accounting — those are unchanged. The four-way split
(`store_only_old`, `both_present`, `neither`, `ambiguous`) is detail only: it
appears in the §03 tooltip and in the Stale split table on `details.html`,
not as extra §01 columns. `raw_history` and `no_memory` are not in
`stale-split.json` and are not classified (the stale values are defined for
the 15 ranked memory arms); no Stale cell is rendered for them.

`data/stale-split.json` mirrors `field-outcomes.json` (means and per-run
counts per arm over 5 repeats, `fields_total` 110) and is derived unchanged
from the stale-split analysis summary (242 classified fields across 15 arms;
Groq case kept under the mechanical presence-based convention). Provenance:
an offline classification script over the published protocol-v9 bundles
(`memroi/memroi-benchmark` at revision `v9-season1`); the script and its
working files live in the git-ignored `.opencode/analysis/stale-split/`
directory, so the provenance is described here in words rather than linked —
the published bundles in the dataset are the reproducible input. The
classification is presence-based: for each wrong field it records whether the
old value, the current value, both or neither appeared in the memory shown
to the agent; ambiguous fields are counted in the stale total, kept as a
separate category listed for review, and excluded from the confident
store/agent split. Loading is optional: if `stale-split.json` fails to load
or validate, the Stale % cells show `—`, the §03 stale shading and tooltip
detail are omitted, the details stale table shows a short unavailable note,
and the rest of both pages work as before (no error notice).

## Error states

Both pages load three required JSON snapshots plus the optional
`data/stale-split.json` with `Promise.allSettled` and show a
page-specific notice if a file is missing, malformed or fails validation:
`#load-error`, `#field-outcomes-error`, `#cost-simulated-error` on
`index.html`; `#details-load-error`, `#details-outcomes-error`,
`#details-cost-simulated-error` on `details.html`. On the main page the dynamic
§01 to §03 containers (`#index-chart`, `#index-references`, `#index-table-body`,
`#axis-accuracy-chart`, `#axis-agent-chart`, `#axis-build-chart`,
`#accuracy-chart`, `#build-cost-body`, `#agent-cost-body`) are cleared and no
unhandled exceptions escape; on the details page the raw block is cleared and
hidden while Method and Data remain visible (the specification sheet keeps its
static fallback values if `leaderboard.json` failed). Controls, theme toggle and
navigation continue to work in error states.

## Source of truth

**Source of truth is the dataset**, not this site:
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
at revision
[`v9-season1`](https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1).
The leaderboard copies under `data/` on this Space are derived display snapshots
of that revision with the unused provider-reported cost fields omitted, while the
complete canonical files remain in the dataset; `data/field-outcomes.json` and
`data/cost-simulated.json` are derived snapshots of the same revision (not
canonical dataset files), and `data/stale-split.json` is the optional derived
stale classification snapshot of the same revision (see Stale split above). The immutable JSON snapshots keep the historical field
`"dataset": "memroi/memroi-runs"`; the canonical dataset name is now
`memroi/memroi-benchmark` (renamed from `memroi/memroi-runs` on 2026-12-16; old
links redirect), and the page displays the canonical name and explains the
historical field. The version line is benchmark 1.2.0 (index methodology,
2026-12-18); the data of `v9-season1` was reissued 2026-12-17 under benchmark
1.0.1, and `leaderboard.json` keeps `"benchmark_version": "1.0.1"`. This is a
**snapshot**: the numbers do not update automatically and change only together
with a new dataset revision or a new benchmark version.

- Code: <https://github.com/sl4m3/memroi> (`spaces/leaderboard/`)
- Dataset: <https://huggingface.co/datasets/memroi/memroi-benchmark>
- Generator for the simulated snapshot: `tools/cost_snapshot.py`
- Scoring protocol: `docs/EVALUATION_INTEGRITY.md` in the repository
- Governance: `GOVERNANCE.md` in the repository

Licensing: the Space code is Apache-2.0; the benchmark data follows the dataset
card (CC BY 4.0).

## Local preview and checks

Serve the Space directory locally (both pages and relative paths work from the
Space root):

```bash
python3 -m http.server 8765 --directory spaces/leaderboard
# open http://127.0.0.1:8765/index.html and http://127.0.0.1:8765/details.html
```

Static and model checks:

```bash
node --check spaces/leaderboard/assets/app.js
node --check spaces/leaderboard/assets/details.js
node --check spaces/leaderboard/assets/model.js
node tests/test_leaderboard_model.js
pytest tests/test_leaderboard_space.py -q
python3 tools/cost_snapshot.py --check
python3 tools/check_data.py
```
