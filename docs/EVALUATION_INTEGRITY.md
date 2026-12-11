# Evaluation integrity

How MemROI keeps a published number checkable, and what a publisher is
expected to run before making a claim.

## 1. How an answer is scored

Each probe asks for exact values (an identifier, a path, a quantity, a set
of files). Scoring happens in three layers, and each layer is recorded.

1. **Deterministic match (`canonical-v1`).** The recorded value is
   compared with the rubric's accepted values after removing
   presentation-only differences: case, Unicode compatibility forms
   (NFKC), quotes or backticks at either end, trailing `.,;:`, and the
   spelling of a quantity's unit (`50 pixels` = `50px`,
   `250 milliseconds` = `250ms`, `3 secs` = `3s`). The value itself is
   never relaxed: `10px` for an expected `50px` is incorrect, and so is
   `about 50px`. `quantity` and `csv_set` fields are decided here only.
2. **Semantic judge (`semantic-judge-v1`).** Only `closed_literal` fields
   that are still incorrect after step 1, with a real recorded value
   (not `unknown`, not forbidden), are sent to the judge. The judge can
   only upgrade a field to `correct`; it never downgrades one, and any
   judge failure keeps the literal status.
3. **Both outcomes are kept.** A judged evaluation carries `literal`
   (the literal-only success and statuses). `metrics.json` reports
   `literal_probes_passed` and `judged_probes_passed` side by side, so
   the judge's whole effect on an arm is one subtraction.

### Using the agent's own model as the judge

The shipped configs use the agent model as the judge, because the judge
only confirms that an exact value was written in another form. That
choice must be explicit: a live config whose judge resolves to the agent
model is rejected unless it sets `judge_allow_same_model: true`, and the
manifest records `same_model_as_agent`. Setting `judge_model` to a model
from another family removes the shared-blind-spot question entirely.

### Judge audit

Before publishing judged results, have a person check the judge's calls
blind:

```
python3 tools/judge_audit.py export runs/<name>/* \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --out audit.csv --key audit.key.csv
# give audit.csv (not the key) to the reviewer; they fill human_verdict
python3 tools/judge_audit.py score audit.csv --key audit.key.csv
```

Publish the score JSON (agreement, Cohen's kappa, upgrade precision and
the disagreements) next to the results.

## 2. Repeated runs

A single run of a stochastic agent is one sample. Set `repeats: <n>` in a
scenario to run it n times. Each repeat is a complete run (memory is
rebuilt, the budget cap applies per repeat) written as `<name>-rep<i>`,
and `<out_dir>/<name>-repeats.json` reports per arm:

- pass^k: the chance that a probe passes in all of k tries (reliability);
- pass@k: the chance that it passes in at least one of k tries;
- the pass rate of each run, its mean and standard deviation;
- probes that always pass, never pass, or are flaky.

The judged and literal-only versions are both reported when they differ.
Claims about which arm is better should rest on pass^k across repeats,
not on one run.

## 3. Second review of the gold labels

The shipped labels were written by a single reviewer. An independent
second review works like this:

```
python3 tools/gold_review.py export \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json --out review.csv
# the reviewer reads the source messages named in evidence_sources and
# fills reviewer_value for each field, without seeing the rubric
python3 tools/gold_review.py score review.csv \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json
```

Every reviewer value is scored with the same deterministic matcher as
the agents. Disagreements are adjudicated by both reviewers, and any
rubric change is made in its own reviewed pull request with the
adjudication notes. Record the reviewers, the date and the agreement in
`DATA_PROVENANCE.md`.

## 4. Held-out set

The public corpus can be trained on or tuned against. To make results
robust to that, keep a private held-out set built the same way (real
sessions, the same probe and rubric format) and commit to it before
publishing:

```
python3 tools/heldout_commit.py commit private/corpus.json \
  private/sessions.json private/rubric.json \
  --salt-file private/salt.txt --out heldout/commitment.json
```

Publish `heldout/commitment.json`; keep the files and the salt private.
Report held-out results next to public ones, and anyone given the files
and salt later can confirm them with `heldout_commit.py verify`.

## 5. Known limits that code does not fix

- Memory is recalled once per probe, with the probe goal as the query,
  before the action loop; the agent does not query memory between
  actions.
- mem0 OSS `add()` takes no timestamp, so that arm stores messages at
  ingest time; every other arm sees each message's recorded time.
- No second review and no held-out set have been published yet.
