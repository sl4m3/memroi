# Grant Proposal Draft: MemROI v1.0 — An Open, Metered Standard for Agent Memory Lifecycle Evaluation

**Project:** MemROI (`v0.3.0` released; `Apache-2.0` code / `CC BY 4.0` data)  
**Lead Applicant / Maintainer:** Stanislav (`sl4m3`)  
**Repository:** `https://github.com/sl4m3/memroi`  
**Target Funders:** Open-source / AI safety / public-interest technology grants (e.g., NLnet, Sovereign Tech Fund, Mozilla Technology Fund, frontier model research credit programs)

---

## 1. Executive Summary

AI agent memory libraries are proliferating rapidly, yet the ecosystem lacks an open, tamper-evident benchmark that measures both **(a) correctness under state updates and rollbacks** and **(b) full lifecycle token/USD cost including memory-side LLM indexing and retrieval calls**. Existing retrieval/QA evaluations focus on static fact lookup, rely on expensive and non-deterministic LLM judges, and report only agent prompt tokens — concealing the fact that memory extraction pipelines routinely consume **70%–90%** of total USD spend.

**MemROI v0.3.0** already delivers the core open infrastructure — standard-library-only Python 3.10+ harness, real redacted 323-round lifecycle corpus, `ServiceMeteringProxy` + Identity Firewall, deterministic evaluator, local Browser UI (`memroi ui`), external plug-in SDK (`http_generic` / `module:Class`), multi-repeat variance (`mean ± std`), crash-resilient `--resume`, and independent verification CLI (`memroi verify-bundle`).

We seek grant support (funding + inference compute credits) to execute **Phase v1.0**: running full statistical evaluations on the 323-round real corpus, building an uncontaminated held-out evaluation split, packaging zero-friction reproducible container stacks for all major open memory engines, and transitioning benchmark governance to independent maintainers with third-party reproductions.

---

## 2. Public-Interest Value & Ecosystem Gap

- **No vendor lock-in or telemetry dependencies:** Zero third-party Python dependencies in `harness/` and `adapters/`; any developer can run, verify, and audit results locally without external SaaS accounts.
- **Full-boundary cost transparency:** `ServiceMeteringProxy` prevents undisclosed model downgrades or hidden background LLM spend via wire-level Identity Firewall checks.
- **Reproducible by design:** Every result bundle carries cryptographic hashes (`spec_sha256`, `corpus_sha256`, `rubric_sha256`, per-probe `rendered_prompt_sha256`) and can be independently recomputed offline via `memroi verify-bundle`.
- **Conflict-of-interest hygiene:** Governance (`GOVERNANCE.md`), PII redaction rules (`REDACTION.md`), data provenance (`DATA_PROVENANCE.md`), and third-party license notices (`THIRD_PARTY_NOTICES.md`) are already in place and verified offline.

---

## 3. Completed Baseline (`v0.3.0` Milestone Evidence)

Before requesting grant funding, we built and tested the complete evaluation station:

| Capability | Status in `v0.3.0` | Verification Evidence |
| :--- | :--- | :--- |
| Standard-library core + CLI + UI | Complete | `111` unit tests pass (`18.8s`), zero mandatory dependencies |
| Real continuous-history corpus | Published (`CC BY 4.0`) | `12` scenarios / `24` probes / `73` fields / `323` rounds; `81/81` archive checks |
| Service metering proxy + firewall | Complete + verified live | Six live services metered end-to-end on `examples/mini-15-rounds` (`PASS`) |
| Statistical repeats (`mean ± std`) & error bars | Complete | Tested (`rep-1..rep-N`, pooled verified bundles + SVG whiskers) |
| Crash-resilient `--resume` + billing stitch | Complete | Tested with mid-run failure simulation + `verify-bundle` pass |
| External plug-in SDK (`http_generic`, `module:Class`) | Complete | `memroi scaffold-adapter`, custom adapter tests pass |
| Verified live `mini` smoke bundles | Archived in repo | `results/mini-v0.3-smoke/` (6 adapters `[PASS]`, `Cross-arm parity: PASS`) |

---

## 4. Work Packages for Grant Period (6–9 Months -> `v1.0`)

### WP1 — Full Multi-Repeat Real-Corpus Evaluation Matrix
- **Deliverable:** Execute `repeats >= 3` across frontier and open agent/memory model pairs on the full 323-round / 24-probe real corpus (`data/memory-lifecycle-2026-11-22/`) for open memory systems (`no_memory`, `raw_history`, `mem0`, `cognee`, `reme`, `hindsight`, `zep`, `claude_mem`), plus community plug-in systems (e.g., Letta / LangMem).
- **Acceptance criteria:** Every published bundle passes `memroi verify-bundle`, achieves `Cross-arm parity: PASS` where technically supported, and includes per-run `variance` (`mean ± std`) charts in `results/`.
- **Separate action-task contour:** `tools/run_session_baselines.py` can compile a real-corpus matrix using the protocol-compatible action-task implementation (`no_memory`, `raw_history`, `sqlite_fts5`). Its task/rubric digests and frozen data hashes are recorded in each bundle; any live matrix requires explicit opt-in and a positive budget cap. This contour is reported separately and is not mixed with the `memroi-0.3` station results above.

### WP2 — Reproducible Single-Command Service Containers (`lab/`)
- **Deliverable:** Pinned `docker-compose` / OCI definitions and health-wait scripts in `lab/` for every open-source adapter (extending existing `lab/` Mem0 setup to ReMe, Cognee, Hindsight, Zep CE `0.27.2`, Claude-Mem `bun` worker).
- **Acceptance criteria:** Any external reviewer can bring up a local memory stack and reproduce a verified `memroi-0.3` bundle in under 15 minutes from clean hardware.

### WP3 — Held-Out Lifecycle Evaluation Split & Privacy Audit
- **Deliverable:** Construct and publish a balanced synthetic/curated held-out test suite (`25+` scenarios covering temporal overrides, multi-hop identity splits, numeric tolerance updates, and contradiction rollbacks) with independent privacy and schema review, protecting public leaderboards from benchmark overfitting.
- **Acceptance criteria:** Independent validation scripts pass (`redact_corpus.py --check`), zero answer leakage, zero LLM-judge heuristics.

### WP4 — Independent Governance, Third-Party Reproductions & Packaging
- **Deliverable:**
  - Publish signed `memroi` wheel/sdist releases to PyPI for one-command `pip install memroi`;
  - Onboard 2–3 external maintainers from outside the author's organization to adjudicate held-out submissions and mitigate conflict-of-interest risks disclosed in `GOVERNANCE.md`;
  - Publish >=3 independently executed external result PRs verified via `verify-bundle` and publish a peer-reviewed benchmark paper / technical report.

---

## 5. Indicative Budget & Resource Request

*(Adapt quantities/rates to the specific grant call's caps and eligible expense rules.)*

| Category | Scope / Purpose | Indicative Share |
| :--- | :--- | :---: |
| **Inference & API Compute Credits** | Multi-repeat (`repeats=3..5`) runs across 323-round real + held-out corpora x 8–10 adapters x 2–3 agent/memory models via `ServiceMeteringProxy` | `20%–30%` |
| **Engineering & Corpus Curation** | WP1–WP4 implementation: `lab/` Docker stacks, held-out scenario authoring, PyPI packaging, additional community adapters | `45%–55%` |
| **Independent Audit & External Reproductions** | Stipends / micro-bounties for independent third-party reproductions, privacy review of held-out corpus, and maintainer onboarding | `15%–25%` |
| **Documentation & Dissemination** | Technical paper writing, open dataset metadata, public interactive leaderboard static export | `5%–10%` |

*(No proprietary infrastructure is purchased or funded; any LedgerMind evaluation stays strictly separated under `GOVERNANCE.md` COI rules, and grant funds focus exclusively on Apache-2.0 / CC-licensed public infrastructure and open-source adapters.)*

---

## 6. Licensing, Open Access & Sustainability

- **Harness & Adapters:** Apache License 2.0 (`LICENSE`).
- **Benchmark Corpora & Reports:** Creative Commons Attribution 4.0 (`CC BY 4.0`) for real lifecycle data and published bundles; `CC0 1.0` for `examples/mini-15-rounds/`.
- **Long-term sustainability:** Zero runtime dependencies keep maintenance overhead near zero across Python releases; the `http_generic` and `module:Class` plugin SDK lets memory project authors self-submit reproducible `verify-bundle` artifacts without modifying core harness code.
