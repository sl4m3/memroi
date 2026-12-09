# Contributing to MemROI

MemROI has one path: the Codex-style action-task session baselines
(`harness/session_action_baselines.py`). Memory backends are the
three built-ins in that module (`no_memory`, `raw_history`,
`sqlite_fts5`); external memory systems are not integrated yet
(see `docs/BENCHMARK_STANDARD_IDEAS.md`).

## Rules for changes

- Keep the protocol deterministic: scoring is typed assertion
  rules over recorded action fields — no LLM judge, no semantic
  similarity scores.
- Gold (`expected`/`forbidden`) is used only by the scorer. The
  provider and the memory backends must never see rubric gold,
  probe answers, or future evidence; probe steps are read-only
  and their answers are never ingested.
- No privileged paths: every arm uses the same model, prompt,
  budget guard, metering boundary, and attempt policy. Deviations
  are declared, never hidden.
- Offline by default: live calls require `mode: live`,
  `allow_live`, a model, a positive budget cap, and `max_calls`,
  with a budget check before every call. Tests never call a
  network.
- No credentials, local paths, or secrets in code, configs, or
  bundle output. API keys come from the environment variable named
  by `api_key_env` or from the file named by `provider_token_file`.

## Checklist for a pull request

- [ ] Same corpus/rubric digests as the published files
      (pinned in `tests/test_session_action_runner.py`).
- [ ] New behaviour has a deterministic offline test:
      `pytest tests/ -q` green.
- [ ] `python -m compileall -q harness tools examples/mini-15-rounds`.
- [ ] Bundles still verify with the per-bundle verifier in
      `harness/session_action_baselines.py`.
- [ ] Offline mock results are labelled self-tests
      (`self_test: true` / `task_derived: true` where applicable),
      never presented as accuracy.

## Developer Certificate of Origin

All commits must be signed off:

```
git commit -s -m "description"
```

This adds `Signed-off-by: Name <email>` and certifies DCO 1.1: you authored
the contribution or otherwise have the right to submit it under Apache-2.0.
There is no CLA. Inbound and outbound licenses are both Apache-2.0 for code.

## Scope

Keep product-specific code out of the harness core. No internal
service clients, no privileged budgets, no vendor-only paths.
Documentation changes must preserve the neutral tone and the
disclosed conflict of interest in `GOVERNANCE.md`.
