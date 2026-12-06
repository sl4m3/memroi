# Contributing to MemROI

## Adapter contract

Implement `adapters/base.py` Protocol:

- `reset()` — clean state for a new scenario;
- `ingest(events)` — accepts chronological read-only events;
- `retrieve(query, top_k=8)` — returns candidate context only;
- `close()` — release resources (optional);
- `drain_usage() -> Usage | None` — optional metering hook; return explicit
  token usage only, never USD and never an estimate from text length.

An adapter must not read `expected`, `forbidden`, rubric gold or future
evidence, and must not ingest probe answers. It may use only public APIs and
configuration from `harness/config.py`.

## Parity checklist for a pull request

- [ ] Same corpus and rubric digests as the published files.
- [ ] Same model, prompt hash, budget, `top_k`, timeout, retry policy.
- [ ] `max_attempts=1`; metering at the provider boundary.
- [ ] Cost computed by `harness/cost.py`, not self-reported by the adapter.
- [ ] Optional descriptors (`version`, `mode`, `deviations`, `limits`,
      `healthcheck`, `docs_url`, `license`) are declared; fallback and mock
      modes are labelled `non-parity`, never presented as live or accurate.
- [ ] New adapter has a deterministic fallback, loopback payload tests and a
      synthetic 3/3 plus real 24/24 self-test with the mock provider.
- [ ] No self-reported USD, no credentials, local configuration or private
      paths in the diff or in bundle output.
- [ ] `python -m compileall -q harness adapters tools examples/mini-15-rounds`.
- [ ] `python tools/redact_corpus.py --check`.
- [ ] New behavior has a deterministic offline test.

## Developer Certificate of Origin

All commits must be signed off:

```
git commit -s -m "description"
```

This adds `Signed-off-by: Name <email>` and certifies DCO 1.1: you authored
the contribution or otherwise have the right to submit it under Apache-2.0.
There is no CLA. Inbound and outbound licenses are both Apache-2.0 for code.

## Scope

Keep product-specific code out of the harness core. No internal service
clients, no privileged budgets, no vendor-only paths. Documentation changes
must preserve the neutral tone and disclosed conflict of interest.
