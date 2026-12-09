"""Global benchmark retention policy: one constant for every arm.

Retention invariant (benchmark evidence): a live benchmark run counts
as evidence only as a *complete* run with all traces preserved. Full
run traces — every arm's work directories (probe stores, spool and
transcripts, server homes, telemetry and logs) — are retained after
every run, on success and on error alike; a produced bundle is a
summary of the run, not its sole evidence.

``KEEP_STORE_DEFAULT`` is the single source of truth for that policy.
Every stored-trace arm (``Mem0OssBackend``, ``LedgerMindBackend``,
``LedgerMindLocalServer``) imports it and derives its ``close()``
retention solely from it. There is deliberately no per-arm or
per-instance retention knob, and the shipped runner
(``tools/run_session_baselines.py``) never passes or overrides
retention per arm — shipped behaviour cannot diverge between arms.
Changing the policy means changing this one constant.

Baseline arms without an on-disk store (``no_memory``,
``raw_history``, and ``sqlite_fts5`` whose index is an in-memory
``:memory:`` database) have no filesystem trace for ``close()`` to
retain or delete; their evidence is the runner-written trace JSON,
which no arm deletes.
"""

from __future__ import annotations

KEEP_STORE_DEFAULT = "always"
