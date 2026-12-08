# Third-party notices

No third-party source is vendored into this repository. The Python
harness uses only the standard library and has no runtime
dependency.

| Component | Role | License | Notes |
|---|---|---|---|
| LedgerMind benchmark action-task protocol | Observed wire/scoring contract for the session-baselines contour | Not a code dependency | **Protocol-compatible reimplementation** by the owner of `ledgermind-platform` in `harness/session_action_baselines.py` and `harness/session_action_providers.py`: independently written from the observable contract, no source code copied, no license transferred, no runtime import of `ledgermind_lab`. Lab code is marked all-rights-reserved/private; compatibility is claimed only for the public message and scoring format |
| Python 3.10+ standard library | Harness core | PSF License | `json`, `hashlib`, `decimal`, `urllib`, `argparse`, `sqlite3` |

The published real corpus is not a third-party dependency; its
provenance and consent basis are in `DATA_PROVENANCE.md`. Historical
releases referenced external memory services (Mem0, ReMe, Cognee,
Hindsight, Zep, Supermemory, Claude-Mem, LedgerMind service) —
those integrations were removed in the single-path consolidation
and are not part of this codebase; their notices remain in git
history at the v0.3.0 tag.
