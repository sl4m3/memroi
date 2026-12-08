"""MemROI harness — Codex-style action-task session baselines.

Public modules: ``session_action_baselines`` (protocol, backends,
scoring, bundles), ``session_action_providers`` (offline mock and
live Chat Completions provider, budget guard, quota limiter),
``session_schema`` (sessions.json schema v3), and ``schema``
(corpus validation utilities used by the data tools).
"""

__all__ = [
    "schema",
    "session_action_baselines",
    "session_action_providers",
    "session_schema",
]
