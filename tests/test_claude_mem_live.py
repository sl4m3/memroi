"""Env-gated live smoke for the claude_mem arm.

Skipped unless ``MEMROI_CLAUDE_MEM_LIVE=1`` and the pinned plugin
install (``CLAUDE_MEM_PLUGIN_ROOT`` or the default cache layout),
``node`` and ``bun`` are present locally. Minimum live evidence:
``prepare()`` on the real worker (pinned plugin files and the npm
tarball pin checked, worker started and health/version verified)
plus one real hook roundtrip — a fresh-session ``SessionStart``
recall, which is the arm's probe read path. Ingest/observer-LLM
behavior is covered offline with fakes and by full live runs; this
smoke exists so a broken local install fails here with a clear
reason instead of mid-run. Never part of the default offline suite.

Chroma is disabled for the smoke: its one-time download is the
runner's prefetch step, not part of worker/hook liveness.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMROI_CLAUDE_MEM_LIVE") != "1",
    reason="live claude_mem smoke requires MEMROI_CLAUDE_MEM_LIVE=1",
)


def _binary_present(command: str) -> bool:
    expanded = Path(command).expanduser()
    if expanded.parent != Path("."):
        return expanded.is_file()
    return shutil.which(command) is not None


def test_live_claude_mem_prepare_and_session_start_roundtrip(
    tmp_path: Path,
) -> None:
    from harness.claude_mem_backend import (
        ClaudeMemBackend,
        validate_claude_mem_config,
    )

    raw = json.loads((ROOT / "configs" / "claude_mem.json").read_text(encoding="utf-8"))
    resolved = validate_claude_mem_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    resolved = dataclasses.replace(
        resolved,
        settings={**dict(resolved.settings), "CLAUDE_MEM_CHROMA_ENABLED": "false"},
    )
    if not Path(resolved.plugin_root).is_dir():
        pytest.skip(
            f"pinned claude-mem install not present: {resolved.plugin_root} "
            "(see docs/CLAUDE_MEM.md Setup)"
        )
    if not _binary_present(resolved.node):
        pytest.skip(f"node binary not present: {resolved.node}")
    if shutil.which("bun") is None:
        pytest.skip("bun not on PATH (claude-mem's bun-runner starts the worker)")

    backend = ClaudeMemBackend(
        resolved,
        scenario_id="live-smoke",
        budget_tokens=4096,
        run_token="live1",
        work_root=tmp_path,
        llm_base_url="http://127.0.0.1:9/v1",
        llm_api_key="live-smoke",
        memory_reasoning_effort=None,
    )
    try:
        backend.prepare()
        memory = backend.recall("live smoke")
        assert backend.stats()["probe_reads"] == 1
        assert memory.diagnostics["backend"] == "claude_mem"
    finally:
        backend.close()
