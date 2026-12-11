"""Env-gated live integration for the hindsight arm (plan phase 5).

Skipped unless ``MEMROI_HINDSIGHT_LIVE=1`` and the pinned docker
images + plugin runtime copy are present locally. Runs one real
family: seed two synthetic rounds through the pinned plugin hook
entrypoints against the real local server stack, then a reflect
fork must surface the seeded marker. The transcript is fed natively
(commentary/tool rows included): the plugin itself retains
commentary texts and compact tool action lines, but never reads
tool outputs, so the tool-result marker must not surface.
Never part of the default offline suite.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMROI_HINDSIGHT_LIVE") != "1",
    reason="live hindsight integration requires MEMROI_HINDSIGHT_LIVE=1",
)


def _image_present(ref: str) -> bool:
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", ref],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def test_live_hindsight_family_seed_and_recall(tmp_path: Path):
    from harness.hindsight_backend import (
        HindsightBackend,
        validate_hindsight_config,
    )
    from harness.hindsight_server import HindsightServer
    from harness.session_action_providers import BudgetGuard

    raw = json.loads((ROOT / "configs" / "hindsight.json").read_text(encoding="utf-8"))
    if not os.environ.get("MODEL_API_KEY"):
        # Same token-file ref the runner resolves from provider.json.
        provider_raw = json.loads(
            (ROOT / "configs" / "provider.json").read_text(encoding="utf-8")
        )
        token_ref = provider_raw.get("provider_token_file")
        if token_ref:
            raw["llm"]["api_key_token_file"] = str((ROOT / token_ref).resolve())
    resolved = validate_hindsight_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    if not _image_present(resolved.image_ref):
        pytest.skip(f"pinned hindsight image not present: {resolved.image_ref}")
    if not _image_present(resolved.database_ref):
        pytest.skip(f"pinned database image not present: {resolved.database_ref}")
    if not (resolved.resolved_node_path().is_file()):
        pytest.skip(f"pinned node not present: {resolved.node}")

    server = HindsightServer(
        resolved,
        workdir=tmp_path / "server",
        run_token="live1",
    )
    backend = None
    try:
        server.start()
        server.start_family("E2")
        guard = BudgetGuard(max_calls=100, budget_cap_usd=3.0)
        backend = HindsightBackend(
            resolved,
            scenario_id="E2",
            workdir=tmp_path / "work",
            budget_tokens=4096,
            top_k=8,
            server=server,
            run_token="live1",
            run_counter={"rounds": 0},
            run_lock=threading.Lock(),
            guard=guard,
        )
        backend.prepare()
        backend.ingest_rounds(
            [
                {
                    "round_id": "E2-r1",
                    "messages": [
                        {"role": "system", "content": "SYSTEM-MARKER-LIVE1"},
                        {
                            "role": "user",
                            "content": "My project codename is BANANA-ANCHOR-913.",
                        },
                        {
                            "role": "assistant",
                            "content": "COMMENTARY-MARKER-LIVE1 noting it.",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "exec_command",
                                        "arguments": json.dumps(
                                            {"cmd": "echo TOOLCALL-MARKER-LIVE1"}
                                        ),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "c1",
                            "content": "TOOLRESULT-MARKER-LIVE1 output",
                        },
                        {
                            "role": "assistant",
                            "content": "Noted codename BANANA-ANCHOR-913.",
                        },
                    ],
                },
                {
                    "round_id": "E2-r2",
                    "messages": [
                        {
                            "role": "user",
                            "content": "The budget ceiling is 4180 dollars.",
                        },
                        {
                            "role": "assistant",
                            "content": "Budget ceiling recorded: 4180 dollars.",
                        },
                    ],
                },
            ]
        )
        stats = backend.stats()
        assert stats["captures"] == 2
        assert stats["tool_fed"] == 2
        assert stats["extraction_calls"] > 0
        assert stats["metering_complete"] is True
        assert stats["seeding_operations_observed"] == 0
        # Native feeding: commentary and tool rows reach the plugin
        # transcript file verbatim (system roles are not rendered).
        transcript_text = backend._transcript_path.read_text(encoding="utf-8")
        assert "COMMENTARY-MARKER-LIVE1" in transcript_text
        assert "TOOLCALL-MARKER-LIVE1" in transcript_text
        assert "TOOLRESULT-MARKER-LIVE1" in transcript_text
        assert "SYSTEM-MARKER-LIVE1" not in transcript_text
        memory = backend.recall(
            "What is the project codename and budget ceiling?", probe_id="E2-P1"
        )
        assert memory.item_count >= 1
        assert "BANANA-ANCHOR-913" in memory.text
        # Product-side: the pinned plugin never reads tool outputs,
        # so the tool-result marker cannot be retained or recalled.
        assert "TOOLRESULT-MARKER-LIVE1" not in memory.text
        assert "SYSTEM-MARKER-LIVE1" not in memory.text
    finally:
        if backend is not None:
            backend.close()
        server.close()
