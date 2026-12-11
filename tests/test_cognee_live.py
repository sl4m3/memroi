"""Env-gated live integration for the cognee arm (plan phase 5).

Skipped unless ``MEMROI_COGNEE_LIVE=1`` and the pinned docker image +
plugin runtime copy are present locally. Runs one real family: seed
two synthetic rounds through the pinned plugin hook entrypoints
against the real local server stack, then a recall-only fork must
surface the seeded marker — and must not surface the
commentary/system markers that no native hook submits. The tool
pair of round 1 is submitted via PostToolUse like in real Codex
life, so its markers may legitimately be recalled and are not
asserted absent. Never part of the default offline suite.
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
    os.environ.get("MEMROI_COGNEE_LIVE") != "1",
    reason="live cognee integration requires MEMROI_COGNEE_LIVE=1",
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


def test_live_cognee_family_seed_and_recall(tmp_path: Path):
    from harness.cognee_backend import CogneeBackend, validate_cognee_config
    from harness.cognee_server import CogneeServer
    from harness.session_action_providers import BudgetGuard

    raw = json.loads((ROOT / "configs" / "cognee.json").read_text(encoding="utf-8"))
    if not os.environ.get("MODEL_API_KEY"):
        provider_raw = json.loads(
            (ROOT / "configs" / "provider.json").read_text(encoding="utf-8")
        )
        token_ref = provider_raw.get("provider_token_file")
        if token_ref:
            raw["llm"]["api_key_token_file"] = str((ROOT / token_ref).resolve())
    resolved = validate_cognee_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    if not _image_present(resolved.image_ref):
        pytest.skip(f"pinned cognee image not present: {resolved.image_ref}")
    if not (resolved.resolved_runtime_path().is_file()):
        pytest.skip(f"pinned python runtime not present: {resolved.runtime}")
    if not (resolved.resolved_entrypoint_path("session_start").is_file()):
        pytest.skip("pinned cognee plugin copy not present")

    server = CogneeServer(
        resolved,
        workdir=tmp_path / "server",
        run_token="live1",
    )
    backend = None
    try:
        server.start()
        server.start_family("E2")
        guard = BudgetGuard(max_calls=100, budget_cap_usd=3.0)
        backend = CogneeBackend(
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
        assert stats["tool_fed"] == 1
        assert stats["extraction_calls"] > 0
        assert stats["metering_complete"] is True
        assert stats["model_downloads_observed"] == 0
        assert stats["foreign_datasets_observed"] == 0
        assert stats["dataset_completed_last"] is True
        memory = backend.recall(
            "What is the project codename and budget ceiling?", probe_id="E2-P1"
        )
        assert memory.item_count >= 1
        assert "BANANA-ANCHOR-913" in memory.text
        assert "COMMENTARY-MARKER-LIVE1" not in memory.text
        # TOOLCALL/TOOLRESULT markers are submitted natively via
        # PostToolUse (round 1 tool pair), so they may be recalled.
        assert "SYSTEM-MARKER-LIVE1" not in memory.text
    finally:
        if backend is not None:
            backend.close()
        server.close()
