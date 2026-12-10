"""Env-gated live integration for the reme arm (plan §8).

Skipped unless ``MEMROI_REME_LIVE=1`` and the pinned docker image is
present locally. Runs one real family: seed two synthetic rounds
through the native hook script against a real container, then recall
must surface the seeded marker. This is the phase-6 smoke gate in
miniature; it is never part of the default offline suite.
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
    os.environ.get("MEMROI_REME_LIVE") != "1",
    reason="live reme integration requires MEMROI_REME_LIVE=1",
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


def test_live_reme_family_seed_and_recall(tmp_path: Path):
    from harness.reme_backend import RemeBackend, validate_reme_config
    from harness.reme_server import RemeShardServer
    from harness.session_action_providers import BudgetGuard

    raw = json.loads((ROOT / "configs" / "reme.json").read_text(encoding="utf-8"))
    resolved = validate_reme_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    if not _image_present(resolved.image_ref):
        pytest.skip(f"pinned reme image not present: {resolved.image_ref}")

    server = RemeShardServer(
        resolved,
        shard_index=0,
        workdir=tmp_path / "shard-0",
        run_token="live1",
    )
    backend = None
    try:
        server.start()
        server.start_family("E2")
        guard = BudgetGuard(max_calls=100, budget_cap_usd=3.0)
        backend = RemeBackend(
            resolved,
            scenario_id="E2",
            workdir=tmp_path / "shard-0",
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
                        {
                            "role": "user",
                            "content": "My project codename is BANANA-ANCHOR-913.",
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
        assert stats["extraction_calls"] > 0
        memory = backend.recall(
            "What is the project codename and budget ceiling?", probe_id="E2-P1"
        )
        assert memory.item_count >= 1
        assert "BANANA-ANCHOR-913" in memory.text
    finally:
        if backend is not None:
            backend.close()
        server.close()
