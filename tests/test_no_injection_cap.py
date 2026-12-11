"""Memory arms run with no benchmark injection cap (owner rule, 2026-12-11).

Each memory injects what it delivers under its own developer limits; only
the sqlite_fts5 baseline keeps ``memory_injection_budget_tokens``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import claude_mem_backend as cmb  # noqa: E402
from harness import hindsight_backend as hb  # noqa: E402
from harness import memobase_backend as mbb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness import supermemory_backend as smb  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402


def test_memory_arms_get_no_benchmark_cap():
    assert runner.MEMORY_ARM_INJECTION_BUDGET is None
    # The FTS5 baseline keeps its 4096-token cap.
    assert runner.DEFAULTS["memory_injection_budget_tokens"] == 4096


def test_pack_without_limit_keeps_every_item():
    chunks = ["word " * 3000, "word " * 3000]
    text, tokens, truncated, omitted, kept = sab.pack_complete_context(chunks, None)
    assert kept == [0, 1] and omitted == 0 and truncated is False
    assert tokens > 4096


def test_claude_mem_without_limit_keeps_all_lines():
    items = [f"line {i} " + "x " * 400 for i in range(20)]
    selected, omitted = cmb._select_newest_lines(items, None)
    assert selected == list(range(20)) and omitted == 0


def test_hindsight_reflect_answer_is_not_clipped_without_limit():
    text = "fact " * 6000
    out, tokens, clipped = hb._clip_to_budget(text, None)
    assert out == text and clipped is False and tokens > 4096


def test_supermemory_blocks_unchanged_without_limit():
    blocks = ["<a>\n- ◪ " + "x " * 3000 + "\n</a>", "<b>\n- ◪ y\n</b>"]
    out, dropped = smb.fit_blocks_by_item(blocks, None)
    assert out == blocks and dropped == 0


def test_memobase_uses_its_own_1000_token_default_and_no_clip():
    text = "\n".join(["profile line " + "z " * 200] * 30)
    assert mbb.fit_context(text, None) == (text, sab.token_count(text), False, 0)
    assert mbb.MEMOBASE_CONTEXT_MAX_TOKEN_SIZE == 1000


def _manifest(*, arm=None, **config):
    return sab.build_manifest(
        config=config,
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={},
        derived=False,
        arm=arm,
    )


def test_manifest_records_no_cap_for_memory_arm_bundles():
    # Only sqlite_fts5 packs under memory_injection_budget_tokens; a
    # memory bundle (and the raw_history/no_memory baselines) must not
    # claim that cap in its manifest.
    for arm in ("mem0_oss", "claude_mem", "graphiti", "raw_history", "no_memory"):
        manifest = _manifest(arm=arm, arms=[arm], memory_injection_budget_tokens=4096)
        assert manifest["memory_injection_token_budget_tokens"] is None
        assert manifest["memory_injection_token_budget_tokens_by_arm"] == {arm: None}


def test_manifest_records_fts5_cap_for_sqlite_bundle():
    manifest = _manifest(
        arm="sqlite_fts5", arms=["sqlite_fts5"], memory_injection_budget_tokens=4096
    )
    assert manifest["memory_injection_token_budget_tokens"] == 4096
    assert manifest["memory_injection_token_budget_tokens_by_arm"] == {
        "sqlite_fts5": 4096
    }
    # The recorded value is the configured cap, not a hardcoded default.
    custom = _manifest(
        arm="sqlite_fts5", arms=["sqlite_fts5"], memory_injection_budget_tokens=8192
    )
    assert custom["memory_injection_token_budget_tokens"] == 8192


def test_manifest_multi_arm_run_uses_per_arm_map():
    config = {
        "arms": ["sqlite_fts5", "mem0_oss", "raw_history"],
        "memory_injection_budget_tokens": 4096,
    }
    # Without a bundle arm the scalar stays null (no single cap applied
    # to every bundle); the per-arm map is authoritative.
    bare = _manifest(**config)
    assert bare["memory_injection_token_budget_tokens"] is None
    assert bare["memory_injection_token_budget_tokens_by_arm"] == {
        "sqlite_fts5": 4096,
        "mem0_oss": None,
        "raw_history": None,
    }
    # With the bundle arm (how the runner builds per-arm bundles) the
    # scalar is that bundle's actually applied cap.
    assert (
        _manifest(arm="mem0_oss", **config)["memory_injection_token_budget_tokens"]
        is None
    )
    assert (
        _manifest(arm="sqlite_fts5", **config)["memory_injection_token_budget_tokens"]
        == 4096
    )
