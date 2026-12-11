"""Published data directories must be internally consistent."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.data_integrity import (  # noqa: E402
    check_data_dir,
    corpus_digest,
    refresh_corpus_digest,
)

DATA_DIRS = (
    ROOT / "data" / "memory-lifecycle-2026-11-22",
    ROOT / "examples" / "mini-15-rounds",
)


@pytest.mark.parametrize("data_dir", DATA_DIRS, ids=lambda p: p.name)
def test_shipped_data_is_consistent(data_dir):
    errors = check_data_dir(data_dir)
    assert not errors, (
        "\n".join(errors)
        + "\nAfter an intentional corpus edit run: python tools/check_data.py --fix-digest"
    )


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(DATA_DIRS[1], target)
    return target


def _edit(path: Path, change) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_corpus_edit_without_digest_refresh_is_caught(tmp_path):
    data = _copy(tmp_path)
    _edit(data / "corpus.json", lambda c: c.update(status="edited"))
    errors = check_data_dir(data)
    assert any(e.startswith("corpus.sha256") for e in errors)
    digest = refresh_corpus_digest(data)
    assert check_data_dir(data) == []
    corpus = json.loads((data / "corpus.json").read_text(encoding="utf-8"))
    assert corpus["sha256"] == digest == corpus_digest(corpus)


def test_missing_rubric_probe_and_bad_checkpoint_are_caught(tmp_path):
    data = _copy(tmp_path)
    _edit(data / "rubric.json", lambda r: r["probes"].pop())

    def break_checkpoint(sessions):
        sessions["scenarios"][0]["checkpoints"][0]["message_count"] = 10**6

    _edit(data / "sessions.json", break_checkpoint)
    errors = "\n".join(check_data_dir(data))
    assert "rubric.json lacks probes" in errors
    assert "out of range" in errors


def test_orphan_tool_message_is_caught(tmp_path):
    data = _copy(tmp_path)

    def orphan(sessions):
        sessions["scenarios"][0]["messages"].insert(
            0, {"role": "tool", "tool_call_id": "call_missing", "content": "x"}
        )
        meta = sessions["scenarios"][0].get("meta")
        if isinstance(meta, list):
            meta.insert(0, {})

    _edit(data / "sessions.json", orphan)
    assert any("unknown tool call" in e for e in check_data_dir(data))
