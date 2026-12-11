"""Real recorded message times reach every arm (not the run's wall clock)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_session_baselines as runner

from harness import session_action_baselines as sab
from harness.codex_transcript import (
    REAL_TIME_STEP,
    first_segment_timestamp,
    render_codex_rollout,
)

REAL = ROOT / "data" / "memory-lifecycle-2026-11-22"
CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


def _epoch(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _real_jobs(tmp_path: Path) -> list[dict]:
    config = runner.load_config(CONFIG)
    config.update(
        corpus=str(REAL / "corpus.json"),
        sessions=str(REAL / "sessions.json"),
        rubric=str(REAL / "rubric.json"),
        out_dir=str(tmp_path),
        scenarios=None,
    )
    jobs, _, _ = runner.build_jobs(config)
    return jobs


def test_jobs_carry_the_corpus_source_time_of_every_message(tmp_path: Path) -> None:
    corpus = json.loads((REAL / "corpus.json").read_text(encoding="utf-8"))
    sessions = json.loads((REAL / "sessions.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in sessions["scenarios"]}
    jobs = _real_jobs(tmp_path)
    for job in jobs:
        meta = by_id[job["scenario_id"]]["meta"]
        assert job["messages"], job["probe_id"]
        for index, message in enumerate(job["messages"]):
            source = corpus["sources"][str(meta[index]["source_key"])]
            assert message["timestamp"] == float(source["timestamp"])
    # The history spans weeks of real work, not seconds of a benchmark run.
    first = min(m["timestamp"] for job in jobs for m in job["messages"])
    last = max(m["timestamp"] for job in jobs for m in job["messages"])
    assert last - first > 7 * 24 * 3600


def test_message_without_source_time_is_left_alone() -> None:
    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}]}
    sources = {"1": {"timestamp": 100.5}, "2": {"role": "user"}}
    out = sab.attach_source_timestamps(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        scenario,
        sources,
    )
    assert out[0]["timestamp"] == 100.5
    assert "timestamp" not in out[1]


def test_iso_string_source_timestamps_are_parsed_to_epoch() -> None:
    # Mini-corpus style: every source timestamp is an ISO string, not epoch.
    scenario = {"meta": [{"source_key": str(i)} for i in range(1, 7)]}
    sources = {
        "1": {"timestamp": "2026-11-22T10:01:00Z"},
        "2": {"timestamp": "2026-11-22T10:02:00Z"},
        # Naive ISO is treated as UTC, offsets are honoured.
        "3": {"timestamp": "2026-11-22T10:03:00"},
        "4": {"timestamp": "2026-11-22T12:04:00+02:00"},
        # Unparsable / non-numeric, non-string values keep the old fallback:
        # the message is returned unchanged, nothing is invented.
        "5": {"timestamp": "not-a-timestamp"},
        "6": {"timestamp": True},
    }
    out = sab.attach_source_timestamps(
        [{"role": "user", "content": str(i)} for i in range(6)],
        scenario,
        sources,
    )
    assert out[0]["timestamp"] == _epoch("2026-11-22T10:01:00Z")
    assert out[1]["timestamp"] == _epoch("2026-11-22T10:02:00Z")
    assert out[2]["timestamp"] == _epoch("2026-11-22T10:03:00Z")
    assert out[3]["timestamp"] == _epoch("2026-11-22T10:04:00Z")
    assert [m["timestamp"] for m in out[:4]] == sorted(m["timestamp"] for m in out[:4])
    assert "timestamp" not in out[4]
    assert "timestamp" not in out[5]


def test_iso_string_timestamps_keep_renderer_monotonic() -> None:
    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}, {"source_key": "3"}]}
    sources = {
        "1": {"timestamp": "2026-11-22T10:01:00Z"},
        "2": {"timestamp": "2026-11-22T10:02:00Z"},
        "3": {"timestamp": "2026-11-22T10:03:00Z"},
    }
    messages = sab.attach_source_timestamps(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ],
        scenario,
        sources,
    )
    rendered = render_codex_rollout(messages, turn_id="t", session_id="s", base_ts=9e9)
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert rendered.real_time is True
    assert stamps == sorted(stamps)
    assert abs(stamps[0] - _epoch("2026-11-22T10:01:00Z")) < 1e-6
    assert all(s < _epoch("2026-11-22T10:04:00Z") for s in stamps)


def test_raw_history_shows_time_and_fts5_shows_but_does_not_index_it() -> None:
    messages = [
        {"role": "user", "content": "deploy the pipeline", "timestamp": 1782176775.4},
        {
            "role": "assistant",
            "content": "pipeline deployed",
            "timestamp": 1782176800.0,
        },
    ]
    raw = sab.RawHistoryBackend(messages, context_budget_tokens=10_000).recall("x")
    payload = json.loads(raw.text)["raw_history"]
    # Fractional source times keep their microseconds (1782176775.4).
    assert payload[0]["time"] == "2026-06-23T01:06:15.400000Z"
    assert payload[1]["time"] == "2026-06-23T01:06:40Z"
    assert "timestamp" not in payload[0]

    backend = sab.FTS5Backend(messages, top_k=8, budget=4096)
    try:
        hit = backend.recall("pipeline")
        assert "[#0 2026-06-23T01:06:15.400000Z]" in hit.text
        # Date tokens are not searchable: the time column is UNINDEXED.
        assert backend.recall("2026").item_count == 0
    finally:
        backend.close()


def test_iso_utc_keeps_microsecond_differences_within_one_second() -> None:
    early = sab.iso_utc(1700000000.123456)
    late = sab.iso_utc(1700000000.654321)
    assert early != late
    assert early.endswith(".123456Z")
    assert late.endswith(".654321Z")
    assert early < late
    # Integral source times render exactly as before (no fraction).
    assert "." not in sab.iso_utc(1700000000.0)
    assert sab.iso_utc(1700000000) == sab.iso_utc(1700000000.0)

    scenario = {"meta": [{"source_key": "1"}, {"source_key": "2"}]}
    sources = {
        "1": {"timestamp": 1700000000.123456},
        "2": {"timestamp": 1700000000.654321},
    }
    messages = sab.attach_source_timestamps(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        scenario,
        sources,
    )
    assert messages[0]["timestamp"] == 1700000000.123456
    assert messages[1]["timestamp"] == 1700000000.654321
    projected = [sab.project_event(m)["time"] for m in messages]
    assert projected[0].endswith(".123456Z")
    assert projected[1].endswith(".654321Z")
    assert projected == sorted(projected)


def test_renderer_stamps_rows_at_real_message_times_monotonically() -> None:
    messages = [
        {"role": "user", "content": "start", "timestamp": 1000.0},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "run", "arguments": "{}"}}
            ],
            "timestamp": 1060.0,
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok", "timestamp": 1061.0},
        # Out-of-order source time is clamped forward, never backwards.
        {"role": "assistant", "content": "done", "timestamp": 1050.0},
    ]
    rendered = render_codex_rollout(messages, turn_id="t", session_id="s", base_ts=9e9)
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert rendered.real_time is True
    assert abs(stamps[0] - 1000.0) < 1e-6  # session starts at the first message
    assert stamps == sorted(stamps)
    assert len(set(stamps)) == len(stamps)
    assert any(abs(s - 1060.0) < 1e-6 for s in stamps)
    assert all(s < 1062.0 for s in stamps)  # base_ts (run clock) is ignored
    assert abs(rendered.last_ts - stamps[-1]) < 1e-6

    floored = render_codex_rollout(
        messages, turn_id="t", session_id="s", floor_ts=5000.0
    )
    assert _epoch(floored.records[0]["timestamp"]) >= 5000.0 + REAL_TIME_STEP - 1e-6


def test_renderer_without_times_keeps_logical_ticks() -> None:
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    rendered = render_codex_rollout(messages, turn_id="t", session_id="s", base_ts=10.0)
    assert rendered.real_time is False
    stamps = [_epoch(row["timestamp"]) for row in rendered.records]
    assert stamps == [10.0 + i for i in range(len(stamps))]


def test_first_segment_timestamp_reads_records_and_bare_lists() -> None:
    assert first_segment_timestamp([]) is None
    assert first_segment_timestamp([[{"role": "user"}]]) is None
    assert (
        first_segment_timestamp(
            [{"messages": [{"role": "user", "timestamp": 7.0}]}, [{"timestamp": 3.0}]]
        )
        == 7.0
    )
