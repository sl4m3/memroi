"""Cross-arm run summary: accuracy, cost, cost per correct answer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.run_summary import render_table, summarize_run  # noqa: E402
from tools import summarize_run as cli  # noqa: E402


def _metrics(arm, passed, correct, cost, status="not_applicable", **extra):
    statuses = {
        f"P{i}": {"a": "correct" if i < correct else "incorrect", "b": "incorrect"}
        for i in range(4)
    }
    payload = {
        "arm": arm,
        "probes_total": 4,
        "probes_passed": passed,
        "fields_correct": correct,
        "field_statuses": statuses,
        "costs": {"cost_usd": cost, "memory_cost_status": status},
        "tokens": {"agent": 1000},
        "memory_injection_tokens": 50,
        "provider_calls": 10,
    }
    payload.update(extra)
    return payload


def _write(run_dir: Path, *rows) -> Path:
    for row in rows:
        target = run_dir / row["arm"]
        target.mkdir(parents=True)
        (target / "metrics.json").write_text(json.dumps(row), encoding="utf-8")
    return run_dir


def test_summary_compares_cost_and_accuracy_with_raw_history(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics("sqlite_fts5", 1, 2, 0.5),
        _metrics("mem0_oss", 2, 3, 0.4, status="unmetered_calls_capped"),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    raw, fts, mem0 = rows["raw_history"], rows["sqlite_fts5"], rows["mem0_oss"]
    assert raw["fields_total"] == 8 and raw["field_accuracy"] == 0.375
    assert raw["cost_per_passed_probe_usd"] == 1.0
    assert fts["vs_raw_history"] == {
        "field_accuracy_delta": -0.125,
        "probes_passed_delta": -1,
        "cost_ratio": 0.25,
        "comparable": True,
    }
    # mem0's extraction calls are not priced: cheaper-looking, not comparable.
    assert mem0["cost_complete"] is False
    assert mem0["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "0.20*" in table and "lower bound" in table


def test_roi_counts_agent_cost_only(tmp_path):
    judged = _metrics("raw_history", 2, 4, 2.0)
    judged["costs"] = {
        "cost_usd": 2.0,
        "cost_agent_usd": 1.0,
        "cost_judge_usd": 1.0,
        "memory_cost_status": "not_applicable",
    }
    arm = _metrics("sqlite_fts5", 1, 2, 0.9)
    arm["costs"] = {
        "cost_usd": 0.9,
        "cost_agent_usd": 0.3,
        "cost_judge_usd": 0.6,
        "memory_cost_status": "not_applicable",
    }
    summary = summarize_run(_write(tmp_path / "run", judged, arm))
    rows = {row["arm"]: row for row in summary["arms"]}
    # $/probe and $/field use the agent share only (1.0 / 0.3), never
    # the guard total that also settles the judge.
    assert rows["raw_history"]["cost_per_passed_probe_usd"] == 0.5
    assert rows["raw_history"]["cost_per_correct_field_usd"] == 0.25
    assert rows["sqlite_fts5"]["cost_per_passed_probe_usd"] == 0.3
    assert rows["sqlite_fts5"]["cost_per_correct_field_usd"] == 0.15
    assert rows["sqlite_fts5"]["cost_agent_usd"] == 0.3
    assert rows["sqlite_fts5"]["cost_judge_usd"] == 0.6
    assert rows["sqlite_fts5"]["vs_raw_history"]["cost_ratio"] == 0.3


def test_roi_legacy_metrics_without_agent_split(tmp_path):
    # Pre-split bundles: agent share falls back to total minus judge.
    legacy = _metrics("no_memory", 1, 2, 1.0, judge={"cost_usd": 0.25})
    row = summarize_run(_write(tmp_path / "run", legacy))["arms"][0]
    assert row["cost_agent_usd"] == 0.75
    assert row["cost_judge_usd"] == 0.25
    assert row["cost_per_passed_probe_usd"] == 0.75
    assert row["cost_per_correct_field_usd"] == 0.375


def test_zero_passes_has_no_cost_per_answer(tmp_path):
    run_dir = _write(tmp_path / "run", _metrics("no_memory", 0, 0, 1.0))
    row = summarize_run(run_dir)["arms"][0]
    assert row["cost_per_passed_probe_usd"] is None
    assert row["cost_per_correct_field_usd"] is None
    assert "vs_raw_history" not in row


def test_incomplete_ledgermind_metering_is_flagged(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics(
            "ledgermind",
            1,
            1,
            1.0,
            status="metered_gateway_jev_telemetry",
            memory_extraction={"metering_complete": False},
        ),
    )
    assert summarize_run(run_dir)["arms"][0]["cost_complete"] is False


def test_incomplete_metered_proxy_metering_is_flagged(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics(
            "reme",
            1,
            1,
            1.0,
            status="metered_proxy",
            memory_extraction={"metering_complete": False},
        ),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    reme = rows["reme"]
    assert reme["memory_cost_status"] == "metered_proxy_incomplete"
    assert reme["cost_complete"] is False
    assert reme["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "0.50*" in table and "lower bound" in table


def test_complete_langmem_metering_is_comparable(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics(
            "langmem",
            1,
            2,
            0.4,
            status="metered_generation_gate",
            memory_extraction={"metering_complete": True},
        ),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    langmem = rows["langmem"]
    assert langmem["memory_cost_status"] == "metered_generation_gate"
    assert langmem["cost_complete"] is True
    assert langmem["vs_raw_history"]["comparable"] is True
    assert langmem["vs_raw_history"]["cost_ratio"] == 0.2


def test_incomplete_langmem_metering_is_a_lower_bound(tmp_path):
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 2, 3, 2.0),
        _metrics(
            "langmem",
            1,
            2,
            0.4,
            status="metered_generation_gate",
            memory_extraction={"metering_complete": False},
        ),
    )
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    langmem = rows["langmem"]
    assert langmem["memory_cost_status"] == "metered_generation_gate_incomplete"
    assert langmem["cost_complete"] is False
    assert langmem["vs_raw_history"]["comparable"] is False
    table = render_table(summary)
    assert "0.20*" in table and "lower bound" in table


def test_missing_metering_complete_is_flagged_fail_closed(tmp_path):
    for index, status in enumerate(
        ("metered_proxy", "metered_gateway_jev_telemetry", "metered_generation_gate")
    ):
        run_dir = _write(
            tmp_path / f"run{index}",
            _metrics("ledgermind", 1, 1, 1.0, status=status),
        )
        row = summarize_run(run_dir)["arms"][0]
        assert row["memory_cost_status"] == f"{status}_incomplete"
        assert row["cost_complete"] is False


def test_cli_writes_summary_json(tmp_path, capsys):
    run_dir = _write(tmp_path / "run", _metrics("raw_history", 1, 1, 1.0))
    assert cli.main([str(run_dir)]) == 0
    written = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert written["reference_arm"] == "raw_history"
    assert "raw_history" in capsys.readouterr().out


def _memory_stats(calls, prompt, cached, *, prefix="extraction"):
    return {
        f"{prefix}_calls": calls,
        f"{prefix}_prompt_tokens": prompt,
        f"{prefix}_cached_tokens": cached,
        "metering_complete": True,
    }


def test_warm_provider_cache_on_memory_calls_is_marked(tmp_path):
    # v5 mem0 rerun: 77 calls, 794435 prompt tokens, 776164 cached.
    warm = _metrics(
        "mem0_oss",
        2,
        3,
        0.4,
        status="metered_generation_gate",
        memory_extraction=_memory_stats(77, 794435, 776164),
    )
    # v5 ReMe: 974 calls, ~1500 uncached tokens per call.
    cold = _metrics(
        "reme",
        2,
        3,
        0.5,
        status="metered_proxy",
        memory_extraction=_memory_stats(974, 3963702, 2491952),
    )
    run_dir = _write(tmp_path / "run", _metrics("raw_history", 2, 3, 2.0), warm, cold)
    summary = summarize_run(run_dir)
    rows = {row["arm"]: row for row in summary["arms"]}
    assert rows["mem0_oss"]["memory_cache_warm"] is True
    assert rows["mem0_oss"]["memory_cache"]["uncached_tokens_per_call"] == 237.3
    assert rows["mem0_oss"]["cost_complete"] is True
    assert rows["mem0_oss"]["vs_raw_history"]["comparable"] is False
    assert rows["reme"]["memory_cache_warm"] is False
    assert rows["reme"]["vs_raw_history"]["comparable"] is True
    assert rows["raw_history"]["memory_cache"] is None
    table = render_table(summary)
    assert "0.4000w" in table and "warm provider cache" in table


def test_ledgermind_cache_check_reads_core_gateway_money_calls():
    from harness.run_summary import memory_cache_check, memory_cache_warning

    stats = _memory_stats(5934, 4032323, 0)
    stats.update(_memory_stats(879, 2860975, 2023324, prefix="core_gateway"))
    metrics = _metrics("ledgermind", 1, 1, 1.0, memory_extraction=stats)
    check = memory_cache_check(metrics)
    assert check["source"] == "ledgermind core gateway"
    assert check["calls"] == 879 and check["warm"] is False
    assert memory_cache_warning(metrics) is None


def test_cache_check_claims_nothing_without_cached_counts():
    from harness.run_summary import memory_cache_check

    no_cached = {"extraction_calls": 10, "extraction_prompt_tokens": 1000}
    assert memory_cache_check(_metrics("claude_mem", 1, 1, 1.0)) is None
    assert (
        memory_cache_check(
            _metrics("claude_mem", 1, 1, 1.0, memory_extraction=no_cached)
        )
        is None
    )


def test_cache_check_rejects_invalid_counters_without_raising(tmp_path):
    from harness.run_summary import memory_cache_check

    base = _memory_stats(77, 794435, 776164)
    bad_variants = [
        {**base, "extraction_cached_tokens": "776164"},
        {**base, "extraction_calls": "77"},
        {**base, "extraction_prompt_tokens": 794435.0},
        {**base, "extraction_cached_tokens": True},
        {**base, "extraction_calls": False},
        {**base, "extraction_cached_tokens": -1},
        {**base, "extraction_prompt_tokens": -5},
        {**base, "extraction_cached_tokens": None},
    ]
    for stats in bad_variants:
        metrics = _metrics("mem0_oss", 1, 1, 1.0, memory_extraction=stats)
        assert memory_cache_check(metrics) is None, stats
    # A hand-edited bundle with a string counter must not crash the summary.
    run_dir = _write(
        tmp_path / "run",
        _metrics("raw_history", 1, 1, 2.0),
        _metrics("mem0_oss", 1, 1, 1.0, memory_extraction=bad_variants[0]),
    )
    rows = {row["arm"]: row for row in summarize_run(run_dir)["arms"]}
    assert rows["mem0_oss"]["memory_cache"] is None
    assert rows["mem0_oss"]["memory_cache_warm"] is False


def test_cache_check_clamps_cached_above_prompt():
    from harness.run_summary import memory_cache_check

    metrics = _metrics(
        "mem0_oss", 1, 1, 1.0, memory_extraction=_memory_stats(10, 1000, 1500)
    )
    check = memory_cache_check(metrics)
    assert check["cached_tokens"] == 1000
    assert check["cached_share"] == 1.0
    assert check["warm"] is True


def test_non_ledgermind_arm_ignores_core_gateway_counters():
    from harness.run_summary import memory_cache_check

    # Warm-looking core_gateway counters alone claim nothing for other arms.
    only_core = _memory_stats(77, 794435, 776164, prefix="core_gateway")
    metrics = _metrics("reme", 1, 1, 1.0, memory_extraction=only_core)
    assert memory_cache_check(metrics) is None
    # With both, the extraction counters (cold ReMe v5) are the ones read.
    both = _memory_stats(974, 3963702, 2491952)
    both.update(only_core)
    check = memory_cache_check(_metrics("reme", 1, 1, 1.0, memory_extraction=both))
    assert check["source"] == "memory extraction"
    assert check["calls"] == 974 and check["warm"] is False


def test_warm_requires_at_least_half_cached():
    from harness.run_summary import memory_cache_check

    def check(calls, prompt, cached):
        return memory_cache_check(
            _metrics(
                "mem0_oss",
                1,
                1,
                1.0,
                memory_extraction=_memory_stats(calls, prompt, cached),
            )
        )

    # Small prompts, nothing cached: <512/call alone is not warm.
    small = check(10, 1000, 0)
    assert small["uncached_tokens_per_call"] == 100.0
    assert small["warm"] is False
    # Just under half cached is not warm even below the token floor.
    assert check(10, 10000, 4999)["warm"] is False
    # Exactly half cached and below the floor is warm.
    assert check(10, 10000, 5000)["warm"] is True
    # The v5 mem0 case (97.7% cached, 237/call) stays warm.
    assert check(77, 794435, 776164)["warm"] is True
