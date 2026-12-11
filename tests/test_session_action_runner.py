"""Offline integration tests for the session-baselines runner."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetExceeded,
    BudgetGuard,
    ProviderContextLengthError,
    RecordingMockProvider,
    create_chat_provider,
    is_context_length_error,
)
from tools import run_session_baselines as runner  # noqa: E402

CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
BUNDLE_FILES = ("manifest.json", "metrics.json", "probes.jsonl", "calls.jsonl")
FROZEN_HASHES = {
    "data/memory-lifecycle-2026-11-22/corpus.json": "414d91372036239051299ccbb37ccc6394627ff1c401f991428a0dfa85436d35",
    "data/memory-lifecycle-2026-11-22/sessions.json": "893710ce632bb31100092b125accfba9bc2e939692566ed86b0d4935c9b22a2b",
    "data/memory-lifecycle-2026-11-22/rubric.json": "c4cd8540c9202b4111965e802dcef5b115c9c4d5b7fd1a91bf7857f73c5120c3",
    "examples/mini-15-rounds/corpus.json": "f1bf08f5ff856595008b52a2b474ea994b856f43d09b6bb6bfbd8ad4c3f961b3",
    "examples/mini-15-rounds/sessions.json": "640be7b395f1d1662e96fbc4d2ee125e4e943853ab37cc520ca386a607553248",
    "examples/mini-15-rounds/rubric.json": "f61160c27a529a9e510e217cf32442111738dbf1b940e7120b621db82868311d",
}


def config_for(tmp_path: Path, **overrides: object) -> dict:
    config = runner.load_config(CONFIG)
    # The shipped mini.json is a live all-arms config; this suite drives
    # the offline recording-mock contour, so trim it back to the legacy
    # offline base in memory (callers override arms/workers as needed).
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        name="mini-session-actions",
        arms=list(runner.LEGACY_ARMS),
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    config.pop("_mem0_config", None)
    config.pop("_ledgermind_config", None)
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config["ledgermind_file"] = None
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind_hook_sha256"] = ""
    config["ledgermind_core_sha256"] = ""
    config["ledgermind"] = {}
    config.pop("_reme_config", None)
    config["reme_file"] = None
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme"] = {}
    config["out_dir"] = str(tmp_path)
    config.update(overrides)
    runner.validate_config(config)
    return config


def read_bundle(out_dir: Path, name: str, arm: str) -> dict:
    bundle = out_dir / name / arm
    return {
        "dir": bundle,
        "manifest": json.loads((bundle / "manifest.json").read_text(encoding="utf-8")),
        "metrics": json.loads((bundle / "metrics.json").read_text(encoding="utf-8")),
        "probes": [
            json.loads(line)
            for line in (bundle / "probes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ],
        "calls": [
            json.loads(line)
            for line in (bundle / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ],
    }


def test_default_context_budget_is_the_model_context_window() -> None:
    assert sab.DEFAULT_CONTEXT_BUDGET_TOKENS == 1_000_000
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert payload["context_budget_tokens"] == 1_000_000
    config = runner.load_config(CONFIG)
    assert config["context_budget_tokens"] == 1_000_000
    manifest = sab.build_manifest(
        config=config,
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={},
        derived=False,
    )
    assert manifest["context_budget_policy"] == "model_context_window"
    assert manifest["context_window_tokens"] == 1_000_000


def test_real_corpus_raw_history_fits_model_context_window(tmp_path: Path) -> None:
    config = runner.load_config(CONFIG)
    config.update(
        corpus="data/memory-lifecycle-2026-11-22/corpus.json",
        sessions="data/memory-lifecycle-2026-11-22/sessions.json",
        rubric="data/memory-lifecycle-2026-11-22/rubric.json",
        out_dir=str(tmp_path),
        scenarios=None,
    )
    jobs, _, _ = runner.build_jobs(config)
    assert len(jobs) == 24
    peak = 0
    for job in jobs:
        memory = sab.RawHistoryBackend(
            job["events"], context_budget_tokens=sab.DEFAULT_CONTEXT_BUDGET_TOKENS
        ).recall("query")
        peak = max(peak, memory.tokens)
    # Includes each message's real recorded time ("time" field), with
    # microsecond fractions preserved (was 217_137 at second precision).
    assert peak == 218_071
    assert peak < sab.DEFAULT_CONTEXT_BUDGET_TOKENS


def test_raw_history_prefix_accumulates_all_prior_stages(tmp_path: Path) -> None:
    jobs, _, _ = runner.build_jobs(config_for(tmp_path))
    by_id = {job["probe_id"]: job for job in jobs}
    # Raw-history events are the verbatim session-message prefix.
    assert {pid: len(job["events"]) for pid, job in by_id.items()} == {
        "P1": 12,
        "P2": 23,
        "P3": 23,
    }
    assert all(job["events"] == job["messages"] for job in by_id.values())

    def raw_text(probe_id: str) -> str:
        return (
            sab.RawHistoryBackend(
                by_id[probe_id]["events"], context_budget_tokens=1_000_000
            )
            .recall("query")
            .text
        )

    first_stage = raw_text("P1")
    later_stage = raw_text("P2")
    # Stage 1 already contains 2026-07-24 (events 7-9), so the stage-2 marker
    # must be a fact introduced only in events 10-18.
    assert "2026-07-10" in first_stage
    assert "Miguel Santos" not in first_stage
    assert "145000" not in first_stage
    assert "2026-07-10" in later_stage
    assert "Miguel Santos" in later_stage
    assert "145000" in later_stage


def test_offline_mini_raw_history_item_counts_and_other_arms_unchanged(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path)
    runner.run(config)
    counts = {}
    for arm in runner.LEGACY_ARMS:
        bundle = read_bundle(tmp_path, config["name"], arm)
        counts[arm] = {
            row["probe_id"]: row["memory_injected_item_count"]
            for row in bundle["probes"]
        }
    assert counts["raw_history"] == {"P1": 12, "P2": 23, "P3": 23}
    assert counts["no_memory"] == {"P1": 0, "P2": 0, "P3": 0}
    assert counts["sqlite_fts5"] == {"P1": 8, "P2": 8, "P3": 8}
    for arm in ("no_memory", "sqlite_fts5"):
        bundle = read_bundle(tmp_path, config["name"], arm)
        for row in bundle["probes"]:
            injections = [
                item
                for message in row["conversation"]
                if message["role"] == "user"
                for item in json.loads(message["content"]).get("action_history", [])
                if isinstance(item, dict) and item.get("type") == "memory_injection"
            ]
            assert len(injections) == (0 if arm == "no_memory" else 1)


def test_offline_mini_produces_three_verified_bundles(
    tmp_path: Path, monkeypatch
) -> None:
    def forbidden_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline run attempted a network call")

    monkeypatch.setattr("urllib.request.urlopen", forbidden_network)
    config = config_for(tmp_path)
    summary = runner.run(config)
    assert summary["self_test"] is True and summary["mode"] == "offline"
    assert [item["arm"] for item in summary["arms"]] == list(runner.LEGACY_ARMS)
    for arm in runner.LEGACY_ARMS:
        bundle = read_bundle(tmp_path, config["name"], arm)
        assert all((bundle["dir"] / name).is_file() for name in BUNDLE_FILES)
        assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
        assert bundle["manifest"]["self_test"] is True
        assert bundle["manifest"]["task_derived"] is True
        # The manifest records the cap actually applied to this bundle:
        # 4096 only for sqlite_fts5, null for the other baselines.
        expected_budget = 4096 if arm == "sqlite_fts5" else None
        assert (
            bundle["manifest"]["memory_injection_token_budget_tokens"]
            == expected_budget
        )
        assert bundle["manifest"]["memory_injection_token_budget_tokens_by_arm"] == {
            "no_memory": None,
            "raw_history": None,
            "sqlite_fts5": 4096,
        }
        assert bundle["metrics"]["probes_total"] == 3
        assert bundle["metrics"]["self_test"] is True
        assert bundle["metrics"]["costs"]["cost_usd"] == 0.0
        assert bundle["metrics"]["costs"]["memory_cost_status"] == "not_applicable"
        assert len(bundle["probes"]) == 3
        assert len(bundle["calls"]) >= 3
        assert all(call["cost_usd"] == 0.0 for call in bundle["calls"])
        assert all(call["mode"] == "tool_calls" for call in bundle["calls"])
        assert all(call.get("tool_count", 0) > 0 for call in bundle["calls"])
        first_call = bundle["calls"][0]
        assert first_call["messages"] == bundle["probes"][0]["conversation"][:2]
        assert all(item["agent_protocol_version"] == 5 for item in bundle["calls"])


def test_budget_guard_checks_before_each_call(tmp_path: Path) -> None:
    parts = runner.build_jobs(config_for(tmp_path))[0][0]
    task = parts["task"]
    payload = sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 3)
    messages = [{"role": "user", "content": sab.compact_json(payload)}]
    contract = sab.output_contract(sab.action_catalog(task))
    guard = BudgetGuard(max_calls=1, budget_cap_usd=1.0)
    provider = RecordingMockProvider(guard=guard)
    provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert guard.as_dict()["calls"] == 1
    with pytest.raises(BudgetExceeded):
        provider.act(messages, task_id="P1", step=2, output_contract=contract)
    assert guard.as_dict()["calls"] == 1
    expensive = BudgetGuard(max_calls=5, budget_cap_usd=0.01)
    expensive.record(0.02)
    with pytest.raises(BudgetExceeded):
        expensive.check()


def test_length_error_and_provider_rejection_are_visible(tmp_path: Path) -> None:
    assert is_context_length_error(
        ProviderContextLengthError("context_length_exceeded")
    )
    assert is_context_length_error(ValueError("maximum context length is 16000"))
    assert not is_context_length_error(ValueError("invalid action"))
    config = config_for(tmp_path, mock_reject_probe_ids=["P2"], arms=["no_memory"])
    runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    by_id = {row["probe_id"]: row for row in bundle["probes"]}
    assert by_id["P2"]["status"] == "context_overflow"
    assert by_id["P2"]["evaluation"]["success"] is False
    assert by_id["P2"]["context_overflow_count"] == 1
    assert by_id["P2"]["steps"] == []
    assert all(call["task_id"] != "P2" for call in bundle["calls"])
    assert bundle["metrics"]["context_overflow_count"] == 1
    assert by_id["P1"]["status"] == "completed"


def test_raw_history_budget_overflow_skips_agent_calls(tmp_path: Path) -> None:
    config = config_for(tmp_path, arms=["raw_history"], context_budget_tokens=1)
    runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "raw_history")
    assert len(bundle["probes"]) == 3
    assert all(row["status"] == "context_overflow" for row in bundle["probes"])
    assert all(row["evaluation"]["success"] is False for row in bundle["probes"])
    assert bundle["calls"] == []
    assert bundle["metrics"]["context_overflow_count"] == 3


def test_live_mode_requires_explicit_gates(tmp_path: Path, monkeypatch) -> None:
    called = []

    def forbidden_network(*args: object, **kwargs: object) -> None:
        called.append(args)
        raise AssertionError("network must not be called")

    monkeypatch.setattr("urllib.request.urlopen", forbidden_network)
    live = config_for(tmp_path)
    live.update(mode="live", provider="openai_compatible", model="test-model")
    with pytest.raises(sab.SessionActionError, match="allow_live"):
        runner.validate_config(live)
    live["allow_live"] = True
    live["budget_cap_usd"] = 1.0
    live["reasoning_effort"] = None
    with pytest.raises(sab.SessionActionError, match="reasoning_effort"):
        runner.validate_config(live)
    live["reasoning_effort"] = "low"
    live["max_calls"] = 36
    live["api_key_env"] = "MEMROI_TEST_MISSING_KEY"
    monkeypatch.delenv("MEMROI_TEST_MISSING_KEY", raising=False)
    with pytest.raises(sab.SessionActionError, match="environment variable"):
        create_chat_provider(live, guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0))
    assert called == []


def test_live_provider_rejects_text_only_response(monkeypatch) -> None:
    from harness.session_action_providers import (
        OpenAICompatibleChatProvider,
        ProviderError,
    )

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def read(self) -> bytes:
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": {"action": "finish", "arguments": {}},
                                    "summary": "",
                                }
                            )
                        }
                    }
                ]
            }
            return json.dumps(body).encode("utf-8")

    monkeypatch.setenv("MEMROI_TEST_DUMMY_KEY", "not-a-secret")
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *args, **kwargs: FakeResponse()
    )
    corpus = sab.load_json(ROOT / "examples/mini-15-rounds/corpus.json")
    entry = next(sab.iter_corpus_probes(corpus))
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    contract = sab.output_contract(sab.action_catalog(task))
    provider = OpenAICompatibleChatProvider(
        base_url="http://127.0.0.1:1/v1",
        model="test-model",
        api_key_env="MEMROI_TEST_DUMMY_KEY",
        guard=BudgetGuard(max_calls=2, budget_cap_usd=1.0),
    )
    with pytest.raises(ProviderError, match="no tool calls"):
        provider.act(
            [
                {
                    "role": "user",
                    "content": sab.compact_json(
                        sab.first_user_payload(
                            task, sab.NoMemoryBackend().recall(""), 3
                        )
                    ),
                }
            ],
            task_id="P1",
            step=1,
            output_contract=contract,
        )


def _mini_task_and_contract() -> tuple[dict, dict]:
    corpus = sab.load_json(ROOT / "examples/mini-15-rounds/corpus.json")
    entry = next(sab.iter_corpus_probes(corpus))
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    return task, sab.output_contract(sab.action_catalog(task))


def _fake_success_body() -> dict:
    return {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_test",
                            "type": "function",
                            "function": {"name": "finish", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
    }


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self.body = body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.body).encode("utf-8")


def test_live_payload_has_route_reasoning_and_usage(monkeypatch) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_PAYLOAD_TEST_KEY", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        return _FakeResponse(_fake_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    task, contract = _mini_task_and_contract()
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="meta/muse-ember-1.1:free",
        api_key_env="MEMROI_PAYLOAD_TEST_KEY",
        guard=BudgetGuard(max_calls=2, budget_cap_usd=1.0),
        reasoning_effort="low",
        route="google-vertex/global",
        allow_fallbacks=False,
        input_rate=0.10,
        output_rate=0.50,
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    decision = provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert decision["action"] == "finish"
    payload = captured[0]
    assert payload["provider"] == {
        "only": ["google-vertex/global"],
        "allow_fallbacks": False,
    }
    assert payload["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in payload
    assert payload["tool_choice"] == "auto"
    assert payload["tools"]
    assert "response_format" not in payload
    assert payload["max_tokens"] == 4096
    record = provider.records[-1]
    assert record["reasoning_style"] == "nested_openrouter"
    assert record["usage"]["reasoning_tokens"] == 30
    assert record["usage"]["completion_tokens"] == 50
    assert record["cost_usd"] == pytest.approx((100 * 0.10 + 50 * 0.50) / 1_000_000)
    assert record["finish_reason"] == "stop"
    assert "content_digest" in record and "content" not in record

    captured.clear()
    flat = OpenAICompatibleChatProvider(
        base_url="https://api.example.com/v1",
        model="test-model",
        api_key_env="MEMROI_PAYLOAD_TEST_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
    )
    flat.act(messages, task_id="P1", step=1, output_contract=contract)
    assert captured[0]["reasoning_effort"] == "low"
    assert "reasoning" not in captured[0]
    assert "prompt_cache_key" not in captured[0]
    assert "prompt_cache_key" not in flat.records[-1]
    assert flat.records[-1]["reasoning_style"] == "flat"


def test_prompt_cache_key_is_stable_per_task_within_a_run(monkeypatch) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_CACHE_KEY_TEST", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        return _FakeResponse(_fake_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    task, contract = _mini_task_and_contract()
    provider = OpenAICompatibleChatProvider(
        base_url="https://api.meta.ai/v1",
        model="muse-ember-1.1",
        api_key_env="MEMROI_CACHE_KEY_TEST",
        guard=BudgetGuard(max_calls=3, budget_cap_usd=1.0),
        reasoning_effort="low",
        prompt_cache_key=True,
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    provider.act(messages, task_id="P1", step=1, output_contract=contract)
    provider.act(messages, task_id="P1", step=2, output_contract=contract)
    provider.act(messages, task_id="P2", step=1, output_contract=contract)
    keys = [payload["prompt_cache_key"] for payload in captured]
    assert keys[0] == keys[1]  # same probe: same backend, prefix stays cached
    assert keys[2] != keys[0]  # different probe: different prefix, own key
    assert provider.records[-1]["prompt_cache_key"] == keys[2]


def test_prompt_cache_run_id_shared_within_run_and_fresh_across_runs(
    monkeypatch,
) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_CACHE_RUN_ID_TEST", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        return _FakeResponse(_fake_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    task, contract = _mini_task_and_contract()
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]

    def make(run_id: str) -> OpenAICompatibleChatProvider:
        return OpenAICompatibleChatProvider(
            base_url="https://api.meta.ai/v1",
            model="muse-ember-1.1",
            api_key_env="MEMROI_CACHE_RUN_ID_TEST",
            guard=BudgetGuard(max_calls=2, budget_cap_usd=1.0),
            reasoning_effort="low",
            prompt_cache_key=True,
            prompt_cache_run_id=run_id,
        )

    # Two provider instances of one runner run (e.g. two arms) share the
    # run id: identical prompt/task keeps one key.
    first = make("run-alpha")
    second = make("run-alpha")
    first.act(messages, task_id="P1", step=1, output_contract=contract)
    second.act(messages, task_id="P1", step=1, output_contract=contract)
    assert captured[-2]["prompt_cache_key"] == captured[-1]["prompt_cache_key"]
    assert captured[-1]["prompt_cache_key"].startswith("memroi-run-alpha-")

    # A new runner run (new id) starts cold: different key, same prompt.
    third = make("run-beta")
    third.act(messages, task_id="P1", step=1, output_contract=contract)
    assert captured[-1]["prompt_cache_key"] != captured[-2]["prompt_cache_key"]
    assert captured[-1]["prompt_cache_key"].startswith("memroi-run-beta-")

    # The factory threads the id from the resolved runner config.
    live = {
        "mode": "live",
        "provider": "openai_compatible",
        "allow_live": True,
        "model": "test-model",
        "budget_cap_usd": 1.0,
        "max_calls": 10,
        "api_key_env": "MEMROI_CACHE_RUN_ID_TEST",
        "reasoning_effort": "low",
        "prompt_cache_key": True,
        "prompt_cache_run_id": "run-factory",
    }
    via_factory = create_chat_provider(
        live, guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0)
    )
    via_factory.act(messages, task_id="P1", step=1, output_contract=contract)
    assert captured[-1]["prompt_cache_key"].startswith("memroi-run-factory-")


def test_live_provider_prices_cached_input_tokens_separately(monkeypatch) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_CACHE_TEST_KEY", "dummy-key")
    body = _fake_success_body()
    body["usage"] = {
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 800},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout=None: _FakeResponse(body)
    )
    task, contract = _mini_task_and_contract()
    provider = OpenAICompatibleChatProvider(
        base_url="https://api.meta.ai/v1",
        model="muse-ember-1.1",
        api_key_env="MEMROI_CACHE_TEST_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
        input_rate=0.07,
        cached_input_rate=0.002,
        output_rate=0.35,
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    provider.act(messages, task_id="P1", step=1, output_contract=contract)
    record = provider.records[-1]
    assert record["usage"]["cached_tokens"] == 800
    expected = (200 * 0.07 + 800 * 0.002 + 100 * 0.35) / 1_000_000
    assert record["cost_usd"] == pytest.approx(expected)
    assert provider.guard.spent_usd == pytest.approx(expected)


def test_live_retries_once_without_reasoning_on_http_400(monkeypatch) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_RETRY_TEST_KEY", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        if len(captured) == 1:
            raise urllib.error.HTTPError(
                "https://openrouter.ai/api/v1/chat/completions",
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"reasoning is not supported for this route"}'),
            )
        return _FakeResponse(_fake_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    task, contract = _mini_task_and_contract()
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="meta/muse-ember-1.1:free",
        api_key_env="MEMROI_RETRY_TEST_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert len(captured) == 2
    assert captured[0]["reasoning"] == {"effort": "low"}
    assert "reasoning" not in captured[1]
    assert "reasoning_effort" not in captured[0]
    assert "reasoning_effort" not in captured[1]
    assert provider.records[0]["status"] == "failed"
    assert "reasoning" in provider.records[0]["error"]
    assert provider.records[1]["status"] == "ok"
    assert provider.records[1]["reasoning_retry"] == "dropped_after_400"
    assert provider.guard.calls == 1


def test_tool_call_arguments_are_parsed_in_supported_forms(monkeypatch) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_PARSE_TEST_KEY", "dummy-key")
    task, contract = _mini_task_and_contract()
    expected = {
        "action": "finish",
        "parameters": [{"name": "count", "value": "3"}],
        "summary": "done",
        "tool_call_id": "call_test",
    }
    argument_forms = [
        json.dumps({"count": "3"}),
        {"count": "3"},
        {"count": 3},
    ]
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="meta/muse-ember-1.1:free",
        api_key_env="MEMROI_PARSE_TEST_KEY",
        guard=BudgetGuard(max_calls=3, budget_cap_usd=1.0),
        reasoning_effort="low",
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    for arguments in argument_forms:
        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda request, timeout=None, args=arguments: _FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "done",
                                "tool_calls": [
                                    {
                                        "id": "call_test",
                                        "type": "function",
                                        "function": {
                                            "name": "finish",
                                            "arguments": args,
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ),
        )
        assert (
            provider.act(messages, task_id="P1", step=1, output_contract=contract)
            == expected
        )
    assert len(provider.records) == 3
    assert all(row["status"] == "ok" for row in provider.records)


def test_length_finish_reason_does_not_mask_invalid_tool_arguments(monkeypatch) -> None:
    from harness.session_action_providers import (
        OpenAICompatibleChatProvider,
        ProviderError,
    )

    monkeypatch.setenv("MEMROI_LENGTH_TEST_KEY", "dummy-key")
    task, contract = _mini_task_and_contract()
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout=None: _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_test",
                                    "type": "function",
                                    "function": {
                                        "name": "finish",
                                        "arguments": '{"deployment_window": ',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        ),
    )
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="meta/muse-ember-1.1:free",
        api_key_env="MEMROI_LENGTH_TEST_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    with pytest.raises(ProviderError, match="unparsable"):
        provider.act(messages, task_id="P1", step=1, output_contract=contract)
    record = provider.records[-1]
    assert record["status"] == "failed"
    assert record["finish_reason"] == "length"
    assert "content_digest" in record and "content" not in record


def test_action_length_finish_reason_retries_once_with_four_times_tokens(
    monkeypatch,
) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_ACTION_LENGTH_KEY", "dummy-key")
    task, contract = _mini_task_and_contract()
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        if len(captured) == 1:
            return _FakeResponse(
                {
                    "choices": [
                        {
                            "message": {"content": '{"action": "finish",'},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                    },
                }
            )
        return _FakeResponse(_fake_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="test-model",
        api_key_env="MEMROI_ACTION_LENGTH_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
        input_rate=0.10,
        output_rate=0.50,
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    decision = provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert decision["action"] == "finish"
    assert [item["max_tokens"] for item in captured] == [4096, 16384]
    record = provider.records[-1]
    assert record["length_retry"] == "x4_once"
    assert [item["max_tokens"] for item in record["attempts"]] == [4096, 16384]
    assert len(record["usage_attempts"]) == 2
    assert record["cost_usd"] == pytest.approx(
        (10 * 0.10 + 5 * 0.50) / 1_000_000 + (100 * 0.10 + 50 * 0.50) / 1_000_000
    )
    assert provider.guard.calls == 1


def test_transient_http_error_retries_then_succeeds(monkeypatch) -> None:
    from harness.session_action_providers import OpenAICompatibleChatProvider

    monkeypatch.setenv("MEMROI_TRANSIENT_TEST_KEY", "dummy-key")
    task, contract = _mini_task_and_contract()
    calls: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        calls.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                "https://openrouter.ai/api/v1/chat/completions",
                429,
                "Too Many Requests",
                {"Retry-After": "0"},
                io.BytesIO(b'{"error":"rate-limited"}'),
            )
        return _FakeResponse(_fake_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    sleeps: list[float] = []
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="meta/muse-ember-1.1:free",
        api_key_env="MEMROI_TRANSIENT_TEST_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
        sleep_fn=sleeps.append,
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    decision = provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert decision["action"] == "finish"
    assert len(calls) == 2
    assert sleeps == [0.0]
    assert [row["status"] for row in provider.records] == ["failed", "ok"]
    assert "429" in provider.records[0]["error"]
    assert provider.records[1]["finish_reason"] == "stop"
    assert provider.guard.calls == 1


def test_transient_http_error_stops_after_two_retries(monkeypatch) -> None:
    from harness.session_action_providers import (
        OpenAICompatibleChatProvider,
        ProviderError,
    )

    monkeypatch.setenv("MEMROI_TRANSIENT_TEST_KEY", "dummy-key")
    task, contract = _mini_task_and_contract()
    calls: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> _FakeResponse:
        calls.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        raise urllib.error.HTTPError(
            "https://openrouter.ai/api/v1/chat/completions",
            503,
            "Service Unavailable",
            {"Retry-After": "0"},
            io.BytesIO(b'{"error":"unavailable"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    sleeps: list[float] = []
    provider = OpenAICompatibleChatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="meta/muse-ember-1.1:free",
        api_key_env="MEMROI_TRANSIENT_TEST_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
        sleep_fn=sleeps.append,
    )
    messages = [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]
    with pytest.raises(ProviderError, match="provider HTTP 503"):
        provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert len(calls) == 3
    assert sleeps == [0.0, 0.0]
    assert len(provider.records) == 3
    assert all(row["status"] == "failed" for row in provider.records)
    # The logical call reserved one budget slot up front; its in-call
    # retries are attempts, not separate reservations.
    assert provider.guard.calls == 1


def test_live_config_provides_live_constants_and_derived_max_calls(
    tmp_path: Path, monkeypatch
) -> None:
    config = runner.load_config(ROOT / "configs/scenarios/mini.json")
    assert config["provider"] == "openai_compatible"
    assert config["model"] == "muse-ember-1.1"
    assert config["base_url"] == "https://api.meta.ai/v1"
    assert config["route"] is None
    assert config["allow_fallbacks"] is False
    assert config["reasoning_effort"] == "low"
    assert config["agent_reasoning_effort"] == "low"
    assert config["memory_reasoning_effort"] == "minimal"
    assert config["temperature"] == 0.0
    assert config["timeout_s"] == 300.0
    assert config["max_output_tokens"] == 4096
    assert config["max_actions"] == 12
    assert config["context_budget_tokens"] == 1_000_000
    assert config["memory_injection_budget_tokens"] == 4096
    assert config["top_k"] == 8
    assert config["input_rate_usd_per_million"] == pytest.approx(0.07)
    assert config["output_rate_usd_per_million"] == pytest.approx(0.35)
    assert config["sessions"].endswith("examples/mini-15-rounds/sessions.json")
    assert config["arms"] == [
        "no_memory",
        "raw_history",
        "sqlite_fts5",
        "mem0_oss",
        "ledgermind",
        "reme",
    ]
    assert config["max_calls"] is None
    real = runner.load_config(ROOT / "configs/scenarios/all.json")
    assert real["sessions"].endswith("data/memory-lifecycle-2026-11-22/sessions.json")

    monkeypatch.setenv("MODEL_API_KEY", "dummy-env-key")
    monkeypatch.setattr(
        runner,
        "create_chat_provider",
        lambda cfg, **kwargs: RecordingMockProvider(
            guard=kwargs["guard"], max_actions=int(cfg["max_actions"])
        ),
    )
    config["out_dir"] = str(tmp_path)
    # Isolate the single-arm derivation this test pins (36 = 3 probes * 12):
    # the canonical live config carries all six arms and parallel workers.
    # The semantic judge is stripped here: this test pins the agent-only
    # derivation with a mocked agent provider (judge slots are pinned in
    # test_semantic_judge.py).
    config["arms"] = ["no_memory"]
    config["workers"] = 1
    config["judge_enabled"] = False
    summary = runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    assert bundle["metrics"]["budget_guard"]["max_calls"] == 36
    assert summary["provider"] == "openai_compatible"


def test_config_overlay_overrides_default_values(tmp_path: Path) -> None:
    base = runner.load_config(ROOT / "configs/scenarios/mini.json")
    assert base["reasoning_effort"] == "low"
    # Build the overlay from the raw scenario file (the loaded config holds
    # resolved mem0/ledgermind objects that are not JSON-serializable).
    overlay = json.loads(
        (ROOT / "configs/scenarios/mini.json").read_text(encoding="utf-8")
    )
    overlay.update(
        {
            "name": "override-test",
            "out_dir": str(tmp_path),
            "model": "other-model",
            "reasoning_effort": "minimal",
            "agent_reasoning_effort": "minimal",
            "provider_file": str(ROOT / "configs/provider.json"),
            "mem0_file": str(ROOT / "configs/mem0_oss.json"),
            "ledgermind_file": str(ROOT / "configs/ledgermind.json"),
            "reme_file": str(ROOT / "configs/reme.json"),
        }
    )
    path = tmp_path / "overlay.json"
    path.write_text(json.dumps(overlay), encoding="utf-8")
    merged = runner.load_config(path)
    assert merged["model"] == "other-model"
    assert merged["reasoning_effort"] == "minimal"
    assert merged["route"] is None
    assert merged["top_k"] == 8


def test_token_file_fallback_never_leaks_into_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    token_value = "dummy-token-from-file-for-test"
    token_file = tmp_path / "token.txt"
    token_file.write_text(token_value + "\n", encoding="utf-8")
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    config = runner.load_config(ROOT / "configs/scenarios/mini.json")
    config["provider_token_file"] = str(token_file)
    config["out_dir"] = str(tmp_path / "runs")
    # Token-leak check needs one arm only; the canonical config's mem0 /
    # ledgermind arms would run real backends.
    config["arms"] = ["no_memory"]
    config["workers"] = 1
    monkeypatch.setattr(
        runner,
        "create_chat_provider",
        lambda cfg, **kwargs: RecordingMockProvider(
            guard=kwargs["guard"], max_actions=int(cfg["max_actions"])
        ),
    )
    summary = runner.run(config)
    assert os.environ.get("MODEL_API_KEY") == token_value
    bundle_dir = tmp_path / "runs" / config["name"] / "no_memory"
    for path in [bundle_dir / name for name in BUNDLE_FILES]:
        assert token_value not in path.read_text(encoding="utf-8")
    assert token_value not in json.dumps(summary)
    assert token_value not in json.dumps(config, default=str)


def test_provider_file_merge_and_scenario_filter() -> None:
    config = runner.load_config(ROOT / "configs/scenarios/all.json")
    config["scenarios"] = ["I1"]
    # Model constants come from configs/provider.json via provider_file.
    assert config["model"] == "muse-ember-1.1"
    assert config["base_url"] == "https://api.meta.ai/v1"
    assert config["provider_file_sha256"]
    assert config["scenarios"] == ["I1"]
    jobs, _, _ = runner.build_jobs(config)
    assert [job["probe_id"] for job in jobs] == ["I1-P1", "I1-P2"]


def test_unknown_scenario_filter_is_rejected(tmp_path: Path) -> None:
    config = config_for(tmp_path, scenarios=["ZZ9"])
    with pytest.raises(runner.SessionActionError, match="unknown scenarios"):
        runner.build_jobs(config)


def test_ensure_api_key_missing_token_file_is_a_config_error(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    config = {
        "mode": "live",
        "api_key_env": "MODEL_API_KEY",
        "provider_token_file": str(tmp_path / "does-not-exist.token"),
    }
    with pytest.raises(runner.SessionActionError, match="not readable"):
        runner.ensure_api_key(config)


def test_aggregate_metrics_sums_tokens_and_cost_from_calls() -> None:
    trace = {
        "probe_id": "P1",
        "evaluation": {
            "success": True,
            "correct_field_count": 1,
            "field_statuses": {"f": "correct"},
            "manual_review_fields": [],
            "incorrect_fields": [],
            "forbidden_current_fields": [],
        },
        "action_count": 1,
        "invalid_action_count": 0,
        "repeat_count": 0,
        "termination_reason": "model_finish",
        "steps": [{"payload_sha256": "x"}],
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "context_overflow_count": 0,
    }
    calls = [
        {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "reasoning_tokens": 5,
            }
        },
        {
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "reasoning_tokens": 15,
            }
        },
    ]
    metrics = sab.aggregate_metrics(
        arm="raw_history",
        traces=[trace],
        mode="live",
        calls=calls,
        cost_usd=0.001234567,
        budget_guard={"calls": 2},
    )
    assert metrics["tokens"]["agent"] == 180
    assert metrics["tokens"]["reasoning"] == {
        "total": 20,
        "median_per_probe": 10.0,
        "max": 15,
    }
    assert metrics["costs"]["cost_usd"] == 0.00123457
    assert metrics["costs"]["cost_agent_usd"] == 0.00123457
    assert metrics["costs"]["cost_judge_usd"] == 0.0
    assert metrics["costs"]["cost_scope"] == "agent_only"
    assert metrics["budget_guard"] == {"calls": 2}
    assert metrics["provider_calls"] == 2


def test_aggregate_metrics_splits_agent_judge_and_metered_memory() -> None:
    trace = {
        "probe_id": "P1",
        "evaluation": {
            "success": True,
            "correct_field_count": 1,
            "field_statuses": {"f": "correct"},
            "manual_review_fields": [],
            "incorrect_fields": [],
            "forbidden_current_fields": [],
            "judge": {"calls": 1, "fields": {}, "errors": {}, "cost_usd": 0.4},
        },
        "action_count": 1,
        "invalid_action_count": 0,
        "repeat_count": 0,
        "termination_reason": "model_finish",
        "steps": [{"payload_sha256": "x"}],
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "context_overflow_count": 0,
    }
    plain = sab.aggregate_metrics(
        arm="no_memory", traces=[trace], mode="live", calls=[], cost_usd=1.0
    )
    assert plain["costs"]["cost_usd"] == 1.0
    assert plain["costs"]["cost_agent_usd"] == 0.6
    assert plain["costs"]["cost_judge_usd"] == 0.4
    assert plain["costs"]["cost_scope"] == "agent_and_judge"

    metered = sab.aggregate_metrics(
        arm="reme",
        traces=[trace],
        mode="live",
        calls=[],
        cost_usd=1.0,
        memory_stats={"extraction_cost_usd": 0.25},
    )
    assert metered["costs"]["memory_cost_usd"] == 0.25
    assert metered["costs"]["agent_and_judge_cost_usd"] == 0.75
    assert metered["costs"]["cost_agent_usd"] == 0.35
    assert metered["costs"]["cost_judge_usd"] == 0.4
    assert metered["costs"]["cost_scope"] == "agent_and_judge_and_metered_memory"
    total_parts = (
        metered["costs"]["cost_agent_usd"]
        + metered["costs"]["cost_judge_usd"]
        + metered["costs"]["memory_cost_usd"]
    )
    assert total_parts == pytest.approx(metered["costs"]["cost_usd"])


def test_provider_error_is_isolated_to_one_probe(tmp_path: Path, monkeypatch) -> None:
    from harness.session_action_providers import ProviderError

    original = runner.run_action_probe

    def flaky(**kwargs: object) -> dict:
        if kwargs["task"].get("id") == "P2":
            raise ProviderError("simulated provider failure")
        return original(**kwargs)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(runner, "run_action_probe", flaky)
    config = config_for(tmp_path, arms=["no_memory"])
    summary = runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    assert summary["arms"][0]["verification"]["ok"] is True
    assert len(bundle["probes"]) == 3
    by_id = {row["probe_id"]: row for row in bundle["probes"]}
    assert by_id["P2"]["status"] == "provider_error"
    assert by_id["P2"]["evaluation"]["success"] is False
    assert "simulated provider failure" in by_id["P2"]["error"]
    assert by_id["P1"]["status"] == "completed"
    assert by_id["P3"]["status"] == "completed"
    assert bundle["metrics"]["probes_total"] == 3
    assert bundle["metrics"]["context_overflow_count"] == 0
    assert summary["arms"][0]["probes_total"] == 3


def test_two_offline_runs_are_byte_identical(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    runner.run(config_for(first))
    runner.run(config_for(second))
    for arm in runner.LEGACY_ARMS:
        left = first / "mini-session-actions" / arm
        right = second / "mini-session-actions" / arm
        for name in BUNDLE_FILES:
            assert (left / name).read_bytes() == (right / name).read_bytes()


def test_frozen_data_hashes_match_plan() -> None:
    for relative, expected in FROZEN_HASHES.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, relative


def test_wire_has_no_task_metadata_in_any_arm(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    runner.run(config)
    metadata = (
        "expected",
        "forbidden",
        "assertion_rubric",
        "source_key",
        "is_error",
        "synthetic",
        "rubric_ref",
        "rationale",
    )
    for arm in runner.LEGACY_ARMS:
        bundle = read_bundle(tmp_path, config["name"], arm)
        for trace in bundle["probes"]:
            for message in trace["conversation"]:
                content = message["content"]
                for token in metadata:
                    assert token not in content, (arm, token)
                if arm != "raw_history" or "memory_injection" not in content:
                    assert "exit_code" not in content
                    assert "evidence_kind" not in content


def test_aggregate_metrics_splits_mem0_extraction_out_of_agent_cost() -> None:
    # mem0 extraction settles on the arm guard through the GenerationGate,
    # so it must not stay inside cost_agent_usd (the ROI figure).
    trace = {
        "probe_id": "P1",
        "evaluation": {
            "success": True,
            "correct_field_count": 1,
            "field_statuses": {"f": "correct"},
            "manual_review_fields": [],
            "incorrect_fields": [],
            "forbidden_current_fields": [],
            "judge": {"calls": 1, "fields": {}, "errors": {}, "cost_usd": 0.1},
        },
        "action_count": 1,
        "invalid_action_count": 0,
        "repeat_count": 0,
        "termination_reason": "model_finish",
        "steps": [{"payload_sha256": "x"}],
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "context_overflow_count": 0,
    }
    metrics = sab.aggregate_metrics(
        arm="mem0_oss",
        traces=[trace],
        mode="live",
        calls=[],
        cost_usd=1.0,
        memory_stats={"extraction_cost_usd": 0.5},
    )
    costs = metrics["costs"]
    assert costs["memory_cost_usd"] == 0.5
    assert costs["memory_cost_status"] == "metered_generation_gate"
    assert costs["cost_agent_usd"] == 0.4
    assert costs["cost_judge_usd"] == 0.1
    assert costs["cost_scope"] == "agent_and_judge_and_metered_memory"
