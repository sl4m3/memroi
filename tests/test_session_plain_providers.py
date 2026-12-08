"""Provider-policy tests for the plain Chat Completions contour."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_plain_protocol as spp  # noqa: E402
from harness import session_schema as ss  # noqa: E402
from harness.session_action_providers import BudgetGuard  # noqa: E402
from harness.session_plain_providers import (  # noqa: E402
    PlainOpenAICompatProvider,
    PlainRecordingMockProvider,
    create_plain_chat_provider,
)

MINI = ROOT / "examples" / "mini-15-rounds"
GOLD_KEYS = ("expected", "forbidden", "accepted", "source_key", "rubric_ref")


class FakeResponse:
    def __init__(self, body: dict) -> None:
        self.body = body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.body).encode("utf-8")


def response(content: str, finish_reason: str = "stop", reasoning: int = 0) -> dict:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def mini_built(probe_id: str = "P1", arm: str = "no_memory") -> dict:
    sessions = ss.load_sessions(MINI / "sessions.json", MINI / "rubric.json")
    scenario = next(
        s
        for s in sessions["scenarios"]
        if any(p["id"] == probe_id for p in s["probes"])
    )
    probe = next(p for p in scenario["probes"] if p["id"] == probe_id)
    return spp.build_plain_conversation(
        messages=ss.probe_messages(scenario, probe_id),
        probe_message=probe["user_message"],
        arm=arm,
    )


def call_kwargs(built: dict) -> dict:
    return {
        "probe_id": built["prompt_reduction"]["reduced_digest"],
        "arm": built["arm"],
        "prompt_reduction": built["prompt_reduction"],
        "injection_role": built["injection_role"],
        "injected_item_count": built["injected_item_count"],
    }


def test_plain_mock_reads_only_the_wire() -> None:
    built = mini_built("P1")
    provider = PlainRecordingMockProvider(
        guard=BudgetGuard(max_calls=1, budget_cap_usd=0.0)
    )
    kwargs = call_kwargs(built)
    kwargs["probe_id"] = "P1"
    content = provider.respond(built["conversation"], **kwargs)
    assert content == "deployment_window: unknown"
    record = provider.records[0]
    assert record["step"] == 1
    assert record["protocol"] == "plain"
    assert record["arm"] == "no_memory"
    assert record["injection_role"] is None
    assert record["injection_role_fallback"] is None
    assert record["messages"] == built["conversation"]
    assert record["cost_usd"] == 0.0
    assert record["response_format"] is None
    for key in GOLD_KEYS:
        assert key not in json.dumps(record, ensure_ascii=False)


def test_plain_mock_extracts_from_developer_injection() -> None:
    built = mini_built("P1", arm="sqlite_fts5")
    provider = PlainRecordingMockProvider()
    kwargs = call_kwargs(built)
    kwargs["probe_id"] = "P1"
    content = provider.respond(built["conversation"], **kwargs)
    assert content.startswith("deployment_window: ")
    assert provider.records[0]["injected_item_count"] == built["injected_item_count"]


def test_plain_reasoning_payload_is_nested_and_metered(monkeypatch) -> None:
    monkeypatch.setenv("MEMROI_PLAIN_PAYLOAD_KEY", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        return FakeResponse(response("deployment_window: 2026-07-24", reasoning=17))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = PlainOpenAICompatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="test-model",
        api_key_env="MEMROI_PLAIN_PAYLOAD_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
        input_rate=0.10,
        output_rate=0.50,
    )
    built = mini_built("P1")
    content = provider.respond(built["conversation"], **call_kwargs(built))
    assert content == "deployment_window: 2026-07-24"
    payload = captured[0]
    assert payload["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in payload
    assert "response_format" not in payload
    assert "tools" not in payload
    record = provider.records[0]
    assert record["reasoning_style"] == "nested_openrouter"
    assert record["usage"]["reasoning_tokens"] == 17
    assert record["cost_usd"] == pytest.approx((100 * 0.10 + 50 * 0.50) / 1_000_000)


def test_plain_developer_fallback_merges_once(monkeypatch) -> None:
    monkeypatch.setenv("MEMROI_PLAIN_DEV_KEY", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        if len(captured) == 1:
            raise urllib.error.HTTPError(
                "https://openrouter.ai/api/v1/chat/completions",
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"developer role is not supported"}'),
            )
        return FakeResponse(response("deployment_window: 2026-07-24"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = PlainOpenAICompatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="test-model",
        api_key_env="MEMROI_PLAIN_DEV_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
    )
    built = mini_built("P1", arm="sqlite_fts5")
    provider.respond(built["conversation"], **call_kwargs(built))
    assert len(captured) == 2
    assert [m["role"] for m in captured[0]["messages"]].count("developer") == 1
    assert [m["role"] for m in captured[1]["messages"]].count("developer") == 0
    assert built["conversation"][1]["content"] in captured[1]["messages"][0]["content"]
    assert provider.records[0]["status"] == "failed"
    final = provider.records[-1]
    assert final["status"] == "ok"
    assert final["injection_role_fallback"] == "developer->system"
    assert provider.guard.calls == 1


def test_plain_length_retry_quadruples_budget_once(monkeypatch) -> None:
    monkeypatch.setenv("MEMROI_PLAIN_LENGTH_KEY", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        if len(captured) == 1:
            return FakeResponse(response("deployment_w", finish_reason="length"))
        return FakeResponse(response("deployment_window: 2026-07-24"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = PlainOpenAICompatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="test-model",
        api_key_env="MEMROI_PLAIN_LENGTH_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
        input_rate=0.10,
        output_rate=0.50,
    )
    built = mini_built("P1")
    provider.respond(built["conversation"], **call_kwargs(built))
    assert [item["max_tokens"] for item in captured] == [4096, 16384]
    record = provider.records[-1]
    assert record["length_retry"] == "x4_once"
    assert record["max_tokens"] == 16384
    assert [item["max_tokens"] for item in record["attempts"]] == [4096, 16384]
    assert len(record["usage_attempts"]) == 2
    assert record["cost_usd"] == pytest.approx(2 * (100 * 0.10 + 50 * 0.50) / 1_000_000)
    assert provider.guard.calls == 1


def test_plain_reasoning_400_retry_still_drops_reasoning(monkeypatch) -> None:
    monkeypatch.setenv("MEMROI_PLAIN_RETRY_KEY", "dummy-key")
    captured: list[dict] = []

    def fake_urlopen(request: object, timeout: object = None) -> FakeResponse:
        captured.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
        if len(captured) == 1:
            raise urllib.error.HTTPError(
                "https://openrouter.ai/api/v1/chat/completions",
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"reasoning is not supported"}'),
            )
        return FakeResponse(response("deployment_window: 2026-07-24"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = PlainOpenAICompatProvider(
        base_url="https://openrouter.ai/api/v1",
        model="test-model",
        api_key_env="MEMROI_PLAIN_RETRY_KEY",
        guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        reasoning_effort="low",
    )
    built = mini_built("P1")
    provider.respond(built["conversation"], **call_kwargs(built))
    assert len(captured) == 2
    assert captured[0]["reasoning"] == {"effort": "low"}
    assert "reasoning" not in captured[1]
    assert provider.records[-1]["reasoning_retry"] == "dropped_after_400"


def test_plain_provider_error_is_isolated_to_one_probe() -> None:
    from harness.session_action_providers import ProviderContextLengthError

    provider = PlainRecordingMockProvider(reject_probe_ids={"P2"})
    built = mini_built("P1")
    kwargs = call_kwargs(built)
    kwargs["probe_id"] = "P2"
    with pytest.raises(ProviderContextLengthError):
        provider.respond(built["conversation"], **kwargs)
    assert provider.records == []


def test_plain_create_provider_rejects_ungated_live() -> None:
    config = {
        "mode": "live",
        "provider": "openai_compatible",
        "allow_live": False,
        "model": "test-model",
        "budget_cap_usd": 1.0,
        "max_calls": 1,
        "api_key_env": "MEMROI_PLAIN_MISSING",
        "reasoning_effort": "low",
    }
    with pytest.raises(Exception, match="allow_live"):
        create_plain_chat_provider(
            config, guard=BudgetGuard(max_calls=1, budget_cap_usd=1.0)
        )
    offline = create_plain_chat_provider(
        {"mode": "offline"}, guard=BudgetGuard(max_calls=1, budget_cap_usd=0.0)
    )
    assert isinstance(offline, PlainRecordingMockProvider)
