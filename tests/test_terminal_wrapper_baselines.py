"""First offline gate for the terminal (``cli_simulator``) wrapper.

Runs the three baselines in order through the existing ``run_experiment`` /
station pipeline on the mini corpus, with a context-grounded offline mock
provider. No new CLI flags, no new event schema, no new agent loop: the test
only instruments the existing station via ``monkeypatch`` and asserts the
existing scientific bundle fields.
"""

from __future__ import annotations

import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import station  # noqa: E402
from harness.agent import CLI_SIMULATOR_SYSTEM_PROMPT  # noqa: E402
from harness.cost import Usage  # noqa: E402
from harness.providers.mock import MockProvider  # noqa: E402
from harness.schema import digest, lifecycle_rounds, load_corpus, public_replay  # noqa: E402
from harness.spec import (  # noqa: E402
    ArmSpec,
    ExecutionPolicy,
    ExperimentSpec,
    ModelProfile,
    PricingSpec,
)
from harness.station import run_experiment  # noqa: E402

MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"
BASELINES = ("no_memory", "sqlite_fts5", "raw_history")
EXPECTED_GOLD = {
    "P1": {"deployment_window": "2026-07-24"},
    "P2": {"owner": "Miguel Santos"},
    "P3": {"budget_usd": "145000"},
}


class ContextGroundedMockProvider(MockProvider):
    """Offline action-loop mock: answers only from the injected context.

    It deliberately ignores the rubric answer key passed to ``MockProvider``:
    with an empty context every field becomes ``"unknown"``. This makes
    ``no_memory`` a real negative control while keeping the run paid-call free.
    """

    name = "mock"

    def __init__(self) -> None:
        super().__init__({})
        self.seen_messages: list[list[dict[str, str]]] = []

    @staticmethod
    def _reminder_text(messages: list[dict[str, str]]) -> str:
        user_text = messages[1]["content"] if len(messages) > 1 else ""
        match = re.search(
            r"<system-reminder>\n(.*?)\n</system-reminder>", user_text, re.S
        )
        return match.group(1) if match else ""

    @staticmethod
    def _remaining_fields(messages: list[dict[str, str]]) -> list[str]:
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            text = message["content"]
            if "</system-reminder>\n\n" in text:
                text = text.split("</system-reminder>\n\n", 1)[1]
            try:
                payload = json.loads(text)
            except (ValueError, TypeError):
                continue
            fields = payload.get("remaining_fields")
            if isinstance(fields, list):
                return [str(field) for field in fields]
        return []

    @staticmethod
    def _extract(field: str, context: str) -> str:
        if not context:
            return "unknown"
        if field == "deployment_window":
            current = re.search(
                r"current deployment window[^0-9]*(\d{4}-\d{2}-\d{2})", context, re.I
            )
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", context)
            return current.group(1) if current else (dates[-1] if dates else "unknown")
        if field == "owner":
            current = re.search(
                r"current owner is ([A-Z][a-z]+ [A-Z][a-z]+)", context, re.I
            )
            names = re.findall(r"Miguel Santos|Ava Chen", context)
            return current.group(1) if current else (names[-1] if names else "unknown")
        if field == "budget_usd":
            current = re.search(
                r"(?:current approved budget is|budget approved at|approved budget)\s*\$?\s*(\d{5,7})",
                context,
                re.I,
            )
            amounts = re.findall(r"\b\d{6}\b", context)
            return (
                current.group(1) if current else (amounts[-1] if amounts else "unknown")
            )
        return "unknown"

    def chat_json(self, messages: list[dict[str, str]], max_tokens: int | None = None):
        del max_tokens
        self.seen_messages.append(list(messages))
        context = self._reminder_text(messages)
        remaining = self._remaining_fields(messages)
        usage = Usage(
            input_tokens=max(1, len(messages[-1]["content"]) // 4),
            output_tokens=8,
            successful_calls=1,
        )
        self._usage = self._usage.add(usage)
        if not remaining:
            return {"action": "finish", "arguments": {}}, usage, None
        field = remaining[0]
        return (
            {
                "action": f"record_{field}",
                "arguments": {"value": self._extract(field, context)},
            },
            usage,
            None,
        )


class RecordingAdapter:
    """Transparent ingest tracer around an existing baseline adapter."""

    def __init__(self, inner: Any, trace: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._trace = trace

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def ingest(self, events: list[dict[str, Any]]) -> None:
        batch = [
            {
                key: event[key]
                for key in (
                    "role",
                    "content",
                    "evidence_kind",
                    "tool_name",
                    "exit_code",
                )
                if key in event
            }
            for event in events
        ]
        self._trace.append({"arm": self._inner.name, "batch": batch})
        return self._inner.ingest(events)


@pytest.fixture
def gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    spec = ExperimentSpec(
        name="terminal-wrapper-gate",
        suite="mini",
        corpus_path=MINI_CORPUS,
        rubric_path=MINI_RUBRIC,
        agent_llm=ModelProfile(
            provider="mock",
            pricing=PricingSpec(
                input_per_m=Decimal("1.00"),
                output_per_m=Decimal("2.00"),
            ),
        ),
        memory_llm=ModelProfile(provider="mock"),
        execution=ExecutionPolicy(
            agent_mode="cli_simulator",
            ingest_granularity="round",
            top_k=8,
            injection_token_cap=4096,
            budget_cap_usd=Decimal("1.00"),
            scoring_mode="exact",
        ),
        arms=tuple(ArmSpec(adapter=name) for name in BASELINES),
    )

    ingest_trace: list[dict[str, Any]] = []
    original_get_adapter = station.get_adapter

    def _recording_get_adapter(name: str, config: Any, **kwargs: Any) -> Any:
        return RecordingAdapter(
            original_get_adapter(name, config, **kwargs), ingest_trace
        )

    providers: list[ContextGroundedMockProvider] = []

    def _build_provider(
        experiment_spec: ExperimentSpec, answer_key: dict[str, Any]
    ) -> Any:
        del experiment_spec, answer_key
        provider = ContextGroundedMockProvider()
        providers.append(provider)
        return provider

    monkeypatch.setattr(station, "get_adapter", _recording_get_adapter)
    monkeypatch.setattr(station, "_build_agent_provider", _build_provider)

    out_dir = tmp_path / "runs"
    result = run_experiment(spec, out_dir)
    probes: dict[str, list[dict[str, Any]]] = {}
    for arm in BASELINES:
        path = out_dir / spec.name / arm / "probes.jsonl"
        probes[arm] = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    return {
        "result": result,
        "probes": probes,
        "trace": ingest_trace,
        "providers": providers,
        "out_dir": out_dir,
    }


def _expected_ingest_trace() -> list[dict[str, Any]]:
    corpus = load_corpus(MINI_CORPUS)
    trace: list[dict[str, Any]] = []
    for case in corpus["scenarios"]:
        for step in public_replay({"stages": case["stages"]}):
            if step["kind"] != "ingest":
                continue
            for batch in lifecycle_rounds(step["events"]):
                trace.append({"batch": batch})
    return trace


def test_offline_gate_runs_baselines_in_order(gate: dict[str, Any]) -> None:
    result = gate["result"]
    assert result["experiment"] == "terminal-wrapper-gate"
    assert [arm["adapter"] for arm in result["arms"]] == list(BASELINES)
    manifest = json.loads(
        (
            gate["out_dir"] / "terminal-wrapper-gate" / "no_memory" / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["self_test"] is True
    assert manifest["spec"]["execution"]["agent_mode"] == "cli_simulator"
    assert manifest["spec"]["execution"]["ingest_granularity"] == "round"


def test_ingest_rounds_events_order_and_no_duplicates(gate: dict[str, Any]) -> None:
    expected = _expected_ingest_trace()
    assert len(expected) == 6
    assert sum(len(row["batch"]) for row in expected) == 18

    for arm in BASELINES:
        rows = [row for row in gate["trace"] if row["arm"] == arm]
        assert [row["batch"] for row in rows] == [row["batch"] for row in expected]
        flat = [event for row in rows for event in row["batch"]]
        assert len(flat) == 18
        digests = [digest(event) for event in flat]
        assert len(set(digests)) == 18
        metrics = next(m for m in gate["result"]["arms"] if m["adapter"] == arm)
        health = metrics["ingest_health"]
        assert health["rounds_total"] == 6
        assert health["rounds_succeeded"] == 6
        assert health["dropped_rounds_count"] == 0
        assert health["dropped_rounds"] == []


def test_probes_fields_tokens_and_hashes(gate: dict[str, Any]) -> None:
    for arm in BASELINES:
        metrics = next(m for m in gate["result"]["arms"] if m["adapter"] == arm)
        assert metrics["probes_total"] == 3
        assert metrics["fields_total"] == 3
        rows = gate["probes"][arm]
        assert [row["probe_id"] for row in rows] == ["P1", "P2", "P3"]
        assert all(row["steps"] >= 2 for row in rows)
        assert all(row["protocol_repairs"] == 0 for row in rows)
        hashes = [row["rendered_prompt_sha256"] for row in rows]
        assert all(isinstance(value, str) and len(value) == 64 for value in hashes)
        assert len(set(hashes)) == 3
        assert all(row["usage"]["successful_calls"] >= 2 for row in rows)
        assert metrics["tokens"]["agent"]["input_tokens"] > 0
        assert metrics["costs"]["cost_scope"] == "agent_only"
        assert metrics["costs"]["actual_provider_usd"] is None

        if arm == "no_memory":
            assert metrics["probes_passed"] == 0
            assert metrics["fields_correct"] == 0
            assert all(row["context_items"] == 0 for row in rows)
            assert all(row["injection_tokens"] == 0 for row in rows)
            assert all(set(row["answer"].values()) == {"unknown"} for row in rows)
        else:
            assert metrics["probes_passed"] == 3
            assert metrics["fields_correct"] == 3
            assert all(row["context_items"] > 0 for row in rows)
            assert all(row["injection_tokens"] > 0 for row in rows)
            assert all(row["answer"] == EXPECTED_GOLD[row["probe_id"]] for row in rows)

    assert [row["context_items"] for row in gate["probes"]["raw_history"]] == [
        9,
        18,
        18,
    ]


def test_cli_simulator_wrapped_prompts_are_recorded(gate: dict[str, Any]) -> None:
    assert len(gate["providers"]) == len(BASELINES)
    for arm, provider in zip(BASELINES, gate["providers"]):
        assert len(provider.seen_messages) == 6  # 3 probes x (record + finish)
        assert all(
            message["role"] == "system"
            and message["content"] == CLI_SIMULATOR_SYSTEM_PROMPT
            for messages in provider.seen_messages
            for message in messages[:1]
        )
        reminders = [
            ContextGroundedMockProvider._reminder_text(m)
            for m in provider.seen_messages
        ]
        if arm == "no_memory":
            assert all(text == "" for text in reminders)
        else:
            assert all(text for text in reminders)
            assert any("Miguel Santos" in text for text in reminders)
            assert any("2026-07-24" in text for text in reminders)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
