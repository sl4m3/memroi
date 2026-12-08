"""Wire-level tests for the canonical plain Chat Completions protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_plain_protocol as spp  # noqa: E402
from harness import session_schema as ss  # noqa: E402
from harness.session_action_baselines import (  # noqa: E402
    ContextOverflow,
    canonical_json,
    digest_text,
    token_count,
)

MINI = ROOT / "examples" / "mini-15-rounds"
REAL = ROOT / "data" / "memory-lifecycle-2026-11-22"
GOLD_KEYS = (
    "expected",
    "forbidden",
    "accepted",
    "evidence_source",
    "evidence_kind",
    "source_key",
    "is_error",
    "exit_code",
    "synthetic",
    "rubric_ref",
)


def mini_scenario(probe_id: str = "P1") -> dict:
    sessions = ss.load_sessions(MINI / "sessions.json", MINI / "rubric.json")
    return next(
        scenario
        for scenario in sessions["scenarios"]
        if any(probe["id"] == probe_id for probe in scenario["probes"])
    )


def probe_message(scenario: dict, probe_id: str) -> str:
    return next(
        probe["user_message"] for probe in scenario["probes"] if probe["id"] == probe_id
    )


def assert_no_gold_keys(value: object) -> None:
    """Check object keys only: frozen tool-call arguments may quote source ids."""

    if isinstance(value, dict):
        for key, child in value.items():
            assert key not in GOLD_KEYS, key
            assert_no_gold_keys(child)
    elif isinstance(value, list):
        for child in value:
            assert_no_gold_keys(child)


def test_protocol_constants_and_system_prompt_have_no_gold() -> None:
    assert spp.PLAIN_PROTOCOL == "plain"
    assert spp.SESSION_SCHEMA_VERSION == 3
    assert spp.PROMPT_POLICY == "reduced_v1"
    assert spp.REDUCER_VERSION == "reduced_v1"
    assert spp.PLAIN_PROTOCOL_VERSION >= 1
    body = json.dumps(spp.PLAIN_SYSTEM_PROMPT, ensure_ascii=False)
    for key in GOLD_KEYS:
        assert key not in body
    assert spp.plain_system_prompt("en").startswith("Answer in English. ")
    assert spp.plain_system_prompt("ru").startswith("Answer in Russian. ")


def test_protocol_no_memory_wire_is_exact() -> None:
    scenario = mini_scenario("P1")
    built = spp.build_plain_conversation(
        messages=ss.probe_messages(scenario, "P1"),
        probe_message=probe_message(scenario, "P1"),
        arm="no_memory",
        language="en",
    )
    wire = built["conversation"]
    assert [message["role"] for message in wire] == ["system", "user"]
    assert wire[0]["content"] == spp.plain_system_prompt("en")
    assert wire[1]["content"] == built["prompt"]
    assert built["prompt"] == built["original_prompt"]
    assert built["prompt_reduction"]["removed"] == []
    assert built["injection_role"] is None
    assert built["injected_item_count"] == 0
    assert "Answer with the date only" in wire[1]["content"]
    assert (
        "Response fields (one literal value per field): deployment_window"
        in wire[1]["content"]
    )
    assert_no_gold_keys(wire)


def test_protocol_raw_history_wire_is_verbatim_prefix() -> None:
    scenario = mini_scenario("P2")
    prefix = ss.probe_messages(scenario, "P2")
    assert len(prefix) == 23
    built = spp.build_plain_conversation(
        messages=prefix,
        probe_message=probe_message(scenario, "P2"),
        arm="raw_history",
        language="en",
    )
    wire = built["conversation"]
    assert [message["role"] for message in wire] == (
        ["system"] + [message["role"] for message in prefix] + ["user"]
    )
    assert wire[1:-1] == prefix
    assert wire[-1]["content"] == built["prompt"]
    assert any(message.get("tool_calls") for message in wire)
    assert any(message["role"] == "tool" for message in wire)
    assert built["injected_item_count"] == 23
    assert built["injection_role"] is None
    assert built["memory"]["tokens"] == token_count(canonical_json(prefix))
    assert_no_gold_keys(wire)
    assert probe_message(scenario, "P2") not in canonical_json(prefix)


def test_protocol_fts5_has_one_developer_injection() -> None:
    scenario = mini_scenario("P2")
    original = probe_message(scenario, "P2")
    built = spp.build_plain_conversation(
        messages=ss.probe_messages(scenario, "P2"),
        probe_message=original,
        arm="sqlite_fts5",
        language="en",
    )
    wire = built["conversation"]
    assert [message["role"] for message in wire] == ["system", "developer", "user"]
    assert wire[1]["content"].startswith("M1: ")
    assert built["injection_role"] == "developer"
    assert built["injected_item_count"] == 8
    assert built["memory"]["diagnostics"]["query_digest"] == digest_text(original)
    assert built["memory"]["diagnostics"]["fallback"] is False
    assert built["memory"]["omitted_count"] <= 8
    assert wire[-1]["content"] == built["prompt"]


def test_protocol_reducer_removes_action_scaffolding_only() -> None:
    sessions = ss.load_sessions(REAL / "sessions.json", REAL / "rubric.json")
    scenario = next(s for s in sessions["scenarios"] if s["id"] == "I1")
    original = probe_message(scenario, "I1-P1")
    first = spp.reduce_probe_message(original)
    second = spp.reduce_probe_message(original)
    assert first == second
    assert {item["kind"] for item in first["removed"]} == {
        "action_scaffolding_sentence",
        "initial_observation",
        "available_actions_block",
    }
    reduced = first["text"]
    assert "through its action" not in reduced
    assert "Initial observation" not in reduced
    assert "Available actions" not in reduced
    assert reduced.startswith("Goal: ")
    assert "Response fields (one literal value per field): diarizer, device" in reduced
    assert first["original_digest"] == digest_text(original)
    assert first["reduced_digest"] == digest_text(reduced)
    for item in first["removed"]:
        assert item["digest"] == digest_text(item["text"])


def test_protocol_reducer_preserves_format_hints() -> None:
    scenario = mini_scenario("P3")
    candidate = probe_message(scenario, "P3")
    reduced = spp.reduce_probe_message(candidate)["text"]
    assert "Digits only" in reduced
    assert "Response fields" in reduced
    assert reduced == candidate


def test_protocol_checkpoint_is_mandatory() -> None:
    scenario = mini_scenario("P1")
    with pytest.raises(ValueError, match="no checkpoint"):
        ss.probe_messages(scenario, "P1-unknown")


def test_protocol_developer_fallback_merges_into_system() -> None:
    scenario = mini_scenario("P2")
    built = spp.build_plain_conversation(
        messages=ss.probe_messages(scenario, "P2"),
        probe_message=probe_message(scenario, "P2"),
        arm="sqlite_fts5",
        language="en",
    )
    folded = spp.fold_developer_into_system(built["conversation"])
    assert [message["role"] for message in folded].count("developer") == 0
    assert (
        folded[0]["content"]
        == spp.plain_system_prompt("en") + "\n\n" + built["conversation"][1]["content"]
    )
    assert folded[-1]["content"] == built["prompt"]


def test_protocol_context_overflow_is_visible() -> None:
    scenario = mini_scenario("P2")
    with pytest.raises(ContextOverflow, match="budget"):
        spp.build_plain_conversation(
            messages=ss.probe_messages(scenario, "P2"),
            probe_message=probe_message(scenario, "P2"),
            arm="raw_history",
            context_budget_tokens=1,
        )
