"""Codex CLI session/messages schema conversion tests (v3 Chat Completions)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.schema import load_corpus  # noqa: E402
from harness.session_schema import (  # noqa: E402
    SCHEMA_VERSION,
    iter_probes,
    load_sessions,
    probe_messages,
    render_provider_messages,
    session_messages,
    validate_sessions,
)


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


converter = _load_module(
    "convert_corpus_to_sessions", ROOT / "tools" / "convert_corpus_to_sessions.py"
)

# suite, scenarios, probes, messages, synthetic assistant messages
SUITES = [
    ("memory-lifecycle-2026-11-22", 12, 24, 3387, 36),
    ("memory-lifecycle-2026-11-22-v2", 12, 24, 3387, 36),
    ("mini-15-rounds", 1, 3, 23, 5),
]
_MESSAGE_KEYS = {
    "system": {"role", "content"},
    "user": {"role", "content"},
    "assistant": {"role", "content", "tool_calls"},
    "tool": {"role", "tool_call_id", "content"},
}
_GOLD_FIELDS = {
    "evidence_kind",
    "expected",
    "forbidden",
    "evidence_sources",
    "action_task",
    "agent_view",
    "tool_input",
    "response_item",
    "function_call",
    "function_call_output",
}
_MESSAGE_BENCHMARK_FIELDS = _GOLD_FIELDS | {
    "source_key",
    "is_error",
    "exit_code",
    "original_id",
    "synthetic",
    "reason",
}
_META_BENCHMARK_FIELDS = _GOLD_FIELDS
_META_KEYS = {
    "source_key",
    "original_id",
    "is_error",
    "exit_code",
    "synthetic",
    "reason",
}


def _paths(suite: str) -> tuple[Path, Path, Path]:
    base = (
        ROOT / "data" / suite
        if suite.startswith("memory-")
        else ROOT / "examples" / suite
    )
    return (
        base / "corpus.json",
        base / "rubric.json",
        base / "sessions.json",
    )


def _replay_pending(messages: list[dict[str, object]]) -> list[str]:
    """Independent tool call/result replay for cross-checks."""
    seen: set[str] = set()
    pending: list[str] = []
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls", []):
                assert call["id"] not in seen
                seen.add(call["id"])
                pending.append(call["id"])
        elif message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
    return pending


def _fixture() -> dict[str, object]:
    """A minimal valid v3 suite for validator rejection tests."""
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": "test",
        "source": {
            "corpus": "corpus.json",
            "rubric": "rubric.json",
            "corpus_sha256": "a" * 64,
        },
        "scenarios": [
            {
                "schema_version": SCHEMA_VERSION,
                "id": "T",
                "session": {
                    "session_id": "thr_T",
                    "cwd": "/workspace",
                    "model": None,
                    "originator": "codex_cli_rs",
                    "cli_version": "codex-cli-sim",
                    "synthetic": True,
                },
                "turns": [{"turn_id": "T-T1", "message_start": 0, "message_end": 4}],
                "messages": [
                    {"role": "user", "content": "question"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1_0",
                                "type": "function",
                                "function": {
                                    "name": "search",
                                    "arguments": '{"q":"x"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1_0",
                        "content": "result",
                    },
                    {"role": "assistant", "content": "answer"},
                ],
                "meta": [
                    {"source_key": "1"},
                    {"source_key": "2"},
                    {"source_key": "3"},
                    {"source_key": "4"},
                ],
                "probes": [
                    {"id": "T-P1", "user_message": "follow-up?", "rubric_ref": "T-P1"}
                ],
                "checkpoints": [
                    {
                        "probe_id": "T-P1",
                        "stage_id": "T-S1",
                        "turn_id": "T-T1",
                        "message_count": 4,
                    }
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    "suite,scenario_count,probe_count,message_count,synthetic_count", SUITES
)
def test_converted_suite_matches_legacy_counts(
    suite: str,
    scenario_count: int,
    probe_count: int,
    message_count: int,
    synthetic_count: int,
) -> None:
    corpus_path, rubric_path, sessions_path = _paths(suite)
    corpus = load_corpus(corpus_path)
    sessions = load_sessions(sessions_path, rubric_path)

    assert sessions["schema_version"] == SCHEMA_VERSION
    assert len(sessions["scenarios"]) == scenario_count
    assert {s["id"] for s in sessions["scenarios"]} == {
        c["id"] for c in corpus["scenarios"]
    }
    assert sum(len(s["messages"]) for s in sessions["scenarios"]) == message_count
    assert sum(len(s["probes"]) for s in sessions["scenarios"]) == probe_count
    assert sum(
        m.get("synthetic") is True for s in sessions["scenarios"] for m in s["meta"]
    ) == (synthetic_count)
    assert sum(len(p["probes"]) for c in corpus["scenarios"] for p in c["stages"]) == (
        probe_count
    )
    assert json.loads(rubric_path.read_text(encoding="utf-8"))["probe_count"] == (
        probe_count
    )


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_messages_are_pure_chat_completions(suite: str) -> None:
    _, _, sessions_path = _paths(suite)
    sessions = load_sessions(sessions_path)
    raw = sessions_path.read_text(encoding="utf-8")

    for forbidden in (
        '"response_item"',
        '"function_call"',
        '"function_call_output"',
        '"Session.Message.Info"',
        '"expected"',
        '"forbidden"',
        '"evidence_sources"',
        '"action_task"',
        '"agent_view"',
    ):
        assert forbidden not in raw

    for scenario in sessions["scenarios"]:
        assert set(scenario["session"]) == {
            "session_id",
            "cwd",
            "model",
            "originator",
            "cli_version",
            "synthetic",
        }
        assert scenario["session"]["session_id"] == f"thr_{scenario['id']}"
        assert scenario["session"]["cwd"] == "/workspace"
        assert scenario["session"]["model"] is None
        assert scenario["session"]["originator"] == "codex_cli_rs"
        assert scenario["session"]["cli_version"] == "codex-cli-sim"
        assert scenario["session"]["synthetic"] is True
        for message in session_messages(scenario):
            assert set(message) <= _MESSAGE_KEYS[message["role"]]
            assert not (_MESSAGE_BENCHMARK_FIELDS & set(message))
            assert isinstance(message["content"], str)
            if message["role"] == "assistant":
                for call in message.get("tool_calls", []):
                    assert set(call) == {"id", "type", "function"}
                    assert call["type"] == "function"
                    assert set(call["function"]) == {"name", "arguments"}
                    arguments = json.loads(call["function"]["arguments"])
                    assert isinstance(arguments, dict)
            if message["role"] == "tool":
                assert isinstance(message["tool_call_id"], str)


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_meta_is_index_aligned_with_messages(suite: str) -> None:
    corpus_path, _, sessions_path = _paths(suite)
    sources = load_corpus(corpus_path)["sources"]
    sessions = load_sessions(sessions_path)

    for scenario in sessions["scenarios"]:
        messages = scenario["messages"]
        assert len(scenario["meta"]) == len(messages)
        for message, meta in zip(messages, scenario["meta"]):
            assert isinstance(meta["source_key"], str) and meta["source_key"]
            assert set(meta) <= _META_KEYS
            assert not (_META_BENCHMARK_FIELDS & set(meta))
            source = sources[meta["source_key"]]
            if message["role"] == "tool":
                assert message["content"] == source["content"]
                if isinstance(source.get("exit_code"), int):
                    assert meta["exit_code"] == source["exit_code"]
                    assert meta["is_error"] == (source["exit_code"] != 0)
                else:
                    assert "is_error" not in meta
                    assert "exit_code" not in meta


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_messages_preserve_event_order_and_provenance(suite: str) -> None:
    corpus_path, _, sessions_path = _paths(suite)
    corpus = load_corpus(corpus_path)
    sessions = load_sessions(sessions_path)
    sources = corpus["sources"]

    for legacy, scenario in zip(corpus["scenarios"], sessions["scenarios"]):
        events = [event for stage in legacy["stages"] for event in stage["events"]]
        assert [
            m["source_key"] for m in scenario["meta"] if not m.get("synthetic")
        ] == [e["source_key"] for e in events]
        for message, meta in zip(scenario["messages"], scenario["meta"]):
            if meta.get("synthetic"):
                continue
            source = sources[meta["source_key"]]
            assert message["role"] == source["role"]
            if not (source["role"] == "assistant" and source.get("tool_calls_present")):
                assert message["content"] == source["content"]
            if message["role"] == "assistant":
                for call in message.get("tool_calls", []):
                    assert call["id"].startswith(f"call_{meta['source_key']}_")


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_tool_calls_and_results_are_linked(suite: str) -> None:
    _, _, sessions_path = _paths(suite)
    sessions = load_sessions(sessions_path)
    placeholders = 0

    for scenario in sessions["scenarios"]:
        seen: set[str] = set()
        used: set[str] = set()
        for message in scenario["messages"]:
            if message["role"] == "assistant":
                for call in message.get("tool_calls", []):
                    assert call["id"] not in seen
                    seen.add(call["id"])
                    arguments = json.loads(call["function"]["arguments"])
                    if arguments.get("__placeholder__") is True:
                        placeholders += 1
                        assert arguments["reason"] == "tool_input_unavailable_in_source"
                        assert arguments["source_key"]
            if message["role"] != "tool":
                continue
            call_id = message["tool_call_id"]
            assert call_id in seen
            assert call_id not in used
            used.add(call_id)
        assert seen == used
        assert not _replay_pending(scenario["messages"])
    assert placeholders > 0


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_synthetic_assistant_is_separate(suite: str) -> None:
    _, _, sessions_path = _paths(suite)
    sessions = load_sessions(sessions_path)
    found = 0

    for scenario in sessions["scenarios"]:
        messages = scenario["messages"]
        for index, meta in enumerate(scenario["meta"]):
            if meta.get("synthetic") is not True:
                continue
            found += 1
            message = messages[index]
            assert message["role"] == "assistant"
            assert message["content"] == ""
            assert len(message["tool_calls"]) == 1
            assert meta["reason"] in {
                "missing_tool_call",
                "unparseable_tool_call_wrapper",
            }
            arguments = json.loads(message["tool_calls"][0]["function"]["arguments"])
            assert arguments["__placeholder__"] is True
            call_id = message["tool_calls"][0]["id"]
            result = messages[index + 1]
            assert result["role"] == "tool"
            assert result["tool_call_id"] == call_id
            # the synthetic call is its own message, never appended to an
            # earlier textual assistant message
            for earlier in messages[:index]:
                if earlier["role"] == "assistant":
                    assert call_id not in {
                        c["id"] for c in earlier.get("tool_calls", [])
                    }
    assert found > 0

    if suite == "mini-15-rounds":
        scenario = sessions["scenarios"][0]
        assert scenario["messages"][1]["content"]
        assert "tool_calls" not in scenario["messages"][1]
        assert scenario["meta"][2]["synthetic"] is True
        assert scenario["messages"][2]["role"] == "assistant"
        assert scenario["messages"][3]["role"] == "tool"


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_turns_and_checkpoints_align(suite: str) -> None:
    corpus_path, _, sessions_path = _paths(suite)
    corpus = load_corpus(corpus_path)
    sessions = load_sessions(sessions_path)

    for legacy, scenario in zip(corpus["scenarios"], sessions["scenarios"]):
        messages = scenario["messages"]
        turns = scenario["turns"]
        assert turns[0]["message_start"] == 0
        assert turns[-1]["message_end"] == len(messages)
        bounds: dict[str, tuple[int, int]] = {}
        previous_end = 0
        for turn in turns:
            start, end = turn["message_start"], turn["message_end"]
            assert start == previous_end and start < end
            assert messages[start]["role"] == "user"
            assert all(m["role"] != "user" for m in messages[start + 1 : end])
            bounds[turn["turn_id"]] = (start, end)
            previous_end = end

        legacy_stage_events = {
            stage["id"]: len(stage["events"]) for stage in legacy["stages"]
        }
        probe_ids = {p["id"] for s in legacy["stages"] for p in s.get("probes", [])}
        assert {c["probe_id"] for c in scenario["checkpoints"]} == probe_ids
        for checkpoint in scenario["checkpoints"]:
            count = checkpoint["message_count"]
            start, end = bounds[checkpoint["turn_id"]]
            assert start < count <= end
            assert count >= legacy_stage_events[checkpoint["stage_id"]]
            assert not _replay_pending(messages[:count])


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_probes_are_separate_and_gold_does_not_leak(suite: str) -> None:
    corpus_path, rubric_path, sessions_path = _paths(suite)
    corpus = load_corpus(corpus_path)
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
    sessions = load_sessions(sessions_path, rubric_path)

    legacy_ids = [
        probe["id"]
        for case in corpus["scenarios"]
        for stage in case["stages"]
        for probe in stage.get("probes", [])
    ]
    session_ids = [p["id"] for p in iter_probes(sessions)]
    assert session_ids == legacy_ids
    assert set(session_ids) == {p["id"] for p in rubric["probes"]}
    for scenario in sessions["scenarios"]:
        history = {m["content"] for m in scenario["messages"]}
        for probe in scenario["probes"]:
            assert set(probe) == {"id", "user_message", "rubric_ref"}
            assert probe["user_message"] not in history
            assert probe["rubric_ref"] == probe["id"]


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_render_provider_messages_are_clean(suite: str) -> None:
    _, _, sessions_path = _paths(suite)
    sessions = load_sessions(sessions_path)

    for scenario in sessions["scenarios"]:
        assert render_provider_messages(scenario) == session_messages(scenario)
        checkpoints = {c["probe_id"]: c for c in scenario["checkpoints"]}
        for probe in scenario["probes"]:
            rendered = render_provider_messages(scenario, probe["id"])
            expected_prefix = probe_messages(scenario, probe["id"])
            assert rendered == expected_prefix + [
                {"role": "user", "content": probe["user_message"]}
            ]
            assert len(rendered) == checkpoints[probe["id"]]["message_count"] + 1
            assert not _replay_pending(rendered)
            assert all(set(m) <= _MESSAGE_KEYS[m["role"]] for m in rendered)
            # no_memory baseline: only the probe prompt, no history
            assert render_provider_messages(
                scenario, probe["id"], include_history=False
            ) == [{"role": "user", "content": probe["user_message"]}]


@pytest.mark.parametrize("suite", [s[0] for s in SUITES])
def test_conversion_is_deterministic(suite: str, tmp_path: Path) -> None:
    corpus_path, rubric_path, sessions_path = _paths(suite)
    target = tmp_path / "sessions.json"
    converter.convert_file(corpus_path, rubric_path, target)
    assert target.read_bytes() == sessions_path.read_bytes()


def test_validator_accepts_minimal_fixture() -> None:
    fixture = _fixture()
    validate_sessions(fixture, {"probes": [{"id": "T-P1"}]})


def test_loader_rejects_gold_and_broken_links() -> None:
    good = _fixture()

    leak = copy.deepcopy(good)
    leak["scenarios"][0]["expected"] = {"P1": "2026-07-24"}
    with pytest.raises(ValueError, match="scoring material leaked"):
        validate_sessions(leak)

    benchmark_field = copy.deepcopy(good)
    benchmark_field["scenarios"][0]["messages"][0]["source_key"] = "1"
    with pytest.raises(ValueError, match="unexpected message keys"):
        validate_sessions(benchmark_field)

    meta_mismatch = copy.deepcopy(good)
    meta_mismatch["scenarios"][0]["meta"].pop()
    with pytest.raises(ValueError, match="meta length"):
        validate_sessions(meta_mismatch)

    broken = copy.deepcopy(good)
    tool = broken["scenarios"][0]["messages"][2]
    tool["tool_call_id"] = "call_missing"
    with pytest.raises(ValueError, match="unknown call"):
        validate_sessions(broken)

    duplicate = copy.deepcopy(good)
    scenario = duplicate["scenarios"][0]
    scenario["messages"].insert(3, copy.deepcopy(scenario["messages"][2]))
    scenario["meta"].insert(3, copy.deepcopy(scenario["meta"][2]))
    scenario["turns"][0]["message_end"] = 5
    with pytest.raises(ValueError, match="out of order or duplicated"):
        validate_sessions(duplicate)

    duplicate_call = copy.deepcopy(good)
    calls = duplicate_call["scenarios"][0]["messages"][1]["tool_calls"]
    calls.append(copy.deepcopy(calls[0]))
    with pytest.raises(ValueError, match="duplicate tool call id"):
        validate_sessions(duplicate_call)

    interrupted = copy.deepcopy(good)
    interrupted["scenarios"][0]["messages"].insert(
        2, {"role": "user", "content": "interruption"}
    )
    interrupted["scenarios"][0]["meta"].insert(2, {"source_key": "x"})
    interrupted["scenarios"][0]["turns"] = [
        {"turn_id": "T-T1", "message_start": 0, "message_end": 2},
        {"turn_id": "T-T2", "message_start": 2, "message_end": 5},
    ]
    with pytest.raises(ValueError, match="user turn interrupts tool calls"):
        validate_sessions(interrupted)

    dangling = copy.deepcopy(good)
    dangling_scenario = dangling["scenarios"][0]
    dangling_scenario["messages"] = dangling_scenario["messages"][:2]
    dangling_scenario["meta"] = dangling_scenario["meta"][:2]
    dangling_scenario["turns"][0]["message_end"] = 2
    with pytest.raises(ValueError, match="dangling tool calls"):
        validate_sessions(dangling)

    bad_checkpoint = copy.deepcopy(good)
    bad_checkpoint["scenarios"][0]["checkpoints"][0]["message_count"] = 5
    with pytest.raises(ValueError, match="not inside its turn"):
        validate_sessions(bad_checkpoint)

    bad_session = copy.deepcopy(good)
    bad_session["scenarios"][0]["session"]["model"] = "gpt-5"
    with pytest.raises(ValueError, match="model must be runtime-provided"):
        validate_sessions(bad_session)

    bad_rubric = {"probes": [{"id": "T-P2"}]}
    with pytest.raises(ValueError, match="rubric probe ids differ"):
        validate_sessions(good, bad_rubric)


def test_assistant_message_between_call_and_result_is_rejected() -> None:
    broken = _fixture()
    scenario = broken["scenarios"][0]
    scenario["messages"].insert(2, {"role": "assistant", "content": "interim"})
    scenario["meta"].insert(2, {"source_key": "x"})
    scenario["turns"][0]["message_end"] = 5

    with pytest.raises(ValueError, match="assistant message interrupts tool calls"):
        validate_sessions(broken)


def test_probe_without_checkpoint_is_rejected() -> None:
    good = _fixture()

    no_checkpoint = copy.deepcopy(good)
    no_checkpoint["scenarios"][0]["checkpoints"] = []
    with pytest.raises(ValueError, match="checkpoints do not cover all probes"):
        validate_sessions(no_checkpoint)

    with pytest.raises(ValueError, match="no checkpoint for probe"):
        probe_messages(no_checkpoint["scenarios"][0], "T-P1")


def test_checkpoints_must_cover_all_probes() -> None:
    incomplete = _fixture()
    scenario = incomplete["scenarios"][0]
    scenario["probes"].append(
        {"id": "T-P2", "user_message": "second?", "rubric_ref": "T-P2"}
    )

    with pytest.raises(ValueError, match="checkpoints do not cover all probes"):
        validate_sessions(incomplete)


def test_legacy_corpus_loader_still_works() -> None:
    for suite, _, _, _, _ in SUITES:
        corpus_path, _, _ = _paths(suite)
        expected = 4 if suite.endswith("-v2") or suite == "mini-15-rounds" else 3
        assert load_corpus(corpus_path)["schema_version"] == expected
