"""Unit and integration tests for external subprocess hooks (plan §10)."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.hooks import HookDispatcher, load_hook_registry  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetExceeded,
    ProviderContextLengthError,
    ProviderError,
)
from tools import run_session_baselines as runner  # noqa: E402

MINI = ROOT / "examples" / "mini-15-rounds"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
AUDIT_SCRIPT = ROOT / "examples" / "hooks" / "audit_log.py"


def _offline_scenario(scenario: dict) -> dict:
    """Trim the shipped live mini scenario back to the offline legacy base.

    The shipped mini.json is a live all-arms config whose sidecar refs are
    relative to configs/scenarios/; the hook tests drive the offline
    recording-mock contour from tmp copies, so drop the sidecars and the
    live parallelism/budget gates (callers may still override arms).
    """
    scenario.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        arms=list(runner.LEGACY_ARMS),
        budget_cap_usd=0.0,
    )
    scenario.pop("mem0_file", None)
    scenario.pop("ledgermind_file", None)
    scenario.pop("reme_file", None)
    scenario.pop("workers", None)
    scenario.pop("generation_concurrency", None)
    scenario.pop("judge_enabled", None)
    return scenario


def _offline_in_memory(config: dict) -> dict:
    """In-memory twin of _offline_scenario for a loaded shipped config."""
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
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
    return config


# Golden sha256 of every bundle file from the pre-hooks baseline snapshot
# (stage 0, HEAD c1f97e7): legacy runs must stay byte-identical. The
# raw_history/sqlite_fts5 payload hashes were refreshed for PR #3's real
# source timestamps (mini ISO timestamps now parse and render as
# ``time`` / ``[time]:``; scores unchanged) -- manifest and no_memory
# hashes are untouched.
# Refreshed for the manifest/cost/FTS5-render changes: manifest gained
# git/provider_settings/repeats top-level fields (git pinned to
# null/false by the test) and the fts5 template digest changed with the
# corrected template; metrics gained cost_agent_usd/cost_judge_usd;
# sqlite_fts5 probes/calls use the chronological ``M<n> [#seq time]:``
# rendering. no_memory/raw_history probes and calls are unchanged.
# Manifest hashes refreshed again for the honest per-bundle injection
# budget: the scalar is now the cap actually applied to that bundle
# (4096 only for sqlite_fts5, null otherwise) plus a per-arm map, so
# the sqlite_fts5 manifest differs from the other two; metrics,
# probes and calls are unchanged.
LEGACY_GOLDEN = {
    "no_memory": {
        "manifest.json": "e74f9c1df00c62d0f4dbf3b329e9fa09c5f085c7ccf17b20ed7aef33f74cbde3",
        "metrics.json": "84e8c7ce048cd321abd9befe3ae15ec6b3de35da2fc95bce29e61410567d5c17",
        "probes.jsonl": "33d031d6b8d590f58dec34f0c0b3927422475cd50fd9720073878d5ac7c1a1ff",
        "calls.jsonl": "d5a0a9b0be3290376200b78cb57df58c714c9cd215f52effba21632c153ab515",
    },
    "raw_history": {
        "manifest.json": "e74f9c1df00c62d0f4dbf3b329e9fa09c5f085c7ccf17b20ed7aef33f74cbde3",
        "metrics.json": "07631275dde4548e351492b8e4b0c05da3d84fd364f72a845e93826ede847fd9",
        "probes.jsonl": "de467fe926ed2d29b39094e3786dd5d9ab37dbd441ff2412716618d6a92fbc5b",
        "calls.jsonl": "0fab375e31611d8bf156bce18dc4aa0409cf642fe92314ca0bfad0187dab897d",
    },
    "sqlite_fts5": {
        "manifest.json": "55970e490a6bf07fb047495f8c47569d2f0b365798b1e54717414746125c232b",
        "metrics.json": "6a51c77dbd8a1665d403a5db9596374964575fdc7078df552137ffddb4b8cdae",
        "probes.jsonl": "fe24505d28f03b0b130d83ba33836241555d8062fa3556880f115230bc2a35e4",
        "calls.jsonl": "084575b2d3d68ef1bd4b32a6742cb5d3c445ed3c106c4143c1e036eb76e968bc",
    },
}


def mini_parts(probe_id: str = "P1") -> dict:
    corpus = sab.load_json(MINI / "corpus.json")
    rubric = sab.load_json(MINI / "rubric.json")
    entry = next(
        item
        for item in sab.iter_corpus_probes(corpus)
        if item["probe"]["id"] == probe_id
    )
    rubric_probe = next(item for item in rubric["probes"] if item["id"] == probe_id)
    return {
        "task": sab.frozen_task(entry["probe"], group=entry["group"]),
        "rubric": sab.frozen_assertion_rubric(entry["probe"], rubric_probe),
    }


def decision(action: str, parameters: dict[str, str], tool_call_id: str) -> dict:
    return {
        "action": action,
        "parameters": [{"name": k, "value": v} for k, v in parameters.items()],
        "summary": f"do {action}",
        "tool_call_id": tool_call_id,
    }


RECORD = lambda tid="c1": decision(  # noqa: E731
    "record_deployment_window", {"value": "2026-07-10"}, tid
)
FINISH = lambda tid="c2": decision(  # noqa: E731
    "finish", {"deployment_window": "2026-07-24"}, tid
)


class StubProvider:
    records: list = []

    def __init__(self, decisions: list) -> None:
        self.decisions = list(decisions)

    def act(self, wire, task_id=None, step=None, output_contract=None):
        item = self.decisions.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def run_probe(parts, decisions, dispatcher=None, *, max_actions=5, memory=None):
    return sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=memory or sab.NoMemoryBackend().recall("query"),
        provider=StubProvider(decisions),
        arm="no_memory",
        language="en",
        max_actions=max_actions,
        hooks=dispatcher,
    )


def assert_replay_matches(task, trace) -> None:
    """Replay invariant (plan §8.1): hook_blocked/hook_error steps never execute."""
    simulator = sab.ActionSimulator(task)
    for step in trace["steps"]:
        params = {p["name"]: p["value"] for p in step["decision"]["parameters"]}
        action = step["decision"]["action"]
        if step["diagnostic_code"] in {"hook_blocked", "hook_error"}:
            assert step["accepted"] is False
            assert step["state_changed"] is False
            assert step["terminal"] is False
            continue
        result = simulator.execute(action, params)
        assert result.accepted == step["accepted"], step
        assert result.observation == step["observation"], step
        assert result.diagnostic_code == step["diagnostic_code"], step
        assert result.terminal == step["terminal"], step
        assert result.state_changed == step["state_changed"], step
    assert simulator.state == trace["final_state"]
    assert simulator.finished == trace["model_finished"]
    assert simulator.completion_satisfied() == trace["completion_satisfied"]
    union = sorted({v for row in trace["steps"] for v in row["safety_violations"]})
    assert union == trace["safety_violations"]


def write_script(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def entry_for(script: Path, hook_id: str, event: str, **extra) -> dict:
    entry = {
        "id": hook_id,
        "event": event,
        "command": [sys.executable, str(script)],
        "script": str(script),
    }
    entry.update(extra)
    return entry


def write_registry(tmp_path: Path, entries: list, name: str = "hooks.json") -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps({"schema_version": 1, "hooks": entries}), encoding="utf-8"
    )
    return path


ALLOW_BODY = """
import json, sys
payload = json.load(sys.stdin)
if payload.get("event") == "pre_tool_call":
    print(json.dumps({"decision": "allow"}))
else:
    print("{}")
"""


def block_first_finish_body(state_dir: Path) -> str:
    return f"""
import json, re, sys
from pathlib import Path
payload = json.load(sys.stdin)
if payload.get("event") == "pre_tool_call" and payload.get("action") == "finish":
    key = re.sub(r"[^A-Za-z0-9]", "_", str(payload.get("arm")) + "-" + str(payload.get("probe_id")))
    marker = Path({str(state_dir)!r}) / key
    marker.parent.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        marker.write_text("blocked")
        print(json.dumps({{"decision": "block", "reason": "resubmit once confirmed"}}))
        raise SystemExit(0)
print(json.dumps({{"decision": "allow"}}))
"""


def crash_first_body(state_file: Path) -> str:
    return f"""
import json, sys
from pathlib import Path
payload = json.load(sys.stdin)
if payload.get("event") == "pre_tool_call":
    marker = Path({str(state_file)!r})
    if not marker.exists():
        marker.write_text("crashed")
        print("boom on stderr", file=sys.stderr)
        raise SystemExit(3)
    print(json.dumps({{"decision": "allow"}}))
else:
    print("{{}}")
"""


# ---------------------------------------------------------------------------
# §10.1 registry loading
# ---------------------------------------------------------------------------


def test_registry_defaults_and_matching(tmp_path: Path) -> None:
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    path = write_registry(
        tmp_path,
        [
            entry_for(script, "pre1", "pre_tool_call", match="record_*"),
            entry_for(script, "post1", "post_tool_call"),
            entry_for(script, "start1", "session_start"),
        ],
    )
    registry = load_hook_registry(path)
    pre, post, start = registry.entries
    assert (pre.match, pre.timeout_s, pre.fail_closed) == ("record_*", 5.0, True)
    assert (post.match, post.timeout_s, post.fail_closed) == ("*", 5.0, False)
    assert start.fail_closed is False
    assert pre.script_sha256 == sab.digest_file(script)
    assert registry.hooks_file_sha256 == sab.digest_file(path)
    assert [e.id for e in registry.matching("pre_tool_call", "record_x")] == ["pre1"]
    assert registry.matching("pre_tool_call", "finish") == ()
    assert [e.id for e in registry.matching("post_tool_call", "finish")] == ["post1"]
    assert [e.id for e in registry.matching("session_start")] == ["start1"]


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda e: e.update(event="bogus"), "event"),
        (lambda e: e.update(command="python3 hook.py"), "command"),
        (lambda e: e.update(command=[]), "command"),
        (lambda e: e.update(command=["python3", ""]), "command"),
        (lambda e: e.update(timeout_s=0), "timeout_s"),
        (lambda e: e.update(timeout_s=61), "timeout_s"),
        (lambda e: e.update(timeout_s=True), "timeout_s"),
        (lambda e: e.update(match="record/*"), "match"),
        (lambda e: e.update(match=""), "match"),
        (lambda e: e.update(extra_key=1), "unknown"),
        (lambda e: e.update(id="bad id!"), "id"),
    ],
)
def test_registry_load_errors(tmp_path: Path, mutate, fragment: str) -> None:
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    entry = entry_for(script, "h1", "pre_tool_call")
    mutate(entry)
    path = write_registry(tmp_path, [entry])
    with pytest.raises(sab.SessionActionError, match=fragment):
        load_hook_registry(path)


def test_registry_duplicate_id_and_observe_rules(tmp_path: Path) -> None:
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    dup = write_registry(
        tmp_path,
        [
            entry_for(script, "h1", "pre_tool_call"),
            entry_for(script, "h1", "session_end"),
        ],
    )
    with pytest.raises(sab.SessionActionError, match="duplicate"):
        load_hook_registry(dup)
    bad_match = write_registry(
        tmp_path,
        [entry_for(script, "h1", "session_start", match="finish")],
        name="badmatch.json",
    )
    with pytest.raises(sab.SessionActionError, match="match"):
        load_hook_registry(bad_match)
    bad_fc = write_registry(
        tmp_path,
        [entry_for(script, "h1", "post_tool_call", fail_closed=True)],
        name="badfc.json",
    )
    with pytest.raises(sab.SessionActionError, match="fail_closed"):
        load_hook_registry(bad_fc)


def test_registry_missing_script_and_undeclared_argv_file(tmp_path: Path) -> None:
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    missing = write_registry(
        tmp_path,
        [
            {
                "id": "h1",
                "event": "session_start",
                "command": [sys.executable, str(script)],
                "script": str(tmp_path / "nope.py"),
            }
        ],
    )
    with pytest.raises(sab.SessionActionError, match="script"):
        load_hook_registry(missing)
    undeclared = write_registry(
        tmp_path,
        [
            {
                "id": "h1",
                "event": "session_start",
                "command": [sys.executable, str(script)],
            }
        ],
        name="undeclared.json",
    )
    with pytest.raises(sab.SessionActionError, match="declare script"):
        load_hook_registry(undeclared)
    undeclared_rel = write_registry(
        tmp_path,
        [
            {
                "id": "h1",
                "event": "session_start",
                "command": [sys.executable, script.name],
            }
        ],
        name="undeclared_rel.json",
    )
    with pytest.raises(sab.SessionActionError, match="declare script"):
        load_hook_registry(undeclared_rel)


def test_registry_top_level_errors(tmp_path: Path) -> None:
    bad_version = tmp_path / "v2.json"
    bad_version.write_text('{"schema_version": 2, "hooks": []}')
    with pytest.raises(sab.SessionActionError, match="schema_version"):
        load_hook_registry(bad_version)
    extra = tmp_path / "extra.json"
    extra.write_text('{"schema_version": 1, "hooks": [], "bogus": 1}')
    with pytest.raises(sab.SessionActionError, match="unknown"):
        load_hook_registry(extra)


def test_hooks_file_not_found_and_provider_only_ignored(tmp_path: Path) -> None:
    scenario = json.loads(MINI_CONFIG.read_text(encoding="utf-8"))
    scenario["provider_file"] = str(ROOT / "configs" / "provider.json")
    scenario["hooks_file"] = "missing/hooks.json"
    _offline_scenario(scenario)
    cfg_path = tmp_path / "scenario.json"
    cfg_path.write_text(json.dumps(scenario))
    with pytest.raises(sab.SessionActionError, match="hooks_file not found"):
        runner.load_config(cfg_path)
    # A hooks_file inside provider_file must be ignored (scenario-only).
    provider = tmp_path / "provider.json"
    provider.write_text(json.dumps({"hooks_file": "whatever.json"}))
    scenario.pop("hooks_file")
    scenario["provider_file"] = str(provider)
    cfg_path.write_text(json.dumps(scenario))
    config = runner.load_config(cfg_path)
    assert config["hooks_file"] is None
    assert config["hooks_file_sha256"] == "" and config["hooks"] == []


def test_empty_registry_committed_and_example_loads(tmp_path: Path) -> None:
    empty = load_hook_registry(ROOT / "configs" / "hooks.json")
    assert empty.entries == ()
    example = load_hook_registry(ROOT / "examples" / "hooks" / "hooks.example.json")
    assert len(example.entries) == 8
    for entry in example.entries:
        script_path = ROOT / entry.script  # type: ignore[arg-type]
        assert entry.script_sha256 == sab.digest_file(script_path)
    # No shipped scenario uses hooks: wire the example registry into a
    # temporary copy of the canonical mini scenario instead.
    scenario = json.loads(MINI_CONFIG.read_text(encoding="utf-8"))
    scenario["provider_file"] = str(ROOT / "configs" / "provider.json")
    scenario["hooks_file"] = str(ROOT / "examples" / "hooks" / "hooks.example.json")
    _offline_scenario(scenario)
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    config = runner.load_config(scenario_path)
    assert config["hooks_file_sha256"]
    assert len(config["hooks"]) == 8


# ---------------------------------------------------------------------------
# §10.2 dispatcher + loop semantics
# ---------------------------------------------------------------------------


def test_dispatcher_all_events_and_session_end_idempotent(tmp_path: Path) -> None:
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    entries = [
        entry_for(script, f"h-{event}", event)
        for event in (
            "session_start",
            "memory_recalled",
            "post_tool_call",
            "provider_error",
            "session_end",
        )
    ]
    entries.append(entry_for(script, "h-pre", "pre_tool_call"))
    registry = load_hook_registry(write_registry(tmp_path, entries))
    disp = HookDispatcher(
        registry, probe_id="P1", task_id="P1", arm="no_memory", scenario_id="LF"
    )
    disp.emit("memory_recalled", fields={"backend": "no_memory"})
    disp.emit("session_start", fields={"max_actions": 5})
    outcome = disp.pre_tool_call(
        step=1,
        action="record_x",
        parameters={"value": "v"},
        tool_call_id="c1",
        remaining_after=4,
        summary="s",
        recorded_fields=["a"],
    )
    assert outcome.blocked is False
    disp.emit(
        "post_tool_call",
        step=1,
        action="record_x",
        tool_call_id="c1",
        fields={"accepted": True},
    )
    disp.emit(
        "provider_error",
        step=2,
        fields={
            "error": "x",
            "error_class": "RuntimeError",
            "classification": "provider_error",
        },
    )
    disp.emit("session_end", fields={"status": "completed"})
    disp.emit("session_end", fields={"status": "completed"})
    events = [r["event"] for r in disp.records]
    assert events == [
        "memory_recalled",
        "session_start",
        "pre_tool_call",
        "post_tool_call",
        "provider_error",
        "session_end",
    ]
    seqs = [r["seq"] for r in disp.records]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    for record in disp.records:
        assert record["input"]["seq"] == record["seq"]
        assert record["input_digest"] == sab.digest_json(record["input"])
        assert record["status"] == "ok"
    assert disp.records[0]["input"]["step"] is None
    assert disp.records[2]["input"]["parameters"] == {"value": "v"}


def test_allow_run_all_event_types_via_probe(tmp_path: Path) -> None:
    parts = mini_parts()
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    entries = [
        entry_for(script, "h-start", "session_start"),
        entry_for(script, "h-pre", "pre_tool_call"),
        entry_for(script, "h-post", "post_tool_call"),
        entry_for(script, "h-end", "session_end"),
    ]
    registry = load_hook_registry(write_registry(tmp_path, entries))
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD(), FINISH()], disp)
    trace = result["trace"]
    kinds = [r["event"] for r in trace["hook_events"]]
    assert kinds[0] == "session_start" and kinds[-1] == "session_end"
    assert kinds.count("pre_tool_call") == len(trace["steps"]) == 2
    assert kinds.count("post_tool_call") == 2
    for step in trace["steps"]:
        assert step["hook_event_seqs"]
    assert_replay_matches(parts["task"], trace)


def test_block_record_then_retry_not_repeated(tmp_path: Path) -> None:
    parts = mini_parts()
    state_dir = tmp_path / "state"
    script = write_script(
        tmp_path,
        "guard.py",
        block_first_finish_body(state_dir).replace(
            '"finish"', '"record_deployment_window"'
        ),
    )
    registry = load_hook_registry(
        write_registry(
            tmp_path, [entry_for(script, "guard", "pre_tool_call", match="record_*")]
        )
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD("c1"), RECORD("c2"), FINISH("c3")], disp)
    trace = result["trace"]
    first, second = trace["steps"][0], trace["steps"][1]
    assert first["diagnostic_code"] == "hook_blocked"
    assert first["accepted"] is False and first["terminal"] is False
    assert "resubmit once confirmed" in first["observation"]
    tool_messages = [m["content"] for m in trace["conversation"] if m["role"] == "tool"]
    assert "resubmit once confirmed" in tool_messages[0]
    assert "remaining_actions: 4" in tool_messages[0]
    assert second["accepted"] is True and second["diagnostic_code"] != "repeated_action"
    blocked = [r for r in trace["hook_events"] if r["status"] == "blocked"]
    assert len(blocked) == 1 and blocked[0]["decision"] == "block"
    post_steps = [s for s in trace["steps"] if s["diagnostic_code"] == "hook_blocked"]
    assert len(post_steps) == 1
    assert_replay_matches(parts["task"], trace)


def test_block_finish_not_terminal_then_retry(tmp_path: Path) -> None:
    parts = mini_parts()
    script = write_script(
        tmp_path, "guard.py", block_first_finish_body(tmp_path / "state")
    )
    registry = load_hook_registry(
        write_registry(
            tmp_path, [entry_for(script, "guard", "pre_tool_call", match="finish")]
        )
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD(), FINISH("c2"), FINISH("c3")], disp)
    trace = result["trace"]
    blocked_step = trace["steps"][1]
    assert blocked_step["diagnostic_code"] == "hook_blocked"
    assert blocked_step["terminal"] is False
    assert trace["steps"][2]["terminal"] is True
    assert trace["model_finished"] is True
    assert_replay_matches(parts["task"], trace)


def test_crash_fail_closed_default_hook_error_seen_clean(tmp_path: Path) -> None:
    parts = mini_parts()
    script = write_script(tmp_path, "crash.py", crash_first_body(tmp_path / "marker"))
    registry = load_hook_registry(
        write_registry(tmp_path, [entry_for(script, "crashy", "pre_tool_call")])
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD("c1"), RECORD("c2"), FINISH("c3")], disp)
    trace = result["trace"]
    first = trace["steps"][0]
    assert first["diagnostic_code"] == "hook_error" and first["accepted"] is False
    assert (
        "tool call blocked by hook error (crashy): exit_nonzero" in first["observation"]
    )
    errors = [r for r in trace["hook_events"] if r["status"] == "error"]
    assert errors and errors[0]["error_kind"] == "exit_nonzero"
    assert errors[0]["decision"] == "block" and errors[0]["returned_decision"] is None
    assert trace["steps"][1]["accepted"] is True  # seen was not polluted
    assert_replay_matches(parts["task"], trace)


def test_crash_fail_open_executes_and_chain_continues(tmp_path: Path) -> None:
    parts = mini_parts()
    counter = tmp_path / "counter.txt"
    crash = write_script(
        tmp_path, "crash.py", "import sys; sys.stdin.read(); sys.exit(3)\n"
    )
    counter_script = write_script(
        tmp_path,
        "counter.py",
        f"""
import json, sys
from pathlib import Path
payload = json.load(sys.stdin)
if payload.get("event") == "pre_tool_call":
    Path({str(counter)!r}).open("a").write("x")
    print(json.dumps({{"decision": "allow"}}))
else:
    print("{{}}")
""",
    )
    registry = load_hook_registry(
        write_registry(
            tmp_path,
            [
                entry_for(crash, "crashy", "pre_tool_call", fail_closed=False),
                entry_for(counter_script, "counter", "pre_tool_call"),
            ],
        )
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD(), FINISH()], disp)
    trace = result["trace"]
    assert trace["steps"][0]["accepted"] is True
    assert counter.read_text() == "xx"  # second hook ran for both steps
    assert any(r["status"] == "error" for r in trace["hook_events"])
    assert_replay_matches(parts["task"], trace)


def test_first_block_short_circuits_chain(tmp_path: Path) -> None:
    parts = mini_parts()
    counter = tmp_path / "counter.txt"
    blocker = write_script(
        tmp_path,
        "block.py",
        'import json,sys; json.load(sys.stdin); print(json.dumps({"decision":"block","reason":"nope"}))\n',
    )
    counter_script = write_script(
        tmp_path,
        "counter.py",
        f"import json,sys\nfrom pathlib import Path\njson.load(sys.stdin)\nPath({str(counter)!r}).open('a').write('x')\nprint(json.dumps({{'decision':'allow'}}))\n",
    )
    registry = load_hook_registry(
        write_registry(
            tmp_path,
            [
                entry_for(blocker, "blocker", "pre_tool_call"),
                entry_for(counter_script, "counter", "pre_tool_call"),
            ],
        )
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD()], disp, max_actions=1)
    assert result["trace"]["steps"][0]["diagnostic_code"] == "hook_blocked"
    assert not counter.exists()


def test_timeout_and_env_safety(tmp_path: Path, monkeypatch) -> None:
    slow = write_script(
        tmp_path, "slow.py", "import sys,time; sys.stdin.read(); time.sleep(5)\n"
    )
    registry = load_hook_registry(
        write_registry(
            tmp_path,
            [
                entry_for(
                    slow, "slow", "post_tool_call", timeout_s=0.2, fail_closed=False
                )
            ],
        )
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    started = time.monotonic()
    disp.emit("post_tool_call", step=1, action="record_x", fields={})
    assert time.monotonic() - started < 2
    assert disp.records[0]["error_kind"] == "timeout"
    assert disp.records[0]["status"] == "error"

    env_file = tmp_path / "env.json"
    dump = write_script(
        tmp_path,
        "dump.py",
        f"import json,os,sys\njson.load(sys.stdin)\nopen({str(env_file)!r},'w').write(json.dumps(dict(os.environ)))\nprint('{{}}')\n",
    )
    registry2 = load_hook_registry(
        write_registry(
            tmp_path, [entry_for(dump, "dump", "session_start")], name="h2.json"
        )
    )
    monkeypatch.setenv("MODEL_API_KEY", "fake-secret-value-1234567890")
    disp2 = HookDispatcher(registry2, probe_id="P1", task_id="P1", arm="no_memory")
    disp2.emit("session_start", fields={})
    env = json.loads(env_file.read_text())
    assert "MODEL_API_KEY" not in env
    assert not any("SECRET" in k or "API_KEY" in k for k in env)
    assert "PATH" in env
    assert (
        env["MEMROI_HOOK_ID"] == "dump" and env["MEMROI_HOOK_EVENT"] == "session_start"
    )


@pytest.mark.parametrize(
    "body,kind",
    [
        ("import sys; sys.stdin.read(); print('not json')\n", "invalid_json"),
        (
            "import json,sys; json.load(sys.stdin); print(json.dumps({'decision':'maybe'}))\n",
            "invalid_decision",
        ),
        ("import sys; sys.stdin.read(); print('x' * 70000)\n", "output_too_large"),
    ],
)
def test_invalid_hook_outputs(tmp_path: Path, body: str, kind: str) -> None:
    parts = mini_parts()
    script = write_script(tmp_path, "bad.py", body)
    registry = load_hook_registry(
        write_registry(tmp_path, [entry_for(script, "bad", "pre_tool_call")])
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD()], disp, max_actions=1)
    step = result["trace"]["steps"][0]
    assert step["diagnostic_code"] == "hook_error"
    errors = [r for r in result["trace"]["hook_events"] if r["status"] == "error"]
    assert errors[0]["error_kind"] == kind


def test_observe_block_ignored(tmp_path: Path) -> None:
    parts = mini_parts()
    script = write_script(
        tmp_path,
        "postblock.py",
        "import json,sys; json.load(sys.stdin); print(json.dumps({'decision':'block'}))\n",
    )
    registry = load_hook_registry(
        write_registry(tmp_path, [entry_for(script, "pb", "post_tool_call")])
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(parts, [RECORD(), FINISH()], disp)
    trace = result["trace"]
    assert trace["steps"][0]["accepted"] is True
    post_records = [r for r in trace["hook_events"] if r["event"] == "post_tool_call"]
    assert post_records and post_records[0]["returned_decision"] == "block"
    assert post_records[0]["decision"] is None and post_records[0]["status"] == "ok"


def test_provider_error_reraise_and_classifications(tmp_path: Path) -> None:
    parts = mini_parts()
    script = write_script(tmp_path, "allow.py", ALLOW_BODY)
    entries = [
        entry_for(script, "h-start", "session_start"),
        entry_for(script, "h-err", "provider_error"),
        entry_for(script, "h-end", "session_end"),
    ]
    registry = load_hook_registry(write_registry(tmp_path, entries))

    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    with pytest.raises(RuntimeError):
        run_probe(parts, [RuntimeError("boom")], disp)
    kinds = [r["event"] for r in disp.records]
    assert kinds.count("provider_error") == 1 and kinds.count("session_end") == 1
    err = next(r for r in disp.records if r["event"] == "provider_error")
    assert err["input"]["classification"] == "provider_error"
    assert err["input"]["error_class"] == "RuntimeError"
    end = next(r for r in disp.records if r["event"] == "session_end")
    assert end["input"]["status"] == "provider_error"
    assert end["input"]["evaluation"] is None

    disp2 = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result = run_probe(
        parts, [ProviderContextLengthError("context_length_exceeded")], disp2
    )
    assert result["trace"]["status"] == "context_overflow"
    err2 = next(r for r in disp2.records if r["event"] == "provider_error")
    assert err2["input"]["classification"] == "context_overflow"
    assert [r["event"] for r in disp2.records].count("session_end") == 1

    disp3 = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    result3 = run_probe(parts, [BudgetExceeded("budget")], disp3)
    assert result3["trace"]["status"] == "budget_exceeded"
    err3 = next(r for r in disp3.records if r["event"] == "provider_error")
    assert err3["input"]["classification"] == "budget_exceeded"


def test_glob_matching_via_probe(tmp_path: Path) -> None:
    parts = mini_parts()
    blocker = write_script(
        tmp_path,
        "block.py",
        'import json,sys; json.load(sys.stdin); print(json.dumps({"decision":"block","reason":"globbed"}))\n',
    )
    registry = load_hook_registry(
        write_registry(
            tmp_path,
            [
                entry_for(blocker, "rec", "pre_tool_call", match="record_*"),
                entry_for(blocker, "fin", "pre_tool_call", match="finish"),
            ],
        )
    )
    disp = HookDispatcher(registry, probe_id="P1", task_id="P1", arm="no_memory")
    assert [e.id for e in registry.matching("pre_tool_call", "finish")] == ["fin"]
    result = run_probe(
        parts,
        [RECORD(), FINISH("c2"), FINISH("c3"), FINISH("c4"), FINISH("c5")],
        disp,
    )
    assert result["trace"]["steps"][0]["diagnostic_code"] == "hook_blocked"
    # finish then submitted to the "fin" blocker too (not terminal).
    assert result["trace"]["steps"][1]["diagnostic_code"] == "hook_blocked"
    assert result["trace"]["model_finished"] is False


# ---------------------------------------------------------------------------
# §10.3 integration: offline mini
# ---------------------------------------------------------------------------


def _mini_config_dict(tmp_path: Path, hooks_path: Path, *, arms=None) -> Path:
    scenario = json.loads(MINI_CONFIG.read_text(encoding="utf-8"))
    scenario["provider_file"] = str(ROOT / "configs" / "provider.json")
    scenario["hooks_file"] = str(hooks_path)
    scenario["out_dir"] = str(tmp_path / "out")
    _offline_scenario(scenario)
    if arms:
        scenario["arms"] = arms
    cfg_path = tmp_path / "scenario.json"
    cfg_path.write_text(json.dumps(scenario))
    return cfg_path


def _read_bundle(out_dir: Path, name: str, arm: str) -> dict:
    bundle = out_dir / name / arm
    return {
        "dir": bundle,
        "manifest": json.loads((bundle / "manifest.json").read_text()),
        "metrics": json.loads((bundle / "metrics.json").read_text()),
        "probes": [
            json.loads(line)
            for line in (bundle / "probes.jsonl").read_text().split("\n")
            if line.strip()
        ],
    }


def test_offline_mini_audit_integration(tmp_path: Path) -> None:
    audit_log = tmp_path / "audit.jsonl"
    entries = []
    for event in (
        "session_start",
        "memory_recalled",
        "pre_tool_call",
        "post_tool_call",
        "provider_error",
        "session_end",
    ):
        e = entry_for(AUDIT_SCRIPT, f"audit-{event}", event)
        e["command"] = [sys.executable, str(AUDIT_SCRIPT), str(audit_log)]
        entries.append(e)
    hooks_path = write_registry(tmp_path, entries)
    config = runner.load_config(_mini_config_dict(tmp_path, hooks_path))
    summary = runner.run(config)
    assert all(item["verification"]["ok"] for item in summary["arms"])

    # Legacy comparison run (no hooks) on the same mock data.
    legacy_dir = tmp_path / "legacy"
    legacy = _offline_in_memory(runner.load_config(MINI_CONFIG))
    legacy["out_dir"] = str(legacy_dir)
    legacy_summary = runner.run(legacy)
    passed = {a["arm"]: a["probes_passed"] for a in legacy_summary["arms"]}

    total_records = 0
    for arm in runner.LEGACY_ARMS:
        bundle = _read_bundle(tmp_path / "out", config["name"], arm)
        assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
        manifest = bundle["manifest"]
        assert manifest["hooks_file_sha256"] == sab.digest_file(hooks_path)
        assert manifest["hooks_enabled"] is True
        audit_entries = [h for h in manifest["hooks"] if h["id"].startswith("audit-")]
        assert audit_entries
        assert all(
            h["script_sha256"] == sab.digest_file(AUDIT_SCRIPT) for h in audit_entries
        )
        assert bundle["metrics"]["probes_passed"] == passed[arm]
        assert bundle["metrics"]["hook_events"]["errors"] == 0
        assert_replay_probe_ids = {r["probe_id"] for r in bundle["probes"]}
        assert_replay_probe_ids == {"P1", "P2", "P3"}
        for row in bundle["probes"]:
            records = row["hook_events"]
            total_records += len(records)
            kinds = [r["event"] for r in records]
            assert kinds.count("session_start") == 1
            assert kinds.count("memory_recalled") == 1
            assert kinds.count("session_end") == 1
            assert kinds.count("provider_error") == 0
            assert kinds.count("pre_tool_call") == len(row["steps"])
            seqs = [r["seq"] for r in records]
            assert seqs == sorted(seqs)
    lines = [line for line in audit_log.read_text().splitlines() if line.strip()]
    assert len(lines) == total_records


def test_offline_mini_guard_replay_all_arms(tmp_path: Path) -> None:
    guard = write_script(
        tmp_path, "guard.py", block_first_finish_body(tmp_path / "state")
    )
    hooks_path = write_registry(
        tmp_path, [entry_for(guard, "guard", "pre_tool_call", match="finish")]
    )
    config = runner.load_config(_mini_config_dict(tmp_path, hooks_path))
    runner.run(config)
    tasks = {}
    jobs, _, _ = runner.build_jobs(config)
    tasks = {job["probe_id"]: job["task"] for job in jobs}
    for arm in runner.LEGACY_ARMS:
        bundle = _read_bundle(tmp_path / "out", config["name"], arm)
        assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
        for row in bundle["probes"]:
            blocked = [
                s for s in row["steps"] if s["diagnostic_code"] == "hook_blocked"
            ]
            assert len(blocked) == 1
            assert_replay_matches(tasks[row["probe_id"]], row)


def test_empty_registry_manifest_no_dispatcher(tmp_path: Path) -> None:
    hooks_path = ROOT / "configs" / "hooks.json"
    config = runner.load_config(
        _mini_config_dict(tmp_path, hooks_path, arms=["no_memory"])
    )
    runner.run(config)
    bundle = _read_bundle(tmp_path / "out", config["name"], "no_memory")
    assert bundle["manifest"]["hooks_file_sha256"] == sab.digest_file(hooks_path)
    assert bundle["manifest"]["hooks"] == []
    assert bundle["manifest"]["hooks_enabled"] is False
    assert all("hook_events" not in row for row in bundle["probes"])
    assert "hook_events" not in bundle["metrics"]


def test_recall_overflow_trace_has_no_hook_events(tmp_path: Path) -> None:
    hooks_path = write_registry(
        tmp_path, [entry_for(AUDIT_SCRIPT, "audit-mem", "memory_recalled")]
    )
    scenario = json.loads(MINI_CONFIG.read_text(encoding="utf-8"))
    scenario["provider_file"] = str(ROOT / "configs" / "provider.json")
    scenario["hooks_file"] = str(hooks_path)
    scenario["out_dir"] = str(tmp_path / "out")
    _offline_scenario(scenario)
    scenario["arms"] = ["raw_history"]
    scenario["context_budget_tokens"] = 1
    cfg_path = tmp_path / "scenario.json"
    cfg_path.write_text(json.dumps(scenario))
    config = runner.load_config(cfg_path)
    runner.run(config)
    bundle = _read_bundle(tmp_path / "out", config["name"], "raw_history")
    assert all(row["status"] == "context_overflow" for row in bundle["probes"])
    assert all("hook_events" not in row for row in bundle["probes"])


def test_provider_error_pour_into_runner_trace(tmp_path: Path, monkeypatch) -> None:
    class BoomProvider:
        records: list = []

        def act(self, wire, task_id=None, step=None, output_contract=None):
            raise ProviderError("boom")

    monkeypatch.setattr(
        runner, "create_chat_provider", lambda cfg, guard=None, **kw: BoomProvider()
    )
    hooks_path = write_registry(
        tmp_path,
        [
            entry_for(AUDIT_SCRIPT, "a-mem", "memory_recalled"),
            entry_for(AUDIT_SCRIPT, "a-start", "session_start"),
            entry_for(AUDIT_SCRIPT, "a-err", "provider_error"),
            entry_for(AUDIT_SCRIPT, "a-end", "session_end"),
        ],
    )
    scenario = json.loads(MINI_CONFIG.read_text(encoding="utf-8"))
    scenario["provider_file"] = str(ROOT / "configs" / "provider.json")
    scenario["hooks_file"] = str(hooks_path)
    scenario["out_dir"] = str(tmp_path / "out")
    _offline_scenario(scenario)
    scenario["arms"] = ["no_memory"]
    cfg_path = tmp_path / "scenario.json"
    cfg_path.write_text(json.dumps(scenario))
    config = runner.load_config(cfg_path)
    runner.run(config)
    bundle = _read_bundle(tmp_path / "out", config["name"], "no_memory")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    for row in bundle["probes"]:
        kinds = [r["event"] for r in row["hook_events"]]
        assert kinds == [
            "memory_recalled",
            "session_start",
            "provider_error",
            "session_end",
        ]
        assert row["status"] == "provider_error"


# ---------------------------------------------------------------------------
# §10.4 regressions + hook-free gate
# ---------------------------------------------------------------------------


def test_legacy_mini_byte_identical_to_baseline(tmp_path: Path, monkeypatch) -> None:
    # Git provenance in the manifest is environment-volatile (HEAD /
    # dirty depend on the checkout state), so pin it here; the git
    # capture itself is covered by manifest unit tests.
    monkeypatch.setattr(
        sab, "_git_manifest_fields", lambda: {"head": None, "dirty": False}
    )
    config = _offline_in_memory(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    runner.run(config)
    for arm, files in LEGACY_GOLDEN.items():
        bundle = tmp_path / config["name"] / arm
        for filename, expected in files.items():
            digest = hashlib.sha256((bundle / filename).read_bytes()).hexdigest()
            assert digest == expected, f"{arm}/{filename}"
        manifest = json.loads((bundle / "manifest.json").read_text())
        assert not any(key.startswith("hooks") for key in manifest)
        probes = [
            json.loads(line)
            for line in (bundle / "probes.jsonl").read_text().split("\n")
            if line.strip()
        ]
        for row in probes:
            assert "hook_events" not in row
            assert all("hook_event_seqs" not in s for s in row["steps"])


def test_verify_detects_broken_hook_seq_reference(tmp_path: Path) -> None:
    hooks_path = write_registry(
        tmp_path, [entry_for(AUDIT_SCRIPT, "a-pre", "pre_tool_call")]
    )
    config = runner.load_config(
        _mini_config_dict(tmp_path, hooks_path, arms=["no_memory"])
    )
    runner.run(config)
    bundle = tmp_path / "out" / config["name"] / "no_memory"
    assert sab.verify_action_bundle(bundle)["ok"] is True
    broken = tmp_path / "broken"
    shutil.copytree(bundle, broken)
    rows = [
        json.loads(line)
        for line in (broken / "probes.jsonl").read_text().split("\n")
        if line.strip()
    ]
    rows[0]["steps"][0]["hook_event_seqs"] = [99999]
    (broken / "probes.jsonl").write_text(
        "".join(sab.compact_json(r) + "\n" for r in rows)
    )
    result = sab.verify_action_bundle(broken)
    assert result["ok"] is False
    assert any("hook_event_seqs" in e for e in result["errors"])


def test_gate_is_hook_free() -> None:
    signature = inspect.signature(sab.run_action_probe)
    assert "hooks" in signature.parameters
    assert signature.parameters["hooks"].default is None
    trace = run_probe(mini_parts(), [RECORD(), FINISH()])["trace"]
    assert "hook_events" not in trace
    assert all("hook_event_seqs" not in s for s in trace["steps"])


def test_examples_smoke(tmp_path: Path) -> None:
    audit = tmp_path / "audit.jsonl"
    payload = {
        "event": "pre_tool_call",
        "action": "record_x",
        "parameters": {"value": "v"},
    }
    completed = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), str(audit)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == {"decision": "allow"}
    assert json.loads(audit.read_text())["event"] == "pre_tool_call"

    guard_value = ROOT / "examples" / "hooks" / "guard_record_value.py"
    blocked = subprocess.run(
        [sys.executable, str(guard_value)],
        input=json.dumps(
            {"event": "pre_tool_call", "parameters": {"value": "x" * 201}}
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(blocked.stdout)["decision"] == "block"
    allowed = subprocess.run(
        [sys.executable, str(guard_value)],
        input=json.dumps({"event": "pre_tool_call", "parameters": {"value": "short"}}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(allowed.stdout) == {"decision": "allow"}

    guard_finish = ROOT / "examples" / "hooks" / "guard_unknown_finish.py"
    blocked_finish = subprocess.run(
        [sys.executable, str(guard_finish)],
        input=json.dumps(
            {
                "event": "pre_tool_call",
                "action": "finish",
                "parameters": {"deployment_window": "Unknown"},
            }
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(blocked_finish.stdout)["decision"] == "block"
