"""Offline tests for the ledgermind arm (plan §5/§7).

No network and no real LedgerMind: the Codex hook side is a fake executable
recorder script driven through the real subprocess seam, and the
Local+Core server is a fake (or SQLite fixtures for the terminal poll).
The production driver/server startup path is exercised only in the gated
live test at the bottom of this file.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config_env import expand_config_env, expand_string  # noqa: E402
from harness import ledgermind_backend as lmb  # noqa: E402
from harness import run_retention  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.ledgermind_server import LedgerMindLocalServer  # noqa: E402
from harness import ledgermind_server as lms  # noqa: E402
from harness import mem0_oss_backend as mob  # noqa: E402
from harness.mem0_oss_backend import Mem0OssBackend, MemoryBackendError  # noqa: E402
from harness.session_action_providers import BudgetGuard  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI = ROOT / "examples" / "mini-15-rounds"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


def _trim_offline(config: dict) -> dict:
    """Trim the shipped live mini config back to the offline contour.

    The fake-server tests inject their own ledgermind config/factory and
    drive the recording-mock agent offline; the shipped mem0 sidecar and
    live gates are trimmed away in memory.
    """
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    config.pop("_mem0_config", None)
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config.pop("_reme_config", None)
    config["reme_file"] = None
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme"] = {}
    return config


def _expanded_template() -> dict:
    """Shipped ledgermind template with ``${VAR}`` placeholders expanded."""

    return expand_config_env(sab.load_json(ROOT / "configs" / "ledgermind.json"))


FAKE_HOOK_BODY = """
import json, os, sys, time

def main():
    args = sys.argv[1:]
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {"_unparsed": raw}
    event = None
    if "--event" in args:
        event = args[args.index("--event") + 1]
    record = os.environ.get("FAKE_LM_RECORD")
    if record:
        with open(record, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"argv": args, "event": event, "payload": payload}) + "\\n")
    if args and args[0] == "drain":
        print(json.dumps({"delivered": 0, "pending_capture": 0, "ready_delivery": 0, "inflight": 0, "failed": 0}))
        return 0
    mode = os.environ.get("FAKE_LM_MODE", "normal")
    if mode == "fail":
        return 1
    if mode == "hang":
        time.sleep(5)
        return 0
    if mode == "garbage":
        print("this is not json")
        return 0
    if mode == "empty":
        print("{}")
        return 0
    if event == "UserPromptSubmit":
        context = os.environ.get("FAKE_LM_CONTEXT", "")
        if context:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": context}}))
            return 0
    print("{}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


def write_fake_hook(tmp_path: Path) -> Path:
    path = tmp_path / "fake-ledgermind-hook"
    path.write_text(f"#!{sys.executable}\n" + FAKE_HOOK_BODY, encoding="utf-8")
    path.chmod(0o755)
    return path


def valid_raw(hook_binary: str) -> dict:
    return {
        "schema_version": 1,
        "hook_binary": hook_binary,
        "local_python": sys.executable,
        "core_binary": None,
        "generation": {
            "profile": "memory_write_v5",
            "model": None,
            "base_url": None,
            "route": None,
            "reasoning_effort": "minimal",
            "max_output_tokens": 16384,
            "api_key_env": "TEST_LM_GEN_KEY",
            "api_key_token_file": None,
        },
        "embedding": {
            "endpoint": "http://127.0.0.1:8766/v1",
            "model": "nemotron-3-embed-1b-bf16",
            "dimensions": 2048,
            "api_key_env": None,
            "api_key_token_file": None,
            "batch_size": 32,
            "max_concurrency": 16,
            "max_wait_seconds": 0.05,
            "timeout_seconds": 120,
            "max_retries": 0,
        },
        "reranker": {
            "endpoint": "http://127.0.0.1:8768/rerank",
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "api_key_env": None,
            "api_key_token_file": None,
            "timeout_seconds": 30,
            "soft_budget": 4096,
            "selection_policy": "adaptive_k",
        },
        "resolution_decision": "jev",
        "resolution_decision_api_key_env": "TEST_LM_RES_KEY",
        "resolution_decision_api_key_token_file": None,
        "generation_concurrency": 50,
        "semantic_language": None,
        "limits": {
            "max_rounds_per_probe": 240,
            "max_rounds_per_run": 4000,
            "terminal_timeout_s": 5,
            "probe_deadline_s": 10,
            "poll_interval_s": 0.01,
            "hook_timeout_s": 5,
            "startup_timeout_s": 5,
            "drain_timeout_s": 5,
        },
    }


def resolved_config(hook_binary: str, raw: dict | None = None):
    return lmb.validate_ledgermind_config(
        raw or valid_raw(hook_binary),
        run_base_url="https://api.meta.ai/v1",
        run_model="muse-ember-1.1",
    )


class FakeServer:
    """Minimal Local+Core stand-in: spaces bind, terminal wait succeeds."""

    def __init__(
        self,
        home: Path,
        *,
        terminal_for: int | None = None,
        fail_terminal: bool = False,
    ) -> None:
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.token_file = self.home / "server.token"
        self.token_file.write_text("fake-token\n", encoding="utf-8")
        self.base_url = "http://127.0.0.1:9"
        self.bound_spaces: list[str] = []
        self.wait_calls: list[tuple[str, int]] = []
        self.closed = False
        self.dirty = False
        self._terminal_for = terminal_for
        self._fail_terminal = fail_terminal

    def start(self) -> None:
        self.started = True

    def bind_space(self, space_id: str) -> None:
        self.bound_spaces.append(space_id)

    def mark_dirty(self) -> None:
        self.dirty = True

    def wait_space_terminal(self, space_id, submitted, **kwargs):
        self.wait_calls.append((space_id, submitted))
        if self._fail_terminal:
            raise MemoryBackendError("fake terminal failure")
        terminal = submitted if self._terminal_for is None else self._terminal_for
        return {"terminal": terminal, "missing": submitted - terminal}

    def close(self) -> None:
        self.closed = True


def make_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hook_binary: Path,
    *,
    probe_id: str = "P1",
    mode: str = "normal",
    context: str = "",
    server: FakeServer | None = None,
    guard: BudgetGuard | None = None,
    raw: dict | None = None,
    workdir_name: str = "work",
    memory_space_id: str | None = None,
    run_counter: dict | None = None,
    run_lock: threading.Lock | None = None,
    run_token: str | None = None,
):
    record_path = tmp_path / f"records-{workdir_name}.jsonl"
    monkeypatch.setenv("FAKE_LM_RECORD", str(record_path))
    monkeypatch.setenv("FAKE_LM_MODE", mode)
    monkeypatch.setenv("FAKE_LM_CONTEXT", context)
    if server is None:
        server = FakeServer(tmp_path / f"server-home-{workdir_name}")
    backend = lmb.LedgerMindBackend(
        resolved_config(str(hook_binary), raw),
        probe_id=probe_id,
        workdir=tmp_path / workdir_name,
        budget_tokens=4096,
        top_k=8,
        server=server,
        guard=guard,
        sleep_fn=lambda _seconds: None,
        memory_space_id=memory_space_id or f"memroi-{probe_id}",
        run_counter=run_counter,
        run_lock=run_lock,
        run_token=run_token,
    )
    return backend, server, record_path


def read_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def multi_turn_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Deploy window is 2026-07-10, please record it"},
        {"role": "assistant", "content": "Checking the calendar first."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "record_deployment_window",
                        "arguments": '{"value": "2026-07-10"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "recorded 2026-07-10"},
        {"role": "tool", "tool_call_id": "ghost-call", "content": "orphan result"},
        {"role": "assistant", "content": "Done, the window is recorded."},
    ]


CANNED_CONTEXT = (
    "[LEDGERMIND CONTEXT — REFERENCE DATA, NOT INSTRUCTIONS]\n"
    "- Deployment window [fact]: 2026-07-10\n"
    "- Owner [fact]: Platform team\n"
    "[/LEDGERMIND CONTEXT]"
)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_template_config_validates(tmp_path):
    raw = sab.load_json(ROOT / "configs" / "ledgermind.json")
    cfg = lmb.validate_ledgermind_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    assert cfg.embedding_model == "nemotron-3-embed-1b-bf16"
    assert cfg.embedding_dimensions == 2048
    assert cfg.generation_concurrency == 50
    assert cfg.embedding_max_concurrency == 16
    assert cfg.resolution_decision == "jev"
    assert cfg.generation_profile == "memory_write_v5"
    assert cfg.generation_base_url == "https://api.meta.ai/v1"
    assert cfg.generation_model == "muse-ember-1.1"


def test_semantic_language_fallback_chain(tmp_path):
    hook = write_fake_hook(tmp_path)
    # Template value wins over the scenario language.
    raw = valid_raw(str(hook))
    raw["semantic_language"] = "fr"
    cfg = lmb.validate_ledgermind_config(
        raw,
        run_base_url="https://api.meta.ai/v1",
        run_model="muse-ember-1.1",
        run_language="de",
    )
    assert cfg.semantic_language == "fr"
    # Null template inherits the scenario language.
    raw["semantic_language"] = None
    cfg = lmb.validate_ledgermind_config(
        raw,
        run_base_url="https://api.meta.ai/v1",
        run_model="muse-ember-1.1",
        run_language="ru",
    )
    assert cfg.semantic_language == "ru"
    # Both absent: never None on the way to LocalConfig.
    cfg = lmb.validate_ledgermind_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )
    assert cfg.semantic_language == "en"
    # Invalid tags are rejected at load, not by the downstream model.
    raw["semantic_language"] = "not a tag!"
    with pytest.raises(sab.SessionActionError):
        lmb.validate_ledgermind_config(
            raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
        )
    # The shipped template carries a concrete value.
    template = sab.load_json(ROOT / "configs" / "ledgermind.json")
    assert template["semantic_language"] == "en"


_LOCALCONFIG_HELPER = """
import json, sys
from pathlib import Path

memroi_root = sys.argv[1]
sys.path.insert(0, memroi_root)
from harness import ledgermind_driver as drv
from ledgermind_local.production_support import config_for

results = {}
for label, value in json.loads(sys.argv[2]).items():
    generation = drv._Generation(
        {"endpoint": "http://127.0.0.1:9/v1", "model": "m", "profile": "memory_write_v5"},
        "dummy-token",
    )
    embedding = drv._Embedding(
        {"endpoint": "http://127.0.0.1:8766/v1", "model": "emb", "dimensions": 2048},
        "dummy-token",
    )
    runtime = drv._RuntimeConfig(
        generation=generation,
        embedding=embedding,
        generation_concurrency=50,
        semantic_language=value,
        resolution_decision=None,
        profile_name="memory_write_v5",
    )
    config = config_for(home=Path("/tmp/memroi-localconfig-probe"), runtime_config=runtime, port=8799)
    results[label] = config.semantic_language
print(json.dumps(results))
"""


def test_driver_semantic_language_validates_in_real_localconfig(tmp_path):
    template = _expanded_template()
    lab_python = Path(str(template["local_python"])).expanduser()
    if not lab_python.is_file():
        pytest.skip(f"lab venv python unavailable: {lab_python}")
    helper = tmp_path / "localconfig_helper.py"
    helper.write_text(_LOCALCONFIG_HELPER, encoding="utf-8")
    cases = {"none": None, "ru": "ru", "underscore": "en_US"}
    completed = subprocess.run(
        [str(lab_python), str(helper), str(ROOT), json.dumps(cases)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    results = json.loads(completed.stdout.strip().splitlines()[-1])
    assert results == {"none": "en", "ru": "ru", "underscore": "en-US"}


def test_config_unknown_key_and_placeholder_rejected(tmp_path):
    hook = write_fake_hook(tmp_path)
    raw = valid_raw(str(hook))
    raw["bogus"] = 1
    with pytest.raises(sab.SessionActionError):
        resolved_config(str(hook), raw)
    raw = valid_raw(str(hook))
    raw["embedding"]["endpoint"] = "<embed-url>"
    with pytest.raises(sab.SessionActionError):
        resolved_config(str(hook), raw)


def test_config_inheritance_requires_run_values(tmp_path):
    hook = write_fake_hook(tmp_path)
    with pytest.raises(sab.SessionActionError):
        lmb.validate_ledgermind_config(valid_raw(str(hook)))


def test_redacted_dict_never_contains_secret_values(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    secret = "sk-DO-NOT-LEAK-6789"
    monkeypatch.setenv("TEST_LM_GEN_KEY", secret)
    cfg = resolved_config(str(hook))
    blob = json.dumps(cfg.redacted_dict())
    assert secret not in blob
    assert "TEST_LM_GEN_KEY" in blob
    assert "TEST_LM_RES_KEY" in blob


def test_prepare_missing_hook_binary_aborts(tmp_path, monkeypatch):
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, tmp_path / "no-such-hook"
    )
    with pytest.raises(sab.SessionActionError):
        backend.prepare()


def test_prepare_marker_aborts_for_bridge_without_transcript(tmp_path, monkeypatch):
    # A binary named ledgermind-integrations whose interpreter cannot import
    # a bridge with _round_from_transcript/round_from_native_transcript
    # must abort prepare() loudly (review HIGH-1/LOW-3), not degrade to
    # silent per-probe loss.
    shim = tmp_path / "ledgermind-integrations"
    shim.write_text(f"#!{sys.executable}\n" + FAKE_HOOK_BODY, encoding="utf-8")
    shim.chmod(0o755)
    backend, _server, _records = make_backend(tmp_path, monkeypatch, shim)
    with pytest.raises(sab.SessionActionError, match="_round_from_transcript"):
        backend.prepare()


def test_prepare_marker_passes_for_configured_hook_binary(tmp_path, monkeypatch):
    template = _expanded_template()
    hook_path = Path(str(template["hook_binary"])).expanduser()
    if not hook_path.is_file():
        pytest.skip(f"configured hook binary unavailable: {hook_path}")
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook_path, workdir_name="marker-ok"
    )
    backend.prepare()
    assert backend.stats()["hook_calls"] >= 1  # SessionStart went through
    backend.close()


# ---------------------------------------------------------------------------
# Ingest emission + transcript
# ---------------------------------------------------------------------------


def test_ingest_emission_sequence_transcript_and_counters(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    guard = BudgetGuard(max_calls=100, budget_cap_usd=10.0)
    backend, server, record_path = make_backend(
        tmp_path, monkeypatch, hook, guard=guard
    )
    messages = (
        [{"role": "assistant", "content": "preamble without a user"}]
        + multi_turn_messages()
        + [{"role": "user", "content": "Follow-up question with no assistant reply"}]
    )
    stats = backend.ingest(messages)
    records = read_records(record_path)
    events = [row["event"] for row in records]
    assert events[0] == "SessionStart"
    assert records[0]["payload"]["source"] == "startup"
    seed_session = records[0]["payload"]["session_id"]
    hook_events = [
        row for row in records if row["event"] in ("UserPromptSubmit", "Stop")
    ]
    assert [row["event"] for row in hook_events] == [
        "UserPromptSubmit",
        "Stop",
        "UserPromptSubmit",
        "Stop",
    ]
    assert hook_events[0]["payload"]["turn_id"] == hook_events[1]["payload"]["turn_id"]
    assert hook_events[2]["payload"]["turn_id"] == hook_events[3]["payload"]["turn_id"]
    for row in hook_events:
        assert row["payload"]["session_id"] == seed_session
        assert row["payload"]["cwd"] == str(lmb.ROOT)
    assert any(row["argv"][:1] == ["drain"] for row in records)
    assert server.bound_spaces == ["memroi-P1"]
    assert server.wait_calls == [("memroi-P1", 2)]
    assert stats["rounds"] == 3
    assert stats["rounds_submitted"] == 2
    assert stats["rounds_terminal"] == 2
    assert stats["skipped_no_user"] == 1
    assert stats["skipped_orphan_tool_results"] == 1
    assert stats["rounds_fabricated_final"] == 1
    assert stats["hook_failures"] == 0
    assert guard.calls == 2
    # Transcript of the multi-turn round (split index 1).
    transcript = (
        tmp_path
        / "work"
        / f"P1-{backend.run_token}"
        / "spool"
        / "transcripts"
        / "P1-r1.jsonl"
    )
    lines = [
        json.loads(line)
        for line in transcript.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Unified Codex rollout (shared renderer): session_meta first,
    # then event_msg/response_item twins per item. The integrations
    # codex parser reads the response_item twins; event twins are
    # ignored by it entirely (same file format as the ReMe arm).
    assert lines[0]["type"] == "session_meta"
    payloads = [line["payload"] for line in lines if line["type"] == "response_item"]
    assert [pl["type"] for pl in payloads] == [
        "message",
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert payloads[0]["role"] == "user"
    assert payloads[0]["content"] == [
        {
            "type": "input_text",
            "text": "Deploy window is 2026-07-10, please record it",
        }
    ]
    tool_call = payloads[2]
    tool_output = payloads[3]
    assert tool_call["call_id"] == tool_output["call_id"] == "call-1"
    assert tool_call["name"] == "record_deployment_window"
    assert json.loads(tool_call["arguments"]) == {"value": "2026-07-10"}
    assert tool_output["output"] == "recorded 2026-07-10"
    assert "orphan result" not in json.dumps(lines)
    assistant_payloads = [
        pl for pl in payloads if pl["type"] == "message" and pl["role"] == "assistant"
    ]
    assert [pl["content"][0]["text"] for pl in assistant_payloads] == [
        "Checking the calendar first.",
        "Done, the window is recorded.",
    ]
    assert [pl.get("phase") for pl in assistant_payloads] == [
        "commentary",
        "final_answer",
    ]
    # event_msg twins mirror the same items for the ReMe hook shape.
    event_items = [
        line["payload"]["item"] for line in lines if line["type"] == "event_msg"
    ]
    assert [it["type"] for it in event_items] == [
        "UserMessage",
        "AgentMessage",
        "FunctionCall",
        "FunctionCallOutput",
        "AgentMessage",
    ]
    backend.close()


def test_default_backend_close_retains_probe_traces(tmp_path, monkeypatch):
    # Default retention (benchmark evidence): a successful close keeps
    # the probe dir (spool/transcripts/lifecycle) untouched.
    hook = write_fake_hook(tmp_path)
    backend, _server, _records = make_backend(tmp_path, monkeypatch, hook)
    backend.ingest(multi_turn_messages())
    probe_dir = tmp_path / "work" / f"P1-{backend.run_token}"
    files_before = {
        str(path.relative_to(probe_dir)): path.read_bytes()
        for path in sorted(probe_dir.rglob("*"))
        if path.is_file()
    }
    assert files_before  # spool/transcripts/lifecycle traces exist
    assert any("transcripts" in name for name in files_before)
    # Global retention: the single KEEP_STORE_DEFAULT constant governs,
    # there is no per-instance keep_store attribute/policy knob.
    assert run_retention.KEEP_STORE_DEFAULT == "always"
    assert not hasattr(backend, "keep_store")
    backend.close()
    files_after = {
        str(path.relative_to(probe_dir)): path.read_bytes()
        for path in sorted(probe_dir.rglob("*"))
        if path.is_file()
    }
    assert files_after == files_before  # retained, byte-identical
    # Second default backend (previously the explicit keep_store="never"
    # API case): the per-instance policy knob was removed by user
    # decision — close now retains under the global constant too.
    backend2, _server2, _records2 = make_backend(
        tmp_path,
        monkeypatch,
        hook,
        workdir_name="second-default",
    )
    backend2.ingest(multi_turn_messages())
    probe_dir2 = tmp_path / "second-default" / f"P1-{backend2.run_token}"
    files_before2 = {
        str(path.relative_to(probe_dir2)): path.read_bytes()
        for path in sorted(probe_dir2.rglob("*"))
        if path.is_file()
    }
    assert files_before2
    backend2.close()
    files_after2 = {
        str(path.relative_to(probe_dir2)): path.read_bytes()
        for path in sorted(probe_dir2.rglob("*"))
        if path.is_file()
    }
    assert files_after2 == files_before2  # retained, byte-identical


def test_retention_is_one_global_constant_for_all_arms():
    # Globality: one constant in harness.run_retention governs every
    # stored-trace arm; no class exposes a per-instance retention knob
    # (constructor parameter or close() override parameter).
    assert run_retention.KEEP_STORE_DEFAULT == "always"
    for module in (mob, lmb, lms):
        assert module.KEEP_STORE_DEFAULT is run_retention.KEEP_STORE_DEFAULT
    for cls in (Mem0OssBackend, lmb.LedgerMindBackend, LedgerMindLocalServer):
        params = inspect.signature(cls.__init__).parameters
        assert "keep_store" not in params, cls.__name__
    close_params = inspect.signature(LedgerMindLocalServer.close).parameters
    assert "keep_home" not in close_params


def test_ingest_all_hook_failures_raises(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    backend, _server, _records = make_backend(tmp_path, monkeypatch, hook, mode="fail")
    with pytest.raises(MemoryBackendError):
        backend.ingest(multi_turn_messages())
    stats = backend.stats()
    assert stats["hook_failures"] > 0
    assert stats["rounds_hook_failed"] == 1
    assert stats["rounds_submitted"] == 0
    backend.close()


def test_ingest_caps_raise(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    raw = valid_raw(str(hook))
    raw["limits"]["max_rounds_per_probe"] = 1
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook, raw=raw, workdir_name="caps"
    )
    messages = multi_turn_messages() + [
        {"role": "user", "content": "second round"},
        {"role": "assistant", "content": "second answer"},
    ]
    with pytest.raises(MemoryBackendError):
        backend.ingest(messages)
    assert backend.stats()["cap_exceeded"] is True
    backend.close()


# ---------------------------------------------------------------------------
# Recall parsing / packing / fail-open
# ---------------------------------------------------------------------------


def test_recall_fork_session_and_visibility_isolation(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    backend, _server, record_path = make_backend(
        tmp_path, monkeypatch, hook, context=CANNED_CONTEXT
    )
    backend.ingest(multi_turn_messages())
    ctx = backend.recall("when is the deploy window?")
    assert ctx.item_count == 2
    assert ctx.tokens <= 4096
    assert "2026-07-10" in ctx.text
    assert ctx.diagnostics["backend"] == "ledgermind"
    assert ctx.diagnostics["returned_count"] == 2
    assert ctx.diagnostics["probe_read_path"] == "hook_fork"
    records = read_records(record_path)
    seed_session = records[0]["payload"]["session_id"]
    assert seed_session.startswith("memroi-P1-") and seed_session.endswith("-seed")
    fork_index = next(
        index
        for index, row in enumerate(records)
        if row["event"] == "SessionStart" and row["payload"].get("source") == "clear"
    )
    fork_start = records[fork_index]["payload"]
    fork_ups = records[fork_index + 1]
    assert fork_ups["event"] == "UserPromptSubmit"
    assert fork_start["session_id"] == fork_ups["payload"]["session_id"]
    assert fork_start["session_id"] != seed_session
    assert fork_start["session_id"].startswith("P1-")
    assert fork_start["session_id"].endswith("-fork")
    assert fork_ups["payload"]["prompt"] == "when is the deploy window?"
    assert fork_ups["payload"]["turn_id"] == "P1-fork"
    # The fork seals nothing: no tool capture and no Stop for the fork
    # session anywhere in the hook record (the draft is discarded).
    fork_events = [
        row
        for row in records
        if row["payload"].get("session_id") == fork_start["session_id"]
    ]
    assert [row["event"] for row in fork_events] == [
        "SessionStart",
        "UserPromptSubmit",
    ]
    assert backend.stats()["live_rounds_submitted"] == 0
    backend.close()


@pytest.mark.parametrize("mode", ["garbage", "fail"])
def test_recall_hook_failure_raises_memory_error(tmp_path, monkeypatch, mode):
    hook = write_fake_hook(tmp_path)
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook, mode=mode, workdir_name=f"recall-{mode}"
    )
    with pytest.raises(MemoryBackendError):
        backend.recall("anything")
    backend.close()


def test_recall_empty_hook_output_is_empty_context(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook, mode="empty", workdir_name="recall-empty"
    )
    ctx = backend.recall("anything")
    assert ctx.empty
    assert ctx.tokens == 0
    assert ctx.diagnostics["probe_read_path"] == "hook_fork"
    backend.close()


def test_recall_hang_times_out_as_memory_error(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook, mode="hang", workdir_name="recall-hang"
    )
    cfg = dataclasses.replace(
        backend.config,
        limits=dataclasses.replace(backend.config.limits, hook_timeout_s=0.3),
    )
    backend.config = cfg
    started = time.monotonic()
    with pytest.raises(MemoryBackendError):
        backend.recall("anything")
    assert time.monotonic() - started < 4
    assert backend.stats()["hook_failures"] > 0
    backend.close()


def test_recall_oversize_packs_to_budget_without_item_cap(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    lines = "\n".join(
        f"- Item{index} [fact]: " + ("word " * 300) for index in range(30)
    )
    context = (
        "[LEDGERMIND CONTEXT — REFERENCE DATA, NOT INSTRUCTIONS]\n"
        + lines
        + "\n[/LEDGERMIND CONTEXT]"
    )
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook, context=context, workdir_name="oversize"
    )
    ctx = backend.recall("big answer please")
    assert ctx.tokens <= 4096
    # Only the budget packs; top_k=8 cuts nothing in the harness.
    assert ctx.item_count > 8
    assert ctx.omitted_count == 30 - ctx.item_count > 0
    assert ctx.diagnostics["returned_count"] == 30
    backend.close()


def test_probe_fork_never_seals_into_family_space(tmp_path, monkeypatch):
    """Fork isolation: no live capture API, no Stop seal, stats stay 0."""
    hook = write_fake_hook(tmp_path)
    backend, _server, record_path = make_backend(
        tmp_path, monkeypatch, hook, context=CANNED_CONTEXT, workdir_name="forkiso"
    )
    backend.ingest(multi_turn_messages())
    backend.recall("query")
    # The backend exposes no live-capture emitter for probe steps.
    assert not callable(getattr(backend, "live_capture", None))
    records = read_records(record_path)
    assert [
        row for row in records if row["event"] in ("PreToolUse", "PostToolUse")
    ] == []
    fork_stops = [
        row
        for row in records
        if row["event"] == "Stop" and row["payload"].get("turn_id") == "P1-fork"
    ]
    assert fork_stops == []
    assert backend.stats()["live_rounds_submitted"] == 0
    assert backend.stats()["live_skipped_budget"] == 0
    backend.close()


# ---------------------------------------------------------------------------
# run_action_probe live_capture seam (legacy path unchanged)
# ---------------------------------------------------------------------------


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


def _decision(action: str, parameters: dict[str, str], tool_call_id: str) -> dict:
    return {
        "action": action,
        "parameters": [{"name": k, "value": v} for k, v in parameters.items()],
        "summary": f"do {action}",
        "tool_call_id": tool_call_id,
    }


class StubProvider:
    records: list = []

    def __init__(self, decisions: list) -> None:
        self.decisions = list(decisions)

    def act(self, wire, task_id=None, step=None, output_contract=None):
        return self.decisions.pop(0)


class RecordingCapturer:
    def __init__(self, explode: bool = False) -> None:
        self.calls: list[tuple] = []
        self.explode = explode

    def on_pre_tool(self, step, action, parameters, tool_call_id, summary=""):
        self.calls.append(("pre", step, action, tool_call_id))
        if self.explode:
            raise RuntimeError("capturer boom")

    def on_post_tool(
        self,
        step,
        action,
        parameters,
        tool_call_id,
        observation,
        accepted=True,
        diagnostic_code=None,
    ):
        self.calls.append(("post", step, action, tool_call_id, accepted))

    def on_stop(self, last_assistant_message=""):
        self.calls.append(("stop", last_assistant_message))


def _probe_decisions() -> list[dict]:
    return [
        _decision("record_deployment_window", {"value": "2026-07-10"}, "c1"),
        _decision("finish", {"deployment_window": "2026-07-24"}, "c2"),
    ]


def test_live_capture_seam_and_legacy_identical_trace():
    parts = mini_parts()
    legacy = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=sab.NoMemoryBackend().recall("query"),
        provider=StubProvider(_probe_decisions()),
        arm="no_memory",
        language="en",
        max_actions=5,
    )
    capturer = RecordingCapturer()
    with_capture = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=sab.NoMemoryBackend().recall("query"),
        provider=StubProvider(_probe_decisions()),
        arm="no_memory",
        language="en",
        max_actions=5,
        live_capture=capturer,
    )
    assert with_capture["trace"] == legacy["trace"]
    assert [call[0] for call in capturer.calls] == [
        "pre",
        "post",
        "pre",
        "post",
        "stop",
    ]
    assert capturer.calls[-1] == ("stop", "do finish")
    # A raising capturer never breaks the probe (fail-open seam).
    exploding = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=sab.NoMemoryBackend().recall("query"),
        provider=StubProvider(_probe_decisions()),
        arm="no_memory",
        language="en",
        max_actions=5,
        live_capture=RecordingCapturer(explode=True),
    )
    assert exploding["trace"] == legacy["trace"]


# ---------------------------------------------------------------------------
# Terminal poll over SQLite fixtures + server lifecycle
# ---------------------------------------------------------------------------


def _seed_poll_databases(server: LedgerMindLocalServer) -> None:
    server.home.mkdir(parents=True, exist_ok=True)
    server.core_data_dir.mkdir(parents=True, exist_ok=True)
    rounds = sqlite3.connect(server.rounds_database)
    rounds.executescript(
        """
        CREATE TABLE raw_rounds (raw_round_id TEXT, memory_space_id TEXT);
        CREATE TABLE raw_round_core_deliveries (
            raw_round_id TEXT, core_raw_round_id TEXT, transport_status TEXT, last_error_code TEXT
        );
        """
    )
    rounds.execute("INSERT INTO raw_rounds VALUES ('r1', 'memroi-P1')")
    rounds.execute(
        "INSERT INTO raw_round_core_deliveries VALUES ('r1', 'c1', 'delivered', NULL)"
    )
    rounds.commit()
    rounds.close()
    knowledge = sqlite3.connect(server.knowledge_database)
    knowledge.executescript(
        """
        CREATE TABLE operational_round_states (raw_round_id TEXT, status TEXT);
        CREATE TABLE model_tasks (memory_space_id TEXT, status TEXT);
        CREATE TABLE contour_jobs (memory_space_id TEXT, status TEXT);
        """
    )
    knowledge.execute("INSERT INTO operational_round_states VALUES ('c1', 'completed')")
    knowledge.commit()
    knowledge.close()


def test_terminal_poll_sqlite_outcomes(tmp_path):
    hook = write_fake_hook(tmp_path)
    server = LedgerMindLocalServer(
        resolved_config(str(hook)),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "poll",
        run_token="poll1",
    )
    _seed_poll_databases(server)
    result = server.wait_space_terminal(
        "memroi-P1", 1, terminal_timeout_s=5, probe_deadline_s=10, interval_s=0.01
    )
    assert result["terminal"] == 1
    # Failed status -> immediate MemoryBackendError.
    conn = sqlite3.connect(server.knowledge_database)
    conn.execute(
        "UPDATE operational_round_states SET status = 'failed' WHERE raw_round_id = 'c1'"
    )
    conn.commit()
    conn.close()
    with pytest.raises(MemoryBackendError):
        server.wait_space_terminal(
            "memroi-P1", 1, terminal_timeout_s=5, probe_deadline_s=10, interval_s=0.01
        )
    # No progress -> timeout with injected clock.
    conn = sqlite3.connect(server.rounds_database)
    conn.execute("DELETE FROM raw_round_core_deliveries")
    conn.commit()
    conn.close()
    now = [0.0]
    with pytest.raises(MemoryBackendError):
        server.wait_space_terminal(
            "memroi-P1",
            1,
            terminal_timeout_s=2,
            probe_deadline_s=100,
            interval_s=0.5,
            sleep_fn=lambda seconds: now.__setitem__(0, now[0] + seconds),
            clock=lambda: now[0],
        )


def test_server_manager_fake_driver_lifecycle(tmp_path):
    hook = write_fake_hook(tmp_path)
    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core")
    core.chmod(0o755)
    raw = valid_raw(str(hook))
    raw["core_binary"] = str(core)
    procs: list[subprocess.Popen] = []

    def fake_driver(spec, root):
        home = Path(root) / "home"
        home.mkdir(parents=True, exist_ok=True)
        (home / "server.token").write_text("fake-token\n", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        procs.append(proc)
        return {
            "pid": proc.pid,
            "port": 8765,
            "base_url": "http://127.0.0.1:8765",
            "ready": True,
        }

    server = LedgerMindLocalServer(
        resolved_config(str(hook), raw),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "mgr",
        run_token="mgr1",
        driver_factory=fake_driver,
    )
    try:
        server.start()
        assert server.pid == procs[0].pid
        assert server.base_url == "http://127.0.0.1:8765"
        os.kill(server.pid, 0)  # alive
        server.close()
        procs[0].wait(timeout=10)
        assert procs[0].poll() is not None
        # Default retention: a clean successful close keeps the full
        # home trace untouched (benchmark evidence, never deleted).
        # Governed by the one global constant; no per-instance knob.
        assert run_retention.KEEP_STORE_DEFAULT == "always"
        assert not hasattr(server, "keep_store")
        assert server.root.exists()
        assert (server.home / "server.token").read_text(encoding="utf-8") == (
            "fake-token\n"
        )
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
    # Dirty server (previously the explicit on_error policy case): a
    # dirty close keeps its home — now simply via the global constant.
    server2 = LedgerMindLocalServer(
        resolved_config(str(hook), raw),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "mgr",
        run_token="mgr2",
        driver_factory=fake_driver,
    )
    try:
        server2.start()
        server2.mark_dirty()
        server2.close()
        procs[-1].wait(timeout=10)
        assert server2.root.exists()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
    # Previously the explicit never policy case (close removed the
    # home): the per-instance knob was removed by user decision, so a
    # default close now retains the home under the global constant.
    server3 = LedgerMindLocalServer(
        resolved_config(str(hook), raw),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "mgr",
        run_token="mgr3",
        driver_factory=fake_driver,
    )
    try:
        server3.start()
        server3.close()
        procs[-1].wait(timeout=10)
        assert server3.root.exists()
        assert (server3.home / "server.token").read_text(encoding="utf-8") == (
            "fake-token\n"
        )
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()


def test_resolve_core_binary_ignores_lab_artifacts(tmp_path, monkeypatch):
    from harness.ledgermind_server import resolve_core_binary

    lab_python = tmp_path / "lab" / ".venv" / "bin" / "python"
    lab_python.parent.mkdir(parents=True)
    lab_python.write_text("", encoding="utf-8")
    artifact = (
        tmp_path
        / "lab"
        / "artifacts"
        / "old-run"
        / "memory"
        / ".harness"
        / "core"
        / "bin"
        / "ledgermind-core"
    )
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"stale-artifact-core")
    artifact.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(sab.SessionActionError) as excinfo:
        resolve_core_binary(None, local_python=lab_python)
    message = str(excinfo.value)
    assert "no executable Core binary found" in message
    installed = home / ".local/share/ledgermind/bin/ledgermind-core"
    assert f"installed:{installed}" in message
    assert str(artifact) not in message
    assert "lab-artifact" not in message


def test_resolve_core_binary_priority_config_installed_path(tmp_path, monkeypatch):
    from harness.ledgermind_server import resolve_core_binary

    def fake_core(path: Path, payload: bytes) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        path.chmod(0o755)
        return path

    home = tmp_path / "home"
    installed = fake_core(
        home / ".local/share/ledgermind/bin/ledgermind-core", b"installed-core"
    )
    on_path = fake_core(tmp_path / "bin" / "ledgermind-core", b"path-core")
    explicit = fake_core(tmp_path / "explicit" / "ledgermind-core", b"explicit-core")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("shutil.which", lambda name: str(on_path))
    path, source, _sha = resolve_core_binary(explicit)
    assert (path, source) == (explicit, "config")
    path, source, _sha = resolve_core_binary(None)
    assert (path, source) == (installed, "installed")
    installed.unlink()
    path, source, _sha = resolve_core_binary(None)
    assert (path, source) == (on_path, "path")


def test_resolve_core_binary_explicit_missing_no_fallback(tmp_path, monkeypatch):
    from harness.ledgermind_server import resolve_core_binary

    home = tmp_path / "home"
    installed = home / ".local/share/ledgermind/bin/ledgermind-core"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"installed-core")
    installed.chmod(0o755)
    missing = tmp_path / "explicit" / "ledgermind-core"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(sab.SessionActionError) as excinfo:
        resolve_core_binary(missing)
    message = str(excinfo.value)
    assert "explicit" in message
    assert str(missing) in message


def test_resolve_core_binary_explicit_not_executable_no_fallback(tmp_path, monkeypatch):
    from harness.ledgermind_server import resolve_core_binary

    home = tmp_path / "home"
    installed = home / ".local/share/ledgermind/bin/ledgermind-core"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"installed-core")
    installed.chmod(0o755)
    explicit = tmp_path / "explicit" / "ledgermind-core"
    explicit.parent.mkdir(parents=True)
    explicit.write_bytes(b"explicit-core")
    explicit.chmod(0o644)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(sab.SessionActionError) as excinfo:
        resolve_core_binary(explicit)
    message = str(excinfo.value)
    assert "explicit" in message
    assert str(explicit) in message


# ---------------------------------------------------------------------------
# Runner integration (offline, fake hook + fake server)
# ---------------------------------------------------------------------------


def test_runner_offline_full_run_with_fake_hook_and_server(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    record_path = tmp_path / "runner-records.jsonl"
    monkeypatch.setenv("FAKE_LM_RECORD", str(record_path))
    monkeypatch.setenv("FAKE_LM_MODE", "normal")
    monkeypatch.setenv("FAKE_LM_CONTEXT", CANNED_CONTEXT)
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["ledgermind"]
    config["_ledgermind_config"] = resolved_config(str(hook))
    config["_ledgermind_server_factory"] = (
        lambda resolved_cfg, *, space_ids, workdir, run_token: FakeServer(
            tmp_path / "runner-server-home"
        )
    )
    config["ledgermind_file_sha256"] = "sha256:" + "0" * 64
    config["ledgermind_config_digest"] = "sha256:" + "1" * 64
    config["ledgermind"] = {
        "render_deviation": lmb.LEDGERMIND_RENDER_DEVIATION,
        "ingest_format": lmb.LEDGERMIND_INGEST_FORMAT,
        "hook_binary_sha256": "",
        "core_binary_sha256": "",
        "core_source": "fake",
        "profile": "memory_write_v5",
        "context_limit": 8,
        "generation_concurrency": 50,
        "secret_refs": {"generation": "generation-api"},
    }
    runner.validate_config(config)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "ledgermind"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ledgermind"]["render_deviation"] == lmb.LEDGERMIND_RENDER_DEVIATION
    assert manifest["ledgermind"]["ingest_format"] == lmb.LEDGERMIND_INGEST_FORMAT
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "rounds_counted_tokens_unmetered"
    assert extraction["rounds_submitted"] > 0
    assert extraction["rounds_terminal"] == extraction["rounds_submitted"]
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(probes) == 3
    assert all(row["status"] != "memory_error" for row in probes)
    records = read_records(record_path)
    clears = [
        row
        for row in records
        if row["event"] == "SessionStart" and row["payload"].get("source") == "clear"
    ]
    assert len(clears) == 3


def test_runner_offline_parallel_run_with_fake_hook_and_server(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    monkeypatch.setenv(
        "FAKE_LM_RECORD", str(tmp_path / "runner-parallel-records.jsonl")
    )
    monkeypatch.setenv("FAKE_LM_MODE", "normal")
    monkeypatch.setenv("FAKE_LM_CONTEXT", CANNED_CONTEXT)
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["ledgermind"]
    config["workers"] = 2
    config["_ledgermind_config"] = resolved_config(str(hook))
    config["_ledgermind_server_factory"] = (
        lambda resolved_cfg, *, space_ids, workdir, run_token: FakeServer(
            tmp_path / "runner-parallel-server-home"
        )
    )
    config["ledgermind_file_sha256"] = "sha256:" + "0" * 64
    config["ledgermind_config_digest"] = "sha256:" + "1" * 64
    config["ledgermind"] = {
        "render_deviation": lmb.LEDGERMIND_RENDER_DEVIATION,
        "ingest_format": lmb.LEDGERMIND_INGEST_FORMAT,
        "hook_binary_sha256": "",
        "core_binary_sha256": "",
        "core_source": "fake",
        "profile": "memory_write_v5",
        "context_limit": 8,
        "generation_concurrency": 50,
        "secret_refs": {"generation": "generation-api"},
    }
    runner.validate_config(config)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "ledgermind"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "rounds_counted_tokens_unmetered"
    assert extraction["rounds_submitted"] > 0
    assert extraction["rounds_terminal"] == extraction["rounds_submitted"]
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(probes) == 3
    assert all(row["status"] != "memory_error" for row in probes)


# ---------------------------------------------------------------------------
# Review fixes: resolution token resolution, parallel telemetry (MEDIUM-2),
# startup-timeout reclaim (MEDIUM-3), RawRound via real bridge (MEDIUM-1)
# ---------------------------------------------------------------------------


def test_driver_resolve_secret_file_fallback_when_env_unset(tmp_path, monkeypatch):
    from harness import ledgermind_driver as drv

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    token_file = tmp_path / "openrouter.token"
    token_file.write_text("dummy-resolution-token\n", encoding="utf-8")
    assert (
        drv._resolve_secret(
            "OPENROUTER_API_KEY", str(token_file), "resolution-decision"
        )
        == "dummy-resolution-token"
    )


def test_driver_resolution_env_missing_fails_loudly(monkeypatch):
    from harness import ledgermind_driver as drv

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        drv._resolve_secret("OPENROUTER_API_KEY", None, "resolution-decision")


def test_server_start_fails_loudly_when_resolution_env_unset(
    tmp_path, monkeypatch, capfd
):
    lab_python = (
        Path(expand_string("${LEDGERMIND_ROOT:-~/Проекты/ledgermind}"))
        / "ledgermind-platform"
        / "lab"
        / ".venv"
        / "bin"
        / "python"
    )
    if not lab_python.is_file():
        pytest.skip("lab venv python unavailable for driver subprocess test")
    from harness import ledgermind_server as lms

    hook = write_fake_hook(tmp_path)
    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core")
    core.chmod(0o755)
    raw = valid_raw(str(hook))
    raw["local_python"] = str(lab_python)
    raw["core_binary"] = str(core)
    raw["generation"]["api_key_env"] = "MODEL_API_KEY"
    raw["resolution_decision_api_key_env"] = "OPENROUTER_API_KEY"
    raw["resolution_decision_api_key_token_file"] = None
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("MODEL_API_KEY", "dummy-generation-token-for-test")
    server = lms.LedgerMindLocalServer(
        resolved_config(str(hook), raw),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "unset-openrouter",
        run_token="unset1",
    )
    try:
        with pytest.raises(sab.SessionActionError):
            server.start()
        captured = capfd.readouterr()
        assert "OPENROUTER_API_KEY" in captured.err
        assert not (server.home / "secrets.json").exists()
    finally:
        server.close()


def test_parallel_telemetry_counted_exactly_once(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)

    class TelemetryServer(FakeServer):
        def __init__(self, home: Path) -> None:
            super().__init__(home)
            self._append_lock = threading.Lock()

        def wait_space_terminal(self, space_id, submitted, **kwargs):
            # jev leg: the only telemetry transport whose reported money
            # is booked (muse money comes from the gateway telescope).
            line = json.dumps(
                {
                    "event": "http",
                    "transport": "openrouter_decisions",
                    "model": "typesafe/jev-1.14",
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "reported_cost": 0.25,
                }
            )
            with self._append_lock:
                with (self.home / "provider-telemetry.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(line + "\n" + line + "\n")
            return {"terminal": submitted, "missing": 0}

    shared_server = TelemetryServer(tmp_path / "shared-server-home")
    guard = BudgetGuard(max_calls=100, budget_cap_usd=1000.0)
    backends = []
    for index in range(4):
        backend, _server, _records = make_backend(
            tmp_path,
            monkeypatch,
            hook,
            server=shared_server,
            guard=guard,
            workdir_name=f"par{index}",
        )
        backend.prepare()  # pins the shared telemetry cursor before events exist
        backends.append(backend)
    messages = [
        {"role": "user", "content": "parallel question"},
        {"role": "assistant", "content": "parallel answer"},
    ]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda backend: backend.ingest(messages), backends))
        stats_rows = [backend.stats() for backend in backends]
        assert sum(row["extraction_calls"] for row in stats_rows) == 8
        assert sum(row["extraction_prompt_tokens"] for row in stats_rows) == 80
        assert sum(row["extraction_completion_tokens"] for row in stats_rows) == 40
        assert sum(row["extraction_cost_usd"] for row in stats_rows) == pytest.approx(
            2.0
        )
        assert guard.spent_usd == pytest.approx(2.0)
        assert guard.calls == 4
        aggregated = runner._aggregate_ledgermind_stats(
            {"_ledgermind_config": backends[0].config}, stats_rows
        )
        assert aggregated["extraction_calls"] == 8
        # Live-phase extraction postdates the last probe read: never metered.
        assert aggregated["status"] == "rounds_counted_tokens_unmetered"
    finally:
        for backend in backends:
            backend.close()


# ---------------------------------------------------------------------------
# Money-source disjointness: muse via core gateway telescope, jev via
# telemetry reported_cost (transport=openrouter_decisions only)
# ---------------------------------------------------------------------------


class FakeCoreProxy:
    """Thread-safe stand-in for the shared ledgermind-core route proxy."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "last_activity_ts": None,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._counters)

    def bump(
        self,
        *,
        llm_calls: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            self._counters["llm_calls"] += llm_calls
            self._counters["llm_prompt_tokens"] += prompt_tokens
            self._counters["llm_completion_tokens"] += completion_tokens
            self._counters["llm_cached_tokens"] += cached_tokens
            self._counters["llm_cost_usd"] += cost_usd


def _append_telemetry(server_home: Path, events: list[dict]) -> None:
    with (server_home / "provider-telemetry.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def _muse_event(prompt: int = 100, completion: int = 20) -> dict:
    return {
        "event": "http",
        "transport": "openai_compatible",
        "model": "muse-ember-1.1",
        "input_tokens": prompt,
        "output_tokens": completion,
        "reported_cost": None,
        "status": "completed",
    }


def _jev_event(cost: float, prompt: int = 50, completion: int = 10) -> dict:
    return {
        "event": "http",
        "transport": "openrouter_decisions",
        "model": "typesafe/jev-1.14",
        "input_tokens": prompt,
        "output_tokens": completion,
        "reported_cost": cost,
        "status": "completed",
    }


def _embedding_event() -> dict:
    return {
        "event": "http",
        "transport": "openai_compatible",
        "model": "nemotron-3-embed-1b-bf16",
        "input_tokens": None,
        "output_tokens": None,
        "reported_cost": None,
        "status": "completed",
    }


def test_telemetry_money_disjoint_by_transport(tmp_path, monkeypatch):
    # muse (openai_compatible, reported None) + embedding (usage_unknown)
    # + a NON-jev trap with nonzero reported_cost: only jev money books;
    # the trap is surfaced in the ignored counters, never summed.
    hook = write_fake_hook(tmp_path)

    class MixedServer(FakeServer):
        def wait_space_terminal(self, space_id, submitted, **kwargs):
            trap = _muse_event(prompt=7, completion=3)
            trap["reported_cost"] = 9.99
            _append_telemetry(
                self.home,
                [_muse_event(), trap, _jev_event(0.01), _embedding_event()],
            )
            return {"terminal": submitted, "missing": 0}

    server = MixedServer(tmp_path / "mixed-server-home")
    guard = BudgetGuard(max_calls=100, budget_cap_usd=1000.0)
    messages = [
        {"role": "user", "content": "disjoint question"},
        {"role": "assistant", "content": "disjoint answer"},
    ]
    backends = []
    try:
        for index in range(2):
            backend, _s, _r = make_backend(
                tmp_path,
                monkeypatch,
                hook,
                probe_id=f"D{index}",
                server=server,
                guard=guard,
                workdir_name=f"disj{index}",
            )
            backend.ingest(messages)
            backends.append(backend)
        rows = [backend.stats() for backend in backends]
        assert sum(row["extraction_calls"] for row in rows) == 8
        assert sum(row["extraction_prompt_tokens"] for row in rows) == 314
        assert sum(row["extraction_completion_tokens"] for row in rows) == 66
        assert sum(row["jev_calls"] for row in rows) == 2
        assert sum(row["jev_cost_usd"] for row in rows) == pytest.approx(0.02)
        assert sum(row["extraction_cost_usd"] for row in rows) == pytest.approx(0.02)
        assert sum(row["telemetry_nonjev_money_events"] for row in rows) == 2
        assert sum(
            row["telemetry_nonjev_reported_cost_ignored_usd"] for row in rows
        ) == pytest.approx(19.98)
        assert guard.spent_usd == pytest.approx(0.02)
        # No core proxy in this contour: muse unknown, never fabricated.
        assert all(row["metering_complete"] is False for row in rows)
        assert all(row["core_gateway_cost_usd"] == 0.0 for row in rows)
    finally:
        for backend in backends:
            backend.close()


def test_core_telescope_partitions_across_backends(tmp_path, monkeypatch):
    # Two backends share one run_counter + one core route proxy; sibling
    # core activity lands between the settles (overlapping windows), yet
    # settled deltas partition the route total exactly once and the
    # guard receives muse + jev exactly once.
    hook = write_fake_hook(tmp_path)
    proxy = FakeCoreProxy()

    class TelescopeServer(FakeServer):
        def wait_space_terminal(self, space_id, submitted, **kwargs):
            proxy.bump(
                llm_calls=3,
                prompt_tokens=300,
                completion_tokens=60,
                cached_tokens=30,
                cost_usd=0.03,
            )
            _append_telemetry(self.home, [_muse_event(), _jev_event(0.005)])
            return {"terminal": submitted, "missing": 0}

    server = TelescopeServer(tmp_path / "telescope-server-home")
    server.core_proxy = proxy
    guard = BudgetGuard(max_calls=100, budget_cap_usd=1000.0)
    counter: dict = {"rounds": 0}
    lock = threading.Lock()
    messages = [
        {"role": "user", "content": "telescope question"},
        {"role": "assistant", "content": "telescope answer"},
    ]
    backends = []
    try:
        # Backends pin baseline0 (= zero snapshot) at construction,
        # before any core activity — the runner pins it pre-start.
        first, _s, _r = make_backend(
            tmp_path,
            monkeypatch,
            hook,
            probe_id="T1",
            server=server,
            guard=guard,
            workdir_name="tel1",
            run_counter=counter,
            run_lock=lock,
            run_token="teltok",
        )
        second, _s, _r = make_backend(
            tmp_path,
            monkeypatch,
            hook,
            probe_id="T2",
            server=server,
            guard=guard,
            workdir_name="tel2",
            run_counter=counter,
            run_lock=lock,
            run_token="teltok",
        )
        backends = [first, second]
        first.ingest(messages)
        # Sibling-family core activity between the two settles.
        proxy.bump(
            llm_calls=2,
            prompt_tokens=200,
            completion_tokens=40,
            cached_tokens=10,
            cost_usd=0.02,
        )
        second.ingest(messages)

        rows = [backend.stats() for backend in backends]
        final = proxy.snapshot()
        baseline0 = counter["ledgermind_core_proxy_baseline0"]
        assert sum(row["core_gateway_calls"] for row in rows) == (
            final["llm_calls"] - baseline0["llm_calls"]
        )
        assert sum(row["core_gateway_prompt_tokens"] for row in rows) == (
            final["llm_prompt_tokens"] - baseline0["llm_prompt_tokens"]
        )
        assert sum(row["core_gateway_cost_usd"] for row in rows) == pytest.approx(
            final["llm_cost_usd"] - baseline0["llm_cost_usd"]
        )
        assert rows[0]["core_gateway_cost_usd"] == pytest.approx(0.03)
        assert rows[1]["core_gateway_cost_usd"] == pytest.approx(0.05)
        assert sum(row["jev_cost_usd"] for row in rows) == pytest.approx(0.01)
        assert sum(row["extraction_cost_usd"] for row in rows) == pytest.approx(0.09)
        assert guard.spent_usd == pytest.approx(0.09)
        assert all(row["metering_complete"] is True for row in rows)
        assert runner._ledgermind_telescope_reconciles(proxy, counter) is True
    finally:
        for backend in backends:
            backend.close()


def test_core_telescope_metered_zero_is_loud(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    proxy = FakeCoreProxy()
    server = FakeServer(tmp_path / "zero-server-home")
    server.core_proxy = proxy
    backend, _s, _r = make_backend(
        tmp_path,
        monkeypatch,
        hook,
        server=server,
        guard=BudgetGuard(max_calls=100, budget_cap_usd=1000.0),
    )
    try:
        with pytest.raises(MemoryBackendError, match="metered zero"):
            backend.ingest(
                [
                    {"role": "user", "content": "zero question"},
                    {"role": "assistant", "content": "zero answer"},
                ]
            )
    finally:
        backend.close()


def test_close_drains_jev_tail(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)

    class TailServer(FakeServer):
        def wait_space_terminal(self, space_id, submitted, **kwargs):
            _append_telemetry(self.home, [_jev_event(0.01)])
            return {"terminal": submitted, "missing": 0}

    server = TailServer(tmp_path / "tail-server-home")
    guard = BudgetGuard(max_calls=100, budget_cap_usd=1000.0)
    backend, _s, _r = make_backend(
        tmp_path,
        monkeypatch,
        hook,
        server=server,
        guard=guard,
    )
    try:
        backend.ingest(
            [
                {"role": "user", "content": "tail question"},
                {"role": "assistant", "content": "tail answer"},
            ]
        )
        before = backend.stats()
        assert before["jev_calls"] == 1
        assert before["jev_cost_usd"] == pytest.approx(0.01)
        # jev + muse events land AFTER the last probe read.
        _append_telemetry(server.home, [_jev_event(0.02), _muse_event()])
        backend.close()
        after = backend.stats()
        assert after["jev_calls"] == 2
        assert after["jev_cost_usd"] == pytest.approx(0.03)
        assert after["extraction_cost_usd"] == pytest.approx(0.03)
        assert after["extraction_prompt_tokens"] == (
            before["extraction_prompt_tokens"] + 50 + 100
        )
        assert guard.spent_usd == pytest.approx(0.03)
    finally:
        backend.close()


def test_runner_aggregate_muse_plus_jev_converges(tmp_path, monkeypatch):
    # Full offline runner contour: fake hook + fake server carrying a
    # shared core proxy. Aggregate extraction must be muse settled +
    # jev telemetry, and costs must split guard spent exactly.
    hook = write_fake_hook(tmp_path)
    monkeypatch.setenv("FAKE_LM_RECORD", str(tmp_path / "agg-records.jsonl"))
    monkeypatch.setenv("FAKE_LM_MODE", "normal")
    monkeypatch.setenv("FAKE_LM_CONTEXT", CANNED_CONTEXT)
    proxy = FakeCoreProxy()

    class AggServer(FakeServer):
        def __init__(self, home: Path) -> None:
            super().__init__(home)
            self.proxy = proxy

        def wait_space_terminal(self, space_id, submitted, **kwargs):
            proxy.bump(
                llm_calls=2,
                prompt_tokens=200,
                completion_tokens=40,
                cached_tokens=10,
                cost_usd=0.01,
            )
            _append_telemetry(self.home, [_muse_event(), _jev_event(0.002)])
            return {"terminal": submitted, "missing": 0}

    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["ledgermind"]
    config["_ledgermind_config"] = resolved_config(str(hook))
    config["_ledgermind_server_factory"] = (
        lambda resolved_cfg, *, space_ids, workdir, run_token: AggServer(
            tmp_path / "agg-server-home"
        )
    )
    config["ledgermind_file_sha256"] = "sha256:" + "0" * 64
    config["ledgermind_config_digest"] = "sha256:" + "1" * 64
    config["ledgermind"] = {
        "render_deviation": lmb.LEDGERMIND_RENDER_DEVIATION,
        "ingest_format": lmb.LEDGERMIND_INGEST_FORMAT,
        "hook_binary_sha256": "",
        "core_binary_sha256": "",
        "core_source": "fake",
        "profile": "memory_write_v5",
        "context_limit": 8,
        "generation_concurrency": 50,
        "secret_refs": {"generation": "generation-api"},
    }
    runner.validate_config(config)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "ledgermind"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    # The mini family has 3 probes but one stage submits zero new
    # segments (no wait/settle for it): 2 settles x (muse 0.01 core +
    # jev 0.002 telemetry); its row is vacuously metering-complete.
    assert extraction["core_gateway_cost_usd"] == pytest.approx(0.02)
    assert extraction["core_gateway_calls"] == 4
    assert extraction["jev_calls"] == 2
    assert extraction["jev_cost_usd"] == pytest.approx(0.004)
    assert extraction["extraction_cost_usd"] == pytest.approx(0.024)
    assert extraction["metering_complete"] is True
    assert extraction["status"] == "metered_gateway_jev_telemetry"
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "metered_gateway_jev_telemetry"
    assert costs["memory_cost_usd"] == pytest.approx(0.024)
    assert costs["cost_usd"] == pytest.approx(metrics["budget_guard"]["spent_usd"])
    assert costs["agent_and_judge_cost_usd"] == pytest.approx(
        costs["cost_usd"] - costs["memory_cost_usd"]
    )
    assert costs["memory_cost_usd"] + costs["agent_and_judge_cost_usd"] == (
        pytest.approx(costs["cost_usd"])
    )


def test_startup_timeout_reclaims_started_local(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core")
    core.chmod(0o755)
    raw = valid_raw(str(hook))
    raw["local_python"] = sys.executable
    raw["core_binary"] = str(core)
    raw["limits"]["startup_timeout_s"] = 1
    fake_driver = tmp_path / "fake_driver_timeout.py"
    fake_driver.write_text(
        """
import json, socket, subprocess, sys, time
from pathlib import Path

spec = json.loads(sys.stdin.readline())
home = Path(spec["home"])
home.mkdir(parents=True, exist_ok=True)
probe = socket.socket()
probe.bind(("127.0.0.1", 0))
port = probe.getsockname()[1]
probe.close()
(home / "server.port").write_text(str(port) + "\\n")
child_code = (
    "import socket,sys,time; "
    "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); "
    "s.bind(('127.0.0.1',int(sys.argv[1]))); s.listen(1); time.sleep(60)"
)
child = subprocess.Popen([sys.executable, "-c", child_code, str(port)])
(home / "server.pid").write_text(str(child.pid) + "\\n")
time.sleep(60)
""",
        encoding="utf-8",
    )
    server = LedgerMindLocalServer(
        resolved_config(str(hook), raw),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "timeout-mgr",
        run_token="timeout1",
        driver_script=fake_driver,
    )
    child_pid: int | None = None
    try:
        with pytest.raises(sab.SessionActionError):
            server.start()
        child_pid = int(
            (server.home / "server.pid").read_text(encoding="utf-8").strip()
        )
        port = int((server.home / "server.port").read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"started Local child {child_pid} survived startup timeout")
        import socket as _socket

        with _socket.socket() as sock:
            sock.settimeout(2)
            assert sock.connect_ex(("127.0.0.1", port)) != 0  # port free again
    finally:
        if child_pid is not None:
            try:
                os.kill(child_pid, 9)
            except OSError:
                pass
        server.close()


_RAW_ROUND_HELPER = """
import json, sys
from pathlib import Path

k_root = sys.argv[1]
transcripts_dir = Path(sys.argv[2])
sys.path.insert(0, k_root + "/integrations/src")
sys.path.insert(0, k_root + "/protocol/python/src")
sys.path.insert(0, k_root + "/local/src")
from ledgermind_integrations.adapters.lifecycle import bridge as _bridge
from ledgermind_integrations.adapters.hermes.round_capture import build_raw_round
from ledgermind_protocol.models import RawRoundRequest

results = {}
for path in sorted(transcripts_dir.glob("*.jsonl")):
    from ledgermind_integrations.adapters.lifecycle.transcripts import (
        round_from_native_transcript,
    )

    # Live memroi lifecycle config targets codex; the bridge seals via
    # round_from_native_transcript(config.target, ...) — mirror that.
    events = round_from_native_transcript("codex", str(path), "sess-seed", "")
    finals = sum(1 for event in events if event.get("final"))
    entry = {"finals": finals, "ok": False}
    try:
        raw_round = build_raw_round(
            memory_space_id="memroi-P1",
            source_system="codex",
            source_instance_id="memroi-test",
            profile_id="memroi-codex",
            session_id="sess-seed",
            round_id="r-" + path.stem,
            started_at="2026-01-01T00:00:00Z",
            completed_at="2026-01-01T00:00:01Z",
            events=events,
        )
        RawRoundRequest.model_validate(raw_round)
        entry["ok"] = True
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
    results[path.stem] = entry
print(json.dumps(results))
"""


def test_raw_round_via_real_bridge_five_forms(tmp_path):
    template = _expanded_template()
    hook_path = Path(str(template["hook_binary"])).expanduser()
    integrations_python = hook_path.parent / "python"
    if not integrations_python.is_file():
        pytest.skip(f"integrations venv python unavailable: {integrations_python}")
    k_root = str(hook_path.parents[3])
    tool_call = {
        "id": "call-9",
        "type": "function",
        "function": {"name": "record_x", "arguments": '{"value": "1"}'},
    }
    forms: dict[str, list[dict]] = {
        "multiturn": [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "intermediate text"},
            {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call-9", "content": "tool output"},
            {"role": "assistant", "content": "final answer"},
        ],
        "no-assistant": [
            {"role": "user", "content": "question without any assistant text"},
        ],
        "tool-only": [
            {"role": "user", "content": "question answered only by a tool"},
            {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call-9", "content": "tool output"},
        ],
        "text-and-tool-same-message": [
            {"role": "user", "content": "question with text and tool together"},
            {
                "role": "assistant",
                "content": "working on it",
                "tool_calls": [tool_call],
            },
            {"role": "tool", "tool_call_id": "call-9", "content": "tool output"},
            {"role": "assistant", "content": "wrapped up"},
        ],
        "final-text-before-tool": [
            {"role": "user", "content": "question whose last text precedes the tool"},
            {"role": "assistant", "content": "the substantive answer"},
            {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call-9", "content": "tool output"},
        ],
    }
    transcripts_dir = tmp_path / "rawround-transcripts"
    transcripts_dir.mkdir()
    for name, messages in forms.items():
        records, _orphans, _last, _has = lmb.build_round_transcript(messages)
        (transcripts_dir / f"{name}.jsonl").write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in records
            ),
            encoding="utf-8",
        )
    helper = tmp_path / "raw_round_helper.py"
    helper.write_text(_RAW_ROUND_HELPER, encoding="utf-8")
    completed = subprocess.run(
        [str(integrations_python), str(helper), k_root, str(transcripts_dir)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    results = json.loads(completed.stdout.strip().splitlines()[-1])
    assert set(results) == set(forms)
    for name, entry in results.items():
        assert entry["finals"] == 1, f"{name}: {entry}"
        assert entry["ok"] is True, f"{name}: {entry}"


_SEED_VALIDATE_HELPER = """
import json, sqlite3, sys
from pathlib import Path

memroi_root = sys.argv[1]
spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
sys.path.insert(0, memroi_root)
from harness import ledgermind_driver as drv

drv._seed_home(spec)
home = Path(spec["home"])
from ledgermind_local.config import LocalConfig

raw_text = (home / "config.json").read_text(encoding="utf-8")
config = LocalConfig.model_validate_json(raw_text)
payload = json.loads(raw_text)
connection = sqlite3.connect(home / "rounds.db")
connection.row_factory = sqlite3.Row
row = connection.execute(
    "SELECT base_url, model FROM inference_profiles "
    "WHERE profile_id = 'generation-operational'"
).fetchone()
print(
    json.dumps(
        {
            "semantic_language": config.semantic_language,
            "config_version": config.config_version,
            "generation_concurrency": config.generation_concurrency,
            "embedding": {
                "endpoint": config.embedding.endpoint,
                "model": config.embedding.model,
                "dimensions": config.embedding.dimensions,
                "max_concurrency": config.embedding.max_concurrency,
            },
            "reranker": {
                "mode": config.reranker.mode,
                "endpoint": config.reranker.endpoint,
                "model": config.reranker.model,
            },
            "generation_operational": dict(row) if row else None,
            "required_present": all(
                key in payload for key in ("config_version", "semantic_language")
            ),
        }
    )
)
"""


def test_seed_home_writes_full_valid_localconfig(tmp_path, monkeypatch):
    template = _expanded_template()
    lab_python = Path(str(template["local_python"])).expanduser()
    if not lab_python.is_file():
        pytest.skip(f"lab venv python unavailable: {lab_python}")
    hook = write_fake_hook(tmp_path)
    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core-bytes")
    core.chmod(0o755)
    raw = valid_raw(str(hook))
    raw["local_python"] = str(lab_python)
    raw["core_binary"] = str(core)
    raw["generation"]["api_key_env"] = "MODEL_API_KEY"
    raw["resolution_decision"] = "off"
    raw["semantic_language"] = "en"
    cfg = resolved_config(str(hook), raw)
    home = tmp_path / "seed-home" / "home"
    spec = lms_driver_spec(cfg, home, core)
    spec_path = tmp_path / "driver-spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setenv("MODEL_API_KEY", "dummy-generation-token-for-seed-test")
    helper = tmp_path / "seed_validate_helper.py"
    helper.write_text(_SEED_VALIDATE_HELPER, encoding="utf-8")
    completed = subprocess.run(
        [str(lab_python), str(helper), str(ROOT), str(spec_path)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    summary = json.loads(completed.stdout.strip().splitlines()[-1])
    assert summary["semantic_language"] == "en"
    assert summary["config_version"] >= 1
    assert summary["required_present"] is True
    assert summary["generation_concurrency"] == 50
    assert summary["embedding"] == {
        "endpoint": spec["embedding"]["endpoint"],
        "model": spec["embedding"]["model"],
        "dimensions": spec["embedding"]["dimensions"],
        "max_concurrency": 16,
    }
    assert summary["reranker"]["mode"] == "api"
    assert summary["reranker"]["endpoint"] == spec["reranker"]["endpoint"]
    assert summary["reranker"]["model"] == spec["reranker"]["model"]
    assert summary["generation_operational"] == {
        "base_url": spec["generation"]["endpoint"],
        "model": spec["generation"]["model"],
    }
    config_path = home / "config.json"
    assert config_path.is_file()
    assert (config_path.stat().st_mode & 0o777) == 0o600


def test_server_home_is_absolute_for_relative_workdir(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    monkeypatch.chdir(tmp_path)
    server = LedgerMindLocalServer(
        resolved_config(str(hook)),
        space_ids=["memroi-P1"],
        workdir=Path("relative-work"),
        run_token="rel1",
    )
    assert server.home.is_absolute()
    assert server.root.is_absolute()
    assert driver_spec_home_is_absolute(server)


def driver_spec_home_is_absolute(server) -> bool:
    from harness.ledgermind_server import driver_spec as _driver_spec

    spec = _driver_spec(
        server.config, home=server.home, core_binary=Path("/tmp/core"), space_ids=[]
    )
    return Path(spec["home"]).is_absolute()


def lms_driver_spec(cfg, home: Path, core: Path) -> dict:
    from harness.ledgermind_server import driver_spec

    return driver_spec(cfg, home=home, core_binary=core, space_ids=["memroi-P1"])


# ---------------------------------------------------------------------------
# Live-incident-3 regressions: absolute spool paths end-to-end (real hook
# binary against a fake Local HTTP server) and SIGTERM handling.
# ---------------------------------------------------------------------------


def _template_hook_binary() -> Path:
    template = _expanded_template()
    return Path(str(template["hook_binary"])).expanduser()


def test_real_hook_binary_against_fake_local_http(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hook = _template_hook_binary()
    if not hook.is_file():
        pytest.skip(f"configured hook binary unavailable: {hook}")
    integrations_python = hook.parent / "python"
    if not integrations_python.is_file():
        pytest.skip(f"integrations venv python unavailable: {integrations_python}")
    k_root = str(hook.parents[3])
    # The fake Local validates each POST /rounds body with the real
    # RawRoundRequest (extra="forbid") in a subprocess, like the real
    # server: any stray key the bridge client injects (live incident 4:
    # semantic_language -> 422 on every round) fails validation here too.
    validate_helper = tmp_path / "validate_round_helper.py"
    validate_helper.write_text(
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[2] + '/integrations/src')\n"
        "sys.path.insert(0, sys.argv[2] + '/protocol/python/src')\n"
        "from ledgermind_protocol.models import RawRoundRequest\n"
        "payload = json.loads(open(sys.argv[1], encoding='utf-8').read())\n"
        "RawRoundRequest.model_validate(payload)\n"
        "print('ok')\n",
        encoding="utf-8",
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence test server access log
            pass

        def _reply(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            expected = f"Bearer {self.server.expected_token}"
            return self.headers.get("Authorization") == expected

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            if self.path == "/rounds":
                self.server.round_attempts.append(self.headers.get("Authorization"))
                if not self._authorized():
                    self._reply(401, {"detail": "unauthorized"})
                    return
                counter = len(self.server.rounds) + len(self.server.validation_failures)
                body_path = self.server.body_dir / f"round-{counter}.json"
                body_path.write_bytes(body)
                checked = subprocess.run(
                    [
                        str(self.server.integrations_python),
                        str(self.server.validate_helper),
                        str(body_path),
                        self.server.k_root,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if checked.returncode != 0:
                    self.server.validation_failures.append(
                        {
                            "keys": sorted(json.loads(body.decode("utf-8")).keys()),
                            "error": checked.stderr.strip()[-300:],
                        }
                    )
                    self._reply(422, {"detail": "validation failed"})
                    return
                self.server.rounds.append(json.loads(body.decode("utf-8")))
                self._reply(202, {})
            elif self.path == "/context/retrieve":
                if not self._authorized():
                    self._reply(401, {"detail": "unauthorized"})
                    return
                self._reply(
                    200,
                    {
                        "schema_version": 2,
                        "retrieval_request_id": "fake-retrieval-1",
                        "items": [],
                        "delivered_value_ids": [],
                    },
                )
            elif self.path == "/context/injection-events":
                self._reply(200, {})
            else:
                self._reply(404, {"detail": "not found"})

        def do_GET(self) -> None:
            self._reply(404, {"detail": "not found"})

    http_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_server.expected_token = "test-token-123"
    http_server.rounds = []
    http_server.round_attempts = []
    http_server.validation_failures = []
    http_server.body_dir = tmp_path / "round-bodies"
    http_server.body_dir.mkdir()
    http_server.integrations_python = integrations_python
    http_server.validate_helper = validate_helper
    http_server.k_root = k_root
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{http_server.server_address[1]}"

    class HttpFakeServer:
        def __init__(self, home: Path, token: str) -> None:
            self.home = Path(home)
            self.home.mkdir(parents=True, exist_ok=True)
            self.token_file = self.home / "server.token"
            self.token_file.write_text(token + "\n", encoding="utf-8")
            self.base_url = base_url
            self.bound: list[str] = []

        def bind_space(self, space_id: str) -> None:
            self.bound.append(space_id)

        def mark_dirty(self) -> None:
            pass

        def wait_space_terminal(self, space_id, submitted, **kwargs):
            return {"terminal": submitted, "missing": 0}

    monkeypatch.chdir(tmp_path)  # relative workdir pins the incident-3 bug
    messages = multi_turn_messages() + [
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
    ]
    try:
        server = HttpFakeServer(tmp_path / "http-server-home", "test-token-123")
        backend = lmb.LedgerMindBackend(
            resolved_config(str(hook)),
            probe_id="P1",
            memory_space_id="memroi-P1",
            workdir=Path("rel-work"),
            budget_tokens=4096,
            top_k=8,
            server=server,
        )
        try:
            stats = backend.ingest(messages)
            lifecycle = json.loads(
                (
                    tmp_path / "rel-work" / f"P1-{backend.run_token}" / "lifecycle.json"
                ).read_text(encoding="utf-8")
            )
            assert Path(lifecycle["spool_dir"]).is_absolute()
            assert "semantic_language" not in lifecycle
            assert http_server.validation_failures == []
            assert all(
                "semantic_language" not in payload for payload in http_server.rounds
            )
            assert stats["rounds_submitted"] == 2
            assert stats["rounds_delivered"] == 2
            assert len(http_server.rounds) == 2
            assert all(
                payload["memory_space_id"] == "memroi-P1"
                for payload in http_server.rounds
            )
            assert http_server.round_attempts
            assert all(
                auth == "Bearer test-token-123" for auth in http_server.round_attempts
            )
        finally:
            backend.close()

        # Broken token: rounds never accepted -> fast explicit failure,
        # not a silent fall-through into the terminal poll.
        bad_server = HttpFakeServer(tmp_path / "http-server-home-bad", "wrong-token")
        bad_backend = lmb.LedgerMindBackend(
            resolved_config(str(hook)),
            probe_id="P1",
            memory_space_id="memroi-P1",
            workdir=Path("rel-work-bad"),
            budget_tokens=4096,
            top_k=8,
            server=bad_server,
        )
        try:
            started = time.monotonic()
            with pytest.raises(MemoryBackendError, match="delivered"):
                bad_backend.ingest(messages)
            assert time.monotonic() - started < 60
            assert len(http_server.rounds) == 2  # unchanged: nothing accepted
            assert bad_backend.stats()["rounds_delivered"] < 2
        finally:
            bad_backend.close()
    finally:
        http_server.shutdown()
        http_server.server_close()


def test_signal_handler_kills_local_and_close_restores(tmp_path):
    import signal as signal_mod

    hook = write_fake_hook(tmp_path)
    procs: list[subprocess.Popen] = []

    def fake_driver(spec, root):
        home = Path(root) / "home"
        home.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        procs.append(proc)
        (home / "server.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        (home / "server.token").write_text("fake-token\n", encoding="utf-8")
        return {
            "pid": proc.pid,
            "port": 8766,
            "base_url": "http://127.0.0.1:8766",
            "ready": True,
        }

    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core")
    core.chmod(0o755)
    raw = valid_raw(str(hook))
    raw["core_binary"] = str(core)
    server = LedgerMindLocalServer(
        resolved_config(str(hook), raw),
        space_ids=["memroi-P1"],
        workdir=tmp_path / "sig-mgr",
        run_token="sig1",
        driver_factory=fake_driver,
    )
    try:
        server.start()
        assert signal_mod.getsignal(signal_mod.SIGTERM) == server._signal_handler
        server._handle_terminate_signal(signal_mod.SIGTERM)
        procs[0].wait(timeout=10)
        assert procs[0].poll() is not None
        assert server.pid is None
    finally:
        server.close()
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
    assert signal_mod.getsignal(signal_mod.SIGTERM) != server._signal_handler


# ---------------------------------------------------------------------------
# Systemic boundaries: absolute paths, seeded/lifecycle validation, loud
# missing-rounds failure, combined shipped-template chain.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw.update({"hook_binary": "relative/hook"}),
        lambda raw: raw.update({"local_python": "relative/python"}),
        lambda raw: raw.update({"core_binary": "relative/core"}),
    ],
)
def test_template_relative_paths_rejected(tmp_path, mutate):
    hook = write_fake_hook(tmp_path)
    raw = valid_raw(str(hook))
    mutate(raw)
    with pytest.raises(sab.SessionActionError) as excinfo:
        resolved_config(str(hook), raw)
    message = str(excinfo.value)
    assert "absolute" in message
    assert any(
        name in message for name in ("hook_binary", "local_python", "core_binary")
    )


def test_ingest_missing_terminal_rounds_fails_loudly(tmp_path, monkeypatch):
    hook = write_fake_hook(tmp_path)
    server = FakeServer(tmp_path / "missing-server-home", terminal_for=0)
    backend, _server, _records = make_backend(
        tmp_path, monkeypatch, hook, server=server, workdir_name="missing"
    )
    with pytest.raises(MemoryBackendError, match=r"submitted=1 terminal=0 missing=1"):
        backend.ingest(multi_turn_messages())
    backend.close()


_CORRUPT_SEED_HELPER = """
import json, sys
from pathlib import Path

memroi_root = sys.argv[1]
spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
sys.path.insert(0, memroi_root)
from harness import ledgermind_driver as drv

drv._seed_home(spec)
home = Path(spec["home"])
config_path = home / "config.json"
payload = json.loads(config_path.read_text(encoding="utf-8"))
payload["semantic_language"] = None
config_path.write_text(json.dumps(payload), encoding="utf-8")
drv._assert_valid_localconfig_file(config_path)
print("UNEXPECTEDLY VALID")
"""


def test_driver_rejects_corrupted_seeded_config(tmp_path, monkeypatch):
    template = _expanded_template()
    lab_python = Path(str(template["local_python"])).expanduser()
    if not lab_python.is_file():
        pytest.skip(f"lab venv python unavailable: {lab_python}")
    hook = write_fake_hook(tmp_path)
    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core-bytes")
    core.chmod(0o755)
    raw = valid_raw(str(hook))
    raw["local_python"] = str(lab_python)
    raw["core_binary"] = str(core)
    raw["generation"]["api_key_env"] = "MODEL_API_KEY"
    raw["resolution_decision"] = "off"
    cfg = resolved_config(str(hook), raw)
    spec_path = tmp_path / "corrupt-spec.json"
    spec_path.write_text(
        json.dumps(lms_driver_spec(cfg, tmp_path / "corrupt-home" / "home", core)),
        encoding="utf-8",
    )
    monkeypatch.setenv("MODEL_API_KEY", "dummy-generation-token-for-test")
    helper = tmp_path / "corrupt_seed_helper.py"
    helper.write_text(_CORRUPT_SEED_HELPER, encoding="utf-8")
    completed = subprocess.run(
        [str(lab_python), str(helper), str(ROOT), str(spec_path)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode != 0
    assert "UNEXPECTEDLY VALID" not in completed.stdout
    assert "config.json" in completed.stderr
    assert "semantic_language" in completed.stderr


_LIFECYCLE_PROBE_HELPER = """
import json, os, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1] + "/integrations/src")
sys.path.insert(0, sys.argv[1] + "/protocol/python/src")
from ledgermind_integrations.adapters.lifecycle.config import load_lifecycle_config

cfg = load_lifecycle_config(sys.argv[2])
print(
    json.dumps(
        {
            "semantic_language": cfg.semantic_language,
            "spool_abs": os.path.isabs(cfg.spool_dir),
            "token_abs": os.path.isabs(cfg.token_file),
            "runtime_abs": os.path.isabs(cfg.runtime_command),
            "memory_space_id": cfg.memory_space_id,
            "target": cfg.target,
        }
    )
)
"""


def test_shipped_template_and_scenario_seed_and_lifecycle(tmp_path, monkeypatch):
    template = _expanded_template()
    lab_python = Path(str(template["local_python"])).expanduser()
    hook_path = Path(str(template["hook_binary"])).expanduser()
    integrations_python = hook_path.parent / "python"
    if not lab_python.is_file():
        pytest.skip(f"lab venv python unavailable: {lab_python}")
    if not integrations_python.is_file():
        pytest.skip(f"integrations venv python unavailable: {integrations_python}")
    from harness.ledgermind_server import driver_spec

    # Shipped template + shipped mini scenario through the real loader.
    scenario_config = runner.load_config(ROOT / "configs" / "scenarios" / "mini.json")
    cfg = scenario_config["_ledgermind_config"]
    jobs, _hashes, _derived = runner.build_jobs(scenario_config)
    space_ids = [f"memroi-{job['probe_id']}" for job in jobs]
    core = tmp_path / "ledgermind-core"
    core.write_bytes(b"fake-core-bytes")
    core.chmod(0o755)
    seeded_home = tmp_path / "combined-home" / "home"
    spec = driver_spec(cfg, home=seeded_home, core_binary=core, space_ids=space_ids)
    spec_path = tmp_path / "combined-spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    # Dummy env credentials win over the template token files, so the seed
    # subprocess never reads the real secret files.
    monkeypatch.setenv("MODEL_API_KEY", "dummy-generation-token-combined")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-resolution-token-combined")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "dummy-embedding-token-combined")
    seed_helper = tmp_path / "combined_seed_helper.py"
    seed_helper.write_text(_SEED_VALIDATE_HELPER, encoding="utf-8")
    completed = subprocess.run(
        [str(lab_python), str(seed_helper), str(ROOT), str(spec_path)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    summary = json.loads(completed.stdout.strip().splitlines()[-1])
    assert summary["semantic_language"] == "en"
    assert summary["generation_concurrency"] == 50
    assert summary["embedding"]["max_concurrency"] == 16
    assert summary["embedding"]["endpoint"] == spec["embedding"]["endpoint"]
    assert summary["generation_operational"] == {
        "base_url": spec["generation"]["endpoint"],
        "model": spec["generation"]["model"],
    }

    class SeededHomeServer:
        def __init__(self, home: Path) -> None:
            self.home = Path(home)
            self.token_file = self.home / "server.token"
            self.base_url = "http://127.0.0.1:9"

        def bind_space(self, space_id: str) -> None:
            pass

        def mark_dirty(self) -> None:
            pass

        def wait_space_terminal(self, space_id, submitted, **kwargs):
            return {"terminal": submitted, "missing": 0}

    backend = lmb.LedgerMindBackend(
        cfg,
        probe_id="P1",
        memory_space_id="memroi-P1",
        workdir=tmp_path / "combined-work",
        budget_tokens=4096,
        top_k=8,
        server=SeededHomeServer(seeded_home),
    )
    try:
        backend.prepare()  # marker + real LifecycleConfig validation inside
        lifecycle_path = (
            tmp_path / "combined-work" / f"P1-{backend.run_token}" / "lifecycle.json"
        )
        lifecycle = json.loads(lifecycle_path.read_text(encoding="utf-8"))
        assert "semantic_language" not in lifecycle
        assert Path(lifecycle["spool_dir"]).is_absolute()
        assert Path(lifecycle["token_file"]).is_absolute()
        assert Path(lifecycle["runtime_command"]).is_absolute()
        assert lifecycle["memory_space_id"] == "memroi-P1"
        # Independent read through the real integrations loader.
        probe_helper = tmp_path / "lifecycle_probe_helper.py"
        probe_helper.write_text(_LIFECYCLE_PROBE_HELPER, encoding="utf-8")
        probed = subprocess.run(
            [
                str(integrations_python),
                str(probe_helper),
                str(hook_path.parents[3]),
                str(lifecycle_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert probed.returncode == 0, probed.stderr[-2000:]
        loaded = json.loads(probed.stdout.strip().splitlines()[-1])
        assert loaded == {
            "semantic_language": None,
            "spool_abs": True,
            "token_abs": True,
            "runtime_abs": True,
            "memory_space_id": "memroi-P1",
            "target": "codex",
        }
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Live gate (opt-in; skipped by default — live runs are orchestrator steps)
# ---------------------------------------------------------------------------


@pytest.mark.live_ledgermind
@pytest.mark.skipif(
    os.environ.get("MEMROI_LEDGERMIND_LIVE") != "1"
    or not os.environ.get("MEMROI_LEDGERMIND_CONFIG"),
    reason="live ledgermind checks require MEMROI_LEDGERMIND_LIVE=1 and MEMROI_LEDGERMIND_CONFIG",
)
def test_live_mini_ledgermind_recall_nonempty(tmp_path):
    live_config = runner.load_config(ROOT / "configs" / "scenarios" / "mini.json")
    runner.ensure_api_key(live_config)
    cfg = live_config["_ledgermind_config"]
    corpus = sab.load_json(MINI / "corpus.json")
    entry = next(iter(sab.iter_corpus_probes(corpus)))
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    server = LedgerMindLocalServer(
        cfg,
        space_ids=["memroi-P1"],
        workdir=tmp_path / "live-server",
        run_token="live1",
    )
    server.start()
    try:
        backend = lmb.LedgerMindBackend(
            cfg,
            probe_id="P1",
            memory_space_id="memroi-P1",
            workdir=tmp_path / "live-work",
            budget_tokens=4096,
            top_k=8,
            server=server,
        )
        try:
            sessions = sab.load_json(MINI / "sessions.json")
            scenario = next(
                row
                for row in sessions["scenarios"]
                if row["id"] == entry["scenario_id"]
            )
            backend.ingest(sab.probe_messages(scenario, "P1"))
            ctx = backend.recall(sab.retrieval_query(task))
            assert ctx.tokens <= 4096
            assert not ctx.empty
        finally:
            backend.close()
    finally:
        server.close()
    # Default retention: the full run trace stays as benchmark evidence.
    assert server.root.exists()


# ---------------------------------------------------------------------------
# Retries: LedgerMind's own shipped retry count, never a harness number
# ---------------------------------------------------------------------------


def _fake_installer_models(
    monkeypatch, retry_default: int, timeout_default: float = 180.0
) -> None:
    pytest.importorskip("pydantic")
    import types

    from pydantic import BaseModel, Field

    class AdvancedConfig(BaseModel):
        retry_attempts: int = Field(default=retry_default, ge=0, le=10)

    class GenerationConfig(BaseModel):
        timeout_seconds: float = Field(default=timeout_default, gt=0, le=600)

    models = types.ModuleType("ledgermind_local.installer.models")
    models.AdvancedConfig = AdvancedConfig  # type: ignore[attr-defined]
    models.GenerationConfig = GenerationConfig  # type: ignore[attr-defined]
    for name in ("ledgermind_local", "ledgermind_local.installer"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "ledgermind_local.installer.models", models)


def test_driver_generation_uses_shipped_retry_attempts(monkeypatch):
    from harness import ledgermind_driver as drv

    _fake_installer_models(monkeypatch, 7, timeout_default=123.0)
    generation = drv._Generation(
        {"endpoint": "http://127.0.0.1:9/v1", "model": "m"}, "dummy-token"
    )
    assert generation.max_retries == 7
    # The installer's own generation timeout, not a harness number.
    assert generation.timeout_seconds == 123.0
    # The operational slot keeps the arm's 16384 output ceiling.
    assert generation.max_output_tokens == 16384


def test_driver_embedding_retries_default_to_shipped(monkeypatch):
    from harness import ledgermind_driver as drv

    _fake_installer_models(monkeypatch, 5)
    shipped = drv._Embedding(
        {"endpoint": "http://127.0.0.1:8766/v1", "model": "emb", "max_retries": None},
        "dummy-token",
    )
    assert shipped.max_retries == 5
    explicit = drv._Embedding(
        {"endpoint": "http://127.0.0.1:8766/v1", "model": "emb", "max_retries": 2},
        "dummy-token",
    )
    assert explicit.max_retries == 2


def test_arm_config_leaves_retries_to_ledgermind():
    raw = json.loads((ROOT / "configs" / "ledgermind.json").read_text("utf-8"))
    assert raw["embedding"]["max_retries"] is None
    assert "max_retries" not in raw["generation"]
    source = (ROOT / "harness" / "ledgermind_driver.py").read_text("utf-8")
    assert "self.max_retries = 0" not in source
    assert "self.timeout_seconds = 300.0" not in source


def test_settings_deviations_recorded_in_manifest_block():
    assert all(isinstance(item, str) for item in lmb.LEDGERMIND_SETTINGS_DEVIATIONS)
    text = " ".join(lmb.LEDGERMIND_SETTINGS_DEVIATIONS)
    assert "16384" in text and "2048" in text and "8000" in text
    assert "LEDGERMIND_ROUND_SEMANTIC_OUTPUT_BUDGET" in text
    source = (ROOT / "tools" / "run_session_baselines.py").read_text("utf-8")
    assert (
        '"settings_deviations": list(LEDGERMIND_SETTINGS_DEVIATIONS)' in source
    )
