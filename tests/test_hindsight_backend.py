"""Offline tests for the hindsight backend (plan phase 5).

The hook side is an in-process fake repeating the frozen phase-0
plugin semantics: Stop enqueues a deterministic operation id derived
from the transcript (cursor file under $TMPDIR/hindsight-codex/),
extraction completes asynchronously (detached handle wait), and
UserPromptSubmit in reflect mode returns a canned
``<hindsight_memory>`` block. The server is a fake exposing only
observational operations/health plus a proxy stub backed by the
counter file the fake runner maintains.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import hindsight_backend as hb  # noqa: E402
from harness.hindsight_server import HindsightServer  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402

CANNED_FACTS = [
    "FACT-ONE deploy window is Tuesday (sources: 2)",
    "FACT-TWO owner is the platform team (sources: 1)",
    "FACT-THREE extra detail (sources: 3)",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fake_plugin(tmp_path: Path) -> Path:
    root = tmp_path / "plugin"
    (root / "dist").mkdir(parents=True)
    (root / "hooks").mkdir(parents=True)
    for rel in (
        "dist/codex-sessionstart-hook.js",
        "dist/codex-hook.js",
        "dist/codex-stop-hook.js",
        "dist/mcp-server.js",
    ):
        (root / rel).write_text("// fake entrypoint\n", encoding="utf-8")
    (root / "plugin.json").write_text("{}\n", encoding="utf-8")
    (root / "hooks" / "hooks.json").write_text("{}\n", encoding="utf-8")
    (root / "vectorize-io-hindsight-coding-agents-0.9.1.tgz").write_bytes(b"fake")
    return root


def resolved_config(
    plugin_root: Path, *, limits_patch: dict | None = None, raw_patch=None
):
    raw = json.loads((ROOT / "configs" / "hindsight.json").read_text(encoding="utf-8"))
    raw["plugin"]["root"] = str(plugin_root)
    for key, rel in raw["plugin"]["entrypoints"].items():
        raw["plugin"]["entrypoint_sha256"][key] = _sha(plugin_root / rel)
    raw["plugin"]["tarball_sha256"] = _sha(
        plugin_root / "vectorize-io-hindsight-coding-agents-0.9.1.tgz"
    )
    raw["plugin"]["plugin_json_sha256"] = _sha(plugin_root / "plugin.json")
    raw["plugin"]["hooks_json_sha256"] = _sha(plugin_root / "hooks" / "hooks.json")
    raw["plugin"]["node"] = sys.executable
    raw["limits"].update(
        {
            "hook_timeout_s": 30,
            "capture_timeout_s": 10,
            "async_timeout_s": 60,
            "barrier_timeout_s": 60,
            "barrier_turn_allowance_s": 90,
            "poll_interval_s": 0.01,
            "settle_s": 0.05,
            "startup_timeout_s": 30,
        }
    )
    if limits_patch:
        raw["limits"].update(limits_patch)
    if raw_patch is not None:
        raw_patch(raw)
    return hb.validate_hindsight_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    ), raw


# -- fake server / proxy -------------------------------------------------------


def _load_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state), encoding="utf-8")


class FakeProxy:
    def __init__(self, state_path: Path) -> None:
        self._path = state_path

    def snapshot(self) -> dict:
        data = _load_state(self._path).get("counters") or {}
        return {
            "llm_calls": int(data.get("llm_calls", 0)),
            "llm_prompt_tokens": int(data.get("llm_prompt_tokens", 0)),
            "llm_completion_tokens": int(data.get("llm_completion_tokens", 0)),
            "llm_cached_tokens": int(data.get("llm_cached_tokens", 0)),
            "llm_cost_usd": float(data.get("llm_cost_usd", 0.0)),
            "embedding_calls": int(data.get("embedding_calls", 0)),
            "embedding_tokens": int(data.get("embedding_tokens", 0)),
            "embedding_cost_usd": 0.0,
            "last_activity_ts": (time.time() - 100.0) if data else None,
        }


class FakeServer:
    def __init__(self, state_path: Path, *, run_token: str = "tok12345") -> None:
        self.base_url = "http://127.0.0.1:18888"
        self.proxy = FakeProxy(state_path)
        self._state_path = state_path
        self.run_token = run_token
        self.calls: list[str] = []
        self.families: list[str] = []
        self.closed = False

    def bank_id(self, scenario_id: str) -> str:
        return hb.hindsight_bank_id(self.run_token, scenario_id)

    def start_family(self, scenario_id: str) -> str:
        self.families.append(str(scenario_id))
        return self.bank_id(scenario_id)

    def health(self) -> bool:
        self.calls.append("health")
        return True

    def operations(
        self,
        bank_id: str,
        *,
        status: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[dict]:
        # Faithful to the real API: most-recent-first (insertion order
        # reversed), default limit 20, optional status filter and
        # offset pagination.
        self.calls.append("operations")
        ops = [
            dict(op)
            for op in (_load_state(self._state_path).get("ops") or {}).values()
            if op.get("bank_id") == bank_id
        ]
        ops.reverse()
        if status is not None:
            ops = [op for op in ops if str(op.get("status") or "").lower() == status]
        start = int(offset or 0)
        page_size = 20 if limit is None else int(limit)
        return ops[start : start + page_size]

    def pending_operations(self, bank_id: str) -> list[dict]:
        self.calls.append("pending_operations")
        ops = (_load_state(self._state_path).get("ops") or {}).values()
        return [
            dict(op)
            for op in ops
            if op.get("bank_id") == bank_id
            and str(op.get("status") or "").lower() in ("pending", "processing")
        ]

    def operation_status(self, bank_id: str, operation_id: str) -> dict | None:
        self.calls.append("operation_status")
        op = (_load_state(self._state_path).get("ops") or {}).get(operation_id)
        if not isinstance(op, dict) or op.get("bank_id") != bank_id:
            return None
        return dict(op)

    def close(self) -> None:
        self.closed = True


# -- fake hook runner ------------------------------------------------------------


class _FakeHandle:
    def __init__(self, runner: "FakeHookRunner", env: dict) -> None:
        self._runner = runner
        self._env = env
        self.completed = False
        self._waits = 0

    def poll(self):
        return 0 if self.completed else None

    def wait(self, timeout=None):
        self._waits += 1
        if self._env.get("FAKE_HINDSIGHT_SLOW_WAITS") and self._waits == 1:
            raise TimeoutError("still running")
        self._runner.log.append(("wait", self._env.get("_turn_id")))
        env = dict(self._env)
        env.pop("_turn_id", None)
        if not env.get("FAKE_HINDSIGHT_FLUSH_MODE"):
            self._runner.complete_ops(env)
        self.completed = True
        return 0


class FakeHookRunner:
    """In-process plugin stand-in (see module docstring)."""

    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.handles: list[_FakeHandle] = []
        self.timeouts: list[tuple] = []

    # state helpers ---------------------------------------------------------

    def _state_path(self, env: dict) -> Path:
        return Path(env["FAKE_HINDSIGHT_STATE"])

    def apply_stop(self, env: dict, payload: dict) -> list[str]:
        """Register pending ops for the current transcript (idempotent)."""

        path = self._state_path(env)
        state = _load_state(path)
        ops = state.setdefault("ops", {})
        transcript = Path(payload["transcript_path"])
        digest = hashlib.sha256(transcript.read_bytes()).hexdigest()[:12]
        batch_id = f"op-{digest}"
        cfg_path = Path(env["HINDSIGHT_CONFIG"])
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        bank = cfg.get("bankId", "bank")
        session = str(payload.get("session_id"))
        for op_id, op_type in (
            (batch_id, "batch_retain"),
            (batch_id + "-r", "retain"),
            (batch_id + "-c", "consolidation"),
        ):
            if op_id not in ops:
                ops[op_id] = {
                    "operation_id": op_id,
                    "operation_type": op_type,
                    "status": "pending",
                    "bank_id": bank,
                    "document_id": f"conversation:{session}",
                }
        cursors = state.setdefault("cursors", {})
        cursor_ops = cursors.setdefault(session, [])
        if batch_id not in cursor_ops:
            cursor_ops.append(batch_id)
        _save_state(path, state)
        cursor_dir = Path(env["TMPDIR"]) / "hindsight-codex"
        cursor_dir.mkdir(parents=True, exist_ok=True)
        turns = len(
            [
                line
                for line in transcript.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        )
        (cursor_dir / f"{session}.retain.json").write_text(
            json.dumps(
                {"turns": turns, "ops": list(cursor_ops), "lastOp": cursor_ops[-1]}
            ),
            encoding="utf-8",
        )
        return cursor_ops

    def complete_ops(self, env: dict) -> None:
        if env.get("FAKE_HINDSIGHT_NEVER_COMPLETE"):
            return
        path = self._state_path(env)
        state = _load_state(path)
        ops = state.get("ops") or {}
        changed = False
        for op in ops.values():
            if op.get("status") != "completed":
                op["status"] = "completed"
                changed = True
        if changed and not env.get("FAKE_HINDSIGHT_NOCOUNTERS"):
            counters = state.setdefault("counters", {})
            bumped = state.setdefault("bumped", [])
            for op_id in list(ops):
                if op_id in bumped:
                    continue
                bumped.append(op_id)
                counters["llm_calls"] = int(counters.get("llm_calls", 0)) + 1
                counters["llm_prompt_tokens"] = (
                    int(counters.get("llm_prompt_tokens", 0)) + 1000
                )
                counters["llm_completion_tokens"] = (
                    int(counters.get("llm_completion_tokens", 0)) + 100
                )
                counters["llm_cached_tokens"] = int(
                    counters.get("llm_cached_tokens", 0)
                )
                counters["llm_cost_usd"] = (
                    float(counters.get("llm_cost_usd", 0.0)) + 0.001
                )
                counters["embedding_calls"] = (
                    int(counters.get("embedding_calls", 0)) + 1
                )
                counters["embedding_tokens"] = (
                    int(counters.get("embedding_tokens", 0)) + 20
                )
                counters["embedding_cost_usd"] = 0.0
        _save_state(path, state)

    def _diag(self, env: dict, event: str) -> None:
        home = Path(env["HOME"])
        path = home / ".hindsight" / "coding-agents-logs" / "diag.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event}) + "\n")

    # runner protocol ---------------------------------------------------------

    def __call__(self, argv, payload_text, *, timeout, cwd, env, detached=False):
        del cwd
        payload = json.loads(payload_text) if payload_text.strip() else {}
        self.timeouts.append(
            (payload.get("hook_event_name"), timeout, payload.get("session_id"))
        )
        event = payload.get("hook_event_name")
        self.log.append(
            (event, detached, payload.get("turn_id"), payload.get("session_id"))
        )
        cfg_path = Path(env["HINDSIGHT_CONFIG"])
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        if event == "SessionStart":
            self._diag(env, "session_start")
            return (
                0,
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "SessionStart",
                            "additionalContext": "<hindsight_pages>roster</hindsight_pages>",
                        }
                    }
                ),
                "",
            )
        if event == "UserPromptSubmit":
            if cfg.get("autoInject") == "reflect":
                if env.get("FAKE_HINDSIGHT_RECALL_FAIL"):
                    self._diag(env, "reflect_failed")
                    ctx = "<hindsight_page_refresh>roster</hindsight_page_refresh>"
                else:
                    self._diag(env, "inject_reflect")
                    if env.get("FAKE_HINDSIGHT_REFLECT_FAIL_WITH_FALLBACK"):
                        # Synthesis failed but the plugin fell back to
                        # a recall injection block (product behaviour).
                        self._diag(env, "reflect_failed")
                        self._diag(env, "reflect_fallback_observations")
                    facts = env.get("FAKE_HINDSIGHT_CONTEXT")
                    if facts is None:
                        facts = "\n".join(f"- {fact}" for fact in CANNED_FACTS)
                    ctx = (
                        "<hindsight_memory>\n"
                        "(These memories were recalled from the bank for the goal, unsynthesized.)\n"
                        f"{facts}\n</hindsight_memory>"
                    )
            else:
                self._diag(env, "pages_ok")
                ctx = "<hindsight_page_refresh>roster</hindsight_page_refresh>"
            return (
                0,
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "UserPromptSubmit",
                            "additionalContext": ctx,
                        }
                    }
                ),
                "",
            )
        if event == "Stop":
            if env.get("FAKE_HINDSIGHT_SPAWN_FAIL") and detached:
                raise RuntimeError("spawn failed")
            self.apply_stop(env, payload)
            if detached:
                handle_env = dict(env)
                handle_env["_turn_id"] = payload.get("turn_id")
                handle = _FakeHandle(self, handle_env)
                self.handles.append(handle)
                return handle
            if not env.get("FAKE_HINDSIGHT_FLUSH_MODE") or env.get(
                "FAKE_HINDSIGHT_SYNC_COMPLETES"
            ):
                self.complete_ops(env)
            return (0, "{}", "")
        return (0, "{}", "")


class FakeGuard:
    def __init__(self) -> None:
        self.reserved = 0
        self.costs: list[float] = []

    def reserve(self) -> None:
        self.reserved += 1

    def record_cost(self, usd: float) -> None:
        self.costs.append(float(usd))


def make_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    top_k: int = 8,
    guard=None,
    limits_patch: dict | None = None,
    hook_runner=None,
    run_counter=None,
    run_lock=None,
    budget_tokens: int = 4096,
):
    plugin_root = write_fake_plugin(tmp_path)
    state_path = tmp_path / "state.json"
    monkeypatch.setenv("FAKE_HINDSIGHT_STATE", str(state_path))
    server = FakeServer(state_path)
    resolved, _raw = resolved_config(plugin_root, limits_patch=limits_patch)
    runner = hook_runner or FakeHookRunner()
    backend = hb.HindsightBackend(
        resolved,
        scenario_id="E1",
        workdir=tmp_path / "work",
        budget_tokens=budget_tokens,
        top_k=top_k,
        server=server,
        guard=guard,
        hook_runner=runner,
        run_token="tok12345",
        run_counter=run_counter,
        run_lock=run_lock,
        sleep_fn=lambda _s: time.sleep(0.01),
        clock=time.monotonic,
    )
    return backend, server, runner, state_path, plugin_root


def complete_segment(round_id: str = "E1-r1", fact: str = "deploy window Tuesday"):
    return {
        "round_id": round_id,
        "messages": [
            {"role": "system", "content": "system prompt SYSTEM-MARKER"},
            {"role": "user", "content": f"Please remember: {fact}"},
            {"role": "assistant", "content": "COMMENTARY-MARKER checking now."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {
                            "name": "exec_command",
                            "arguments": json.dumps({"cmd": "echo TOOLCALL-MARKER"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "TOOLRESULT-MARKER output",
            },
            {"role": "assistant", "content": f"Confirmed: {fact}"},
        ],
    }


def incomplete_segment(round_id: str = "E1-r2") -> dict:
    return {
        "round_id": round_id,
        "messages": [{"role": "user", "content": "only a user prompt, no reply yet"}],
    }


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_template_config_validates_and_inherits_run_model_base_url(tmp_path):
    plugin_root = write_fake_plugin(tmp_path)
    cfg, _raw = resolved_config(plugin_root)
    shipped = json.loads((ROOT / "configs" / "hindsight.json").read_text())
    assert shipped["plugin"]["package"] == "@vectorize-io/hindsight-coding-agents"
    assert shipped["plugin"]["version"] == "0.9.1"
    assert cfg.llm_model == "muse-ember-1.1"
    assert cfg.llm_base_url == "https://api.meta.ai/v1"
    assert cfg.embedding_dimensions == 2048
    # Hindsight ships a reranker on by default; the arm points it at the
    # operator's running reranker through the cohere-compatible API.
    assert cfg.reranker_provider == "cohere"
    assert cfg.reranker_endpoint == "http://127.0.0.1:8768/rerank"
    assert cfg.reranker_model == "Qwen/Qwen3-Reranker-0.6B"
    assert cfg.vector_extension == "pgvectorscale"
    digest = cfg.redacted_dict()
    assert digest["embedding"]["dimensions"] == 2048


@pytest.mark.parametrize(
    "patch",
    [
        lambda raw: raw.update({"bogus": 1}),
        lambda raw: raw["plugin"].update({"bogus": 1}),
        lambda raw: raw["plugin"]["entrypoints"].update({"bogus": "dist/x.js"}),
        lambda raw: raw["plugin"].update({"root": "relative/path"}),
        lambda raw: raw["plugin"].update({"node": "node"}),
        lambda raw: raw["plugin"].update({"tarball_sha256": "zz"}),
        lambda raw: raw["plugin"]["entrypoints"].update({"stop": "../outside.js"}),
        lambda raw: raw["embedding"].update({"dimensions": 1536}),
        lambda raw: raw["reranker"].update({"provider": "local"}),
        lambda raw: raw["database"].update({"vector_extension": "pgvector"}),
        lambda raw: raw["llm"].update({"model": "<run-model>"}),
    ],
    ids=[
        "unknown-top",
        "unknown-plugin",
        "unknown-entrypoint-key",
        "relative-root",
        "relative-node",
        "bad-sha",
        "entrypoint-escape",
        "dims-not-2048",
        "reranker-local",
        "vector-pgvector",
        "placeholder-model",
    ],
)
def test_config_rejections(tmp_path, patch):
    plugin_root = write_fake_plugin(tmp_path)
    with pytest.raises(SessionActionError):
        resolved_config(plugin_root, raw_patch=patch)


def test_prepare_rejects_missing_and_mismatched_pins(tmp_path, monkeypatch):
    backend, _s, _r, _state, plugin_root = make_backend(tmp_path, monkeypatch)
    (plugin_root / "dist" / "codex-stop-hook.js").unlink()
    with pytest.raises(SessionActionError, match="missing"):
        backend.prepare()

    backend2, _s2, _r2, _st2, plugin_root2 = make_backend(
        tmp_path / "second", monkeypatch
    )
    target = plugin_root2 / "plugin.json"
    target.write_text("{}\n// tampered\n", encoding="utf-8")
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend2.prepare()


def test_prepare_rejects_missing_node(tmp_path, monkeypatch):
    plugin_root = write_fake_plugin(tmp_path)
    raw_cfg, _ = resolved_config(plugin_root)
    raw = copy.deepcopy(raw_cfg.redacted_dict())
    # Rebuild a resolved config whose node path does not exist.
    backend, _s, _r, _state, _root = make_backend(tmp_path / "n", monkeypatch)
    object.__setattr__(backend.config, "node", "/nonexistent/node-binary")
    with pytest.raises(SessionActionError, match="node interpreter is missing"):
        backend.prepare()
    del raw


def test_seed_plugin_config_disables_seeding_verbatim(tmp_path, monkeypatch):
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.prepare()
    cfg = json.loads(
        (backend._seed_home / ".hindsight" / "coding-agent.json").read_text()
    )
    assert cfg["autoSeed"] is False
    assert cfg["gitIngest"] == "none"
    assert cfg["codebaseSurvey"] is False
    assert cfg["surveyRefreshCommits"] == 0
    assert cfg["autoUpdate"] is False
    assert cfg["serverMode"] == "self-hosted"
    assert cfg["dynamicBankId"] is False
    assert cfg["bankId"] == hb.hindsight_bank_id("tok12345", "E1")
    assert cfg["autoInject"] == "none"
    assert cfg["writeTools"] is True
    assert cfg["pageTriggerType"] == "manual"
    # Reflect latency accommodation is fork-only (retry5 defect 1).
    assert "reflectTimeoutMs" not in cfg
    hooks = json.loads((backend._seed_home / ".codex" / "hooks.json").read_text())
    events = sorted(hooks["hooks"])
    assert events == ["SessionStart", "Stop", "UserPromptSubmit"]


def test_no_import_conversations_anywhere_in_backend_source():
    source = (ROOT / "harness" / "hindsight_backend.py").read_text(encoding="utf-8")
    offending = [
        line.strip()
        for line in source.splitlines()
        if "--import-conversations" in line and "never used" not in line
    ]
    assert offending == []


# ---------------------------------------------------------------------------
# Ingest / barrier
# ---------------------------------------------------------------------------


def test_ingest_sequence_barrier_settles_via_proxy(tmp_path, monkeypatch):
    guard = FakeGuard()
    backend, server, runner, _state, _root = make_backend(
        tmp_path, monkeypatch, guard=guard
    )
    stats = backend.ingest_rounds(
        [
            complete_segment("E1-r1"),
            complete_segment("E1-r2", "owner is platform team"),
        ]
    )
    assert stats["captures"] == 2
    assert stats["extraction_calls"] > 0
    assert stats["extraction_cost_usd"] > 0
    assert stats["metering_complete"] is True
    assert stats["pending_operations"] == 0
    assert stats["seeding_operations_observed"] == 0
    stops = [row for row in runner.log if row[0] == "Stop"]
    assert len(stops) == 2 and all(row[1] is True for row in stops)
    prompts = [row for row in runner.log if row[0] == "UserPromptSubmit"]
    assert len(prompts) == 2 and all(row[1] is False for row in prompts)
    assert guard.reserved == 2
    assert guard.costs and sum(guard.costs) == pytest.approx(
        stats["extraction_cost_usd"]
    )


def test_native_transcript_sweep_feeds_tools_and_commentary(tmp_path, monkeypatch):
    """Native feeding: the Stop transcript is the rendered round verbatim.

    The harness no longer post-filters: user, commentary assistant,
    tool call and tool result rows reach the plugin file in source
    order (the shared renderer still does not emit system roles).
    """
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.ingest_rounds([complete_segment()])
    text = backend._transcript_path.read_text(encoding="utf-8")
    assert "Please remember: deploy window Tuesday" in text
    assert "Confirmed: deploy window Tuesday" in text
    assert "COMMENTARY-MARKER" in text
    assert "TOOLCALL-MARKER" in text
    assert "TOOLRESULT-MARKER" in text
    assert "SYSTEM-MARKER" not in text
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    payload_types = [str((row.get("payload") or {}).get("type") or "") for row in rows]
    call_idx = payload_types.index("function_call")
    output_idx = payload_types.index("function_call_output")
    assert call_idx < output_idx
    marker_rows = [
        index
        for index, row in enumerate(rows)
        if "COMMENTARY-MARKER" in json.dumps(row, ensure_ascii=False)
        or "TOOLCALL-MARKER" in json.dumps(row, ensure_ascii=False)
        or "TOOLRESULT-MARKER" in json.dumps(row, ensure_ascii=False)
    ]
    assert marker_rows == sorted(marker_rows)
    stats = backend.stats()
    # One function_call + one function_call_output response row fed.
    assert stats["tool_fed"] == 2
    assert stats["dropped_intermediate_assistant"] == 0
    assert stats["dropped_tool_messages"] == 0
    assert stats["dropped_system_messages"] >= 1


def test_incomplete_segment_is_not_captured(tmp_path, monkeypatch):
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    stats = backend.ingest_rounds([incomplete_segment()])
    assert stats["captures"] == 0
    assert stats["segments_incomplete"] == 1


def test_barrier_flushes_via_sync_stop_when_detached_never_completes(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_HINDSIGHT_FLUSH_MODE", "1")
    monkeypatch.setenv("FAKE_HINDSIGHT_SYNC_COMPLETES", "1")
    backend, _s, runner, _state, _root = make_backend(tmp_path, monkeypatch)
    stats = backend.ingest_rounds([complete_segment()])
    assert stats["captures"] == 1
    assert stats["flush_calls"] >= 1
    sync_stops = [row for row in runner.log if row[0] == "Stop" and row[1] is False]
    assert sync_stops


def test_barrier_timeout_when_ops_never_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HINDSIGHT_NEVER_COMPLETE", "1")
    backend, _s, _r, _state, _root = make_backend(
        tmp_path,
        monkeypatch,
        limits_patch={"barrier_timeout_s": 1.5, "barrier_turn_allowance_s": 1},
    )
    with pytest.raises(MemoryBackendError, match="barrier timeout"):
        backend.ingest_rounds([complete_segment()])


def test_barrier_slow_writer_reaped_in_slices(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HINDSIGHT_SLOW_WAITS", "1")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    stats = backend.ingest_rounds([complete_segment()])
    assert stats["captures"] == 1
    assert stats["metering_complete"] is True


class _EvictingHookRunner(FakeHookRunner):
    """Completes ops, then floods the bank with newer maintenance ops.

    Mimics the multi-family stall of 2026-12-10: every retain is
    completed server-side, but consolidation/graph upkeep operations
    created afterwards push the cursor retains out of the operations
    list first page (most-recent-first, default limit 20). Bordered
    rows use the real list field names (``id``/``type``).
    """

    def complete_ops(self, env: dict) -> None:
        super().complete_ops(env)
        path = self._state_path(env)
        state = _load_state(path)
        cfg_path = Path(env["HINDSIGHT_CONFIG"])
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        bank = cfg.get("bankId", "bank")
        ops = state.setdefault("ops", {})
        counter = int(state.get("maint_counter", 0))
        for index in range(25):
            counter += 1
            op_id = f"maint-{counter}"
            if op_id not in ops:
                ops[op_id] = {
                    "id": op_id,
                    "type": ("consolidation", "graph_maintenance")[index % 2],
                    "status": "completed",
                    "bank_id": bank,
                }
        state["maint_counter"] = counter
        _save_state(path, state)


class _PendingConsolidationHookRunner(FakeHookRunner):
    """Retains complete, but a consolidation per bank stays pending."""

    def complete_ops(self, env: dict) -> None:
        super().complete_ops(env)
        path = self._state_path(env)
        state = _load_state(path)
        cfg_path = Path(env["HINDSIGHT_CONFIG"])
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        bank = cfg.get("bankId", "bank")
        for op in (state.get("ops") or {}).values():
            if (
                op.get("bank_id") == bank
                and (op.get("operation_type") or op.get("type")) == "consolidation"
            ):
                op["status"] = "pending"
        _save_state(path, state)


def test_barrier_receipts_survive_first_page_eviction_two_families(
    tmp_path, monkeypatch
):
    # Regression (2026-12-10 live stall): two families share one
    # server; each bank ends with 25 newer completed maintenance ops
    # created after its cursor retain completed. The default
    # operations page (newest 20) no longer contains the cursor op
    # id at all, and the server has nothing pending — the old
    # list-membership barrier timed out forever here, the per-id
    # receipt barrier passes.
    runner = _EvictingHookRunner()
    backend, server, _r, state_path, plugin_root = make_backend(
        tmp_path, monkeypatch, hook_runner=runner
    )
    stats1 = backend.ingest_rounds([complete_segment("E1-r1")])
    assert stats1["captures"] == 1
    assert stats1["pending_operations"] == 0
    assert stats1["metering_complete"] is True

    resolved, _raw = resolved_config(plugin_root)
    backend2 = hb.HindsightBackend(
        resolved,
        scenario_id="E3",
        workdir=tmp_path / "work2",
        budget_tokens=4096,
        top_k=8,
        server=server,
        hook_runner=runner,
        run_token="tok12345",
        sleep_fn=lambda _s: time.sleep(0.01),
        clock=time.monotonic,
    )
    stats2 = backend2.ingest_rounds([complete_segment("E3-r1", "second bank fact")])
    assert stats2["captures"] == 1
    assert stats2["pending_operations"] == 0
    assert stats2["metering_complete"] is True

    for fam_backend in (backend, backend2):
        cursor_ops, _turns = fam_backend._cursor_state()
        assert cursor_ops
        first_page_ids = {
            str(op.get("operation_id") or op.get("id"))
            for op in server.operations(fam_backend.bank_id)
        }
        # Premise: completed cursor receipts are evicted from the
        # default first page by newer maintenance operations...
        assert not (set(cursor_ops) & first_page_ids)
        # ...yet each receipt is completed by id and nothing pends.
        for op_id in cursor_ops:
            row = server.operation_status(fam_backend.bank_id, op_id)
            assert row is not None and row.get("status") == "completed"
        assert server.pending_operations(fam_backend.bank_id) == []
    assert state_path.is_file()


def test_barrier_still_blocks_on_pending_consolidation(tmp_path, monkeypatch):
    # Negative control: cursor retains complete by id, but a
    # consolidation stays pending, so the barrier must not pass.
    runner = _PendingConsolidationHookRunner()
    backend, server, _r, _state, _root = make_backend(
        tmp_path,
        monkeypatch,
        hook_runner=runner,
        limits_patch={"barrier_timeout_s": 1.5, "barrier_turn_allowance_s": 1},
    )
    with pytest.raises(MemoryBackendError, match="barrier timeout"):
        backend.ingest_rounds([complete_segment()])
    cursor_ops, _turns = backend._cursor_state()
    assert cursor_ops
    for op_id in cursor_ops:
        row = server.operation_status(backend.bank_id, op_id)
        assert row is not None and row.get("status") == "completed"
    assert server.pending_operations(backend.bank_id) != []
    assert backend.stats()["pending_operations"] >= 1


def test_metered_zero_fails_loud(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HINDSIGHT_NOCOUNTERS", "1")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds([complete_segment()])


def _bump_counters(
    state_path: Path,
    *,
    llm_calls: int = 0,
    llm_cost_usd: float = 0.0,
    embedding_calls: int = 0,
    embedding_tokens: int = 0,
    llm_prompt_tokens: int = 0,
) -> None:
    state = _load_state(state_path)
    counters = state.setdefault("counters", {})
    counters["llm_calls"] = int(counters.get("llm_calls", 0)) + llm_calls
    counters["llm_cost_usd"] = float(counters.get("llm_cost_usd", 0.0)) + llm_cost_usd
    counters["embedding_calls"] = (
        int(counters.get("embedding_calls", 0)) + embedding_calls
    )
    counters["embedding_tokens"] = (
        int(counters.get("embedding_tokens", 0)) + embedding_tokens
    )
    counters["llm_prompt_tokens"] = (
        int(counters.get("llm_prompt_tokens", 0)) + llm_prompt_tokens
    )
    _save_state(state_path, state)


def test_telescope_settle_partitions_route_total_across_families(tmp_path, monkeypatch):
    # Retry2 defect 1 regression: two backends share one run_counter
    # (and one route proxy). Their settle windows overlap in wall
    # time — simulated by counter increments landing between the
    # two settles — yet the family deltas must partition the route
    # total exactly once, guard included.
    counter: dict = {"rounds": 0}
    lock = threading.Lock()
    guard1, guard2 = FakeGuard(), FakeGuard()
    backend, server, runner, state_path, plugin_root = make_backend(
        tmp_path,
        monkeypatch,
        guard=guard1,
        run_counter=counter,
        run_lock=lock,
    )
    resolved, _raw = resolved_config(plugin_root)
    backend2 = hb.HindsightBackend(
        resolved,
        scenario_id="E3",
        workdir=tmp_path / "work2",
        budget_tokens=4096,
        top_k=8,
        server=server,
        guard=guard2,
        hook_runner=runner,
        run_token="tok12345",
        run_counter=counter,
        run_lock=lock,
        sleep_fn=lambda _s: time.sleep(0.01),
        clock=time.monotonic,
    )
    _bump_counters(
        state_path,
        llm_calls=5,
        llm_cost_usd=0.005,
        embedding_calls=7,
        embedding_tokens=140,
        llm_prompt_tokens=5000,
    )
    backend._settle_proxy(stage_captures=1)
    _bump_counters(
        state_path,
        llm_calls=4,
        llm_cost_usd=0.004,
        embedding_calls=3,
        embedding_tokens=60,
        llm_prompt_tokens=4000,
    )
    backend2._settle_proxy(stage_captures=1)

    snap = server.proxy.snapshot()
    stats1, stats2 = backend.stats(), backend2.stats()
    assert snap["llm_calls"] == 9
    assert stats1["extraction_calls"] + stats2["extraction_calls"] == 9
    assert stats1["extraction_calls"] == 5 and stats2["extraction_calls"] == 4
    assert (
        stats1["embedding_calls"] + stats2["embedding_calls"]
        == (snap["embedding_calls"])
    )
    assert stats1["extraction_cost_usd"] + stats2["extraction_cost_usd"] == (
        pytest.approx(snap["llm_cost_usd"])
    )
    assert sum(guard1.costs) + sum(guard2.costs) == pytest.approx(snap["llm_cost_usd"])
    assert stats1["metering_complete"] is True
    assert stats2["metering_complete"] is True

    # Zero-delta second settler (telescope already booked the calls
    # to the sibling): no false metered-zero while the run-wide
    # settled total is positive.
    backend2._settle_proxy(stage_captures=1)
    assert backend2.stats()["metering_complete"] is True
    assert backend2.stats()["extraction_calls"] == 4


def test_telescope_metered_zero_still_loud_when_run_wide_zero(tmp_path, monkeypatch):
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend._settle_proxy(stage_captures=1)


class _NoisyProxy:
    """Route proxy whose counters/last_activity move on every read.

    Simulates sibling families keeping the shared route busy
    forever: any barrier keyed on global proxy quiet or on
    route-wide call-counter stability can never become ready.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0

    def snapshot(self) -> dict:
        self.calls += 1
        data = dict(self._inner.snapshot())
        data["llm_calls"] = int(data.get("llm_calls") or 0) + self.calls
        data["embedding_calls"] = int(data.get("embedding_calls") or 0) + self.calls
        data["last_activity_ts"] = time.time()
        return data


def test_barrier_passes_under_foreign_proxy_activity(tmp_path, monkeypatch):
    # Retry2 defect 2 regression: this bank is stable while a
    # foreign family's activity keeps the route-wide proxy moving.
    backend, server, _r, _state, _root = make_backend(
        tmp_path,
        monkeypatch,
        limits_patch={"barrier_timeout_s": 2, "barrier_turn_allowance_s": 1},
    )
    server.proxy = _NoisyProxy(server.proxy)
    stats = backend.ingest_rounds([complete_segment()])
    assert stats["captures"] == 1
    assert stats["pending_operations"] == 0
    assert stats["metering_complete"] is True
    assert server.proxy.calls >= 1  # settle snapshot was taken


def test_barrier_no_flush_on_pending_only_change(tmp_path, monkeypatch):
    # P1: cursor receipts complete (missing empty) but a
    # consolidation stays pending. A pending-set change alone must
    # not spawn a synchronous Stop flush; the barrier still times
    # out on the pending consolidation.
    runner = _PendingConsolidationHookRunner()
    backend, _s, _r, _state, _root = make_backend(
        tmp_path,
        monkeypatch,
        hook_runner=runner,
        limits_patch={"barrier_timeout_s": 1.5, "barrier_turn_allowance_s": 1},
    )
    with pytest.raises(MemoryBackendError, match="barrier timeout"):
        backend.ingest_rounds([complete_segment()])
    assert backend.stats()["flush_calls"] == 0
    sync_stops = [row for row in runner.log if row[0] == "Stop" and row[1] is False]
    assert sync_stops == []
    assert backend.stats()["pending_operations"] >= 1


def test_spawn_failure_counts_capture_missing_and_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HINDSIGHT_SPAWN_FAIL", "1")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    with pytest.raises(MemoryBackendError, match="no captures"):
        backend.ingest_rounds([complete_segment()])
    assert backend.stats()["capture_missing"] == 1


def test_stats_delta_sums_to_cumulative(tmp_path, monkeypatch):
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    before = backend.stats()
    backend.ingest_rounds([complete_segment("E1-r1")])
    mid = backend.stats()
    backend.ingest_rounds([complete_segment("E1-r2", "second fact")])
    after = backend.stats()
    delta1 = backend.stats_delta(before)
    # stats_delta is cumulative-vs-before by construction (ReMe shape):
    assert delta1["captures"] == after["captures"]
    assert mid["captures"] == 1 and after["captures"] == 2
    assert delta1["extraction_cost_usd"] == pytest.approx(
        after["extraction_cost_usd"] - before["extraction_cost_usd"]
    )


# ---------------------------------------------------------------------------
# Probe fork
# ---------------------------------------------------------------------------


def test_probe_fork_delivers_reflect_answer_whole(tmp_path, monkeypatch):
    # The reflect synthesis is the plugin's answer: it reaches the agent
    # whole, with no harness top_k cut (top_k=3 here must not bind).
    facts = "\n".join(f"- FACT-{i} detail (sources: 1)" for i in range(10))
    monkeypatch.setenv("FAKE_HINDSIGHT_CONTEXT", facts)
    backend, _s, runner, _state, _root = make_backend(tmp_path, monkeypatch, top_k=3)
    ctx = backend.recall("what is the deploy window?", probe_id="E1-P1")
    assert ctx.item_count == 1
    assert "FACT-0" in ctx.text and "FACT-9" in ctx.text
    assert ctx.diagnostics["reflect_delivered_whole"] is True
    assert ctx.diagnostics["reflect_clipped_to_budget"] is False
    assert ctx.diagnostics["context_limit"] is None
    assert ctx.diagnostics["probe_read_path"] == "plugin_hook_fork_recall_only"
    fork_stops = [
        row for row in runner.log if row[0] == "Stop" and "fork" in str(row[3] or "")
    ]
    assert fork_stops == []


def test_probe_fork_config_is_product_default_reflect(tmp_path, monkeypatch):
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.recall("anything", probe_id="E1-P1")
    cfg = json.loads(
        (backend._fork_home / ".hindsight" / "coding-agent.json").read_text()
    )
    # Pinned plugin (0.9.1) product defaults on the probe fork: the
    # reflect synthesis injection and writeTools on. The fork still
    # never spawns Stop and never manages the bank config; seeding
    # stays disabled verbatim.
    assert cfg["writeTools"] is True
    assert cfg["manageBankConfig"] is False
    assert cfg["autoInject"] == "reflect"
    assert cfg["autoSeed"] is False
    assert cfg["gitIngest"] == "none"
    assert cfg["codebaseSurvey"] is False
    assert cfg["autoUpdate"] is False
    # recallOptions stay at the plugin defaults: no harness override.
    assert "recallOptions" not in cfg
    # Retry5 defect 1: pinned product default is 15s; the fork
    # carries the declared latency accommodation.
    assert cfg["reflectTimeoutMs"] == 240000


def test_chunker_preserves_reflect_prose_and_strips_fallback_lead():
    # Reflect synthesis is multi-paragraph prose without "- " lines;
    # the plugin's unavailable-synthesis fallback lead must be
    # stripped while all prose content survives chunking.
    prose = (
        "The deploy window is Tuesday because the platform team "
        "froze changes for the release train.\n\n"
        "The owner is the platform team, and the budget ceiling "
        "is 4180 dollars for the quarter."
    )
    ctx = (
        "<hindsight_memory>\n"
        "(Hindsight's synthesis was unavailable; showing recalled "
        "memories instead.)\n"
        f"{prose}\n</hindsight_memory>"
    )
    inner = hb._extract_hindsight_memory(ctx)
    chunks = hb._chunk_hindsight_recall(inner)
    joined = " ".join(chunks)
    assert "synthesis was unavailable" not in joined
    assert "deploy window is Tuesday" in joined
    assert "budget ceiling is 4180 dollars" in joined
    assert all(chunk for chunk in chunks)


def test_probe_fork_reflect_prose_survives_packing(tmp_path, monkeypatch):
    prose = (
        "The deploy window is Tuesday because the platform team "
        "froze changes for the release train.\n\n"
        "The owner is the platform team, and the budget ceiling "
        "is 4180 dollars for the quarter.\n\n"
        "The staging freeze starts Monday morning."
    )
    monkeypatch.setenv("FAKE_HINDSIGHT_CONTEXT", prose)
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch, top_k=8)
    ctx = backend.recall("deploy window and budget?", probe_id="E1-P4")
    assert ctx.item_count >= 1
    assert "deploy window is Tuesday" in ctx.text
    assert "budget ceiling is 4180 dollars" in ctx.text
    assert "staging freeze starts Monday" in ctx.text


def test_probe_fork_empty_context_is_empty_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HINDSIGHT_CONTEXT", "")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    ctx = backend.recall("unknown thing", probe_id="E1-P2")
    assert ctx.text == ""
    assert ctx.item_count == 0


def test_probe_fork_recall_failed_diag_is_loud(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HINDSIGHT_RECALL_FAIL", "1")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    with pytest.raises(MemoryBackendError, match="fork recall failed"):
        backend.recall("anything", probe_id="E1-P3")


def test_probe_fork_reflect_failed_fallback_delivers_and_flags(tmp_path, monkeypatch):
    # Synthesis unavailable but the plugin's recall fallback block
    # arrived: deliver it (lead stripped by the chunker) and flag
    # reflect_failed in diagnostics instead of failing the probe.
    monkeypatch.setenv("FAKE_HINDSIGHT_REFLECT_FAIL_WITH_FALLBACK", "1")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    ctx = backend.recall("anything", probe_id="E1-P3f")
    assert ctx.diagnostics["reflect_failed"] is True
    assert "reflect_fallback_observations" in ctx.diagnostics["fork_diag_events"]
    assert "FACT-ONE" in ctx.text


def test_probe_fork_reflect_answer_clipped_only_at_shared_budget(tmp_path, monkeypatch):
    facts = "\n".join(f"- FACT-{i} " + "detail " * 40 for i in range(40))
    monkeypatch.setenv("FAKE_HINDSIGHT_CONTEXT", facts)
    backend, _s, _r, _state, _root = make_backend(
        tmp_path, monkeypatch, budget_tokens=200
    )
    ctx = backend.recall("deploy window?", probe_id="E1-P5")
    assert ctx.item_count == 1
    assert ctx.diagnostics["reflect_clipped_to_budget"] is True
    assert "FACT-0" in ctx.text and "FACT-39" not in ctx.text
    assert hb.token_count(ctx.text) <= 200


def test_probe_fork_fallback_items_have_no_top_k_cap(tmp_path, monkeypatch):
    facts = "\n".join(f"- FALLBACK-{i} detail" for i in range(10))
    monkeypatch.setenv("FAKE_HINDSIGHT_CONTEXT", facts)
    monkeypatch.setenv("FAKE_HINDSIGHT_REFLECT_FAIL_WITH_FALLBACK", "1")
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch, top_k=3)
    ctx = backend.recall("anything", probe_id="E1-P6")
    assert ctx.diagnostics["reflect_failed"] is True
    assert ctx.item_count == 10
    assert "FALLBACK-0" in ctx.text and "FALLBACK-9" in ctx.text


@pytest.mark.parametrize(
    "reranker",
    [
        {"provider": "cohere", "model": "m"},
        {"provider": "cohere", "endpoint": "ftp://x/rerank", "model": "m"},
        {"provider": "cohere", "endpoint": "http://127.0.0.1:8768/rerank"},
        {"provider": "rrf", "endpoint": "http://127.0.0.1:8768/rerank"},
        {"provider": "local"},
    ],
)
def test_reranker_config_rejections(tmp_path, reranker):
    plugin_root = write_fake_plugin(tmp_path)

    def patch(raw):
        raw["reranker"] = reranker

    with pytest.raises(SessionActionError):
        resolved_config(plugin_root, raw_patch=patch)


def test_probe_fork_does_not_mutate_bank_ops(tmp_path, monkeypatch):
    backend, server, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.ingest_rounds([complete_segment()])
    banks_before = server.operations(backend.bank_id)
    backend.recall("deploy window?", probe_id="E1-P1")
    banks_after = server.operations(backend.bank_id)
    assert len(banks_after) == len(banks_before)


def test_fork_hook_timeout_300s_seed_timeouts_unchanged(tmp_path, monkeypatch):
    # Retry5 defect 1: only the probe-fork UserPromptSubmit call
    # gets the 300s subprocess timeout; seed UserPromptSubmit and
    # fork SessionStart keep limits.hook_timeout_s (30s in tests).
    backend, _s, runner, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.ingest_rounds([complete_segment()])
    backend.recall("deploy window?", probe_id="E1-P1")
    seed_ups = [
        t
        for ev, t, sess in runner.timeouts
        if ev == "UserPromptSubmit" and "seed" in str(sess)
    ]
    fork_ups = [
        t
        for ev, t, sess in runner.timeouts
        if ev == "UserPromptSubmit" and "fork" in str(sess)
    ]
    fork_ss = [
        t
        for ev, t, sess in runner.timeouts
        if ev == "SessionStart" and "fork" in str(sess)
    ]
    assert seed_ups and all(t == 30 for t in seed_ups)
    assert fork_ups == [300.0]
    assert fork_ss and all(t == 30 for t in fork_ss)


def test_reflect_timeout_accommodation_declared_in_deviation_texts():
    deviation = hb.HINDSIGHT_RENDER_DEVIATION
    assert "reflectTimeoutMs=15s" in deviation
    assert "reflectTimeoutMs=240000" in deviation
    assert "300s" in deviation
    assert "retry5" in deviation
    assert "reflectTimeoutMs=240000" in hb.HINDSIGHT_INGEST_FORMAT


def test_post_probe_settle_books_reflect_window(tmp_path, monkeypatch):
    # Retry5 defect 3: reflect LLM calls land after the ingest
    # settle; the post-probe settle must book them (telescope)
    # so settled == ledger snapshot and metering_complete holds.
    backend, server, _r, state_path, _root = make_backend(tmp_path, monkeypatch)
    after_ingest = backend.ingest_rounds([complete_segment()])
    seeded_calls = after_ingest["extraction_calls"]
    assert seeded_calls > 0
    # Simulate reflect-window ledger rows arriving after settle.
    _bump_counters(
        state_path,
        llm_calls=2,
        llm_cost_usd=0.002,
        llm_prompt_tokens=2000,
        embedding_calls=1,
        embedding_tokens=20,
    )
    backend.recall("deploy window?", probe_id="E1-P1")
    after_probe = backend.stats()
    assert after_probe["extraction_calls"] == seeded_calls + 2
    assert after_probe["extraction_cost_usd"] == pytest.approx(
        after_ingest["extraction_cost_usd"] + 0.002
    )
    assert after_probe["metering_complete"] is True
    snap = server.proxy.snapshot()
    assert backend._run_counter["hindsight_settled_llm_calls"] == snap["llm_calls"]
    # A late tail booked by an explicit arm-end settle.
    _bump_counters(state_path, llm_calls=1, llm_cost_usd=0.001)
    backend.settle_after_probes()
    assert backend.stats()["extraction_calls"] == seeded_calls + 3
    assert backend.stats()["metering_complete"] is True


def test_fork_home_creation_failure_recorded_in_diagnostics(tmp_path, monkeypatch):
    # Retry5 defect 2: fork creation errors must land in stats
    # diagnostics with the exception text, not escape uncaught.
    backend, _s, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.prepare()
    orig_write_home = backend._write_home

    def failing_write_home(home, *, fork):
        if fork:
            raise OSError("disk full (simulated)")
        return orig_write_home(home, fork=fork)

    backend._write_home = failing_write_home  # type: ignore[method-assign]
    before = backend.stats()
    with pytest.raises(MemoryBackendError, match="fork home creation failed"):
        backend.recall("anything", probe_id="E1-P9")
    stats = backend.stats()
    assert any("disk full (simulated)" in e for e in stats["fork_errors"])
    assert stats["diagnostics"]["fork_errors"] == stats["fork_errors"]
    delta = backend.stats_delta(before)
    assert any("disk full (simulated)" in e for e in delta["fork_errors"])


def test_barrier_phantom_pending_listing_ignored_by_id(tmp_path, monkeypatch):
    # Retry5 defect 2 regression shape: the pending *listing*
    # keeps reporting an operation pending while the per-id
    # lookup reports it completed — the barrier must trust the
    # per-id receipt, exactly as for cursor ops.
    backend, server, _r, state_path, _root = make_backend(tmp_path, monkeypatch)

    def phantom_pending(bank_id):
        ops = (_load_state(state_path).get("ops") or {}).values()
        for op in ops:
            if op.get("bank_id") == bank_id:
                return [
                    {
                        "operation_id": op["operation_id"],
                        "operation_type": "consolidation",
                        "status": "pending",
                        "bank_id": bank_id,
                    }
                ]
        return []

    server.pending_operations = phantom_pending  # type: ignore[method-assign]
    stats = backend.ingest_rounds([complete_segment()])
    assert stats["captures"] == 1
    assert stats["pending_operations"] == 0
    assert stats["metering_complete"] is True


def test_harness_makes_no_direct_memory_api_calls():
    source = (ROOT / "harness" / "hindsight_backend.py").read_text(encoding="utf-8")
    assert "/memories/recall" not in source
    assert "/memories" not in source
    assert "bankUrl" not in source
    server_source = (ROOT / "harness" / "hindsight_server.py").read_text(
        encoding="utf-8"
    )
    assert "/memories/recall" not in server_source
    assert '"/memories"' not in server_source


def test_fake_server_saw_only_observational_calls(tmp_path, monkeypatch):
    backend, server, _r, _state, _root = make_backend(tmp_path, monkeypatch)
    backend.ingest_rounds([complete_segment()])
    backend.recall("deploy window?", probe_id="E1-P1")
    assert set(server.calls) <= {
        "health",
        "operations",
        "operation_status",
        "pending_operations",
    }


# ---------------------------------------------------------------------------
# Server unit (fake docker)
# ---------------------------------------------------------------------------


def test_server_env_and_naming_with_fake_docker(tmp_path, monkeypatch):
    plugin_root = write_fake_plugin(tmp_path)
    resolved, _raw = resolved_config(plugin_root)
    monkeypatch.setenv("MODEL_API_KEY", "llm-test-key")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "emb-test-key")
    captured: dict[str, list[str]] = {"argv": [], "env_files": {}}

    def fake_docker(argv):
        captured["argv"].append(" ".join(argv))
        for item in argv:
            if str(item).endswith(".env") and Path(str(item)).is_file():
                captured["env_files"][Path(str(item)).name] = Path(str(item)).read_text(
                    encoding="utf-8"
                )
        return 0, "", ""

    server = HindsightServer(
        resolved,
        workdir=tmp_path / "srv",
        run_token="tok12345",
        docker_runner=fake_docker,
        sleep_fn=lambda _s: None,
    )
    server._wait_pg_ready = lambda: None  # type: ignore[method-assign]
    server._wait_healthy = lambda: None  # type: ignore[method-assign]
    server._verify_preflight = lambda: None  # type: ignore[method-assign]
    server.start()
    assert server.bank_id("E1") == "memroi-hs-tok12345-E1"
    assert server.bank_id("E2") != server.bank_id("E1")
    assert server.start_family("E1") == "memroi-hs-tok12345-E1"
    joined = "\n".join("".join(lines) for lines in captured["env_files"].values())
    for needle in (
        "HINDSIGHT_API_LLM_PROVIDER=openai",
        "HINDSIGHT_API_EMBEDDINGS_PROVIDER=openai",
        "HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL=",
        "HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS=2048",
        "HINDSIGHT_API_EMBEDDINGS_MAX_INPUT_TOKENS=32768",
        "HINDSIGHT_API_RERANKER_PROVIDER=cohere",
        "HINDSIGHT_API_RERANKER_COHERE_BASE_URL=http://",
        "HINDSIGHT_API_RERANKER_COHERE_MODEL=Qwen/Qwen3-Reranker-0.6B",
        "HINDSIGHT_API_SKIP_LLM_VERIFICATION=true",
        "HINDSIGHT_API_VECTOR_EXTENSION=pgvectorscale",
        "HINDSIGHT_ENABLE_CP=false",
        "HINDSIGHT_API_DATABASE_URL=postgresql://hindsight:",
    ):
        assert needle in joined, needle
    assert "api.openai.com" not in joined
    assert "llm-test-key" not in joined and "emb-test-key" not in joined
    server.close()
    assert server.closed is True
    assert not list((tmp_path / "srv").glob("*.env"))
