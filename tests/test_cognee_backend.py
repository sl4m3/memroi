"""Offline tests for the cognee backend (plan phase 5).

The hook side is an in-process fake repeating the frozen phase-0
plugin semantics: UserPromptSubmit lookup/store, detached
PostToolUse writing a trace diag line (``trace_stored`` by default,
or buffered/low-signal under ``FAKE_COGNEE_TOOL_MODE``) and detached
Stop writing the session cache (entries appear when the detached
handle completes), the manual sync submitting an improve run
(created at submit, outcome flips to succeeded shortly after), and
the fork lookup returning a canned only-context block with
``[dataset <name>]`` marks. The server is a fake exposing only
observational status/pipeline-runs/health plus a proxy stub.
No network, no docker, no GPU.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import cognee_backend as cb  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402

CANNED_COGNEE_MEMORY = """● cognee: {dataset} · local
Cognee memory: 2 memory hits · 2/3 turns had hits this session · saved last turn 0 prompt / 0 trace / 0 answer

Crediting Cognee memory: Cognee found 2 for this prompt, each tagged below with the dataset it came from, as [dataset <name>]. If your answer uses information from a tagged item, end the answer with these two lines, copying the two braille rows exactly.

Relevant context from this session's memory:

=== Cognee memory ===
[cognee-memory]
[dataset {dataset}]
FACT-ONE alpha detail

[dataset {dataset}]
FACT-TWO beta detail
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fake_plugin(tmp_path: Path) -> Path:
    root = tmp_path / "plugin"
    (root / "scripts").mkdir(parents=True)
    (root / ".codex-plugin").mkdir(parents=True)
    for rel in (
        "scripts/session-start.py",
        "scripts/session-context-lookup.py",
        "scripts/store-user-prompt.py",
        "scripts/store-to-session.py",
        "scripts/send-unit.py",
        "scripts/credits-refresh.py",
        "scripts/sync-session-to-graph.py",
        "scripts/hook_runner.py",
    ):
        (root / rel).write_text("# fake entrypoint\n", encoding="utf-8")
    (root / ".codex-plugin" / "plugin.json").write_text("{}\n", encoding="utf-8")
    (root / "hooks.json").write_text(
        '{"hooks": {"SessionStart": "${PLUGIN_ROOT}"}}\n', encoding="utf-8"
    )
    (root / "cognee-codex-plugin.tar.gz").write_bytes(b"fake")
    return root


def resolved_config(
    plugin_root: Path, *, limits_patch: dict | None = None, raw_patch=None
):
    raw = json.loads((ROOT / "configs" / "cognee.json").read_text(encoding="utf-8"))
    raw["plugin"]["root"] = str(plugin_root)
    for key, rel in raw["plugin"]["entrypoints"].items():
        raw["plugin"]["entrypoint_sha256"][key] = _sha(plugin_root / rel)
    raw["plugin"]["tarball_sha256"] = _sha(plugin_root / "cognee-codex-plugin.tar.gz")
    raw["plugin"]["plugin_json_sha256"] = _sha(
        plugin_root / ".codex-plugin" / "plugin.json"
    )
    raw["plugin"]["hooks_json_sha256"] = _sha(plugin_root / "hooks.json")
    raw["plugin"]["runtime"] = sys.executable
    raw["limits"].update(
        {
            "hook_timeout_s": 30,
            "capture_timeout_s": 10,
            "async_timeout_s": 60,
            "barrier_timeout_s": 30,
            "barrier_turn_allowance_s": 10,
            "poll_interval_s": 0.01,
            "settle_s": 0.05,
            "startup_timeout_s": 30,
        }
    )
    if limits_patch:
        raw["limits"].update(limits_patch)
    if raw_patch is not None:
        raw_patch(raw)
    return cb.validate_cognee_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    ), raw


# -- fake server / proxy -------------------------------------------------------


def _load_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state), encoding="utf-8")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
            # Foreign churn: activity clock moves on every snapshot.
            "last_activity_ts": time.time(),
        }


class FakeServer:
    def __init__(self, state_path: Path, *, run_token: str = "tok12345") -> None:
        self.base_url = "http://127.0.0.1:18000"
        self.proxy = FakeProxy(state_path)
        self.proxy_baseline0 = self.proxy.snapshot()
        self._state_path = state_path
        self.run_token = run_token
        self.auth_password = "fake-server-password"
        self.calls: list[str] = []
        self.families: list[str] = []
        self.closed = False

    def dataset_name(self, scenario_id: str) -> str:
        return cb.cognee_dataset_name(self.run_token, scenario_id)

    def start_family(self, scenario_id: str) -> str:
        self.families.append(str(scenario_id))
        return self.dataset_name(scenario_id)

    def health(self) -> bool:
        self.calls.append("health")
        return True

    def _dataset_state(self, name: str) -> dict:
        state = _load_state(self._state_path)
        return (state.get("datasets") or {}).get(name) or {}

    def dataset_status(self, dataset_name: str) -> str:
        self.calls.append("dataset_status")
        ds = self._dataset_state(dataset_name)
        if ds.get("status_lag"):
            state = _load_state(self._state_path)
            entry = (state.get("datasets") or {}).get(dataset_name) or {}
            entry["status_lag"] = int(entry.get("status_lag") or 0) - 1
            _save_state(self._state_path, state)
            return ""
        runs = ds.get("improve_runs") or []
        if not runs:
            # Stale COMPLETED once entries exist but no improve ran yet
            # (the measured phase-0 race window); absent before entries.
            return "DATASET_PROCESSING_COMPLETED" if ds.get("entries") else ""
        latest = runs[-1]
        outcome = _effective_outcome(latest)
        return (
            "DATASET_PROCESSING_COMPLETED"
            if outcome == "succeeded"
            else "DATASET_PROCESSING_STARTED"
        )

    def pipeline_runs(self, dataset_name: str) -> list[dict]:
        self.calls.append("pipeline_runs")
        ds = self._dataset_state(dataset_name)
        rows = []
        for run in ds.get("improve_runs") or []:
            row = dict(run)
            row["outcome"] = _effective_outcome(run)
            rows.append(row)
        return rows

    def model_downloads_observed(self) -> int:
        return 0

    def close(self) -> None:
        self.closed = True


def _effective_outcome(run: dict) -> str:
    if run.get("outcome") == "succeeded":
        return "succeeded"
    try:
        created = datetime.fromisoformat(
            str(run.get("created_at") or "").replace("Z", "+00:00")
        )
    except ValueError:
        return str(run.get("outcome") or "")
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if time.time() - created.timestamp() >= float(run.get("succeed_after_s", 0.03)):
        return "succeeded"
    return str(run.get("outcome") or "")


# -- fake hook runner ------------------------------------------------------------


class _FakeHandle:
    def __init__(self, runner: "FakeHookRunner", env: dict, payload: dict) -> None:
        self._runner = runner
        self._env = env
        self._payload = payload
        self.completed = False
        self._waits = 0

    def poll(self):
        return 0 if self.completed else None

    def wait(self, timeout=None):
        self._waits += 1
        if self._env.get("FAKE_COGNEE_SLOW_WRITER") and self._waits == 1:
            raise TimeoutError("still running")
        self._runner.complete_detached(self._env, self._payload)
        self.completed = True
        return 0


class FakeHookRunner:
    """In-process plugin stand-in (see module docstring)."""

    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.envs: list[dict] = []
        self.handles: list[_FakeHandle] = []
        self.calls: list[dict] = []
        self._fork_recall_seen: dict[str, int] = {}

    # state helpers ---------------------------------------------------------

    def _state_path(self, env: dict) -> Path:
        return Path(env["FAKE_COGNEE_STATE"])

    def _dataset(self, state: dict, env: dict) -> dict:
        datasets = state.setdefault("datasets", {})
        return datasets.setdefault(
            env.get("COGNEE_PLUGIN_DATASET", "ds"),
            {"entries": 0, "improve_runs": [], "syncs": 0},
        )

    def complete_stop(self, env: dict, payload: dict) -> None:
        path = self._state_path(env)
        state = _load_state(path)
        ds = self._dataset(state, env)
        ds["entries"] += 1
        counters = state.setdefault("counters", {})
        counters["embedding_calls"] = int(counters.get("embedding_calls", 0)) + 1
        counters["embedding_tokens"] = int(counters.get("embedding_tokens", 0)) + 20
        self.log.append(("stop-complete", str(payload.get("turn_id") or "")))
        _save_state(path, state)

    def complete_tool(self, env: dict, payload: dict) -> None:
        """Emulate _store_tool_call completion: one hook.log diag line."""

        tool_name = str(payload.get("tool_name") or "")
        self.log.append(("tool-complete", tool_name, str(payload.get("turn_id") or "")))
        mode = env.get("FAKE_COGNEE_TOOL_MODE") or "stored"
        if mode == "buffered":
            row = {
                "event": "store_buffered_warming",
                "detail": {"hook": "tool", "tool": tool_name},
            }
        elif mode == "low_signal":
            row = {
                "event": "trace_skipped_low_signal",
                "detail": {"tool": tool_name, "first_token": "ls"},
            }
        else:
            row = {
                "event": "trace_stored",
                "detail": {"tool": tool_name, "status": "success", "trace_id": "fake"},
            }
        home = Path(env.get("HOME") or ".")
        log_path = home / ".cognee-plugin" / "codex" / "hook.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def complete_detached(self, env: dict, payload: dict) -> None:
        if payload.get("hook_event_name") == "PostToolUse":
            self.complete_tool(env, payload)
        else:
            self.complete_stop(env, payload)

    def apply_sync(self, env: dict) -> tuple[bool, str]:
        path = self._state_path(env)
        state = _load_state(path)
        ds = self._dataset(state, env)
        ds["syncs"] += 1
        mode = env.get("FAKE_COGNEE_SYNC_MODE") or "ok"
        sync_no = ds["syncs"]
        self.log.append(("sync", env.get("COGNEE_PLUGIN_DATASET", ""), sync_no))
        if (
            mode == "hook_fail_always"
            or (mode == "hook_fail_twice" and sync_no <= 2)
            or (mode == "hook_fail_once" and sync_no == 1)
        ):
            _save_state(path, state)
            return False, "__hook_failed__"
        if mode == "drain_error_twice" and sync_no <= 2:
            # Sync hook exits 0 with wrote=False and no reason token,
            # but its warmup drain errored (diag line) — the backend
            # must classify this as the retryable drain failure.
            home = Path(env.get("HOME") or ".")
            log_path = home / ".cognee-plugin" / "codex" / "hook.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "event": "warmup_drain_error",
                            "detail": {"error": "timed out", "drained": 0},
                        }
                    )
                    + "\n"
                )
            _save_state(path, state)
            return False, ""
        if mode == "fail_always" or (mode == "fail_once" and sync_no == 1):
            _save_state(path, state)
            return False, "failed"
        if mode == "busy_once" and sync_no == 1:
            _save_state(path, state)
            return False, "busy"
        if env.get("FAKE_COGNEE_STATUS_LAG"):
            ds["status_lag"] = 1
        if not env.get("FAKE_COGNEE_NO_RECEIPT"):
            ds["improve_runs"].append(
                {
                    "operation_name": "improve",
                    "outcome": None,
                    "created_at": _now_iso(),
                    "succeed_after_s": float(
                        env.get("FAKE_COGNEE_SLOW_RECEIPT") or 0.03
                    ),
                    "dataset_name": env.get("COGNEE_PLUGIN_DATASET", ""),
                }
            )
            if not env.get("FAKE_COGNEE_NO_EXTRACTION"):
                counters = state.setdefault("counters", {})
                counters["llm_calls"] = int(counters.get("llm_calls", 0)) + 2
                counters["llm_prompt_tokens"] = (
                    int(counters.get("llm_prompt_tokens", 0)) + 2000
                )
                counters["llm_completion_tokens"] = (
                    int(counters.get("llm_completion_tokens", 0)) + 1000
                )
                counters["llm_cost_usd"] = (
                    float(counters.get("llm_cost_usd", 0.0)) + 0.002
                )
        _save_state(path, state)
        return True, ""

    # runner interface ---------------------------------------------------------

    def __call__(self, argv, payload_text, *, timeout, cwd, env, detached=False):
        del timeout, cwd
        env = dict(env)
        self.envs.append(env)
        payload = json.loads(payload_text or "{}")
        script = Path(argv[2]).name if len(argv) > 2 else ""
        session_key = str(env.get("COGNEE_SESSION_KEY") or "")
        self.log.append(("hook", script, session_key, tuple(argv[3:])))
        self.calls.append(
            {
                "script": script,
                "args": tuple(argv[3:]),
                "payload": dict(payload),
                "session_key": session_key,
                "detached": bool(detached),
            }
        )
        if detached:
            handle = _FakeHandle(self, env, payload)
            self.handles.append(handle)
            return handle
        if script == "session-start.py":
            return 0, json.dumps({"hookSpecificOutput": {"additionalContext": ""}}), ""
        if script == "store-user-prompt.py":
            return 0, json.dumps({"hookSpecificOutput": {"additionalContext": ""}}), ""
        if script in ("send-unit.py", "credits-refresh.py"):
            return 0, "", ""
        if script == "store-to-session.py":
            # Synchronous flush-style Stop/PostToolUse (not used by the
            # backend; the detached path above is the ingest path).
            self.complete_detached(env, payload)
            return 0, "", ""
        if script == "sync-session-to-graph.py":
            wrote, reason = self.apply_sync(env)
            if reason == "__hook_failed__":
                # Hook subprocess itself failed (e.g. timeout under
                # server saturation): the backend sees ok=False and
                # classifies sync_reason='hook_failed'.
                return 1, "", "cognee-sync: hook subprocess failed (fake)\n"
            ds_name = env.get("COGNEE_PLUGIN_DATASET", "")
            session_id = session_key
            err = (
                f"cognee-sync: dataset={ds_name} session=codex_{session_id} "
                f"via=http_improve wrote={wrote}"
                + (f" reason={reason}" if reason else "")
                + "\n"
            )
            return 0, "", err
        if script == "session-context-lookup.py":
            home = Path(env.get("HOME") or ".")
            log_path = home / ".cognee-plugin" / "codex" / "hook.log"
            is_fork = "-fork" in session_key
            if is_fork:
                seen = self._fork_recall_seen.get(session_key, 0) + 1
                self._fork_recall_seen[session_key] = seen
            else:
                seen = 0
            error_times = int(env.get("FAKE_COGNEE_RECALL_ERROR_TIMES") or 0)
            if is_fork and (env.get("FAKE_COGNEE_RECALL_ERROR") or seen <= error_times):
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"event": "recall_error"}) + "\n")
                return (
                    0,
                    json.dumps({"hookSpecificOutput": {"additionalContext": ""}}),
                    "",
                )
            if is_fork:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"event": "context_lookup_hit"}) + "\n")
                ctx = (
                    env["FAKE_COGNEE_FORK_CTX"]
                    if "FAKE_COGNEE_FORK_CTX" in env
                    else CANNED_COGNEE_MEMORY.format(
                        dataset=env.get("COGNEE_PLUGIN_DATASET", "")
                    )
                )
                return (
                    0,
                    json.dumps({"hookSpecificOutput": {"additionalContext": ctx}}),
                    "",
                )
            return 0, json.dumps({"hookSpecificOutput": {"additionalContext": ""}}), ""
        return 0, "", ""


@pytest.fixture()
def plugin_root(tmp_path):
    return write_fake_plugin(tmp_path)


def make_backend(
    tmp_path: Path,
    plugin_root: Path,
    *,
    scenario_id: str = "E2",
    runner: FakeHookRunner | None = None,
    run_counter: dict | None = None,
    run_lock: threading.Lock | None = None,
    limits_patch: dict | None = None,
    state_path: Path | None = None,
    top_k: int = 8,
    budget_tokens: int = 4096,
):
    resolved, _raw = resolved_config(plugin_root, limits_patch=limits_patch)
    state_path = state_path or (tmp_path / "fake-state.json")
    if not state_path.exists():
        _save_state(state_path, {"counters": {}, "datasets": {}})
    server = FakeServer(state_path)
    backend = cb.CogneeBackend(
        resolved,
        scenario_id=scenario_id,
        workdir=tmp_path / "work",
        budget_tokens=budget_tokens,
        top_k=top_k,
        server=server,
        hook_runner=runner or FakeHookRunner(),
        run_token="tok12345",
        run_counter=run_counter,
        run_lock=run_lock,
    )
    return backend, server, state_path


def _segments(*pairs):
    return [
        {
            "round_id": f"E2-r{i + 1}",
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }
        for i, (user, assistant) in enumerate(pairs)
    ]


@pytest.fixture(autouse=True)
def _fake_env(monkeypatch, tmp_path):
    state = tmp_path / "fake-state.json"
    monkeypatch.setenv("FAKE_COGNEE_STATE", str(state))


# -- config validation ------------------------------------------------------------


def test_config_valid_template_resolves(plugin_root):
    resolved, _raw = resolved_config(plugin_root)
    assert resolved.image_ref.startswith("cognee/cognee:1.6.10@sha256:")
    assert resolved.embedding_dimensions == 2048
    assert resolved.reranker_mode == "none_on_pin"
    assert resolved.cognify_mode == "C"
    assert resolved.recall_only_context is True
    assert resolved.plugin_commit == "3c7614cf4de0048728e1a4a47ba1bfb212de3b59"


def test_config_unknown_key_rejected(plugin_root):
    def patch(raw):
        raw["bogus"] = 1

    with pytest.raises(SessionActionError, match="unknown keys"):
        resolved_config(plugin_root, raw_patch=patch)


def test_config_placeholder_rejected(plugin_root):
    def patch(raw):
        raw["image"]["tag"] = "<tag>"

    with pytest.raises(SessionActionError, match="placeholder"):
        resolved_config(plugin_root, raw_patch=patch)


def test_config_bad_sha_rejected(plugin_root):
    def patch(raw):
        raw["plugin"]["tarball_sha256"] = "zz"

    with pytest.raises(SessionActionError, match="sha256"):
        resolved_config(plugin_root, raw_patch=patch)


def test_config_relative_root_rejected(plugin_root):
    def patch(raw):
        raw["plugin"]["root"] = "relative/path"

    with pytest.raises(SessionActionError, match="absolute path"):
        resolved_config(plugin_root, raw_patch=patch)


def test_config_wrong_dims_rejected(plugin_root):
    def patch(raw):
        raw["embedding"]["dimensions"] = 1024

    with pytest.raises(SessionActionError, match="2048"):
        resolved_config(plugin_root, raw_patch=patch)


def test_config_reranker_model_mode_rejected(plugin_root):
    def patch(raw):
        raw["reranker"]["mode"] = "local_cross_encoder"

    with pytest.raises(SessionActionError, match="none_on_pin"):
        resolved_config(plugin_root, raw_patch=patch)


def test_config_only_context_false_rejected(plugin_root):
    def patch(raw):
        raw["recall"]["only_context"] = False

    with pytest.raises(SessionActionError, match="only_context"):
        resolved_config(plugin_root, raw_patch=patch)


# -- pins --------------------------------------------------------------------------


def test_prepare_rejects_missing_entrypoint(tmp_path, plugin_root):
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    (plugin_root / "scripts" / "store-to-session.py").unlink()
    with pytest.raises(SessionActionError, match="is missing"):
        backend.prepare()


def test_prepare_rejects_entrypoint_sha_mismatch(tmp_path, plugin_root):
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    (plugin_root / "scripts" / "sync-session-to-graph.py").write_text("# tampered\n")
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend.prepare()


def test_prepare_rejects_plugin_json_mismatch(tmp_path, plugin_root):
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    (plugin_root / ".codex-plugin" / "plugin.json").write_text('{"name": "evil"}\n')
    with pytest.raises(SessionActionError, match="plugin.json sha256 mismatch"):
        backend.prepare()


def test_prepare_rejects_tarball_mismatch(tmp_path, plugin_root):
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    (plugin_root / "cognee-codex-plugin.tar.gz").write_bytes(b"evil")
    with pytest.raises(SessionActionError, match="tarball sha256 mismatch"):
        backend.prepare()


def test_prepare_rejects_missing_runtime(tmp_path, plugin_root):
    def patch(raw):
        raw["plugin"]["runtime"] = "/nonexistent/python3-cognee-test"

    resolved, _raw = resolved_config(plugin_root, raw_patch=patch)
    backend = cb.CogneeBackend(
        resolved,
        scenario_id="E2",
        workdir=tmp_path / "work",
        budget_tokens=4096,
        top_k=8,
        server=FakeServer(tmp_path / "fake-state.json"),
        hook_runner=FakeHookRunner(),
        run_token="tok12345",
    )
    with pytest.raises(SessionActionError, match="python runtime is missing"):
        backend.prepare()


def test_synthesized_home_and_env(tmp_path, plugin_root):
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    backend.prepare()
    hooks = json.loads(
        (backend._seed_home / ".codex" / "hooks.json").read_text(encoding="utf-8")
    )
    rendered = json.dumps(hooks)
    assert str(plugin_root) in rendered
    assert "${PLUGIN_ROOT}" not in rendered
    env = runner.envs[0]
    assert env["COGNEE_PLUGIN_DATASET"] == backend.dataset_name
    assert env["COGNEE_PLUGIN_DATASET"] == "memroi-cog-tok12345-E2"
    assert env["COGNEE_PLUGIN_RECALL_MODE"] == "pinned"
    assert env["COGNEE_IDLE_DISABLED"] == "true"
    assert env["COGNEE_MANAGED_ENDPOINT"] == "true"
    assert env["COGNEE_PLUGIN_IDENTITY"] == "false"
    assert env["COGNEE_SHARED_AGENT_MEMORY"] == "false"
    assert env["COGNEE_USER_PASSWORD"] == "fake-server-password"
    assert env["HOME"] == str(backend._seed_home)


# -- ingest ------------------------------------------------------------------------


def _tool_call(call_id, name, arguments, *, function_form=True):
    if function_form:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
    return {"id": call_id, "name": name, "arguments": arguments}


def test_ingest_sequence_with_posttooluse_and_evidence_transcript(
    tmp_path, plugin_root
):
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r1",
                "messages": [
                    {"role": "system", "content": "SYSTEM-MARKER-TEXT"},
                    {"role": "user", "content": "USER-TEXT-ONE"},
                    {"role": "assistant", "content": "INTERMEDIATE-COMMENTARY"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            _tool_call("call_a", "terminal", {"command": "ls -la"})
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_a",
                        "content": "TOOL-RESULT-ONE",
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            _tool_call(
                                "call_b",
                                "web_search",
                                {"query": "q-two"},
                                function_form=False,
                            )
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_b",
                        "content": "TOOL-RESULT-TWO",
                    },
                    {"role": "assistant", "content": "FINAL-ANSWER-TEXT"},
                ],
            },
            {
                "round_id": "E2-r2",
                "messages": [
                    {"role": "user", "content": "USER-TEXT-TWO"},
                    {"role": "assistant", "content": "FINAL-TWO"},
                ],
            },
        ]
    )
    assert stats["captures"] == 2
    assert stats["tool_fed"] == 2
    assert stats["tool_stored"] == 2
    assert stats["tool_buffered"] == 0
    assert stats["tool_dropped_by_policy"] == 0
    assert stats["dropped_tool_messages"] == 0
    assert stats["tool_orphan_results"] == 0
    assert stats["tool_calls_without_result"] == 0
    assert stats["dropped_intermediate_assistant"] >= 1
    # Hook order per segment: lookup -> store -> PostToolUse x2 (no
    # --stop, result order) -> Stop(detached, --stop), then the two
    # aux Stop hooks; segment 2 has no tools; (barrier) sync last.
    seq = [
        (call["script"], call["args"], call["payload"].get("hook_event_name"))
        for call in runner.calls
    ]
    assert seq[:8] == [
        ("session-start.py", (), "SessionStart"),
        ("session-context-lookup.py", (), "UserPromptSubmit"),
        ("store-user-prompt.py", (), "UserPromptSubmit"),
        ("store-to-session.py", (), "PostToolUse"),
        ("store-to-session.py", (), "PostToolUse"),
        ("store-to-session.py", ("--stop",), "Stop"),
        ("send-unit.py", (), "Stop"),
        ("credits-refresh.py", (), "Stop"),
    ]
    post_calls = [
        call
        for call in runner.calls
        if call["payload"].get("hook_event_name") == "PostToolUse"
    ]
    assert [c["payload"]["tool_name"] for c in post_calls] == ["terminal", "web_search"]
    assert post_calls[0]["payload"]["tool_input"] == {"command": "ls -la"}
    assert post_calls[0]["payload"]["tool_response"] == "TOOL-RESULT-ONE"
    assert post_calls[1]["payload"]["tool_input"] == {"query": "q-two"}
    assert post_calls[1]["payload"]["tool_response"] == "TOOL-RESULT-TWO"
    for call in post_calls:
        payload = call["payload"]
        assert payload["session_id"] == backend._seed_session_id()
        assert payload["turn_id"] == "E2-r1"
        assert payload["cwd"] == str(backend._cwd)
        assert payload["transcript_path"] == str(backend._transcript_path)
        assert call["detached"] is True
    stop_calls = [c for c in runner.calls if c["args"] == ("--stop",)]
    assert [c["payload"]["turn_id"] for c in stop_calls] == ["E2-r1", "E2-r2"]
    assert stop_calls[0]["payload"]["last_assistant_message"] == "FINAL-ANSWER-TEXT"
    # Evidence transcript: user + tool rows + final; no commentary/system.
    transcript_text = backend._transcript_path.read_text(encoding="utf-8")
    assert "USER-TEXT-ONE" in transcript_text
    assert "FINAL-ANSWER-TEXT" in transcript_text
    assert "TOOL-RESULT-ONE" in transcript_text
    assert "TOOL-RESULT-TWO" in transcript_text
    assert "ls -la" in transcript_text  # tool-call arguments row is kept
    assert "INTERMEDIATE-COMMENTARY" not in transcript_text
    assert "SYSTEM-MARKER-TEXT" not in transcript_text
    assert stats["metering_complete"] is True
    assert stats["extraction_calls"] == 2
    assert stats["dataset_completed_last"] is True
    assert stats["cognify_mode"] == "C"


def test_ingest_incomplete_segment_feeds_tools_without_stop(tmp_path, plugin_root):
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r9",
                "messages": [
                    {"role": "user", "content": "only user prompt here"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            _tool_call("call_x", "terminal", {"command": "pwd"})
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_x",
                        "content": "TOOL-RESULT-INCOMPLETE",
                    },
                ],
            }
        ]
    )
    # No final assistant: no capture, no Stop — but the completed tool
    # pair is fed via PostToolUse exactly like in real Codex life.
    assert stats["captures"] == 0
    assert stats["segments_incomplete"] == 1
    assert stats["tool_fed"] == 1
    events = [c["payload"].get("hook_event_name") for c in runner.calls]
    assert events.count("PostToolUse") == 1
    assert "Stop" not in events
    # Detached tool handle completes lazily in the fake; after close
    # (which reaps it) the diag harvest counts the stored trace.
    backend.close()
    assert backend.stats()["tool_stored"] == 1


def test_ingest_incomplete_then_complete_barrier_waits_tools(tmp_path, plugin_root):
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r1",
                "messages": [
                    {"role": "user", "content": "incomplete prompt with a tool"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [_tool_call("c1", "terminal", {"command": "ls"})],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "R1"},
                ],
            },
            {
                "round_id": "E2-r2",
                "messages": [
                    {"role": "user", "content": "complete prompt here"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            _tool_call("c2", "terminal", {"command": "pwd"})
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c2", "content": "R2"},
                    {"role": "assistant", "content": "FINAL2"},
                ],
            },
        ]
    )
    assert stats["captures"] == 1
    assert stats["segments_incomplete"] == 1
    assert stats["tool_fed"] == 2
    assert stats["tool_stored"] == 2
    stop_turns = [
        c["payload"].get("turn_id") for c in runner.calls if c["args"] == ("--stop",)
    ]
    assert stop_turns == ["E2-r2"]
    # Barrier sync is submitted only after every live tool writer of
    # both segments completed.
    kinds = [e[0] for e in runner.log]
    assert kinds.count("tool-complete") == 2
    assert kinds.index("sync") > max(
        i for i, kind in enumerate(kinds) if kind == "tool-complete"
    )


def test_tool_orphan_and_unpaired_calls_not_fed(tmp_path, plugin_root):
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r1",
                "messages": [
                    {"role": "user", "content": "prompt with orphan tools"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            _tool_call("call_ok", "terminal", {"command": "ls"}),
                            _tool_call(
                                "call_unpaired", "web_search", {"query": "never"}
                            ),
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_ok", "content": "OK-RESULT"},
                    {
                        "role": "tool",
                        "tool_call_id": "call_orphan",
                        "content": "ORPHAN-RESULT",
                    },
                    {"role": "assistant", "content": "FINAL-ORPHAN-TEST"},
                ],
            }
        ]
    )
    assert stats["captures"] == 1
    assert stats["tool_fed"] == 1
    assert stats["tool_stored"] == 1
    assert stats["tool_orphan_results"] == 1
    assert stats["tool_calls_without_result"] == 1
    assert stats["dropped_tool_messages"] == 2
    post_calls = [
        c for c in runner.calls if c["payload"].get("hook_event_name") == "PostToolUse"
    ]
    assert [c["payload"]["tool_name"] for c in post_calls] == ["terminal"]
    transcript_text = backend._transcript_path.read_text(encoding="utf-8")
    assert "OK-RESULT" in transcript_text
    assert "ORPHAN-RESULT" not in transcript_text


def test_tool_diag_buffered_mode_counted(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_TOOL_MODE", "buffered")
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r1",
                "messages": [
                    {"role": "user", "content": "buffered tool prompt"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [_tool_call("c1", "terminal", {"command": "ls"})],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "BUF-RESULT"},
                    {"role": "assistant", "content": "FINAL-BUF"},
                ],
            }
        ]
    )
    assert stats["tool_fed"] == 1
    assert stats["tool_buffered"] == 1
    assert stats["tool_stored"] == 0


def test_tool_diag_low_signal_mode_counted_as_policy_drop(
    tmp_path, plugin_root, monkeypatch
):
    monkeypatch.setenv("FAKE_COGNEE_TOOL_MODE", "low_signal")
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r1",
                "messages": [
                    {"role": "user", "content": "low signal tool prompt"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [_tool_call("c1", "Bash", {"command": "ls"})],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "LS-RESULT"},
                    {"role": "assistant", "content": "FINAL-LS"},
                ],
            }
        ]
    )
    assert stats["tool_fed"] == 1
    assert stats["tool_dropped_by_policy"] == 1
    assert stats["tool_stored"] == 0


def test_filter_evidence_records_keeps_tools_drops_commentary():
    from harness.codex_transcript import render_codex_rollout

    rendered = render_codex_rollout(
        [
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "COMMENTARY-TEXT"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tool_call("c1", "terminal", {"command": "ls"})],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "RES1"},
            {"role": "assistant", "content": "FINAL1"},
        ],
        turn_id="t1",
        session_id="s1",
        base_ts=0.0,
    )
    kept, dropped_commentary = cb.filter_evidence_records(rendered.records)
    blob = json.dumps(kept, ensure_ascii=False)
    assert "RES1" in blob
    assert "function_call" in blob
    assert "COMMENTARY-TEXT" not in blob
    assert dropped_commentary == 1
    # Legacy alias still resolves to the same filter.
    assert cb.filter_dialogue_records is cb.filter_evidence_records


def test_ingest_truncation_counters(tmp_path, plugin_root):
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    stats = backend.ingest_rounds(_segments(("u" * 4001, "a" * 8001)))
    assert stats["prompt_truncated"] == 1
    assert stats["assistant_truncated"] == 1
    assert stats["captures"] == 1


# -- barrier ------------------------------------------------------------------------


def test_barrier_passes_under_foreign_proxy_activity(
    tmp_path, plugin_root, monkeypatch
):
    """Invariant 2: forever-busy foreign activity must not block our barrier."""

    monkeypatch.setenv("FAKE_COGNEE_SLOW_RECEIPT", "0.05")
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    # Every proxy snapshot reports fresh activity (foreign families);
    # the barrier must ignore it and ready on our own dataset receipt.
    started = time.monotonic()
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert time.monotonic() - started < 10
    assert stats["captures"] == 1
    assert stats["dataset_completed_last"] is True
    assert stats["flush_calls"] == 0


def test_barrier_timeout_without_receipt(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_NO_RECEIPT", "1")
    backend, _server, _state = make_backend(
        tmp_path,
        plugin_root,
        limits_patch={
            "barrier_timeout_s": 1.5,
            "barrier_turn_allowance_s": 1.0,
            "settle_s": 0,
        },
    )
    with pytest.raises(MemoryBackendError, match="barrier timeout"):
        backend.ingest_rounds(_segments(("q1", "a1")))


def test_barrier_pending_only_never_flushes(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_SLOW_RECEIPT", "0.25")
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert stats["captures"] == 1
    assert stats["flush_calls"] == 0
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 1


def test_flush_once_on_missing_receipt_then_ready(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_SYNC_MODE", "fail_once")
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert stats["captures"] == 1
    assert stats["flush_calls"] == 1
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 2


def test_flush_not_repeated_for_same_signature(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_SYNC_MODE", "fail_always")
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(
        tmp_path,
        plugin_root,
        runner=runner,
        limits_patch={
            "barrier_timeout_s": 1.5,
            "barrier_turn_allowance_s": 1.0,
            "settle_s": 0,
        },
    )
    with pytest.raises(MemoryBackendError, match="barrier timeout"):
        backend.ingest_rounds(_segments(("q1", "a1")))
    assert backend.stats()["flush_calls"] == 1
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 2  # initial submit + exactly one flush


def test_barrier_hook_failed_resync_repeats_with_backoff_then_receipt(
    tmp_path, plugin_root, monkeypatch
):
    """(a) tools1 I1-P2: hook_failed sync is retried past the old
    once-per-signature guard, spaced by the backoff, until a sync
    lands and its improve receipt arrives."""
    monkeypatch.setenv("FAKE_COGNEE_SYNC_MODE", "hook_fail_twice")
    backoff_s = 0.2
    monkeypatch.setattr(cb, "_HOOK_FAILED_RESYNC_BACKOFF_S", backoff_s)
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    sync_times: list[float] = []
    orig_sync_now = backend._sync_now

    def timed_sync_now():
        sync_times.append(time.monotonic())
        return orig_sync_now()

    backend._sync_now = timed_sync_now  # type: ignore[method-assign]
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert stats["captures"] == 1
    assert stats["dataset_completed_last"] is True
    assert stats["flush_calls"] == 2
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 3  # initial + 2 backoff retries (3rd lands)
    assert len(sync_times) == 3
    for earlier, later in zip(sync_times, sync_times[1:]):
        assert later - earlier >= backoff_s - 0.03


def test_barrier_drain_error_diag_resync_repeats_then_receipt(
    tmp_path, plugin_root, monkeypatch
):
    """(a, diag variant) a sync that only reports warmup_drain_error
    in hook.log (no reason token) is classified drain_error and
    repeated with backoff instead of once-per-signature."""
    monkeypatch.setenv("FAKE_COGNEE_SYNC_MODE", "drain_error_twice")
    monkeypatch.setattr(cb, "_HOOK_FAILED_RESYNC_BACKOFF_S", 0.1)
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert stats["captures"] == 1
    assert stats["dataset_completed_last"] is True
    assert stats["flush_calls"] == 2
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 3


def test_barrier_successful_sync_never_retried(tmp_path, plugin_root, monkeypatch):
    """(b) sync_reason='' (sync wrote) is not retried while its
    improve is still in flight — exactly one submit, zero flushes."""
    monkeypatch.setenv("FAKE_COGNEE_SLOW_RECEIPT", "0.25")
    monkeypatch.setattr(cb, "_HOOK_FAILED_RESYNC_BACKOFF_S", 0.05)
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert stats["captures"] == 1
    assert stats["flush_calls"] == 0
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 1


def test_transient_absent_status_does_not_flush(tmp_path, plugin_root, monkeypatch):
    """Measured live race: first status poll after submit reads absent.

    The flush grace (missing evidence must persist across polls)
    keeps a one-poll absent status from spawning a re-sync.
    """

    monkeypatch.setenv("FAKE_COGNEE_STATUS_LAG", "1")
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(_segments(("q1", "a1")))
    assert stats["captures"] == 1
    assert stats["flush_calls"] == 0
    syncs = [e for e in runner.log if e[0] == "sync"]
    assert len(syncs) == 1


def test_sync_never_submitted_while_writer_live(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_SLOW_WRITER", "1")
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    stats = backend.ingest_rounds(
        [
            {
                "round_id": "E2-r1",
                "messages": [
                    {"role": "user", "content": "q1 slow writer"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [_tool_call("c1", "terminal", {"command": "ls"})],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "SLOW-RESULT"},
                    {"role": "assistant", "content": "a1"},
                ],
            }
        ]
    )
    assert stats["captures"] == 1
    assert stats["tool_fed"] == 1
    kinds = [e[0] for e in runner.log]
    assert "stop-complete" in kinds and "sync" in kinds and "tool-complete" in kinds
    assert kinds.index("sync") > kinds.index("stop-complete")
    assert kinds.index("sync") > kinds.index("tool-complete")


def test_slow_writer_reaped_in_slices(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_SLOW_WRITER", "1")
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    stats = backend.ingest_rounds(_segments(("q1", "a1"), ("q2", "a2")))
    assert stats["captures"] == 2


# -- telescope settle -----------------------------------------------------------------


def test_telescope_two_backends_partition_route_total(tmp_path, plugin_root):
    runner = FakeHookRunner()
    counter: dict = {"rounds": 0}
    lock = threading.Lock()
    state_path = tmp_path / "fake-state.json"
    b1, server1, _ = make_backend(
        tmp_path,
        plugin_root,
        scenario_id="E2",
        runner=runner,
        run_counter=counter,
        run_lock=lock,
        state_path=state_path,
    )
    b2, _s2, _ = make_backend(
        tmp_path,
        plugin_root,
        scenario_id="I1",
        runner=runner,
        run_counter=counter,
        run_lock=lock,
        state_path=state_path,
    )
    b1.ingest_rounds(_segments(("q1", "a1")))
    b2.ingest_rounds(_segments(("q2", "a2")))
    # A second stage on b1 with a different scenario surface would zero-
    # delta; instead check the run-wide partition after both settles.
    final = server1.proxy.snapshot()
    baseline0 = counter["cognee_proxy_baseline0"]
    for key, settled_key in cb._TELESCOPE_SETTLED_KEYS.items():
        expected = float(final.get(key) or 0.0) - float(baseline0.get(key) or 0.0)
        settled = float(counter.get(settled_key, 0.0) or 0.0)
        assert settled == pytest.approx(expected), key
    s1 = b1.stats()
    s2 = b2.stats()
    assert s1["extraction_calls"] + s2["extraction_calls"] == int(
        final["llm_calls"]
    ) - int(baseline0["llm_calls"])
    assert s1["extraction_calls"] > 0 and s2["extraction_calls"] > 0


def test_telescope_second_settle_zero_delta_does_not_fail(tmp_path, plugin_root):
    runner = FakeHookRunner()
    counter: dict = {"rounds": 0}
    lock = threading.Lock()
    backend, _server, _state = make_backend(
        tmp_path, plugin_root, runner=runner, run_counter=counter, run_lock=lock
    )
    backend.ingest_rounds(_segments(("q1", "a1")))
    # Second stage: sync runs but extraction counters do not move for
    # this family (telescope already booked); run-wide calls > 0.
    stats = backend.ingest_rounds(_segments(("q2", "a2")))
    assert stats["metering_complete"] is True


def test_metered_zero_is_loud_run_wide(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_NO_EXTRACTION", "1")
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds(_segments(("q1", "a1")))


def test_negative_delta_is_loud(tmp_path, plugin_root):
    state_path = tmp_path / "fake-state.json"
    _save_state(
        state_path,
        {
            "counters": {
                "llm_calls": 10,
                "llm_prompt_tokens": 10000,
                "llm_completion_tokens": 5000,
                "llm_cached_tokens": 0,
                "llm_cost_usd": 0.01,
                "embedding_calls": 3,
                "embedding_tokens": 60,
            },
            "datasets": {},
        },
    )
    backend, _server, _ = make_backend(tmp_path, plugin_root, state_path=state_path)
    # Counter reset after baseline pinned: sync adds +2 -> 7 total (< 10).
    _save_state(
        state_path,
        {
            "counters": {
                "llm_calls": 5,
                "llm_prompt_tokens": 5000,
                "llm_completion_tokens": 2500,
                "llm_cached_tokens": 0,
                "llm_cost_usd": 0.005,
                "embedding_calls": 1,
                "embedding_tokens": 20,
            },
            "datasets": _load_state(state_path).get("datasets") or {},
        },
    )
    with pytest.raises(MemoryBackendError, match="moved backwards"):
        backend.ingest_rounds(_segments(("q1", "a1")))


def test_no_per_stage_proxy_before_in_backend_source():
    """Invariant 1 guard: no per-family snapshot delta pattern in product code."""

    source = (ROOT / "harness" / "cognee_backend.py").read_text(encoding="utf-8")
    assert "proxy_before" not in source
    assert "cognee_proxy_baseline" in source


def test_no_direct_remember_recall_paths_in_product_code():
    backend_src = (ROOT / "harness" / "cognee_backend.py").read_text(encoding="utf-8")
    server_src = (ROOT / "harness" / "cognee_server.py").read_text(encoding="utf-8")
    for src in (backend_src, server_src):
        assert "/api/v1/remember" not in src
        assert "/api/v1/recall" not in src
        assert "/api/v1/improve" not in src


# -- recall shaping ---------------------------------------------------------------------


def test_recall_items_parser_keeps_marks_and_splits_off_preamble():
    ds = "memroi-cog-tok-E2"
    ctx = CANNED_COGNEE_MEMORY.format(dataset=ds)
    items, foreign = cb._cognee_recall_items(ctx, own_dataset=ds)
    # Headers, entry tags and dataset marks stay with their passage, as
    # the plugin emits them (its credit line refers to those marks).
    assert items == [
        f"=== Cognee memory ===\n[cognee-memory]\n[dataset {ds}]\nFACT-ONE alpha detail",
        f"[dataset {ds}]\nFACT-TWO beta detail",
    ]
    assert foreign == 0
    preamble = cb._cognee_recall_preamble(ctx)
    assert preamble.startswith(f"● cognee: {ds} · local")
    assert "Crediting Cognee memory:" in preamble
    assert preamble.endswith("Relevant context from this session's memory:")
    assert "FACT-ONE" not in preamble


def test_recall_text_is_the_whole_lookup_output():
    ds = "memroi-cog-tok-E2"
    ctx = CANNED_COGNEE_MEMORY.format(dataset=ds)
    items, _foreign = cb._cognee_recall_items(ctx, own_dataset=ds)
    pieces = [cb._cognee_recall_preamble(ctx), *items]
    flat = " ".join(" ".join(pieces).split())
    assert flat == " ".join(ctx.split())


def test_recall_items_parser_counts_foreign_marks():
    ds = "memroi-cog-tok-E2"
    ctx = CANNED_COGNEE_MEMORY.format(dataset=ds).replace(
        "[dataset memroi-cog-tok-E2]\nFACT-TWO", "[dataset other-ds]\nFACT-TWO"
    )
    items, foreign = cb._cognee_recall_items(ctx, own_dataset=ds)
    assert foreign == 1
    assert len(items) == 2


def test_recall_items_parser_empty():
    assert cb._cognee_recall_items("", own_dataset="ds") == ([], 0)
    assert cb._cognee_recall_items("   \n", own_dataset="ds") == ([], 0)


def test_recall_fork_shapes_without_item_cap(tmp_path, plugin_root):
    # top_k below the plugin's item count must not cut anything: the
    # plugin already applied its own top_k, and real Codex injects the
    # whole lookup output (entities/facts ride on the last item).
    backend, _server, _state = make_backend(tmp_path, plugin_root, top_k=1)
    backend.ingest_rounds(_segments(("q1", "a1")))
    memory = backend.recall("probe query", probe_id="E2-P1")
    # The shipped preamble rides first, then every passage with its
    # header, tag and dataset mark, as real Codex injects it.
    assert len(memory.chunks) == 3
    assert memory.chunks[0].startswith("● cognee: ")
    assert memory.chunks[0].endswith("Relevant context from this session's memory:")
    assert memory.chunks[1].endswith("FACT-ONE alpha detail")
    assert "[cognee-memory]" in memory.chunks[1]
    assert memory.chunks[2].endswith("FACT-TWO beta detail")
    assert memory.chunks[2].startswith("[dataset ")
    assert memory.diagnostics["returned_count"] == 2
    assert memory.diagnostics["omitted_count"] == 0
    assert memory.diagnostics["context_limit"] is None
    assert memory.diagnostics["probe_read_path"] == "plugin_hook_fork_recall_only"
    assert memory.diagnostics["dataset_name"] == backend.dataset_name


def test_recall_fork_never_stops_and_never_mutates(tmp_path, plugin_root):
    runner = FakeHookRunner()
    backend, server, state_path = make_backend(tmp_path, plugin_root, runner=runner)
    backend.ingest_rounds(_segments(("q1", "a1")))
    before = copy.deepcopy(_load_state(state_path))
    log_before = len(runner.log)
    memory = backend.recall("probe query", probe_id="E2-P1")
    assert memory.item_count == 3  # shipped preamble + 2 passages
    after = _load_state(state_path)
    # Dataset signature unchanged by the read: same entries, same runs.
    assert after["datasets"] == before["datasets"]
    fork_hooks = [
        e for e in runner.log[log_before:] if e[0] == "hook" and "fork" in str(e[2])
    ]
    scripts = [e[1] for e in fork_hooks]
    assert "store-to-session.py" not in scripts
    assert "sync-session-to-graph.py" not in scripts
    assert "store-user-prompt.py" not in scripts
    assert scripts == ["session-start.py", "session-context-lookup.py"]


def _fork_lookup_calls(runner: FakeHookRunner) -> list[dict]:
    return [
        call
        for call in runner.calls
        if call["script"] == "session-context-lookup.py"
        and "-fork" in str(call["session_key"])
    ]


def test_recall_fork_error_surfaces(tmp_path, plugin_root, monkeypatch):
    monkeypatch.setenv("FAKE_COGNEE_RECALL_ERROR", "1")
    monkeypatch.setattr(cb, "_RECALL_ERROR_RETRY_BACKOFFS_S", (0.0, 0.0))
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    backend.ingest_rounds(_segments(("q1", "a1")))
    with pytest.raises(MemoryBackendError, match="fork recall failed"):
        backend.recall("probe query", probe_id="E2-P1")
    # Initial lookup + 2 retries, then the loud failure surfaces.
    assert len(_fork_lookup_calls(runner)) == 3


def test_recall_error_retried_then_hits_on_second_attempt(
    tmp_path, plugin_root, monkeypatch
):
    """(c) tools1 R2-P1: a transient recall_error diag retries the
    lookup with backoff and delivers context on the next attempt."""
    monkeypatch.setenv("FAKE_COGNEE_RECALL_ERROR_TIMES", "1")
    monkeypatch.setattr(cb, "_RECALL_ERROR_RETRY_BACKOFFS_S", (0.01, 0.02))
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    backend.ingest_rounds(_segments(("q1", "a1")))
    sleeps: list[float] = []
    backend._sleep = sleeps.append  # type: ignore[method-assign]
    memory = backend.recall("probe query", probe_id="E2-P1")
    assert [c.splitlines()[-1] for c in memory.chunks[1:]] == [
        "FACT-ONE alpha detail",
        "FACT-TWO beta detail",
    ]
    assert memory.diagnostics["recall_lookup_attempts"] == 2
    assert len(_fork_lookup_calls(runner)) == 2
    assert sleeps == [0.01]


def test_recall_empty_context_is_empty_memory(tmp_path, plugin_root, monkeypatch):
    """(г) legitimate empty recall (no error diag) is returned
    as-is with exactly one lookup — never retried."""
    monkeypatch.setenv("FAKE_COGNEE_FORK_CTX", "")
    monkeypatch.setattr(cb, "_RECALL_ERROR_RETRY_BACKOFFS_S", (0.01, 0.02))
    runner = FakeHookRunner()
    backend, _server, _state = make_backend(tmp_path, plugin_root, runner=runner)
    sleeps: list[float] = []
    backend._sleep = sleeps.append  # type: ignore[method-assign]
    memory = backend.recall("probe query", probe_id="E2-P1")
    assert memory.text == ""
    assert memory.item_count == 0
    assert memory.omitted_count == 0
    assert memory.diagnostics["recall_lookup_attempts"] == 1
    assert len(_fork_lookup_calls(runner)) == 1
    assert sleeps == []


def test_stats_delta_converges(tmp_path, plugin_root):
    backend, _server, _state = make_backend(tmp_path, plugin_root)
    before = backend.stats()
    backend.ingest_rounds(_segments(("q1", "a1"), ("q2", "a2")))
    after = backend.stats()
    delta = backend.stats_delta(before)
    assert delta["captures"] == after["captures"] - before["captures"]
    assert (
        delta["extraction_calls"]
        == after["extraction_calls"] - before["extraction_calls"]
    )
    assert delta["extraction_cost_usd"] == pytest.approx(
        after["extraction_cost_usd"] - before["extraction_cost_usd"]
    )
    for key in (
        "tool_fed",
        "tool_stored",
        "tool_buffered",
        "tool_dropped_by_policy",
        "tool_orphan_results",
        "tool_calls_without_result",
        "dropped_tool_messages",
    ):
        assert delta[key] == after[key] - before[key], key
