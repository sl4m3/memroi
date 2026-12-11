"""Supermemory memory arm (``supermemory``) via its official Codex plugin.

The adapter emulates a Codex CLI host for the pinned official
Supermemory Codex plugin (npm ``codex-supermemory`` 1.2.1, published
by Supermemory, MIT; pins in ``configs/supermemory.json``): it spawns
the plugin's real hook entrypoints (``dist/hooks/session-start.js`` /
``dist/hooks/recall.js`` / ``dist/hooks/flush.js``) as subprocesses
with Codex-shaped JSON on stdin and parses
``hookSpecificOutput.additionalContext`` back into the benchmark's
``MemoryContext`` slot. Nothing in this module calls the Supermemory
write or search API itself: memory is written only by the plugin's
Stop hook (``flush.js``) and read only by the plugin's SessionStart
(profile) and UserPromptSubmit (recall) hooks. The one direct HTTP
call made here is the stage barrier's read-only document status
lookup (``GET /ns/{containerTag}/document/{id}``), which the
Supermemory API docs name as the way to wait for processing.

How the developer ships it (read from the plugin source and the
Supermemory docs, 2026-12-11) and what the harness keeps:

- API v5 against the hosted service (``https://api.supermemory.ai``,
  the plugin default). The plugin authenticates with
  ``SUPERMEMORY_CODEX_API_KEY`` (its documented env override; the
  browser sign-in is never started when the key is set).
- installer defaults in ``~/.codex/supermemory.json``:
  ``recallMode="direct"`` and ``captureEveryNTurns=0`` (capture at
  session end / Stop). The harness writes exactly those plus one
  ``projectContainerTag`` per family (the plugin's documented override
  for the canonical write/read container), so each scenario family is
  its own memory space.
- write path: every Codex Stop runs ``flush.js``, which reads the raw
  rollout delta since its own cursor from ``transcript_path`` and
  POSTs it to ``/ns/{containerTag}/document`` with ``id`` = the Codex
  session id (later Stops append to the same document). The rollout
  rows carry the corpus' real recorded times; the plugin's own
  ``metadata.timestamp`` is its wall clock (product behaviour, kept).
- consolidation: Supermemory's own "dreaming" runs server-side after
  ingestion (default ``dreaming=dynamic``). The docs say to wait on
  ``system.dreamingStatus`` when the next step reads memories, so the
  stage barrier waits for ``system.status == done`` and
  ``system.dreamingStatus == done`` before the probe reads.
- read path: SessionStart injects the profile (up to
  ``maxProfileItems`` static + dynamic facts) and UserPromptSubmit
  injects up to 5 fresh search results (``maxMemories``), each cut to
  300 characters by the plugin; both blocks reach the agent verbatim.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from harness.codex_transcript import (
    REAL_TIME_STEP,
    first_segment_timestamp,
    render_codex_rollout,
    session_meta_record,
)
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
)

SUPERMEMORY_RENDER_DEVIATION = (
    "codex-hook ingest: the shared renderer's Codex rollout rows (session_meta "
    "once per family transcript, then event_msg/response_item twins for user "
    "texts, intermediate assistant texts, tool calls, tool results and the "
    "final assistant text, with the corpus' real recorded times) are appended "
    "verbatim to one transcript per family; the pinned plugin's Stop hook "
    "(flush.js) reads the raw delta since its own cursor and uploads it as the "
    "session document, so what Supermemory keeps is decided by the plugin and "
    "the service. part2 of a mid-round checkpoint is the clean continuation "
    "(no row is written twice)"
)

SUPERMEMORY_INGEST_FORMAT = (
    "raw Codex rollout delta per Stop via the official plugin "
    "(POST /ns/{projectContainerTag}/document, id = Codex session id)"
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SAVED_MARKER = "saved this turn"
_DONE = "done"
_FAILED = "failed"

_TOP_KEYS = frozenset(
    {"schema_version", "plugin", "service", "plugin_config", "limits"}
)
_PLUGIN_KEYS = frozenset(
    {
        "root",
        "package",
        "version",
        "tarball_sha256",
        "package_json_sha256",
        "entrypoints",
        "entrypoint_sha256",
        "node",
    }
)
_ENTRYPOINT_KEYS = frozenset({"session_start", "user_prompt_submit", "stop"})
_SERVICE_KEYS = frozenset(
    {"base_url", "api_version", "api_key_env", "api_key_token_file"}
)
_PLUGIN_CONFIG_KEYS = frozenset({"recallMode", "captureEveryNTurns"})
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_probe",
        "max_rounds_per_run",
        "hook_timeout_s",
        "stop_timeout_s",
        "stop_attempts",
        "barrier_timeout_s",
        "poll_interval_s",
        "settle_s",
        "status_timeout_s",
    }
)
_ENTRYPOINT_FOR_EVENT = {
    "SessionStart": "session_start",
    "UserPromptSubmit": "user_prompt_submit",
    "Stop": "stop",
}
# Installer registration (codex-supermemory 1.2.1 cli.js): hook
# timeouts in seconds; Stop is registered async (background) there.
_INSTALLER_TIMEOUTS = {"SessionStart": 30, "UserPromptSubmit": 60, "Stop": 30}

_TOOL_FED_PAYLOAD_TYPES = frozenset(
    {"function_call", "function_call_output", "FunctionCall", "FunctionCallOutput"}
)

_TELEMETRY_ENV_PREFIXES = ("FAKE_SUPERMEMORY_",)


def _err(message: str) -> SessionActionError:
    return SessionActionError(f"supermemory config: {message}")


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise _err(f"unknown keys in {label}: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _err(f"'{key}' must be an object")
    return value


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _err(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _err(f"{label} still holds a placeholder: {value!r}")
    return value


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _required_string(value, label)


def _absolute_path(value: str, label: str) -> str:
    if not Path(value).expanduser().is_absolute():
        raise _err(f"{label} must be an absolute path, got {value!r}")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _err(f"{label} must be a positive integer")
    return value


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _err(f"{label} must be > 0")
    return float(value)


def _non_negative_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise _err(f"{label} must be a number >= 0")
    return float(value)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.fullmatch(text):
        raise _err(f"{label} must be a 64-hex sha256")
    return text


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env wins, else token file).

    The value stays in memory only; callers never log or persist it.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SessionActionError(
                f"supermemory: {label} token file is not readable: {path} "
                f"(set {env_name or 'the env variable'} or create the file)"
            ) from exc
        if value:
            return value
        raise SessionActionError(f"supermemory: {label} token file is empty: {path}")
    raise SessionActionError(
        f"supermemory: {label} is not available (expected env {env_name or '<unset>'})"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def supermemory_container_tag(run_token: str, scenario_id: str) -> str:
    """Deterministic per-family container tag (the plugin's projectContainerTag)."""

    safe = re.sub(r"[^A-Za-z0-9_]", "_", str(scenario_id))
    return f"memroi_sm_{run_token}_{safe}"


@dataclass(frozen=True)
class SupermemoryLimits:
    max_rounds_per_probe: int
    max_rounds_per_run: int
    hook_timeout_s: float
    stop_timeout_s: float
    stop_attempts: int
    barrier_timeout_s: float
    poll_interval_s: float
    settle_s: float
    status_timeout_s: float


@dataclass(frozen=True)
class ResolvedSupermemoryConfig:
    plugin_root: str
    plugin_package: str
    plugin_version: str
    tarball_sha256: str
    package_json_sha256: str
    entrypoints: dict[str, str]
    entrypoint_sha256: dict[str, str]
    node: str
    base_url: str
    api_version: str
    api_key_env: str | None
    api_key_token_file: str | None
    plugin_config: dict[str, Any]
    limits: SupermemoryLimits

    def resolved_entrypoint_path(self, key: str) -> Path:
        return Path(self.plugin_root).expanduser() / self.entrypoints[key]

    def resolved_tarball_path(self) -> Path:
        pkg = self.plugin_package.lstrip("@").replace("/", "-")
        return Path(self.plugin_root).expanduser() / f"{pkg}-{self.plugin_version}.tgz"

    def resolved_node_path(self) -> Path:
        return Path(self.node).expanduser()

    @property
    def hosted(self) -> bool:
        return self.base_url.rstrip("/") == "https://api.supermemory.ai"

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "plugin": {
                "root": self.plugin_root,
                "package": self.plugin_package,
                "version": self.plugin_version,
                "tarball_sha256": self.tarball_sha256,
                "package_json_sha256": self.package_json_sha256,
                "entrypoints": dict(self.entrypoints),
                "entrypoint_sha256": dict(self.entrypoint_sha256),
                "node": self.node,
            },
            "service": {
                "base_url": self.base_url,
                "api_version": self.api_version,
                "api_key_env": self.api_key_env,
                "api_key_token_file": self.api_key_token_file,
            },
            "plugin_config": dict(self.plugin_config),
            "limits": {
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "stop_timeout_s": self.limits.stop_timeout_s,
                "stop_attempts": self.limits.stop_attempts,
                "barrier_timeout_s": self.limits.barrier_timeout_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "settle_s": self.limits.settle_s,
                "status_timeout_s": self.limits.status_timeout_s,
            },
        }


def validate_supermemory_config(raw: Mapping[str, Any]) -> ResolvedSupermemoryConfig:
    """Validate the supermemory template strictly (env refs expanded)."""

    if not isinstance(raw, Mapping):
        raise _err("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _err(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _err("schema_version must be 1")

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _absolute_path(
        _required_string(plugin.get("root"), "plugin.root"), "plugin.root"
    )
    plugin_package = _required_string(plugin.get("package"), "plugin.package")
    plugin_version = _required_string(plugin.get("version"), "plugin.version")
    tarball_sha = _sha256_value(plugin.get("tarball_sha256"), "plugin.tarball_sha256")
    package_json_sha = _sha256_value(
        plugin.get("package_json_sha256"), "plugin.package_json_sha256"
    )
    entrypoints_raw = _section(plugin, "entrypoints")
    _check_keys(entrypoints_raw, _ENTRYPOINT_KEYS, "plugin.entrypoints")
    entrypoint_sha_raw = _section(plugin, "entrypoint_sha256")
    _check_keys(entrypoint_sha_raw, _ENTRYPOINT_KEYS, "plugin.entrypoint_sha256")
    root_path = Path(plugin_root).expanduser()
    entrypoints: dict[str, str] = {}
    entrypoint_sha256: dict[str, str] = {}
    for key in sorted(_ENTRYPOINT_KEYS):
        rel = _required_string(entrypoints_raw.get(key), f"plugin.entrypoints.{key}")
        resolved = (root_path / rel).resolve()
        if not resolved.is_relative_to(root_path.resolve()):
            raise _err(f"plugin.entrypoints.{key} escapes plugin.root")
        entrypoints[key] = rel
        entrypoint_sha256[key] = _sha256_value(
            entrypoint_sha_raw.get(key), f"plugin.entrypoint_sha256.{key}"
        )
    node = _absolute_path(_required_string(plugin.get("node"), "plugin.node"), "plugin.node")

    service = _section(raw, "service")
    _check_keys(service, _SERVICE_KEYS, "service")
    base_url = _required_string(service.get("base_url"), "service.base_url").rstrip("/")
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise _err("service.base_url must be an http(s) URL")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1"):
        raise _err("service.base_url must be https unless it is a local server")
    api_version = _required_string(service.get("api_version"), "service.api_version")
    if api_version != "v5":
        raise _err(
            "service.api_version must be 'v5' (the plugin's whole-session "
            "capture and the document status barrier are API v5; v3/v4 shut "
            "down on 2026-12-31)"
        )
    api_key_env = _optional_string(service.get("api_key_env"), "service.api_key_env")
    api_key_token_file = _optional_string(
        service.get("api_key_token_file"), "service.api_key_token_file"
    )
    if api_key_token_file is not None:
        _absolute_path(api_key_token_file, "service.api_key_token_file")
    if api_key_env is None and api_key_token_file is None:
        raise _err("service needs api_key_env or api_key_token_file")

    plugin_config_raw = _section(raw, "plugin_config")
    _check_keys(plugin_config_raw, _PLUGIN_CONFIG_KEYS, "plugin_config")
    recall_mode = _required_string(
        plugin_config_raw.get("recallMode"), "plugin_config.recallMode"
    )
    if recall_mode != "direct":
        raise _err(
            "plugin_config.recallMode must be 'direct' (the installer default; "
            "'advisory'/'off' inject no recalled memory)"
        )
    capture_every = plugin_config_raw.get("captureEveryNTurns")
    if capture_every != 0:
        raise _err(
            "plugin_config.captureEveryNTurns must be 0 (the installer default: "
            "capture on Stop)"
        )
    plugin_config = {"recallMode": recall_mode, "captureEveryNTurns": 0}

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = SupermemoryLimits(
        max_rounds_per_probe=_positive_int(
            limits_raw.get("max_rounds_per_probe"), "limits.max_rounds_per_probe"
        ),
        max_rounds_per_run=_positive_int(
            limits_raw.get("max_rounds_per_run"), "limits.max_rounds_per_run"
        ),
        hook_timeout_s=_positive_float(
            limits_raw.get("hook_timeout_s"), "limits.hook_timeout_s"
        ),
        stop_timeout_s=_positive_float(
            limits_raw.get("stop_timeout_s"), "limits.stop_timeout_s"
        ),
        stop_attempts=_positive_int(
            limits_raw.get("stop_attempts"), "limits.stop_attempts"
        ),
        barrier_timeout_s=_positive_float(
            limits_raw.get("barrier_timeout_s"), "limits.barrier_timeout_s"
        ),
        poll_interval_s=_positive_float(
            limits_raw.get("poll_interval_s"), "limits.poll_interval_s"
        ),
        settle_s=_non_negative_float(limits_raw.get("settle_s"), "limits.settle_s"),
        status_timeout_s=_positive_float(
            limits_raw.get("status_timeout_s"), "limits.status_timeout_s"
        ),
    )
    return ResolvedSupermemoryConfig(
        plugin_root=plugin_root,
        plugin_package=plugin_package,
        plugin_version=plugin_version,
        tarball_sha256=tarball_sha,
        package_json_sha256=package_json_sha,
        entrypoints=entrypoints,
        entrypoint_sha256=entrypoint_sha256,
        node=node,
        base_url=base_url,
        api_version=api_version,
        api_key_env=api_key_env,
        api_key_token_file=api_key_token_file,
        plugin_config=plugin_config,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# Hook output parsing
# ---------------------------------------------------------------------------


def _extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
    return ""


def _system_message(result: Mapping[str, Any]) -> str:
    value = result.get("systemMessage")
    return value if isinstance(value, str) else ""


_ITEM_LINE_RE = re.compile(r"^\s*(?:\d+\.|-)\s*◪")


def count_memory_items(block: str) -> int:
    """Count the ◪-marked memory lines the plugin emitted in one block."""

    return sum(1 for line in (block or "").splitlines() if _ITEM_LINE_RE.match(line))


def count_tool_fed(records: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    for record in records:
        payload = record.get("payload") if isinstance(record, Mapping) else None
        if isinstance(payload, Mapping) and (
            str(payload.get("type") or "") in _TOOL_FED_PAYLOAD_TYPES
        ):
            count += 1
    return count


def _document_state(payload: Mapping[str, Any]) -> tuple[str, str]:
    """``(status, dreamingStatus)`` from a v5 document GET body."""

    system = payload.get("system")
    source: Mapping[str, Any] = system if isinstance(system, Mapping) else payload
    status = str(source.get("status") or "").strip().lower()
    dreaming = str(
        source.get("dreamingStatus") or source.get("dreaming_status") or ""
    ).strip().lower()
    return status, dreaming


# ---------------------------------------------------------------------------
# Subprocess / HTTP seams
# ---------------------------------------------------------------------------

HookRunner = Callable[..., Any]
StatusFetcher = Callable[..., Any]


def _subprocess_hook_runner(
    argv: Sequence[str],
    payload_text: str,
    *,
    timeout: float,
    cwd: Path | None,
    env: Mapping[str, str],
) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        input=payload_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env),
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _urllib_status_fetcher(
    url: str, *, headers: Mapping[str, str], timeout: float
) -> tuple[int, dict[str, Any]]:
    """GET ``url``; ``(http_status, json_body)``; 404 is ``(404, {})``."""

    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}
    try:
        parsed = json.loads(body) if body.strip() else {}
    except json.JSONDecodeError:
        parsed = {}
    return status, parsed if isinstance(parsed, dict) else {}


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@dataclass
class _Counters:
    rounds_claimed: int = 0
    captures: int = 0
    capture_missing: int = 0
    stop_retries: int = 0
    segments_incomplete: int = 0
    dropped_tool_messages: int = 0
    dropped_system_messages: int = 0
    tool_fed: int = 0
    rows_written: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    recall_calls: int = 0
    recall_unavailable: int = 0
    barrier_polls: int = 0
    barrier_waits: int = 0
    barrier_wait_s: float = 0.0
    cap_exceeded: bool = False


_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "stop_retries",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_system_messages",
    "tool_fed",
    "rows_written",
    "hook_calls",
    "hook_failures",
    "recall_calls",
    "search_calls",
    "recall_unavailable",
    "barrier_polls",
    "barrier_waits",
)


class SupermemoryBackend:
    """Per-family Supermemory backend over the official plugin hooks.

    Retention follows ``KEEP_STORE_DEFAULT`` (``harness/run_retention.py``)
    for the local family directory (transcript, seed/fork homes). The
    memories themselves live in the Supermemory account behind the API
    key, in one container per family; this module never deletes them.
    """

    name = "supermemory"

    def __init__(
        self,
        resolved_config: ResolvedSupermemoryConfig,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int,
        top_k: int,
        hook_runner: HookRunner | None = None,
        status_fetcher: StatusFetcher | None = None,
        run_token: str | None = None,
        run_counter: dict[str, Any] | None = None,
        run_lock: threading.Lock | None = None,
        api_key: str | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if budget_tokens <= 0 or top_k <= 0:
            raise SessionActionError("supermemory backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("supermemory backend requires a scenario_id")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = int(budget_tokens)
        # top_k is the canonical host cap; the plugin's own caps (5
        # recall results, maxProfileItems per profile list) are lower,
        # so it never binds. Kept for the shared backend signature.
        self.top_k = int(top_k)
        self._hook_runner = hook_runner
        self._status_fetcher = status_fetcher or _urllib_status_fetcher
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter: dict[str, Any] = (
            run_counter if run_counter is not None else {"rounds": 0}
        )
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self._api_key = api_key
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        self._stats = _Counters()
        self._error: BaseException | None = None
        self._prepared = False
        self._closed = False
        self.hook_records: list[dict[str, Any]] = []
        self._fork_seq = 0
        self._ts_base: float | None = None
        self._ts_tick = 0.0
        self._history_start: float | None = None
        self._history_floor: float | None = None
        self._fork_errors: list[str] = []
        self._last_flush_at: float | None = None
        self._unflushed_rows = 0
        self._document_state: tuple[str, str] = ("", "")

    # -- paths / ids --------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.scenario_id)
        return self.workdir / f"{safe}-{self.run_token}"

    @property
    def _seed_home(self) -> Path:
        return self.family_dir / "home_seed"

    @property
    def _fork_home(self) -> Path:
        return self.family_dir / "home_fork"

    @property
    def _tmp(self) -> Path:
        return self.family_dir / "tmp"

    @property
    def _cwd(self) -> Path:
        return self.family_dir / "cwd"

    @property
    def _transcript_path(self) -> Path:
        return self.family_dir / "transcript.jsonl"

    @property
    def container_tag(self) -> str:
        return supermemory_container_tag(self.run_token, self.scenario_id)

    def _seed_session_id(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", self.scenario_id)
        return f"memroi-sm-{safe}-{self.run_token}-seed"

    def _next_ts(self) -> float:
        if self._ts_base is None:
            self._ts_base = (
                self._history_start if self._history_start is not None else time.time()
            )
        value = self._ts_base + self._ts_tick
        self._ts_tick += 1.0
        if self._history_floor is not None and value <= self._history_floor:
            value = self._history_floor + REAL_TIME_STEP
            self._history_floor = value
        return value

    # -- home --------------------------------------------------------------

    def _plugin_config(self) -> dict[str, Any]:
        config: dict[str, Any] = dict(self.config.plugin_config)
        config["projectContainerTag"] = self.container_tag
        if not self.config.hosted:
            config["baseUrl"] = self.config.base_url
            config["apiVersion"] = self.config.api_version
        return config

    def _hooks_registration(self) -> dict[str, Any]:
        def entry(event: str, key: str) -> list[dict[str, Any]]:
            hook: dict[str, Any] = {
                "type": "command",
                "command": f'node "{self.config.resolved_entrypoint_path(key)}"',
                "timeout": _INSTALLER_TIMEOUTS[event],
            }
            if event == "Stop":
                hook["async"] = True
            return [{"hooks": [hook]}]

        return {
            "hooks": {
                event: entry(event, key) for event, key in _ENTRYPOINT_FOR_EVENT.items()
            }
        }

    def _write_home(self, home: Path) -> None:
        for path, payload in (
            (home / ".codex" / "supermemory.json", self._plugin_config()),
            (home / ".codex" / "hooks.json", self._hooks_registration()),
        ):
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass

    # -- prepare -------------------------------------------------------------

    def _check_pin(self, path: Path, expected: str, label: str) -> None:
        if not path.is_file():
            raise SessionActionError(f"supermemory: {label} is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"supermemory: {label} sha256 mismatch "
                f"(template {expected}, actual {actual}): {path}"
            )

    def prepare(self) -> None:
        """Verify pins + credential, write the seed home, SessionStart once.

        Pin, interpreter and credential problems are configuration errors
        (``SessionActionError``) so the runner aborts before any probe.
        """

        if self._prepared:
            return
        for key in sorted(_ENTRYPOINT_KEYS):
            self._check_pin(
                self.config.resolved_entrypoint_path(key),
                self.config.entrypoint_sha256[key],
                f"plugin entrypoint {key}",
            )
        root = Path(self.config.plugin_root).expanduser()
        self._check_pin(
            root / "package.json", self.config.package_json_sha256, "package.json"
        )
        self._check_pin(
            self.config.resolved_tarball_path(),
            self.config.tarball_sha256,
            "plugin tarball",
        )
        if not self.config.resolved_node_path().is_file():
            raise SessionActionError(
                f"supermemory: node interpreter is missing: {self.config.node}"
            )
        if self._api_key is None:
            self._api_key = resolve_secret(
                self.config.api_key_env,
                self.config.api_key_token_file,
                "Supermemory API key",
            )
        for path in (self.family_dir, self._cwd, self._tmp):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._write_home(self._seed_home)
        if not self._transcript_path.exists():
            meta = session_meta_record(
                self._seed_session_id(), timestamp=self._next_ts(), cwd=str(self._cwd)
            )
            self._transcript_path.write_text(
                json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            try:
                os.chmod(self._transcript_path, 0o600)
            except OSError:
                pass
        self._prepared = True
        self._call_hook(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": self._seed_session_id(),
                "source": "startup",
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
            timeout=self.config.limits.hook_timeout_s,
        )

    # -- hook subprocess -----------------------------------------------------

    def _hook_env(self, home: Path) -> dict[str, str]:
        # Identity isolation: the plugin also reads legacy user tags
        # derived from git email / USER / hostname+username. A per-family
        # identity keeps those tags empty, so recall reads only this
        # family's container (no memories of the key owner leak in).
        identity = f"memroi-{self.run_token}-{self.container_tag}"
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "TMPDIR": str(self._tmp),
            "TZ": "UTC",
            "USER": identity,
            "USERNAME": identity,
            "SUPERMEMORY_USER_TAG": identity,
            "GIT_CONFIG_NOSYSTEM": "1",
            "SUPERMEMORY_CODEX_API_KEY": str(self._api_key or ""),
        }
        if not self.config.hosted:
            env["SUPERMEMORY_API_URL"] = self.config.base_url
            env["SUPERMEMORY_API_VERSION"] = self.config.api_version
        for key in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        for key, value in os.environ.items():
            if key.startswith(_TELEMETRY_ENV_PREFIXES):
                env[key] = value
        return env

    def _argv_for(self, event: str) -> list[str]:
        key = _ENTRYPOINT_FOR_EVENT[event]
        return [
            str(self.config.resolved_node_path()),
            str(self.config.resolved_entrypoint_path(key)),
        ]

    def _call_hook(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        timeout: float,
    ) -> tuple[dict[str, Any], bool]:
        """Run one hook entrypoint; fail-open ``({}, False)`` on any failure."""

        argv = self._argv_for(event)
        payload_text = json.dumps(payload, ensure_ascii=False)
        runner = self._hook_runner or _subprocess_hook_runner
        self._stats.hook_calls += 1
        started = time.perf_counter()
        record: dict[str, Any] = {
            "event": event,
            "payload_digest": hashlib.sha256(payload_text.encode("utf-8")).hexdigest(),
        }
        try:
            exit_code, stdout_text, _stderr = runner(
                argv,
                payload_text,
                timeout=float(timeout),
                cwd=self._cwd,
                env=self._hook_env(home),
            )
        except Exception:
            self._stats.hook_failures += 1
            record.update(
                stdout_digest=hashlib.sha256(b"").hexdigest(),
                exit_code=None,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
            self.hook_records.append(record)
            return {}, False
        record.update(
            stdout_digest=hashlib.sha256((stdout_text or "").encode("utf-8")).hexdigest(),
            exit_code=exit_code,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
        self.hook_records.append(record)
        if exit_code != 0:
            self._stats.hook_failures += 1
            return {}, False
        text = (stdout_text or "").strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            self._stats.hook_failures += 1
            return {}, False
        if not isinstance(parsed, Mapping):
            self._stats.hook_failures += 1
            return {}, False
        return dict(parsed), True

    # -- failure helpers ----------------------------------------------------------

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        self._error = error
        raise error from exc

    def _record_fork_error(self, text: str) -> None:
        self._fork_errors.append(str(text))

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        if self._stats.rounds_claimed >= limits.max_rounds_per_probe:
            self._stats.cap_exceeded = True
            self._fail(
                f"supermemory: round cap per probe reached "
                f"({limits.max_rounds_per_probe}) for scenario {self.scenario_id}"
            )
        with self._run_lock:
            used = int(self._run_counter.get("rounds", 0) or 0)
            if used >= limits.max_rounds_per_run:
                self._stats.cap_exceeded = True
                self._fail(
                    f"supermemory: round cap per run reached "
                    f"({limits.max_rounds_per_run}) at scenario {self.scenario_id}"
                )
            self._run_counter["rounds"] = used + 1
        self._stats.rounds_claimed += 1

    # -- ingest ----------------------------------------------------------------------

    def ingest(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self.ingest_rounds(split_rounds(messages))

    def _normalize_records(self, items: Sequence[Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            if isinstance(item, Mapping):
                records.append(
                    {
                        "round_id": str(
                            item.get("round_id") or f"{self.scenario_id}-r{index + 1}"
                        ),
                        "messages": list(item.get("messages") or []),
                    }
                )
            else:
                records.append(
                    {"round_id": f"{self.scenario_id}-r{index + 1}", "messages": list(item)}
                )
        return records

    def _stop(self, turn_id: str, final_text: str) -> bool:
        """Fire the plugin Stop (flush.js); True when it reports the save.

        The plugin keeps the unsent delta when a save fails (its cursor
        only advances on success), so a retry resends the same rows.
        """

        attempts = self.config.limits.stop_attempts
        for attempt in range(attempts):
            if attempt:
                self._stats.stop_retries += 1
            result, ok = self._call_hook(
                "Stop",
                {
                    "hook_event_name": "Stop",
                    "session_id": self._seed_session_id(),
                    "turn_id": turn_id,
                    "transcript_path": str(self._transcript_path),
                    "last_assistant_message": final_text,
                    "cwd": str(self._cwd),
                },
                home=self._seed_home,
                timeout=self.config.limits.stop_timeout_s,
            )
            if ok and _SAVED_MARKER in _system_message(result):
                self._last_flush_at = self._clock()
                self._unflushed_rows = 0
                return True
        return False

    def ingest_rounds(self, segments: Sequence[Any]) -> dict[str, Any]:
        """Seed planner segments through the plugin Stop hook + barrier."""

        segments = list(segments)
        if self._history_start is None and self._ts_base is None:
            self._history_start = first_segment_timestamp(segments)
        self.prepare()
        records = self._normalize_records(segments)
        captures_before = self._stats.captures
        attempted = 0
        last_turn: tuple[str, str] | None = None
        last_saved = True
        for record in records:
            turn_id = str(record["round_id"])
            rendered = render_codex_rollout(
                record["messages"],
                turn_id=turn_id,
                session_id=self._seed_session_id(),
                base_ts=self._next_ts(),
                floor_ts=self._history_floor,
            )
            if rendered.real_time:
                self._history_floor = rendered.last_ts
            if len(rendered.records) > 1:
                self._ts_tick += float(len(rendered.records) - 1)
            self._stats.dropped_tool_messages += int(rendered.orphan_tool_results)
            self._stats.dropped_system_messages += int(rendered.dropped_system_messages)
            rows = [row for row in rendered.records if row.get("type") != "session_meta"]
            if not rows:
                self._stats.segments_incomplete += 1
                continue
            self._claim_round_slot()
            with self._transcript_path.open("a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._stats.rows_written += len(rows)
            self._stats.tool_fed += count_tool_fed(rows)
            self._unflushed_rows += len(rows)
            if not rendered.final_text:
                # No assistant answer closes this segment: Codex fires no
                # Stop, and the rows ride on the next Stop's delta.
                self._stats.segments_incomplete += 1
                continue
            attempted += 1
            last_turn = (turn_id, rendered.final_text)
            last_saved = self._stop(turn_id, rendered.final_text)
            if last_saved:
                self._stats.captures += 1
            else:
                self._stats.capture_missing += 1
        if last_turn is not None and not last_saved:
            # The plugin left the delta in place; one more Stop of the
            # same turn sends it before the barrier.
            if self._stop(*last_turn):
                self._stats.captures += 1
                self._stats.capture_missing = max(0, self._stats.capture_missing - 1)
        stage_captures = self._stats.captures - captures_before
        if attempted > 0 and stage_captures == 0:
            self._fail(
                f"supermemory: no capture saved for scenario {self.scenario_id} "
                f"(attempted={attempted}, hook_failures={self._stats.hook_failures})"
            )
        if stage_captures > 0:
            self._wait_barrier()
        return self.stats()

    # -- barrier ---------------------------------------------------------------------

    def _document_url(self) -> str:
        namespace = urllib.parse.quote(self.container_tag, safe="")
        doc_id = urllib.parse.quote(self._seed_session_id(), safe="")
        return f"{self.config.base_url}/ns/{namespace}/document/{doc_id}"

    def _fetch_state(self) -> tuple[str, str] | None:
        try:
            http_status, body = self._status_fetcher(
                self._document_url(),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                    "x-sm-source": "codex",
                },
                timeout=self.config.limits.status_timeout_s,
            )
        except Exception:
            return None
        if int(http_status) == 404:
            return ("", "")
        if int(http_status) in (401, 403):
            self._fail(
                f"supermemory: document status refused ({http_status}) for "
                f"scenario {self.scenario_id}; check the API key"
            )
        if int(http_status) >= 400 or not isinstance(body, Mapping):
            return None
        return _document_state(body)

    def _wait_barrier(self) -> None:
        """Wait until the session document is processed and dreamed.

        Supermemory's own consolidation ("dreaming") is the reflection
        stage of this arm: the probe reads only after
        ``system.status == done`` and ``system.dreamingStatus == done``,
        seen on two consecutive polls at least ``settle_s`` after the
        last successful Stop (an append can take a moment to move the
        document out of ``done``).
        """

        limits = self.config.limits
        started = self._clock()
        deadline = started + limits.barrier_timeout_s
        self._stats.barrier_waits += 1
        if self._last_flush_at is not None and limits.settle_s > 0:
            remaining = self._last_flush_at + limits.settle_s - self._clock()
            if remaining > 0:
                self._sleep(remaining)
        consecutive = 0
        last_state: tuple[str, str] = ("", "")
        while True:
            self._stats.barrier_polls += 1
            state = self._fetch_state()
            if state is not None:
                last_state = state
                status, dreaming = state
                if status == _FAILED:
                    self._fail(
                        f"supermemory: document processing failed for scenario "
                        f"{self.scenario_id}"
                    )
                if status == _DONE and dreaming == _DONE:
                    consecutive += 1
                    if consecutive >= 2:
                        break
                else:
                    consecutive = 0
            if self._clock() >= deadline:
                self._document_state = last_state
                self._stats.barrier_wait_s += self._clock() - started
                self._fail(
                    f"supermemory: barrier timeout after {limits.barrier_timeout_s}s "
                    f"for scenario {self.scenario_id} (last status={last_state[0]!r}, "
                    f"dreamingStatus={last_state[1]!r})"
                )
            self._sleep(limits.poll_interval_s)
        self._document_state = last_state
        self._stats.barrier_wait_s += self._clock() - started

    # -- recall ------------------------------------------------------------------

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read through a fresh Codex session (no Stop ever)."""

        self.prepare()
        self._stats.recall_calls += 1
        if probe_id:
            fork_session = f"{probe_id}-{self.run_token}-fork"
            fork_turn = f"{probe_id}-fork"
        else:
            self._fork_seq += 1
            fork_session = f"fork-{self.run_token}-{self._fork_seq}"
            fork_turn = f"fork-{self._fork_seq}"
        label = str(probe_id or fork_session)
        try:
            self._write_home(self._fork_home)
        except Exception as exc:
            text = (
                f"supermemory: fork home creation failed for probe {label}: "
                f"{type(exc).__name__}: {exc}"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text) from exc
        start_result, start_ok = self._call_hook(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": fork_session,
                "source": "startup",
                "cwd": str(self._cwd),
            },
            home=self._fork_home,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not start_ok:
            text = f"supermemory: fork SessionStart failed for probe {label}"
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        prompt_result, prompt_ok = self._call_hook(
            "UserPromptSubmit",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": fork_session,
                "turn_id": fork_turn,
                "prompt": query,
                "cwd": str(self._cwd),
            },
            home=self._fork_home,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not prompt_ok:
            text = f"supermemory: fork UserPromptSubmit failed for probe {label}"
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        profile_block = _extract_additional_context(start_result).strip()
        recall_block = _extract_additional_context(prompt_result).strip()
        start_message = _system_message(start_result)
        recall_message = _system_message(prompt_result)
        unavailable = [
            message
            for message in (start_message, recall_message)
            if "unavailable" in message or "NOT active" in message
        ]
        if "NOT active" in profile_block or "NOT active" in recall_block:
            text = (
                f"supermemory: plugin reports memory not active for probe {label} "
                "(authentication)"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        if unavailable:
            self._stats.recall_unavailable += 1
        if unavailable and not profile_block and not recall_block:
            text = (
                f"supermemory: profile and recall unavailable for probe {label}: "
                f"{unavailable}"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        chunks = [block for block in (profile_block, recall_block) if block]
        packed_text, tokens, _truncated, omitted, selected = pack_complete_context(
            chunks, self.budget_tokens
        )
        item_counts = [count_memory_items(block) for block in chunks]
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": SUPERMEMORY_RENDER_DEVIATION,
            "probe_read_path": "plugin_hook_fork_recall_only",
            "context_limit": "plugin: maxProfileItems per profile list + 5 recall results",
            "returned_count": sum(item_counts),
            "profile_items": count_memory_items(profile_block),
            "recall_items": count_memory_items(recall_block),
            "selected_indices": selected,
            "omitted_count": int(omitted),
            "hook_failures": self._stats.hook_failures,
            "container_tag": self.container_tag,
            "document_status": self._document_state[0],
            "dreaming_status": self._document_state[1],
            "unflushed_rows": int(self._unflushed_rows),
            "plugin_messages": [m for m in (start_message, recall_message) if m],
            "fork_errors": list(self._fork_errors),
        }
        return MemoryContext(
            text=packed_text,
            chunks=[chunks[index] for index in selected],
            tokens=tokens,
            item_count=sum(item_counts[index] for index in selected),
            omitted_count=int(omitted),
            diagnostics=diagnostics,
        )

    # -- stats / close -------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        s = self._stats
        return {
            "scenario_id": self.scenario_id,
            "captures": s.captures,
            "rounds_submitted": s.captures,
            "capture_missing": s.capture_missing,
            "stop_retries": s.stop_retries,
            "segments_incomplete": s.segments_incomplete,
            "dropped_tool_messages": s.dropped_tool_messages,
            "dropped_system_messages": s.dropped_system_messages,
            "tool_fed": s.tool_fed,
            "rows_written": s.rows_written,
            "hook_calls": s.hook_calls,
            "hook_failures": s.hook_failures,
            "recall_calls": s.recall_calls,
            "search_calls": s.recall_calls,
            "recall_unavailable": s.recall_unavailable,
            "barrier_polls": s.barrier_polls,
            "barrier_waits": s.barrier_waits,
            "barrier_wait_s": round(s.barrier_wait_s, 3),
            # Memory processing runs inside Supermemory and is billed to
            # the API key's account; the harness cannot meter it.
            "extraction_calls": 0,
            "extraction_cost_usd": 0.0,
            "metering_complete": False,
            "cap_exceeded": bool(s.cap_exceeded),
            "mcp_tool_calls": 0,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
            "fork_errors": list(self._fork_errors),
            "diagnostics": {
                "fork_errors": list(self._fork_errors),
                "container_tag": self.container_tag,
            },
        }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _STATS_INT_KEYS:
            row[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        row["barrier_wait_s"] = round(
            float(after.get("barrier_wait_s") or 0.0)
            - float(before.get("barrier_wait_s") or 0.0),
            3,
        )
        row["rounds_submitted"] = row["captures"]
        row["extraction_calls"] = 0
        row["extraction_cost_usd"] = 0.0
        row["mcp_tool_calls"] = 0
        row["metering_complete"] = False
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["error"] = after.get("error")
        before_errors = before.get("fork_errors") or []
        after_errors = after.get("fork_errors") or []
        row["fork_errors"] = list(after_errors[len(before_errors) :])
        return row

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._api_key = None
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._error is not None
        )
        if not keep and self.family_dir.exists():
            try:
                resolved = self.family_dir.resolve()
                root = self.workdir.resolve()
                if resolved.is_relative_to(root) and resolved != root:
                    shutil.rmtree(resolved)
            except OSError:
                pass
