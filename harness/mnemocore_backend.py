"""MnemoCore in-process + read-only MCP memory arm (``mnemocore``).

MnemoCore (``RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory``, MIT,
``dependencies = []``, Python 3.10+ stdlib only) is a local-first, bitemporal,
single-file SQLite memory engine whose coding-agent integration is the
read-only-by-default stdio MCP server ``mnemocore-mcp``
(``mnemocore.mcp.v3_stdio:V3StdioMCPServer``).

The optional dependency ``mnemocore==9.0.0`` is imported lazily, only inside
the production factories. Offline harness runs and unit tests without the
``mnemocore`` extra never import ``mnemocore``; unit tests inject fake
``store_factory`` / ``mcp_factory`` seams.

Upstream evidence (pinned tag ``v9.0.0``, commit
``1651a7dc43a2e218cc669ce8df1c76a2afec7700``):

* **Zero runtime deps & packaging:** ``pyproject.toml:6,11,53``
  (``name = "mnemocore"``, ``requires-python = ">=3.10"``,
  ``dependencies = []``); ``src/mnemocore/_version.py:3`` (``"9.0.0"``).
* **Pure-append ``remember()``:** ``src/mnemocore/agent_memory/sqlite_writes.py:517-760``
  (``remember()`` never auto-supersedes or deduplicates content; only explicit
  ``idempotency_key`` replays return the existing row).
* **Shipped MCP runtime:** ``src/mnemocore/mcp/v3_stdio.py:2255-2289`` wires
  ``AgentMemory.open(...)`` + ``ScopedProjectionStore.for_main_db(...,
  read_only=not allow_write)`` + ``HybridMemoryRuntime(...,
  decay=DecayConfig.kind_aware())``, with ``--admission off`` as server default
  (``v3_stdio.py:3862-3866``), ``enable_ppr=False``, ``embedder=None``,
  ``semantic_weight=0.0`` (``src/mnemocore/hybrid/runtime.py:893-897``),
  ``DecayConfig.kind_aware(min_factor=0.9)``
  (``src/mnemocore/hybrid/retrieval.py:586-591``), date-filter empty-result
  fallback (``_recall_all_dates``, ``runtime.py:1418``), UTC default for Python
  callers (``runtime.py:933``), and ``DEFAULT_MAX_LINEAGE_DEPTH = 16``
  (``src/mnemocore/agent_memory/sqlite_revision.py:60``).
* **Shipped v9.0.0 MCP defaults:**
  ``DEFAULT_TOOL_SET = "core"`` (``v3_stdio.py:255``) exposes the 3 core
  read-only tools when ``allow_write=False, allow_export=False``
  (``memory_search``, ``memory_get``, ``memory_history``; all 11 read-only
  tools remain defined in ``READ_ONLY_TOOL_NAMES`` at ``v3_stdio.py:222``);
  ``DEFAULT_RESPONSE_FORMAT = "compact"`` (``v3_stdio.py:373``);
  ``DEFAULT_MAX_TOTAL_CHARS = 4_000`` with newest-first match-centered excerpts
  (``v3_stdio.py:379``, ``src/mnemocore/hybrid/snippets.py``),
  ``MAX_CALLER_TOTAL_CHARS = 12_000`` clamping caller overrides above
  ``12_000`` or ``0`` (``v3_stdio.py:383, 2869-2883``), and
  ``DEFAULT_GUARANTEE_TOP = 5`` (``v3_stdio.py:385``);
  ``memory_get`` paging at ``DEFAULT_GET_CHARS = 4_000`` or focused passage
  retrieval with ``query`` within ``DEFAULT_FOCUS_CHARS = 3_000``
  (``v3_stdio.py:389, 392, 435``); and ``DEFAULT_LATER_RELATED = 2``
  (``src/mnemocore/hybrid/later.py:43``).
  For compact calls on every listed tool, this in-process adapter calls
  ``await server.render_compact(tool_name, payload)`` (``v3_stdio.py:2578-2595``,
  documented at ``docs/API.md:233-240``) — matching stdio ``handle_message()``
  (``v3_stdio.py:3669-3681``); explicit ``memory_search(..., response_format="full")``
  returns compact JSON matching ``_json_text()`` (``v3_stdio.py:1271-1274``).
* **Content limit:** ``MAX_CONTENT_LENGTH = 100_000``
  (``src/mnemocore/agent_memory/models.py:20``).
* **Standalone MCP-only (no prompt hook):** ``pip install mnemocore`` and
  ``mnemocore-mcp`` run read-only MCP tools without automatic prompt injection.
  Optional client plugins in v9.0.0 additionally wire the experimental
  ``mnemocore recall-hook`` (``docs/CLI.md:221``, ``docs/ROADMAP.md:101``),
  which is off in a plain package/MCP install and not enabled here.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.metadata
import json
import math
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.codex_transcript import as_text, tool_call_parts, tool_result_id
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import (
    CallableMemoryTools,
    DEFAULT_MEMORY_TOOL_MAX_CALLS,
    MemoryContext,
    SessionActionError,
    token_count,
)

MNEMOCORE_PIN = "9.0.0"
MNEMOCORE_TAG = "v9.0.0"
MNEMOCORE_COMMIT = "1651a7dc43a2e218cc669ce8df1c76a2afec7700"
# Shipped ``MAX_CONTENT_LENGTH`` in src/mnemocore/agent_memory/models.py:20.
MNEMOCORE_MAX_CONTENT_CHARS = 100_000
# Python callers default to UTC; CLI defaults to host local time zone.
MNEMOCORE_TIME_ZONE = timezone.utc

MNEMOCORE_RENDER_DEVIATION = (
    "tool-backed MCP-only arm mirroring standalone mnemocore-mcp v9.0.0 "
    "(commit 1651a7dc43a2e218cc669ce8df1c76a2afec7700): "
    "(1) plain pip/mnemocore-mcp installs run read-only MCP tools with no "
    "prompt injection (optional v9.0.0 client plugins additionally wire the "
    "experimental `mnemocore recall-hook`, docs/CLI.md:221, docs/ROADMAP.md:101, "
    "which is off in a plain package/MCP install and not enabled here), so "
    "recall() returns an empty MemoryContext and probes receive mnemocore-mcp's "
    "exact 3 default core read-only tools verbatim from "
    "V3StdioMCPServer(allow_write=False, allow_export=False, time_zone=UTC) "
    "(v3_stdio.py:255, 2255-2289: memory_search, memory_get, memory_history; "
    "compact framed plain text for every tool via render_compact() matching "
    "stdio handle_message() at v3_stdio.py:2578-2595, 3669-3681, "
    "max_total_chars=4000, caller cap 12000, memory_get max_chars=4000 or 3000 "
    "with query, later_related=2, enable_ppr=False, decay min_factor=0.9) via "
    "CallableMemoryTools (max_calls=8); the server's `instructions` text is not "
    "added to the prompt; "
    "(2) tools run in-process in UTC (Python caller default, runtime.py:933) "
    "rather than a separate stdio process in the host local time zone; "
    "(3) during harness ingest, each segment's dialogue and compact tool "
    "events are appended verbatim via SyncAgentMemory.remember(..., "
    "kind='observation') with admission off (v3_stdio.py:3862-3866), zero LLM "
    "extraction, and zero synthetic supersede() calls -- overwritten facts "
    "remain active observations unless superseded by a caller "
    "(sqlite_writes.py:517-760); "
    "(4) real message epoch timestamps (when present) are passed as ISO-8601 "
    "UTC observed_at and valid_from, and omitted on logical-clock families; "
    "(5) embedder=None and semantic_weight=0.0 (shipped defaults, zero LLM "
    "or paid embedding calls; memory_cost_status='not_applicable'); "
    "(6) messages longer than MAX_CONTENT_LENGTH (100,000 chars, models.py:20) "
    "are split sequentially into ordered chunks so no text is silently dropped; "
    "(7) store lifecycle obeys global KEEP_STORE_DEFAULT='always'."
)

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "schema_version",
        "work_dir",
        "tenant_id",
        "user_id",
        "agent_id",
        "language",
        "admission_mode",
        "max_record_chars",
        "limits",
    }
)
_ALLOWED_LIMIT_KEYS = frozenset(
    {
        "max_rounds_per_family",
        "max_rounds_per_run",
        "max_records_per_family",
        "max_records_per_run",
    }
)
_ALLOWED_LANGUAGES = frozenset({"default", "en", "nordic", "no", "sv"})
_ALLOWED_ADMISSION_MODES = frozenset({"off", "content", "strict"})
_SAFE_SCOPE_TOKEN = re.compile(r"^[A-Za-z0-9._-]+$")
_REPO_ROOT = Path(__file__).resolve().parents[1]


def mnemocore_installed_version() -> str:
    """Return installed ``mnemocore`` distribution version, or empty string."""
    try:
        return importlib.metadata.version("mnemocore")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _require_positive_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise SessionActionError(f"mnemocore {field} must be a positive integer")
    return raw


def _require_scope_token(raw: Any, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise SessionActionError(f"mnemocore {field} must be a non-empty string")
    value = raw.strip()
    if not _SAFE_SCOPE_TOKEN.match(value):
        raise SessionActionError(
            f"mnemocore {field} contains invalid characters: {value!r}"
        )
    return value


def _resolve_work_dir(raw: Any) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise SessionActionError("mnemocore work_dir must be a non-empty string")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = _REPO_ROOT / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class ResolvedMnemoCoreConfig:
    """Validated sidecar configuration for the ``mnemocore`` arm."""

    work_dir: Path
    tenant_id: str
    user_id: str
    agent_id: str
    language: str
    admission_mode: str
    max_record_chars: int
    max_rounds_per_family: int
    max_rounds_per_run: int
    max_records_per_family: int
    max_records_per_run: int

    def redacted_dict(self) -> dict[str, Any]:
        """Return digest-safe config dict with no host-specific paths."""
        return {
            "schema_version": 1,
            "pin": MNEMOCORE_PIN,
            "tag": MNEMOCORE_TAG,
            "commit": MNEMOCORE_COMMIT,
            "work_dir": "<work_dir>",
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "language": self.language,
            "admission_mode": self.admission_mode,
            "max_record_chars": self.max_record_chars,
            "embedder": None,
            "semantic_weight": 0.0,
            "decay": "kind_aware",
            "tool_mode": "read_only_mcp",
            "time_zone": str(MNEMOCORE_TIME_ZONE),
            "limits": {
                "max_rounds_per_family": self.max_rounds_per_family,
                "max_rounds_per_run": self.max_rounds_per_run,
                "max_records_per_family": self.max_records_per_family,
                "max_records_per_run": self.max_records_per_run,
            },
        }


def validate_mnemocore_config(raw: Mapping[str, Any]) -> ResolvedMnemoCoreConfig:
    """Validate and resolve a ``configs/mnemocore.json`` sidecar mapping."""
    if not isinstance(raw, Mapping):
        raise SessionActionError("mnemocore config must be a JSON object")
    try:
        expanded = expand_config_env(dict(raw))
    except ConfigEnvError as exc:
        raise SessionActionError(f"mnemocore config env error: {exc}") from exc

    unknown = sorted(set(expanded) - _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise SessionActionError(
            f"mnemocore config contains unknown keys: {', '.join(unknown)}"
        )
    if expanded.get("schema_version") != 1 or isinstance(
        expanded.get("schema_version"), bool
    ):
        raise SessionActionError("mnemocore config schema_version must be 1")

    language = expanded.get("language", "default")
    if not isinstance(language, str) or language not in _ALLOWED_LANGUAGES:
        raise SessionActionError(
            f"mnemocore language must be one of {sorted(_ALLOWED_LANGUAGES)}"
        )
    admission_mode = expanded.get("admission_mode", "off")
    if (
        not isinstance(admission_mode, str)
        or admission_mode not in _ALLOWED_ADMISSION_MODES
    ):
        raise SessionActionError(
            f"mnemocore admission_mode must be one of {sorted(_ALLOWED_ADMISSION_MODES)}"
        )
    max_record_chars = _require_positive_int(
        expanded.get("max_record_chars", MNEMOCORE_MAX_CONTENT_CHARS),
        "max_record_chars",
    )
    if max_record_chars > MNEMOCORE_MAX_CONTENT_CHARS:
        raise SessionActionError(
            f"mnemocore max_record_chars must be <= {MNEMOCORE_MAX_CONTENT_CHARS}"
        )

    limits = expanded.get("limits")
    if not isinstance(limits, Mapping):
        raise SessionActionError("mnemocore config limits must be a JSON object")
    unknown_limits = sorted(set(limits) - _ALLOWED_LIMIT_KEYS)
    if unknown_limits:
        raise SessionActionError(
            f"mnemocore config limits contains unknown keys: {', '.join(unknown_limits)}"
        )

    return ResolvedMnemoCoreConfig(
        work_dir=_resolve_work_dir(expanded.get("work_dir")),
        tenant_id=_require_scope_token(expanded.get("tenant_id", "local"), "tenant_id"),
        user_id=_require_scope_token(expanded.get("user_id", "default"), "user_id"),
        agent_id=_require_scope_token(expanded.get("agent_id", "default"), "agent_id"),
        language=language,
        admission_mode=admission_mode,
        max_record_chars=max_record_chars,
        max_rounds_per_family=_require_positive_int(
            limits.get("max_rounds_per_family"), "limits.max_rounds_per_family"
        ),
        max_rounds_per_run=_require_positive_int(
            limits.get("max_rounds_per_run"), "limits.max_rounds_per_run"
        ),
        max_records_per_family=_require_positive_int(
            limits.get("max_records_per_family"), "limits.max_records_per_family"
        ),
        max_records_per_run=_require_positive_int(
            limits.get("max_records_per_run"), "limits.max_records_per_run"
        ),
    )


def _format_iso_utc(raw_timestamp: Any) -> str | None:
    if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, (int, float)):
        return None
    value = float(raw_timestamp)
    if not math.isfinite(value):
        return None
    try:
        return (
            datetime.fromtimestamp(value, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
    except (OSError, OverflowError, ValueError):
        return None


def _split_bounded(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _render_message(message: Mapping[str, Any]) -> tuple[str, bool, str | None]:
    """Render one transcript message faithfully without LLM distillation.

    Returns ``(rendered_text, is_dialogue, iso_timestamp_or_none)``.
    """
    role = str(message.get("role") or "").strip().lower()
    ts_iso = _format_iso_utc(message.get("timestamp"))
    parts: list[str] = []

    if role in ("user", "assistant", "system"):
        body = as_text(message.get("content")).strip()
        if body:
            parts.append(f"{role}: {body}")
        for call_id, name, args in tool_call_parts(message):
            name = str(name or "").strip()
            call_id = str(call_id or "").strip()
            if isinstance(args, (dict, list)):
                arg_text = json.dumps(args, ensure_ascii=False, sort_keys=True)
            else:
                arg_text = as_text(args).strip()
            label = f"tool_call[{call_id}]" if call_id else "tool_call"
            parts.append(f"{label} {name}: {arg_text}".strip())
        return "\n".join(parts), bool(body), ts_iso

    if role == "tool":
        call_id = tool_result_id(message)
        body = as_text(message.get("content")).strip()
        if not body:
            return "", False, ts_iso
        label = f"tool_result[{call_id}]" if call_id else "tool_result"
        return f"{label}: {body}", False, ts_iso

    body = as_text(message.get("content")).strip()
    if not body:
        return "", False, ts_iso
    prefix = f"{role}: " if role else ""
    return f"{prefix}{body}", False, ts_iso


def _assert_inside_workdir(path: Path, work_dir: Path) -> None:
    resolved_path = path.resolve()
    resolved_root = work_dir.resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise SessionActionError(
            f"Refusing to operate on path outside mnemocore work_dir: {resolved_path}"
        )


class _AsyncMCPBridge:
    """Runs one read-only ``V3StdioMCPServer`` on a dedicated private loop thread."""

    def __init__(self, server_coro_factory: Callable[[], Any]) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="mnemocore-mcp-loop", daemon=True
        )
        self._thread.start()
        self._server: Any = None
        self._closed = False
        try:
            self._server = self._submit(server_coro_factory())
        except BaseException:
            self.close()
            raise

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro: Any) -> Any:
        future: concurrent.futures.Future[Any] = asyncio.run_coroutine_threadsafe(
            coro, self._loop
        )
        return future.result()

    def list_tools(self) -> list[dict[str, Any]]:
        return [dict(defn) for defn in self._server.list_tools()]

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self._submit(self._server.call_tool(name, dict(arguments)))

    def render_compact(self, name: str, payload: Mapping[str, Any]) -> str:
        return self._submit(self._server.render_compact(name, payload))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._server is not None:
                self._submit(self._server.close())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
            if not self._loop.is_running():
                self._loop.close()


def _verify_pinned_mnemocore() -> None:
    installed = mnemocore_installed_version()
    if not installed:
        raise SessionActionError(
            "mnemocore package is not installed; install with pip install '.[mnemocore]'"
        )
    if installed != MNEMOCORE_PIN:
        raise SessionActionError(
            f"mnemocore version mismatch: expected {MNEMOCORE_PIN}, got {installed}"
        )


def _default_store_factory(
    db_path: Path, config: ResolvedMnemoCoreConfig, scenario_id: str
) -> Any:
    """Open MnemoCore ``SyncAgentMemory`` lazily (no top-level import)."""
    _verify_pinned_mnemocore()
    from mnemocore import MemoryScope, SyncAgentMemory

    scope = MemoryScope(
        tenant_id=config.tenant_id,
        user_id=config.user_id,
        agent_id=config.agent_id,
        project_id=scenario_id,
    )
    return SyncAgentMemory.open(db_path, scope=scope)


def _default_mcp_factory(
    db_path: Path, config: ResolvedMnemoCoreConfig, scenario_id: str
) -> _AsyncMCPBridge:
    """Open read-only ``V3StdioMCPServer`` lazily (exact shipped core tools)."""
    _verify_pinned_mnemocore()
    from mnemocore import MemoryScope
    from mnemocore.mcp.v3_stdio import V3StdioMCPServer

    scope = MemoryScope(
        tenant_id=config.tenant_id,
        user_id=config.user_id,
        agent_id=config.agent_id,
        project_id=scenario_id,
    )

    async def _open() -> Any:
        return await V3StdioMCPServer.open(
            db_path,
            scope=scope,
            allow_write=False,
            allow_export=False,
            admission_mode=config.admission_mode,
            language=config.language,
            time_zone=MNEMOCORE_TIME_ZONE,
        )

    return _AsyncMCPBridge(_open)


class MnemoCoreBackend:
    """Continuous-family local MnemoCore arm using shipped read-only MCP tools."""

    name = "mnemocore"

    def __init__(
        self,
        config: ResolvedMnemoCoreConfig,
        *,
        scenario_id: str,
        budget_tokens: int | None = None,
        top_k: int = 8,
        run_token: str = "run",
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        store_factory: Callable[[Path, ResolvedMnemoCoreConfig, str], Any] | None = None,
        mcp_factory: Callable[[Path, ResolvedMnemoCoreConfig, str], Any] | None = None,
    ) -> None:
        self._config = config
        self._scenario_id = str(scenario_id)
        # Accepted for interface parity; memory arms carry no harness cap.
        self._budget_tokens = budget_tokens
        self._top_k = top_k
        self._run_token = str(run_token)
        self._run_counter = run_counter if run_counter is not None else {}
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self._store_factory = store_factory or _default_store_factory
        self._mcp_factory = mcp_factory or _default_mcp_factory

        safe_dir_name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{self._scenario_id}-{self._run_token}")
        self._family_dir = (self._config.work_dir / safe_dir_name).resolve()
        self._db_path = self._family_dir / "mnemocore.db"
        self._store: Any = None
        self._mcp: Any = None
        self._mcp_dirty = True
        self._prepared = False
        self._closed = False
        self._lock = threading.Lock()
        self._seen_round_ids: set[str] = set()
        self._stats: dict[str, Any] = {
            "rounds": 0,
            "messages": 0,
            "dialogue_turns": 0,
            "tool_events": 0,
            "empty_records": 0,
            "records_written": 0,
            "rendered_benchmark_tokens": 0,
            "real_timestamps": 0,
            "logical_reference_times": 0,
            "ingest_duration_ms": 0.0,
            "tool_calls": 0,
            "tool_errors": 0,
            "tool_result_tokens": 0,
            "error": None,
        }

    @property
    def db_path(self) -> Path:
        return self._db_path

    def prepare(self) -> None:
        with self._lock:
            if self._prepared:
                return
            _assert_inside_workdir(self._family_dir, self._config.work_dir)
            self._family_dir.mkdir(parents=True, exist_ok=True)
            self._store = self._store_factory(
                self._db_path, self._config, self._scenario_id
            )
            self._prepared = True
            self._mcp_dirty = True

    def _close_mcp_locked(self) -> None:
        if self._mcp is not None:
            mcp = self._mcp
            self._mcp = None
            mcp.close()

    def _ensure_mcp_locked(self) -> Any:
        if self._closed:
            raise MemoryBackendError("MnemoCoreBackend is closed")
        if self._mcp is None or self._mcp_dirty:
            self._close_mcp_locked()
            self._mcp = self._mcp_factory(
                self._db_path, self._config, self._scenario_id
            )
            self._mcp_dirty = False
        return self._mcp

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._stats["error"] = message

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Append planner segments chronologically via ``remember()`` (no LLM)."""
        if self._closed:
            raise MemoryBackendError("MnemoCoreBackend is closed")
        if not self._prepared or self._store is None:
            raise MemoryBackendError("MnemoCoreBackend.prepare() must run before ingest")
        before = self.stats()
        t0 = time.perf_counter()

        try:
            for segment in segments:
                round_id = str(segment.get("round_id") or "").strip()
                if not round_id:
                    raise MemoryBackendError("mnemocore segment missing round_id")
                part = segment.get("part", "full")
                dedup_key = f"{round_id}#{part}"
                with self._lock:
                    if self._closed:
                        raise MemoryBackendError("MnemoCoreBackend is closed")
                    if dedup_key in self._seen_round_ids:
                        raise MemoryBackendError(
                            f"duplicate mnemocore segment submitted: {dedup_key}"
                        )
                    if self._stats["rounds"] >= self._config.max_rounds_per_family:
                        raise MemoryBackendError(
                            "mnemocore max_rounds_per_family limit reached"
                        )
                    # Close any read-only MCP handle before incrementing run
                    # counters or writing on Windows.
                    self._close_mcp_locked()
                    self._mcp_dirty = True
                with self._run_lock:
                    if (
                        int(self._run_counter.get("rounds") or 0)
                        >= self._config.max_rounds_per_run
                    ):
                        raise MemoryBackendError(
                            "mnemocore max_rounds_per_run limit reached"
                        )
                    self._run_counter["rounds"] = (
                        int(self._run_counter.get("rounds") or 0) + 1
                    )
                try:
                    with self._lock:
                        if self._closed:
                            raise MemoryBackendError("MnemoCoreBackend is closed")
                        if dedup_key in self._seen_round_ids:
                            raise MemoryBackendError(
                                f"duplicate mnemocore segment submitted: {dedup_key}"
                            )
                        self._seen_round_ids.add(dedup_key)
                        self._stats["rounds"] += 1
                except BaseException:
                    with self._run_lock:
                        self._run_counter["rounds"] = max(
                            0, int(self._run_counter.get("rounds") or 0) - 1
                        )
                    raise

                messages = segment.get("messages") or ()
                for msg_index, message in enumerate(messages):
                    with self._lock:
                        self._stats["messages"] += 1
                    text, is_dialogue, ts_iso = _render_message(message)
                    if not text:
                        with self._lock:
                            self._stats["empty_records"] += 1
                        continue
                    with self._lock:
                        if is_dialogue:
                            self._stats["dialogue_turns"] += 1
                        else:
                            self._stats["tool_events"] += 1
                        if ts_iso is not None:
                            self._stats["real_timestamps"] += 1
                        else:
                            self._stats["logical_reference_times"] += 1

                    chunks = _split_bounded(text, self._config.max_record_chars)
                    for chunk_index, chunk in enumerate(chunks):
                        with self._lock:
                            if (
                                self._stats["records_written"]
                                >= self._config.max_records_per_family
                            ):
                                raise MemoryBackendError(
                                    "mnemocore max_records_per_family limit reached"
                                )
                        with self._run_lock:
                            if (
                                int(self._run_counter.get("records") or 0)
                                >= self._config.max_records_per_run
                            ):
                                raise MemoryBackendError(
                                    "mnemocore max_records_per_run limit reached"
                                )
                            self._run_counter["records"] = (
                                int(self._run_counter.get("records") or 0) + 1
                            )

                        idem_key = f"{dedup_key}:{msg_index}:{chunk_index}"
                        metadata: dict[str, Any] = {
                            "source_round_id": round_id,
                            "source_part": str(part),
                            "message_index": msg_index,
                            "role": str(message.get("role") or ""),
                        }
                        if len(chunks) > 1:
                            metadata["chunk_index"] = chunk_index
                            metadata["chunk_count"] = len(chunks)

                        kwargs: dict[str, Any] = {
                            "kind": "observation",
                            "metadata": metadata,
                            "idempotency_key": idem_key,
                        }
                        if ts_iso is not None:
                            kwargs["observed_at"] = ts_iso
                            kwargs["valid_from"] = ts_iso
                        try:
                            self._store.remember(chunk, **kwargs)
                        except BaseException:
                            with self._run_lock:
                                self._run_counter["records"] = max(
                                    0, int(self._run_counter.get("records") or 0) - 1
                                )
                            raise
                        with self._lock:
                            self._stats["records_written"] += 1
                            self._stats["rendered_benchmark_tokens"] += token_count(
                                chunk
                            )
        except MemoryBackendError as exc:
            self._record_error(str(exc))
            raise
        except Exception as exc:
            msg = f"mnemocore ingest failed: {type(exc).__name__}: {exc}"
            self._record_error(msg)
            raise MemoryBackendError(msg) from exc
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._stats["ingest_duration_ms"] = round(
                    float(self._stats["ingest_duration_ms"]) + elapsed_ms, 3
                )
        return self.stats_delta(before)

    def recall(self, query: str) -> MemoryContext:
        """Tool-backed MCP-only arm: no synthetic auto-inject hook."""
        del query
        return MemoryContext(
            diagnostics={
                "backend": self.name,
                "mode": "read_only_mcp_tools",
                "injected": False,
                "budget_tokens": self._budget_tokens,
            }
        )

    def probe_tools(self) -> CallableMemoryTools:
        """Expose ``mnemocore-mcp``'s shipped read-only tools for one probe."""
        if self._closed:
            raise MemoryBackendError("MnemoCoreBackend is closed")
        if not self._prepared:
            raise MemoryBackendError("MnemoCoreBackend.prepare() must run before probe")
        try:
            with self._lock:
                mcp = self._ensure_mcp_locked()
                definitions = mcp.list_tools()
        except MemoryBackendError as exc:
            self._record_error(str(exc))
            raise
        except Exception as exc:
            msg = f"mnemocore read-only MCP open failed: {type(exc).__name__}: {exc}"
            self._record_error(msg)
            raise MemoryBackendError(msg) from exc

        def _call(name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]:
            try:
                with self._lock:
                    active_mcp = self._ensure_mcp_locked()
                payload = active_mcp.call_tool(name, dict(arguments))
                # Match stdio handle_message(): compact framed plain text for
                # every core tool unless memory_search requests "full" JSON
                # (v3_stdio.py:3669-3681, _json_text at 1271-1274).
                if name == "memory_search" and arguments.get("response_format") not in (
                    None,
                    "compact",
                ):
                    text = json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                else:
                    text = active_mcp.render_compact(name, payload)
                with self._lock:
                    self._stats["tool_calls"] += 1
                    self._stats["tool_result_tokens"] += token_count(text)
                return text, False
            except Exception as exc:
                err_text = f"mnemocore tool error ({name}): {type(exc).__name__}: {exc}"
                with self._lock:
                    self._stats["tool_calls"] += 1
                    self._stats["tool_errors"] += 1
                    self._stats["tool_result_tokens"] += token_count(err_text)
                return err_text, True

        return CallableMemoryTools(
            definitions,
            caller=_call,
            max_calls=DEFAULT_MEMORY_TOOL_MAX_CALLS,
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        current = self.stats()
        delta: dict[str, Any] = {}
        for key in (
            "rounds",
            "messages",
            "dialogue_turns",
            "tool_events",
            "empty_records",
            "records_written",
            "rendered_benchmark_tokens",
            "real_timestamps",
            "logical_reference_times",
            "tool_calls",
            "tool_errors",
            "tool_result_tokens",
        ):
            delta[key] = int(current.get(key) or 0) - int(before.get(key) or 0)
        delta["ingest_duration_ms"] = round(
            float(current.get("ingest_duration_ms") or 0.0)
            - float(before.get("ingest_duration_ms") or 0.0),
            3,
        )
        current_error = current.get("error")
        delta["error"] = (
            current_error if current_error != before.get("error") else None
        )
        return delta

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._close_mcp_locked()
            finally:
                if self._store is not None:
                    store = self._store
                    self._store = None
                    store.close()
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._stats.get("error") is not None
        )
        if not keep and self._family_dir.exists():
            _assert_inside_workdir(self._family_dir, self._config.work_dir)
            shutil.rmtree(self._family_dir, ignore_errors=True)
