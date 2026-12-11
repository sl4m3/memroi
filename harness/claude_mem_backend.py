"""claude-mem memory arm (``claude_mem``) through its own Codex hooks.

claude-mem (thedotmack/claude-mem, Apache-2.0, npm ``claude-mem``) is
a persistent-memory plugin for coding agents. For Codex CLI its
installer (``src/services/integrations/CodexCliInstaller.ts``) registers
native Codex hooks from the shipped ``plugin/hooks/codex-hooks.json``;
every hook runs ``node scripts/bun-runner.js scripts/worker-service.cjs
hook codex <event>`` with Codex's hook JSON on stdin, and talks to the
local claude-mem worker (HTTP on loopback, SQLite in the data dir).

What the adapter does, and why it is the product's own path:

- **Pins.** npm ``claude-mem`` 17.3.5. ``configs/claude_mem.json`` pins
  the tarball sha256 and the sha256 of every plugin file the adapter
  runs (worker bundle, bun runner, Codex hook registration). The file
  pins are checked at prepare, so a different build fails there
  instead of silently running; the tarball pin is checked at prepare
  too when the tarball is present at its expected path beside the
  unpacked tree (absent ⇒ recorded in the manifest only, with the
  unpacked files' own pins still enforced).
- **One install per family.** Each scenario family gets its own HOME,
  ``CLAUDE_MEM_DATA_DIR`` and worker port: one local claude-mem install
  per scenario, like one developer machine per project. The worker is
  started with the product's own ``start`` command and stopped at close.
- **Writes** happen only through the shipped hooks, in the order Codex
  fires them for the recorded session: ``SessionStart`` (startup) once
  per family session, ``UserPromptSubmit`` (``session-init``) for each
  user message, ``PostToolUse`` (``observation``) for each recorded tool
  call paired with its recorded result, and ``Stop`` (``summarize``)
  when the assistant ends its turn (an assistant text message with no
  tool calls), with that text as ``last_assistant_message``. claude-mem's
  observer LLM then compresses each tool use into an observation and
  each turn into a summary, inside the worker, with its own prompts.
- **Barrier.** After each stage the adapter waits until the worker's
  ``/api/processing-status`` is idle with an empty queue, the hook spool
  is drained, ``pending_messages`` is empty and (with Chroma on) every
  row is in Chroma, on consecutive polls.
- **Reads.** A probe is a fresh Codex session in the same project: only
  ``SessionStart`` fires and its ``hookSpecificOutput.additionalContext``
  (claude-mem's context index: recent observations, sessions and the
  last summary, under the shipped context settings) is the memory the
  agent sees, packed line by line into the shared memory budget. That
  hook only reads (checked: no row is written).
- **Memory LLM.** ``CLAUDE_MEM_PROVIDER=openai-compatible`` pointed at
  this family's memroi metering route (the run's model and endpoint,
  the run's ``memory_reasoning_effort``). The product's own request
  shape is kept (temperature 0.3, max_tokens 4096, its prompts). It asks
  for streaming first; the metering proxy answers that with HTTP 400
  ("use stream=false") and the product's own fallback resends the same
  request without streaming for the rest of the worker's life.

Deviations, all forced by the benchmark (also listed in the manifest):

- the probe agent's search tools are claude-mem's own MCP server
  (``plugin/scripts/mcp-server.cjs``), started like the plugin's
  ``.mcp.json``, one per family. Only the read-only search tools named
  in ``mcp.tools`` are offered (checked against the server's own
  ``readOnlyHint``), with the server's names, descriptions and input
  schemas; write tools would let one probe change the next probe's
  memory. Their calls do not use the task's action budget and are
  capped per probe. The server's instructions and the plugin's skills
  are not added to the prompt (the search workflow is in the tools'
  own descriptions).
- hooks take no timestamps: claude-mem stamps events with its own clock,
  so dates in the index are run-time dates, not the corpus' dates.
- ``PreToolUse`` (``file-context``) is not fired during replay: it only
  injects file history into a live agent and stores nothing.
- the hook command is the final line of the registered command (the
  ``/bin/sh`` wrapper only locates the plugin under ``~/.claude``).
- Chroma is on, as shipped: the worker runs chroma-mcp locally through
  uvx with its own pins and Chroma's local ONNX embedding model. The
  barrier also waits until Chroma has indexed every row (claude-mem's
  own index-lag rule). The uvx environment and the model are downloaded
  once into a shared cache (``runtime.cache_dir``) before families
  start, so parallel workers do not race on the first download.
- telemetry is off (``DO_NOT_TRACK=1``, ``CLAUDE_MEM_TELEMETRY=0``).

Nothing here talks to a cloud service: the worker is local, and its only
egress is the memroi metering route. Secrets are resolved in memory and
never written to disk or manifests; the worker only ever sees the
route's per-start dummy key.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.codex_transcript import as_text, tool_call_parts, tool_result_id
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError, resolve_secret
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)

CLAUDE_MEM_VERSION = "17.3.5"
CLAUDE_MEM_INGEST_FORMAT = "claude_mem_codex_hooks_v1"
CLAUDE_MEM_RENDER_DEVIATION = (
    "claude-mem: the recorded session is replayed through the shipped Codex "
    "hooks (SessionStart once per family session, UserPromptSubmit per user "
    "message, PostToolUse per recorded tool call with its recorded result, "
    "Stop with the assistant's final text at each turn end); claude-mem's "
    "observer LLM writes observations and summaries itself; hooks take no "
    "timestamps (claude-mem's own clock); probe = fresh session, SessionStart "
    "additionalContext only, plus claude-mem's own read-only MCP search tools"
)

# Plugin files the adapter runs or reads; sha256 pins live in the config.
_PINNED_FILES = (
    "scripts/worker-service.cjs",
    "scripts/bun-runner.js",
    "scripts/mcp-server.cjs",
    "hooks/codex-hooks.json",
)

# The chroma-mcp environment worker-service.cjs 17.3.5 spawns through uvx
# (src/services/sync/ChromaMcpManager.ts). Used only to pre-download that
# environment and Chroma's default ONNX embedding model once per run into
# the shared cache, so families do not race on the first download.
# ``prefetch_chroma`` checks every pin still appears in the pinned worker.
CHROMA_UVX_PINS = (
    "--python",
    "3.13",
    "--with",
    "onnxruntime>=1.20",
    "--with",
    "protobuf<7",
    "--with",
    "chromadb==1.5.9",
    "--with",
    "pydantic<2.14",
    "--exclude-newer",
    "2026-11-25T00:00:00Z",
    "--from",
    "chroma-mcp==0.2.6",
)
_CHROMA_PREFETCH_CODE = (
    "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as D;"
    "D()(['memroi prefetch'])"
)

# Codex hook event -> the ``hook codex <command>`` in codex-hooks.json.
_HOOK_COMMANDS = {
    "SessionStart": "context",
    "UserPromptSubmit": "session-init",
    "PostToolUse": "observation",
    "Stop": "summarize",
}
_COMMAND_RE = re.compile(r"hook codex ([a-z-]+)'?\s*$")

# Settings the harness may set (env overrides of claude-mem settings).
# Anything else in ``settings`` is refused so a config cannot quietly
# change the product.
_ALLOWED_SETTINGS = frozenset({"CLAUDE_MEM_CHROMA_ENABLED"})

# Efforts claude-mem's CLAUDE_MEM_OPENAI_COMPAT_REASONING_EFFORT accepts
# (src/ui/provider-options.ts OPENAI_COMPAT_REASONING_EFFORTS).
_PRODUCT_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOP_KEYS = frozenset(
    {"schema_version", "package", "runtime", "llm", "settings", "limits", "mcp"}
)
_PACKAGE_KEYS = frozenset(
    {"name", "version", "license", "tarball_sha256", "root", "file_sha256"}
)
_RUNTIME_KEYS = frozenset({"node", "uvx", "cache_dir"})
_MCP_KEYS = frozenset(
    {"tools", "max_calls_per_probe", "start_timeout_s", "call_timeout_s"}
)
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
_LIMIT_KEYS = frozenset(
    {
        "max_hook_events_per_family",
        "max_hook_events_per_run",
        "barrier_timeout_s",
        "poll_interval_s",
        "settle_polls",
        "worker_start_timeout_s",
        "status_timeout_s",
    }
)

_PROJECT_DIR_NAME = "workspace"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"claude_mem config: {message}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        raise _fail(f"unknown {label} keys: {extra}")


def _text(value: Any, label: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    return value.strip()


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return int(value)


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(f"{label} must be a positive number")
    return float(value)


@dataclass(frozen=True)
class ResolvedClaudeMemConfig:
    version: str
    license: str
    tarball_sha256: str
    plugin_root: str
    file_sha256: dict[str, str]
    node: str
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    settings: dict[str, str]
    max_hook_events_per_family: int
    max_hook_events_per_run: int
    barrier_timeout_s: float
    poll_interval_s: float
    settle_polls: int
    worker_start_timeout_s: float
    status_timeout_s: float
    uvx: str = "uvx"
    cache_dir: str = ""
    mcp_tools: tuple[str, ...] = ()
    mcp_max_calls_per_probe: int = 8
    mcp_start_timeout_s: float = 30.0
    mcp_call_timeout_s: float = 60.0
    hook_timeouts_s: dict[str, float] = field(default_factory=dict)

    @property
    def chroma_enabled(self) -> bool:
        """claude-mem's default is on; only an explicit ``false`` turns it off."""

        value = self.settings.get("CLAUDE_MEM_CHROMA_ENABLED", "true")
        return value.strip().lower() != "false"

    def redacted_dict(self) -> dict[str, Any]:
        """Digest-safe view: references only, never secret values."""

        return {
            "package": {
                "name": "claude-mem",
                "version": self.version,
                "license": self.license,
                "tarball_sha256": self.tarball_sha256,
                "tarball_path": str(tarball_path_for(self)),
                "file_sha256": dict(sorted(self.file_sha256.items())),
            },
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "settings": dict(sorted(self.settings.items())),
            "chroma_enabled": self.chroma_enabled,
            "mcp": {
                "tools": list(self.mcp_tools),
                "max_calls_per_probe": self.mcp_max_calls_per_probe,
                "start_timeout_s": self.mcp_start_timeout_s,
                "call_timeout_s": self.mcp_call_timeout_s,
            },
            "limits": {
                "max_hook_events_per_family": self.max_hook_events_per_family,
                "max_hook_events_per_run": self.max_hook_events_per_run,
                "barrier_timeout_s": self.barrier_timeout_s,
                "poll_interval_s": self.poll_interval_s,
                "settle_polls": self.settle_polls,
                "worker_start_timeout_s": self.worker_start_timeout_s,
                "status_timeout_s": self.status_timeout_s,
            },
        }


def validate_claude_mem_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> ResolvedClaudeMemConfig:
    """Validate ``configs/claude_mem.json``; ``null`` llm fields take the run's."""

    if not isinstance(raw, Mapping):
        raise _fail("top level must be an object")
    _check_keys(raw, _TOP_KEYS, "top-level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")
    try:
        expanded = expand_config_env(dict(raw), env)
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc

    package = _section(expanded, "package")
    _check_keys(package, _PACKAGE_KEYS, "package")
    if package.get("name") != "claude-mem":
        raise _fail("package.name must be 'claude-mem'")
    version = _text(package.get("version"), "package.version")
    if version != CLAUDE_MEM_VERSION:
        raise _fail(
            f"package.version {version!r} is not the pinned {CLAUDE_MEM_VERSION}"
        )
    tarball_sha256 = str(package.get("tarball_sha256") or "")
    if not _SHA256_RE.match(tarball_sha256):
        raise _fail("package.tarball_sha256 must be a lowercase sha256 hex")
    root = _text(package.get("root"), "package.root")
    assert root is not None
    plugin_root = str(Path(root).expanduser())
    file_pins = package.get("file_sha256")
    if not isinstance(file_pins, Mapping):
        raise _fail("package.file_sha256 must be an object")
    if set(file_pins) != set(_PINNED_FILES):
        raise _fail(f"package.file_sha256 must pin exactly {sorted(_PINNED_FILES)}")
    pins: dict[str, str] = {}
    for name, digest in file_pins.items():
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            raise _fail(f"package.file_sha256[{name!r}] must be a sha256 hex")
        pins[str(name)] = digest

    runtime = _section(expanded, "runtime")
    _check_keys(runtime, _RUNTIME_KEYS, "runtime")
    node = _text(runtime.get("node"), "runtime.node")
    assert node is not None
    uvx = _text(runtime.get("uvx", "uvx"), "runtime.uvx")
    cache_dir = _text(runtime.get("cache_dir"), "runtime.cache_dir")
    assert uvx is not None and cache_dir is not None

    llm = _section(expanded, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    model = _text(llm.get("model"), "llm.model", optional=True) or (
        run_model.strip() if run_model else None
    )
    if not model:
        raise _fail("llm.model is null and the run has no model")
    base_url = _text(llm.get("base_url"), "llm.base_url", optional=True) or (
        run_base_url.strip() if run_base_url else None
    )
    if not base_url:
        raise _fail("llm.base_url is null and the run has no base_url")
    key_env = _text(llm.get("api_key_env"), "llm.api_key_env", optional=True)
    key_file = _text(
        llm.get("api_key_token_file"), "llm.api_key_token_file", optional=True
    )
    if not key_env and not key_file:
        raise _fail("llm needs api_key_env or api_key_token_file")

    settings_raw = expanded.get("settings", {})
    if not isinstance(settings_raw, Mapping):
        raise _fail("settings must be an object")
    _check_keys(settings_raw, _ALLOWED_SETTINGS, "settings")
    settings = {str(k): str(v) for k, v in settings_raw.items()}

    mcp = _section(expanded, "mcp")
    _check_keys(mcp, _MCP_KEYS, "mcp")
    tools_raw = mcp.get("tools")
    if (
        not isinstance(tools_raw, list)
        or not tools_raw
        or not all(isinstance(t, str) and t.strip() for t in tools_raw)
        or len(set(tools_raw)) != len(tools_raw)
    ):
        raise _fail("mcp.tools must be a non-empty list of unique tool names")
    if "finish" in tools_raw:
        raise _fail("mcp.tools must not name the task's finish tool")

    limits = _section(expanded, "limits")
    _check_keys(limits, _LIMIT_KEYS, "limits")
    missing = sorted(_LIMIT_KEYS - set(limits))
    if missing:
        raise _fail(f"limits missing keys: {missing}")

    return ResolvedClaudeMemConfig(
        version=version,
        license=str(package.get("license") or "Apache-2.0"),
        tarball_sha256=tarball_sha256,
        plugin_root=plugin_root,
        file_sha256=pins,
        node=node,
        llm_model=model,
        llm_base_url=base_url.rstrip("/"),
        llm_api_key_env=key_env,
        llm_api_key_token_file=(str(Path(key_file).expanduser()) if key_file else None),
        settings=settings,
        max_hook_events_per_family=_positive_int(
            limits["max_hook_events_per_family"], "limits.max_hook_events_per_family"
        ),
        max_hook_events_per_run=_positive_int(
            limits["max_hook_events_per_run"], "limits.max_hook_events_per_run"
        ),
        barrier_timeout_s=_positive_float(
            limits["barrier_timeout_s"], "limits.barrier_timeout_s"
        ),
        poll_interval_s=_positive_float(
            limits["poll_interval_s"], "limits.poll_interval_s"
        ),
        settle_polls=_positive_int(limits["settle_polls"], "limits.settle_polls"),
        worker_start_timeout_s=_positive_float(
            limits["worker_start_timeout_s"], "limits.worker_start_timeout_s"
        ),
        status_timeout_s=_positive_float(
            limits["status_timeout_s"], "limits.status_timeout_s"
        ),
        uvx=uvx,
        cache_dir=str(Path(cache_dir).expanduser()),
        mcp_tools=tuple(t.strip() for t in tools_raw),
        mcp_max_calls_per_probe=_positive_int(
            mcp.get("max_calls_per_probe"), "mcp.max_calls_per_probe"
        ),
        mcp_start_timeout_s=_positive_float(
            mcp.get("start_timeout_s"), "mcp.start_timeout_s"
        ),
        mcp_call_timeout_s=_positive_float(
            mcp.get("call_timeout_s"), "mcp.call_timeout_s"
        ),
    )


def resolve_claude_mem_secret(resolved: ResolvedClaudeMemConfig) -> str:
    """The upstream LLM key for the metering proxy (never given to claude-mem)."""

    return resolve_secret(
        resolved.llm_api_key_env, resolved.llm_api_key_token_file, "claude_mem llm"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tarball_path_for(resolved: ResolvedClaudeMemConfig) -> Path:
    """Where the pinned npm tarball is expected next to the unpacked tree.

    Canonical layout (see docs/CLAUDE_MEM.md): the tarball sits beside
    the ``package`` directory that holds ``plugin`` — plugin root
    ``<dir>/package/plugin`` ⇒ tarball ``<dir>/claude-mem-<version>.tgz``.
    A custom plugin root without that shape expects the tarball beside
    the root itself.
    """

    root = Path(resolved.plugin_root)
    base = root.parent.parent if root.parent.name == "package" else root.parent
    return base / f"claude-mem-{resolved.version}.tgz"


def verify_plugin_root(resolved: ResolvedClaudeMemConfig) -> dict[str, float]:
    """Check every pinned plugin file; return the shipped hook timeouts (s).

    The timeouts are the ones ``codex-hooks.json`` registers with Codex
    (Codex kills a hook that runs longer), read per event. The npm
    tarball pin is also enforced here when the tarball is present at
    its expected path (``tarball_path_for``): a present-but-wrong
    tarball stops prepare before any worker starts. An absent tarball
    is not an error — the unpacked files carry their own pins below —
    and the pin stays recorded in the manifest either way.
    """

    root = Path(resolved.plugin_root)
    if not root.is_dir():
        raise SessionActionError(
            f"claude_mem: plugin root not found: {root} (unpack the pinned "
            f"claude-mem {resolved.version} npm tarball and point "
            "CLAUDE_MEM_PLUGIN_ROOT at its package/plugin directory)"
        )
    tarball = tarball_path_for(resolved)
    if tarball.is_file():
        actual_tarball = _sha256_file(tarball)
        if actual_tarball != resolved.tarball_sha256:
            raise SessionActionError(
                f"claude_mem: npm tarball {tarball} sha256 {actual_tarball} "
                f"does not match the pin {resolved.tarball_sha256}"
            )
    for name, expected in sorted(resolved.file_sha256.items()):
        path = root / name
        if not path.is_file():
            raise SessionActionError(f"claude_mem: pinned plugin file missing: {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"claude_mem: {name} sha256 {actual} does not match the pin {expected}"
            )
    try:
        registration = json.loads((root / "hooks/codex-hooks.json").read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionActionError(
            f"claude_mem: unreadable codex-hooks.json: {exc}"
        ) from exc
    return parse_hook_timeouts(registration)


def parse_hook_timeouts(registration: Mapping[str, Any]) -> dict[str, float]:
    hooks = registration.get("hooks")
    if not isinstance(hooks, Mapping):
        raise SessionActionError("claude_mem: codex-hooks.json has no hooks object")
    timeouts: dict[str, float] = {}
    for event, command in _HOOK_COMMANDS.items():
        found: float | None = None
        for group in hooks.get(event) or []:
            for hook in (group or {}).get("hooks") or []:
                text = str((hook or {}).get("command") or "")
                match = _COMMAND_RE.search(text)
                if match and match.group(1) == command:
                    found = float(hook.get("timeout") or 0) or None
        if found is None:
            raise SessionActionError(
                f"claude_mem: codex-hooks.json does not register {event} -> "
                f"hook codex {command}"
            )
        timeouts[event] = found
    return timeouts


# ---------------------------------------------------------------------------
# Replay plan: recorded messages -> Codex hook events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HookEvent:
    event: str  # "UserPromptSubmit" | "PostToolUse" | "Stop"
    payload: dict[str, Any]


@dataclass
class ReplayPlan:
    events: list[HookEvent]
    user_prompts: int = 0
    tool_uses: int = 0
    stops: int = 0
    orphan_tool_results: int = 0
    unanswered_tool_calls: int = 0
    skipped_messages: int = 0


def plan_hook_events(
    messages: Sequence[Mapping[str, Any]],
    pending_calls: dict[str, tuple[str, Any]],
) -> ReplayPlan:
    """Map one segment's recorded messages to the hooks Codex would fire.

    ``pending_calls`` carries tool calls whose results have not been
    seen yet across segment boundaries (a mid-round checkpoint can cut
    between a call and its result); it is updated in place.
    """

    plan = ReplayPlan(events=[])
    for message in messages:
        if not isinstance(message, Mapping):
            plan.skipped_messages += 1
            continue
        role = str(message.get("role") or "")
        if role == "user":
            text = as_text(message.get("content")).strip()
            if not text:
                plan.skipped_messages += 1
                continue
            plan.events.append(HookEvent("UserPromptSubmit", {"prompt": text}))
            plan.user_prompts += 1
        elif role == "assistant":
            calls = tool_call_parts(message)
            for call_id, name, arguments in calls:
                if call_id:
                    pending_calls[call_id] = (name, arguments)
                else:
                    plan.unanswered_tool_calls += 1
            text = as_text(message.get("content")).strip()
            if not calls and text:
                # Codex fires Stop when the assistant ends its turn.
                plan.events.append(HookEvent("Stop", {"last_assistant_message": text}))
                plan.stops += 1
            elif not calls:
                plan.skipped_messages += 1
        elif role == "tool":
            call_id = tool_result_id(message)
            pending = pending_calls.pop(call_id, None) if call_id else None
            if pending is None:
                plan.orphan_tool_results += 1
                continue
            name, arguments = pending
            plan.events.append(
                HookEvent(
                    "PostToolUse",
                    {
                        "tool_name": name,
                        "tool_input": arguments,
                        "tool_response": as_text(message.get("content")),
                        "tool_use_id": call_id,
                    },
                )
            )
            plan.tool_uses += 1
        else:
            plan.skipped_messages += 1
    return plan


# ---------------------------------------------------------------------------
# Worker process + hook runner (live) and their test seams
# ---------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


HookRunner = Callable[..., tuple[int, str, str]]
StatusFetcher = Callable[..., dict[str, Any]]


def _subprocess_runner(
    argv: Sequence[str],
    stdin_text: str,
    *,
    timeout: float,
    cwd: Path,
    env: Mapping[str, str],
) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd),
        env=dict(env),
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _http_status_fetcher(url: str, *, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
    parsed = json.loads(body) if body.strip() else {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


# ---------------------------------------------------------------------------
# Chroma runtime (uvx + shared download cache)
# ---------------------------------------------------------------------------


def resolve_uvx(resolved: ResolvedClaudeMemConfig) -> str:
    """Absolute path of the uvx claude-mem should use for chroma-mcp."""

    candidate = os.path.expanduser(resolved.uvx)
    found = shutil.which(candidate)
    if found is None:
        for extra in ("~/.local/bin/uvx", "~/.cargo/bin/uvx"):
            path = os.path.expanduser(extra)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                found = path
                break
    if found is None:
        raise SessionActionError(
            f"claude_mem: uvx not found ({resolved.uvx!r}); Chroma needs uv "
            "(https://docs.astral.sh/uv/) or set CLAUDE_MEM_CHROMA_ENABLED=false"
        )
    return str(Path(found).resolve())


def chroma_cache_paths(resolved: ResolvedClaudeMemConfig) -> dict[str, Path]:
    root = Path(resolved.cache_dir)
    return {
        "root": root,
        "uv": root / "uv",
        "python": root / "python",
        "home": root / "home",
        "chroma": root / "home" / ".cache" / "chroma",
        "model": root
        / "home"
        / ".cache"
        / "chroma"
        / "onnx_models"
        / "all-MiniLM-L6-v2"
        / "onnx",
    }


def chroma_cache_env(resolved: ResolvedClaudeMemConfig) -> dict[str, str]:
    paths = chroma_cache_paths(resolved)
    return {
        "UV_CACHE_DIR": str(paths["uv"]),
        "UV_PYTHON_INSTALL_DIR": str(paths["python"]),
    }


def prefetch_chroma(
    resolved: ResolvedClaudeMemConfig,
    *,
    runner: Callable[..., tuple[int, str, str]] | None = None,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Download claude-mem's chroma-mcp environment and Chroma's default
    embedding model once into the shared cache (local files only).

    Families then reuse the cache: uv's cache is shared through
    ``UV_CACHE_DIR`` and each family's ``~/.cache/chroma`` links to the
    cached model, so twelve parallel workers never race on a first
    download. The uvx pins are checked against the pinned worker bundle.
    """

    if not resolved.chroma_enabled:
        return {"chroma_enabled": False}
    worker = Path(resolved.plugin_root) / "scripts" / "worker-service.cjs"
    try:
        bundle = worker.read_text("utf-8", errors="replace")
    except OSError as exc:
        raise SessionActionError(f"claude_mem: cannot read {worker}: {exc}") from exc
    for pin in CHROMA_UVX_PINS:
        if pin.startswith("--") or pin == "3.13":
            continue
        if pin in bundle:
            continue
        # The bundle builds the chroma-mcp spec as name + "==" + version.
        name, _sep, version = pin.partition("==")
        if not (version and name in bundle and f'"{version}"' in bundle):
            raise SessionActionError(
                f"claude_mem: chroma pin {pin!r} is not in the pinned worker bundle"
            )
    paths = chroma_cache_paths(resolved)
    for key in ("uv", "python", "home"):
        paths[key].mkdir(parents=True, exist_ok=True)
    # Readiness is the completion marker, written only after a full
    # successful prefetch below — a non-empty model dir alone may be
    # the debris of an interrupted download and is not "ready".
    marker = paths["root"] / ".memroi-chroma-prefetch-complete"
    if marker.is_file():
        return {
            "chroma_enabled": True,
            "prefetched": False,
            "cache": str(paths["root"]),
        }
    uvx = resolve_uvx(resolved)
    env: dict[str, str] = {}
    for key in ("PATH", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    env.update(chroma_cache_env(resolved))
    env["HOME"] = str(paths["home"])
    argv = [uvx, *CHROMA_UVX_PINS, "python", "-I", "-c", _CHROMA_PREFETCH_CODE]
    run = runner or _subprocess_runner
    code, _out, err = run(argv, "", timeout=timeout, cwd=paths["home"], env=env)
    if code != 0 or not paths["model"].is_dir() or not any(paths["model"].iterdir()):
        raise SessionActionError(
            f"claude_mem: Chroma prefetch failed (exit {code}): {err.strip()[-400:]}"
        )
    marker_tmp = marker.with_suffix(".tmp")
    marker_tmp.write_text(
        json.dumps(
            {"version": resolved.version, "pins": list(CHROMA_UVX_PINS)},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    marker_tmp.replace(marker)
    return {"chroma_enabled": True, "prefetched": True, "cache": str(paths["root"])}


def _stray_pids(marker: str) -> list[int]:
    """Processes whose command line mentions ``marker`` (Linux /proc)."""

    found: list[int] = []
    me = os.getpid()
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
        except OSError:
            continue
        if marker.encode("utf-8") in cmdline:
            found.append(int(entry.name))
    return found


# ---------------------------------------------------------------------------
# MCP search tools (the plugin's own stdio MCP server)
# ---------------------------------------------------------------------------


class McpStdioClient:
    """Minimal JSON-RPC client for claude-mem's ``scripts/mcp-server.cjs``.

    Same launch as the plugin's ``.mcp.json`` (``node`` running the
    shipped server, cwd = the project), same environment as the worker,
    so the server talks to this family's worker only.
    """

    PROTOCOL_VERSION = "2025-06-18"

    def __init__(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        stderr_path: Path,
        start_timeout_s: float,
        call_timeout_s: float,
    ) -> None:
        self._stderr = open(stderr_path, "ab")  # noqa: SIM115 - closed in close()
        self._proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env=dict(env),
            cwd=str(cwd),
        )
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self._next_id = 0
        self._lock = threading.Lock()
        self.call_timeout_s = call_timeout_s
        init = self.request(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "memroi", "version": "1"},
            },
            timeout=start_timeout_s,
        )
        self.server_info = dict(init.get("serverInfo") or {})
        self.instructions = str(init.get("instructions") or "")
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _read(self) -> None:
        stream = self._proc.stdout
        assert stream is not None
        for line in stream:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, message: Mapping[str, Any]) -> None:
        stdin = self._proc.stdin
        assert stdin is not None
        stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
        stdin.flush()

    def request(
        self, method: str, params: Mapping[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        with self._lock:
            self._next_id += 1
            ident = self._next_id
            try:
                self._send(
                    {"jsonrpc": "2.0", "id": ident, "method": method, "params": params}
                )
            except OSError as exc:
                raise RuntimeError(f"MCP server pipe closed: {exc}") from exc
            deadline = time.monotonic() + (timeout or self.call_timeout_s)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"MCP {method} timed out")
                try:
                    line = self._lines.get(timeout=remaining)
                except queue.Empty as exc:
                    raise TimeoutError(f"MCP {method} timed out") from exc
                if line is None:
                    raise RuntimeError("MCP server exited")
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message, Mapping) or message.get("id") != ident:
                    continue
                if "error" in message:
                    raise RuntimeError(f"MCP {method} error: {message['error']}")
                result = message.get("result")
                return dict(result) if isinstance(result, Mapping) else {}

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            result = self.request("tools/list", params)
            tools.extend(
                dict(t) for t in result.get("tools") or () if isinstance(t, Mapping)
            )
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        return self.request("tools/call", {"name": name, "arguments": dict(arguments)})

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except OSError:
                pass
        try:
            self._stderr.close()
        except OSError:
            pass


def _coerce_argument(value: str, schema: Mapping[str, Any]) -> Any:
    """The probe protocol carries tool arguments as strings; give the MCP
    server the JSON type its own ``inputSchema`` declares."""

    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    text = value.strip()
    if kind == "integer":
        try:
            return int(text)
        except ValueError:
            try:
                return int(float(text))
            except ValueError:
                return value
    if kind == "number":
        try:
            return float(text)
        except ValueError:
            return value
    if kind == "boolean":
        lowered = text.lower()
        if lowered in ("true", "false"):
            return lowered == "true"
        return value
    if kind in ("array", "object"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if kind == "array":
            if not isinstance(parsed, list):
                parsed = [p.strip() for p in text.strip("[]").split(",") if p.strip()]
            items = schema.get("items")
            if isinstance(items, Mapping):
                parsed = [
                    _coerce_argument(item, items) if isinstance(item, str) else item
                    for item in parsed
                ]
            return parsed
        return parsed if isinstance(parsed, dict) else value
    return value


def _mcp_result_text(result: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for item in result.get("content") or ():
        if isinstance(item, Mapping) and item.get("type") == "text":
            parts.append(str(item.get("text") or ""))
        elif isinstance(item, Mapping):
            parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(parts)


class ClaudeMemProbeTools:
    """The memory tools one probe's agent may call (duck-typed seam of
    ``run_action_probe``): ``definitions`` are Chat Completions tools with
    the server's own names, descriptions and input schemas; ``call``
    answers with the server's own text."""

    def __init__(self, backend: ClaudeMemBackend, tools: Sequence[Mapping[str, Any]]):
        self._backend = backend
        self._schemas: dict[str, Mapping[str, Any]] = {}
        self.definitions: list[dict[str, Any]] = []
        for tool in tools:
            name = str(tool["name"])
            schema = tool.get("inputSchema")
            schema = dict(schema) if isinstance(schema, Mapping) else {}
            schema.setdefault("type", "object")
            schema.setdefault("properties", {})
            schema.pop("$schema", None)
            self._schemas[name] = schema
            self.definitions.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(tool.get("description") or ""),
                        "parameters": schema,
                    },
                }
            )
        self.names = frozenset(self._schemas)
        self.max_calls = backend.config.mcp_max_calls_per_probe

    def call(self, name: str, arguments: Mapping[str, str]) -> tuple[str, bool]:
        properties = self._schemas[name].get("properties") or {}
        typed: dict[str, Any] = {}
        for key, value in arguments.items():
            prop = properties.get(key)
            typed[key] = (
                _coerce_argument(value, prop)
                if isinstance(prop, Mapping) and isinstance(value, str)
                else value
            )
        return self._backend.call_mcp_tool(name, typed)

    def note_limit_hit(self) -> None:
        self._backend.note_mcp_limit_hit()


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@dataclass
class _Stats:
    stages: int = 0
    rounds: int = 0
    messages: int = 0
    session_starts: int = 0
    user_prompts: int = 0
    tool_uses: int = 0
    stops: int = 0
    orphan_tool_results: int = 0
    unanswered_tool_calls: int = 0
    skipped_messages: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    probe_reads: int = 0
    barrier_waits: int = 0
    barrier_wait_s_max: float = 0.0
    observations: int = 0
    summaries: int = 0
    observer_calls: int = 0
    observer_prompt_tokens: int = 0
    observer_completion_tokens: int = 0
    observer_cached_tokens: int = 0
    observer_cost_usd: float = 0.0
    rejected_stream_calls: int = 0
    mcp_tool_calls: int = 0
    mcp_tool_errors: int = 0
    mcp_tool_limit_hits: int = 0
    chroma_waits: int = 0
    discarded_observer_inputs: int = 0
    expired_observer_inputs: int = 0
    abandoned_stall_sessions: int = 0
    cap_exceeded: bool = False
    error: str | None = None


_ADDITIVE = (
    "stages",
    "rounds",
    "messages",
    "session_starts",
    "user_prompts",
    "tool_uses",
    "stops",
    "orphan_tool_results",
    "unanswered_tool_calls",
    "skipped_messages",
    "hook_calls",
    "hook_failures",
    "probe_reads",
    "barrier_waits",
    "observer_calls",
    "observer_prompt_tokens",
    "observer_completion_tokens",
    "observer_cached_tokens",
    "rejected_stream_calls",
    "mcp_tool_calls",
    "mcp_tool_errors",
    "mcp_tool_limit_hits",
    "chroma_waits",
    "discarded_observer_inputs",
    "expired_observer_inputs",
    "abandoned_stall_sessions",
)

# Cumulative worker counters on /api/processing-status (claude-mem
# 17.3.5 DataRoutes); growth during a stage is silent partial loss.
_LOSS_COUNTERS = (
    "discardedObserverInputs",
    "expiredObserverInputs",
    "abandonedStallSessions",
)
_LOSS_STAT_FIELDS = {
    "discardedObserverInputs": "discarded_observer_inputs",
    "expiredObserverInputs": "expired_observer_inputs",
    "abandonedStallSessions": "abandoned_stall_sessions",
}


def session_id_for(run_token: str, scenario_id: str, suffix: str) -> str:
    """Deterministic UUID-shaped Codex session id."""

    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"memroi:{run_token}:{scenario_id}:{suffix}")
    )


class ClaudeMemBackend:
    """One local claude-mem install per scenario family.

    ``ingest_rounds`` replays one stage through the Codex hooks and
    returns after the worker has processed everything (the stage
    barrier). ``recall`` opens a fresh Codex session and returns the
    SessionStart context. ``meter`` is this family's metering proxy
    (anything with ``snapshot()``); observer spend settles into the
    run's budget guard after every stage.
    """

    name = "claude_mem"

    def __init__(
        self,
        resolved_config: ResolvedClaudeMemConfig,
        *,
        scenario_id: str,
        budget_tokens: int,
        run_token: str,
        work_root: str | Path,
        llm_base_url: str,
        llm_api_key: str,
        memory_reasoning_effort: str | None = None,
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        guard: Any | None = None,
        meter: Any | None = None,
        hook_runner: HookRunner | None = None,
        status_fetcher: StatusFetcher | None = None,
        worker_launcher: Callable[[ClaudeMemBackend], None] | None = None,
        worker_stopper: Callable[[ClaudeMemBackend], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        port: int | None = None,
        mcp_client_factory: Callable[[ClaudeMemBackend], Any] | None = None,
    ) -> None:
        if budget_tokens <= 0:
            raise SessionActionError("claude_mem backend budget must be positive")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.budget_tokens = int(budget_tokens)
        self.run_token = str(run_token)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", self.scenario_id)
        self.family_dir = Path(work_root) / safe
        self.home = self.family_dir / "home"
        self.data_dir = self.family_dir / "data"
        self.project_dir = self.family_dir / _PROJECT_DIR_NAME
        self.llm_base_url = str(llm_base_url)
        self._llm_api_key = str(llm_api_key)
        self.memory_reasoning_effort = (
            str(memory_reasoning_effort) if memory_reasoning_effort else None
        )
        self._run_counter = run_counter if run_counter is not None else {"events": 0}
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self.guard = guard
        self.meter = meter
        self._hook_runner = hook_runner or _subprocess_runner
        self._status_fetcher = status_fetcher or _http_status_fetcher
        self._worker_launcher = worker_launcher
        self._worker_stopper = worker_stopper
        self._clock = clock
        self._sleep = sleep
        self.port = int(port) if port else 0
        self.hook_timeouts_s: dict[str, float] = dict(resolved_config.hook_timeouts_s)
        self.session_id = session_id_for(self.run_token, self.scenario_id, "seed")
        self._pending_calls: dict[str, tuple[str, Any]] = {}
        self._session_started = False
        self._probe_index = 0
        self._stats = _Stats()
        self._events_claimed = 0
        self._lock = threading.RLock()
        self._prepared = False
        self._closed = False
        self._worker_pid: int | None = None
        self.hook_records: list[dict[str, Any]] = []
        self._mcp_client_factory = mcp_client_factory
        self._mcp: Any | None = None
        self._probe_tools: ClaudeMemProbeTools | None = None
        self._uvx_path: str | None = None

    # -- environment --------------------------------------------------------

    def reasoning_env(self) -> dict[str, str]:
        """How the run's memory effort reaches claude-mem's requests.

        claude-mem's own knob is CLAUDE_MEM_OPENAI_COMPAT_REASONING_EFFORT
        (values it accepts are sent as ``reasoning_effort``). For an
        effort it does not list (e.g. ``minimal``) the product's own
        CLAUDE_MEM_OPENAI_COMPAT_EXTRA_BODY carries ``reasoning_effort``
        with CLAUDE_MEM_OPENAI_COMPAT_REASONING=on (so the product does
        not add ``reasoning:{enabled:false}`` next to it).
        """

        effort = self.memory_reasoning_effort
        if not effort:
            return {}
        if effort in _PRODUCT_EFFORTS:
            return {"CLAUDE_MEM_OPENAI_COMPAT_REASONING_EFFORT": effort}
        return {
            "CLAUDE_MEM_OPENAI_COMPAT_REASONING": "on",
            "CLAUDE_MEM_OPENAI_COMPAT_EXTRA_BODY": json.dumps(
                {"reasoning_effort": effort}, separators=(",", ":")
            ),
        }

    def env(self) -> dict[str, str]:
        """Environment for the worker and every hook of this family."""

        env: dict[str, str] = {}
        for key in ("PATH", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        env.update(
            {
                "HOME": str(self.home),
                "CLAUDE_MEM_DATA_DIR": str(self.data_dir),
                "CLAUDE_MEM_WORKER_HOST": "127.0.0.1",
                "CLAUDE_MEM_WORKER_PORT": str(self.port),
                "CLAUDE_MEM_PROVIDER": "openai-compatible",
                "CLAUDE_MEM_OPENAI_COMPAT_BASE_URL": self.llm_base_url,
                "CLAUDE_MEM_OPENAI_COMPAT_MODEL": self.config.llm_model,
                "CLAUDE_MEM_OPENAI_COMPAT_API_KEY": self._llm_api_key,
                "DO_NOT_TRACK": "1",
                "CLAUDE_MEM_TELEMETRY": "0",
            }
        )
        env.update(self.reasoning_env())
        if self.config.chroma_enabled:
            env.update(chroma_cache_env(self.config))
            if self._uvx_path:
                env["CLAUDE_MEM_CHROMA_UVX_PATH"] = self._uvx_path
        env.update(self.config.settings)
        return env

    def _node_argv(self, *args: str) -> list[str]:
        root = Path(self.config.plugin_root)
        return [
            self.config.node,
            str(root / "scripts/bun-runner.js"),
            str(root / "scripts/worker-service.cjs"),
            *args,
        ]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # -- lifecycle ----------------------------------------------------------

    def prepare(self) -> None:
        with self._lock:
            if self._prepared:
                return
            if not self.hook_timeouts_s:
                self.hook_timeouts_s = verify_plugin_root(self.config)
            for path in (self.home, self.data_dir, self.project_dir):
                path.mkdir(parents=True, exist_ok=True)
            if self.config.chroma_enabled:
                self._prepare_chroma(real=self._worker_launcher is None)
            if not self.port:
                self.port = free_port()
            if self._worker_launcher is not None:
                self._worker_launcher(self)
            else:
                self._start_worker()
            self._prepared = True

    def _prepare_chroma(self, *, real: bool) -> None:
        """Point this family at the shared Chroma download cache."""

        paths = chroma_cache_paths(self.config)
        link = self.home / ".cache" / "chroma"
        link.parent.mkdir(parents=True, exist_ok=True)
        paths["chroma"].mkdir(parents=True, exist_ok=True)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(paths["chroma"], target_is_directory=True)
        if not real:
            return
        self._uvx_path = resolve_uvx(self.config)
        if not paths["model"].is_dir():
            raise SessionActionError(
                "claude_mem: Chroma's embedding model is not in the cache "
                f"({paths['model']}); the runner prefetches it before families start"
            )

    def _start_worker(self) -> None:
        argv = self._node_argv("start")
        try:
            code, _out, err = self._hook_runner(
                argv,
                "",
                timeout=self.config.worker_start_timeout_s,
                cwd=self.project_dir,
                env={**self.env(), "CLAUDE_MEM_CODEX_HOOK": "1"},
            )
        except Exception as exc:
            raise SessionActionError(
                f"claude_mem: worker start failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if code != 0:
            raise SessionActionError(
                f"claude_mem: worker start exited {code} for {self.scenario_id}: "
                f"{err.strip()[:400]}"
            )
        deadline = self._clock() + self.config.worker_start_timeout_s
        while True:
            try:
                health = self._status_fetcher(
                    f"{self.base_url}/api/health", timeout=self.config.status_timeout_s
                )
            except Exception:
                health = {}
            if health.get("status") == "ok" or health.get("ok") is True:
                # Fail closed on the version: /api/health's shape is not
                # pinned by evidence (on /api/stats the version nests
                # under worker.version), so either field may carry it —
                # but one of them must equal the pin. Silence (neither
                # field) and mismatch both stop the start.
                pinned = self.config.version
                reported: list[str] = []
                top_level = health.get("version")
                if isinstance(top_level, str) and top_level:
                    reported.append(top_level)
                worker = health.get("worker")
                if isinstance(worker, Mapping):
                    nested = worker.get("version")
                    if isinstance(nested, str) and nested:
                        reported.append(nested)
                if pinned in reported:
                    break
                raise SessionActionError(
                    f"claude_mem: worker health for {self.scenario_id} does "
                    f"not report pinned version {pinned} "
                    f"(reported: {reported or 'none'})"
                )
            if self._clock() >= deadline:
                raise SessionActionError(
                    f"claude_mem: worker for {self.scenario_id} not healthy after "
                    f"{self.config.worker_start_timeout_s}s"
                )
            self._sleep(min(1.0, self.config.poll_interval_s))
        self._worker_pid = self._read_worker_pid()

    def _read_worker_pid(self) -> int | None:
        try:
            info = json.loads((self.data_dir / "worker.pid").read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        pid = info.get("pid") if isinstance(info, Mapping) else None
        return int(pid) if isinstance(pid, int) and pid > 0 else None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if not self._prepared:
                return
            mcp, self._mcp = self._mcp, None
        if mcp is not None:
            try:
                mcp.close()
            except Exception:
                pass
        if self._worker_stopper is not None:
            self._worker_stopper(self)
            return
        try:
            self._stop_worker()
        finally:
            self._reap_strays()

    def _reap_strays(self) -> None:
        """Stop chroma-mcp processes this family's worker left behind.

        claude-mem may respawn chroma-mcp while it shuts down; those
        children outlive the worker. Only processes whose command line
        names this family's own Chroma data dir are touched.
        """

        if not self.config.chroma_enabled:
            return
        marker = str(self.data_dir / "chroma")
        for pid in _stray_pids(marker):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        # SIGTERM grace, then SIGKILL whatever survived (including
        # respawns during shutdown, caught by the second scan).
        self._sleep(0.5)
        for pid in _stray_pids(marker):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def _stop_worker(self) -> None:
        try:
            self._hook_runner(
                self._node_argv("stop"),
                "",
                timeout=30.0,
                cwd=self.project_dir,
                env={**self.env(), "CLAUDE_MEM_CODEX_HOOK": "1"},
            )
        except Exception:
            pass
        pid = self._worker_pid
        if pid:
            try:
                os.kill(pid, 0)
            except OSError:
                return
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    # -- hooks --------------------------------------------------------------

    def _call_hook(
        self, event: str, payload: Mapping[str, Any], *, session_id: str
    ) -> dict[str, Any]:
        body = {
            "session_id": session_id,
            "hook_event_name": event,
            "cwd": str(self.project_dir),
            **payload,
        }
        text = json.dumps(body, ensure_ascii=False)
        argv = self._node_argv("hook", "codex", _HOOK_COMMANDS[event])
        started = time.perf_counter()
        record: dict[str, Any] = {
            "event": event,
            "payload_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        with self._lock:
            self._stats.hook_calls += 1
        try:
            code, out, _err = self._hook_runner(
                argv,
                text,
                timeout=float(self.hook_timeouts_s.get(event) or 60.0),
                cwd=self.project_dir,
                env={**self.env(), "CLAUDE_MEM_CODEX_HOOK": "1"},
            )
        except Exception as exc:
            with self._lock:
                self._stats.hook_failures += 1
            record.update(exit_code=None, error=type(exc).__name__)
            self.hook_records.append(record)
            raise MemoryBackendError(
                f"claude_mem: {event} hook failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        record.update(
            exit_code=code,
            stdout_sha256=hashlib.sha256((out or "").encode("utf-8")).hexdigest(),
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
        self.hook_records.append(record)
        if code != 0:
            with self._lock:
                self._stats.hook_failures += 1
            raise MemoryBackendError(
                f"claude_mem: {event} hook exited {code} for {self.scenario_id}"
            )
        stripped = (out or "").strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            with self._lock:
                self._stats.hook_failures += 1
            raise MemoryBackendError(
                f"claude_mem: {event} hook printed non-JSON for {self.scenario_id}"
            ) from exc
        return dict(parsed) if isinstance(parsed, Mapping) else {}

    def _claim_event(self) -> None:
        cfg = self.config
        with self._lock:
            if self._events_claimed >= cfg.max_hook_events_per_family:
                self._stats.cap_exceeded = True
                raise self._error(
                    f"claude_mem: hook event cap per family reached "
                    f"({cfg.max_hook_events_per_family}) at {self.scenario_id}"
                )
        with self._run_lock:
            used = int(self._run_counter.get("events", 0) or 0)
            if used >= cfg.max_hook_events_per_run:
                with self._lock:
                    self._stats.cap_exceeded = True
                raise self._error(
                    f"claude_mem: hook event cap per run reached "
                    f"({cfg.max_hook_events_per_run})"
                )
            self._run_counter["events"] = used + 1
        with self._lock:
            self._events_claimed += 1
        if self.guard is not None:
            check = getattr(self.guard, "check", None)
            if callable(check):
                try:
                    check()
                except Exception as exc:
                    raise self._error(
                        f"claude_mem: budget guard stopped replay for "
                        f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                        exc,
                    ) from exc

    def _reserve_stage(self) -> None:
        """One guard call slot per replayed stage (planned in run())."""

        if self.guard is None:
            return
        try:
            self.guard.reserve()
        except Exception as exc:
            raise self._error(
                f"claude_mem: budget guard rejected a stage for "
                f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                exc,
            ) from exc

    def _error(
        self, message: str, exc: BaseException | None = None
    ) -> MemoryBackendError:
        with self._lock:
            self._stats.error = message
        error = MemoryBackendError(message)
        if exc is not None:
            error.__cause__ = exc
        return error

    # -- metering -----------------------------------------------------------

    def _meter_snapshot(self) -> dict[str, Any]:
        if self.meter is None:
            return {}
        return dict(self.meter.snapshot())

    def _settle(self, before: Mapping[str, Any]) -> float:
        after = self._meter_snapshot()
        if not after:
            return 0.0

        def diff(key: str) -> float:
            return float(after.get(key) or 0) - float(before.get(key) or 0)

        cost = max(0.0, diff("llm_cost_usd"))
        with self._lock:
            s = self._stats
            s.observer_calls += int(diff("llm_calls"))
            s.observer_prompt_tokens += int(diff("llm_prompt_tokens"))
            s.observer_completion_tokens += int(diff("llm_completion_tokens"))
            s.observer_cached_tokens += int(diff("llm_cached_tokens"))
            s.observer_cost_usd += cost
            s.rejected_stream_calls += int(diff("rejected_stream_calls"))
        if cost > 0 and self.guard is not None:
            self.guard.record_cost(cost)
        return cost

    # -- barrier ------------------------------------------------------------

    def _db_counts(self) -> dict[str, int]:
        path = self.data_dir / "claude-mem.db"
        if not path.is_file():
            return {}
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        except sqlite3.Error:
            return {}
        try:
            counts: dict[str, int] = {}
            for table in (
                "observations",
                "session_summaries",
                "pending_messages",
                "sdk_sessions",
            ):
                try:
                    row = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
                except sqlite3.Error:
                    continue
                counts[table] = int(row[0]) if row else 0
            return counts
        finally:
            conn.close()

    def _spool_files(self) -> int:
        spool = self.data_dir / "state" / "hook-spool"
        if not spool.is_dir():
            return 0
        return sum(1 for item in spool.iterdir() if item.is_file())

    def _idle_now(self) -> bool:
        try:
            status = self._status_fetcher(
                f"{self.base_url}/api/processing-status",
                timeout=self.config.status_timeout_s,
            )
        except Exception:
            return False
        if status.get("isProcessing") or int(status.get("queueDepth") or 0) > 0:
            return False
        if int(status.get("parkedSessions") or 0) > 0:
            return False
        if self._spool_files() > 0:
            return False
        counts = self._db_counts()
        if int(counts.get("pending_messages", 0)) != 0:
            return False
        if self.config.chroma_enabled and self._chroma_lag() > 0:
            with self._lock:
                self._stats.chroma_waits += 1
            return False
        return True

    def _chroma_lag(self) -> int:
        """Rows not yet in Chroma, counted the way claude-mem's own
        ``ChromaSync.getIndexLag`` does: per project, rows above the
        watermark in ``chroma-sync-state.json`` plus its pending ids."""

        db = self.data_dir / "claude-mem.db"
        if not db.is_file():
            return 0
        try:
            state = json.loads(
                (self.data_dir / "chroma-sync-state.json").read_text("utf-8")
            )
        except (OSError, json.JSONDecodeError):
            state = {}
        state = state if isinstance(state, Mapping) else {}
        queries = {
            "observations": (
                "SELECT id FROM observations WHERE project = ?",
                "SELECT DISTINCT project FROM observations",
            ),
            "summaries": (
                "SELECT id FROM session_summaries WHERE project = ?",
                "SELECT DISTINCT project FROM session_summaries",
            ),
            "prompts": (
                "SELECT up.id FROM user_prompts up JOIN sdk_sessions s "
                "ON up.session_db_id = s.id WHERE s.project = ?",
                "SELECT DISTINCT s.project FROM user_prompts up JOIN sdk_sessions s "
                "ON up.session_db_id = s.id",
            ),
        }
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5.0)
        except sqlite3.Error:
            return 1
        try:
            behind = 0
            for kind, (rows_sql, projects_sql) in queries.items():
                try:
                    projects = [r[0] for r in conn.execute(projects_sql).fetchall()]
                except sqlite3.Error:
                    # Fail closed: an unreadable kind is busy, never
                    # silently drained (the lag would be undercounted).
                    return 1
                for project in projects:
                    marks = state.get(project)
                    marks = marks if isinstance(marks, Mapping) else {}
                    watermark = (
                        0 if marks.get("rebuildPending") else int(marks.get(kind) or 0)
                    )
                    pending = set()
                    for key in ("pending", "fragmentReconciliation"):
                        group = marks.get(key)
                        if isinstance(group, Mapping):
                            pending.update(
                                int(i)
                                for i in group.get(kind) or ()
                                if isinstance(i, int)
                            )
                    ids = [
                        int(r[0]) for r in conn.execute(rows_sql, (project,)).fetchall()
                    ]
                    behind += sum(1 for i in ids if i > watermark or i in pending)
            return behind
        except sqlite3.Error:
            return 1
        finally:
            conn.close()

    def _loss_snapshot(self) -> dict[str, int] | None:
        """Cumulative loss counters from /api/processing-status, if readable."""

        try:
            status = self._status_fetcher(
                f"{self.base_url}/api/processing-status",
                timeout=self.config.status_timeout_s,
            )
        except Exception:
            return None
        if not isinstance(status, Mapping):
            return None
        counters: dict[str, int] = {}
        for key in _LOSS_COUNTERS:
            try:
                counters[key] = int(status.get(key) or 0)
            except (TypeError, ValueError):
                counters[key] = 0
        return counters

    def _wait_barrier(self, loss_before: Mapping[str, int] | None = None) -> None:
        cfg = self.config
        started = self._clock()
        deadline = started + cfg.barrier_timeout_s
        idle_polls = 0
        while True:
            if self._idle_now():
                idle_polls += 1
                if idle_polls >= cfg.settle_polls:
                    break
            else:
                idle_polls = 0
            if self._clock() >= deadline:
                raise self._error(
                    f"claude_mem: worker for {self.scenario_id} still busy after "
                    f"{cfg.barrier_timeout_s}s (stage barrier)"
                )
            self._sleep(cfg.poll_interval_s)
        if loss_before is not None:
            loss_after = self._loss_snapshot()
            if loss_after is not None:
                grown = {
                    key: loss_after[key] - int(loss_before.get(key) or 0)
                    for key in _LOSS_COUNTERS
                    if loss_after[key] > int(loss_before.get(key) or 0)
                }
                with self._lock:
                    for key, delta in grown.items():
                        field = _LOSS_STAT_FIELDS[key]
                        setattr(
                            self._stats, field, int(getattr(self._stats, field)) + delta
                        )
                if grown:
                    detail = ", ".join(
                        f"{key} +{delta}" for key, delta in sorted(grown.items())
                    )
                    raise self._error(
                        f"claude_mem: observer inputs lost during the stage "
                        f"for {self.scenario_id} ({detail}); a partially "
                        f"lost stage is not drained"
                    )
        waited = self._clock() - started
        counts = self._db_counts()
        with self._lock:
            s = self._stats
            s.barrier_waits += 1
            s.barrier_wait_s_max = max(s.barrier_wait_s_max, waited)
            s.observations = int(counts.get("observations", s.observations))
            s.summaries = int(counts.get("session_summaries", s.summaries))

    # -- ingest -------------------------------------------------------------

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Replay one stage through the Codex hooks, then wait (barrier)."""

        self.prepare()
        before = self._meter_snapshot()
        loss_before = self._loss_snapshot()
        fired = 0
        try:
            self._reserve_stage()
            if not self._session_started:
                self._claim_event()
                self._call_hook(
                    "SessionStart", {"source": "startup"}, session_id=self.session_id
                )
                self._session_started = True
                with self._lock:
                    self._stats.session_starts += 1
            for record in segments:
                messages = list(record.get("messages") or [])
                plan = plan_hook_events(messages, self._pending_calls)
                with self._lock:
                    s = self._stats
                    s.rounds += 1
                    s.messages += len(messages)
                    s.orphan_tool_results += plan.orphan_tool_results
                    s.unanswered_tool_calls += plan.unanswered_tool_calls
                    s.skipped_messages += plan.skipped_messages
                turn_id = str(record.get("round_id") or "")
                for item in plan.events:
                    self._claim_event()
                    payload = dict(item.payload)
                    if (
                        item.event in ("UserPromptSubmit", "Stop", "PostToolUse")
                        and turn_id
                    ):
                        payload["turn_id"] = turn_id
                    self._call_hook(item.event, payload, session_id=self.session_id)
                    fired += 1
                    with self._lock:
                        s = self._stats
                        if item.event == "UserPromptSubmit":
                            s.user_prompts += 1
                        elif item.event == "PostToolUse":
                            s.tool_uses += 1
                        elif item.event == "Stop":
                            s.stops += 1
            if fired:
                self._wait_barrier(loss_before)
        except MemoryBackendError as exc:
            self._settle(before)
            with self._lock:
                if self._stats.error is None:
                    self._stats.error = str(exc)
            raise
        self._settle(before)
        with self._lock:
            self._stats.stages += 1
            calls = self._stats.observer_calls
            tool_uses = self._stats.tool_uses
        if self.meter is not None and tool_uses > 0 and calls == 0:
            raise self._error(
                f"claude_mem: {tool_uses} tool use(s) replayed for {self.scenario_id} "
                "but the metering proxy saw no observer call; refusing unmetered memory"
            )
        return {"hook_events": fired}

    # -- recall -------------------------------------------------------------

    def recall(self, query: str) -> MemoryContext:
        """A fresh Codex session: SessionStart context only (read-only).

        ``query`` is unused on purpose: claude-mem's SessionStart index
        does not depend on a query, and under the shipped defaults
        (semantic injection off) UserPromptSubmit returns no context
        while it would store the probe question in the family's memory.
        """

        del query
        self.prepare()
        with self._lock:
            self._probe_index += 1
            index = self._probe_index
        probe_session = session_id_for(
            self.run_token, self.scenario_id, f"probe-{index}"
        )
        before = self._meter_snapshot()
        counts_before = self._db_counts()
        started = time.perf_counter()
        try:
            result = self._call_hook(
                "SessionStart", {"source": "startup"}, session_id=probe_session
            )
        finally:
            self._settle(before)
        duration = (time.perf_counter() - started) * 1000.0
        counts_after = self._db_counts()
        output = result.get("hookSpecificOutput")
        context = ""
        if isinstance(output, Mapping):
            context = str(output.get("additionalContext") or "")
        with self._lock:
            self._stats.probe_reads += 1
        lines = [line for line in context.splitlines()]
        items = [line for line in lines if line.strip()] if context.strip() else []
        text, tokens, truncated, omitted, selected = pack_complete_context(
            items, self.budget_tokens, min_items=0, separator="\n"
        )
        while selected and tokens > self.budget_tokens:
            # separators can add a token or two past the per-line count
            selected = selected[:-1]
            omitted += 1
            truncated = True
            text = "\n".join(items[i] for i in selected)
            tokens = token_count(text)
        kept = [items[i] for i in selected]
        return MemoryContext(
            text=text,
            chunks=kept,
            tokens=tokens,
            item_count=len(kept),
            omitted_count=omitted,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "deviation": CLAUDE_MEM_RENDER_DEVIATION,
                "probe_session": probe_session,
                "context_tokens_raw": token_count(context) if context else 0,
                "lines_returned": len(items),
                "lines_kept": len(kept),
                "omitted_count": omitted,
                "truncated": truncated,
                # Vacuous {} == {} (no DB, or no readable tables) is NOT
                # read-only evidence: require actual counted rows.
                "read_only": bool(counts_before) and counts_before == counts_after,
                "db_counts": counts_after,
                "duration_ms": round(duration, 3),
            },
        )

    # -- MCP search tools ---------------------------------------------------

    def _start_mcp(self) -> Any:
        if self._mcp_client_factory is not None:
            return self._mcp_client_factory(self)
        root = Path(self.config.plugin_root)
        return McpStdioClient(
            [self.config.node, str(root / "scripts" / "mcp-server.cjs")],
            env=self.env(),
            cwd=self.project_dir,
            stderr_path=self.data_dir / "memroi-mcp-server.stderr.log",
            start_timeout_s=self.config.mcp_start_timeout_s,
            call_timeout_s=self.config.mcp_call_timeout_s,
        )

    def probe_tools(self) -> ClaudeMemProbeTools:
        """The configured read-only search tools, as the server lists them.

        One MCP server per family, started on first use and reused by
        every probe (the tools only read). Every configured tool must be
        advertised by the pinned server with ``readOnlyHint: true``.
        """

        self.prepare()
        with self._lock:
            if self._probe_tools is not None:
                return self._probe_tools
            try:
                client = self._mcp or self._start_mcp()
                self._mcp = client
                listed = {str(t.get("name")): t for t in client.list_tools()}
            except Exception as exc:
                raise self._error(
                    f"claude_mem: MCP server for {self.scenario_id} failed: "
                    f"{type(exc).__name__}: {exc}",
                    exc,
                ) from exc
            chosen: list[Mapping[str, Any]] = []
            for name in self.config.mcp_tools:
                tool = listed.get(name)
                if tool is None:
                    raise self._error(
                        f"claude_mem: MCP server does not offer tool {name!r} "
                        f"(offers {sorted(listed)})"
                    )
                annotations = tool.get("annotations")
                if not (
                    isinstance(annotations, Mapping)
                    and annotations.get("readOnlyHint") is True
                ):
                    raise self._error(
                        f"claude_mem: MCP tool {name!r} is not marked read-only"
                    )
                chosen.append(tool)
            self._probe_tools = ClaudeMemProbeTools(self, chosen)
            return self._probe_tools

    def call_mcp_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> tuple[str, bool]:
        client = self._mcp
        if client is None:
            raise self._error(
                f"claude_mem: MCP server for {self.scenario_id} is not running"
            )
        try:
            result = client.call_tool(name, arguments)
        except Exception as exc:
            raise self._error(
                f"claude_mem: MCP {name} failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}",
                exc,
            ) from exc
        is_error = bool(result.get("isError"))
        with self._lock:
            self._stats.mcp_tool_calls += 1
            if is_error:
                self._stats.mcp_tool_errors += 1
        return _mcp_result_text(result), is_error

    def note_mcp_limit_hit(self) -> None:
        with self._lock:
            self._stats.mcp_tool_limit_hits += 1

    # -- stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            row = dict(self._stats.__dict__)
        row["scenario_id"] = self.scenario_id
        row["metering_complete"] = self.meter is not None
        return row

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        delta: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _ADDITIVE:
            delta[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        delta["observer_cost_usd"] = float(
            after.get("observer_cost_usd") or 0.0
        ) - float(before.get("observer_cost_usd") or 0.0)
        delta["observations"] = int(after.get("observations") or 0)
        delta["summaries"] = int(after.get("summaries") or 0)
        delta["barrier_wait_s_max"] = after.get("barrier_wait_s_max", 0.0)
        delta["cap_exceeded"] = bool(after.get("cap_exceeded"))
        delta["error"] = after.get("error")
        delta["metering_complete"] = bool(after.get("metering_complete"))
        return delta


__all__ = [
    "CHROMA_UVX_PINS",
    "CLAUDE_MEM_INGEST_FORMAT",
    "CLAUDE_MEM_RENDER_DEVIATION",
    "CLAUDE_MEM_VERSION",
    "ClaudeMemBackend",
    "ClaudeMemProbeTools",
    "McpStdioClient",
    "HookEvent",
    "ReplayPlan",
    "ResolvedClaudeMemConfig",
    "parse_hook_timeouts",
    "plan_hook_events",
    "prefetch_chroma",
    "resolve_claude_mem_secret",
    "session_id_for",
    "tarball_path_for",
    "validate_claude_mem_config",
    "verify_plugin_root",
]
