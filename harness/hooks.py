"""External subprocess hooks for the action-task harness.

A hook is an external command (no shell) that receives one JSON payload on
stdin and answers with one JSON object on stdout. The registry file
(``configs/hooks.json`` by default) is referenced from a scenario config via
``hooks_file``; without it this module is never instantiated and the action
loop behaves byte-identically to the legacy path.

Policy summary (plan §6.3):
- ``pre_tool_call`` hooks may ``allow``/``block``; a fail-closed hook error
  also blocks the step (``hook_error``). Observe events always fail open.
- One subprocess per invocation, 5 s default timeout (60 s ceiling),
  64 KiB output cap, ``cwd`` pinned to the repository root, environment
  built from an allowlist (secrets never reach hook processes).
- Hooks are trusted operator code; the output cap is an audit guard, not a
  sandbox.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .session_action_baselines import (
    SessionActionError,
    digest_file,
    digest_json,
    digest_text,
)

ROOT = Path(__file__).resolve().parents[1]

HOOK_EVENTS = (
    "session_start",
    "memory_recalled",
    "pre_tool_call",
    "post_tool_call",
    "provider_error",
    "session_end",
)
TOOL_EVENTS = ("pre_tool_call", "post_tool_call")
OBSERVE_EVENTS = tuple(event for event in HOOK_EVENTS if event != "pre_tool_call")

DEFAULT_HOOK_TIMEOUT_S = 5.0
MAX_HOOK_TIMEOUT_S = 60.0
MAX_HOOK_OUTPUT_BYTES = 64 * 1024
MAX_HOOK_REASON_CHARS = 500
MAX_PROVIDER_ERROR_CHARS = 500

_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR")
_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_ENTRY_KEYS = {"id", "event", "match", "command", "script", "timeout_s", "fail_closed"}
_TOP_KEYS = {"schema_version", "hooks"}


@dataclass(frozen=True)
class HookEntry:
    id: str
    event: str
    match: str
    command: tuple[str, ...]
    script: str | None
    script_sha256: str | None
    timeout_s: float
    fail_closed: bool


@dataclass(frozen=True)
class HookRegistry:
    entries: tuple[HookEntry, ...]
    hooks_file_sha256: str

    def matching(self, event: str, action: str | None = None) -> tuple[HookEntry, ...]:
        result: list[HookEntry] = []
        for entry in self.entries:
            if entry.event != event:
                continue
            if event in TOOL_EVENTS and action is not None:
                if not fnmatch.fnmatchcase(action, entry.match):
                    continue
            result.append(entry)
        return tuple(result)

    def manifest_hooks(self) -> list[dict[str, Any]]:
        return [manifest_hook(entry) for entry in self.entries]


def manifest_hook(entry: HookEntry) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": entry.id,
        "event": entry.event,
        "match": entry.match,
        "command": list(entry.command),
        "timeout_s": entry.timeout_s,
        "fail_closed": entry.fail_closed,
    }
    if entry.script is not None:
        record["script"] = entry.script
    if entry.script_sha256 is not None:
        record["script_sha256"] = entry.script_sha256
    return record


@dataclass(frozen=True)
class PreToolOutcome:
    blocked: bool
    diagnostic_code: str | None  # "hook_blocked" / "hook_error" when blocked
    hook_id: str | None
    reason: str
    error_kind: str | None = None


def _resolve_local_file(ref: str, base_dir: Path) -> Path | None:
    path = Path(ref).expanduser()
    if path.is_absolute():
        return path if path.is_file() else None
    for candidate in (base_dir / path, ROOT / path, Path.cwd() / path):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _has_control_chars(value: str) -> bool:
    return any(ord(char) < 0x20 or ord(char) == 0x7F for char in value)


def load_hook_registry(path: str | Path) -> HookRegistry:
    """Load and validate a hooks registry, failing fast before any run."""

    registry_path = Path(path)
    label = str(registry_path)
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SessionActionError(f"{label}: hooks file is not readable: {exc}") from exc
    except ValueError as exc:
        raise SessionActionError(f"{label}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise SessionActionError(f"{label}: expected a JSON object")
    unknown_top = sorted(set(raw) - _TOP_KEYS)
    if unknown_top:
        raise SessionActionError(f"{label}: unknown top-level keys: {unknown_top}")
    if "schema_version" not in raw:
        raise SessionActionError(f"{label}: schema_version is required")
    version = raw["schema_version"]
    if version != 1 or isinstance(version, bool):
        raise SessionActionError(f"{label}: schema_version must be 1, got {version!r}")
    if "hooks" not in raw:
        raise SessionActionError(f"{label}: hooks is required")
    hooks_raw = raw["hooks"]
    if not isinstance(hooks_raw, list):
        raise SessionActionError(f"{label}: hooks must be a list")

    base_dir = registry_path.resolve().parent
    entries: list[HookEntry] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(hooks_raw):
        where = f"{label}: hooks[{index}]"
        if not isinstance(item, dict):
            raise SessionActionError(f"{where}: expected a JSON object")
        unknown = sorted(set(item) - _ENTRY_KEYS)
        if unknown:
            raise SessionActionError(f"{where}: unknown keys: {unknown}")

        hook_id = item.get("id")
        if not isinstance(hook_id, str) or not _ID_RE.match(hook_id):
            raise SessionActionError(
                f"{where}.id: must match ^[A-Za-z0-9._-]{{1,64}}$, got {hook_id!r}"
            )
        if hook_id in seen_ids:
            raise SessionActionError(f"{where}.id: duplicate hook id {hook_id!r}")
        seen_ids.add(hook_id)

        event = item.get("event")
        if event not in HOOK_EVENTS:
            raise SessionActionError(
                f"{where}.event: unknown event {event!r}; "
                f"allowed events: {', '.join(HOOK_EVENTS)}"
            )

        match = item.get("match", "*")
        if (
            not isinstance(match, str)
            or not match
            or "/" in match
            or _has_control_chars(match)
        ):
            raise SessionActionError(
                f"{where}.match: must be a non-empty glob without '/' or "
                f"control characters, got {match!r}"
            )
        if event not in TOOL_EVENTS and match != "*":
            raise SessionActionError(
                f"{where}.match: matching is not defined for event {event!r}; "
                f"only '*' is allowed, got {match!r}"
            )

        command_raw = item.get("command")
        if isinstance(command_raw, str) or not isinstance(command_raw, (list, tuple)):
            raise SessionActionError(
                f"{where}.command: must be an argv list of strings (no shell), "
                f"got {command_raw!r}"
            )
        if not command_raw or any(
            not isinstance(token, str) or not token for token in command_raw
        ):
            raise SessionActionError(
                f"{where}.command: must be a non-empty argv list of non-empty strings"
            )
        command = tuple(command_raw)

        timeout_raw = item.get("timeout_s", DEFAULT_HOOK_TIMEOUT_S)
        if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
            raise SessionActionError(
                f"{where}.timeout_s: must be a number in (0, {MAX_HOOK_TIMEOUT_S:g}], "
                f"got {timeout_raw!r}"
            )
        timeout_s = float(timeout_raw)
        if not (0 < timeout_s <= MAX_HOOK_TIMEOUT_S):
            raise SessionActionError(
                f"{where}.timeout_s: must be in (0, {MAX_HOOK_TIMEOUT_S:g}], "
                f"got {timeout_raw!r}"
            )

        if "fail_closed" in item:
            fail_closed_raw = item["fail_closed"]
            if not isinstance(fail_closed_raw, bool):
                raise SessionActionError(
                    f"{where}.fail_closed: must be a boolean, got {fail_closed_raw!r}"
                )
            if fail_closed_raw and event != "pre_tool_call":
                raise SessionActionError(
                    f"{where}.fail_closed: fail_closed=true is only meaningful for "
                    f"pre_tool_call, not {event!r}"
                )
            fail_closed = fail_closed_raw
        else:
            fail_closed = event == "pre_tool_call"

        script = item.get("script")
        script_sha256: str | None = None
        resolved_script: Path | None = None
        if script is not None:
            if not isinstance(script, str) or not script.strip():
                raise SessionActionError(
                    f"{where}.script: must be a non-empty string path, got {script!r}"
                )
            resolved_script = _resolve_local_file(script, base_dir)
            if resolved_script is None:
                raise SessionActionError(f"{where}.script: file not found: {script}")
            script_sha256 = digest_file(resolved_script)

        # Digest-pinning rule (plan §4.4): any argv token that resolves to an
        # existing local file must be the declared script of this entry.
        # Relative tokens resolve against the registry dir, the repository
        # root, then the cwd. Absolute tokens count as local files when they
        # live under one of those bases; system interpreters (e.g.
        # /usr/bin/python3) and data paths outside them are exempt.
        for token in command:
            token_path = Path(token).expanduser()
            if token_path.is_absolute():
                if not token_path.is_file():
                    continue
                local_bases = (ROOT, base_dir, Path.cwd().resolve())
                try:
                    token_path.resolve()
                    under_local = any(
                        token_path.resolve().is_relative_to(base)
                        for base in local_bases
                    )
                except (OSError, ValueError):
                    under_local = False
                if not under_local:
                    continue
                resolved_token = token_path.resolve()
            else:
                resolved_token = _resolve_local_file(token, base_dir)
            if resolved_token is None:
                continue
            if (
                resolved_script is not None
                and resolved_token.resolve() == resolved_script.resolve()
            ):
                continue
            raise SessionActionError(
                f"{where}.command: token {token!r} resolves to local file "
                f"{resolved_token}; declare script for digest pinning"
            )

        entries.append(
            HookEntry(
                id=hook_id,
                event=event,
                match=match,
                command=command,
                script=script,
                script_sha256=script_sha256,
                timeout_s=timeout_s,
                fail_closed=fail_closed,
            )
        )
    return HookRegistry(
        entries=tuple(entries),
        hooks_file_sha256=digest_file(registry_path),
    )


def sanitize_reason(value: Any, *, fallback: str = "") -> str:
    text = " ".join(str(value or "").split())[:MAX_HOOK_REASON_CHARS]
    return text or fallback


def _secret_values() -> list[str]:
    values: list[str] = []
    for key, value in os.environ.items():
        upper = key.upper()
        if (
            ("API_KEY" in upper or "TOKEN" in upper or "SECRET" in upper)
            and value
            and len(value) >= 8
        ):
            values.append(value)
    return values


def scrub_secrets(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value
    for secret in _secret_values():
        text = text.replace(secret, "[redacted]")
    return text


class HookDispatcher:
    """Per-probe hook invoker. One instance per probe; the runner creates it."""

    def __init__(
        self,
        registry: HookRegistry,
        *,
        probe_id: str,
        task_id: str,
        arm: str,
        scenario_id: str = "",
    ) -> None:
        self.registry = registry
        self.probe_id = probe_id
        self.task_id = task_id
        self.arm = arm
        self.scenario_id = scenario_id
        self.records: list[dict[str, Any]] = []
        self._next_seq = 0
        self._session_end_emitted = False

    # -- payload construction -------------------------------------------------

    def _payload(
        self,
        entry: HookEntry,
        *,
        event: str,
        seq: int,
        step: int | None,
        action: str | None,
        tool_call_id: str | None,
        fields: Mapping[str, Any],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event": event,
            "schema_version": 1,
            "seq": seq,
            "probe_id": self.probe_id,
            "task_id": self.task_id,
            "arm": self.arm,
            "scenario_id": self.scenario_id,
            "step": step,
            "tool_call_id": tool_call_id,
            "action": action,
        }
        payload.update(dict(fields))
        if event == "provider_error" and isinstance(payload.get("error"), str):
            payload["error"] = scrub_secrets(payload["error"])[
                :MAX_PROVIDER_ERROR_CHARS
            ]
        return payload

    # -- single invocation ----------------------------------------------------

    def _invoke(self, entry: HookEntry, payload: dict[str, Any]) -> dict[str, Any]:
        is_pre = payload["event"] == "pre_tool_call"
        env: dict[str, str] = {}
        for key in _ENV_ALLOWLIST:
            if key in os.environ:
                env[key] = os.environ[key]
        env["MEMROI_HOOK_ID"] = entry.id
        env["MEMROI_HOOK_EVENT"] = entry.event

        input_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        started = time.perf_counter()
        stdout_text = ""
        stderr_text = ""
        exit_code: int | None = None
        error_kind: str | None = None
        try:
            completed = subprocess.run(
                list(entry.command),
                input=input_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=entry.timeout_s,
                shell=False,
                cwd=ROOT,
                env=env,
            )
            exit_code = completed.returncode
            stdout_text = completed.stdout or ""
            stderr_text = completed.stderr or ""
            if exit_code != 0:
                error_kind = "exit_nonzero"
        except subprocess.TimeoutExpired as exc:
            error_kind = "timeout"
            out = exc.stdout or ""
            err = exc.stderr or ""
            stdout_text = (
                out if isinstance(out, str) else out.decode("utf-8", "replace")
            )
            stderr_text = (
                err if isinstance(err, str) else err.decode("utf-8", "replace")
            )
        except OSError:
            error_kind = "spawn_error"
        duration_ms = int(round((time.perf_counter() - started) * 1000))

        output_bytes = len(stdout_text.encode("utf-8", "replace"))
        output: dict[str, Any] | None = None
        returned_decision: Any = None
        decision: str | None = None
        reason: str | None = None

        if error_kind is None and output_bytes > MAX_HOOK_OUTPUT_BYTES:
            error_kind = "output_too_large"

        if error_kind is None:
            if not stdout_text.strip():
                if is_pre:
                    error_kind = "invalid_json"
                else:
                    output = {}
            else:
                try:
                    parsed = json.loads(stdout_text)
                except ValueError:
                    error_kind = "invalid_json"
                    parsed = None
                if error_kind is None:
                    if isinstance(parsed, dict):
                        output = parsed
                    else:
                        error_kind = "invalid_json"

        if output is not None:
            raw_decision = output.get("decision")
            returned_decision = raw_decision if isinstance(raw_decision, str) else None
            if is_pre and error_kind is None:
                if raw_decision not in ("allow", "block"):
                    error_kind = "invalid_decision"
                elif raw_decision == "block":
                    reason = sanitize_reason(
                        output.get("reason"),
                        fallback=f"blocked by hook {entry.id}",
                    )
                else:
                    provided = sanitize_reason(output.get("reason"))
                    reason = provided or None

        status = "ok"
        if error_kind is not None:
            status = "error"
            tail = " ".join(stderr_text.strip().split())[-MAX_HOOK_REASON_CHARS:]
            reason = (error_kind + (f": {tail}" if tail else ""))[
                :MAX_HOOK_REASON_CHARS
            ]
            if is_pre:
                decision = "block" if entry.fail_closed else "allow"
                returned_decision = None
        elif is_pre:
            if returned_decision == "block":
                status = "blocked"
                decision = "block"
            else:
                decision = "allow"
        else:
            decision = None

        if output is not None:
            output_digest: str | None = digest_json(output)
        elif stdout_text:
            output_digest = digest_text(stdout_text)
        else:
            output_digest = None

        record: dict[str, Any] = {
            "seq": payload["seq"],
            "hook_id": entry.id,
            "event": entry.event,
            "probe_id": payload["probe_id"],
            "task_id": payload["task_id"],
            "step": payload.get("step"),
            "action": payload.get("action"),
            "tool_call_id": payload.get("tool_call_id"),
            "match": entry.match,
            "command": list(entry.command),
            "status": status,
            "decision": decision,
            "returned_decision": returned_decision,
            "reason": reason,
            "error_kind": error_kind,
            "exit_code": exit_code,
            "duration_ms": duration_ms,
            "input": payload,
            "input_digest": digest_json(payload),
            "output": output,
            "output_digest": output_digest,
            "output_bytes": output_bytes,
            "stderr_digest": digest_text(stderr_text) if stderr_text else None,
            "stderr_tail": stderr_text[-MAX_HOOK_REASON_CHARS:] if stderr_text else "",
        }
        return record

    # -- public contract used by run_action_probe / the runner ----------------

    def emit(
        self,
        event: str,
        *,
        step: int | None = None,
        action: str | None = None,
        tool_call_id: str | None = None,
        fields: Mapping[str, Any] | None = None,
    ) -> None:
        if event == "session_end":
            if self._session_end_emitted:
                return
            self._session_end_emitted = True
        fields = dict(fields or {})
        match_action = action if event in TOOL_EVENTS else None
        if match_action is None and isinstance(fields.get("action"), str):
            match_action = fields["action"]
        for entry in self.registry.matching(event, match_action):
            seq = self._next_seq
            self._next_seq += 1
            payload = self._payload(
                entry,
                event=event,
                seq=seq,
                step=step,
                action=action if action is not None else fields.get("action"),
                tool_call_id=tool_call_id,
                fields=fields,
            )
            self.records.append(self._invoke(entry, payload))

    def pre_tool_call(
        self,
        *,
        step: int,
        action: str,
        parameters: Mapping[str, Any],
        tool_call_id: str,
        remaining_after: int,
        summary: str,
        recorded_fields: Sequence[str],
    ) -> PreToolOutcome:
        fields: dict[str, Any] = {
            "action": action,
            "parameters": dict(parameters),
            "summary": summary,
            "remaining_after": remaining_after,
            "recorded_fields": sorted(recorded_fields),
        }
        for entry in self.registry.matching("pre_tool_call", action):
            seq = self._next_seq
            self._next_seq += 1
            payload = self._payload(
                entry,
                event="pre_tool_call",
                seq=seq,
                step=step,
                action=action,
                tool_call_id=tool_call_id,
                fields=fields,
            )
            record = self._invoke(entry, payload)
            self.records.append(record)
            if record["status"] == "blocked":
                return PreToolOutcome(
                    blocked=True,
                    diagnostic_code="hook_blocked",
                    hook_id=entry.id,
                    reason=str(record["reason"] or f"blocked by hook {entry.id}"),
                )
            if record["status"] == "error" and entry.fail_closed:
                return PreToolOutcome(
                    blocked=True,
                    diagnostic_code="hook_error",
                    hook_id=entry.id,
                    reason=str(record["error_kind"] or "hook_error"),
                    error_kind=str(record["error_kind"] or "hook_error"),
                )
            # allow, or a fail-open error: the chain continues.
        return PreToolOutcome(
            blocked=False, diagnostic_code=None, hook_id=None, reason=""
        )
