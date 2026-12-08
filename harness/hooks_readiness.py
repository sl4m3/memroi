"""Wait for LedgerMind ingestion using only its public client surface.

The spool is observed through the ``drain`` CLI's JSON status line; the runtime is
observed through its HTTP endpoints. No integration internals are imported here.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_CONTROL_INTERVAL_SECONDS = 2.0
_PENDING_FIELDS = ("pending_capture", "ready_delivery", "inflight")


def _load_public_config(config_path: str | Path) -> tuple[str, str]:
    payload = json.loads(Path(config_path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("lifecycle config must be a JSON object")
    endpoint = str(payload.get("endpoint") or "").strip().rstrip("/")
    if not endpoint:
        raise ValueError("lifecycle config requires endpoint")
    token_file = str(payload.get("token_file") or "")
    token = (
        Path(token_file).expanduser().read_text(encoding="utf-8").strip()
        if token_file
        else ""
    )
    return endpoint, token


def _counter(report: Mapping[str, Any], key: str) -> int:
    try:
        return max(int(report.get(key) or 0), 0)
    except (TypeError, ValueError):
        # A malformed counter is not evidence of an empty queue.
        return 1


def _request_json(
    endpoint: str,
    path: str,
    token: str,
    *,
    method: str = "GET",
    body: Mapping[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int | None, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    data: bytes | None = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        endpoint + path, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None, None
    try:
        return 200, json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 200, None


def _activity_quiescent(activity: Any) -> bool:
    if not isinstance(activity, Mapping) or activity.get("quiescent") is not True:
        return False
    try:
        if int(activity.get("pending_writes") or 0) > 0:
            return False
        if int(activity.get("leased_tasks") or 0) > 0:
            return False
        local = activity.get("local")
        if isinstance(local, Mapping):
            if int(local.get("pending_commands") or 0) > 0:
                return False
            if int(local.get("delivering_commands") or 0) > 0:
                return False
        core = activity.get("core")
        if isinstance(core, Mapping):
            if int(core.get("operational_backlog") or 0) > 0:
                return False
            if int(core.get("embedding_backlog") or 0) > 0:
                return False
    except (TypeError, ValueError):
        return False
    return True


def _health_ready(details: Any) -> bool:
    if not isinstance(details, Mapping):
        return False
    if details.get("full_ready") is True:
        return True
    if details.get("readiness_reason") != "control_integrity_not_ready":
        return False
    try:
        if int(details.get("blocking_control_findings") or 0) != 0:
            return False
    except (TypeError, ValueError):
        return False
    components = details.get("components")
    if not isinstance(components, Mapping):
        return False
    object_facet = components.get("object_facet")
    control = components.get("control")
    return (
        isinstance(object_facet, Mapping)
        and object_facet.get("ready") is True
        and isinstance(control, Mapping)
        and control.get("status") == "failed"
    )


def _runtime_ready(endpoint: str, token: str, timeout: float) -> bool:
    status, activity = _request_json(
        endpoint, "/runtime/activity", token, timeout=timeout
    )
    if status != 404 and (status != 200 or not _activity_quiescent(activity)):
        return False
    status, details = _request_json(endpoint, "/health/details", token, timeout=timeout)
    return status == 200 and _health_ready(details)


def _drain_status(command: Sequence[str], timeout: float) -> Mapping[str, Any] | None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        report = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    return report if isinstance(report, Mapping) else None


def wait_for_ingestion(
    config_path: str | Path,
    *,
    timeout_s: float = 1800.0,
    interval_s: float = 0.5,
    stable_checks: int = 4,
    drain_command: Sequence[str] | None = None,
    request_timeout_s: float = 10.0,
) -> None:
    """Block until the drain queue is empty and the runtime reports full readiness.

    ``stable_checks`` consecutive clean observations are required. A positive
    ``failed`` counter is fatal: retrying cannot make a quarantined round valid.
    """
    endpoint, token = _load_public_config(config_path)
    command = (
        list(drain_command)
        if drain_command is not None
        else [
            sys.executable,
            "-m",
            "ledgermind_integrations.cli",
            "drain",
            "--config",
            str(config_path),
        ]
    )
    limit = max(float(timeout_s), 0.0)
    pause = max(float(interval_s), 0.0)
    needed = max(int(stable_checks), 1)
    request_timeout = max(float(request_timeout_s), 0.1)
    deadline = time.monotonic() + limit
    stable = 0
    last_control = 0.0
    last_pending: int | None = None
    last_failed: int | None = None

    while time.monotonic() < deadline:
        remaining = max(deadline - time.monotonic(), 0.0)
        report: Mapping[str, Any] | None
        try:
            report = _drain_status(command, timeout=max(min(remaining, 60.0), 0.1))
        except (subprocess.SubprocessError, OSError):
            report = None
        failed: int | None = None
        pending: int | None = None
        if report is not None:
            failed = _counter(report, "failed")
            if failed > 0:
                raise RuntimeError(f"ledgerMind drain reported failed={failed}")
            pending = sum(_counter(report, field) for field in _PENDING_FIELDS)
        last_pending, last_failed = pending, failed

        ready = pending == 0 and _runtime_ready(endpoint, token, request_timeout)
        if ready:
            stable += 1
        else:
            stable = 0
            now = time.monotonic()
            if now - last_control >= _CONTROL_INTERVAL_SECONDS:
                last_control = now
                _request_json(
                    endpoint,
                    "/maintenance/control",
                    token,
                    method="POST",
                    body={},
                    timeout=request_timeout,
                )
        if stable >= needed:
            return

        if pause:
            time.sleep(min(pause, max(deadline - time.monotonic(), 0.0)))

    raise RuntimeError(
        f"ingestion not ready after {limit:g}s "
        f"(pending={last_pending}, failed={last_failed})"
    )


__all__ = ["wait_for_ingestion"]
