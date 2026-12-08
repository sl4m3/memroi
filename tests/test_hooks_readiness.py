"""Offline tests for the public LedgerMind ingestion-readiness helper."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.hooks_readiness import wait_for_ingestion  # noqa: E402


class _State:
    def __init__(self) -> None:
        self.activity: dict[str, Any] = {
            "quiescent": True,
            "pending_writes": 0,
            "leased_tasks": 0,
            "local": {"pending_commands": 0, "delivering_commands": 0},
            "core": {"operational_backlog": 0, "embedding_backlog": 0},
        }
        self.details: dict[str, Any] = {"full_ready": True}
        self.seen: list[tuple[str, str, str | None]] = []
        self.control_posts: list[dict[str, Any]] = []
        self.reply_delay_s: float = 0.0


class _Handler(BaseHTTPRequestHandler):
    state: _State

    def _reply(self, status: int, body: dict[str, Any]) -> None:
        if type(self).state.reply_delay_s:
            time.sleep(type(self).state.reply_delay_s)
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        type(self).state.seen.append(
            ("GET", self.path, self.headers.get("Authorization"))
        )
        if self.path == "/runtime/activity":
            self._reply(200, type(self).state.activity)
        elif self.path == "/health/details":
            self._reply(200, type(self).state.details)
        else:
            self._reply(404, {"error": "not_found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).state.seen.append(
            ("POST", self.path, self.headers.get("Authorization"))
        )
        type(self).state.control_posts.append(payload)
        self._reply(200, {"ok": True})

    def log_message(self, *args: Any) -> None:
        return None


@pytest.fixture
def runtime():
    state = _State()
    handler = type("_BoundHandler", (_Handler,), {"state": state})
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _config(tmp_path: Path, endpoint: str) -> Path:
    token_path = tmp_path / "token.txt"
    token_path.write_text("local-token\n", encoding="utf-8")
    config = tmp_path / "lifecycle.json"
    config.write_text(
        json.dumps({"endpoint": endpoint, "token_file": str(token_path)}),
        encoding="utf-8",
    )
    return config


def _drain_command(tmp_path: Path, report: dict[str, int]) -> list[str]:
    script = tmp_path / "fake_drain.py"
    script.write_text(f"import json\nprint(json.dumps({report!r}))\n", encoding="utf-8")
    return [sys.executable, str(script)]


_CLEAN = {
    "delivered": 0,
    "pending_capture": 0,
    "ready_delivery": 0,
    "inflight": 0,
    "failed": 0,
}


def test_waits_for_stable_full_ready(runtime, tmp_path: Path) -> None:
    state, endpoint = runtime
    command = _drain_command(tmp_path, _CLEAN)

    wait_for_ingestion(
        _config(tmp_path, endpoint),
        timeout_s=3.0,
        interval_s=0.02,
        stable_checks=2,
        drain_command=command,
    )

    paths = [path for _method, path, _auth in state.seen]
    assert "/runtime/activity" in paths
    assert "/health/details" in paths
    assert {auth for _method, _path, auth in state.seen} == {"Bearer local-token"}
    assert state.control_posts == []


def test_control_integrity_fallback_is_ready(runtime, tmp_path: Path) -> None:
    state, endpoint = runtime
    state.details = {
        "full_ready": False,
        "readiness_reason": "control_integrity_not_ready",
        "blocking_control_findings": 0,
        "components": {
            "object_facet": {"ready": True},
            "control": {"status": "failed"},
        },
    }

    wait_for_ingestion(
        _config(tmp_path, endpoint),
        timeout_s=3.0,
        interval_s=0.02,
        stable_checks=2,
        drain_command=_drain_command(tmp_path, _CLEAN),
    )


def test_failed_rounds_are_fatal(runtime, tmp_path: Path) -> None:
    _state, endpoint = runtime
    failed = {**_CLEAN, "failed": 2}

    with pytest.raises(RuntimeError, match="failed=2"):
        wait_for_ingestion(
            _config(tmp_path, endpoint),
            timeout_s=3.0,
            interval_s=0.02,
            stable_checks=2,
            drain_command=_drain_command(tmp_path, failed),
        )


def test_inactivity_times_out_and_requests_control(runtime, tmp_path: Path) -> None:
    state, endpoint = runtime
    state.activity = {**state.activity, "quiescent": False}

    with pytest.raises(RuntimeError, match="pending=0"):
        wait_for_ingestion(
            _config(tmp_path, endpoint),
            timeout_s=0.4,
            interval_s=0.05,
            stable_checks=2,
            drain_command=_drain_command(tmp_path, _CLEAN),
        )

    assert state.control_posts == [{}]


def test_pending_rounds_time_out_with_the_last_status(runtime, tmp_path: Path) -> None:
    _state, endpoint = runtime
    pending = {**_CLEAN, "ready_delivery": 1}

    with pytest.raises(RuntimeError, match="pending=1"):
        wait_for_ingestion(
            _config(tmp_path, endpoint),
            timeout_s=0.4,
            interval_s=0.05,
            stable_checks=2,
            drain_command=_drain_command(tmp_path, pending),
        )


def test_request_timeout_is_independent_of_the_poll_interval(
    runtime, tmp_path: Path
) -> None:
    state, endpoint = runtime
    state.reply_delay_s = 0.2

    wait_for_ingestion(
        _config(tmp_path, endpoint),
        timeout_s=3.0,
        interval_s=0.01,
        stable_checks=2,
        drain_command=_drain_command(tmp_path, _CLEAN),
        request_timeout_s=2.0,
    )

    assert (
        len([path for _method, path, _auth in state.seen if path == "/health/details"])
        == 2
    )
