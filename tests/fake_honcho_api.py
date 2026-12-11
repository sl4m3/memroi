"""A minimal in-process stand-in for the Honcho v3 HTTP API (tests only).

It answers the routes the pinned Codex plugin and ``HonchoServer`` call,
records every request and stores the messages the plugin sends, so the
real plugin entrypoint can be exercised without Docker. It is not a
Honcho implementation: the peer context it returns is canned.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_NOW = "2026-01-01T00:00:00Z"


class FakeHonchoApi:
    def __init__(self, *, representation: str = "", peer_card: list[str] | None = None):
        self.requests: list[tuple[str, str, Any]] = []
        self.messages: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.representation = representation
        self.peer_card = list(peer_card or [])
        self.queue: dict[str, dict[str, int]] = {}
        self.conclusions: dict[tuple[str, str], int] = {}
        self.dreams: list[dict[str, Any]] = []
        self.fail_messages = False
        self._lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # quiet
                return

            def _reply(self, status: int, payload: Any) -> None:
                raw = b"" if payload is None else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = None
                status, payload = api.route(self.command, self.path, body)
                self._reply(status, payload)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _handle

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "FakeHonchoApi":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # -- routing ---------------------------------------------------------------

    def route(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        with self._lock:
            self.requests.append((method, path, body))
        bare = path.split("?", 1)[0]
        if bare == "/health":
            return 200, {"status": "ok"}
        if bare == "/openapi.json":
            return 200, {"info": {"version": "3.8.0"}}
        if method == "POST" and bare == "/v3/workspaces":
            return 200, self._obj(body.get("id"))
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/(peers|sessions)", bare)
        if m and method == "POST":
            return 200, self._obj(body.get("id"), workspace_id=m.group(1))
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/sessions/([^/]+)/peers", bare)
        if m:
            return 200, self._obj(m.group(2), workspace_id=m.group(1))
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/sessions/([^/]+)/messages", bare)
        if m and method == "POST":
            if self.fail_messages:
                return 503, {"detail": "unavailable"}
            out = []
            with self._lock:
                bucket = self.messages.setdefault((m.group(1), m.group(2)), [])
                for item in (body or {}).get("messages") or []:
                    row = dict(item)
                    bucket.append(row)
                    out.append(
                        {
                            "id": f"m{len(bucket)}",
                            "content": row.get("content", ""),
                            "peer_id": row.get("peer_id", ""),
                            "session_id": m.group(2),
                            "workspace_id": m.group(1),
                            "metadata": row.get("metadata") or {},
                            "created_at": row.get("created_at") or _NOW,
                            "token_count": 1,
                        }
                    )
            return 200, out
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/peers/([^/]+)/context", bare)
        if m:
            return 200, {
                "peer_id": m.group(2),
                "target_id": m.group(2),
                "representation": self.representation,
                "peer_card": self.peer_card,
            }
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/queue/status", bare)
        if m:
            q = self.queue.get(m.group(1)) or {"pending": 0, "in_progress": 0}
            return 200, {
                "total_work_units": 0,
                "completed_work_units": 0,
                "in_progress_work_units": q["in_progress"],
                "pending_work_units": q["pending"],
                "sessions": {},
            }
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/conclusions/list", bare)
        if m:
            filters = (body or {}).get("filters") or {}
            key = (m.group(1), str(filters.get("observer_id")))
            return 200, {"items": [], "total": self.conclusions.get(key, 0), "page": 1, "size": 1, "pages": 1}
        m = re.fullmatch(r"/v3/workspaces/([^/]+)/schedule_dream", bare)
        if m:
            self.dreams.append({"workspace": m.group(1), **(body or {})})
            return 204, None
        return 404, {"detail": "not found"}

    @staticmethod
    def _obj(ident: Any, **extra: Any) -> dict[str, Any]:
        return {
            "id": str(ident),
            "metadata": {},
            "configuration": {},
            "created_at": datetime.now(timezone.utc).isoformat(),
            "is_active": True,
            **extra,
        }
