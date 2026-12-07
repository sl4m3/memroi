"""Mem0 /search payload contract, checked against a loopback HTTP server."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.mem0 import Mem0Adapter  # noqa: E402


class _Capture(BaseHTTPRequestHandler):
    captured: dict = {}

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        type(self).captured["path"] = self.path
        type(self).captured["payload"] = json.loads(self.rfile.read(length))
        body = json.dumps({"results": [{"memory": "x"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return None


class Mem0SearchPayloadTest(unittest.TestCase):
    def setUp(self):
        _Capture.captured = {}
        self.server = HTTPServer(("127.0.0.1", 0), _Capture)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_search_uses_top_k_and_user_filter_not_limit(self):
        adapter = Mem0Adapter(
            base_url=f"http://127.0.0.1:{self.server.server_address[1]}",
            mock=False,
        )
        result = adapter.retrieve("current owner", top_k=8)
        self.assertEqual(result, ["x"])
        self.assertEqual(_Capture.captured["path"], "/search")
        payload = _Capture.captured["payload"]
        self.assertEqual(payload["query"], "current owner")
        self.assertEqual(payload["top_k"], 8)
        self.assertNotIn("limit", payload)
        self.assertEqual(payload["user_id"], adapter._user_id)
        self.assertEqual(payload["filters"], {"user_id": adapter._user_id})
        self.assertEqual(adapter.version, "0.1.0")

    def test_ingest_sends_native_messages_preserving_tool_role(self):
        adapter = Mem0Adapter(
            base_url=f"http://127.0.0.1:{self.server.server_address[1]}",
            mock=False,
        )
        events = [
            {"role": "user", "content": "run check"},
            {"role": "tool", "content": "exit=0", "evidence_kind": "observed"},
            {"role": "assistant", "content": "check passed"},
        ]
        adapter.ingest(events)
        self.assertEqual(_Capture.captured["path"], "/memories")
        payload = _Capture.captured["payload"]
        self.assertEqual(payload["user_id"], adapter._user_id)
        self.assertEqual(
            payload["messages"],
            [
                {"role": "user", "content": "run check"},
                {"role": "tool", "content": "exit=0"},
                {"role": "assistant", "content": "check passed"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
