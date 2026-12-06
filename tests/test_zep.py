"""Zep HTTP adapter (v1 and v2 loopback payloads) and fallback self-tests."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.zep import ZepAdapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402

MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"


class _ZepCapture(BaseHTTPRequestHandler):
    received: list[dict] = []
    conflict_once: set[str] = set()

    def _reply(self, status: int, body: dict | list) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _capture(self, method: str) -> dict | None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length)) if length else None
        type(self).received.append(
            {
                "method": method,
                "path": self.path,
                "headers": dict(self.headers),
                "payload": payload,
            }
        )
        return payload

    def do_POST(self) -> None:
        self._capture("POST")
        if self.path in type(self).conflict_once:
            type(self).conflict_once.remove(self.path)
            self._reply(409, {"error": "already exists"})
            return
        if "/search" in self.path:
            self._reply(
                200,
                [
                    {"message": {"content": "current endpoint /v5"}, "score": 0.9},
                ],
            )
            return
        if self.path.endswith("/memory") or self.path.endswith("/messages"):
            self._reply(
                200,
                {"success": True, "usage": {"input_tokens": 18, "output_tokens": 3}},
            )
            return
        self._reply(200, {"success": True})

    def do_GET(self) -> None:
        self._capture("GET")
        if self.path == "/healthz":
            self._reply(200, {"status": "ok"})
            return
        if "/memory" in self.path:
            self._reply(
                200,
                {
                    "context": "active context summary",
                    "facts": ["owner is parent"],
                    "messages": [{"content": "latest state message"}],
                },
            )
            return
        self._reply(200, {})

    def log_message(self, *args: object) -> None:
        return None


class ZepPayloadTest(unittest.TestCase):
    def setUp(self) -> None:
        _ZepCapture.received = []
        _ZepCapture.conflict_once = set()
        self.server = HTTPServer(("127.0.0.1", 0), _ZepCapture)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_v1_lifecycle_search_health_and_usage(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            adapter = ZepAdapter(
                base_url=self.base_url,
                api_key="zep-secret",
                api_version="v1",
                mode="live",
            )
            self.assertEqual(adapter.mode, "live")
            self.assertEqual(adapter.deviations, ["session_search_limit_not_top_k"])
            self.assertTrue(adapter.healthcheck())

            adapter.ingest([{"role": "user", "content": "endpoint moved to /v5"}])
            hits = adapter.retrieve("current endpoint", top_k=8)
            self.assertEqual(hits, ["current endpoint /v5"])

            usage = adapter.drain_usage()
            self.assertIsNotNone(usage)
            assert usage is not None
            self.assertEqual(usage.input_tokens, 18)
            self.assertEqual(usage.output_tokens, 3)
            self.assertIsNone(adapter.drain_usage())

        paths = [(r["method"], r["path"]) for r in _ZepCapture.received]
        self.assertIn(("GET", "/healthz"), paths)
        self.assertIn(("POST", "/api/v1/user"), paths)
        self.assertIn(("POST", "/api/v1/sessions"), paths)
        self.assertIn(("POST", f"/api/v1/sessions/{adapter.session_id}/memory"), paths)
        self.assertIn(
            ("POST", f"/api/v1/sessions/{adapter.session_id}/search?limit=8"),
            paths,
        )
        self.assertEqual(
            _ZepCapture.received[0]["headers"].get("Authorization"),
            "Bearer zep-secret",
        )

    def test_v2_tolerates_409_and_reads_memory_lastn(self) -> None:
        _ZepCapture.conflict_once = {"/api/v2/users", "/api/v2/sessions"}
        with patch.dict(os.environ, {}, clear=True):
            adapter = ZepAdapter(
                base_url=self.base_url,
                api_version="v2",
                mode="live",
            )
            self.assertEqual(adapter.deviations, ["session_memory_lastn_not_top_k"])
            adapter.ingest([{"role": "assistant", "content": "state updated"}])
            hits = adapter.retrieve("latest state", top_k=8)
            self.assertEqual(
                hits,
                ["active context summary", "owner is parent", "latest state message"],
            )
            self.assertIsNone(
                _ZepCapture.received[0]["headers"].get("Authorization")
            )
        paths = [(r["method"], r["path"]) for r in _ZepCapture.received]
        self.assertIn(("POST", "/api/v2/users"), paths)
        self.assertIn(("POST", "/api/v2/sessions"), paths)
        self.assertIn(("POST", f"/api/v2/sessions/{adapter.session_id}/messages"), paths)
        self.assertIn(("GET", f"/api/v2/sessions/{adapter.session_id}/memory?lastn=8"), paths)


class ZepFallbackTest(unittest.TestCase):
    def test_fallback_isolation_and_synthetic_run(self) -> None:
        with patch.dict(os.environ, {"MEMROI_ZEP_MOCK": "1"}, clear=True):
            adapter = ZepAdapter()
            self.assertEqual(adapter.mode, "fallback")
            self.assertIn("fallback_retrieval", adapter.deviations)
            self.assertTrue(adapter.healthcheck())
            adapter.ingest([{"role": "user", "content": "alpha token"}])
            self.assertEqual(adapter.retrieve("alpha"), ["alpha token"])
            adapter.reset()
            self.assertEqual(adapter.retrieve("alpha"), [])

            with tempfile.TemporaryDirectory() as tmp:
                report = run(
                    MINI_CORPUS,
                    MINI_RUBRIC,
                    "zep",
                    Path(tmp) / "zep.json",
                    config=Config.from_env(),
                    provider_name="mock",
                )
            self.assertEqual(report["summary"], {"passed": 3, "failed": 0})
            self.assertEqual(report["adapter_mode"], "fallback")
            self.assertEqual(report["manifest"]["parity_status"], "non-parity")


if __name__ == "__main__":
    unittest.main()
