"""ReMe: documented HTTP payloads (loopback) + fallback harness self-tests."""

from __future__ import annotations

import json
import os
import re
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

from adapters.reme import ReMeAdapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402

CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"
RUBRIC = ROOT / "data/memory-lifecycle-2026-11-22/rubric.json"
MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"


class _Capture(BaseHTTPRequestHandler):
    received: list[dict] = []

    def _reply(self, body: dict) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).received.append(
            {"path": self.path, "headers": dict(self.headers), "payload": payload}
        )
        if self.path == "/health_check":
            self._reply({"success": True, "metadata": {"health": {"healthy": True}}})
        elif self.path == "/auto_memory":
            self._reply(
                {
                    "success": True,
                    "answer": "",
                    "metadata": {"usage": {"input_tokens": 10, "output_tokens": 5}},
                }
            )
        else:
            self._reply({"success": True, "answer": "found memory", "metadata": {}})

    def log_message(self, *args):
        return None


class ReMePayloadTest(unittest.TestCase):
    def setUp(self):
        _Capture.received = []
        self.server = HTTPServer(("127.0.0.1", 0), _Capture)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_auto_memory_search_health_and_explicit_usage(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = ReMeAdapter(
                base_url=self.base_url, api_key="test-token", mode="live"
            )
            self.assertEqual(
                adapter.deviations,
                [
                    "limit_instead_of_top_k",
                    "embedding_2048_unverified",
                    "index_wait_unverified",
                    "reme_filters_tool_results",
                ],
            )
            adapter.reset()
            adapter.ingest(
                [
                    {"role": "user", "content": "alpha"},
                    {"role": "tool", "content": "beta"},
                ]
            )
            ingest = _Capture.received[-1]
            ingest_headers = {
                key.lower(): value for key, value in ingest["headers"].items()
            }
            self.assertEqual(ingest["path"], "/auto_memory")
            self.assertEqual(ingest_headers["x-reme-api-token"], "test-token")
            payload = ingest["payload"]
            self.assertEqual(payload["session_id"], adapter._session_id)
            self.assertEqual(
                [(m["role"], m["name"], m["content"]) for m in payload["messages"]],
                [("user", "user", "alpha"), ("user", "tool", "[tool_result beta]")],
            )
            self.assertTrue(
                all(re.fullmatch(r".+\+00:00", m["date"]) for m in payload["messages"])
            )
            self.assertRegex(payload["date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertTrue(1 <= len(payload["request_id"]) <= 128)

            result = adapter.retrieve("current owner", top_k=8)
            search = _Capture.received[-1]
            self.assertEqual(search["path"], "/search")
            self.assertEqual(
                search["payload"],
                {"query": "current owner", "limit": 8, "min_score": 0.0},
            )
            self.assertNotIn("top_k", search["payload"])
            self.assertEqual(result, ["found memory"])

            usage = adapter.drain_usage()
            self.assertEqual((usage.input_tokens, usage.output_tokens), (10, 5))
            self.assertIsNone(adapter.drain_usage())

            self.assertTrue(adapter.healthcheck())
            self.assertEqual(_Capture.received[-1]["path"], "/health_check")

    def test_live_without_token_sends_no_auth_header(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = ReMeAdapter(base_url=self.base_url, mode="live")
            adapter.retrieve("q", top_k=8)
        headers = {key.lower() for key in _Capture.received[-1]["headers"]}
        self.assertNotIn("x-reme-api-token", headers)

    def test_tool_result_excerpt_truncation_matches_cc_hook(self):
        long_user = "u" * 500
        long_tool = "t" * 500
        with patch.dict(os.environ, {}, clear=True):
            adapter = ReMeAdapter(base_url=self.base_url, mode="live")
            self.assertEqual(adapter.limits["tool_excerpt_chars"], 200)
            adapter.ingest(
                [
                    {"role": "user", "content": long_user},
                    {"role": "tool", "content": long_tool},
                ]
            )
        msgs = _Capture.received[-1]["payload"]["messages"]
        self.assertEqual(msgs[0]["content"], long_user)
        self.assertEqual(msgs[1]["role"], "user")
        self.assertEqual(msgs[1]["name"], "tool")
        self.assertEqual(msgs[1]["content"], f"[tool_result {'t' * 200}...]")

    def test_retrieve_extracts_metadata_results(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = ReMeAdapter(base_url=self.base_url, mode="live")
            orig_post = adapter._post
            adapter._post = lambda path, payload: (
                {
                    "success": True,
                    "answer": "fallback ignored",
                    "metadata": {
                        "results": [
                            {"text": "Owner is Miguel Santos"},
                            {"text": "Budget is 145000"},
                        ]
                    },
                }
                if path == "/search"
                else orig_post(path, payload)
            )
            self.assertEqual(
                adapter.retrieve("owner", top_k=8),
                ["Owner is Miguel Santos", "Budget is 145000"],
            )


class ReMeFallbackTest(unittest.TestCase):
    def test_mode_switches_and_isolation(self):
        for env in (
            {"MEMROI_REME_MOCK": "1"},
            {"MEMROI_REME_MODE": "fallback"},
            {"MEMROI_ADAPTER_MODE": "fallback"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                adapter = ReMeAdapter()
                self.assertEqual(adapter.mode, "fallback")
                self.assertTrue(adapter.healthcheck())
                self.assertIsNone(adapter.drain_usage())
                self.assertEqual(
                    adapter.deviations,
                    ["limit_instead_of_top_k", "fallback_retrieval"],
                )
                self.assertEqual(adapter.limits["top_k"], 8)
                self.assertEqual(adapter.limits["embedding_dimensions"], 2048)
                adapter.ingest([{"role": "user", "content": "alpha memory"}])
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                adapter.reset()
                self.assertEqual(adapter.retrieve("alpha"), [])
                self.assertEqual(adapter.version, "0.4.2.3")
                self.assertEqual(adapter.license, "Apache-2.0")

    def test_synthetic_and_real_are_self_tests(self):
        for corpus, rubric, expected in (
            (MINI_CORPUS, MINI_RUBRIC, {"passed": 3, "failed": 0}),
            (CORPUS, RUBRIC, {"passed": 24, "failed": 0}),
        ):
            with self.subTest(corpus=corpus.name):
                with patch.dict(os.environ, {"MEMROI_REME_MOCK": "1"}, clear=True):
                    with tempfile.TemporaryDirectory() as tmp:
                        report = run(
                            corpus,
                            rubric,
                            "reme",
                            Path(tmp) / "report.json",
                            config=Config(),
                            provider_name="mock",
                        )
                self.assertEqual(report["summary"], expected)
                self.assertEqual(report["adapter_mode"], "fallback")
                self.assertEqual(report["manifest"]["adapter_version"], "0.4.2.3")
                self.assertEqual(report["manifest"]["parity_status"], "non-parity")
                self.assertIn(
                    "limit_instead_of_top_k", report["manifest"]["deviations"]
                )
                self.assertIn("fallback_retrieval", report["manifest"]["deviations"])
                self.assertEqual(report["manifest"]["limits"]["top_k"], 8)
                self.assertEqual(report["cost"]["memory_cost_status"], "unmetered")
                self.assertTrue(report["self_test"])


if __name__ == "__main__":
    unittest.main()
