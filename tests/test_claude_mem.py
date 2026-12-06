"""Claude-Mem: worker lifecycle/search payloads (loopback) + fallback self-tests."""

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
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.claude_mem import ClaudeMemAdapter, _worker_base_url  # noqa: E402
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

    def _capture(self, method: str) -> None:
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

    def do_POST(self):
        self._capture("POST")
        path = urlparse(self.path).path
        if path == "/api/sessions/init":
            body = {
                "status": "queued",
                "usage": {"input_tokens": 5, "output_tokens": 2},
            }
        elif path.endswith("/observations"):
            body = {"status": "queued"}
        else:
            body = {"status": "skipped"}
        self._reply(body)

    def do_GET(self):
        self._capture("GET")
        path = urlparse(self.path).path
        if path == "/api/processing-status":
            body = {"isProcessing": False, "queueDepth": 0}
        elif path == "/api/search":
            body = {"results": [{"content": "found memory"}]}
        else:
            body = {"status": "ok"}
        self._reply(body)

    def log_message(self, *args):
        return None


class ClaudeMemPayloadTest(unittest.TestCase):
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

    def test_worker_base_url_defaults_and_override(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _worker_base_url(), f"http://127.0.0.1:{37700 + os.getuid() % 100}"
            )
            os.environ["CLAUDE_MEM_WORKER_PORT"] = "39000"
            self.assertEqual(_worker_base_url(), "http://127.0.0.1:39000")
            os.environ["MEMROI_CLAUDE_MEM_BASE_URL"] = "http://127.0.0.1:1111/"
            self.assertEqual(_worker_base_url(), "http://127.0.0.1:1111")

    def test_lifecycle_processing_wait_and_search(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = ClaudeMemAdapter(base_url=self.base_url, mode="live")
            self.assertEqual(adapter.version, "16.0.4")
            self.assertEqual(adapter.license, "Apache-2.0")
            self.assertEqual(
                adapter.deviations,
                [
                    "limit_instead_of_top_k",
                    "mixed_search_results",
                    "embedding_384d_vs_benchmark_2048",
                    "version_drift_16_0_4_vs_17_2_4",
                    "format_json_unverified",
                    "payload_contract_unverified",
                    "session_lifecycle_per_stage_unverified",
                ],
            )
            old_session, old_project = adapter.session_id, adapter.project
            adapter.ingest(
                [
                    {"role": "user", "content": "alpha", "tool_name": "Read"},
                    {"role": "tool", "content": "beta", "tool_name": "Bash"},
                ]
            )
            paths = [urlparse(entry["path"]).path for entry in _Capture.received]
            self.assertEqual(
                paths,
                [
                    "/api/sessions/init",
                    "/api/sessions/observations",
                    "/api/sessions/summarize",
                    "/api/sessions/session-end",
                    "/api/processing-status",
                ],
            )
            init = _Capture.received[0]["payload"]
            self.assertEqual(init["session_id"], old_session)
            self.assertEqual(init["project"], old_project)
            observations = _Capture.received[1]["payload"]["observations"]
            self.assertEqual(
                [item["tool_input"] for item in observations], ["alpha", "beta"]
            )
            self.assertEqual(
                [item["tool_name"] for item in observations], ["Read", "Bash"]
            )
            self.assertTrue(
                all(item["session_id"] == old_session for item in observations)
            )
            self.assertEqual(
                _Capture.received[2]["payload"],
                {"session_id": old_session, "project": old_project},
            )
            self.assertEqual(
                _Capture.received[3]["payload"],
                {"session_id": old_session, "project": old_project},
            )

            result = adapter.retrieve("current owner", top_k=8)
            search = _Capture.received[-1]
            query = parse_qs(urlparse(search["path"]).query)
            self.assertEqual(urlparse(search["path"]).path, "/api/search")
            self.assertEqual(
                query,
                {
                    "query": ["current owner"],
                    "type": ["observations"],
                    "format": ["json"],
                    "limit": ["8"],
                },
            )
            self.assertNotIn("top_k", query)
            self.assertEqual(result, ["found memory"])

            usage = adapter.drain_usage()
            self.assertEqual((usage.input_tokens, usage.output_tokens), (5, 2))
            self.assertIsNone(adapter.drain_usage())

            self.assertTrue(adapter.healthcheck())
            self.assertEqual(
                urlparse(_Capture.received[-1]["path"]).path, "/api/health"
            )

            adapter.reset()
            self.assertNotEqual(adapter.session_id, old_session)
            self.assertNotEqual(adapter.project, old_project)


class ClaudeMemFallbackTest(unittest.TestCase):
    def test_mock_switches_and_isolation(self):
        for env in (
            {"MEMROI_CLAUDE_MEM_MOCK": "1"},
            {"MEMROI_CLAUDE_MEM_MODE": "fallback"},
            {"MEMROI_ADAPTER_MODE": "fallback"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                adapter = ClaudeMemAdapter()
                self.assertEqual(adapter.mode, "fallback")
                self.assertTrue(adapter.healthcheck())
                self.assertIsNone(adapter.drain_usage())
                self.assertEqual(len(adapter.deviations), 7)
                self.assertIn("payload_contract_unverified", adapter.deviations)
                self.assertIn("fallback_retrieval", adapter.deviations)
                self.assertEqual(adapter.limits["embedding_dimensions"], 384)
                adapter.ingest([{"role": "user", "content": "alpha memory"}])
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                old_session = adapter.session_id
                adapter.reset()
                self.assertNotEqual(adapter.session_id, old_session)
                self.assertEqual(adapter.retrieve("alpha"), [])

    def test_synthetic_and_real_are_self_tests(self):
        for corpus, rubric, expected in (
            (MINI_CORPUS, MINI_RUBRIC, {"passed": 3, "failed": 0}),
            (CORPUS, RUBRIC, {"passed": 24, "failed": 0}),
        ):
            with self.subTest(corpus=corpus.name):
                with patch.dict(
                    os.environ, {"MEMROI_CLAUDE_MEM_MOCK": "1"}, clear=True
                ):
                    with tempfile.TemporaryDirectory() as tmp:
                        report = run(
                            corpus,
                            rubric,
                            "claude_mem",
                            Path(tmp) / "report.json",
                            config=Config(),
                            provider_name="mock",
                        )
                self.assertEqual(report["summary"], expected)
                self.assertEqual(report["adapter_mode"], "fallback")
                self.assertEqual(report["manifest"]["adapter_version"], "16.0.4")
                self.assertEqual(report["manifest"]["parity_status"], "non-parity")
                self.assertIn("mixed_search_results", report["manifest"]["deviations"])
                self.assertIn("fallback_retrieval", report["manifest"]["deviations"])
                self.assertEqual(report["manifest"]["limits"]["limit"], 8)
                self.assertEqual(report["cost"]["memory_cost_status"], "unmetered")
                self.assertTrue(report["self_test"])


if __name__ == "__main__":
    unittest.main()
