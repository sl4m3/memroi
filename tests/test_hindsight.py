"""Hindsight: documented REST payloads (loopback) + fallback self-tests."""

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

from adapters.hindsight import HindsightAdapter  # noqa: E402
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
        if self.path.endswith("/memories"):
            payload = _Capture.received[-1]["payload"]
            is_async = bool(payload.get("async"))
            body = {
                "success": True,
                "bank_id": "bank",
                "items_count": len(payload["items"]),
                "async": is_async,
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 4,
                    "total_tokens": 16,
                },
            }
            if is_async:
                body["operation_id"] = "op-1"
        elif self.path.endswith("/recall"):
            body = {"results": [{"id": "1", "text": "found memory", "type": "world"}]}
        else:
            body = {}
        self._reply(body)

    def do_DELETE(self):
        self._capture("DELETE")
        self._reply({"success": True, "message": "deleted", "deleted_count": 1})

    def do_GET(self):
        self._capture("GET")
        if self.path == "/health":
            self._reply({"status": "ok"})
        elif self.path.endswith("/operations/op-1"):
            polls = sum(
                1 for entry in type(self).received if entry["path"].endswith("/operations/op-1")
            )
            self._reply(
                {"operation_id": "op-1", "status": "processing" if polls == 1 else "completed"}
            )
        elif "/operations?" in self.path or self.path.endswith("/operations"):
            self._reply({"operations": [{"id": "op-1", "status": "completed"}]})
        else:
            self._reply({})

    def log_message(self, *args):
        return None


class HindsightPayloadTest(unittest.TestCase):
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

    def test_retain_recall_reset_health_and_usage(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = HindsightAdapter(
                base_url=self.base_url, api_key="bearer-token", mode="live"
            )
            self.assertEqual(adapter.version, "1.2.3")
            self.assertEqual(adapter.license, "MIT")
            self.assertEqual(
                adapter.deviations,
                ["recall_budget_not_top_k", "token_budget_not_result_count"],
            )
            self.assertFalse(adapter.limits["native_top_k"])
            self.assertEqual(_Capture.received, [])

            old_bank = adapter.bank_id
            adapter.ingest(
                [
                    {"role": "user", "content": "alpha"},
                    {"role": "tool", "content": "beta"},
                ]
            )
            retain = _Capture.received[-1]
            headers = {key.lower(): value for key, value in retain["headers"].items()}
            self.assertEqual(retain["method"], "POST")
            self.assertEqual(retain["path"], f"/v1/default/banks/{old_bank}/memories")
            self.assertEqual(headers["authorization"], "Bearer bearer-token")
            self.assertIs(retain["payload"]["async"], False)
            items = retain["payload"]["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["content"], "user: alpha\ntool: beta")
            self.assertEqual(items[0]["context"], "round")
            self.assertTrue(items[0]["document_id"])
            self.assertTrue(items[0]["timestamp"])

            result = adapter.retrieve("current owner", top_k=8)
            recall = _Capture.received[-1]
            self.assertEqual(
                recall["path"], f"/v1/default/banks/{old_bank}/memories/recall"
            )
            self.assertEqual(
                recall["payload"],
                {"query": "current owner", "budget": "mid", "max_tokens": 4096},
            )
            self.assertNotIn("top_k", recall["payload"])
            self.assertEqual(result, ["found memory"])

            usage = adapter.drain_usage()
            self.assertEqual((usage.input_tokens, usage.output_tokens), (12, 4))
            self.assertIsNone(adapter.drain_usage())

            self.assertTrue(adapter.healthcheck())
            self.assertEqual(_Capture.received[-1]["path"], "/health")

            adapter.reset()
            deletion = _Capture.received[-1]
            self.assertEqual(deletion["method"], "DELETE")
            self.assertEqual(deletion["path"], f"/v1/default/banks/{old_bank}")
            self.assertNotEqual(adapter.bank_id, old_bank)

    def test_live_without_token_sends_no_auth_header(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = HindsightAdapter(base_url=self.base_url, mode="live")
            adapter.retrieve("q", top_k=8)
        headers = {key.lower() for key in _Capture.received[-1]["headers"]}
        self.assertNotIn("authorization", headers)

    def test_close_deletes_last_bank(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = HindsightAdapter(base_url=self.base_url, mode="live")
            bank = adapter.bank_id
            adapter.ingest([{"role": "user", "content": "alpha"}])
            adapter.close()
        deletes = [entry for entry in _Capture.received if entry["method"] == "DELETE"]
        self.assertEqual(
            [entry["path"] for entry in deletes], [f"/v1/default/banks/{bank}"]
        )
        adapter.close()
        self.assertEqual(
            len([entry for entry in _Capture.received if entry["method"] == "DELETE"]),
            1,
        )

    def test_async_retain_and_operation_polling(self):
        with patch.dict(
            os.environ,
            {"MEMROI_HINDSIGHT_ASYNC": "1", "MEMROI_HINDSIGHT_WAIT_TIMEOUT_S": "30"},
            clear=True,
        ):
            adapter = HindsightAdapter(base_url=self.base_url, mode="live")
            bank = adapter.bank_id
            adapter.ingest([{"role": "user", "content": "alpha"}])
            self.assertIs(_Capture.received[-1]["payload"]["async"], True)
            with patch("adapters.hindsight.time.sleep") as mock_sleep:
                result = adapter.retrieve("alpha", top_k=8)
            mock_sleep.assert_called()
        self.assertEqual(result, ["found memory"])
        paths = [entry["path"] for entry in _Capture.received]
        self.assertEqual(
            paths,
            [
                f"/v1/default/banks/{bank}/memories",
                f"/v1/default/banks/{bank}/operations/op-1",
                f"/v1/default/banks/{bank}/operations/op-1",
                f"/v1/default/banks/{bank}/operations?limit=100",
                f"/v1/default/banks/{bank}/memories/recall",
            ],
        )

    def test_tool_result_truncation_matches_official_hook(self):
        long_user = "u" * 2500
        long_assistant = "a" * 2500
        long_tool = "t" * 2500
        with patch.dict(os.environ, {}, clear=True):
            adapter = HindsightAdapter(base_url=self.base_url, mode="live")
            self.assertEqual(adapter.limits["tool_result_max_chars"], 2000)
            adapter.ingest(
                [
                    {"role": "user", "content": long_user},
                    {"role": "assistant", "content": long_assistant},
                    {"role": "tool", "content": long_tool},
                ]
            )
        sent = _Capture.received[-1]["payload"]["items"][0]["content"]
        self.assertIn(f"user: {long_user}", sent)
        self.assertIn(f"assistant: {long_assistant}", sent)
        self.assertIn(f"tool: {'t' * 2000}... (truncated)", sent)
        self.assertNotIn("t" * 2001, sent)


class HindsightFallbackTest(unittest.TestCase):
    def test_mode_switches_and_isolation(self):
        for env in (
            {"MEMROI_HINDSIGHT_MOCK": "1"},
            {"MEMROI_HINDSIGHT_MODE": "fallback"},
            {"MEMROI_ADAPTER_MODE": "fallback"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                adapter = HindsightAdapter()
                self.assertEqual(adapter.mode, "fallback")
                self.assertTrue(adapter.healthcheck())
                self.assertIsNone(adapter.drain_usage())
                self.assertEqual(
                    adapter.deviations,
                    [
                        "recall_budget_not_top_k",
                        "token_budget_not_result_count",
                        "fallback_retrieval",
                    ],
                )
                self.assertEqual(adapter.limits["max_tokens"], 4096)
                adapter.ingest([{"role": "user", "content": "alpha memory"}])
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                adapter.close()
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                old_bank = adapter.bank_id
                adapter.reset()
                self.assertNotEqual(adapter.bank_id, old_bank)
                self.assertEqual(adapter.retrieve("alpha"), [])

    def test_synthetic_and_real_are_self_tests(self):
        for corpus, rubric, expected in (
            (MINI_CORPUS, MINI_RUBRIC, {"passed": 3, "failed": 0}),
            (CORPUS, RUBRIC, {"passed": 24, "failed": 0}),
        ):
            with self.subTest(corpus=corpus.name):
                with patch.dict(os.environ, {"MEMROI_HINDSIGHT_MOCK": "1"}, clear=True):
                    with tempfile.TemporaryDirectory() as tmp:
                        report = run(
                            corpus,
                            rubric,
                            "hindsight",
                            Path(tmp) / "report.json",
                            config=Config(),
                            provider_name="mock",
                        )
                self.assertEqual(report["summary"], expected)
                self.assertEqual(report["adapter_mode"], "fallback")
                self.assertEqual(report["manifest"]["adapter_version"], "1.2.3")
                self.assertEqual(report["manifest"]["parity_status"], "non-parity")
                self.assertIn(
                    "token_budget_not_result_count", report["manifest"]["deviations"]
                )
                self.assertIn("fallback_retrieval", report["manifest"]["deviations"])
                self.assertEqual(report["manifest"]["limits"]["budget"], "mid")
                self.assertEqual(report["cost"]["memory_cost_status"], "unmetered")
                self.assertTrue(report["self_test"])


if __name__ == "__main__":
    unittest.main()
