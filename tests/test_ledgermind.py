"""LedgerMind public HTTP contract (loopback) + fallback self-tests, no closed code."""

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

from adapters.ledgermind import LedgerMindAdapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402

CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"
RUBRIC = ROOT / "data/memory-lifecycle-2026-11-22/rubric.json"
MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"
ADAPTER_SOURCE = ROOT / "adapters/ledgermind.py"

# Assembled so that a plain grep over this published directory stays clean.
FORBIDDEN = ["core_" + "ipc", "LocalProduct" + "Harness", "ledgermind" + "_"]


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
            {
                "method": "POST",
                "path": self.path,
                "headers": dict(self.headers),
                "payload": payload,
            }
        )
        if self.path == "/rounds":
            body = {
                "accepted": True,
                "raw_round_id": "round-1",
                "status": "accepted",
                "usage": {"input_tokens": 7, "output_tokens": 1},
            }
        else:
            body = {"view": {"items": [{"content": "found memory"}]}}
        self._reply(body)

    def do_GET(self):
        type(self).received.append(
            {"method": "GET", "path": self.path, "headers": dict(self.headers)}
        )
        self._reply({"status": "ok", "live": True})

    def log_message(self, *args):
        return None


class LedgerMindPayloadTest(unittest.TestCase):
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

    def test_rounds_context_retrieve_reset_health_and_usage(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = LedgerMindAdapter(
                base_url=self.base_url, api_token="local-token", mode="live"
            )
            self.assertEqual(adapter.version, "5.0.0")
            self.assertEqual(
                adapter.license,
                "BUSL-1.1 (local/); Apache-2.0 (protocol/integrations/cloud); "
                "closed Core",
            )
            self.assertEqual(
                adapter.deviations,
                [
                    "limit_instead_of_top_k",
                    "raw_round_schema_unverified",
                    "closed_core_required_for_live",
                    "pilot_config_unavailable",
                ],
            )
            old_space, old_key = adapter.memory_space_id, adapter.idempotency_key
            self.assertTrue(old_key.startswith("sha256:"))
            adapter.ingest(
                [
                    {"role": "user", "content": "alpha"},
                    {"role": "tool", "content": "beta"},
                ]
            )
            self.assertEqual(
                len([e for e in _Capture.received if e["path"] == "/rounds"]), 2
            )
            for index, entry in enumerate(
                [e for e in _Capture.received if e["path"] == "/rounds"], start=1
            ):
                headers = {
                    key.lower(): value for key, value in entry["headers"].items()
                }
                self.assertEqual(headers["authorization"], "Bearer local-token")
                payload = entry["payload"]
                self.assertEqual(payload["schema_version"], 2)
                self.assertEqual(payload["memory_space_id"], old_space)
                self.assertEqual(payload["round"], index)
                self.assertEqual(payload["source"], "memroi")
                self.assertTrue(payload["idempotency_key"].startswith("sha256:"))
                self.assertTrue(payload["payload_digest"].startswith("sha256:"))
                self.assertNotEqual(payload["idempotency_key"], old_key)

            result = adapter.retrieve("current owner", top_k=8)
            search = _Capture.received[-1]
            self.assertEqual(search["path"], "/context/retrieve")
            self.assertEqual(
                search["payload"],
                {
                    "schema_version": 2,
                    "memory_space_id": old_space,
                    "query": "current owner",
                    "limit": 8,
                },
            )
            self.assertNotIn("top_k", search["payload"])
            self.assertEqual(result, ["found memory"])

            usage = adapter.drain_usage()
            self.assertEqual((usage.input_tokens, usage.output_tokens), (14, 2))
            self.assertIsNone(adapter.drain_usage())

            self.assertTrue(adapter.healthcheck())
            self.assertEqual(_Capture.received[-1]["path"], "/health/live")

            adapter.reset()
            self.assertNotEqual(adapter.memory_space_id, old_space)
            self.assertNotEqual(adapter.idempotency_key, old_key)
            self.assertEqual(adapter.round, 0)

    def test_live_without_token_sends_no_auth_header(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = LedgerMindAdapter(base_url=self.base_url, mode="live")
            adapter.retrieve("q", top_k=8)
        headers = {key.lower() for key in _Capture.received[-1]["headers"]}
        self.assertNotIn("authorization", headers)

    def test_source_has_no_closed_code_references(self):
        source = ADAPTER_SOURCE.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN:
            self.assertNotIn(forbidden, source)


class LedgerMindFallbackTest(unittest.TestCase):
    def test_mock_switches_and_isolation(self):
        for env in (
            {"MEMROI_LEDGERMIND_MOCK": "1"},
            {"MEMROI_LEDGERMIND_MODE": "fallback"},
            {"MEMROI_ADAPTER_MODE": "fallback"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                adapter = LedgerMindAdapter()
                self.assertEqual(adapter.mode, "fallback")
                self.assertTrue(adapter.healthcheck())
                self.assertIsNone(adapter.drain_usage())
                self.assertEqual(len(adapter.deviations), 5)
                self.assertIn("raw_round_schema_unverified", adapter.deviations)
                self.assertIn("fallback_retrieval", adapter.deviations)
                self.assertEqual(adapter.limits["limit_max"], 50)
                adapter.ingest([{"role": "user", "content": "alpha memory"}])
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                old_space = adapter.memory_space_id
                adapter.reset()
                self.assertNotEqual(adapter.memory_space_id, old_space)
                self.assertEqual(adapter.retrieve("alpha"), [])

    def test_synthetic_and_real_are_self_tests(self):
        for corpus, rubric, expected in (
            (MINI_CORPUS, MINI_RUBRIC, {"passed": 3, "failed": 0}),
            (CORPUS, RUBRIC, {"passed": 24, "failed": 0}),
        ):
            with self.subTest(corpus=corpus.name):
                with patch.dict(
                    os.environ, {"MEMROI_LEDGERMIND_MOCK": "1"}, clear=True
                ):
                    with tempfile.TemporaryDirectory() as tmp:
                        report = run(
                            corpus,
                            rubric,
                            "ledgermind",
                            Path(tmp) / "report.json",
                            config=Config(),
                            provider_name="mock",
                        )
                self.assertEqual(report["summary"], expected)
                self.assertEqual(report["adapter_mode"], "fallback")
                self.assertEqual(report["manifest"]["adapter_version"], "5.0.0")
                self.assertEqual(report["manifest"]["parity_status"], "non-parity")
                self.assertIn(
                    "closed_core_required_for_live", report["manifest"]["deviations"]
                )
                self.assertIn("fallback_retrieval", report["manifest"]["deviations"])
                self.assertEqual(report["manifest"]["limits"]["schema_version"], 2)
                self.assertEqual(report["cost"]["memory_cost_status"], "unmetered")
                self.assertTrue(report["self_test"])


if __name__ == "__main__":
    unittest.main()
