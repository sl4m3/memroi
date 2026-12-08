"""Cognee: documented multipart/JSON payloads (loopback) + fallback self-tests."""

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

from adapters.cognee import CogneeAdapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402

CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"
RUBRIC = ROOT / "data/memory-lifecycle-2026-11-22/rubric.json"
MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"


def _parse_multipart(body: bytes, content_type: str) -> dict[str, list[str]]:
    boundary = content_type.split("boundary=", 1)[1].strip()
    fields: dict[str, list[str]] = {}
    for part in body.split(f"--{boundary}".encode()):
        part = part.strip(b"\r\n")
        if not part or b"\r\n\r\n" not in part:
            continue
        head, value = part.split(b"\r\n\r\n", 1)
        match = re.search(rb'name="([^"]+)"', head)
        if not match:
            continue
        fields.setdefault(match.group(1).decode(), []).append(
            value.decode("utf-8").rstrip("\r\n")
        )
    return fields


class _Capture(BaseHTTPRequestHandler):
    received: list[dict] = []

    def _reply(self, body) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        if self.path == "/api/v1/remember":
            entry = {
                "path": self.path,
                "headers": dict(self.headers),
                "fields": _parse_multipart(raw, content_type),
            }
            body = {
                "status": "success",
                "metadata": {"usage": {"input_tokens": 20, "output_tokens": 7}},
            }
        else:
            entry = {
                "path": self.path,
                "headers": dict(self.headers),
                "payload": json.loads(raw),
            }
            body = [
                {
                    "question": "q",
                    "context": "ctx found",
                    "answer": "ans found",
                    "source": "x",
                }
            ]
        type(self).received.append(entry)
        self._reply(body)

    def do_GET(self):
        type(self).received.append({"path": self.path, "headers": dict(self.headers)})
        self._reply({"status": "ok"})

    def log_message(self, *args):
        return None


class CogneePayloadTest(unittest.TestCase):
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

    def test_remember_recall_health_and_explicit_usage(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = CogneeAdapter(
                base_url=self.base_url, api_key="bearer-token", mode="live"
            )
            adapter.reset()
            dataset = adapter.dataset
            adapter.ingest(
                [
                    {"role": "user", "content": "alpha"},
                    {"role": "tool", "content": "beta"},
                ]
            )
            remember = _Capture.received[-1]
            remember_headers = {
                key.lower(): value for key, value in remember["headers"].items()
            }
            self.assertEqual(remember["path"], "/api/v1/remember")
            self.assertEqual(remember_headers["authorization"], "Bearer bearer-token")
            self.assertIn("multipart/form-data", remember_headers["content-type"])
            fields = remember["fields"]
            self.assertEqual(fields["raw_data"], ["user: alpha\ntool: beta"])
            self.assertEqual(fields["datasetName"], [dataset])
            self.assertEqual(fields["run_in_background"], ["false"])
            self.assertNotIn("session_id", fields)

            result = adapter.retrieve("current owner", top_k=8)
            recall = _Capture.received[-1]
            recall_headers = {
                key.lower(): value for key, value in recall["headers"].items()
            }
            self.assertEqual(recall["path"], "/api/v1/recall")
            self.assertEqual(recall_headers["authorization"], "Bearer bearer-token")
            self.assertEqual(
                recall["payload"],
                {
                    "query": "current owner",
                    "topK": 8,
                    "searchType": "HYBRID_COMPLETION",
                    "datasets": [dataset],
                },
            )
            self.assertNotIn("top_k", recall["payload"])
            self.assertEqual(result, ["ctx found", "ans found"])

            usage = adapter.drain_usage()
            self.assertEqual((usage.input_tokens, usage.output_tokens), (20, 7))
            self.assertIsNone(adapter.drain_usage())

            self.assertTrue(adapter.healthcheck())
            self.assertEqual(_Capture.received[-1]["path"], "/health")

    def test_keyless_recall_uses_only_context(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = CogneeAdapter(base_url=self.base_url, mode="live")
            adapter.retrieve("q", top_k=8)
        payload = _Capture.received[-1]["payload"]
        headers = {key.lower() for key in _Capture.received[-1]["headers"]}
        self.assertIs(payload["onlyContext"], True)
        self.assertNotIn("authorization", headers)


class CogneeFallbackTest(unittest.TestCase):
    def test_mode_switches_and_isolation(self):
        for env in (
            {"MEMROI_COGNEE_MOCK": "1"},
            {"MEMROI_COGNEE_MODE": "fallback"},
            {"MEMROI_ADAPTER_MODE": "fallback"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                adapter = CogneeAdapter(dataset_prefix="memroi")
                self.assertEqual(adapter.mode, "fallback")
                self.assertTrue(adapter.healthcheck())
                self.assertIsNone(adapter.drain_usage())
                self.assertEqual(
                    adapter.deviations,
                    [
                        "top_k_6_pilot_to_8",
                        "keyless_embedding_1024d",
                        "fallback_retrieval",
                    ],
                )
                self.assertEqual(adapter.limits["top_k"], 8)
                self.assertEqual(adapter.limits["embedding_dimensions"], 1024)
                adapter.ingest([{"role": "user", "content": "alpha memory"}])
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                first_dataset = adapter.dataset
                adapter.reset()
                self.assertNotEqual(adapter.dataset, first_dataset)
                self.assertEqual(adapter.retrieve("alpha"), [])
                self.assertEqual(adapter.version, "1.6.10")
                self.assertEqual(adapter.license, "Apache-2.0")

    def test_synthetic_and_real_are_self_tests(self):
        for corpus, rubric, expected in (
            (MINI_CORPUS, MINI_RUBRIC, {"passed": 3, "failed": 0}),
            (CORPUS, RUBRIC, {"passed": 24, "failed": 0}),
        ):
            with self.subTest(corpus=corpus.name):
                with patch.dict(os.environ, {"MEMROI_COGNEE_MOCK": "1"}, clear=True):
                    with tempfile.TemporaryDirectory() as tmp:
                        report = run(
                            corpus,
                            rubric,
                            "cognee",
                            Path(tmp) / "report.json",
                            config=Config(),
                            provider_name="mock",
                        )
                self.assertEqual(report["summary"], expected)
                self.assertEqual(report["adapter_mode"], "fallback")
                self.assertEqual(report["manifest"]["adapter_version"], "1.6.10")
                self.assertEqual(report["manifest"]["parity_status"], "non-parity")
                self.assertIn("top_k_6_pilot_to_8", report["manifest"]["deviations"])
                self.assertIn(
                    "keyless_embedding_1024d", report["manifest"]["deviations"]
                )
                self.assertIn("fallback_retrieval", report["manifest"]["deviations"])
                self.assertEqual(report["manifest"]["limits"]["top_k"], 8)
                self.assertEqual(report["cost"]["memory_cost_status"], "unmetered")
                self.assertTrue(report["self_test"])


if __name__ == "__main__":
    unittest.main()
