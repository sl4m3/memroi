"""Supermemory Local: v5/legacy payloads (loopback) + fallback self-tests."""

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

from adapters.supermemory import SupermemoryAdapter  # noqa: E402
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
        path = self.path
        if path.endswith("/search"):
            body = {
                "results": [{"id": "1", "memory": "found memory"}],
                "usage": {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12},
            }
        else:
            body = {"id": "doc", "status": "queued"}
        self._reply(body)

    def do_DELETE(self):
        self._capture("DELETE")
        self._reply({"status": "deleted"})

    def do_GET(self):
        self._capture("GET")
        if self.path == "/v3/health":
            self._reply({"status": "ok"})
            return
        if self.path.startswith("/v3/documents/"):
            self._reply({"id": "doc", "status": "done", "dreamingStatus": "done"})
            return
        self._reply({})

    def log_message(self, *args):
        return None


class SupermemoryPayloadTest(unittest.TestCase):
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

    def test_v5_namespace_document_search_and_reset(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = SupermemoryAdapter(
                base_url=self.base_url,
                api_key="local-key",
                mode="live",
                api_mode="v5",
            )
            self.assertEqual(adapter.version, "0.0.9")
            self.assertIn("proprietary/lite", adapter.license)
            self.assertNotEqual(adapter.license, "MIT")
            self.assertIn("api_v5_vs_pilot_v4", adapter.deviations)
            namespace = adapter.namespace
            adapter.ingest(
                [
                    {"role": "user", "content": "alpha"},
                    {"role": "tool", "content": "beta"},
                ]
            )
            self.assertEqual(len(_Capture.received), 1)
            entry = _Capture.received[0]
            headers = {
                key.lower(): value for key, value in entry["headers"].items()
            }
            self.assertEqual(entry["method"], "POST")
            self.assertEqual(entry["path"], f"/ns/{namespace}/document")
            self.assertEqual(headers["authorization"], "Bearer local-key")
            self.assertEqual(set(entry["payload"]), {"content", "id", "dreaming"})
            self.assertEqual(entry["payload"]["content"], "user: alpha\ntool: beta")
            self.assertEqual(entry["payload"]["dreaming"], "instant")

            result = adapter.retrieve("current owner", top_k=8)
            search = _Capture.received[-1]
            self.assertEqual(search["path"], f"/ns/{namespace}/search")
            self.assertEqual(
                search["payload"],
                {
                    "query": "current owner",
                    "searchMode": "hybrid",
                    "limit": 8,
                    "threshold": 0.0,
                },
            )
            self.assertNotIn("top_k", search["payload"])
            self.assertEqual(result, ["found memory"])

            usage = adapter.drain_usage()
            self.assertEqual((usage.input_tokens, usage.output_tokens), (9, 3))
            self.assertIsNone(adapter.drain_usage())

            self.assertTrue(adapter.healthcheck())
            self.assertEqual(_Capture.received[-1]["path"], "/v3/health")

            adapter.reset()
            deletion = _Capture.received[-1]
            self.assertEqual(deletion["method"], "DELETE")
            self.assertEqual(deletion["path"], f"/ns/{namespace}")
            self.assertNotEqual(adapter.namespace, namespace)

    def test_legacy_v3_v4_payloads_and_reset(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = SupermemoryAdapter(
                base_url=self.base_url,
                api_key="local-key",
                mode="live",
                api_mode="legacy",
            )
            self.assertIn("api_legacy_v3_v4_sunset_2026_12_31", adapter.deviations)
            tag = adapter.namespace
            adapter.ingest([{"role": "user", "content": "alpha"}])
            ingest = _Capture.received[-2]
            self.assertEqual(ingest["path"], "/v3/documents")
            self.assertEqual(
                set(ingest["payload"]),
                {"content", "containerTag", "customId", "dreaming"},
            )
            self.assertEqual(ingest["payload"]["containerTag"], tag)
            self.assertEqual(ingest["payload"]["content"], "alpha")
            self.assertEqual(ingest["payload"]["dreaming"], "instant")
            self.assertTrue(
                any(
                    e["method"] == "GET" and e["path"] == "/v3/documents/doc"
                    for e in _Capture.received
                )
            )

            adapter.retrieve("current owner", top_k=8)
            search = _Capture.received[-1]
            self.assertEqual(search["path"], "/v4/search")
            self.assertEqual(
                search["payload"],
                {
                    "q": "current owner",
                    "containerTag": tag,
                    "limit": 8,
                    "searchMode": "hybrid",
                    "threshold": 0.0,
                    "include": {"relatedMemories": True},
                },
            )
            self.assertNotIn("top_k", search["payload"])
            adapter.reset()
            self.assertEqual(_Capture.received[-1]["path"], f"/v3/container-tags/{tag}")
            self.assertTrue(
                all("/ns/" not in entry["path"] for entry in _Capture.received)
            )

    def test_supermemory_local_env_vars_work(self):
        with patch.dict(
            os.environ,
            {
                "MEMROI_SUPERMEMORY_LOCAL_BASE_URL": self.base_url,
                "MEMROI_SUPERMEMORY_LOCAL_API_KEY": "k-local",
                "MEMROI_SUPERMEMORY_LOCAL_MODE": "live",
                "MEMROI_SUPERMEMORY_LOCAL_API_MODE": "legacy",
            },
            clear=True,
        ):
            adapter = SupermemoryAdapter()
            self.assertEqual(adapter.mode, "live")
            self.assertEqual(adapter.api_mode, "legacy")
            self.assertEqual(adapter.base_url, self.base_url)
            self.assertEqual(adapter.api_key, "k-local")

    def test_live_requires_key_and_valid_api_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                SupermemoryAdapter(base_url=self.base_url, mode="live")
            with self.assertRaises(ValueError):
                SupermemoryAdapter(
                    base_url=self.base_url,
                    api_key="local-key",
                    mode="live",
                    api_mode="v9",
                )

    def test_close_deletes_last_namespace_or_tag(self):
        for api_mode, expected_suffix in (
            ("v5", "/ns/{namespace}"),
            ("legacy", "/v3/container-tags/{namespace}"),
        ):
            with (
                self.subTest(api_mode=api_mode),
                patch.dict(os.environ, {}, clear=True),
            ):
                _Capture.received = []
                adapter = SupermemoryAdapter(
                    base_url=self.base_url,
                    api_key="local-key",
                    mode="live",
                    api_mode=api_mode,
                )
                namespace = adapter.namespace
                adapter.ingest([{"role": "user", "content": "alpha"}])
                adapter.close()
                deletes = [
                    entry["path"]
                    for entry in _Capture.received
                    if entry["method"] == "DELETE"
                ]
                expected = expected_suffix.format(namespace=namespace)
                self.assertEqual(deletes, [expected])
                adapter.close()
                self.assertEqual(
                    len(
                        [
                            entry
                            for entry in _Capture.received
                            if entry["method"] == "DELETE"
                        ]
                    ),
                    1,
                )


class SupermemoryFallbackTest(unittest.TestCase):
    def test_mock_switches_and_isolation(self):
        for env in (
            {"MEMROI_SUPERMEMORY_MOCK": "1"},
            {"MEMROI_SUPERMEMORY_LOCAL_MOCK": "1"},
            {"MEMROI_SUPERMEMORY_MODE": "fallback"},
            {"MEMROI_ADAPTER_MODE": "fallback"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                adapter = SupermemoryAdapter()
                self.assertEqual(adapter.mode, "fallback")
                self.assertTrue(adapter.healthcheck())
                self.assertIsNone(adapter.drain_usage())
                deviations = adapter.deviations
                self.assertIn("limit_10_to_8", deviations)
                self.assertIn("threshold_0_0_vs_default", deviations)
                self.assertIn(
                    "embedding_768_local_vs_pilot_2000_unverified", deviations
                )
                self.assertIn("api_v5_vs_pilot_v4", deviations)
                self.assertIn("fallback_retrieval", deviations)
                self.assertEqual(adapter.limits["lite_document_limit"], 10000)
                adapter.ingest([{"role": "user", "content": "alpha memory"}])
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                adapter.close()
                self.assertEqual(adapter.retrieve("alpha"), ["alpha memory"])
                old_namespace = adapter.namespace
                adapter.reset()
                self.assertNotEqual(adapter.namespace, old_namespace)
                self.assertEqual(adapter.retrieve("alpha"), [])

    def test_synthetic_and_real_are_self_tests(self):
        for api_mode, env in (
            ("v5", {"MEMROI_SUPERMEMORY_MOCK": "1"}),
            ("legacy", {"MEMROI_SUPERMEMORY_LOCAL_MOCK": "1"}),
        ):
            for corpus, rubric, expected in (
                (MINI_CORPUS, MINI_RUBRIC, {"passed": 3, "failed": 0}),
                (CORPUS, RUBRIC, {"passed": 24, "failed": 0}),
            ):
                with self.subTest(api_mode=api_mode, corpus=corpus.name):
                    env = dict(env, MEMROI_SUPERMEMORY_API_MODE=api_mode)
                    with patch.dict(os.environ, env, clear=True):
                        with tempfile.TemporaryDirectory() as tmp:
                            report = run(
                                corpus,
                                rubric,
                                "supermemory_local",
                                Path(tmp) / "report.json",
                                config=Config(),
                                provider_name="mock",
                            )
                    self.assertEqual(report["summary"], expected)
                    self.assertEqual(report["adapter_mode"], "fallback")
                    self.assertEqual(report["manifest"]["adapter_version"], "0.0.9")
                    self.assertEqual(report["manifest"]["parity_status"], "non-parity")
                    deviations = report["manifest"]["deviations"]
                    self.assertIn("limit_10_to_8", deviations)
                    self.assertIn("fallback_retrieval", deviations)
                    if api_mode == "v5":
                        self.assertIn("api_v5_vs_pilot_v4", deviations)
                    else:
                        self.assertIn("api_legacy_v3_v4_sunset_2026_12_31", deviations)
                    self.assertEqual(report["manifest"]["limits"]["api_mode"], api_mode)
                    self.assertEqual(report["cost"]["memory_cost_status"], "unmetered")
                    self.assertTrue(report["self_test"])


if __name__ == "__main__":
    unittest.main()
