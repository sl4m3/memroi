"""Tests for HttpGenericAdapter, external plugin loading, and scaffold-adapter."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.http_generic import HttpGenericAdapter  # noqa: E402
from harness.bundle_verify import verify_bundle  # noqa: E402
from harness.cli import main as cli_main  # noqa: E402
from harness.spec import ArmSpec, experiment_spec_from_dict  # noqa: E402
from harness.station import run_experiment  # noqa: E402


class _CustomServiceHandler(BaseHTTPRequestHandler):
    received: list[dict[str, Any]] = []

    def _reply(self, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        type(self).received.append({"method": "GET", "path": self.path})
        self._reply({"status": "ok"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length)) if length else {}
        type(self).received.append(
            {
                "method": "POST",
                "path": self.path,
                "headers": dict(self.headers),
                "payload": payload,
            }
        )
        if self.path == "/v1/search":
            self._reply(
                {
                    "data": {"memories": [{"text": "stored deployment 2026-07-24"}]},
                    "usage": {"input_tokens": 11, "output_tokens": 4},
                }
            )
            return
        self._reply({"ok": True, "usage": {"input_tokens": 5, "output_tokens": 2}})

    def log_message(self, *args: object) -> None:
        return None


class PluginAdaptersTest(unittest.TestCase):
    def setUp(self) -> None:
        _CustomServiceHandler.received = []
        self.server = HTTPServer(("127.0.0.1", 0), _CustomServiceHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_http_generic_live_custom_paths_headers_and_fallback(self) -> None:
        adapter = HttpGenericAdapter(
            base_url=self.base_url,
            api_key="my-secret",
            mode="live",
            auth_header="X-API-Key",
            auth_prefix="",
            ingest_path="/v1/memories",
            retrieve_path="/v1/search",
            reset_path="/v1/reset",
            health_path="/v1/health",
            ingest_body_key="messages",
            retrieve_query_key="q",
            retrieve_top_k_key="limit",
            namespace_key="space",
            response_items_path="data.memories",
            version="2.1.0",
        )
        self.assertTrue(adapter.healthcheck())
        self.assertEqual(_CustomServiceHandler.received[-1]["path"], "/v1/health")

        ns = adapter.namespace
        adapter.ingest([{"role": "user", "content": "deploy window 2026-07-24"}])
        ingest_req = _CustomServiceHandler.received[-1]
        self.assertEqual(ingest_req["path"], "/v1/memories")
        self.assertEqual(
            {k.lower(): v for k, v in ingest_req["headers"].items()}["x-api-key"],
            "my-secret",
        )
        self.assertEqual(ingest_req["payload"]["space"], ns)
        self.assertEqual(len(ingest_req["payload"]["messages"]), 1)

        hits = adapter.retrieve("deployment", top_k=5)
        search_req = _CustomServiceHandler.received[-1]
        self.assertEqual(search_req["path"], "/v1/search")
        self.assertEqual(
            search_req["payload"], {"q": "deployment", "limit": 5, "space": ns}
        )
        self.assertEqual(hits, ["stored deployment 2026-07-24"])

        usage = adapter.drain_usage()
        self.assertEqual((usage.input_tokens, usage.output_tokens), (16, 6))

        adapter.reset()
        self.assertEqual(_CustomServiceHandler.received[-1]["path"], "/v1/reset")
        adapter.close()

        # Fallback mode stays offline
        fb = HttpGenericAdapter(mode="fallback")
        fb.ingest([{"role": "user", "content": "alpha fact"}])
        self.assertEqual(fb.retrieve("alpha"), ["alpha fact"])

    def test_scaffold_adapter_loads_externally_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            adapter_file = tmp_path / "my_custom_mem.py"
            rc = cli_main(
                [
                    "scaffold-adapter",
                    "my_custom_mem",
                    "--output",
                    str(adapter_file),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(adapter_file.is_file())

            spec = experiment_spec_from_dict(
                {
                    "name": "external-plugin-run",
                    "suite": "mini",
                    "agent_llm": {"provider": "mock"},
                    "memory_llm": {"provider": "mock"},
                    "arms": [
                        {
                            "adapter": f"{adapter_file}:MyCustomMemAdapter",
                            "mode": "fallback",
                            "notes": "Loaded dynamically from external path",
                        }
                    ],
                }
            )
            result = run_experiment(spec, tmp_path / "out")
            self.assertEqual(len(result["arms"]), 1)
            self.assertEqual(result["arms"][0]["adapter"], "my_custom_mem")

            bundle_dir = (
                tmp_path / "out" / "external-plugin-run" / "my_custom_mem_MyCustomMemAdapter"
            )
            ver = verify_bundle(bundle_dir)
            self.assertTrue(ver.ok, ver.to_dict())

    def test_armspec_to_dict_omits_empty_adapter_options(self) -> None:
        plain = ArmSpec(adapter="mem0")
        self.assertNotIn("adapter_options", plain.to_dict())
        custom = ArmSpec(
            adapter="http_generic", adapter_options={"ingest_path": "/v2/add"}
        )
        self.assertEqual(custom.to_dict()["adapter_options"], {"ingest_path": "/v2/add"})


if __name__ == "__main__":
    unittest.main()
