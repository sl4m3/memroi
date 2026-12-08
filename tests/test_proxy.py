"""ServiceMeteringProxy, Identity Firewall, and runner integration tests."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config import Config  # noqa: E402
from harness.proxy import ServiceMeteringProxy, UpstreamConfig  # noqa: E402
from harness.runner import run  # noqa: E402

MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"


class _MockUpstreamHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    next_status: int = 200
    health_ready_payload: dict[str, Any] | None = None

    def do_GET(self) -> None:
        if self.path == "/health/ready" and type(self).health_ready_payload is not None:
            encoded = json.dumps(type(self).health_ready_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        type(self).requests.append(
            {
                "path": self.path,
                "headers": dict(self.headers),
                "body": body,
            }
        )
        status = type(self).next_status
        type(self).next_status = 200
        if status >= 400:
            resp = {"error": "upstream_failure"}
        elif self.path.endswith("/embeddings"):
            resp = {
                "data": [{"embedding": [0.1, 0.2]}],
                "usage": {"total_tokens": 50},
            }
        else:
            resp = {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 200,
                    "prompt_tokens_details": {"cached_tokens": 50},
                    "completion_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            }
        encoded = json.dumps(resp).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args: object) -> None:
        return None


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get_json(url: str) -> tuple[int, dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class ServiceMeteringProxyTest(unittest.TestCase):
    def setUp(self) -> None:
        _MockUpstreamHandler.requests = []
        _MockUpstreamHandler.next_status = 200
        _MockUpstreamHandler.health_ready_payload = None
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
        self.upstream_thread = threading.Thread(
            target=self.upstream.serve_forever, daemon=True
        )
        self.upstream_thread.start()
        self.upstream_url = (
            f"http://127.0.0.1:{self.upstream.server_address[1]}/v1"
        )

    def tearDown(self) -> None:
        self.upstream.shutdown()
        self.upstream.server_close()
        self.upstream_thread.join(timeout=5)

    def test_chat_embedding_metering_identity_firewall_and_ledger(self) -> None:
        secret = "sk-top-secret-upstream-key"
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "proxy.jsonl"
            proxy = ServiceMeteringProxy(
                chat_upstream=UpstreamConfig(
                    base_url=self.upstream_url,
                    api_key=secret,
                    model="chat-model",
                    provider_route="google-vertex",
                ),
                embedding_upstream=UpstreamConfig(
                    base_url=self.upstream_url,
                    api_key=secret,
                    model="embed-model",
                    dimensions=1024,
                    model_aliases=("legacy-embed",),
                ),
                ledger_path=ledger,
            )
            with proxy:
                base = f"http://127.0.0.1:{proxy.port}/v1"
                status, health = _get_json(f"{base}/health")
                self.assertEqual(status, 200)
                self.assertEqual(health["status"], "ok")
                status, models = _get_json(f"{base}/models")
                self.assertEqual(status, 200)
                self.assertEqual(
                    [item["id"] for item in models["data"]],
                    ["chat-model", "embed-model"],
                )

                self.assertIsNone(proxy.drain_usage())

                # LiteLLM-style openai/<model> prefix canonicalized; route injected; client dummy key replaced
                status, _ = _post_json(
                    f"{base}/chat/completions",
                    {"model": "openai/chat-model", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": "Bearer local-dummy"},
                )
                self.assertEqual(status, 200)
                forwarded_chat = _MockUpstreamHandler.requests[-1]
                self.assertEqual(forwarded_chat["body"]["model"], "chat-model")
                self.assertEqual(
                    forwarded_chat["body"]["provider"],
                    {"only": ["google-vertex"], "allow_fallbacks": False},
                )
                self.assertEqual(forwarded_chat["headers"]["Authorization"], f"Bearer {secret}")

                # Embedding alias canonicalized and dimensions bound
                status, _ = _post_json(
                    f"{base}/embeddings",
                    {"model": "legacy-embed", "input": "hello"},
                )
                self.assertEqual(status, 200)
                forwarded_emb = _MockUpstreamHandler.requests[-1]
                self.assertEqual(forwarded_emb["body"]["model"], "embed-model")
                self.assertEqual(forwarded_emb["body"]["dimensions"], 1024)

                # Identity firewall rejections never reach upstream
                before_count = len(_MockUpstreamHandler.requests)
                for bad_path, bad_body in (
                    ("/chat/completions", {"model": "wrong-model", "messages": []}),
                    (
                        "/chat/completions",
                        {
                            "model": "chat-model",
                            "messages": [],
                            "provider": {"only": ["other-route"], "allow_fallbacks": False},
                        },
                    ),
                    ("/embeddings", {"model": "embed-model", "input": "x", "dimensions": 512}),
                ):
                    code, err = _post_json(f"{base}{bad_path}", bad_body)
                    self.assertEqual(code, 400)
                    self.assertIn("error", err)
                self.assertEqual(len(_MockUpstreamHandler.requests), before_count)

                # Upstream 500 counts as failed_calls
                _MockUpstreamHandler.next_status = 500
                code, _ = _post_json(
                    f"{base}/chat/completions",
                    {"model": "chat-model", "messages": []},
                )
                self.assertEqual(code, 500)

                drained = proxy.drain_usage()
                self.assertIsNotNone(drained)
                assert drained is not None
                self.assertEqual(drained.input_tokens, 250)
                self.assertEqual(drained.cached_input_tokens, 50)
                self.assertEqual(drained.output_tokens, 30)
                self.assertEqual(drained.reasoning_tokens, 10)
                self.assertEqual(proxy.chat_usage.input_tokens, 200)
                self.assertEqual(proxy.embedding_usage.input_tokens, 50)
                self.assertEqual(drained.successful_calls, 2)
                self.assertEqual(drained.failed_calls, 1)
                self.assertIsNone(proxy.drain_usage())
                self.assertEqual(proxy.call_count, 3)
                self.assertEqual(proxy.total_usage, drained)

            ledger_text = ledger.read_text(encoding="utf-8")
            self.assertNotIn(secret, ledger_text)
            self.assertNotIn("local-dummy", ledger_text)
            lines = [json.loads(line) for line in ledger_text.splitlines() if line]
            self.assertEqual(len(lines), 3)

    def test_health_ready_passthrough_and_fallback(self) -> None:
        proxy = ServiceMeteringProxy(
            chat_upstream=UpstreamConfig(base_url=self.upstream_url, model="chat-model"),
            embedding_upstream=UpstreamConfig(
                base_url=self.upstream_url,
                model="embed-model",
                dimensions=2048,
            ),
        )
        with proxy:
            root_url = f"http://127.0.0.1:{proxy.port}"
            status, fallback = _get_json(f"{root_url}/health/ready")
            self.assertEqual(status, 200)
            self.assertEqual(fallback["status"], "ready")
            self.assertEqual(fallback["embedding_model"], "embed-model")
            self.assertEqual(fallback["embedding_dimensions"], 2048)
            self.assertTrue(
                str(fallback["embedding_fingerprint"]).startswith("sha256:")
            )

            _MockUpstreamHandler.health_ready_payload = {
                "status": "ready",
                "embedding_fingerprint": "sha256:upstream-fp-123",
                "embedding_model": "embed-model",
                "embedding_dimensions": 2048,
            }
            status, passthrough = _get_json(f"{root_url}/health/ready")
            self.assertEqual(status, 200)
            self.assertEqual(
                passthrough["embedding_fingerprint"], "sha256:upstream-fp-123"
            )

    def test_decisions_passthrough_and_metering(self) -> None:
        proxy = ServiceMeteringProxy(
            chat_upstream=UpstreamConfig(base_url=self.upstream_url, model="chat-model")
        )
        with proxy:
            root_url = f"http://127.0.0.1:{proxy.port}"
            status, payload = _post_json(
                f"{root_url}/api/alpha/decisions",
                {"model": "typesafe/jev-1.14", "input": "keep_new"},
            )
            self.assertEqual(status, 200)
            self.assertIn("choices", payload)
            self.assertEqual(len(_MockUpstreamHandler.requests), 1)
            self.assertEqual(_MockUpstreamHandler.requests[0]["path"], "/alpha/decisions")
            self.assertEqual(proxy.call_count, 1)
            self.assertEqual(proxy.chat_usage.input_tokens, 200)
            self.assertEqual(proxy.chat_usage.output_tokens, 30)
            self.assertEqual(proxy.chat_usage.reasoning_tokens, 10)


class RunnerWithProxyTest(unittest.TestCase):
    def test_runner_records_proxy_metered_memory_cost(self) -> None:
        _MockUpstreamHandler.requests = []
        _MockUpstreamHandler.next_status = 200
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}/v1"

        proxy = ServiceMeteringProxy(
            chat_upstream=UpstreamConfig(base_url=upstream_url, model="chat-model")
        )
        proxy_url = proxy.start()

        class _FakeMem0Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length))
                if self.path == "/memories":
                    _post_json(
                        f"{proxy_url}/chat/completions",
                        {"model": "chat-model", "messages": [{"role": "user", "content": "x"}]},
                    )
                    resp = {"results": [{"id": "1"}]}
                else:
                    resp = {"results": [{"memory": "stored fact"}]}
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args: object) -> None:
                return None

        mem0_server = HTTPServer(("127.0.0.1", 0), _FakeMem0Handler)
        mem0_thread = threading.Thread(target=mem0_server.serve_forever, daemon=True)
        mem0_thread.start()
        mem0_url = f"http://127.0.0.1:{mem0_server.server_address[1]}"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "report.json"
                cfg = Config(mem0_base_url=mem0_url, mem0_mock=False)
                report = run(
                    MINI_CORPUS,
                    MINI_RUBRIC,
                    "mem0",
                    output,
                    config=cfg,
                    provider_name="mock",
                    memory_proxy=proxy,
                )
            cost = report["cost"]
            self.assertEqual(cost["cost_scope"], "agent+memory")
            self.assertEqual(cost["memory_cost_status"], "proxy_metered")
            self.assertGreater(cost["memory_cost_usd"], 0.0)
            self.assertEqual(
                report["manifest"]["metering_point"],
                "provider_boundary+service_proxy",
            )
            self.assertGreater(cost["memory_usage"]["input_tokens"], 0)
        finally:
            mem0_server.shutdown()
            mem0_server.server_close()
            mem0_thread.join(timeout=5)
            proxy.stop()
            upstream.shutdown()
            upstream.server_close()
            upstream_thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
