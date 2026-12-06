"""OpenAI-compatible provider hardening tests against a loopback server."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.providers.openai_compatible import (  # noqa: E402
    OpenAICompatibleProvider,
    parse_json_object_response,
)


class ParseJsonObjectResponseTest(unittest.TestCase):
    def test_strips_reasoning_blocks_and_code_fences(self):
        raw = (
            "<think>internal reasoning\nstill thinking</think>\n"
            "<THOUGHT>more thoughts</THOUGHT>\n"
            "<analysis>extra</analysis>\n"
            "```json\n"
            '{"status": "ok", "count": 2}\n'
            "```"
        )
        self.assertEqual(parse_json_object_response(raw), {"status": "ok", "count": 2})

    def test_extracts_object_from_surrounding_text(self):
        raw = 'Here is the result:\n{"owner": "parent"}\nDone.'
        self.assertEqual(parse_json_object_response(raw), {"owner": "parent"})

    def test_rejects_non_object_json(self):
        with self.assertRaises(ValueError):
            parse_json_object_response('["not", "an", "object"]')


class _QueueHandler(BaseHTTPRequestHandler):
    responses: list[tuple[int, dict[str, str], Any]] = []
    requests: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).requests.append(payload)
        status, headers, body = type(self).responses.pop(0)
        encoded = (
            body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args: object) -> None:
        return None


class OpenAICompatibleProviderLoopbackTest(unittest.TestCase):
    def setUp(self) -> None:
        _QueueHandler.responses = []
        _QueueHandler.requests = []
        self.server = HTTPServer(("127.0.0.1", 0), _QueueHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_strips_think_and_fences_and_accumulates_usage(self) -> None:
        _QueueHandler.responses = [
            (
                200,
                {},
                {
                    "choices": [
                        {
                            "message": {
                                "content": "<think>checking</think>\n```json\n{\"mode\": \"strict\"}\n```"
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "prompt_tokens_details": {"cached_tokens": 40},
                        "completion_tokens": 20,
                        "completion_tokens_details": {"reasoning_tokens": 5},
                    },
                },
            )
        ]
        provider = OpenAICompatibleProvider(base_url=self.base_url, model="m1")
        answer = provider.answer(
            probe_id="P1",
            goal="Check mode",
            context=["event"],
            response_fields=["mode"],
        )
        self.assertEqual(answer, {"mode": "strict"})
        self.assertEqual(_QueueHandler.requests[0]["response_format"], {"type": "json_object"})
        self.assertEqual(provider.usage.input_tokens, 100)
        self.assertEqual(provider.usage.cached_input_tokens, 40)
        self.assertEqual(provider.usage.output_tokens, 15)
        self.assertEqual(provider.usage.reasoning_tokens, 5)
        self.assertEqual(provider.usage.successful_calls, 1)
        self.assertEqual(provider.usage.failed_calls, 0)

    def test_response_format_400_falls_back_and_remembers(self) -> None:
        _QueueHandler.responses = [
            (400, {}, {"error": "response_format unsupported"}),
            (
                200,
                {},
                {
                    "choices": [{"message": {"content": '{"field": "v1"}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ),
            (
                200,
                {},
                {
                    "choices": [{"message": {"content": '{"field": "v2"}'}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                },
            ),
        ]
        sleeps: list[float] = []
        provider = OpenAICompatibleProvider(
            base_url=self.base_url, model="m1", sleep_fn=sleeps.append
        )
        first = provider.answer(
            probe_id="P1", goal="g1", context=[], response_fields=["field"]
        )
        second = provider.answer(
            probe_id="P2", goal="g2", context=[], response_fields=["field"]
        )
        self.assertEqual(first, {"field": "v1"})
        self.assertEqual(second, {"field": "v2"})
        self.assertEqual(sleeps, [])
        self.assertEqual(len(_QueueHandler.requests), 3)
        self.assertIn("response_format", _QueueHandler.requests[0])
        self.assertNotIn("response_format", _QueueHandler.requests[1])
        self.assertNotIn("response_format", _QueueHandler.requests[2])
        self.assertEqual(provider.usage.successful_calls, 2)
        self.assertEqual(provider.usage.failed_calls, 0)

    def test_429_retries_with_retry_after_header(self) -> None:
        _QueueHandler.responses = [
            (429, {"Retry-After": "1.5"}, {"error": "rate_limited"}),
            (503, {}, {"error": "upstream_unavailable"}),
            (
                200,
                {},
                {
                    "choices": [{"message": {"content": '{"ok": "yes"}'}}],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 5},
                },
            ),
        ]
        sleeps: list[float] = []
        provider = OpenAICompatibleProvider(
            base_url=self.base_url,
            model="m1",
            max_retries=2,
            sleep_fn=sleeps.append,
        )
        ans = provider.answer(
            probe_id="P1", goal="g", context=[], response_fields=["ok"]
        )
        self.assertEqual(ans, {"ok": "yes"})
        self.assertEqual(sleeps, [1.5, 2.0])
        self.assertEqual(provider.usage.successful_calls, 1)
        self.assertEqual(provider.usage.failed_calls, 0)

    def test_terminal_failure_counts_failed_call_once(self) -> None:
        _QueueHandler.responses = [
            (429, {"Retry-After": "0.5"}, {"error": "rate_limited"}),
            (429, {"Retry-After": "0.5"}, {"error": "rate_limited"}),
        ]
        sleeps: list[float] = []
        provider = OpenAICompatibleProvider(
            base_url=self.base_url,
            model="m1",
            max_retries=1,
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(RuntimeError):
            provider.answer(
                probe_id="P1", goal="g", context=[], response_fields=["ok"]
            )
        self.assertEqual(sleeps, [0.5])
        self.assertEqual(provider.usage.successful_calls, 0)
        self.assertEqual(provider.usage.failed_calls, 1)


if __name__ == "__main__":
    unittest.main()
