"""OpenRouter key-usage billing reconciliation tests."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.billing import (  # noqa: E402
    capture_key_usage,
    combine_key_usage_segments,
    openrouter_keys,
    reconcile_key_usage,
)


class _KeyUsageHandler(BaseHTTPRequestHandler):
    usages: list[float] = []
    auth_headers: list[str | None] = []

    def do_GET(self) -> None:
        type(self).auth_headers.append(self.headers.get("Authorization"))
        if not type(self).usages:
            self.send_response(500)
            self.end_headers()
            return
        usage = type(self).usages.pop(0)
        body = json.dumps({"data": {"usage": usage}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        return None


class BillingReconciliationTest(unittest.TestCase):
    def setUp(self) -> None:
        _KeyUsageHandler.usages = []
        _KeyUsageHandler.auth_headers = []
        self.server = HTTPServer(("127.0.0.1", 0), _KeyUsageHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.key_url = f"http://127.0.0.1:{self.server.server_address[1]}/api/v1/key"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_openrouter_keys_deduplicates_and_filters(self) -> None:
        secret = "sk-or-secret-123"
        keys = openrouter_keys(
            ("agent", "openrouter", secret),
            ("memory", "openrouter", secret),
            ("ignored", "openai", "sk-other"),
            ("empty", "openrouter", ""),
        )
        self.assertEqual(len(keys), 1)
        entry = next(iter(keys.values()))
        self.assertEqual(entry["roles"], ["agent", "memory"])

    def test_capture_reconcile_and_combine_segments_without_leaking_secrets(self) -> None:
        secret = "sk-or-secret-xyz"
        keys = openrouter_keys(("agent", "openrouter", secret))
        _KeyUsageHandler.usages = [10.0, 10.425]

        before = capture_key_usage(keys, key_url=self.key_url)
        after = capture_key_usage(keys, key_url=self.key_url)
        reconciled = reconcile_key_usage(before, after)
        self.assertEqual(reconciled["status"], "known")
        self.assertEqual(reconciled["billed_key_delta_usd"], 0.425)
        self.assertEqual(_KeyUsageHandler.auth_headers, [f"Bearer {secret}", f"Bearer {secret}"])

        combined = combine_key_usage_segments(
            [reconciled, {"status": "known", "billed_key_delta_usd": 0.175}]
        )
        self.assertEqual(combined["status"], "known")
        self.assertEqual(combined["billed_key_delta_usd"], 0.6)

        serialized = json.dumps(
            {"before": before, "after": after, "reconciled": reconciled, "combined": combined}
        )
        self.assertNotIn(secret, serialized)

    def test_unavailable_when_endpoint_fails(self) -> None:
        secret = "sk-or-secret-err"
        keys = openrouter_keys(("agent", "openrouter", secret))
        _KeyUsageHandler.usages = [1.0]
        before = capture_key_usage(keys, key_url=self.key_url)
        after = capture_key_usage(keys, key_url=self.key_url)
        reconciled = reconcile_key_usage(before, after)
        self.assertEqual(reconciled["status"], "unavailable")
        self.assertIsNone(reconciled["billed_key_delta_usd"])

        combined = combine_key_usage_segments([reconciled])
        self.assertEqual(combined["status"], "unavailable")
        self.assertIsNone(combined["billed_key_delta_usd"])


if __name__ == "__main__":
    unittest.main()
