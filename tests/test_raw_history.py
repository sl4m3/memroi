"""Raw-history baseline: full history, no headers, amplification 1.0."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.raw_history import RawHistoryAdapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402

CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"
RUBRIC = ROOT / "data/memory-lifecycle-2026-11-22/rubric.json"


class RawHistoryAdapterTest(unittest.TestCase):
    def test_full_history_regardless_of_top_k(self):
        adapter = RawHistoryAdapter()
        events = [{"content": f"event-{index}", "role": "user"} for index in range(12)]
        adapter.ingest(events)
        expected = [f"event-{index}" for index in range(12)]
        self.assertEqual(adapter.retrieve("q", top_k=1), expected)
        self.assertEqual(adapter.retrieve("q", top_k=2), expected)
        self.assertEqual(adapter.retrieve("q", top_k=8), expected)
        self.assertEqual(adapter.retrieve("q", top_k=0), expected)
        self.assertEqual(adapter.version, "0.1.0")

    def test_raw_content_without_role_headers(self):
        adapter = RawHistoryAdapter()
        adapter.ingest([{"content": "plain", "role": "tool", "tool_name": "shell"}])
        self.assertEqual(adapter.retrieve("q"), ["plain"])


class RealCorpusBaselineTest(unittest.TestCase):
    def test_mock_run_is_twenty_four_of_twenty_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            report = run(
                CORPUS,
                RUBRIC,
                "raw_history",
                output,
                config=Config(),
                provider_name="mock",
            )
            self.assertTrue(output.exists())
            self.assertEqual(report["summary"], {"passed": 24, "failed": 0})

        cost = report["cost"]
        self.assertEqual(cost["cost_scope"], "agent_only")
        self.assertEqual(cost["memory_cost_status"], "not_applicable")
        self.assertEqual(cost["memory_cost_usd"], 0.0)
        self.assertIsNone(cost["memory_usage"])
        self.assertEqual(cost["token_amplification_vs_raw_history"], 1.0)
        self.assertEqual(cost["baseline_input_tokens"], cost["usage"]["input_tokens"])
        self.assertTrue(report["self_test"])
        self.assertIsNone(report["manifest"]["prompt_hash"])
        self.assertEqual(report["manifest"]["prompt_hash_kind"], "none")
        self.assertEqual(report["manifest"]["adapter_version"], "0.1.0")
        self.assertEqual(report["manifest"]["adapter_mode"], "live")
        self.assertEqual(report["manifest"]["parity_status"], "parity")
        self.assertEqual(report["manifest"]["deviations"], [])
        self.assertEqual(report["manifest"]["limits"], {})
        self.assertEqual(report["manifest"]["metering_point"], "provider_boundary")
        self.assertEqual(len(report["manifest"]["corpus_sha256"]), 64)
        self.assertEqual(len(report["manifest"]["rubric_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
