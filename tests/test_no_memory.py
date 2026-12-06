"""Lower-bound control baseline: no memory injection."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import NoMemoryAdapter, get_adapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402

MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"


class NoMemoryAdapterTest(unittest.TestCase):
    def test_ingest_and_retrieve_always_empty(self):
        adapter = NoMemoryAdapter()
        self.assertEqual(adapter.name, "no_memory")
        self.assertEqual(adapter.version, "0.1.0")
        self.assertEqual(adapter.mode, "live")
        adapter.ingest([{"role": "user", "content": "fact 1"}, {"role": "tool", "content": "fact 2"}])
        self.assertEqual(adapter.retrieve("fact 1", top_k=8), [])
        adapter.reset()
        self.assertEqual(adapter.retrieve("fact 1", top_k=8), [])
        adapter.close()

    def test_registry_resolves_no_memory(self):
        adapter = get_adapter("no_memory", Config())
        self.assertIsInstance(adapter, NoMemoryAdapter)


class NoMemoryRunnerTest(unittest.TestCase):
    def test_synthetic_run_records_empty_context_and_not_applicable_memory_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "nomem.json"
            report = run(
                MINI_CORPUS,
                MINI_RUBRIC,
                "no_memory",
                output,
                config=Config(),
                provider_name="mock",
            )
            self.assertTrue(output.exists())
            self.assertEqual(report["adapter"], "no_memory")
            self.assertEqual(report["summary"], {"passed": 3, "failed": 0})
            self.assertTrue(all(r["context_items"] == 0 for r in report["records"]))
            cost = report["cost"]
            self.assertEqual(cost["cost_scope"], "agent_only")
            self.assertEqual(cost["memory_cost_status"], "not_applicable")
            self.assertEqual(cost["memory_cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
