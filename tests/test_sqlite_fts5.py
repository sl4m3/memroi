"""Tests for the stdlib SQLite FTS5 lexical retrieval baseline adapter."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import get_adapter  # noqa: E402
from adapters.sqlite_fts5 import SqliteFts5Adapter  # noqa: E402
from harness.bundle_verify import verify_bundle  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.spec import experiment_spec_from_dict  # noqa: E402
from harness.station import run_experiment  # noqa: E402


class SqliteFts5AdapterTest(unittest.TestCase):
    def test_bm25_ranking_top_k_punctuation_and_reset_isolation(self) -> None:
        adapter = get_adapter("sqlite_fts5", Config.from_env())
        self.assertIsInstance(adapter, SqliteFts5Adapter)
        self.assertTrue(adapter.health()["ok"])

        adapter.ingest(
            [
                {"role": "user", "content": "Unrelated planning note about typography."},
                {"role": "assistant", "content": "Approved deployment window 2026-07-24 by Miguel Santos."},
                {"role": "user", "content": "Budget capped at 145000 USD for Q3."},
            ]
        )
        # Special punctuation / SQL syntax characters must not raise OperationalError
        hits = adapter.retrieve('What is the "deployment" window? (budget: [Q3]*)', top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertTrue(any("deployment window" in h for h in hits))

        # No matching tokens falls back cleanly to most recent documents
        fallback_hits = adapter.retrieve("nonexistentxyzterm ???", top_k=1)
        self.assertEqual(len(fallback_hits), 1)
        self.assertIn("145000 USD", fallback_hits[0])

        # top_k=0 returns empty list
        self.assertEqual(adapter.retrieve("deployment", top_k=0), [])

        # reset() isolates subsequent scenarios
        adapter.reset()
        self.assertEqual(adapter.retrieve("deployment", top_k=5), [])
        adapter.close()

    def test_station_bundle_marks_agent_only_not_applicable_and_passes_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = experiment_spec_from_dict(
                {
                    "name": "fts5-mini-test",
                    "suite": "mini",
                    "agent_llm": {"provider": "mock"},
                    "memory_llm": {"provider": "mock"},
                    "execution": {"agent_mode": "action_loop", "ingest_granularity": "round"},
                    "arms": [{"adapter": "sqlite_fts5", "mode": "live"}],
                }
            )
            out_dir = Path(tmp) / "runs"
            res = run_experiment(spec, out_dir)
            self.assertEqual(len(res["arms"]), 1)
            arm_dir = out_dir / "fts5-mini-test" / "sqlite_fts5"
            metrics = json.loads((arm_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["adapter"], "sqlite_fts5")
            self.assertEqual(metrics["probes_passed"], 3)
            self.assertEqual(metrics["probes_total"], 3)
            self.assertEqual(metrics["costs"]["cost_scope"], "agent_only")
            self.assertEqual(metrics["costs"]["memory_cost_status"], "not_applicable")
            self.assertIsNone(metrics["tokens"]["memory_llm"])
            self.assertTrue(verify_bundle(arm_dir).ok)


if __name__ == "__main__":
    unittest.main()
