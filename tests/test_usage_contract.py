"""D1 contract: optional adapter usage hook, memory cost and parity manifest."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import runner as runner_module  # noqa: E402
from harness.config import Config, adapter_mode  # noqa: E402
from harness.cost import PriceTable, Usage, cost_summary, usage_cost  # noqa: E402
from harness.schema import load_corpus, public_replay  # noqa: E402

MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"
PILOT_VERIFY = ROOT / "results/pilot-2026-11-22/verify.py"

_PER_DRAIN = Usage(
    input_tokens=1000,
    cached_input_tokens=200,
    output_tokens=300,
    successful_calls=1,
    failed_calls=1,
)
_PER_DRAIN_USD = 0.00505


class PlainFakeAdapter:
    """v0.1-style adapter: no metering, no descriptors beyond the minimum."""

    def __init__(self) -> None:
        self.name = "fake"
        self.events: list[str] = []

    def reset(self) -> None:
        self.events = []

    def ingest(self, events: list[dict]) -> None:
        self.events.extend(str(event.get("content", "")) for event in events)

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        return list(self.events[:top_k]) if top_k > 0 else []

    def close(self) -> None:
        self.events = []


class MeteredFakeAdapter(PlainFakeAdapter):
    version = "1.2.3"

    def __init__(
        self,
        *,
        mode: str = "live",
        deviations: list[str] | None = None,
        limits: dict | None = None,
        return_none: bool = False,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.deviations = deviations if deviations is not None else []
        self.limits = limits if limits is not None else {}
        self.return_none = return_none
        self.drain_calls = 0

    def drain_usage(self) -> Usage | None:
        self.drain_calls += 1
        return None if self.return_none else _PER_DRAIN


def _expected_drains() -> int:
    corpus = load_corpus(MINI_CORPUS)
    return sum(
        len(public_replay({"stages": case["stages"]})) for case in corpus["scenarios"]
    )


def _run_fake(adapter: PlainFakeAdapter) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        return runner_module.run(
            MINI_CORPUS,
            MINI_RUBRIC,
            "fake",
            Path(tmp) / "report.json",
            config=Config(),
            provider_name="mock",
        )


class CostSummaryTest(unittest.TestCase):
    def test_memory_usage_is_priced_by_the_harness(self):
        cost = cost_summary(
            [Usage(input_tokens=400, output_tokens=20)],
            passed=2,
            failed=1,
            memory_usage=_PER_DRAIN,
        )
        expected = usage_cost(_PER_DRAIN, PriceTable())
        self.assertEqual(cost["memory_cost_usd"], float(expected))
        self.assertEqual(cost["memory_cost_usd"], _PER_DRAIN_USD)
        self.assertEqual(cost["cost_scope"], "agent+memory")
        self.assertEqual(cost["memory_cost_status"], "adapter_reported")
        self.assertEqual(cost["memory_usage"]["input_tokens"], 1000)
        self.assertEqual(cost["memory_usage"]["failed_billed_calls"], 1)
        # The agent-side total is never mixed with memory cost.
        self.assertEqual(cost["total_usd"], 0.0012)

    def test_memory_usage_overrides_any_adapter_supplied_usd(self):
        cost = cost_summary(
            [Usage()],
            passed=1,
            failed=0,
            memory_usage=_PER_DRAIN,
            memory_cost_usd=999.0,
        )
        self.assertEqual(cost["memory_cost_usd"], _PER_DRAIN_USD)

    def test_without_memory_usage_keeps_v0_1_defaults(self):
        cost = cost_summary([Usage(input_tokens=400)], passed=1, failed=0)
        self.assertEqual(cost["cost_scope"], "agent_only")
        self.assertEqual(cost["memory_cost_status"], "unmetered")
        self.assertIsNone(cost["memory_cost_usd"])
        self.assertIsNone(cost["memory_usage"])

    def test_passed_zero_has_no_cost_per_correct_answer(self):
        cost = cost_summary([Usage()], passed=0, failed=1)
        self.assertIsNone(cost["cost_per_correct_answer_usd"])


class RunnerUsageTest(unittest.TestCase):
    def test_metered_adapter_drains_after_ingest_and_retrieve(self):
        fake = MeteredFakeAdapter()
        expected_drains = _expected_drains()
        with patch.object(runner_module, "get_adapter", return_value=fake):
            report = _run_fake(fake)

        self.assertEqual(report["summary"], {"passed": 3, "failed": 0})
        self.assertEqual(fake.drain_calls, expected_drains)
        cost = report["cost"]
        self.assertEqual(cost["cost_scope"], "agent+memory")
        self.assertEqual(cost["memory_cost_status"], "adapter_reported")
        self.assertEqual(cost["memory_usage"]["input_tokens"], expected_drains * 1000)
        self.assertEqual(cost["memory_usage"]["failed_billed_calls"], expected_drains)
        self.assertAlmostEqual(
            cost["memory_cost_usd"], expected_drains * _PER_DRAIN_USD, places=8
        )

    def test_plain_adapter_has_no_usage_and_still_runs(self):
        fake = PlainFakeAdapter()
        with patch.object(runner_module, "get_adapter", return_value=fake):
            report = _run_fake(fake)
        cost = report["cost"]
        self.assertEqual(report["summary"], {"passed": 3, "failed": 0})
        self.assertEqual(cost["cost_scope"], "agent_only")
        self.assertEqual(cost["memory_cost_status"], "unmetered")
        self.assertIsNone(cost["memory_cost_usd"])
        self.assertIsNone(cost["memory_usage"])

    def test_drain_returning_none_is_unmetered_not_zero_cost(self):
        fake = MeteredFakeAdapter(return_none=True)
        with patch.object(runner_module, "get_adapter", return_value=fake):
            report = _run_fake(fake)
        self.assertGreater(fake.drain_calls, 0)
        cost = report["cost"]
        self.assertEqual(cost["memory_cost_status"], "unmetered")
        self.assertIsNone(cost["memory_cost_usd"])
        self.assertEqual(cost["cost_scope"], "agent_only")


class RunnerManifestTest(unittest.TestCase):
    def test_fallback_and_deviations_are_non_parity(self):
        fake = MeteredFakeAdapter(
            mode="fallback",
            deviations=["service_top_k_6", "mock_retrieval"],
            limits={"top_k": 6, "embedding_dimensions": 2000},
        )
        with patch.object(runner_module, "get_adapter", return_value=fake):
            report = _run_fake(fake)
        manifest = report["manifest"]
        self.assertEqual(manifest["adapter_mode"], "fallback")
        self.assertEqual(report["adapter_mode"], "fallback")
        self.assertEqual(manifest["adapter_version"], "1.2.3")
        self.assertEqual(manifest["parity_status"], "non-parity")
        self.assertEqual(manifest["deviations"], ["service_top_k_6", "mock_retrieval"])
        self.assertEqual(manifest["limits"], {"top_k": 6, "embedding_dimensions": 2000})
        self.assertEqual(manifest["metering_point"], "provider_boundary")
        self.assertEqual(manifest["prompt_hash_kind"], "none")
        self.assertTrue(report["self_test"])

    def test_mock_mode_is_non_parity_and_live_is_parity(self):
        for mode, expected in (("mock", "non-parity"), ("live", "parity")):
            with self.subTest(mode=mode):
                fake = MeteredFakeAdapter(mode=mode)
                with patch.object(runner_module, "get_adapter", return_value=fake):
                    report = _run_fake(fake)
                self.assertEqual(report["manifest"]["parity_status"], expected)
                self.assertEqual(report["manifest"]["deviations"], [])


class ConfigHelperTest(unittest.TestCase):
    def test_generic_adapter_mode_precedence_and_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(adapter_mode("reme"), "live")
            os.environ["MEMROI_ADAPTER_MODE"] = "fallback"
            self.assertEqual(adapter_mode("reme"), "fallback")
            os.environ["MEMROI_REME_MODE"] = "mock"
            self.assertEqual(adapter_mode("reme"), "mock")
            del os.environ["MEMROI_REME_MODE"]
            del os.environ["MEMROI_ADAPTER_MODE"]
            os.environ["MEMROI_COGNEE_MOCK"] = "1"
            self.assertEqual(adapter_mode("cognee"), "mock")
            os.environ["MEMROI_COGNEE_MODE"] = "live"
            self.assertEqual(adapter_mode("cognee"), "live")
            os.environ["MEMROI_COGNEE_MODE"] = "bogus"
            with self.assertRaises(ValueError):
                adapter_mode("cognee")


class V01RegressionTest(unittest.TestCase):
    def test_synthetic_raw_history_three_of_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = runner_module.run(
                MINI_CORPUS,
                MINI_RUBRIC,
                "raw_history",
                Path(tmp) / "mini.json",
                config=Config(),
                provider_name="mock",
            )
        self.assertEqual(report["summary"], {"passed": 3, "failed": 0})
        self.assertEqual(report["cost"]["memory_cost_status"], "not_applicable")

    def test_synthetic_mem0_fallback_three_of_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = runner_module.run(
                MINI_CORPUS,
                MINI_RUBRIC,
                "mem0",
                Path(tmp) / "mini-mem0.json",
                config=Config(mem0_mock=True),
                provider_name="mock",
            )
        self.assertEqual(report["summary"], {"passed": 3, "failed": 0})
        self.assertEqual(report["adapter_mode"], "fallback")
        self.assertEqual(report["manifest"]["parity_status"], "non-parity")

    def test_pilot_verify_still_passes_eighty_one_checks(self):
        result = subprocess.run(
            [sys.executable, str(PILOT_VERIFY)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Result: PASS (81 checks, 0 failed)", result.stdout)


if __name__ == "__main__":
    unittest.main()
