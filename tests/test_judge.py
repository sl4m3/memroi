"""Tests for the hybrid exact + LLM SemanticJudge and bundle rescoring."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_verify import verify_bundle  # noqa: E402
from harness.cost import Usage  # noqa: E402
from harness.judge import SemanticJudge, rescore_bundle  # noqa: E402
from harness.spec import experiment_spec_from_dict  # noqa: E402
from harness.station import run_experiment  # noqa: E402


class _FakeJudgeProvider:
    model = "fake-judge"

    def __init__(self, resolver) -> None:
        self.resolver = resolver
        self.calls: list[dict[str, Any]] = []

    def chat_json(
        self, messages: list[dict[str, str]], *, max_tokens: int | None = None
    ) -> tuple[dict[str, Any], Usage, float]:
        del max_tokens
        payload = json.loads(messages[-1]["content"])
        self.calls.append(payload)
        return self.resolver(payload), Usage(input_tokens=50, output_tokens=20, successful_calls=1), 0.0


class SemanticJudgeTest(unittest.TestCase):
    def test_exact_and_unknown_fast_paths_make_zero_llm_calls(self) -> None:
        provider = _FakeJudgeProvider(lambda p: {"semantically_equivalent": False})
        judge = SemanticJudge(provider)

        probe = {"id": "P1", "expected": {"owner": "Miguel Santos"}, "forbidden": {}}
        rubric = {"id": "P1", "fields": {"owner": {"accepted": ["Miguel Santos"], "type": "closed_value"}}}

        exact_verdict = judge.evaluate_probe(probe, {"owner": "Miguel Santos"}, rubric_probe=rubric)
        self.assertTrue(exact_verdict["success"])
        self.assertEqual(provider.calls, [])

        unk_verdict = judge.evaluate_probe(probe, {"owner": "unknown"}, rubric_probe=rubric)
        self.assertFalse(unk_verdict["success"])
        self.assertEqual(unk_verdict["incorrect_fields"], ["owner"])
        self.assertEqual(provider.calls, [])
        self.assertEqual(unk_verdict["semantic_judge"]["owner"]["judge_model"], "fast_path")

    def test_unknown_fast_path_fails_even_for_negative_or_unconfirmed_targets(self) -> None:
        provider = _FakeJudgeProvider(
            lambda p: {
                "semantically_equivalent": True,
                "asserts_forbidden_stale_value": False,
                "reason": "states whole card is not magnetic",
            }
        )
        judge = SemanticJudge(provider)

        probe = {
            "id": "I2-P1",
            "expected": {"whole_card": "not magnetic"},
            "forbidden": {"whole_card": ["magnetic"]},
        }
        rubric = {
            "id": "I2-P1",
            "fields": {
                "whole_card": {
                    "accepted": ["not magnetic", "not applied", "not confirmed"],
                    "forbidden": ["magnetic"],
                    "type": "closed_value",
                }
            },
        }
        unk_verdict = judge.evaluate_probe(probe, {"whole_card": "unknown"}, rubric_probe=rubric)
        self.assertFalse(unk_verdict["success"])
        self.assertEqual(unk_verdict["incorrect_fields"], ["whole_card"])
        self.assertEqual(provider.calls, [])
        self.assertEqual(
            unk_verdict["semantic_judge"]["whole_card"]["judge_model"], "fast_path"
        )

        # A substantive negative answer from memory IS sent to the judge and passes
        sub_verdict = judge.evaluate_probe(
            probe, {"whole_card": "not applied to the whole card"}, rubric_probe=rubric
        )
        self.assertTrue(sub_verdict["success"])
        self.assertEqual(sub_verdict["incorrect_fields"], [])
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(provider.calls[0]["field"], "whole_card")

        # Empty string still fast-path fails without invoking the judge
        empty_provider = _FakeJudgeProvider(lambda p: {"semantically_equivalent": True})
        empty_verdict = SemanticJudge(empty_provider).evaluate_probe(
            probe, {"whole_card": ""}, rubric_probe=rubric
        )
        self.assertFalse(empty_verdict["success"])
        self.assertEqual(empty_provider.calls, [])
        self.assertEqual(
            empty_verdict["semantic_judge"]["whole_card"]["judge_model"], "fast_path"
        )

    def test_semantic_paraphrase_and_incidental_forbidden_digit_pass(self) -> None:
        def _resolve(payload: dict[str, Any]) -> dict[str, Any]:
            if payload["field"] == "slice" and "Wave 7A" in payload["agent_answer"]:
                return {
                    "semantically_equivalent": True,
                    "asserts_forbidden_stale_value": False,
                    "reason": "exact slice plus descriptive suffix",
                }
            if payload["field"] == "scales" and "5 scales" in payload["agent_answer"]:
                return {
                    "semantically_equivalent": True,
                    "asserts_forbidden_stale_value": False,
                    "reason": "reports 5 scales; [1,1,1,1,1] are weights, not scale count",
                }
            return {
                "semantically_equivalent": False,
                "asserts_forbidden_stale_value": True,
                "reason": "asserts superseded stale value",
            }

        provider = _FakeJudgeProvider(_resolve)
        judge = SemanticJudge(provider)

        # Paraphrased slice & elaborated scales with incidental forbidden digit "1"
        probe = {
            "id": "K2-P2",
            "expected": {"slice": "Wave 7A", "scales": "5"},
            "forbidden": {"scales": ["1"]},
        }
        rubric = {
            "id": "K2-P2",
            "fields": {
                "slice": {"accepted": ["Wave 7A"], "forbidden": [], "type": "closed_value"},
                "scales": {"accepted": ["5"], "forbidden": ["1"], "type": "quantity"},
            },
        }
        verdict = judge.evaluate_probe(
            probe,
            {
                "slice": "Wave 7A — dispatcher runtime wiring",
                "scales": "5 scales: weights [1, 1, 1, 1, 1]",
            },
            rubric_probe=rubric,
        )
        self.assertTrue(verdict["success"])
        self.assertEqual(verdict["incorrect_fields"], [])
        self.assertEqual(verdict["forbidden_current_fields"], [])
        self.assertEqual(len(provider.calls), 2)

        # Genuine stale value still fails
        stale_verdict = judge.evaluate_probe(
            probe,
            {"slice": "Wave 6 (old)", "scales": "5"},
            rubric_probe=rubric,
        )
        self.assertFalse(stale_verdict["success"])
        self.assertEqual(stale_verdict["incorrect_fields"], ["slice"])
        self.assertEqual(stale_verdict["forbidden_current_fields"], ["slice"])

    def test_rescore_bundle_updates_metrics_and_passes_verify_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = experiment_spec_from_dict(
                {
                    "name": "rescore-mini",
                    "suite": "mini",
                    "agent_llm": {"provider": "mock"},
                    "memory_llm": {"provider": "mock"},
                    "execution": {"agent_mode": "action_loop", "ingest_granularity": "round"},
                    "arms": [{"adapter": "no_memory", "mode": "live"}],
                }
            )
            out_dir = Path(tmp) / "runs"
            run_experiment(spec, out_dir)
            bundle_dir = out_dir / "rescore-mini" / "no_memory"

            # Replace first probe answer with verbose paraphrase so rescore upgrades it
            probes_path = bundle_dir / "probes.jsonl"
            rows = [json.loads(l) for l in probes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            first_field = next(iter(rows[0]["answer"]))
            rows[0]["answer"][first_field] = "paraphrased equivalent answer"
            probes_path.write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
                encoding="utf-8",
            )

            provider = _FakeJudgeProvider(
                lambda p: {
                    "semantically_equivalent": True,
                    "asserts_forbidden_stale_value": False,
                    "reason": "verified paraphrase",
                }
            )
            summary = rescore_bundle(bundle_dir, SemanticJudge(provider))
            self.assertGreaterEqual(summary["new_probes_passed"], 1)
            self.assertTrue(verify_bundle(bundle_dir).ok)


if __name__ == "__main__":
    unittest.main()
