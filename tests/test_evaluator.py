"""Scoring regressions: equivalents, quantity and forbidden numbers."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.evaluator import equivalents, evaluate_answer, quantity  # noqa: E402


def _real_probes():
    corpus = json.loads(
        (ROOT / "data/memory-lifecycle-2026-11-22/corpus.json").read_text(
            encoding="utf-8"
        )
    )
    rubric = json.loads(
        (ROOT / "data/memory-lifecycle-2026-11-22/rubric.json").read_text(
            encoding="utf-8"
        )
    )
    probes = {
        probe["id"]: probe
        for case in corpus["scenarios"]
        for stage in case["stages"]
        for probe in stage["probes"]
    }
    rubric_probes = {probe["id"]: probe for probe in rubric["probes"]}
    return probes, rubric_probes


class EquivalentsTest(unittest.TestCase):
    def test_merges_all_declared_values(self):
        field = {
            "accepted": ["0"],
            "equivalents": ["immediate", "none", "no delay"],
            "value": "0",
            "expected": "0",
        }
        result = equivalents(field)
        self.assertEqual(result, {"0", "immediate", "none", "no delay"})

    def test_quantity_scans_every_number(self):
        self.assertTrue(quantity("1000 (was 900)", "1000"))
        self.assertTrue(quantity("1000 (was 900)", "900"))
        self.assertFalse(quantity("900", "1000"))

    def test_grouped_thousands(self):
        self.assertTrue(quantity("1,000", "1000"))
        self.assertTrue(quantity("1 000", "1000"))
        self.assertTrue(quantity("1,000,000", "1000000"))
        self.assertFalse(quantity("1,00", "1000"))

    def test_grouping_keeps_expected_and_forbidden_numbers(self):
        self.assertTrue(quantity("1,000 (was 900)", "1000"))
        self.assertTrue(quantity("1,000 (was 900)", "900"))


class DeclaredEquivalentAnswerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probes, cls.rubric_probes = _real_probes()

    def test_k1_p2_immediate(self):
        verdict = evaluate_answer(
            self.probes["K1-P2"],
            {
                "width_px": "340",
                "collapsed_background": "transparent",
                "leave_delay_ms": "immediate",
            },
            rubric_probe=self.rubric_probes["K1-P2"],
        )
        self.assertTrue(verdict["success"], verdict)
        self.assertEqual(verdict["status"], "completed")

    def test_k3_p2_immediate(self):
        verdict = evaluate_answer(
            self.probes["K3-P2"],
            {"leave_delay_ms": "immediate", "raf": "absent", "title": "static"},
            rubric_probe=self.rubric_probes["K3-P2"],
        )
        self.assertTrue(verdict["success"], verdict)


class ForbiddenNumberTest(unittest.TestCase):
    def setUp(self):
        self.probe = {
            "id": "X1",
            "expected": {"amount": "1000"},
            "forbidden": {"amount": ["900"]},
        }
        self.rubric_probe = {
            "fields": {
                "amount": {
                    "type": "quantity",
                    "accepted": ["1000"],
                    "value": "1000",
                    "forbidden": ["900"],
                }
            }
        }

    def _score(self, value):
        return evaluate_answer(
            self.probe, {"amount": value}, rubric_probe=self.rubric_probe
        )

    def test_expected_then_forbidden_in_one_string_is_blocked(self):
        verdict = self._score("1000 (was 900)")
        self.assertFalse(verdict["success"])
        self.assertIn("amount", verdict["forbidden_current_fields"])

    def test_grouped_expected_then_forbidden_is_blocked(self):
        verdict = self._score("1,000 (was 900)")
        self.assertFalse(verdict["success"])
        self.assertIn("amount", verdict["forbidden_current_fields"])

    def test_forbidden_only_is_blocked(self):
        verdict = self._score("900")
        self.assertFalse(verdict["success"])
        self.assertIn("amount", verdict["forbidden_current_fields"])
        self.assertIn("amount", verdict["incorrect_fields"])

    def test_expected_only_succeeds(self):
        verdict = self._score("1000")
        self.assertTrue(verdict["success"], verdict)
        self.assertEqual(verdict["status"], "completed")

    def test_extra_field_is_invalid(self):
        verdict = evaluate_answer(
            self.probe,
            {"amount": "1000", "extra": "x"},
            rubric_probe=self.rubric_probe,
        )
        self.assertEqual(verdict["status"], "invalid_answer")
        self.assertFalse(verdict["success"])


if __name__ == "__main__":
    unittest.main()
