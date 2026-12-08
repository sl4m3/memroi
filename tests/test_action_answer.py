"""Action-task public replay over the corpus."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.schema import public_replay  # noqa: E402

CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"


class PublicReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = json.loads(CORPUS.read_text(encoding="utf-8"))

    def _step(self, probe_id):
        for case in self.corpus["scenarios"]:
            steps = public_replay({"stages": case["stages"]})
            for step in steps:
                if step.get("probe_id") == probe_id:
                    return step
        self.fail(f"probe {probe_id} not found")

    def test_fields_come_from_public_normal_view(self):
        step = self._step("K1-P2")
        self.assertEqual(
            step["fields"], ["width_px", "collapsed_background", "leave_delay_ms"]
        )
        self.assertEqual(step["kind"], "action_task")
        self.assertTrue(step["read_only"])
        self.assertFalse(step["ingest_answer"])

    def test_action_view_is_passed_in_full(self):
        step = self._step("K1-P2")
        view = step["agent_view"]
        self.assertIn("goal", view)
        self.assertIn("initial_observation", view)
        self.assertIn("inputs", view)
        self.assertIn("actions", view)
        self.assertIn("record_width_px", view["actions"])
        self.assertIn("record_leave_delay_ms", view["actions"])
        self.assertNotIn("expected", view)
        self.assertNotIn("forbidden", view)

    def test_field_contracts_attached_for_e2_p2_e3_p1_and_e3_p2(self):
        e2_p2 = self._step("E2-P2")["agent_view"]
        self.assertEqual(
            set(e2_p2["field_definitions"]),
            {"test_status", "segments", "speakers", "earlier_failure"},
        )
        self.assertIn(
            "Confirm or deny the occurrence",
            e2_p2["actions"]["record_earlier_failure"]["description"],
        )

        e3_p1 = self._step("E3-P1")["agent_view"]
        self.assertEqual(
            set(e3_p1["field_definitions"]),
            {"buffer", "location", "height_px", "bottom_px"},
        )
        self.assertNotIn("::after", e3_p1["actions"]["record_buffer"]["description"])
        self.assertNotIn(
            "bottom only", e3_p1["actions"]["record_location"]["description"]
        )
        self.assertIn(
            "without the px unit", e3_p1["actions"]["record_height_px"]["description"]
        )

        e3_p2 = self._step("E3-P2")["agent_view"]
        self.assertEqual(
            set(e3_p2["field_definitions"]),
            {"buffer", "raf", "debounce", "title"},
        )
        self.assertNotIn("rollback", e3_p2["actions"]["record_buffer"]["description"])
        self.assertIn(
            "present or absent", e3_p2["actions"]["record_raf"]["description"]
        )
        self.assertIn(
            "static or dynamic", e3_p2["actions"]["record_title"]["description"]
        )

    def test_public_replay_does_not_mutate_corpus(self):
        before = json.dumps(self.corpus, sort_keys=True)
        for pid in ("E2-P2", "E3-P1", "E3-P2"):
            self._step(pid)
        after = json.dumps(self.corpus, sort_keys=True)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
