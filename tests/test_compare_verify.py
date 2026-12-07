"""Unit tests for memroi-0.3 bundle verification and cross-arm comparison."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_verify import discover_bundles, verify_bundle  # noqa: E402
from harness.cli import main as cli_main  # noqa: E402
from harness.compare import (  # noqa: E402
    compare_bundles,
    render_accuracy_vs_cost_svg,
    render_cost_breakdown_svg,
    render_error_taxonomy_svg,
    render_latency_profile_svg,
    render_markdown,
    render_token_breakdown_svg,
    write_comparison_report,
)
from harness.spec import load_experiment_spec  # noqa: E402
from harness.station import run_experiment  # noqa: E402

class BundleVerifyAndCompareTest(unittest.TestCase):
    def _build_two_arm_bundles(self, tmp_path: Path) -> list[Path]:
        spec_path = tmp_path / "offline_spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "name": "offline-compare-test",
                    "suite": "mini",
                    "agent_llm": {"provider": "mock"},
                    "memory_llm": {"provider": "mock"},
                    "execution": {
                        "agent_mode": "action_loop",
                        "ingest_granularity": "round",
                    },
                    "arms": [
                        {"adapter": "no_memory"},
                        {"adapter": "raw_history"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        spec = load_experiment_spec(spec_path)
        out_dir = tmp_path / "runs"
        run_experiment(spec, out_dir)
        bundles = discover_bundles([out_dir])
        self.assertEqual(len(bundles), 2)
        return bundles

    def test_verify_bundle_passes_and_detects_tampering_and_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundles = self._build_two_arm_bundles(Path(tmp))
            for bundle in bundles:
                verdict = verify_bundle(bundle)
                self.assertTrue(verdict.ok, verdict.to_dict())

            target = bundles[0]

            # 1. Tamper metrics.json -> probes_recompute fails
            metrics_path = target / "metrics.json"
            original_metrics = metrics_path.read_text(encoding="utf-8")
            tampered = json.loads(original_metrics)
            tampered["probes_passed"] = int(tampered["probes_passed"]) + 1
            metrics_path.write_text(json.dumps(tampered), encoding="utf-8")
            bad_metrics = verify_bundle(target)
            self.assertFalse(bad_metrics.ok)
            by_name = {c.name: c for c in bad_metrics.checks}
            self.assertFalse(by_name["probes_recompute"].ok)
            metrics_path.write_text(original_metrics, encoding="utf-8")

            # 2. Tamper manifest.json -> spec_sha256 fails
            manifest_path = target / "manifest.json"
            original_manifest = manifest_path.read_text(encoding="utf-8")
            m_data = json.loads(original_manifest)
            m_data["spec"]["name"] = "tampered-name"
            manifest_path.write_text(json.dumps(m_data), encoding="utf-8")
            bad_spec = verify_bundle(target)
            self.assertFalse(bad_spec.ok)
            self.assertFalse({c.name: c for c in bad_spec.checks}["spec_sha256"].ok)
            manifest_path.write_text(original_manifest, encoding="utf-8")

            # 3. Leak secret pattern in calls.jsonl -> secret_redaction fails
            calls_path = target / "calls.jsonl"
            calls_path.write_text(
                json.dumps({"note": "Authorization: Bearer sk-or-v1-secretvalue123456"}) + "\n",
                encoding="utf-8",
            )
            leaked = verify_bundle(target)
            self.assertFalse(leaked.ok)
            redaction_check = {c.name: c for c in leaked.checks}["secret_redaction"]
            self.assertFalse(redaction_check.ok)
            self.assertNotIn("sk-or-v1-secretvalue123456", redaction_check.detail)

    def test_compare_markdown_svgs_parity_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundles = self._build_two_arm_bundles(tmp_path)
            comparison = compare_bundles(bundles, verify=True)
            self.assertEqual(comparison["arm_count"], 2)
            self.assertTrue(comparison["parity_check"]["consistent"])
            self.assertTrue(all(arm["verified"] for arm in comparison["arms"]))

            md = render_markdown(comparison)
            self.assertIn("Summary Leaderboard", md)
            self.assertIn("Cross-arm parity: `PASS`", md)
            self.assertIn("raw_history", md)
            self.assertIn("no_memory", md)

            for renderer in (
                render_accuracy_vs_cost_svg,
                render_cost_breakdown_svg,
                render_token_breakdown_svg,
                render_latency_profile_svg,
                render_error_taxonomy_svg,
            ):
                svg = renderer(comparison)
                body = svg.replace('xmlns="http://www.w3.org/2000/svg"', "")
                self.assertNotIn("http://", body)
                self.assertNotIn("https://", body)
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"))

            # Parity mismatch when one arm changes agent reasoning_effort
            manifest_path = bundles[0] / "manifest.json"
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["spec"]["agent_llm"]["reasoning_effort"] = "high"
            manifest_path.write_text(json.dumps(m_data), encoding="utf-8")
            mismatch_cmp = compare_bundles(bundles, verify=False)
            self.assertFalse(mismatch_cmp["parity_check"]["consistent"])
            self.assertTrue(
                any(
                    "agent_llm.reasoning_effort" in item
                    for item in mismatch_cmp["parity_check"]["mismatches"]
                )
            )

            # Rebuild clean bundles and test CLI commands
            clean_dir = tmp_path / "clean"
            clean_dir.mkdir()
            bundles2 = self._build_two_arm_bundles(clean_dir)
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc_vb = cli_main(["verify-bundle", str(bundles2[0]), str(bundles2[1])])
            self.assertEqual(rc_vb, 0)
            self.assertIn("[PASS]", out_buf.getvalue())

            report_dir = tmp_path / "report"
            cmp_buf = io.StringIO()
            with contextlib.redirect_stdout(cmp_buf):
                rc_cmp = cli_main(
                    [
                        "compare",
                        str(tmp_path / "clean" / "runs"),
                        "--output",
                        str(report_dir),
                    ]
                )
            self.assertEqual(rc_cmp, 0)
            for fname in (
                "comparison.json",
                "comparison.md",
                "accuracy-vs-cost.svg",
                "cost-breakdown.svg",
                "token-breakdown.svg",
                "latency-profile.svg",
                "error-taxonomy.svg",
            ):
                self.assertTrue((report_dir / fname).is_file(), fname)

            # write_comparison_report smoke check
            written = write_comparison_report(bundles2, tmp_path / "report2", verify=True)
            self.assertEqual(written["arm_count"], 2)

    def test_example_specs_presets_load_cleanly(self) -> None:
        specs_dir = ROOT / "examples/specs"
        paths = sorted(specs_dir.glob("*.json"))
        self.assertGreaterEqual(len(paths), 4)
        for path in paths:
            with self.subTest(spec=path.name):
                spec = load_experiment_spec(path)
                self.assertTrue(len(spec.sha256()) == 64)

    def test_compare_renders_variance_error_bars_and_mean_std(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundles = self._build_two_arm_bundles(Path(tmp))
            # Inject variance metadata (repeats=3) into raw_history metrics
            raw_dir = [b for b in bundles if b.name == "raw_history"][0]
            metrics_path = raw_dir / "metrics.json"
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            m["variance"] = {
                "repeats": 3,
                "repeat_dirs": ["rep-1", "rep-2", "rep-3"],
                "accuracy_pct": {"mean": 88.89, "std": 11.11, "min": 66.67, "max": 100.0},
                "field_accuracy_pct": {"mean": 91.0, "std": 9.0, "min": 80.0, "max": 100.0},
                "model_total_usd": {"mean": 0.004, "std": 0.001, "min": 0.003, "max": 0.005},
                "retrieve_p50_ms": {"mean": 12.0, "std": 2.0, "min": 10.0, "max": 14.0},
            }
            metrics_path.write_text(json.dumps(m), encoding="utf-8")

            comparison = compare_bundles(bundles, verify=True)
            md = render_markdown(comparison)
            self.assertIn("88.9% ± 11.1%, n=3", md)
            self.assertIn("$0.004000 ± $0.001000", md)

            svg = render_accuracy_vs_cost_svg(comparison)
            self.assertIn("88.9% ± 11.1%, $0.0040, n=3", svg)
            # Both horizontal & vertical error-bar whiskers use opacity="0.75"
            self.assertGreaterEqual(svg.count('opacity="0.75"'), 6)
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
