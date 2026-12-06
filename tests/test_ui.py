"""Unit tests for the local Browser Workstation (harness/ui.py)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.ui import MemROIWebUI  # noqa: E402


def _req(
    url: str, *, method: str = "GET", payload: dict[str, Any] | None = None
) -> tuple[int, Any]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            body = json.loads(raw) if "json" in ctype else raw
            return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw)


class MemROIWebUITest(unittest.TestCase):
    def test_html_presets_validation_save_run_compare_and_export(self) -> None:
        fake_secret = "sk-or-v1-neverleakme998877665544"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"OPENROUTER_API_KEY": fake_secret}, clear=False),
        ):
            out_root = Path(tmp) / "out"
            with MemROIWebUI(host="127.0.0.1", port=0, output_root=out_root) as ui:
                base = f"http://127.0.0.1:{ui.port}"

                # 1. Self-contained HTML (no external CDNs)
                status, html = _req(f"{base}/")
                self.assertEqual(status, 200)
                self.assertIn("MemROI", html)
                self.assertNotIn("<script src=", html)
                self.assertNotIn("<link ", html)
                self.assertNotIn("https://", html)

                # 2. Presets + secret-free env status
                status, presets_payload = _req(f"{base}/api/presets")
                self.assertEqual(status, 200)
                self.assertNotIn(fake_secret, json.dumps(presets_payload))
                self.assertTrue(presets_payload["env_status"]["OPENROUTER_API_KEY"])
                presets = presets_payload["presets"]
                self.assertGreaterEqual(len(presets), 4)
                offline_preset = next(
                    p["spec"] for p in presets if "01-offline-mock-mini" in p["label"]
                )

                # 3. Validation (ok + missing reasoning_effort)
                status, val_ok = _req(
                    f"{base}/api/validate-spec",
                    method="POST",
                    payload={"spec": offline_preset},
                )
                self.assertEqual(status, 200)
                self.assertTrue(val_ok["ok"])
                self.assertEqual(len(val_ok["spec_sha256"]), 64)

                bad_spec = json.loads(json.dumps(offline_preset))
                bad_spec["agent_llm"]["provider"] = "openai_compatible"
                bad_spec["agent_llm"]["base_url"] = "https://openrouter.ai/api/v1"
                bad_spec["agent_llm"]["model"] = "meta/muse-ember"
                bad_spec["agent_llm"]["reasoning_effort"] = None
                status, val_err = _req(
                    f"{base}/api/validate-spec",
                    method="POST",
                    payload={"spec": bad_spec},
                )
                self.assertEqual(status, 400)
                self.assertFalse(val_err["ok"])
                self.assertIn("reasoning_effort", val_err["error"])

                # 4. Save spec (rejects path traversal, writes valid spec)
                status, bad_save = _req(
                    f"{base}/api/save-spec",
                    method="POST",
                    payload={"filename": "../escape.json", "spec": offline_preset},
                )
                self.assertEqual(status, 400)

                status, ok_save = _req(
                    f"{base}/api/save-spec",
                    method="POST",
                    payload={"filename": "my-test-spec", "spec": offline_preset},
                )
                self.assertEqual(status, 200)
                self.assertTrue(Path(ok_save["path"]).is_file())

                # 5. Launch offline mock run and poll to completion
                status, run_started = _req(
                    f"{base}/api/run",
                    method="POST",
                    payload={"spec": offline_preset},
                )
                self.assertEqual(status, 200)
                run_id = run_started["run_id"]

                deadline = time.monotonic() + 20.0
                final_run: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    _, final_run = _req(f"{base}/api/runs/{run_id}")
                    if final_run["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.1)
                self.assertEqual(final_run.get("status"), "completed", final_run)

                # 6. Compare API returns 3 verified arms + all 5 SVGs
                status, cmp_data = _req(f"{base}/api/compare")
                self.assertEqual(status, 200)
                self.assertTrue(cmp_data["ok"])
                self.assertEqual(cmp_data["comparison"]["arm_count"], 3)
                self.assertEqual(
                    set(cmp_data["svgs"]),
                    {
                        "accuracy_vs_cost",
                        "cost_breakdown",
                        "token_breakdown",
                        "latency_profile",
                        "error_taxonomy",
                    },
                )

                # 7. Export all 7 report files
                status, exp = _req(
                    f"{base}/api/export-report",
                    method="POST",
                    payload={},
                )
                self.assertEqual(status, 200)
                self.assertEqual(len(exp["files"]), 7)


if __name__ == "__main__":
    unittest.main()
