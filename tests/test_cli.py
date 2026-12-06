"""Offline tests for the unified memroi CLI."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.cli import load_env_file, main  # noqa: E402


class UnifiedCliTest(unittest.TestCase):
    def test_init_non_interactive_writes_0600_without_printing_secret(self) -> None:
        secret = "sk-or-super-secret-value"
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / ".env.memroi"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = main(
                    [
                        "init",
                        "--non-interactive",
                        "--preset",
                        "openrouter",
                        "--model",
                        "m1",
                        "--api-key",
                        secret,
                        "--budget",
                        "0.05",
                        "--config-file",
                        str(cfg_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertNotIn(secret, stdout.getvalue())
            self.assertTrue(cfg_path.is_file())
            mode = stat.S_IMODE(cfg_path.stat().st_mode)
            self.assertEqual(mode, 0o600)
            parsed = load_env_file(cfg_path)
            self.assertEqual(parsed["MEMROI_PROVIDER"], "openai_compatible")
            self.assertEqual(parsed["MEMROI_AGENT_BASE_URL"], "https://openrouter.ai/api/v1")
            self.assertEqual(parsed["MEMROI_AGENT_MODEL"], "m1")
            self.assertEqual(parsed["MEMROI_AGENT_API_KEY"], secret)
            self.assertEqual(parsed["MEMROI_BUDGET_USD"], "0.05")

    def test_run_multiple_adapters_in_one_command_and_print_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = main(
                    [
                        "run",
                        "--suite",
                        "mini",
                        "--adapter",
                        "no_memory,raw_history",
                        "--provider",
                        "mock",
                        "--output",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            nomem_path = out_dir / "mini-no_memory.json"
            raw_path = out_dir / "mini-raw_history.json"
            self.assertTrue(nomem_path.is_file())
            self.assertTrue(raw_path.is_file())

            nomem = json.loads(nomem_path.read_text(encoding="utf-8"))
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            self.assertEqual(nomem["adapter"], "no_memory")
            self.assertEqual(raw["adapter"], "raw_history")
            self.assertEqual(nomem["summary"], {"passed": 3, "failed": 0})
            self.assertEqual(raw["summary"], {"passed": 3, "failed": 0})

            text = stdout.getvalue()
            self.assertIn("no_memory", text)
            self.assertIn("raw_history", text)
            self.assertIn("Agent USD", text)

    def test_run_reads_config_file_defaults_and_allows_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / ".env.memroi"
            cfg_path.write_text(
                "\n".join(
                    [
                        "MEMROI_PROVIDER=mock",
                        "MEMROI_AGENT_MODEL=model-from-file",
                        "MEMROI_BUDGET_USD=1.25",
                        "MEMROI_DEFAULT_ADAPTER=no_memory",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out_file = Path(tmp) / "report.json"
            with patch.dict(os.environ, {}, clear=True):
                rc = main(
                    [
                        "run",
                        "--config-file",
                        str(cfg_path),
                        "--suite",
                        "mini",
                        "--model",
                        "model-from-cli",
                        "--budget",
                        "0.50",
                        "--output",
                        str(out_file),
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(report["adapter"], "no_memory")
            self.assertEqual(report["manifest"]["agent_model"], "model-from-cli")
            self.assertEqual(report["parity"]["budget_usd"], "0.50")

    def test_doctor_exits_zero_and_never_leaks_api_key(self) -> None:
        secret = "sk-doctor-secret-999"
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / ".env.memroi"
            cfg_path.write_text(
                f"MEMROI_PROVIDER=openai_compatible\nMEMROI_AGENT_API_KEY={secret}\n",
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = main(["doctor", "--config-file", str(cfg_path)])
            self.assertEqual(rc, 0)
            out = stdout.getvalue()
            self.assertIn("agent_api_key: set", out)
            self.assertNotIn(secret, out)


if __name__ == "__main__":
    unittest.main()
