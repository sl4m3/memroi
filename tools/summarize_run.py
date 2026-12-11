#!/usr/bin/env python3
"""Write summary.json for a run: accuracy, cost and cost per correct answer per arm.

Usage::

    python tools/summarize_run.py <out_dir>/<run name>

Reads each ``<arm>/metrics.json`` under the run directory, writes
``summary.json`` next to them and prints a table. Costs are compared with
``raw_history`` when that arm is present.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.run_summary import render_table, summarize_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--no-write", action="store_true", help="print only")
    args = parser.parse_args(argv)
    summary = summarize_run(args.run_dir)
    if not args.no_write:
        (args.run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(render_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
