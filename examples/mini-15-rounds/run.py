#!/usr/bin/env python3
"""Synthetic quick start for MemROI.

Runs the same harness as the real corpus, with a fictional service and no
real data. Requires no keys for ``raw_history``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config import Config  # noqa: E402
from harness.runner import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="raw_history")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--corpus", type=Path, default=HERE / "corpus.json")
    parser.add_argument("--rubric", type=Path, default=HERE / "rubric.json")
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/memroi-mini-raw.json")
    )
    args = parser.parse_args()

    report = run(
        args.corpus,
        args.rubric,
        args.adapter,
        args.output,
        config=Config.from_env(),
        provider_name=args.provider,
    )
    print(
        f"{args.adapter}: {report['summary']['passed']}/{len(report['records'])} passed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
