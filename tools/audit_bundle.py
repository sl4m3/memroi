#!/usr/bin/env python3
"""Check that a recorded bundle's score follows from its own evidence.

``harness.verify_action_bundle`` checks layout only. This tool replays
every probe's step decisions through the deterministic simulator,
re-scores them against the published rubric (re-applying stored judge
verdicts where present) and recomputes the score-bearing evaluations
and metrics (see ``harness/bundle_audit.py`` for exactly which keys are
re-derived; ``costs.cost_usd`` is not one of them). It exits 0 only when
the probe set, evaluations and re-derived metrics all match, and never
calls a provider. A bundle whose memory calls hit a warm provider cache
gets a ``warn:`` line under its result (cost, not score: exit code unchanged).

Usage::

    python tools/audit_bundle.py runs/<name>/<arm> [--data-dir data/memory-lifecycle-2026-11-22]

Several bundle directories may be given; a directory holding arm
subdirectories (each with a ``manifest.json``) is expanded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_audit import rescore_action_bundle  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data" / "memory-lifecycle-2026-11-22"


def _bundles(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if (path / "manifest.json").is_file():
            found.append(path)
            continue
        children = sorted(p for p in path.iterdir() if (p / "manifest.json").is_file())
        if not children:
            raise SystemExit(f"{path}: no manifest.json here or in subdirectories")
        found.extend(children)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON results")
    args = parser.parse_args(argv)
    corpus = args.corpus or args.data_dir / "corpus.json"
    sessions = args.sessions or args.data_dir / "sessions.json"
    rubric = args.rubric or args.data_dir / "rubric.json"
    results = {}
    for bundle in _bundles(args.bundles):
        results[str(bundle)] = rescore_action_bundle(
            bundle, corpus=corpus, sessions=sessions, rubric=rubric
        )
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for bundle, result in results.items():
            if result["ok"]:
                print(
                    f"ok   {bundle}: {result['probes_passed']}/{result['probes_total']}"
                    f" probes, {result['fields_correct']} fields correct"
                )
                for warning in result.get("cost_warnings") or []:
                    print(f"     warn: {warning}")
            else:
                print(f"FAIL {bundle}")
                for error in result["errors"]:
                    print(f"     {error}")
                for warning in result.get("cost_warnings") or []:
                    print(f"     warn: {warning}")
    return 0 if all(item["ok"] for item in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
