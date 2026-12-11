#!/usr/bin/env python3
"""Check that a data directory's corpus, sessions and rubric agree.

Usage::

    python tools/check_data.py [DATA_DIR ...] [--fix-digest]

With no directory, checks ``data/memory-lifecycle-2026-11-22`` and
``examples/mini-15-rounds``. ``--fix-digest`` rewrites the corpus
self-digest and the digest that sessions.json records for it, after an
intentional edit of corpus.json; it changes nothing else.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.data_integrity import check_data_dir, refresh_corpus_digest  # noqa: E402

DEFAULT_DIRS = (
    ROOT / "data" / "memory-lifecycle-2026-11-22",
    ROOT / "examples" / "mini-15-rounds",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data_dirs", type=Path, nargs="*")
    parser.add_argument("--fix-digest", action="store_true")
    args = parser.parse_args(argv)
    failed = False
    for data_dir in args.data_dirs or DEFAULT_DIRS:
        if args.fix_digest:
            print(f"{data_dir}: corpus digest {refresh_corpus_digest(data_dir)}")
        errors = check_data_dir(data_dir)
        if errors:
            failed = True
            print(f"FAIL {data_dir}")
            for error in errors:
                print(f"     {error}")
        else:
            print(f"ok   {data_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
