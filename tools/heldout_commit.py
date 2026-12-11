#!/usr/bin/env python3
"""Commit to a private held-out probe set before results are published.

A public corpus can leak into training data or be tuned against. The fix
is a held-out set: probes written the same way as the public ones but kept
private. This tool makes that set checkable later without revealing it:

``commit`` hashes each private file together with a random salt and writes
a small JSON commitment (file names, sizes, salted SHA-256, date). Publish
the commitment (for example in the repository) and keep the files and the
salt private.

``verify`` recomputes the hashes from the files and the salt and checks
them against a published commitment, so anyone can confirm later that the
held-out results came from the set committed to on that date.

Usage::

    python3 tools/heldout_commit.py commit private/corpus.json private/rubric.json \\
        --salt-file private/salt.txt --out heldout/commitment.json
    python3 tools/heldout_commit.py verify heldout/commitment.json \\
        --salt-file private/salt.txt --dir private
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEME = "sha256(salt || 0x00 || file_bytes)"


def salted_digest(salt: str, data: bytes) -> str:
    return hashlib.sha256(salt.encode("utf-8") + b"\x00" + data).hexdigest()


def read_or_make_salt(path: Path) -> str:
    if path.exists():
        salt = path.read_text(encoding="utf-8").strip()
        if len(salt) < 32:
            raise SystemExit("salt must be at least 32 characters")
        return salt
    salt = secrets.token_hex(32)
    path.write_text(salt + "\n", encoding="utf-8")
    path.chmod(0o600)
    return salt


def commit(files: Sequence[Path], salt: str, *, note: str = "") -> dict[str, Any]:
    entries = []
    for path in sorted(files, key=lambda p: p.name):
        data = path.read_bytes()
        entries.append(
            {"name": path.name, "bytes": len(data), "digest": salted_digest(salt, data)}
        )
    return {
        "scheme": SCHEME,
        "committed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": note,
        "files": entries,
    }


def verify(commitment: dict[str, Any], salt: str, directory: Path) -> list[str]:
    problems: list[str] = []
    if commitment.get("scheme") != SCHEME:
        problems.append("unknown commitment scheme")
    for entry in commitment.get("files") or []:
        path = directory / str(entry.get("name"))
        if not path.exists():
            problems.append(f"{entry.get('name')}: missing")
            continue
        if salted_digest(salt, path.read_bytes()) != entry.get("digest"):
            problems.append(f"{entry.get('name')}: digest differs")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    com = sub.add_parser("commit", help="write a salted commitment")
    com.add_argument("files", nargs="+", type=Path)
    com.add_argument("--salt-file", type=Path, required=True)
    com.add_argument("--out", type=Path, required=True)
    com.add_argument("--note", default="")
    ver = sub.add_parser("verify", help="check files against a commitment")
    ver.add_argument("commitment", type=Path)
    ver.add_argument("--salt-file", type=Path, required=True)
    ver.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "commit":
        salt = read_or_make_salt(args.salt_file)
        record = commit(args.files, salt, note=args.note)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"files": len(record["files"]), "out": str(args.out)}))
        return 0
    if not args.salt_file.exists():
        raise SystemExit("salt file not found")
    salt = args.salt_file.read_text(encoding="utf-8").strip()
    problems = verify(json.loads(args.commitment.read_text(encoding="utf-8")), salt, args.dir)
    print(json.dumps({"ok": not problems, "problems": problems}))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
