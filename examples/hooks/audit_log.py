#!/usr/bin/env python3
"""Observe hook: append every payload as one compact JSON line to a log file.

Usage: audit_log.py [log_path]
Default log path: /tmp/memroi-hook-audit.jsonl

On ``pre_tool_call`` the script answers ``{"decision": "allow"}`` (audit-only,
never blocks); on every other event it answers ``{}``. Stateless and
deterministic: the only side effect is appending to the log file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    payload = json.load(sys.stdin)
    log_path = Path(argv[1]) if len(argv) > 1 else Path("/tmp/memroi-hook-audit.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
    if payload.get("event") == "pre_tool_call":
        print(json.dumps({"decision": "allow"}))
    else:
        print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
