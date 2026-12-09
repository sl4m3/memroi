#!/usr/bin/env python3
"""Pre-tool guard example: block ``record_*`` values that look like prose.

Blocks (``match="record_*"``) when the ``value`` parameter is longer than
200 characters or contains a newline — a policy stricter than the simulator
contract, where values are short literals. Block reason:
``value looks like prose, not a literal``. Stateless.
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    payload = json.load(sys.stdin)
    if payload.get("event") == "pre_tool_call":
        value = str((payload.get("parameters") or {}).get("value") or "")
        if len(value) > 200 or "\n" in value:
            print(
                json.dumps(
                    {
                        "decision": "block",
                        "reason": "value looks like prose, not a literal",
                    }
                )
            )
            return 0
        print(json.dumps({"decision": "allow"}))
    else:
        print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
