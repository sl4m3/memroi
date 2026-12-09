#!/usr/bin/env python3
"""Pre-tool guard example (operator policy, not a recommendation).

Blocks ``finish`` (``match="finish"``) when any finish field normalizes to
``unknown`` — the operator policy "do not submit with unknown fields".
Note: ``unknown`` is the canonical refusal under rubric v3 and is legitimate
in the benchmark; this script only illustrates how a declared hook changes
run behaviour. Stateless.
"""

from __future__ import annotations

import json
import sys


def _normalize(value: object) -> str:
    text = value if isinstance(value, str) else str(value)
    return " ".join(text.replace("→", "->").strip().strip("`").split()).casefold()


def main() -> int:
    payload = json.load(sys.stdin)
    if payload.get("event") == "pre_tool_call" and payload.get("action") == "finish":
        parameters = payload.get("parameters") or {}
        if any(_normalize(value) == "unknown" for value in parameters.values()):
            print(
                json.dumps(
                    {
                        "decision": "block",
                        "reason": "finish submitted with unknown fields",
                    }
                )
            )
            return 0
        print(json.dumps({"decision": "allow"}))
    elif payload.get("event") == "pre_tool_call":
        print(json.dumps({"decision": "allow"}))
    else:
        print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
