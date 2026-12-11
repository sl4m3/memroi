"""One shared Codex rollout renderer for both memory arms.

The same corpus segment rendered through the ReMe adapter path
(``build_codex_transcript``) and the LedgerMind adapter path
(``build_round_transcript``) must produce byte-identical transcript
files (given identical turn/session/timestamp inputs): there is a
single format implementation in ``harness/codex_transcript.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import ledgermind_backend as lmb  # noqa: E402
from harness import reme_backend as rb  # noqa: E402

SEGMENT = [
    {"role": "user", "content": "Deploy window is 2026-07-10, please record it"},
    {"role": "assistant", "content": "Checking the calendar first."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "record_deployment_window",
                    "arguments": '{"value": "2026-07-10"}',
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call-1", "content": "recorded 2026-07-10"},
    {"role": "assistant", "content": "Done, the window is recorded."},
]


def _serialize(records: list[dict]) -> bytes:
    return "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    ).encode("utf-8")


def test_both_adapters_render_byte_identical_codex_rollout():
    kwargs = {
        "turn_id": "E2-r9",
        "session_id": "sess-shared",
        "base_ts": 1796900000.0,
    }
    lm_records, lm_orphans, lm_final, lm_has = lmb.build_round_transcript(
        SEGMENT, **kwargs
    )
    reme_records, reme_user, reme_final, reme_complete, reme_dropped = (
        rb.build_codex_transcript(SEGMENT, **kwargs)
    )

    assert _serialize(lm_records) == _serialize(reme_records)
    assert lm_final == reme_final == "Done, the window is recorded."
    assert lm_has is True and reme_complete is True
    assert reme_user == "Deploy window is 2026-07-10, please record it"
    assert lm_orphans == 0
    assert reme_dropped["dropped_tool_messages"] == 2
    assert reme_dropped["dropped_intermediate_assistant"] == 1

    # Structure: session_meta first, then event_msg/response_item
    # twins per item; final assistant text is final_answer in both.
    assert lm_records[0]["type"] == "session_meta"
    assert lm_records[0]["payload"]["id"] == "sess-shared"
    response_types = [
        r["payload"]["type"] for r in lm_records if r["type"] == "response_item"
    ]
    assert response_types == [
        "message",
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]
    event_types = [
        r["payload"]["item"]["type"] for r in lm_records if r["type"] == "event_msg"
    ]
    assert event_types == [
        "UserMessage",
        "AgentMessage",
        "FunctionCall",
        "FunctionCallOutput",
        "AgentMessage",
    ]
    phases = [
        r["payload"].get("phase")
        for r in lm_records
        if r["type"] == "response_item" and r["payload"].get("role") == "assistant"
    ]
    assert phases == ["commentary", "final_answer"]
