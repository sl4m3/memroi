"""Single shared Codex rollout renderer for benchmark transcripts.

Both memory adapters (ReMe hook seeding and LedgerMind lifecycle
seeding) render segment messages through this one module, producing
real Codex rollout files: a ``session_meta`` first row, then for
every conversation item the interleaved ``event_msg`` twin
(``item_completed`` with ``UserMessage``/``AgentMessage`` items —
what the ReMe hook script reads) and ``response_item`` twin
(``message``/``function_call``/``function_call_output`` payloads —
what the LedgerMind integrations Codex parser reads). Each consumer
ignores the other's twin rows, so one byte-identical format serves
both products without a second implementation.

Segment semantics are the renderer's, shared by both arms: user
texts verbatim; assistant intermediates as ``phase="commentary"``;
the last non-empty assistant text verbatim as
``phase="final_answer"`` (manual-seal rule for part1 fragments and
full segments alike); tool calls/results paired by ``call_id``
(orphan tool results are not rendered and are counted). Adapter
capture policies (ReMe hook excludes commentary/tool items itself;
LedgerMind core ingests every event) stay in the products — the
file format is identical.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


# Spacing between rows of one message under real time: keeps row order
# without moving a message measurably away from its recorded time.
REAL_TIME_STEP = 0.001


def iso_ts(epoch_seconds: float) -> str:
    return (
        datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part)
    return ""


def tool_call_parts(message: Mapping[str, Any]) -> list[tuple[str, str, Any]]:
    calls: list[tuple[str, str, Any]] = []
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        return calls
    for call in raw_calls:
        if not isinstance(call, Mapping):
            continue
        call_id = str(call.get("id") or "")
        function = call.get("function")
        if isinstance(function, Mapping):
            name = str(function.get("name") or "tool")
            arguments: Any = function.get("arguments", {})
        else:
            name = str(call.get("name") or "tool")
            arguments = call.get("arguments", call.get("input", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = arguments
        calls.append((call_id, name, arguments))
    return calls


def tool_result_id(message: Mapping[str, Any]) -> str:
    for key in ("tool_call_id", "toolCallId", "tool_use_id", "toolUseId", "id"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def session_meta_record(
    session_id: str, *, timestamp: float, cwd: str = ""
) -> dict[str, Any]:
    """The single ``session_meta`` first row of a Codex rollout file."""

    payload: dict[str, Any] = {"id": str(session_id), "source": "cli"}
    if cwd:
        payload["cwd"] = str(cwd)
    return {
        "type": "session_meta",
        "timestamp": iso_ts(timestamp),
        "payload": payload,
    }


@dataclass(frozen=True)
class CodexRollout:
    records: list[dict[str, Any]]
    user_texts: list[str]
    first_user_text: str
    assistant_texts: list[str]
    final_text: str
    complete: bool
    orphan_tool_results: int
    dropped_tool_messages: int
    dropped_intermediate_assistant: int
    dropped_system_messages: int
    # True when the rows carry the messages' real recorded times (see
    # ``render_codex_rollout``); ``last_ts`` is the last row's timestamp,
    # which a host passes back as ``floor_ts`` to keep its transcript
    # monotonic across segments.
    real_time: bool = False
    last_ts: float = 0.0


def render_codex_rollout(
    messages: Sequence[Mapping[str, Any]],
    *,
    turn_id: str = "",
    session_id: str = "",
    base_ts: float = 0.0,
    floor_ts: float | None = None,
) -> CodexRollout:
    """Render one segment's messages as Codex rollout records.

    Deterministic given ``(messages, turn_id, session_id, base_ts,
    floor_ts)``. Two clocks:

    - **Real time** (any message carries a numeric ``timestamp``, the
      recorded time attached from the corpus sources): every row of a
      message is stamped at that message's real time, rows of one message
      (twins, tool calls) advance by ``REAL_TIME_STEP`` (1 ms) so order is
      kept, and the clock never goes backwards (a recorded time earlier
      than the previous row, or than ``floor_ts``, is clamped forward).
      ``base_ts`` is ignored: the session starts at its first message.
    - **Logical ticks** (no message timestamps; legacy fixtures): one
      second per row starting at ``base_ts``, byte-identical to before.

    Returns the records plus the adapter-facing counters/texts both
    products already rely on.
    """

    records: list[dict[str, Any]] = []
    stamps = [
        float(message["timestamp"])
        for message in messages
        if isinstance(message, Mapping)
        and isinstance(message.get("timestamp"), (int, float))
        and not isinstance(message.get("timestamp"), bool)
    ]
    real_time = bool(stamps)
    step = REAL_TIME_STEP if real_time else 1.0
    if real_time:
        tick = stamps[0]
        if floor_ts is not None and tick < float(floor_ts) + step:
            tick = float(floor_ts) + step
    else:
        tick = float(base_ts)

    def _session_meta() -> dict[str, Any]:
        nonlocal tick
        record = session_meta_record(session_id, timestamp=tick)
        tick += step
        return record

    def _event(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal tick
        record = {
            "type": "event_msg",
            "timestamp": iso_ts(tick),
            "payload": {
                "type": "item_completed",
                "turn_id": str(turn_id),
                "item": item,
            },
        }
        tick += step
        return record

    def _response(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal tick
        record = {
            "type": "response_item",
            "timestamp": iso_ts(tick),
            "payload": payload,
        }
        tick += step
        return record

    records.append(_session_meta())
    item_counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal item_counter
        item_counter += 1
        return f"{prefix}_{item_counter:04d}"
    user_texts: list[str] = []
    assistant_texts: list[str] = []
    tool_use_ids: set[str] = set()
    orphan_tool_results = 0
    dropped_tool_messages = 0
    dropped_system_messages = 0
    # (event_index, response_index) per assistant text, for final patching.
    assistant_text_records: list[tuple[int, int]] = []

    for message in messages:
        if not isinstance(message, Mapping):
            dropped_system_messages += 1
            continue
        stamp = message.get("timestamp")
        if (
            real_time
            and isinstance(stamp, (int, float))
            and not isinstance(stamp, bool)
            and float(stamp) > tick
        ):
            tick = float(stamp)
        role = str(message.get("role") or "")
        text = as_text(message.get("content"))
        if role == "user":
            if text.strip():
                user_texts.append(text)
                message_id = _next_id("msg")
                records.append(
                    _event(
                        {
                            "type": "UserMessage",
                            "id": message_id,
                            "content": [{"type": "text", "text": text}],
                        }
                    )
                )
                records.append(
                    _response(
                        {
                            "type": "message",
                            "id": message_id,
                            "role": "user",
                            "content": [{"type": "input_text", "text": text}],
                            "internal_chat_message_metadata_passthrough": {
                                "content_item_kinds": ["user.prompt"],
                                "turn_id": str(turn_id),
                            },
                        }
                    )
                )
        elif role == "assistant":
            if text.strip():
                assistant_texts.append(text)
                message_id = _next_id("msg")
                event_index = len(records)
                records.append(
                    _event(
                        {
                            "type": "AgentMessage",
                            "id": message_id,
                            "phase": "commentary",
                            "content": [{"type": "Text", "text": text}],
                        }
                    )
                )
                response_index = len(records)
                records.append(
                    _response(
                        {
                            "type": "message",
                            "id": message_id,
                            "role": "assistant",
                            "phase": "commentary",
                            "content": [{"type": "output_text", "text": text}],
                        }
                    )
                )
                assistant_text_records.append((event_index, response_index))
            calls = tool_call_parts(message)
            if calls:
                dropped_tool_messages += 1
            for call_id, name, arguments in calls:
                if not call_id:
                    continue
                tool_use_ids.add(call_id)
                arguments_text = (
                    arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False)
                )
                call_item_id = _next_id("fc")
                records.append(
                    _event(
                        {
                            "type": "FunctionCall",
                            "id": call_item_id,
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments_text,
                        }
                    )
                )
                records.append(
                    _response(
                        {
                            "type": "function_call",
                            "id": call_item_id,
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments_text,
                            "status": "completed",
                        }
                    )
                )
        elif role == "tool":
            dropped_tool_messages += 1
            result_id = tool_result_id(message)
            if result_id and result_id in tool_use_ids:
                output_text = as_text(message.get("content"))
                records.append(
                    _event(
                        {
                            "type": "FunctionCallOutput",
                            "call_id": result_id,
                            "output": output_text,
                        }
                    )
                )
                records.append(
                    _response(
                        {
                            "type": "function_call_output",
                            "call_id": result_id,
                            "output": output_text,
                        }
                    )
                )
            else:
                orphan_tool_results += 1
        else:
            # system and unknown roles are not rendered.
            dropped_system_messages += 1

    final_text = assistant_texts[-1] if assistant_texts else ""
    if assistant_text_records:
        event_index, response_index = assistant_text_records[-1]
        records[event_index]["payload"]["item"]["phase"] = "final_answer"
        records[response_index]["payload"]["phase"] = "final_answer"
    first_user_text = user_texts[0] if user_texts else ""
    return CodexRollout(
        records=records,
        user_texts=user_texts,
        first_user_text=first_user_text,
        assistant_texts=assistant_texts,
        final_text=final_text,
        complete=bool(first_user_text and final_text),
        orphan_tool_results=orphan_tool_results,
        dropped_tool_messages=dropped_tool_messages,
        dropped_intermediate_assistant=(
            len(assistant_texts) - 1 if assistant_texts else 0
        ),
        dropped_system_messages=dropped_system_messages,
        real_time=real_time,
        last_ts=tick - step,
    )


def first_segment_timestamp(segments: Sequence[Any]) -> float | None:
    """Earliest real recorded time in planner segments, if any.

    Segments are either ``{"messages": [...]}`` records or bare message
    lists. Used by Codex hosts to start their clock at the history's first
    real message instead of the wall clock of the benchmark run.
    """

    for segment in segments:
        messages = segment.get("messages") if isinstance(segment, Mapping) else segment
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            continue
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            stamp = message.get("timestamp")
            if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
                return float(stamp)
    return None
