"""Session/messages schema for Codex CLI Chat Completions scenarios.

This is an additive loader. The legacy ``stages``/``events`` corpus format in
``harness/schema.py`` stays untouched and keeps working through the existing
runner. A session file is a converted, read-only view of that corpus:

    {
      "schema_version": 3,
      "suite": "memory_lifecycle",
      "source": {"corpus": "...", "rubric": "...", "corpus_sha256": "..."},
      "scenarios": [
        {
          "schema_version": 3,
          "id": "I1",
          "session": {
            "session_id": "thr_I1",
            "cwd": "/workspace",
            "model": null,
            "originator": "codex_cli_rs",
            "cli_version": "codex-cli-sim",
            "synthetic": true
          },
          "turns": [{"turn_id": "I1-T1", "message_start": 0, "message_end": 4}],
          "messages": [...],
          "meta": [...],
          "probes": [{"id": "I1-P1", "user_message": "...", "rubric_ref": "I1-P1"}],
          "checkpoints": [...]
        }
      ]
    }

``messages`` are pure OpenAI Chat Completions messages: only ``role``,
``content``, ``tool_calls`` and ``tool_call_id``. All provenance lives in the
index-aligned ``meta`` array. Probe prompts stay in ``probes`` so memory
ingestion can consume ``session_messages()`` without ever seeing a probe.
Legacy stage checkpoints are preserved in ``checkpoints`` at the exact
stage-boundary message count (possibly inside a turn, but never with
pending tool calls). Scoring
material (``expected``, ``forbidden``, rubric fields, evidence source ids)
belongs exclusively in ``rubric.json`` and is rejected here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 3
ROLES = {"system", "user", "assistant", "tool"}
_MESSAGE_KEYS = {
    "system": {"role", "content"},
    "user": {"role", "content"},
    "assistant": {"role", "content", "tool_calls"},
    "tool": {"role", "tool_call_id", "content"},
}
_META_KEYS = {
    "source_key",
    "original_id",
    "is_error",
    "exit_code",
    "synthetic",
    "reason",
}
_SESSION_KEYS = {
    "session_id",
    "cwd",
    "model",
    "originator",
    "cli_version",
    "synthetic",
}
_TURN_KEYS = {"turn_id", "message_start", "message_end"}
_CHECKPOINT_KEYS = {"probe_id", "stage_id", "turn_id", "message_count"}
_PROBE_KEYS = {"id", "user_message", "rubric_ref"}
_SCENARIO_KEYS = {
    "schema_version",
    "id",
    "session",
    "turns",
    "messages",
    "meta",
    "probes",
    "checkpoints",
}
_PRIVATE_KEYS = {
    "expected",
    "forbidden",
    "rationale",
    "evidence_sources",
    "evidence_kind",
    "tool_input",
    "expanded_history_review",
    "assertion_rubric",
    "agent_view",
    "action_task",
    "fields",
    "response_fields",
    "label_review",
    "historical_literal_fields",
    "history_message_count",
    "history_characters",
    "history_provider_tokens",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_message(message: Any, where: str) -> None:
    _require(isinstance(message, dict), f"{where}: message is not an object")
    role = message.get("role")
    _require(role in ROLES, f"{where}: bad message role {role!r}")
    allowed = _MESSAGE_KEYS[role]
    _require(
        set(message) <= allowed,
        f"{where}: unexpected message keys {sorted(set(message) - allowed)}",
    )
    _require(
        isinstance(message.get("content"), str), f"{where}: content is not a string"
    )
    if role != "assistant":
        _require("tool_calls" not in message, f"{where}: only assistant has tool_calls")
    if role == "tool":
        _require(
            isinstance(message.get("tool_call_id"), str)
            and bool(message["tool_call_id"]),
            f"{where}: bad tool_call_id",
        )

    if role != "assistant" or "tool_calls" not in message:
        return
    calls = message["tool_calls"]
    _require(isinstance(calls, list), f"{where}: tool_calls is not a list")
    for index, call in enumerate(calls):
        label = f"{where} tool_call[{index}]"
        _require(isinstance(call, dict), f"{label}: not an object")
        _require(
            set(call) == {"id", "type", "function"},
            f"{label}: tool call keys must be id/type/function",
        )
        _require(
            isinstance(call.get("id"), str) and bool(call["id"]),
            f"{label}: bad id",
        )
        _require(call.get("type") == "function", f"{label}: bad type")
        function = call.get("function")
        _require(isinstance(function, dict), f"{label}: bad function")
        _require(
            set(function) == {"name", "arguments"},
            f"{label}: function keys must be name and arguments",
        )
        _require(
            isinstance(function.get("name"), str) and bool(function["name"]),
            f"{label}: bad function name",
        )
        _require(
            isinstance(function.get("arguments"), str) and bool(function["arguments"]),
            f"{label}: arguments must be a JSON string",
        )
        try:
            arguments = json.loads(function["arguments"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label}: arguments are not valid JSON") from exc
        _require(isinstance(arguments, dict), f"{label}: arguments must be an object")


def _validate_meta(meta: Any, where: str) -> None:
    _require(isinstance(meta, dict), f"{where}: meta is not an object")
    _require(
        set(meta) <= _META_KEYS,
        f"{where}: unexpected meta keys {sorted(set(meta) - _META_KEYS)}",
    )
    _require(
        isinstance(meta.get("source_key"), str) and bool(meta["source_key"]),
        f"{where}: missing source_key",
    )
    for key in ("original_id", "reason"):
        if key in meta:
            _require(
                isinstance(meta[key], str) and bool(meta[key]),
                f"{where}: bad meta.{key}",
            )
    if "is_error" in meta:
        _require(isinstance(meta["is_error"], bool), f"{where}: bad meta.is_error")
    if "exit_code" in meta:
        _require(_is_int(meta["exit_code"]), f"{where}: bad meta.exit_code")
    if "synthetic" in meta:
        _require(isinstance(meta["synthetic"], bool), f"{where}: bad meta.synthetic")


def _replay(messages: list[dict[str, Any]], where: str) -> list[str]:
    """Replay tool call/result linkage; return calls still pending."""
    seen: set[str] = set()
    pending: list[str] = []
    for index, message in enumerate(messages):
        label = f"{where}[{index}]"
        if pending and message["role"] != "tool":
            subject = (
                "assistant message" if message["role"] == "assistant" else "user turn"
            )
            _require(False, f"{label}: {subject} interrupts tool calls")
        if message["role"] == "assistant":
            for call in message.get("tool_calls", []):
                call_id = call["id"]
                _require(
                    call_id not in seen,
                    f"{label}: duplicate tool call id {call_id}",
                )
                seen.add(call_id)
                pending.append(call_id)
        elif message["role"] == "tool":
            tool_call_id = message["tool_call_id"]
            _require(
                tool_call_id in seen,
                f"{label}: tool result references unknown call {tool_call_id}",
            )
            _require(
                tool_call_id in pending,
                f"{label}: tool result is out of order or duplicated",
            )
            pending.remove(tool_call_id)
    return pending


def validate_sessions(
    sessions: dict[str, Any], rubric: dict[str, Any] | None = None
) -> None:
    """Validate a session suite. Raises ``ValueError`` on the first violation."""
    _require(isinstance(sessions, dict), "sessions must be an object")
    _require(
        sessions.get("schema_version") == SCHEMA_VERSION,
        "unsupported session schema version",
    )
    _require(isinstance(sessions.get("suite"), str), "bad suite")
    source = sessions.get("source")
    _require(isinstance(source, dict), "bad source")
    _require(
        set(source) == {"corpus", "rubric", "corpus_sha256"}
        and all(isinstance(source[k], str) and source[k] for k in source),
        "bad source metadata",
    )
    scenarios = sessions.get("scenarios")
    _require(
        isinstance(scenarios, list) and bool(scenarios),
        "scenarios must be a non-empty list",
    )

    scenario_ids: set[str] = set()
    probe_ids: set[str] = set()

    for scenario in scenarios:
        _require(isinstance(scenario, dict), "scenario is not an object")
        sid = scenario.get("id")
        _require(isinstance(sid, str) and bool(sid), "bad scenario id")
        _require(sid not in scenario_ids, f"duplicate scenario {sid}")
        scenario_ids.add(sid)
        _require(
            not (_PRIVATE_KEYS & set(scenario)),
            f"{sid}: scoring material leaked into session",
        )
        _require(
            set(scenario) == _SCENARIO_KEYS,
            f"{sid}: scenario keys must be {sorted(_SCENARIO_KEYS)}",
        )
        _require(
            scenario["schema_version"] == SCHEMA_VERSION,
            f"{sid}: bad scenario schema version",
        )

        session = scenario["session"]
        _require(isinstance(session, dict), f"{sid}: session is not an object")
        _require(set(session) == _SESSION_KEYS, f"{sid}: bad session keys")
        _require(
            isinstance(session["session_id"], str) and bool(session["session_id"]),
            f"{sid}: bad session_id",
        )
        _require(session["cwd"] == "/workspace", f"{sid}: bad session cwd")
        _require(session["model"] is None, f"{sid}: model must be runtime-provided")
        _require(session["originator"] == "codex_cli_rs", f"{sid}: bad originator")
        _require(session["cli_version"] == "codex-cli-sim", f"{sid}: bad cli_version")
        _require(session["synthetic"] is True, f"{sid}: bad synthetic flag")

        messages = scenario["messages"]
        _require(isinstance(messages, list) and bool(messages), f"{sid}: no messages")
        for index, message in enumerate(messages):
            _validate_message(message, f"{sid} message[{index}]")
        _require(
            not (_PRIVATE_KEYS & set().union(*(set(m) for m in messages))),
            f"{sid}: benchmark fields in messages",
        )

        meta = scenario["meta"]
        _require(isinstance(meta, list), f"{sid}: meta is not a list")
        _require(
            len(meta) == len(messages),
            f"{sid}: meta length {len(meta)} != messages length {len(messages)}",
        )
        for index, item in enumerate(meta):
            _validate_meta(item, f"{sid} meta[{index}]")

        turns = scenario["turns"]
        _require(isinstance(turns, list) and bool(turns), f"{sid}: no turns")
        turn_ids: set[str] = set()
        previous_end = 0
        turn_starts: dict[str, int] = {}
        turn_ends: dict[str, int] = {}
        for index, turn in enumerate(turns):
            where = f"{sid} turn[{index}]"
            _require(isinstance(turn, dict), f"{where}: not an object")
            _require(set(turn) == _TURN_KEYS, f"{where}: unexpected keys")
            tid = turn["turn_id"]
            _require(
                isinstance(tid, str) and bool(tid) and tid not in turn_ids,
                f"{where}: bad or duplicate turn_id",
            )
            turn_ids.add(tid)
            start, end = turn["message_start"], turn["message_end"]
            _require(_is_int(start) and _is_int(end), f"{where}: bad boundaries")
            _require(start == previous_end, f"{where}: turn does not follow previous")
            _require(start < end <= len(messages), f"{where}: bad boundaries")
            _require(
                messages[start]["role"] == "user", f"{where}: turn must start with user"
            )
            _require(
                all(m["role"] != "user" for m in messages[start + 1 : end]),
                f"{where}: second user message inside turn",
            )
            turn_starts[tid] = start
            turn_ends[tid] = end
            previous_end = end
        _require(
            previous_end == len(messages), f"{sid}: turns do not cover all messages"
        )

        _require(
            not _replay(messages, f"{sid} messages"), f"{sid}: dangling tool calls"
        )

        checkpoints = scenario["checkpoints"]
        _require(isinstance(checkpoints, list), f"{sid}: checkpoints is not a list")
        checkpoint_ids: set[str] = set()
        for index, checkpoint in enumerate(checkpoints):
            where = f"{sid} checkpoint[{index}]"
            _require(isinstance(checkpoint, dict), f"{where}: not an object")
            _require(set(checkpoint) == _CHECKPOINT_KEYS, f"{where}: unexpected keys")
            pid = checkpoint["probe_id"]
            _require(
                isinstance(pid, str) and pid not in checkpoint_ids,
                f"{where}: bad or duplicate probe_id",
            )
            checkpoint_ids.add(pid)
            _require(
                isinstance(checkpoint["stage_id"], str)
                and bool(checkpoint["stage_id"]),
                f"{where}: bad stage_id",
            )
            tid = checkpoint["turn_id"]
            count = checkpoint["message_count"]
            _require(
                isinstance(tid, str)
                and tid in turn_starts
                and turn_starts[tid] < count <= turn_ends[tid],
                f"{where}: message_count is not inside its turn",
            )
            _require(
                not _replay(messages[:count], f"{where} prefix"),
                f"{where}: probe prefix has pending tool calls",
            )

        probes = scenario["probes"]
        _require(isinstance(probes, list), f"{sid}: probes is not a list")
        contents = {m["content"] for m in messages}
        for index, probe in enumerate(probes):
            where = f"{sid} probe[{index}]"
            _require(isinstance(probe, dict), f"{where}: probe is not an object")
            pid = probe.get("id")
            _require(
                isinstance(pid, str) and bool(pid) and pid not in probe_ids,
                f"{where}: bad or duplicate probe id",
            )
            probe_ids.add(pid)
            _require(set(probe) == _PROBE_KEYS, f"{where}: unexpected probe keys")
            _require(
                isinstance(probe["user_message"], str) and bool(probe["user_message"]),
                f"{where}: bad user_message",
            )
            _require(
                probe["user_message"] not in contents,
                f"{where}: probe prompt leaked into history",
            )
        if probes:
            _require(
                checkpoint_ids == {p["id"] for p in probes},
                f"{sid}: checkpoints do not cover all probes",
            )

    if rubric is not None:
        rubric_ids = {p["id"] for p in rubric["probes"]}
        _require(
            rubric_ids == probe_ids,
            "rubric probe ids differ from session probe ids: "
            f"missing={sorted(rubric_ids - probe_ids)}, "
            f"extra={sorted(probe_ids - rubric_ids)}",
        )
        _require(
            all(p["rubric_ref"] == p["id"] for p in _iter_probes(scenarios)),
            "rubric_ref must equal probe id",
        )


def _iter_probes(scenarios: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for scenario in scenarios:
        yield from scenario.get("probes", [])


def _public_message(message: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with only Chat Completions keys."""
    clean = {"role": message["role"], "content": message["content"]}
    if message["role"] == "tool":
        clean["tool_call_id"] = message["tool_call_id"]
    if message["role"] == "assistant" and "tool_calls" in message:
        clean["tool_calls"] = [
            {
                "id": call["id"],
                "type": call["type"],
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                },
            }
            for call in message["tool_calls"]
        ]
    return clean


def session_messages(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    """Return only pure Chat Completions history. Never includes probe prompts."""
    return [_public_message(m) for m in scenario["messages"]]


def probe_messages(scenario: dict[str, Any], probe_id: str) -> list[dict[str, Any]]:
    """Return the clean history visible at a probe's turn-aligned checkpoint.

    A missing checkpoint is an error, not a reason to expose the whole session:
    silently widening a probe's history would leak future facts. Probe prompts
    are never part of the returned history.
    """
    for checkpoint in scenario.get("checkpoints", []):
        if checkpoint["probe_id"] == probe_id:
            count = checkpoint["message_count"]
            return [_public_message(m) for m in scenario["messages"][:count]]
    raise ValueError(f"{scenario['id']}: no checkpoint for probe {probe_id}")


def iter_probes(sessions: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield all probes; metadata needed to answer, never answer gold."""
    yield from _iter_probes(sessions["scenarios"])


def render_provider_messages(
    scenario: dict[str, Any],
    probe_id: str | None = None,
    include_history: bool = True,
) -> list[dict[str, Any]]:
    """Render the exact Chat Completions payload for a provider call.

    Provenance/meta is always dropped. With ``include_history=False`` only the
    optional probe prompt is returned (the ``no_memory`` baseline).
    """
    if include_history:
        messages = (
            probe_messages(scenario, probe_id)
            if probe_id is not None
            else session_messages(scenario)
        )
    else:
        messages = []
    if probe_id is not None:
        probe = next((p for p in scenario["probes"] if p["id"] == probe_id), None)
        if probe is None:
            raise ValueError(f"{scenario['id']}: unknown probe {probe_id}")
        messages.append({"role": "user", "content": probe["user_message"]})
    return messages


def load_sessions(
    path: str | Path, rubric_path: str | Path | None = None
) -> dict[str, Any]:
    """Load and validate a session suite from disk."""
    sessions = json.loads(Path(path).read_text(encoding="utf-8"))
    rubric = (
        json.loads(Path(rubric_path).read_text(encoding="utf-8"))
        if rubric_path is not None
        else None
    )
    validate_sessions(sessions, rubric)
    return sessions
