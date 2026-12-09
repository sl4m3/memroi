#!/usr/bin/env python3
"""Convert legacy memory-lifecycle corpora into Codex CLI session scenarios.

Usage:
    python tools/convert_corpus_to_sessions.py --all
    python tools/convert_corpus_to_sessions.py \
        --corpus data/memory-lifecycle-2026-11-22/corpus.json \
        --rubric data/memory-lifecycle-2026-11-22/rubric.json \
        --output data/memory-lifecycle-2026-11-22/sessions.json

The legacy ``corpus.json``/``rubric.json`` stay untouched. The converter is
deterministic: regenerating a suite must produce byte-identical JSON.

Mapping rules (documented gaps are reported on stderr, never silently fixed):
  * one canonical scenario = one Codex CLI ``session`` with pure Chat
    Completions messages; no benchmark fields ever enter ``messages``;
  * every message has an index-aligned ``meta`` entry carrying ``source_key``
    and, where known, ``is_error``/``exit_code``/``synthetic``/``reason``/
    ``original_id``;
  * legacy event rows become ``messages`` in the original order, except that
    an unpaired tool result gets its own synthetic assistant message carrying
    the call immediately before it;
  * an assistant row with ``tool_calls_present`` is a JSON wrapper. A parsed
    wrapper keeps text and calls in one assistant message. An unparsable
    wrapper keeps its text only and each following tool row gets a separate
    synthetic assistant message with a placeholder call;
  * original call ids are almost always the redaction placeholder
    ``[LONG_IDENTIFIER]`` and repeat, so stable synthetic ids of the form
    ``call_<source_key>_<index>`` are assigned. The original id, when present,
    is preserved in ``meta.original_id``;
  * when a wrapper is too corrupted to parse or the source has no tool call at
    all, an explicitly marked placeholder call is emitted with
    ``arguments={"__placeholder__": true, ...}`` and counted as a data gap;
  * a user message starts a new turn. Stage checkpoints map to the exact
    message count at the stage boundary (the history a real agent would
    have seen at that moment), even when the boundary falls inside a turn;
    cuts inside a turn are reported as gaps. A checkpoint never extends
    into a later stage;
  * probes are rendered from the public ``agent_view``/``action_task`` only and
    stored outside ``messages``. All gold fields stay in ``rubric.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.schema import apply_field_contracts, validate_corpus  # noqa: E402
from harness.session_schema import SCHEMA_VERSION, validate_sessions  # noqa: E402

SUITES = (
    (
        ROOT / "data/memory-lifecycle-2026-11-22/corpus.json",
        ROOT / "data/memory-lifecycle-2026-11-22/rubric.json",
        ROOT / "data/memory-lifecycle-2026-11-22/sessions.json",
    ),
    (
        ROOT / "data/memory-lifecycle-2026-11-22-v2/corpus.json",
        ROOT / "data/memory-lifecycle-2026-11-22-v2/rubric.json",
        ROOT / "data/memory-lifecycle-2026-11-22-v2/sessions.json",
    ),
    (
        ROOT / "examples/mini-15-rounds/corpus.json",
        ROOT / "examples/mini-15-rounds/rubric.json",
        ROOT / "examples/mini-15-rounds/sessions.json",
    ),
)
PLACEHOLDER_REASON = "tool_input_unavailable_in_source"
_CONTENT_RE = re.compile(r'^\s*\{\s*"content"\s*:\s*("(?:\\.|[^"\\])*")')


class GapCollector:
    """Explicit, countable list of source-data gaps encountered in conversion."""

    def __init__(self, suite: str) -> None:
        self.suite = suite
        self.items: list[dict[str, str]] = []

    def add(self, scenario: str, source_key: str, kind: str, detail: str) -> None:
        self.items.append(
            {
                "scenario": scenario,
                "source_key": source_key,
                "kind": kind,
                "detail": detail,
            }
        )

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item["kind"]] = counts.get(item["kind"], 0) + 1
        return counts


def _placeholder_arguments(source_key: str, *, raw: str | None = None) -> str:
    payload: dict[str, Any] = {
        "__placeholder__": True,
        "reason": PLACEHOLDER_REASON,
        "source_key": source_key,
    }
    if raw is not None:
        payload["raw_fragment"] = raw[:2000]
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _normalise_arguments(
    value: Any, source_key: str, gaps: GapCollector, scenario: str
) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            gaps.add(
                scenario,
                source_key,
                "unparseable_tool_arguments",
                "fallback placeholder preserves the raw fragment",
            )
            return _placeholder_arguments(source_key, raw=value)
        value = parsed
    if not isinstance(value, dict):
        gaps.add(
            scenario,
            source_key,
            "non_object_tool_arguments",
            f"got {type(value).__name__}",
        )
        return _placeholder_arguments(
            source_key, raw=json.dumps(value, ensure_ascii=False)
        )
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _wrapper_content(raw: str) -> tuple[str, list[dict[str, Any]], bool]:
    """Return (content, calls, parsed) for an assistant tool-call wrapper."""
    try:
        wrapper = json.loads(raw)
        calls = wrapper.get("tool_calls")
        if isinstance(calls, str):
            calls = json.loads(calls)
        if not isinstance(wrapper, dict) or not isinstance(calls, list):
            raise ValueError("not a tool-call wrapper")
        content = wrapper.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        return content, calls, True
    except (ValueError, TypeError, AttributeError):
        match = _CONTENT_RE.match(raw)
        if match:
            try:
                content = json.loads(match.group(1))
            except json.JSONDecodeError:
                content = match.group(1)
        else:
            content = raw
        if not isinstance(content, str):
            content = str(content)
        return content, [], False


def render_probe_message(probe: dict[str, Any]) -> str:
    """Render the public agent view of a probe as a user message.

    Only public fields are read. Field contracts mirror the render-time
    contracts already applied by the legacy harness runner.
    """
    action = probe.get("action_task")
    view = action["agent_view"] if action else probe["agent_view"]
    view = apply_field_contracts(probe, view)
    parts: list[str] = [f"Goal: {view['goal']}"]
    if view.get("context"):
        parts.append(f"Context:\n{view['context']}")
    if view.get("initial_observation"):
        parts.append(f"Initial observation: {view['initial_observation']}")
    if view.get("inputs"):
        parts.append(
            "Inputs:\n" + json.dumps(view["inputs"], ensure_ascii=False, indent=2)
        )
    # Action views describe fields through action names; keep the public
    # response field list from the normal view when the action view omits it.
    fields = (
        view.get("response_fields") or probe["agent_view"].get("response_fields") or []
    )
    if fields:
        parts.append(
            "Response fields (one literal value per field): " + ", ".join(fields)
        )
    definitions = view.get("field_definitions")
    if definitions:
        parts.append(
            "Field definitions:\n"
            + json.dumps(definitions, ensure_ascii=False, indent=2)
        )
    actions = view.get("actions")
    if actions:
        parts.append(
            "Available actions:\n" + json.dumps(actions, ensure_ascii=False, indent=2)
        )
    return "\n\n".join(parts)


def convert_scenario(
    case: dict[str, Any],
    sources: dict[str, Any],
    suite: str,
    corpus_name: str,
    gaps: GapCollector,
) -> dict[str, Any]:
    sid = case["id"]
    events = [event for stage in case["stages"] for event in stage["events"]]
    messages: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    pending: list[str] = []
    call_counters: dict[str, int] = {}
    unparsable_wrapper: str | None = None
    event_counts: list[int] = []

    def add(message: dict[str, Any], meta_item: dict[str, Any]) -> None:
        messages.append(message)
        meta.append(meta_item)

    def next_call_id(key: str) -> str:
        index = call_counters.get(key, 0)
        call_counters[key] = index + 1
        return f"call_{key}_{index}"

    for event in events:
        key = event["source_key"]
        source = sources[key]
        role = source["role"]
        content = source["content"]

        if role == "user":
            if pending:
                gaps.add(
                    sid,
                    key,
                    "dangling_tool_calls",
                    f"{len(pending)} call(s) had no tool result before next user turn",
                )
                pending.clear()
            unparsable_wrapper = None
            add(
                {"role": "user", "content": content},
                {"source_key": key},
            )
        elif role == "assistant":
            wrapper_calls: list[dict[str, Any]] = []
            if source.get("tool_calls_present"):
                content, wrapper_calls, parsed = _wrapper_content(content)
                unparsable_wrapper = None if parsed else key
                if not parsed:
                    gaps.add(
                        sid,
                        key,
                        "unparseable_tool_call_wrapper",
                        "each following tool row gets a separate synthetic call",
                    )
            else:
                unparsable_wrapper = None

            message: dict[str, Any] = {"role": "assistant", "content": content}
            meta_item: dict[str, Any] = {"source_key": key}
            if wrapper_calls:
                calls: list[dict[str, Any]] = []
                original_ids: list[str] = []
                for original in wrapper_calls:
                    call_id = next_call_id(key)
                    function = original.get("function") or {}
                    name = (
                        function.get("name")
                        or source.get("tool_name")
                        or "unknown_tool"
                    )
                    call_type = original.get("type")
                    if call_type != "function":
                        gap_detail = f"non-function tool call type {call_type!r}"
                        gaps.add(sid, key, "non_function_tool_call", gap_detail)
                        call_type = "function"
                    calls.append(
                        {
                            "id": call_id,
                            "type": call_type,
                            "function": {
                                "name": name,
                                "arguments": _normalise_arguments(
                                    function.get("arguments"), key, gaps, sid
                                ),
                            },
                        }
                    )
                    pending.append(call_id)
                    original_id = original.get("id")
                    if isinstance(original_id, str) and original_id:
                        original_ids.append(original_id)
                        if original_id == "[LONG_IDENTIFIER]":
                            gaps.add(
                                sid,
                                key,
                                "redacted_tool_call_id",
                                "stable synthetic call id assigned",
                            )
                message["tool_calls"] = calls
                if original_ids:
                    distinct = list(dict.fromkeys(original_ids))
                    meta_item["original_id"] = (
                        distinct[0] if len(distinct) == 1 else ",".join(distinct)
                    )
            add(message, meta_item)
        elif role == "tool":
            if pending:
                call_id = pending.pop(0)
            else:
                call_id = next_call_id(key)
                reason = (
                    "unparseable_tool_call_wrapper"
                    if unparsable_wrapper is not None
                    else "missing_tool_call"
                )
                gap_key = unparsable_wrapper or key
                name = source.get("tool_name") or "unknown_tool"
                gaps.add(
                    sid,
                    gap_key,
                    reason,
                    f"placeholder call with function name {name!r}",
                )
                add(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": _placeholder_arguments(key),
                                },
                            }
                        ],
                    },
                    {
                        "source_key": gap_key,
                        "synthetic": True,
                        "reason": reason,
                    },
                )
            exit_code = source.get("exit_code")
            meta_item: dict[str, Any] = {"source_key": key}
            if isinstance(exit_code, int):
                meta_item["is_error"] = exit_code != 0
                meta_item["exit_code"] = exit_code
            add(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                },
                meta_item,
            )
        else:
            raise ValueError(f"{suite}/{sid}: unsupported source role {role!r}")
        event_counts.append(len(messages))

    if pending:
        gaps.add(
            sid,
            "end",
            "dangling_tool_calls",
            f"{len(pending)} call(s) had no tool result",
        )

    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not starts or starts[0] != 0:
        raise ValueError(f"{suite}/{sid}: session must start with a user message")
    turns = [
        {
            "turn_id": f"{sid}-T{index}",
            "message_start": start,
            "message_end": end,
        }
        for index, (start, end) in enumerate(
            zip(starts, starts[1:] + [len(messages)]), start=1
        )
    ]
    checkpoints: list[dict[str, Any]] = []
    cursor = 0
    for stage in case["stages"]:
        cursor += len(stage["events"])
        raw_count = event_counts[cursor - 1]
        aligned = raw_count
        turn = next(
            t for t in turns if t["message_start"] < aligned <= t["message_end"]
        )
        if aligned != turn["message_end"]:
            gaps.add(
                sid,
                stage["id"],
                "checkpoint_inside_turn",
                f"stage ended at message {raw_count} inside {turn['turn_id']} "
                f"(ends {turn['message_end']}); probe sees the exact stage prefix",
            )
        for probe in stage.get("probes", []):
            checkpoints.append(
                {
                    "probe_id": probe["id"],
                    "stage_id": stage["id"],
                    "turn_id": turn["turn_id"],
                    "message_count": aligned,
                }
            )

    probes = [
        {
            "id": probe["id"],
            "user_message": render_probe_message(probe),
            "rubric_ref": probe["id"],
        }
        for stage in case["stages"]
        for probe in stage.get("probes", [])
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "id": sid,
        "session": {
            "session_id": f"thr_{sid}",
            "cwd": "/workspace",
            "model": None,
            "originator": "codex_cli_rs",
            "cli_version": "codex-cli-sim",
            "synthetic": True,
        },
        "turns": turns,
        "messages": messages,
        "meta": meta,
        "probes": probes,
        "checkpoints": checkpoints,
    }


def convert_file(
    corpus_path: Path, rubric_path: Path, output_path: Path
) -> dict[str, Any]:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
    # validate_corpus enforces the corpus sha256; keep using the frozen source.
    validate_corpus(corpus)
    suite = corpus_path.parent.name
    gaps = GapCollector(suite)
    sessions: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": corpus.get("benchmark"),
        "source": {
            "corpus": corpus_path.name,
            "rubric": rubric_path.name,
            "corpus_sha256": corpus.get("sha256"),
        },
        "scenarios": [
            convert_scenario(case, corpus["sources"], suite, corpus_path.name, gaps)
            for case in corpus["scenarios"]
        ],
    }
    validate_sessions(sessions, rubric)
    text = json.dumps(sessions, ensure_ascii=False, indent=2) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(
        f"{suite}: {len(sessions['scenarios'])} scenarios, "
        f"{sum(len(s['messages']) for s in sessions['scenarios'])} messages, "
        f"{sum(len(s['probes']) for s in sessions['scenarios'])} probes; "
        f"gaps={json.dumps(gaps.counts(), sort_keys=True)}",
        file=sys.stderr,
    )
    return sessions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--all", action="store_true", help="convert both bundled suites in place"
    )
    args = parser.parse_args()
    pairs: list[tuple[Path, Path, Path]]
    if args.all:
        if args.corpus or args.rubric or args.output:
            parser.error("--all cannot be combined with --corpus/--rubric/--output")
        pairs = list(SUITES)
    else:
        if not (args.corpus and args.rubric and args.output):
            parser.error("--corpus, --rubric and --output are required without --all")
        pairs = [(args.corpus, args.rubric, args.output)]
    for corpus, rubric, output in pairs:
        convert_file(corpus, rubric, output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
