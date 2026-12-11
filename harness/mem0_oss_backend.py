"""mem0 OSS in-process memory arm (``mem0_oss``) for the action-task benchmark.

The heavy optional dependency ``mem0ai`` is imported lazily, only inside the
production factory. Offline runs without the ``mem0`` extra never touch this
module's mem0 code paths; unit tests inject a fake ``memory_factory``.

Render contract (native mem0 Codex plugin distillation, upstream main
``integrations/codex-plugin/core/memory_core.py`` + ``hooks/adapter.py``):

* Raw tool events are NEVER sent to extraction. ``add()`` receives only
  ``user``/``assistant`` dialogue turns with string content (the only
  form mem0ai 2.2.1 ``parse_messages`` forwards; raw ``role=tool``
  messages / ``tool_calls`` fields would be silently dropped anyway).
* Tool pairs of a segment are distilled locally exactly like the
  plugin's ``tool_payload``/``build_episode`` (corpus tool names mapped
  onto plugin categories, see ``_distill_tool_calls``): write/patch
  calls contribute a modified path, terminal/command calls contribute
  command + kind + result preview + failed status, read/search/other
  calls contribute no evidence.
* ``build_semantic_evidence`` semantics: the distilled evidence
  (changed paths first 20, each bounded 500; command lines ONLY when
  the segment contains a failed command, then ALL its commands as
  ``[status/kind] command — result`` lines with the result bounded 500
  onto one line; whole block bounded 8000) is appended to the content
  of the segment's LAST assistant turn, or sent as a standalone
  assistant turn when the segment has no assistant turn. Successful
  tool results and file contents never reach extraction by product
  design. Ingest segmentation cuts only between whole units (never
  inside one rendered turn); the rendered-token cap is applied to the
  dialogue turns (evidence is bounded separately at 8000 chars and is
  counted in ``rendered_benchmark_tokens`` at add time).
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import threading
import time
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from harness.config_env import ConfigEnvError, expand_config_env
from harness.codex_transcript import as_text, tool_call_parts, tool_result_id
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_providers import GenerationGate, estimate_prompt_tokens

MEM0AI_PIN = "2.2.1"
# Source: mem0 Codex plugin, upstream main integrations/codex-plugin/
# core/memory_core.py (tool_payload/_tool_result_preview/build_episode/
# build_semantic_evidence/build_extraction_messages/_render_command_lines)
# + hooks/adapter.py (_post_tool failed detection), read 2026-12-11;
# full analysis .opencode/analysis/mem0-plugin-capture-design.md.
MEM0_RENDER_DEVIATION = (
    "plugin-native distillation (mem0 codex-plugin memory_core.py, main, "
    "read 2026-12-11): raw tool events are never sent to extraction -- "
    "mem0 OSS parse_messages forwards only system/user/assistant string "
    "content, and the plugin itself distills tool events locally; "
    "add() therefore receives user/assistant dialogue only (verbatim, "
    "source order), plus semantic evidence appended to the LAST "
    "assistant turn of each add unit (standalone assistant turn when "
    "the unit has none): changed paths (first 20 unique modified "
    "paths, each bounded 500 chars) and -- only when the unit contains "
    "a failed command -- all unit command lines ([status/kind] command "
    "-- result bounded 500 chars onto one line); whole evidence block "
    "bounded 8000 chars. The add unit is one harness segment in the "
    "default profile; under the codex_plugin profile it is one "
    "checkpoint block (the plugin's flush packet, "
    "build_semantic_evidence granularity), so the evidence caps and "
    "the failed-command condition apply per block, not per planner "
    "segment -- a failed command anywhere in the block renders every "
    "command line of the block. A single oversized planner segment "
    "split into consecutive adds carries its evidence whole on the "
    "last add only. Successful tool results and file contents "
    "never reach extraction by product design; read/search/other tool "
    "calls contribute no evidence; tool_input_unavailable_in_source "
    "inputs invent no path/command; orphan tool results and calls "
    "without a result are counted, not rendered. tool_fed is "
    "redefined as tool_pairs (matched tool pairs processed by the "
    "distiller) for runner-schema compatibility; "
    "new round at each user message (lifecycle_rounds semantics)"
)

# ---------------------------------------------------------------------------
# mem0 Codex plugin profile (upstream integrations/codex-plugin, plugin
# version 0.3.3, mem0 commit 50d6f4435b39a94fcc410fc25b45e237849d3bc5,
# core/memory_core.py + core/hook_runner.py, read 2026-12-11). Copied
# verbatim so the arm extracts and recalls the way the plugin's authors
# designed it. Only what mem0 OSS can express is used; see
# MEM0_PLUGIN_PROFILE_DEVIATION for what the OSS library cannot do.
# ---------------------------------------------------------------------------

MEM0_PLUGIN_PROJECT_MEMORY_INSTRUCTIONS = """Save concise repository facts that will help with future coding work.

A completed change should produce one memory explaining the resulting behavior, where it is implemented when useful, and any important constraints or reasoning. Exploration or accepted decisions may produce separate memories only when they are independently useful.

Use the coding agent's final response for conclusions about current repository behavior. Do not save proposed or recommended changes unless the user accepted them or the coding agent completed them. Treat subagent responses as supporting repository evidence, not as decisions.

Write about the repository, not the user, assistant, session, or task. Do not include test results, documentation updates, release notes, or temporary state.

If nothing useful was established, return no memories."""

MEM0_PLUGIN_PERSONAL_MEMORY_INSTRUCTIONS = """Save concise facts about the user that will help in any repository: preferred tools, package managers, languages, coding style, review and communication preferences, and anything the user explicitly asked to be remembered about themselves.

Write in the third person about the user, not about the repository, the assistant, the session, or the task. Do not save repository facts, project decisions, commands, or what was built.

Never save that the user has no preferences or that nothing was learned. If nothing was learned about the user, return no memories."""

# The plugin sends both texts on one Platform add (agent_custom_instructions
# for the project scope, custom_instructions for the user scope). mem0 OSS
# has a single ``custom_instructions`` slot, so both go in, labelled.
MEM0_PLUGIN_CUSTOM_INSTRUCTIONS = (
    "Repository memories:\n"
    + MEM0_PLUGIN_PROJECT_MEMORY_INSTRUCTIONS
    + "\n\nUser memories:\n"
    + MEM0_PLUGIN_PERSONAL_MEMORY_INSTRUCTIONS
)
# Periodic checkpoint (memory_core.select_checkpoint_events): a Stop hook
# flushes once 5 exchanges, 10 messages or 40000 source chars are pending.
MEM0_PLUGIN_CHECKPOINT_EXCHANGES = 5
MEM0_PLUGIN_CHECKPOINT_MESSAGES = 10
MEM0_PLUGIN_CHECKPOINT_SOURCE_CHARS = 40000
# extraction_message_batches: one add request carries at most ~24000
# estimated tokens (harness heuristic estimator, evidence included).
MEM0_PLUGIN_MAX_EXTRACTION_INPUT_TOKENS = 24000
# first_prompt_memory_output: search(top_k=5, rerank=False, latest_only=True)
# and format_context(max_context_chars=4000) with this heading.
MEM0_PLUGIN_RECALL_TOP_K = 5
MEM0_PLUGIN_MAX_CONTEXT_CHARS = 4000
MEM0_PLUGIN_CONTEXT_HEADING = (
    "Mem0 found these relevant memories from earlier work in this repository:"
)
# Source pin of the profile above (the plugin has no release tags; its
# .codex-plugin/plugin.json version at this commit is 0.3.3).
MEM0_PLUGIN_VERSION = "0.3.3"
MEM0_PLUGIN_COMMIT = "50d6f4435b39a94fcc410fc25b45e237849d3bc5"
# first_prompt_memory_output: no search for a prompt shorter than
# MEM0_CODE_MIN_QUERY_CHARS (default 20) after strip(); the query is
# bounded(prompt, 6000) (cut with a "...[truncated N chars]" note).
MEM0_PLUGIN_MIN_QUERY_CHARS = 20
MEM0_PLUGIN_MAX_QUERY_CHARS = 6000
MEM0_PLUGIN_PROFILE_DEVIATION = (
    "codex_plugin profile on mem0 OSS: the plugin talks to the hosted Mem0 "
    "Platform; mem0 OSS 2.2.1 has no custom_categories (the plugin's five "
    "coding categories are not applied), no separate project/user "
    "instruction slots (both texts share custom_instructions, labelled) "
    "and no latest_only search filter. Checkpoint cadence, the "
    "estimated 24000-token add budget (harness heuristic token "
    "estimate, evidence included), top_k=5 without rerank and the "
    "4000-char context format follow the plugin, as do its first-prompt "
    "guards (no search below 20 query chars, query bounded to 6000 chars); "
    "source pinned to plugin 0.3.3 at mem0 commit 50d6f44. Evidence is built "
    "per checkpoint block (the plugin's flush packet), not per "
    "harness segment: the 20-path cap, the 8000-char evidence cap and "
    "the failed-command condition are block-level, and a single "
    "oversized segment split across adds carries its evidence whole "
    "on the last add only. The plugin's idle flush (300 s) and session-end "
    "flush are emulated by flushing pending exchanges at each probe barrier."
)
_PLUGIN_PROFILES = frozenset({"codex_plugin", "none"})

_TRANSIENT_CODES = frozenset({429, 502, 503, 504})
_TRANSIENT_MARKERS = (
    "429",
    "502",
    "503",
    "504",
    "rate limit",
    "rate_limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
)
_PLACEHOLDER_RE = re.compile(r"<[^>]+>")

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "llm",
        "embedder",
        "reranker",
        "vector_store",
        "history_db_path",
        "ingest",
        "limits",
        "plugin_profile",
    }
)
_LLM_KEYS = frozenset(
    {
        "provider",
        "model",
        "base_url",
        "temperature",
        "max_tokens",
        "api_key_env",
        "api_key_token_file",
    }
)
_EMBEDDER_KEYS = frozenset(
    {
        "provider",
        "base_url",
        "model",
        "dimensions",
        "api_key_env",
        "api_key_token_file",
    }
)
_RERANKER_KEYS = frozenset({"mode", "base_url", "model"})
_VECTOR_KEYS = frozenset({"provider", "collection_name", "path"})
_INGEST_KEYS = frozenset(
    {
        "rounds_per_add",
        "max_messages_per_add",
        "max_rendered_benchmark_tokens_per_add",
    }
)
_LIMITS_KEYS = frozenset(
    {
        "max_add_calls_per_family",
        "max_add_calls_per_run",
        "timeout_s",
        "add_max_retries",
        "search_max_retries",
    }
)


class MemoryBackendError(SessionActionError):
    """Ingest/search/cap failure isolated to one family (status memory_error)."""


# ---------------------------------------------------------------------------
# Dialogue rendering + plugin-style tool distillation / semantic evidence
# ---------------------------------------------------------------------------
#
# Source (read 2026-12-11): mem0 Codex plugin upstream main
# integrations/codex-plugin/core/memory_core.py -- ``tool_payload`` /
# ``_tool_result_preview`` / ``build_episode`` /
# ``build_semantic_evidence`` / ``build_extraction_messages`` /
# ``_render_command_lines`` -- and hooks/adapter.py ``_post_tool``
# (failed detection). Full analysis:
# .opencode/analysis/mem0-plugin-capture-design.md.
#
# Corpus tool names map onto plugin categories:
#   write_file/patch (+ Write/Edit/MultiEdit/NotebookEdit) -> modified
#   read_file (+ Read)                                     -> read
#   terminal/Bash, or any call carrying a ``command``      -> command
#   search_files/web_search/web_extract/Grep/Glob/...      -> other
# Only modified paths and (failed-gated) command lines ever enter the
# evidence block; read/search/other calls contribute nothing to it.
# Caps mirror upstream ``bounded()``: distiller input path <=1000 /
# command <=2000 / result preview <=2500; evidence path and command
# result <=500 each; whole evidence block <=8000. Unlike upstream
# ``bounded()`` this helper does not apply secret redaction (sources
# reaching this module are already redacted upstream; dialogue turns
# are verbatim by contract).

from bisect import bisect_left, bisect_right

MAX_PATH_CHARS = 1000
MAX_COMMAND_CHARS = 2000
MAX_RESULT_CHARS = 2500
MAX_EVIDENCE_PATHS = 20
MAX_EVIDENCE_PATH_CHARS = 500
MAX_EVIDENCE_RESULT_CHARS = 500
MAX_EVIDENCE_CHARS = 8000

# Upstream TEST_COMMAND_RE / BUILD_COMMAND_RE, verbatim (main).
TEST_COMMAND_RE = re.compile(
    r"(?:^|\s)(?:pytest|py\.test|jest|vitest|go\s+test|cargo\s+test|"
    r"npm\s+(?:run\s+)?test|pnpm\s+(?:run\s+)?test|yarn\s+test|"
    r"mvn\s+test|gradle\s+test|make\s+test)(?:\s|$)",
    re.IGNORECASE,
)
BUILD_COMMAND_RE = re.compile(
    r"(?:^|\s)(?:npm|pnpm|yarn)\s+(?:run\s+)?build(?:\s|$)|"
    r"(?:^|\s)(?:cargo|go|mvn|gradle|make)\s+build(?:\s|$)",
    re.IGNORECASE,
)

_TOOL_INPUT_UNAVAILABLE = "tool_input_unavailable_in_source"
_RESULT_PREVIEW_KEYS = (
    "stdout",
    "stderr",
    "output",
    "content",
    "error",
    "filePath",
    "success",
    "interrupted",
)
_WRITE_TOOL_NAMES = frozenset(
    {"write_file", "patch", "write", "edit", "multiedit", "notebookedit"}
)
_READ_TOOL_NAMES = frozenset({"read_file", "read"})
_COMMAND_TOOL_NAMES = frozenset({"terminal", "bash"})


def _plugin_bounded(value: Any, limit: int) -> str:
    """Upstream ``bounded()`` minus redaction: strip, then cut + marker."""

    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, default=str)
    )
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _arguments_unavailable(arguments: Any) -> bool:
    """True for the source placeholder marking absent tool input."""

    if isinstance(arguments, Mapping):
        return bool(
            arguments.get("reason") == _TOOL_INPUT_UNAVAILABLE
            or arguments.get("__placeholder__") is True
        )
    if isinstance(arguments, str):
        return _TOOL_INPUT_UNAVAILABLE in arguments
    return False


def _failed_from_result_dict(result: Any) -> bool | None:
    """Adapter ``_post_tool`` failed detection, in upstream precedence.

    ``exit_code`` (int, non-bool) wins, then ``isError`` (bool), then
    ``success`` (bool); anything else is unknown (``None``).
    """

    if not isinstance(result, Mapping):
        return None
    exit_code = result.get("exit_code")
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        return exit_code != 0
    if isinstance(result.get("isError"), bool):
        return bool(result["isError"])
    if isinstance(result.get("success"), bool):
        return not bool(result["success"])
    return None


def _parse_result_dict(content: Any) -> dict[str, Any] | None:
    """Best-effort JSON-dict view of a tool result payload.

    Corpus tool results are strings: bare JSON, an
    ``<untrusted_tool_result>``-wrapped JSON document, or JSON behind a
    prose prefix. Decode the first JSON object found; truncated or
    non-JSON payloads yield ``None`` (preview falls back to raw text).
    """

    if isinstance(content, Mapping):
        return dict(content)
    text = as_text(content).strip()
    if not text:
        return None
    candidates = [text]
    wrapped = re.search(
        r"<untrusted_tool_result[^>]*>(.*?)</untrusted_tool_result>",
        text,
        re.DOTALL,
    )
    if wrapped:
        candidates.insert(0, wrapped.group(1).strip())
    for candidate in candidates:
        start = candidate.find("{")
        if start < 0:
            continue
        try:
            decoded, _end = json.JSONDecoder().raw_decode(candidate[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            return decoded
    return None


def _tool_result_preview(content: Any, parsed: Mapping[str, Any] | None) -> str:
    """Upstream ``_tool_result_preview``: dict payloads keep only the
    diagnostic keys (else the key list), everything bounded 2500."""

    if parsed is not None:
        selected = {key: parsed[key] for key in _RESULT_PREVIEW_KEYS if key in parsed}
        if not selected:
            selected = {"keys": sorted(parsed.keys())[:20]}
        return _plugin_bounded(
            json.dumps(selected, ensure_ascii=False, default=str), MAX_RESULT_CHARS
        )
    return _plugin_bounded(as_text(content), MAX_RESULT_CHARS)


def _command_kind(command: str) -> str:
    if TEST_COMMAND_RE.search(command):
        return "test"
    if BUILD_COMMAND_RE.search(command):
        return "build"
    return "shell"


@dataclass
class _DistilledCall:
    """One tool call distilled plugin-style, attributed to its unit."""

    unit_index: int
    tool_name: str
    category: str  # modified | read | command | other
    path: str | None = None
    command: str | None = None
    command_kind: str = "shell"
    status: str = "unknown"  # failed | succeeded | unknown
    result_preview: str = ""
    paired: bool = False


def _extract_path(arguments: Mapping[str, Any]) -> str | None:
    for key in ("file_path", "path", "notebook_path", "filePath"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return _plugin_bounded(value, MAX_PATH_CHARS)
    return None


def _classify_call(unit_index: int, name: str, arguments: Any) -> _DistilledCall:
    lname = str(name).lower()
    call = _DistilledCall(unit_index=unit_index, tool_name=str(name), category="other")
    args: Mapping[str, Any] = arguments if isinstance(arguments, Mapping) else {}
    if _arguments_unavailable(arguments):
        # Placeholder input: invent no path and no command.
        if lname in _WRITE_TOOL_NAMES:
            call.category = "modified"
        elif lname in _READ_TOOL_NAMES:
            call.category = "read"
        elif lname in _COMMAND_TOOL_NAMES:
            call.category = "command"
        return call
    if lname in _WRITE_TOOL_NAMES:
        call.category = "modified"
        call.path = _extract_path(args)
    elif lname in _READ_TOOL_NAMES:
        call.category = "read"
        call.path = _extract_path(args)
    elif lname in _COMMAND_TOOL_NAMES or isinstance(args.get("command"), str):
        call.category = "command"
        raw_command = args.get("command")
        call.command = _plugin_bounded(
            raw_command if isinstance(raw_command, str) else "",
            MAX_COMMAND_CHARS,
        )
        call.command_kind = _command_kind(call.command)
    return call


def _distill_tool_calls(
    units: Sequence["_Unit"],
) -> tuple[list[_DistilledCall], dict[str, int]]:
    """Walk units once, pairing calls with results by id (record scope).

    Pairing mirrors the shared Codex transcript renderer: calls without
    an id are not registered, tool results with no pending call are
    orphans (counted, never distilled), calls still pending at scope
    end are counted as without-result (their command status stays
    ``unknown``; a write path is still distilled from its arguments).
    ``tool_fed`` is redefined as ``tool_pairs`` (matched pairs the
    distiller processed) for runner-schema compatibility.
    """

    calls: list[_DistilledCall] = []
    pending: dict[str, _DistilledCall] = {}
    tool_pairs = 0
    orphan_tool_results = 0
    for unit_index, unit in enumerate(units):
        message = unit.messages[0]
        role = str(message.get("role") or "")
        if role == "assistant":
            for call_id, name, arguments in tool_call_parts(message):
                if not call_id:
                    continue
                call = _classify_call(unit_index, name, arguments)
                calls.append(call)
                pending[call_id] = call
        elif role == "tool":
            result_id = tool_result_id(message)
            call = pending.pop(result_id, None) if result_id else None
            if call is None:
                orphan_tool_results += 1
            else:
                call.paired = True
                tool_pairs += 1
                if call.category == "command":
                    parsed = _parse_result_dict(message.get("content"))
                    failed = _failed_from_result_dict(parsed)
                    call.status = (
                        "unknown"
                        if failed is None
                        else "failed"
                        if failed
                        else "succeeded"
                    )
                    call.result_preview = _tool_result_preview(
                        message.get("content"), parsed
                    )
    counts = {
        "tool_fed": tool_pairs,
        "tool_pairs": tool_pairs,
        "orphan_tool_results": orphan_tool_results,
        "tool_calls_without_result": len(pending),
    }
    return calls, counts


def _render_command_lines(calls: Sequence[_DistilledCall]) -> list[str]:
    """Upstream ``_render_command_lines`` format, verbatim."""

    lines = []
    for call in calls:
        line = f"- [{call.status}/{call.command_kind}] {call.command}"
        if call.result_preview:
            bounded_result = _plugin_bounded(
                call.result_preview, MAX_EVIDENCE_RESULT_CHARS
            ).replace(chr(10), " ")
            line += f" — {bounded_result}"
        lines.append(line)
    return lines


def _evidence_for_calls(
    calls: Sequence[_DistilledCall],
) -> tuple[str, int, int]:
    """Upstream ``build_semantic_evidence`` logic over distilled calls.

    Returns (evidence_block, evidence_paths, evidence_failed_commands).
    Modified paths: first 20 unique (order of appearance), each bounded
    500. Commands render ONLY when at least one distilled command in
    the segment failed, and then ALL of the segment's commands render.
    The whole block is bounded 8000.
    """

    modified_paths: list[str] = []
    seen: set[str] = set()
    for call in calls:
        if call.category != "modified" or not call.path or call.path in seen:
            continue
        seen.add(call.path)
        modified_paths.append(call.path)
        if len(modified_paths) >= MAX_EVIDENCE_PATHS:
            break
    commands = [call for call in calls if call.category == "command" and call.command]
    if not any(call.status == "failed" for call in commands):
        commands = []
    if not modified_paths and not commands:
        return "", 0, 0
    lines = ["Additional repository details from this session"]
    evidence_paths = 0
    if modified_paths:
        bounded_paths = [
            _plugin_bounded(path, MAX_EVIDENCE_PATH_CHARS) for path in modified_paths
        ]
        evidence_paths = len(bounded_paths)
        lines.extend(["", "Changed paths:", *[f"- {path}" for path in bounded_paths]])
    evidence_failed = 0
    if commands:
        lines.extend(
            ["", "Commands run in this session:", *_render_command_lines(commands)]
        )
        evidence_failed = sum(1 for call in commands if call.status == "failed")
    return (
        _plugin_bounded("\n".join(lines), MAX_EVIDENCE_CHARS),
        evidence_paths,
        evidence_failed,
    )


def _append_evidence(
    turns: list[dict[str, str]], evidence: str
) -> list[dict[str, str]]:
    """Upstream ``build_extraction_messages``: evidence goes into the
    LAST assistant turn's content, or becomes a standalone assistant
    turn when the segment has no assistant turn."""

    if not evidence:
        return turns
    out = [dict(turn) for turn in turns]
    for turn in reversed(out):
        if turn["role"] == "assistant":
            turn["content"] = f"{turn['content']}\n\n{evidence}"
            return out
    out.append({"role": "assistant", "content": evidence})
    return out


def _dialogue_turns(message: Mapping[str, Any]) -> list[dict[str, str]]:
    """Dialogue-only render of one source message (no tool turns)."""

    role = str(message.get("role") or "")
    if role == "user":
        content = str(message.get("content") or "")
        if content.strip():
            return [{"role": "user", "content": content}]
    elif role == "assistant":
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return [{"role": "assistant", "content": content}]
    return []


def render_round(
    round_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Render one round: dialogue turns plus its semantic evidence.

    ``system`` messages are skipped, ``user`` turns are kept verbatim
    and ``assistant`` texts render in source order -- tool calls and
    results produce NO turns. The distilled tool evidence of the round
    is appended to the last assistant turn (or stands alone as an
    assistant turn when the round has no assistant text). Only
    ``user``/``assistant`` turns with string content are produced --
    exactly the contract mem0ai 2.2.1 ``add()`` extraction reads.
    """

    units = [_Unit((dict(message),)) for message in round_messages]
    calls, _counts = _distill_tool_calls(units)
    turns: list[dict[str, str]] = []
    for unit in units:
        turns.extend(_dialogue_turns(unit.messages[0]))
    evidence, _paths, _failed = _evidence_for_calls(calls)
    return _append_evidence(turns, evidence)


def tool_evidence_counts(
    messages: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Distiller counters for one scope treated as a single segment.

    ``tool_pairs`` counts matched call+result pairs processed by the
    distiller and ``tool_fed`` mirrors it (redefined, see
    ``_distill_tool_calls``); ``orphan_tool_results`` counts results
    with no pending call; ``tool_calls_without_result`` counts calls
    still pending at scope end; ``evidence_paths`` /
    ``evidence_failed_commands`` count what the semantic-evidence
    builder would render for the scope as one segment. Production
    per-record accounting uses the segmentation-aligned counters from
    ``_segment_messages_with_counts`` instead.
    """

    units = [_Unit((dict(message),)) for message in messages]
    calls, counts = _distill_tool_calls(units)
    _evidence, evidence_paths, evidence_failed = _evidence_for_calls(calls)
    counts["evidence_paths"] = evidence_paths
    counts["evidence_failed_commands"] = evidence_failed
    return counts


def split_rounds(
    messages: Sequence[Mapping[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group messages into rounds; a new round starts at each user message."""

    rounds: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages:
        if str(message.get("role") or "") == "user" and current:
            rounds.append(current)
            current = []
        current.append(dict(message))
    if current:
        rounds.append(current)
    return rounds


@dataclass(frozen=True)
class _Unit:
    """One indelible ingest unit: exactly one source message.

    A unit renders to a ``user`` turn, an ``assistant`` text turn, or to
    nothing (``system``, ``tool``, or an assistant message without text
    -- its tool calls still distill evidence into the segment that
    contains the unit). Keeping every source message as its own unit
    preserves the aggregate message-cap accounting in
    ``segment_messages``: each unit still counts its one source message
    toward ``max_messages_per_add`` when a cap is active, exactly as the
    grouped units did in total. Tool pairing state lives in the
    whole-record distiller pass (see ``_distill_tool_calls``), so a pair
    straddling a cap cut is still distilled correctly and attributed to
    the segment containing its call unit.
    """

    messages: tuple[dict[str, Any], ...]


def _round_units(round_messages: Sequence[Mapping[str, Any]]) -> list[_Unit]:
    """Split a round into single-message units, in order."""

    return [_Unit((dict(message),)) for message in round_messages]


def segment_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    rounds_per_add: int,
    max_messages_per_add: int | None,
    max_rendered_tokens_per_add: int | None,
) -> tuple[list[list[dict[str, str]]], int, int]:
    """Render + segment a prefix. Returns (segments, rounds, messages_count).

    Cuts happen only between units (never inside one rendered turn; a
    unit is a single source message, see ``_Unit``); the first unit of a
    group always starts a segment. Units that render to no dialogue are
    skipped when no message cap is active, and still count their one
    source message toward the cap when one is. Each segment's semantic
    evidence (distilled from the calls whose unit falls in the segment)
    is appended to its last assistant turn before the segment is
    returned; a segment with no dialogue but with evidence still forms
    a segment holding the standalone evidence turn. The rendered-token
    cap is applied to dialogue turns; evidence is bounded separately
    (8000 chars) at build time.
    """

    segments, rounds, count, _counts = _segment_messages_with_counts(
        messages,
        rounds_per_add=rounds_per_add,
        max_messages_per_add=max_messages_per_add,
        max_rendered_tokens_per_add=max_rendered_tokens_per_add,
    )
    return segments, rounds, count


def _segment_messages_with_counts(
    messages: Sequence[Mapping[str, Any]],
    *,
    rounds_per_add: int,
    max_messages_per_add: int | None,
    max_rendered_tokens_per_add: int | None,
) -> tuple[list[list[dict[str, str]]], int, int, dict[str, int]]:
    """``segment_messages`` plus segmentation-aligned distiller counters."""

    rounds = split_rounds(messages)
    groups_units: list[list[_Unit]] = []
    for start in range(0, len(rounds), rounds_per_add):
        group_units: list[_Unit] = []
        for rnd in rounds[start : start + rounds_per_add]:
            group_units.extend(_round_units(rnd))
        groups_units.append(group_units)
    flat_units = [unit for group in groups_units for unit in group]
    calls, base_counts = _distill_tool_calls(flat_units)
    call_units = [call.unit_index for call in calls]

    segments: list[list[dict[str, str]]] = []
    evidence_paths = 0
    evidence_failed_commands = 0
    current: list[dict[str, str]] = []
    current_texts: list[str] = []
    current_messages = 0
    seg_start: int | None = None
    seg_end = -1

    def flush() -> None:
        nonlocal current, current_texts, current_messages
        nonlocal seg_start, seg_end, evidence_paths, evidence_failed_commands
        if seg_start is None:
            current = []
            current_texts = []
            current_messages = 0
            seg_end = -1
            return
        lo = bisect_left(call_units, seg_start)
        hi = bisect_right(call_units, seg_end)
        evidence, n_paths, n_failed = _evidence_for_calls(calls[lo:hi])
        turns = _append_evidence(current, evidence)
        if turns:
            segments.append(turns)
            evidence_paths += n_paths
            evidence_failed_commands += n_failed
        current = []
        current_texts = []
        current_messages = 0
        seg_start = None
        seg_end = -1

    unit_index = -1
    for group_units in groups_units:
        for unit in group_units:
            unit_index += 1
            if seg_start is None:
                seg_start = unit_index
            unit_turns = _dialogue_turns(unit.messages[0])
            unit_messages = len(unit.messages)
            if not unit_turns and max_messages_per_add is None:
                # No dialogue and no message cap: the unit still belongs
                # to the current segment range (its distilled calls' unit
                # attribution), but counts toward no cap.
                seg_end = unit_index
                continue
            candidate_texts = current_texts + [t["content"] for t in unit_turns]
            candidate_tokens = (
                token_count("\n".join(candidate_texts))
                if max_rendered_tokens_per_add is not None
                else 0
            )
            over_tokens = (
                max_rendered_tokens_per_add is not None
                and current
                and candidate_tokens > max_rendered_tokens_per_add
            )
            over_messages = (
                max_messages_per_add is not None
                and current
                and current_messages + unit_messages > max_messages_per_add
            )
            if over_tokens or over_messages:
                flush()
                seg_start = unit_index
            current.extend(unit_turns)
            current_texts.extend(t["content"] for t in unit_turns)
            current_messages += unit_messages
            seg_end = unit_index
        flush()
    counts = dict(base_counts)
    counts["evidence_paths"] = evidence_paths
    counts["evidence_failed_commands"] = evidence_failed_commands
    return segments, len(rounds), len(messages), counts


def _estimated_turn_tokens(turns: Sequence[Mapping[str, str]]) -> int:
    """Heuristic token estimate of a rendered add (evidence included)."""

    return token_count("\n".join(str(turn["content"]) for turn in turns))


def _cut_turn_text(turn: Mapping[str, str], cap: int) -> list[dict[str, str]]:
    """Cut one oversized turn into consecutive same-role turns, each
    within ``cap`` estimated tokens (largest fitting prefix, repeated)."""

    pieces: list[dict[str, str]] = []
    rest = str(turn["content"])
    while token_count(rest) > cap:
        # token_count is monotone in the prefix length (appending text
        # never merges existing \w+ runs), so binary-search the cut.
        lo, hi, best = 1, len(rest), 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if token_count(rest[:mid]) <= cap:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append({"role": str(turn["role"]), "content": rest[:best]})
        rest = rest[best:]
    if rest:
        pieces.append({"role": str(turn["role"]), "content": rest})
    return pieces


def _cut_turns_to_cap(
    turns: Sequence[Mapping[str, str]], cap: int
) -> list[list[dict[str, str]]]:
    """Greedily cut dialogue turns into consecutive chunks, each within
    ``cap`` estimated tokens; an oversized single turn is cut by text."""

    expanded: list[dict[str, str]] = []
    for turn in turns:
        plain = {"role": str(turn["role"]), "content": str(turn["content"])}
        if token_count(plain["content"]) <= cap:
            expanded.append(plain)
        else:
            expanded.extend(_cut_turn_text(plain, cap))
    chunks: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    for turn in expanded:
        candidate = current + [turn]
        if current and _estimated_turn_tokens(candidate) > cap:
            chunks.append(current)
            current = [turn]
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _ensure_plugin_cap(
    segments: Sequence[Sequence[Mapping[str, str]]],
) -> list[list[dict[str, str]]]:
    """Final guarantee: every add within the estimated token cap."""

    cap = MEM0_PLUGIN_MAX_EXTRACTION_INPUT_TOKENS
    out: list[list[dict[str, str]]] = []
    for segment in segments:
        if _estimated_turn_tokens(segment) <= cap:
            out.append([dict(turn) for turn in segment])
        else:
            out.extend(_cut_turns_to_cap(segment, cap))
    return out


def _render_plugin_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[list[dict[str, str]]], dict[str, int]]:
    """Render one (sub-)block with block-level evidence, no token cap."""

    source = [dict(m) for record in records for m in record["source"]]
    segments, _rounds, _count, counts = _segment_messages_with_counts(
        source,
        rounds_per_add=max(1, len(split_rounds(source))),
        max_messages_per_add=None,
        max_rendered_tokens_per_add=None,
    )
    return segments, counts


_PLUGIN_COUNT_KEYS = (
    "tool_fed",
    "tool_pairs",
    "orphan_tool_results",
    "tool_calls_without_result",
    "evidence_paths",
    "evidence_failed_commands",
)


def _plugin_single_record_segments(
    source: Sequence[Mapping[str, Any]],
) -> tuple[list[list[dict[str, str]]], dict[str, int]]:
    """One oversized planner record: split by messages into consecutive
    adds, the record's evidence carried whole on the last add only."""

    units = [_Unit((dict(message),)) for message in source]
    calls, counts = _distill_tool_calls(units)
    evidence, n_paths, n_failed = _evidence_for_calls(calls)
    counts = dict(counts)
    counts["evidence_paths"] = n_paths
    counts["evidence_failed_commands"] = n_failed
    turns = [turn for message in source for turn in _dialogue_turns(message)]
    chunks = (
        _cut_turns_to_cap(turns, MEM0_PLUGIN_MAX_EXTRACTION_INPUT_TOKENS)
        if turns
        else []
    )
    if evidence:
        if chunks:
            chunks[-1] = _append_evidence(chunks[-1], evidence)
        else:
            chunks = [_append_evidence([], evidence)]
    return _ensure_plugin_cap(chunks), counts


def _plugin_block_sub_segments(
    block: Sequence[Mapping[str, Any]],
) -> tuple[list[list[dict[str, str]]], dict[str, int]]:
    """Render one checkpoint block into adds within the estimated cap.

    The block is first rendered whole (block-level evidence included
    in the estimate). If it exceeds the cap it is split greedily at
    planner-record boundaries; a single record that still exceeds the
    cap is split by messages (see ``_plugin_single_record_segments``).
    """

    cap = MEM0_PLUGIN_MAX_EXTRACTION_INPUT_TOKENS
    parts: list[list[Mapping[str, Any]]] = []
    current: list[Mapping[str, Any]] = []
    for record in block:
        candidate = current + [record]
        segments, _counts = _render_plugin_records(candidate)
        over = any(_estimated_turn_tokens(segment) > cap for segment in segments)
        if current and over:
            parts.append(current)
            current = [record]
        else:
            current = candidate
    if current:
        parts.append(current)
    segments_all: list[list[dict[str, str]]] = []
    counts_total = {key: 0 for key in _PLUGIN_COUNT_KEYS}
    for part in parts:
        segments, counts = _render_plugin_records(part)
        if len(part) == 1 and any(
            _estimated_turn_tokens(segment) > cap for segment in segments
        ):
            segments, counts = _plugin_single_record_segments(part[0]["source"])
        segments_all.extend(segments)
        for key in _PLUGIN_COUNT_KEYS:
            counts_total[key] += int(counts.get(key) or 0)
    return _ensure_plugin_cap(segments_all), counts_total


# ---------------------------------------------------------------------------
# Config validation / resolution (plan §4 + user override)
# ---------------------------------------------------------------------------


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise SessionActionError(f"mem0 config: unknown keys in {label}: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise SessionActionError(f"mem0 config: '{key}' must be an object")
    return value


def _no_placeholder(value: Any, label: str) -> None:
    if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
        raise SessionActionError(
            f"mem0 config: {label} still holds a placeholder: {value!r}"
        )


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SessionActionError(f"mem0 config: {label} must be a positive integer")
    return value


def _optional_positive_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, label)


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SessionActionError(f"mem0 config: {label} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ResolvedMem0Config:
    llm_model: str
    llm_base_url: str
    llm_temperature: float
    llm_max_tokens: int | None
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    embedder_base_url: str
    embedder_model: str
    embedder_dimensions: int | None
    embedder_api_key_env: str | None
    embedder_api_key_token_file: str | None
    reranker_mode: str
    reranker_base_url: str | None
    reranker_model: str | None
    collection_name: str
    rounds_per_add: int
    max_messages_per_add: int | None
    max_rendered_benchmark_tokens_per_add: int | None
    max_add_calls_per_family: int
    max_add_calls_per_run: int
    timeout_s: float
    add_max_retries: int
    search_max_retries: int
    plugin_profile: str = "none"

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values; per-family
        store paths replaced by templates (plan §4)."""

        return {
            "llm": {
                "provider": "openai",
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "temperature": self.llm_temperature,
                "max_tokens": self.llm_max_tokens,
                "api_key": None,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "embedder": {
                "provider": "openai",
                "base_url": self.embedder_base_url,
                "model": self.embedder_model,
                "dimensions": self.embedder_dimensions,
                "api_key": None,
                "api_key_env": self.embedder_api_key_env,
                "api_key_token_file": self.embedder_api_key_token_file,
            },
            "reranker": {
                "mode": self.reranker_mode,
                "base_url": self.reranker_base_url,
                "model": self.reranker_model,
            },
            "vector_store": {
                "provider": "qdrant",
                "collection_name": self.collection_name,
                "path": "<work>/<family>/qdrant",
                "embedding_model_dims": self.embedder_dimensions,
            },
            "history_db_path": "<work>/<family>/history.db",
            "ingest": {
                "rounds_per_add": self.rounds_per_add,
                "max_messages_per_add": self.max_messages_per_add,
                "max_rendered_benchmark_tokens_per_add": (
                    self.max_rendered_benchmark_tokens_per_add
                ),
            },
            "limits": {
                "max_add_calls_per_family": self.max_add_calls_per_family,
                "max_add_calls_per_run": self.max_add_calls_per_run,
                "timeout_s": self.timeout_s,
                "add_max_retries": self.add_max_retries,
                "search_max_retries": self.search_max_retries,
            },
            "plugin_profile": self.plugin_profile,
        }


def validate_mem0_config(
    raw: Mapping[str, Any], *, run_base_url: str | None
) -> ResolvedMem0Config:
    """Validate the mem0 template strictly; resolve llm.base_url inheritance."""

    if not isinstance(raw, Mapping):
        raise SessionActionError("mem0 config: expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise SessionActionError(f"mem0 config: {exc}") from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise SessionActionError("mem0 config: schema_version must be 1")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    if llm.get("provider") != "openai":
        raise SessionActionError("mem0 config: llm.provider must be 'openai' (phase 1)")
    llm_model = llm.get("model")
    if not isinstance(llm_model, str) or not llm_model.strip():
        raise SessionActionError("mem0 config: llm.model must be a non-empty string")
    _no_placeholder(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise SessionActionError(
                "mem0 config: llm.base_url is null and no run base_url to inherit"
            )
        llm_base_url = run_base_url
    if not isinstance(llm_base_url, str) or not llm_base_url.strip():
        raise SessionActionError("mem0 config: llm.base_url must be a non-empty string")
    _no_placeholder(llm_base_url, "llm.base_url")
    if "temperature" not in llm:
        raise SessionActionError("mem0 config: llm.temperature is required")
    temperature = llm["temperature"]
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not 0.0 <= float(temperature) <= 0.2
    ):
        raise SessionActionError(
            "mem0 config: llm.temperature must be a number in [0.0, 0.2]"
        )
    # Optional extraction ceiling. mem0ai 2.2.1: ``llm.config.max_tokens``
    # lands on ``OpenAIConfig.max_tokens`` (configs/llms/openai.py:18,
    # default 2000) and is forwarded as ``max_tokens`` /
    # ``max_completion_tokens`` to chat completions (llms/base.py:162-165).
    # Absent/null keeps the library default (2000). The shipped config
    # pins that same 2000 explicitly: the arm runs at mem0's own default.
    # A reply cut at the cap is mem0's own behaviour (its JSON parse
    # fails and that add extracts nothing, mem0/memory/main.py); it is
    # counted in ``extraction_length_truncated``, never compensated.
    llm_max_tokens: int | None = None
    if llm.get("max_tokens") is not None:
        llm_max_tokens = _positive_int(llm.get("max_tokens"), "llm.max_tokens")
        if llm_max_tokens > 1_000_000:
            raise SessionActionError("mem0 config: llm.max_tokens must be <= 1000000")

    embedder = _section(raw, "embedder")
    _check_keys(embedder, _EMBEDDER_KEYS, "embedder")
    if embedder.get("provider") != "openai":
        raise SessionActionError(
            "mem0 config: embedder.provider must be 'openai' (phase 1)"
        )
    emb_base = embedder.get("base_url")
    emb_model = embedder.get("model")
    for value, label in (
        (emb_base, "embedder.base_url"),
        (emb_model, "embedder.model"),
    ):
        if not isinstance(value, str) or not value.strip():
            raise SessionActionError(f"mem0 config: {label} must be a non-empty string")
        _no_placeholder(value, label)
    dimensions = embedder.get("dimensions")
    if dimensions is not None:
        dimensions = _positive_int(dimensions, "embedder.dimensions")

    reranker = _section(raw, "reranker")
    _check_keys(reranker, _RERANKER_KEYS, "reranker")
    mode = reranker.get("mode")
    if mode not in ("off", "vllm_http"):
        raise SessionActionError(
            "mem0 config: reranker.mode must be 'off' or 'vllm_http'"
        )
    rr_base = reranker.get("base_url")
    rr_model = reranker.get("model")
    if mode == "vllm_http":
        for value, label in (
            (rr_base, "reranker.base_url"),
            (rr_model, "reranker.model"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise SessionActionError(
                    f"mem0 config: {label} is required for reranker mode 'vllm_http'"
                )
            _no_placeholder(value, label)
    else:
        rr_base = rr_base if isinstance(rr_base, str) else None
        rr_model = rr_model if isinstance(rr_model, str) else None

    vector = _section(raw, "vector_store")
    _check_keys(vector, _VECTOR_KEYS, "vector_store")
    if vector.get("provider") != "qdrant":
        raise SessionActionError("mem0 config: vector_store.provider must be 'qdrant'")
    if vector.get("path") is not None:
        raise SessionActionError(
            "mem0 config: vector_store.path must be null in phase 1 "
            "(per-family stores are mandatory for isolation)"
        )
    collection = vector.get("collection_name") or "memroi_mem0_oss"
    if raw.get("history_db_path") is not None:
        raise SessionActionError(
            "mem0 config: history_db_path must be null in phase 1 "
            "(per-family stores are mandatory for isolation)"
        )

    ingest = _section(raw, "ingest")
    _check_keys(ingest, _INGEST_KEYS, "ingest")
    rounds_per_add = _positive_int(
        ingest.get("rounds_per_add", 1), "ingest.rounds_per_add"
    )
    max_messages = _optional_positive_int(
        ingest.get("max_messages_per_add"), "ingest.max_messages_per_add"
    )
    max_rendered = _optional_positive_int(
        ingest.get("max_rendered_benchmark_tokens_per_add"),
        "ingest.max_rendered_benchmark_tokens_per_add",
    )

    plugin_profile = raw.get("plugin_profile", "none")
    if plugin_profile not in _PLUGIN_PROFILES:
        raise SessionActionError(
            "mem0 config: plugin_profile must be 'codex_plugin' or 'none'"
        )
    if plugin_profile == "codex_plugin" and mode != "off":
        raise SessionActionError(
            "mem0 config: plugin_profile 'codex_plugin' searches with "
            "rerank=False, so reranker.mode must be 'off'"
        )

    limits = _section(raw, "limits")
    _check_keys(limits, _LIMITS_KEYS, "limits")
    timeout_raw = limits.get("timeout_s", 300)
    if (
        isinstance(timeout_raw, bool)
        or not isinstance(timeout_raw, (int, float))
        or float(timeout_raw) <= 0
    ):
        raise SessionActionError("mem0 config: limits.timeout_s must be > 0")

    return ResolvedMem0Config(
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_temperature=float(temperature),
        llm_max_tokens=llm_max_tokens,
        llm_api_key_env=_optional_name(llm.get("api_key_env"), "llm.api_key_env"),
        llm_api_key_token_file=_optional_name(
            llm.get("api_key_token_file"), "llm.api_key_token_file"
        ),
        embedder_base_url=emb_base,
        embedder_model=emb_model,
        embedder_dimensions=dimensions,
        embedder_api_key_env=_optional_name(
            embedder.get("api_key_env"), "embedder.api_key_env"
        ),
        embedder_api_key_token_file=_optional_name(
            embedder.get("api_key_token_file"), "embedder.api_key_token_file"
        ),
        reranker_mode=mode,
        reranker_base_url=rr_base,
        reranker_model=rr_model,
        collection_name=str(collection),
        rounds_per_add=rounds_per_add,
        max_messages_per_add=max_messages,
        max_rendered_benchmark_tokens_per_add=max_rendered,
        max_add_calls_per_family=_positive_int(
            limits.get("max_add_calls_per_family"), "limits.max_add_calls_per_family"
        ),
        max_add_calls_per_run=_positive_int(
            limits.get("max_add_calls_per_run"), "limits.max_add_calls_per_run"
        ),
        timeout_s=float(timeout_raw),
        add_max_retries=_non_negative_int(
            limits.get("add_max_retries", 0), "limits.add_max_retries"
        ),
        search_max_retries=_non_negative_int(
            limits.get("search_max_retries", 0), "limits.search_max_retries"
        ),
        plugin_profile=str(plugin_profile),
    )


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"mem0 config: {label} must be a non-empty string or null"
        )
    return value


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env name wins, else token file).

    Values are returned for in-memory use only and are never logged or
    placed into manifests/digests by this module's callers.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SessionActionError(
                f"mem0 config: {label} token file is not readable: {path}"
            ) from exc
        if value:
            return value
        raise SessionActionError(f"mem0 config: {label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise SessionActionError(
        f"mem0 config: {label} credential is not available (expected env {expected})"
    )


# ---------------------------------------------------------------------------
# Thin HTTP reranker for the local vLLM /rerank endpoint (plan §3.5)
# ---------------------------------------------------------------------------


class VllmHttpReranker:
    """Duck-typed mem0 reranker over ``POST {base_url}/rerank`` (no auth).

    Implements the public ``BaseReranker.rerank(query, documents, top_k)``
    shape via the public ``memory.reranker`` attribute seam (spike 0.5).
    mem0 swallows reranker exceptions, so this class records the failure in
    ``self.error``; the backend converts it to ``memory_error`` after search
    instead of silently degrading to vector order.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_s: float = 300.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self._opener = opener or urllib.request.urlopen
        self.error: BaseException | None = None
        self.calls = 0

    def rerank(
        self,
        query: str,
        documents: Sequence[Mapping[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        self.calls += 1
        texts = [str(doc.get("memory") or doc.get("text") or "") for doc in documents]
        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": texts,
        }
        if top_k:
            payload["top_n"] = int(top_k)
        request = urllib.request.Request(
            f"{self.base_url}/rerank",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # recorded; backend turns it into memory_error
            self.error = exc
            raise
        results = body.get("results") if isinstance(body, Mapping) else None
        if not isinstance(results, list):
            error = RuntimeError("reranker response has no results list")
            self.error = error
            raise error
        ranked: list[tuple[float, int]] = []
        for row in results:
            if not isinstance(row, Mapping):
                continue
            try:
                index = int(row["index"])
                score = float(row.get("relevance_score", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= index < len(documents):
                ranked.append((score, index))
        ranked.sort(key=lambda item: item[0], reverse=True)
        out: list[dict[str, Any]] = []
        for score, index in ranked:
            doc = dict(documents[index])
            doc["rerank_score"] = score
            out.append(doc)
        if top_k:
            out = out[: int(top_k)]
        return out


def _usage_int(usage: Any, *names: str) -> int:
    for name in names:
        value = (
            usage.get(name)
            if isinstance(usage, Mapping)
            else getattr(usage, name, None)
        )
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0
    return 0


def _extract_usage_entry(response: Any) -> dict[str, int]:
    usage = (
        response.get("usage")
        if isinstance(response, Mapping)
        else getattr(response, "usage", None)
    )
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    cached = 0
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, Mapping)
        else getattr(usage, "prompt_tokens_details", None)
    )
    if details is not None:
        cached = _usage_int(details, "cached_tokens")
    if not cached:
        cached = _usage_int(usage, "cached_tokens")
    return {
        "prompt_tokens": _usage_int(usage, "prompt_tokens"),
        "completion_tokens": _usage_int(usage, "completion_tokens"),
        "cached_tokens": cached,
    }


def _finish_reason(response: Any) -> Any:
    choices = (
        response.get("choices")
        if isinstance(response, Mapping)
        else getattr(response, "choices", None)
    )
    if not choices:
        return None
    first = choices[0]
    return (
        first.get("finish_reason")
        if isinstance(first, Mapping)
        else getattr(first, "finish_reason", None)
    )


class _ExtractionUsageSink:
    """Thread-local sink for mem0 ``response_callback`` usage entries.

    ``OpenAILLM`` invokes the callback synchronously in the same thread
    that called ``generate_response``, so entries appended during one
    gated call belong to that thread's in-flight generation. Keeping the
    pending entries in ``threading.local`` storage attributes usage per
    calling thread: concurrent segment adds on one backend can never
    drain (and settle) each other's entries. ``drain()`` returns and
    clears only the current thread's entries.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def append(self, entry: dict[str, int]) -> None:
        entries = getattr(self._local, "entries", None)
        if entries is None:
            entries = []
            self._local.entries = entries
        entries.append(entry)

    def drain(self) -> list[dict[str, int]]:
        entries = getattr(self._local, "entries", None)
        if not entries:
            return []
        drained = list(entries)
        entries.clear()
        return drained


class _GatedMem0Llm:
    """Duck-typed wrapper routing mem0 extraction through a GenerationGate.

    Wraps the stock mem0 LLM delegate (assigned to the public
    ``memory.llm`` attribute, the same seam already used for the reranker).
    Every logical generation takes one semaphore slot, reserves one guard
    call, acquires the shared quota limiter, then calls the delegate
    unchanged; the USD cost is settled from the usage entries the delegate's
    ``response_callback`` appended to ``usage_sink`` during the call.
    Delegate results and exceptions pass through untouched (no strict
    schema, no repair): a failed delegate keeps its reserved guard slot.
    """

    def __init__(
        self,
        delegate: Any,
        gate: GenerationGate,
        usage_sink: _ExtractionUsageSink | list[dict[str, int]],
        *,
        settle_hook: Callable[[int, int, int, float], None] | None = None,
    ) -> None:
        self.delegate = delegate
        self.gate = gate
        self.usage_sink = usage_sink
        self._settle_hook = settle_hook
        self.config = getattr(delegate, "config", None)

    def generate_response(
        self,
        messages: Any,
        tools: Any = None,
        tool_choice: str = "auto",
        **kwargs: Any,
    ) -> Any:
        gate = self.gate
        with gate.semaphore:
            gate.guard.reserve()
            # Thread-local sink (production path): drain any stale entries
            # for this thread up front, then settle exactly the entries the
            # delegate's response_callback appends during this call, which
            # the synchronous callback attributes to this thread. A plain
            # list sink (legacy unit-test seam) keeps the mark/slice logic.
            thread_local_sink = isinstance(self.usage_sink, _ExtractionUsageSink)
            if thread_local_sink:
                self.usage_sink.drain()
                mark = 0
            else:
                mark = len(self.usage_sink)
            try:
                if gate.limiter is not None:
                    gate.limiter.acquire(estimate_prompt_tokens(messages))
                return self.delegate.generate_response(
                    messages, tools=tools, tool_choice=tool_choice, **kwargs
                )
            finally:
                if thread_local_sink:
                    new_entries = self.usage_sink.drain()
                else:
                    new_entries = self.usage_sink[mark:]
                prompt = sum(int(e.get("prompt_tokens") or 0) for e in new_entries)
                completion = sum(
                    int(e.get("completion_tokens") or 0) for e in new_entries
                )
                cached = sum(int(e.get("cached_tokens") or 0) for e in new_entries)
                cost = gate.cost_usd(prompt, completion, cached)
                gate.guard.record_cost(cost)
                if self._settle_hook is not None:
                    self._settle_hook(prompt, completion, cached, cost)


class _WriteLockedStoreProxy:
    """Duck-typed vector-store wrapper serializing only write methods.

    Concurrent ``Memory.add`` calls on one instance keep their expensive
    LLM extraction parallel, but concurrent inserts into mem0's local
    (embedded) Qdrant store flakily lose writes (review spike: 2/5 runs
    with a VectorStoreError / SQLITE_MISUSE on insert). The cheap write
    phase is therefore serialized behind one lock: ``insert``/``update``/
    ``delete``/``delete_col``/``reset``/``create_col`` (the write surface
    of mem0 2.2.1's ``VectorStoreBase``/Qdrant store, called as Phase 6
    insert and Phase 7 entity insert/update during add) run under the
    lock, while reads (``search``/``search_batch``/``keyword_search``/
    ``get``/``list``/``list_cols``/``col_info``) and plain attributes
    (``client``, ``config``, ``collection_name``...) delegate unlocked.
    Both stores of one Memory share ONE lock instance (see
    ``_install_store_write_locks``): the entity store is a second store
    instance over the same underlying client, so locking only the main
    store would still allow entity writes to race main inserts.
    """

    def __init__(self, delegate: Any, lock: threading.Lock | None = None) -> None:
        object.__setattr__(self, "_delegate", delegate)
        object.__setattr__(
            self, "_lock", lock if lock is not None else threading.Lock()
        )

    # -- serialized writes ---------------------------------------------------
    def insert(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._delegate.insert(*args, **kwargs)

    def update(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._delegate.update(*args, **kwargs)

    def delete(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._delegate.delete(*args, **kwargs)

    def delete_col(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._delegate.delete_col(*args, **kwargs)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._delegate.reset(*args, **kwargs)

    def create_col(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._delegate.create_col(*args, **kwargs)

    # -- everything else (reads/attributes) delegates unlocked ---------------
    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_delegate"), name)


def _install_store_write_locks(memory: Any) -> None:
    """Wrap a Memory's vector/entity stores in _WriteLockedStoreProxy.

    Applied only on the gated path (parallel segment adds on one Memory
    instance). mem0 2.2.1 facts this relies on (spike-verified against the
    installed sources): ``memory.vector_store`` is a public writable
    attribute; ``memory.entity_store`` is a read-only property (lazy init,
    no setter) backed by ``_entity_store``, and the entity store shares
    the main store's underlying client -- so the entity proxy is assigned
    to ``_entity_store`` and both proxies share one lock. Objects without
    these attributes (offline test fakes) are left untouched.
    """

    store = getattr(memory, "vector_store", None)
    if store is None or isinstance(store, _WriteLockedStoreProxy):
        return
    lock = threading.Lock()
    memory.vector_store = _WriteLockedStoreProxy(store, lock)
    try:
        entity_store = getattr(memory, "entity_store", None)
    except Exception:
        entity_store = None
    if entity_store is None or isinstance(entity_store, _WriteLockedStoreProxy):
        return
    entity_proxy = _WriteLockedStoreProxy(entity_store, lock)
    if isinstance(getattr(type(memory), "entity_store", None), property) or hasattr(
        memory, "_entity_store"
    ):
        memory._entity_store = entity_proxy
    else:
        memory.entity_store = entity_proxy


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def _is_transient(exc: BaseException) -> bool:
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and value in _TRANSIENT_CODES:
            return True
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if isinstance(headers, Mapping):
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                return None
    value = getattr(exc, "retry_after", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.0, float(value))
    return None


def _production_factory(
    mem0_config: dict[str, Any],
    config: ResolvedMem0Config,
    *,
    reranker: VllmHttpReranker | None,
    gate: GenerationGate | None = None,
    usage_sink: _ExtractionUsageSink | list[dict[str, int]] | None = None,
    settle_hook: Callable[[int, int, int, float], None] | None = None,
) -> Any:
    """Build a real mem0 ``Memory``. Lazy import; telemetry off before import."""

    os.environ.setdefault("MEM0_TELEMETRY", "false")
    try:
        version = importlib.metadata.version("mem0ai")
    except importlib.metadata.PackageNotFoundError as exc:
        raise SessionActionError(
            "mem0_oss arm requires the mem0 extra: pip install '.[mem0]' "
            f"(mem0ai=={MEM0AI_PIN})"
        ) from exc
    if version != MEM0AI_PIN:
        raise SessionActionError(
            f"mem0_oss arm requires mem0ai=={MEM0AI_PIN}, found {version}: "
            "pip install '.[mem0]'"
        )
    # mem0's openai LLM provider silently reroutes to OpenRouter whenever
    # OPENROUTER_API_KEY is present in the environment; the extraction
    # endpoint is pinned by config, so keep that key out of construction.
    saved = os.environ.pop("OPENROUTER_API_KEY", None)
    try:
        from mem0 import Memory

        memory = Memory.from_config(mem0_config)
    finally:
        if saved is not None:
            os.environ["OPENROUTER_API_KEY"] = saved
    if reranker is not None:
        memory.reranker = reranker
    if gate is not None:
        memory.llm = _GatedMem0Llm(
            memory.llm,
            gate,
            usage_sink if usage_sink is not None else _ExtractionUsageSink(),
            settle_hook=settle_hook,
        )
        # Parallel segment adds on this one Memory race the local store's
        # write phase; serialize writes (reads/extraction stay parallel).
        _install_store_write_locks(memory)
    return memory


@dataclass
class _Counters:
    add_calls: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    # Extraction replies with finish_reason == "length" (cut at max_tokens).
    extraction_length_truncated: int = 0
    search_calls: int = 0
    retried_search_calls: int = 0
    retried_add_calls: int = 0
    rendered_benchmark_tokens: int = 0
    segments: int = 0
    rounds: int = 0
    messages: int = 0
    # tool_fed mirrors tool_pairs since the plugin-distillation render:
    # matched tool pairs processed by the distiller (no raw tool turns
    # are fed any more); kept for runner-schema compatibility.
    tool_fed: int = 0
    tool_pairs: int = 0
    evidence_paths: int = 0
    evidence_failed_commands: int = 0
    orphan_tool_results: int = 0
    tool_calls_without_result: int = 0
    planner_segments_submitted: int = 0
    empty_segments: int = 0
    add_duration_ms_max: float = 0.0
    add_duration_ms_last: float = 0.0
    search_duration_ms_max: float = 0.0
    search_duration_ms_last: float = 0.0
    cap_exceeded: bool = False


class Mem0OssBackend:
    """Per-family continuous mem0 backend: one local store per scenario.

    One instance lives for the whole family (scenario): stage segments
    are submitted exactly once via ``ingest_rounds`` in checkpoint order
    and probes only read (``recall`` never writes). ``prepare()``/``reset()``
    run once at family start; later stages never re-seed the store.

    Retention invariant (benchmark evidence): ``close()`` retention is
    governed solely by the global ``KEEP_STORE_DEFAULT`` constant
    (``harness/run_retention.py``) — ``"always"`` preserves the full
    family store after every run, on success and on error alike. There
    is no per-instance policy knob; the shipped path never deletes
    traces.
    """

    name = "mem0_oss"

    def __init__(
        self,
        resolved_config: ResolvedMem0Config,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int | None,
        top_k: int,
        memory_factory: Callable[[dict[str, Any]], Any] | None = None,
        run_token: str | None = None,
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        generation_gate: GenerationGate | None = None,
    ) -> None:
        if (budget_tokens is not None and budget_tokens <= 0) or top_k <= 0:
            raise SessionActionError("mem0_oss backend budgets must be positive")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir)
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.top_k = int(top_k)
        self._factory = memory_factory
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter = run_counter if run_counter is not None else {"add_calls": 0}
        # Guards run_counter reservations when several probe backends of one
        # arm run in parallel worker threads (shared dict + shared lock).
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self._sleep = sleep_fn or time.sleep
        self.generation_gate = generation_gate
        # Per-backend usage sink fed by the mem0 response_callback. With a
        # generation gate, adds may run on a worker thread of the family
        # pool, so the sink is thread-local: the synchronous
        # callback attributes each entry to the thread running that
        # generation (see _ExtractionUsageSink). Ungated ingest never
        # registers the callback, so this stays inert there.
        self._extraction_usage = _ExtractionUsageSink()
        self._stats = _Counters()
        # Planner round_ids already submitted by this family instance
        # (including empty-render records). A repeat submission is a
        # runner bug: mem0 has no server-side dedupe by round_id, so
        # ``ingest_rounds`` rejects duplicates before any add.
        self._submitted_round_ids: set[str] = set()
        # Guards every _Counters field mutated from segment threads in the
        # gated parallel path (add/extraction counters, durations, caps,
        # rendered tokens, retries) plus _error. Search-side counters are
        # only touched by the owning worker thread after ingest joins, so
        # they need no lock. Lock ordering: _stats_lock may be taken while
        # holding _run_lock, never the reverse (no path acquires _run_lock
        # while holding _stats_lock).
        self._stats_lock = threading.Lock()
        # In-flight per-family add claims (gated parallel path only): a
        # segment claims a family slot before its first attempt so parallel
        # segment threads cannot overshoot max_add_calls_per_family while
        # add_calls (successful calls) has not moved yet. Success converts
        # the claim into an add_call atomically under _stats_lock; final
        # failure releases it. Stays 0 on the sequential path.
        self._add_claims = 0
        self._memory: Any = None
        self._prepared = False
        self._error: BaseException | None = None
        self._reranker: VllmHttpReranker | None = None

    # -- construction ------------------------------------------------------

    @classmethod
    def from_config(
        cls, resolved_config: ResolvedMem0Config, **kw: Any
    ) -> "Mem0OssBackend":
        return cls(resolved_config, **kw)

    @property
    def _store_dir(self) -> Path:
        return self.workdir / f"{self.scenario_id}-{self.run_token}"

    def _scope(self) -> dict[str, str]:
        return {
            "user_id": f"memroi:{self.scenario_id}",
            "agent_id": "mem0_oss",
            "run_id": f"mem0_oss:{self.scenario_id}:{self.run_token}",
        }

    def reset(self) -> None:
        """Create (or clean) this family's private store directory."""

        store = self._store_dir
        if store.exists():
            self._assert_inside_workdir(store)
            shutil.rmtree(store)
        store.mkdir(parents=True, exist_ok=True)
        (store / "qdrant").mkdir(parents=True, exist_ok=True)

    def _assert_inside_workdir(self, path: Path) -> None:
        resolved = path.resolve()
        root = self.workdir.resolve()
        if resolved != root and not resolved.is_relative_to(root):
            raise SessionActionError(f"mem0 store path escapes the workdir: {path}")

    def _extraction_response_callback(
        self, _llm: Any, response: Any, _params: Any
    ) -> None:
        """mem0 ``response_callback`` seam: record usage for gate settling.

        Registered in the llm config only when a generation gate is present;
        never part of the redacted digest.
        """

        self._extraction_usage.append(_extract_usage_entry(response))
        if _finish_reason(response) == "length":
            with self._stats_lock:
                self._stats.extraction_length_truncated += 1

    def _record_extraction_settle(
        self, prompt: int, completion: int, cached: int, cost: float
    ) -> None:
        # Called from _GatedMem0Llm settle in whichever thread ran the
        # generation: a segment thread on the gated parallel path.
        with self._stats_lock:
            s = self._stats
            s.extraction_calls += 1
            s.extraction_prompt_tokens += int(prompt or 0)
            s.extraction_completion_tokens += int(completion or 0)
            s.extraction_cached_tokens += int(cached or 0)
            s.extraction_cost_usd += float(cost or 0.0)

    def _mem0_config_dict(self) -> dict[str, Any]:
        cfg = self.config
        store = self._store_dir
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        if cfg.embedder_api_key_env or cfg.embedder_api_key_token_file:
            emb_key: str | None = resolve_secret(
                cfg.embedder_api_key_env,
                cfg.embedder_api_key_token_file,
                "embedder",
            )
        else:
            emb_key = "local"
        llm_cfg: dict[str, Any] = {
            "model": cfg.llm_model,
            "openai_base_url": cfg.llm_base_url,
            "api_key": llm_key,
            "temperature": cfg.llm_temperature,
        }
        if cfg.llm_max_tokens is not None:
            llm_cfg["max_tokens"] = cfg.llm_max_tokens
        if self.generation_gate is not None:
            llm_cfg["response_callback"] = self._extraction_response_callback
        emb_cfg: dict[str, Any] = {
            "model": cfg.embedder_model,
            "openai_base_url": cfg.embedder_base_url,
            "api_key": emb_key,
        }
        if cfg.embedder_dimensions is not None:
            emb_cfg["embedding_dims"] = cfg.embedder_dimensions
        vector_cfg: dict[str, Any] = {
            "provider": "qdrant",
            "config": {
                "collection_name": cfg.collection_name,
                "path": str(store / "qdrant"),
            },
        }
        if cfg.embedder_dimensions is not None:
            vector_cfg["config"]["embedding_model_dims"] = cfg.embedder_dimensions
        config: dict[str, Any] = {
            "llm": {"provider": "openai", "config": llm_cfg},
            "embedder": {"provider": "openai", "config": emb_cfg},
            "vector_store": vector_cfg,
            "history_db_path": str(store / "history.db"),
            "version": "v1.1",
        }
        if cfg.plugin_profile == "codex_plugin":
            config["custom_instructions"] = MEM0_PLUGIN_CUSTOM_INSTRUCTIONS
        return config

    def _verify_dimensions(self, memory: Any) -> None:
        expected = self.config.embedder_dimensions
        if expected is None:
            return
        observed: list[tuple[str, Any]] = []
        embedder_cfg = getattr(getattr(memory, "embedder", None), "config", None)
        dims = getattr(embedder_cfg, "embedding_dims", None)
        if dims is not None:
            observed.append(("embedder", dims))
        store_cfg = getattr(getattr(memory, "vector_store", None), "config", None)
        store_dims = getattr(store_cfg, "embedding_model_dims", None)
        if store_dims is not None:
            observed.append(("vector_store", store_dims))
        for label, value in observed:
            if value != expected:
                raise SessionActionError(
                    f"mem0 config: {label} embedding dims {value} != "
                    f"configured {expected}"
                )

    def prepare(self) -> None:
        """Construct the per-family ``Memory`` (idempotent).

        Failures here are configuration errors, raised as
        ``SessionActionError`` so the runner can abort before the probe
        loop instead of emitting per-probe ``memory_error`` traces (§5.2).
        """

        if self._prepared:
            return
        self.reset()
        mem0_config = self._mem0_config_dict()
        reranker: VllmHttpReranker | None = None
        if self.config.reranker_mode == "vllm_http":
            reranker = VllmHttpReranker(
                base_url=str(self.config.reranker_base_url),
                model=str(self.config.reranker_model),
                timeout_s=self.config.timeout_s,
            )
        try:
            if self._factory is not None:
                # Test seam: the injected factory owns the memory object
                # (including any reranker it chooses to install).
                memory = self._factory(mem0_config)
                if (
                    self.generation_gate is not None
                    and getattr(memory, "llm", None) is not None
                    and not isinstance(memory.llm, _GatedMem0Llm)
                ):
                    memory.llm = _GatedMem0Llm(
                        memory.llm,
                        self.generation_gate,
                        self._extraction_usage,
                        settle_hook=self._record_extraction_settle,
                    )
                if self.generation_gate is not None:
                    # Same write-serialization as the production factory;
                    # injected fakes without store attributes are untouched.
                    _install_store_write_locks(memory)
            else:
                memory = _production_factory(
                    mem0_config,
                    self.config,
                    reranker=reranker,
                    gate=self.generation_gate,
                    usage_sink=self._extraction_usage,
                    settle_hook=self._record_extraction_settle,
                )
            self._verify_dimensions(memory)
        except SessionActionError:
            raise
        except Exception as exc:
            raise SessionActionError(
                f"mem0_oss: failed to construct Memory for family "
                f"{self.scenario_id}: {type(exc).__name__}: {exc}"
            ) from exc
        self._memory = memory
        self._reranker = reranker
        self._prepared = True

    # -- caps ---------------------------------------------------------------

    def _reserve_run_slot(self) -> None:
        # The per-run slot is consumed HERE, before the add() call, under the
        # shared lock: parallel family workers cannot overshoot the run cap.
        cfg = self.config
        with self._run_lock:
            if self._run_counter.get("add_calls", 0) >= cfg.max_add_calls_per_run:
                with self._stats_lock:
                    self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"mem0_oss: add cap per run reached "
                    f"({cfg.max_add_calls_per_run}) for family {self.scenario_id}"
                )
            self._run_counter["add_calls"] = self._run_counter.get("add_calls", 0) + 1

    def _reserve_add_slot(self) -> None:
        # Sequential (ungated) reservation, unchanged: per-family check
        # against cumulative successful calls of this instance (all
        # stages), then the shared per-run slot.
        cfg = self.config
        with self._stats_lock:
            if self._stats.add_calls >= cfg.max_add_calls_per_family:
                self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"mem0_oss: add cap per family reached "
                    f"({cfg.max_add_calls_per_family}) for family "
                    f"{self.scenario_id}"
                )
        self._reserve_run_slot()

    def _claim_add_slot(self) -> None:
        # Gated parallel reservation: successful calls plus in-flight
        # claims must stay within the per-family cap, so segment threads
        # racing ahead of the first successes cannot overshoot it.
        cfg = self.config
        with self._stats_lock:
            if self._stats.add_calls + self._add_claims >= cfg.max_add_calls_per_family:
                self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"mem0_oss: add cap per family reached "
                    f"({cfg.max_add_calls_per_family}) for family "
                    f"{self.scenario_id}"
                )
            self._add_claims += 1

    def _release_add_claim(self) -> None:
        with self._stats_lock:
            self._add_claims = max(0, self._add_claims - 1)

    def _record_add_call(
        self, duration_ms: float, *, release_claim: bool = False
    ) -> None:
        with self._stats_lock:
            self._stats.add_calls += 1
            self._stats.add_duration_ms_last = duration_ms
            self._stats.add_duration_ms_max = max(
                self._stats.add_duration_ms_max, duration_ms
            )
            if release_claim:
                # Claim converts into the successful call atomically, so
                # add_calls + claims never double-counts the slot.
                self._add_claims = max(0, self._add_claims - 1)

    def _record_add_failure(self, duration_ms: float) -> None:
        with self._stats_lock:
            self._stats.add_duration_ms_last = duration_ms
            self._stats.add_duration_ms_max = max(
                self._stats.add_duration_ms_max, duration_ms
            )

    # -- ingest -------------------------------------------------------------

    def stats_delta(self, before: dict[str, Any]) -> dict[str, Any]:
        """Stage delta = cumulative snapshot now minus ``before``.

        Additive counters are differenced; durations report the current
        snapshot (they are max/last gauges, not sums). The runner merges
        this delta into the per-probe stats row after recall, so the sum
        of per-probe rows equals the family's cumulative totals.
        """

        after = self.stats()
        delta: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in (
            "add_calls",
            "extraction_calls",
            "extraction_prompt_tokens",
            "extraction_completion_tokens",
            "extraction_cached_tokens",
            "extraction_length_truncated",
            "search_calls",
            "retried_search_calls",
            "retried_add_calls",
            "rendered_benchmark_tokens",
            "segments",
            "rounds",
            "messages",
            "tool_fed",
            "tool_pairs",
            "evidence_paths",
            "evidence_failed_commands",
            "orphan_tool_results",
            "tool_calls_without_result",
            "planner_segments_submitted",
            "empty_segments",
        ):
            delta[key] = after.get(key, 0) - before.get(key, 0)
        delta["extraction_cost_usd"] = float(
            after.get("extraction_cost_usd") or 0.0
        ) - float(before.get("extraction_cost_usd") or 0.0)
        delta["segments_submitted"] = delta["planner_segments_submitted"]
        delta["add_duration_ms_max"] = after.get("add_duration_ms_max", 0.0)
        delta["add_duration_ms_last"] = after.get("add_duration_ms_last", 0.0)
        delta["search_duration_ms_max"] = after.get("search_duration_ms_max", 0.0)
        delta["search_duration_ms_last"] = after.get("search_duration_ms_last", 0.0)
        delta["cap_exceeded"] = bool(after.get("cap_exceeded"))
        delta["error"] = after.get("error")
        delta["provider_timeout_supported"] = False
        delta["timeout_s"] = self.config.timeout_s
        delta["reranker_mode"] = self.config.reranker_mode
        return delta

    def _mark_record_submitted(self, entry: dict[str, Any]) -> None:
        with self._stats_lock:
            s = self._stats
            # One planned entry is one planner segment in the default
            # profile; a codex_plugin checkpoint block covers one
            # planner segment per record in its round_ids.
            s.planner_segments_submitted += len(
                entry.get("round_ids") or [entry["round_id"]]
            )
            s.rounds += int(entry["rounds"])
            s.messages += int(entry["messages"])
            tool_counts = entry.get("tool_counts") or {}
            s.tool_fed += int(tool_counts.get("tool_fed") or 0)
            s.tool_pairs += int(tool_counts.get("tool_pairs") or 0)
            s.evidence_paths += int(tool_counts.get("evidence_paths") or 0)
            s.evidence_failed_commands += int(
                tool_counts.get("evidence_failed_commands") or 0
            )
            s.orphan_tool_results += int(tool_counts.get("orphan_tool_results") or 0)
            s.tool_calls_without_result += int(
                tool_counts.get("tool_calls_without_result") or 0
            )
            s.segments += len(entry["sub_segments"])
            if not entry["sub_segments"]:
                s.empty_segments += 1
            for round_id in entry.get("round_ids") or [entry["round_id"]]:
                self._submitted_round_ids.add(str(round_id))

    def _plan_stage(
        self, segments: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Validate a whole stage before any add; render+segment records.

        Every ``round_id`` must be non-empty, unique within the stage and
        not already submitted by this family. A duplicate is a runner bug
        (``SessionActionError`` before the first ``memory.add``): mem0 has
        no server-side dedupe by round_id. The ledgermind ``prompt`` hint
        is ignored here — the transcript is ``messages`` verbatim and no
        synthetic user turn is ever fabricated.
        """

        cfg = self.config
        planned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for record in segments:
            if not isinstance(record, Mapping):
                raise SessionActionError(
                    f"mem0_oss ingest for family {self.scenario_id}: "
                    f"segment record must be a mapping, got "
                    f"{type(record).__name__}"
                )
            round_id = str(record.get("round_id") or "")
            if not round_id.strip():
                raise SessionActionError(
                    f"mem0_oss ingest for family {self.scenario_id}: "
                    f"segment record without a round_id"
                )
            if round_id in seen or round_id in self._submitted_round_ids:
                raise SessionActionError(
                    f"mem0_oss ingest for family {self.scenario_id}: "
                    f"duplicate planner round_id {round_id!r} "
                    f"(already submitted or repeated in this stage)"
                )
            seen.add(round_id)
            messages = record.get("messages")
            if messages is None:
                raise SessionActionError(
                    f"mem0_oss ingest for family {self.scenario_id}: "
                    f"segment {round_id} has no messages"
                )
            if cfg.plugin_profile == "codex_plugin":
                planned.append({"round_id": round_id, "source": list(messages)})
                continue
            sub_segments, rounds, count, tool_counts = _segment_messages_with_counts(
                list(messages),
                rounds_per_add=cfg.rounds_per_add,
                max_messages_per_add=cfg.max_messages_per_add,
                max_rendered_tokens_per_add=(cfg.max_rendered_benchmark_tokens_per_add),
            )
            planned.append(
                {
                    "round_id": round_id,
                    "sub_segments": sub_segments,
                    "rounds": rounds,
                    "messages": count,
                    "tool_counts": tool_counts,
                }
            )
        if cfg.plugin_profile == "codex_plugin":
            return self._plan_plugin_checkpoints(planned)
        return planned

    def _plan_plugin_checkpoints(
        self, records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Group a stage's records the way the plugin's Stop hook flushes.

        Port of ``select_checkpoint_events``: pending exchanges are flushed
        as one block once 5 exchanges, 10 messages or 40000 source chars
        are pending, never splitting an exchange. Message counting mirrors
        upstream: per record, each non-empty user text counts once and
        all assistant texts of the record together count once (upstream
        glues a round's assistant texts into one transcript message).
        What is still pending at the end of the stage is flushed at the
        probe barrier (the plugin's idle flush after 300 s, or
        SessionEnd). Each block becomes add requests within the
        estimated 24000-token budget (``extraction_message_batches``,
        evidence included): an over-budget block splits at record
        boundaries, and a single oversized record splits by messages
        with its evidence on the last add.
        """

        blocks: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        exchanges = messages = chars = 0
        for record in records:
            current.append(record)
            exchanges += 1
            user_texts = 0
            has_assistant_text = False
            for message in record["source"]:
                role = str(message.get("role") or "")
                text = as_text(message.get("content"))
                if not text.strip():
                    continue
                if role == "user":
                    user_texts += 1
                    chars += len(text)
                elif role == "assistant":
                    has_assistant_text = True
                    chars += len(text)
            messages += user_texts + (1 if has_assistant_text else 0)
            if (
                exchanges >= MEM0_PLUGIN_CHECKPOINT_EXCHANGES
                or messages >= MEM0_PLUGIN_CHECKPOINT_MESSAGES
                or chars >= MEM0_PLUGIN_CHECKPOINT_SOURCE_CHARS
            ):
                blocks.append(current)
                current = []
                exchanges = messages = chars = 0
        if current:
            blocks.append(current)
        planned: list[dict[str, Any]] = []
        for block in blocks:
            source = [dict(m) for record in block for m in record["source"]]
            sub_segments, tool_counts = _plugin_block_sub_segments(block)
            rounds = len(split_rounds(source))
            count = len(source)
            round_ids = [str(record["round_id"]) for record in block]
            planned.append(
                {
                    "round_id": (
                        round_ids[0]
                        if len(round_ids) == 1
                        else f"{round_ids[0]}..{round_ids[-1]}"
                    ),
                    "round_ids": round_ids,
                    "sub_segments": sub_segments,
                    "rounds": rounds,
                    "messages": count,
                    "tool_counts": tool_counts,
                }
            )
        return planned

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Submit one stage of planner segments exactly once; return delta.

        Terminality is by completion of the adds: ``memory.add`` is
        synchronous in mem0, so returning from this method is the stage
        barrier — a following ``recall`` sees every submitted fact.
        Both paths submit the stage's sub-segments strictly in history
        order, one ``memory.add`` at a time: mem0 reconciles each add
        against the memories already stored (ADD/UPDATE/DELETE), so the
        order of adds decides which value ends up current. Parallel adds
        let a superseded value land after its replacement and made the
        arm's result depend on thread scheduling. Parallelism stays
        across families (``workers``), never inside one family's history.
        The gated path meters through the generation gate and attempts
        every sub-segment before re-raising the earliest error; the
        ungated path stops on the first error.
        Records rendering to zero turns (no dialogue and no semantic
        evidence) count as submitted empty segments (0 adds, never
        re-submitted); a record with evidence but no dialogue still
        submits its standalone evidence turn. Counters are
        cumulative on the instance; the returned dict is this stage's
        delta against the snapshot taken at entry.
        """

        self.prepare()
        before = self.stats()
        planned = self._plan_stage(list(segments))
        scope = self._scope()
        if self.generation_gate is None:
            for entry in planned:
                for sub in entry["sub_segments"]:
                    self._add_segment(
                        sub, scope, parallel=False, round_id=entry["round_id"]
                    )
                self._mark_record_submitted(entry)
            return self.stats_delta(before)
        # Gated path: this stage's sub-segments go to ONE Memory instance
        # / one store in history order; the shared GenerationGate meters
        # extraction, and every sub-segment is attempted before the
        # earliest-index error is re-raised.
        flat: list[tuple[int, list[dict[str, str]], str]] = []
        flat_entry: list[int] = []
        for entry_index, entry in enumerate(planned):
            if not entry["sub_segments"]:
                self._mark_record_submitted(entry)
            for sub in entry["sub_segments"]:
                flat.append((entry_index, sub, str(entry["round_id"])))
                flat_entry.append(entry_index)
        if flat:
            errors: dict[int, BaseException] = {}
            succeeded: set[int] = set()
            # Strict history order (see docstring): sequential adds, the
            # gate still meters every extraction call.
            for index, (_entry_index, sub, round_id) in enumerate(flat):
                try:
                    self._add_segment(
                        sub,
                        scope,
                        parallel=True,
                        round_id=round_id,
                    )
                    succeeded.add(index)
                except Exception as exc:
                    errors[index] = exc
            # Mark records whose sub-segments all completed (in stage
            # order), including on the error path: those facts are in
            # the store and must never be submitted again.
            ok_entries = {flat_entry[i] for i in succeeded}
            complete_entries = {
                entry_index
                for entry_index in ok_entries
                if all(
                    flat_entry[i] == entry_index and i in succeeded
                    for i, _ in enumerate(flat)
                    if flat_entry[i] == entry_index
                )
            }
            for entry_index in sorted(complete_entries):
                entry = planned[entry_index]
                if str(entry["round_id"]) not in self._submitted_round_ids:
                    self._mark_record_submitted(entry)
            if errors:
                first_error = errors[min(errors)]
                cause = first_error.__cause__
                if cause is not None:
                    with self._stats_lock:
                        self._error = cause
                raise first_error
        return self.stats_delta(before)

    def _add_segment(
        self,
        segment: list[dict[str, str]],
        scope: dict[str, str],
        *,
        parallel: bool,
        round_id: str | None = None,
    ) -> None:
        cfg = self.config
        rendered_tokens = token_count("\n".join(turn["content"] for turn in segment))
        claimed = False
        try:
            if parallel:
                self._claim_add_slot()
                claimed = True
                self._reserve_run_slot()
            else:
                self._reserve_add_slot()
            with self._stats_lock:
                self._stats.rendered_benchmark_tokens += rendered_tokens
            attempts = 0
            while True:
                started = time.perf_counter()
                try:
                    self._memory.add(segment, **scope)
                except Exception as exc:
                    duration = (time.perf_counter() - started) * 1000.0
                    self._record_add_failure(duration)
                    if attempts < cfg.add_max_retries and _is_transient(exc):
                        attempts += 1
                        with self._stats_lock:
                            self._stats.retried_add_calls += 1
                        self._sleep(_retry_after(exc) or 0.5 * (2 ** (attempts - 1)))
                        if parallel:
                            self._reserve_run_slot()
                        else:
                            self._reserve_add_slot()
                        continue
                    with self._stats_lock:
                        self._error = exc
                    raise MemoryBackendError(
                        f"mem0_oss ingest failed for family "
                        f"{self.scenario_id} segment {round_id}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                duration = (time.perf_counter() - started) * 1000.0
                self._record_add_call(duration, release_claim=claimed)
                claimed = False
                break
        except BaseException:
            if claimed:
                self._release_add_claim()
            raise

    # -- recall -------------------------------------------------------------

    def _reranker_error(self) -> BaseException | None:
        reranker = getattr(self._memory, "reranker", None) if self._memory else None
        if reranker is not None and getattr(reranker, "error", None) is not None:
            return reranker.error
        if self._reranker is not None and self._reranker.error is not None:
            return self._reranker.error
        return None

    def recall(self, query: str) -> MemoryContext:
        self.prepare()
        cfg = self.config
        scope = self._scope()
        if cfg.plugin_profile == "codex_plugin":
            # hook_runner.first_prompt_memory_output: a short prompt gets
            # no search; a long one is bounded before the search.
            query = query.strip()
            if len(query) < MEM0_PLUGIN_MIN_QUERY_CHARS:
                return self._plugin_context([])
            if len(query) > MEM0_PLUGIN_MAX_QUERY_CHARS:
                cut = len(query) - MEM0_PLUGIN_MAX_QUERY_CHARS
                query = (
                    query[:MEM0_PLUGIN_MAX_QUERY_CHARS]
                    + f"\n...[truncated {cut} chars]"
                )
        attempts = 0
        while True:
            started = time.perf_counter()
            try:
                self._stats.search_calls += 1
                result = self._memory.search(
                    query,
                    top_k=self._recall_top_k(),
                    filters=scope,
                    rerank=cfg.reranker_mode == "vllm_http",
                )
            except Exception as exc:
                duration = (time.perf_counter() - started) * 1000.0
                self._stats.search_duration_ms_last = duration
                self._stats.search_duration_ms_max = max(
                    self._stats.search_duration_ms_max, duration
                )
                if attempts < cfg.search_max_retries and _is_transient(exc):
                    attempts += 1
                    self._stats.retried_search_calls += 1
                    self._sleep(_retry_after(exc) or 0.5 * (2 ** (attempts - 1)))
                    continue
                self._error = exc
                raise MemoryBackendError(
                    f"mem0_oss search failed for family {self.scenario_id}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            duration = (time.perf_counter() - started) * 1000.0
            self._stats.search_duration_ms_last = duration
            self._stats.search_duration_ms_max = max(
                self._stats.search_duration_ms_max, duration
            )
            break
        # mem0 swallows reranker exceptions; never degrade silently (§3.5).
        rerank_error = self._reranker_error()
        if rerank_error is not None:
            self._error = rerank_error
            raise MemoryBackendError(
                f"mem0_oss rerank failed for family {self.scenario_id}: "
                f"{type(rerank_error).__name__}: {rerank_error}"
            )
        rows = result.get("results") if isinstance(result, Mapping) else None
        chunks: list[str] = []
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                text = row.get("memory") or row.get("text")
                if isinstance(text, str) and text.strip():
                    chunks.append(text)
        if cfg.plugin_profile == "codex_plugin":
            return self._plugin_context(chunks)
        text, tokens, truncated, omitted, selected = pack_complete_context(
            chunks, self.budget_tokens, min_items=0
        )
        return MemoryContext(
            text=text,
            chunks=[chunks[index] for index in selected],
            tokens=tokens,
            item_count=len(selected),
            omitted_count=omitted,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "deviation": MEM0_RENDER_DEVIATION,
                "reranker_mode": cfg.reranker_mode,
                "scope_deviation": None,
                "returned_count": len(chunks),
                "selected_indices": selected,
                "omitted_count": omitted,
                "truncated": truncated,
                "provider_timeout_supported": False,
                "timeout_s": cfg.timeout_s,
            },
        )

    def _recall_top_k(self) -> int:
        if self.config.plugin_profile == "codex_plugin":
            return MEM0_PLUGIN_RECALL_TOP_K
        return self.top_k

    def _plugin_context(self, memories: list[str]) -> MemoryContext:
        """Render recalled memories exactly like the plugin's format_context.

        Heading plus numbered lines (whitespace collapsed), whole lines
        while they fit in 4000 chars; a first line that does not fit is
        cut with an ellipsis, later ones are dropped. The result is then
        held to an injection budget only when one is set (canonical runs set
        none: no benchmark injection cap).
        """

        limit = MEM0_PLUGIN_MAX_CONTEXT_CHARS
        lines = [MEM0_PLUGIN_CONTEXT_HEADING]
        entries: list[str] = []
        texts = [re.sub(r"\s+", " ", m).strip() for m in memories]
        texts = [t for t in texts if t]
        whole = 0
        for text in texts:
            number = len(lines)
            entry = f"{number}. {text}"
            if len("\n".join([*lines, entry])) <= limit:
                lines.append(entry)
                entries.append(entry)
                whole += 1
                continue
            if len(lines) == 1:
                prefix, suffix = f"{number}. ", "\u2026"
                available = limit - len(lines[0]) - 1 - len(prefix) - len(suffix)
                if available > 0:
                    entry = prefix + text[:available].rstrip() + suffix
                    lines.append(entry)
                    entries.append(entry)
            break
        omitted = len(texts) - whole
        text = "\n".join(lines) if len(lines) >= 2 else ""
        tokens = token_count(text) if text else 0
        if text and self.budget_tokens is not None and tokens > self.budget_tokens:
            text, tokens, _trunc, extra, kept = pack_complete_context(
                entries,
                self.budget_tokens,
                min_items=0,
                preamble=MEM0_PLUGIN_CONTEXT_HEADING,
                separator="\n",
            )
            omitted += extra
            entries = [entries[i] for i in kept]
        return MemoryContext(
            text=text,
            chunks=entries,
            tokens=tokens,
            item_count=len(entries),
            omitted_count=omitted,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "deviation": MEM0_RENDER_DEVIATION,
                "profile": "codex_plugin",
                "profile_deviation": MEM0_PLUGIN_PROFILE_DEVIATION,
                "reranker_mode": self.config.reranker_mode,
                "scope_deviation": None,
                "returned_count": len(memories),
                "omitted_count": omitted,
                "truncated": omitted > 0,
                "provider_timeout_supported": False,
                "timeout_s": self.config.timeout_s,
            },
        )

    # -- stats / close --------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        # Snapshot under _stats_lock so a concurrent reader never observes
        # counters mid-update from segment threads (writes are cheap and
        # never block on the gate while holding this lock).
        with self._stats_lock:
            return self._stats_dict()

    def _stats_dict(self) -> dict[str, Any]:
        s = self._stats
        return {
            "scenario_id": self.scenario_id,
            "add_calls": s.add_calls,
            "extraction_calls": s.extraction_calls,
            "extraction_prompt_tokens": s.extraction_prompt_tokens,
            "extraction_completion_tokens": s.extraction_completion_tokens,
            "extraction_cached_tokens": s.extraction_cached_tokens,
            "extraction_cost_usd": s.extraction_cost_usd,
            "extraction_length_truncated": s.extraction_length_truncated,
            "search_calls": s.search_calls,
            "retried_search_calls": s.retried_search_calls,
            "retried_add_calls": s.retried_add_calls,
            "rendered_benchmark_tokens": s.rendered_benchmark_tokens,
            "segments": s.segments,
            "rounds": s.rounds,
            "messages": s.messages,
            "tool_fed": s.tool_fed,
            "tool_pairs": s.tool_pairs,
            "evidence_paths": s.evidence_paths,
            "evidence_failed_commands": s.evidence_failed_commands,
            "orphan_tool_results": s.orphan_tool_results,
            "tool_calls_without_result": s.tool_calls_without_result,
            "planner_segments_submitted": s.planner_segments_submitted,
            "empty_segments": s.empty_segments,
            "add_duration_ms_max": round(s.add_duration_ms_max, 3),
            "add_duration_ms_last": round(s.add_duration_ms_last, 3),
            "search_duration_ms_max": round(s.search_duration_ms_max, 3),
            "search_duration_ms_last": round(s.search_duration_ms_last, 3),
            "cap_exceeded": s.cap_exceeded,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
            "provider_timeout_supported": False,
            "timeout_s": self.config.timeout_s,
            "reranker_mode": self.config.reranker_mode,
        }

    def close(self) -> None:
        if self._memory is not None:
            close = getattr(self._memory, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            self._memory = None
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._error is not None
        )
        store = self._store_dir
        if not keep and store.exists():
            try:
                self._assert_inside_workdir(store)
                shutil.rmtree(store)
            except (SessionActionError, OSError):
                pass


def mem0ai_installed_version() -> str:
    try:
        return importlib.metadata.version("mem0ai")
    except importlib.metadata.PackageNotFoundError:
        return ""
