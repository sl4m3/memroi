"""LedgerMind memory arm (``ledgermind``) via its native Codex hook binary.

The adapter emulates a Codex CLI host: it spawns the real
``ledgermind-integrations hook`` binary as a subprocess with Codex-shaped
payloads and parses ``hookSpecificOutput.additionalContext`` back into the
benchmark's ``MemoryContext`` slot. Seeding a benchmark round is
``UserPromptSubmit`` (opener) + ``Stop`` with a synthesized Claude-style
JSONL transcript: the bridge rebuilds the round from the transcript and
marks exactly one assistant text as final (the last one), preserving
intermediate assistant texts, tool calls and tool results. No direct HTTP
calls to LedgerMind are made by this adapter; delivery to the local
Local+Core server happens inside the bridge/drain.

Accounting: each submitted round reserves one ``BudgetGuard`` call.
Extraction tokens/cost are read post-hoc from the Local provider telemetry
file when present; otherwise the arm honestly reports
``rounds_counted_tokens_unmetered``. Extraction runs inside LedgerMind Core
beyond memroi's GenerationGate (see ``LEDGERMIND_RENDER_DEVIATION``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
)
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_providers import BudgetGuard

ROOT = Path(__file__).resolve().parents[1]

LEDGERMIND_RENDER_DEVIATION = (
    "codex-hook ingest: each benchmark round is emitted as UserPromptSubmit + "
    "Stop(transcript_path) with a synthesized Claude-style JSONL transcript "
    "(intermediate assistant texts preserved as non-final message events, "
    "exactly one final assistant); tool calls/results restored from source "
    "messages; rounds without any assistant text get a bridge-synthesized "
    "final close; live phase: one UserPromptSubmit (recall) + Pre/PostToolUse "
    "per executed step + Stop; extraction runs inside LedgerMind Core beyond "
    "memroi GenerationGate (rounds counted, tokens/cost from provider "
    "telemetry when available, else unmetered)"
)

LEDGERMIND_INGEST_FORMAT = (
    "codex-hook: UserPromptSubmit+Stop(transcript_path) seeding; "
    "live UserPromptSubmit recall; Pre/PostToolUse live capture"
)

_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
# Mirrors ledgermind_local.config._LANGUAGE_TAG (LocalConfig requires a
# BCP-47-ish tag; the lab LabConfig likewise requires an explicit
# semantic_language with no default).
_LANGUAGE_TAG_RE = re.compile(r"^[A-Za-z]{2,8}(?:[-_][A-Za-z0-9]{1,8})*$")

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "hook_binary",
        "local_python",
        "core_binary",
        "generation",
        "embedding",
        "reranker",
        "resolution_decision",
        "resolution_decision_api_key_env",
        "resolution_decision_api_key_token_file",
        "generation_concurrency",
        "semantic_language",
        "limits",
    }
)
_GENERATION_KEYS = frozenset(
    {
        "profile",
        "model",
        "base_url",
        "route",
        "reasoning_effort",
        "max_output_tokens",
        "api_key_env",
        "api_key_token_file",
    }
)
_EMBEDDING_KEYS = frozenset(
    {
        "endpoint",
        "model",
        "dimensions",
        "api_key_env",
        "api_key_token_file",
        "batch_size",
        "max_concurrency",
        "max_wait_seconds",
        "timeout_seconds",
        "max_retries",
    }
)
_RERANKER_KEYS = frozenset(
    {
        "endpoint",
        "model",
        "api_key_env",
        "api_key_token_file",
        "timeout_seconds",
        "soft_budget",
        "selection_policy",
    }
)
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_probe",
        "max_rounds_per_run",
        "terminal_timeout_s",
        "probe_deadline_s",
        "poll_interval_s",
        "hook_timeout_s",
        "startup_timeout_s",
        "drain_timeout_s",
    }
)

_HOOK_ENV_ALLOWLIST = ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR")


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise SessionActionError(
            f"ledgermind config: unknown keys in {label}: {unknown}"
        )


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise SessionActionError(f"ledgermind config: '{key}' must be an object")
    return value


def _no_placeholder(value: Any, label: str) -> None:
    if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
        raise SessionActionError(
            f"ledgermind config: {label} still holds a placeholder: {value!r}"
        )


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SessionActionError(
            f"ledgermind config: {label} must be a positive integer"
        )
    return value


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SessionActionError(
            f"ledgermind config: {label} must be a non-negative integer"
        )
    return value


def _positive_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) <= 0
    ):
        raise SessionActionError(f"ledgermind config: {label} must be > 0")
    return float(value)


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"ledgermind config: {label} must be a non-empty string or null"
        )
    _no_placeholder(value, label)
    return value


def _require_absolute_path(value: str, label: str) -> str:
    """Paths crossing subprocess boundaries must be absolute.

    A relative path silently resolves against whichever cwd the child
    process happens to run in (live incidents 2 and 3), so the template
    rejects them at load with the field name instead of guessing.
    """

    if not Path(value).expanduser().is_absolute():
        raise SessionActionError(
            f"ledgermind config: {label} must be an absolute path, got {value!r}"
        )
    return value


def _token_file_ref(value: Any, label: str) -> str | None:
    resolved = _optional_name(value, label)
    return _require_absolute_path(resolved, label) if resolved is not None else None


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"ledgermind config: {label} must be a non-empty string"
        )
    _no_placeholder(value, label)
    return value


@dataclass(frozen=True)
class LedgerMindLimits:
    max_rounds_per_probe: int
    max_rounds_per_run: int
    terminal_timeout_s: float
    probe_deadline_s: float
    poll_interval_s: float
    hook_timeout_s: float
    startup_timeout_s: float
    drain_timeout_s: float


@dataclass(frozen=True)
class ResolvedLedgerMindConfig:
    hook_binary: str
    local_python: str
    core_binary: str | None
    generation_profile: str
    generation_model: str
    generation_base_url: str
    generation_route: str | None
    generation_reasoning_effort: str | None
    generation_max_output_tokens: int
    generation_api_key_env: str | None
    generation_api_key_token_file: str | None
    embedding_endpoint: str
    embedding_model: str
    embedding_dimensions: int | None
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    embedding_batch_size: int
    embedding_max_concurrency: int
    embedding_max_wait_seconds: float
    embedding_timeout_seconds: float
    embedding_max_retries: int
    reranker_endpoint: str | None
    reranker_model: str | None
    reranker_api_key_env: str | None
    reranker_api_key_token_file: str | None
    reranker_timeout_seconds: float
    reranker_soft_budget: int
    reranker_selection_policy: str
    resolution_decision: str
    resolution_api_key_env: str | None
    resolution_api_key_token_file: str | None
    generation_concurrency: int
    semantic_language: str
    limits: LedgerMindLimits

    def resolved_hook_binary_path(self) -> Path:
        # Validation guarantees an absolute template path; never guess a
        # base directory for a relative one here (see _require_absolute_path).
        return Path(self.hook_binary).expanduser()

    def resolved_local_python_path(self) -> Path:
        return Path(self.local_python).expanduser()

    def resolved_core_binary_path(self) -> Path | None:
        if not self.core_binary:
            return None
        return Path(self.core_binary).expanduser()

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "hook_binary": self.hook_binary,
            "local_python": self.local_python,
            "core_binary": self.core_binary,
            "generation": {
                "profile": self.generation_profile,
                "model": self.generation_model,
                "base_url": self.generation_base_url,
                "route": self.generation_route,
                "reasoning_effort": self.generation_reasoning_effort,
                "max_output_tokens": self.generation_max_output_tokens,
                "api_key_env": self.generation_api_key_env,
                "api_key_token_file": self.generation_api_key_token_file,
            },
            "embedding": {
                "endpoint": self.embedding_endpoint,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
                "batch_size": self.embedding_batch_size,
                "max_concurrency": self.embedding_max_concurrency,
                "max_wait_seconds": self.embedding_max_wait_seconds,
                "timeout_seconds": self.embedding_timeout_seconds,
                "max_retries": self.embedding_max_retries,
            },
            "reranker": {
                "endpoint": self.reranker_endpoint,
                "model": self.reranker_model,
                "api_key_env": self.reranker_api_key_env,
                "api_key_token_file": self.reranker_api_key_token_file,
                "timeout_seconds": self.reranker_timeout_seconds,
                "soft_budget": self.reranker_soft_budget,
                "selection_policy": self.reranker_selection_policy,
            },
            "resolution_decision": self.resolution_decision,
            "resolution_decision_api_key_env": self.resolution_api_key_env,
            "resolution_decision_api_key_token_file": self.resolution_api_key_token_file,
            "generation_concurrency": self.generation_concurrency,
            "semantic_language": self.semantic_language,
            "limits": {
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "terminal_timeout_s": self.limits.terminal_timeout_s,
                "probe_deadline_s": self.limits.probe_deadline_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "startup_timeout_s": self.limits.startup_timeout_s,
                "drain_timeout_s": self.limits.drain_timeout_s,
            },
        }


def _resolve_semantic_language(
    template_value: str | None, run_language: str | None
) -> str:
    """Effective semantic language: template, else scenario, else ``en``.

    ``LocalConfig.semantic_language`` is a required BCP-47 string and the
    lab ``LabConfig`` likewise requires an explicit value — ``None`` must
    never reach the driver spec (it crashed the first live start).
    """

    for candidate in (template_value, run_language):
        if isinstance(candidate, str) and candidate.strip():
            value = candidate.strip().replace("_", "-")
            if not _LANGUAGE_TAG_RE.fullmatch(value):
                raise SessionActionError(
                    "ledgermind config: semantic_language must be a valid "
                    f"BCP-47 language tag, got {candidate!r}"
                )
            return value
    return "en"


def validate_ledgermind_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
    run_route: str | None = None,
    run_reasoning_effort: str | None = None,
    run_language: str | None = None,
) -> ResolvedLedgerMindConfig:
    """Validate the ledgermind template strictly; inherit run base_url/model."""

    if not isinstance(raw, Mapping):
        raise SessionActionError("ledgermind config: expected a JSON object")
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise SessionActionError("ledgermind config: schema_version must be 1")

    hook_binary = _require_absolute_path(
        _required_string(raw.get("hook_binary"), "hook_binary"), "hook_binary"
    )
    local_python = _require_absolute_path(
        _required_string(raw.get("local_python"), "local_python"), "local_python"
    )
    core_binary = _optional_name(raw.get("core_binary"), "core_binary")
    if core_binary is not None:
        core_binary = _require_absolute_path(core_binary, "core_binary")

    generation = _section(raw, "generation")
    _check_keys(generation, _GENERATION_KEYS, "generation")
    profile = generation.get("profile")
    if not isinstance(profile, str) or not profile.strip():
        raise SessionActionError(
            "ledgermind config: generation.profile must be non-empty"
        )
    _no_placeholder(profile, "generation.profile")
    gen_model = generation.get("model")
    if gen_model is None:
        if not run_model:
            raise SessionActionError(
                "ledgermind config: generation.model is null and no run model to inherit"
            )
        gen_model = run_model
    gen_model = _required_string(gen_model, "generation.model")
    gen_base_url = generation.get("base_url")
    if gen_base_url is None:
        if not run_base_url:
            raise SessionActionError(
                "ledgermind config: generation.base_url is null and no run base_url to inherit"
            )
        gen_base_url = run_base_url
    gen_base_url = _required_string(gen_base_url, "generation.base_url")
    gen_route = generation.get("route")
    if gen_route is None and run_route:
        gen_route = run_route
    gen_route = _optional_name(gen_route, "generation.route")
    gen_effort = generation.get("reasoning_effort")
    if gen_effort is None:
        gen_effort = run_reasoning_effort
    gen_effort = _optional_name(gen_effort, "generation.reasoning_effort")
    max_output = generation.get("max_output_tokens", 16384)
    max_output = _positive_int(max_output, "generation.max_output_tokens")

    embedding = _section(raw, "embedding")
    _check_keys(embedding, _EMBEDDING_KEYS, "embedding")
    emb_endpoint = _required_string(embedding.get("endpoint"), "embedding.endpoint")
    emb_model = _required_string(embedding.get("model"), "embedding.model")
    emb_dimensions = embedding.get("dimensions")
    if emb_dimensions is not None:
        emb_dimensions = _positive_int(emb_dimensions, "embedding.dimensions")
    emb_wait = embedding.get("max_wait_seconds", 0.05)
    if (
        isinstance(emb_wait, bool)
        or not isinstance(emb_wait, (int, float))
        or float(emb_wait) < 0
    ):
        raise SessionActionError(
            "ledgermind config: embedding.max_wait_seconds must be >= 0"
        )

    reranker = _section(raw, "reranker")
    _check_keys(reranker, _RERANKER_KEYS, "reranker")
    rr_endpoint = _optional_name(reranker.get("endpoint"), "reranker.endpoint")
    rr_model = _optional_name(reranker.get("model"), "reranker.model")
    if rr_endpoint is not None and rr_model is None:
        raise SessionActionError(
            "ledgermind config: reranker.model is required when reranker.endpoint is set"
        )
    rr_timeout = reranker.get("timeout_seconds", 30)
    rr_timeout = _positive_float(rr_timeout, "reranker.timeout_seconds")
    rr_soft = reranker.get("soft_budget", 4096)
    rr_soft = _positive_int(rr_soft, "reranker.soft_budget")
    rr_policy = reranker.get("selection_policy", "adaptive_k")
    if rr_policy not in ("adaptive_k", "hybrid"):
        raise SessionActionError(
            "ledgermind config: reranker.selection_policy must be 'adaptive_k' or 'hybrid'"
        )

    resolution = raw.get("resolution_decision", "off")
    if resolution not in ("jev", "off"):
        raise SessionActionError(
            "ledgermind config: resolution_decision must be 'jev' or 'off'"
        )
    resolution_env = _optional_name(
        raw.get("resolution_decision_api_key_env"),
        "resolution_decision_api_key_env",
    )
    resolution_file = _token_file_ref(
        raw.get("resolution_decision_api_key_token_file"),
        "resolution_decision_api_key_token_file",
    )

    gen_conc_raw = raw.get("generation_concurrency", 50)
    generation_concurrency = _positive_int(gen_conc_raw, "generation_concurrency")
    semantic_language = _resolve_semantic_language(
        _optional_name(raw.get("semantic_language"), "semantic_language"),
        run_language,
    )

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")

    def _limit_int(key: str, default: int) -> int:
        return _positive_int(limits_raw.get(key, default), f"limits.{key}")

    def _limit_float(key: str, default: float) -> float:
        return _positive_float(limits_raw.get(key, default), f"limits.{key}")

    limits = LedgerMindLimits(
        max_rounds_per_probe=_limit_int("max_rounds_per_probe", 240),
        max_rounds_per_run=_limit_int("max_rounds_per_run", 4000),
        terminal_timeout_s=_limit_float("terminal_timeout_s", 900),
        probe_deadline_s=_limit_float("probe_deadline_s", 1800),
        poll_interval_s=_limit_float("poll_interval_s", 1.0),
        hook_timeout_s=_limit_float("hook_timeout_s", 60),
        startup_timeout_s=_limit_float("startup_timeout_s", 600),
        drain_timeout_s=_limit_float("drain_timeout_s", 300),
    )

    return ResolvedLedgerMindConfig(
        hook_binary=hook_binary,
        local_python=local_python,
        core_binary=core_binary,
        generation_profile=profile,
        generation_model=gen_model,
        generation_base_url=gen_base_url,
        generation_route=gen_route,
        generation_reasoning_effort=gen_effort,
        generation_max_output_tokens=max_output,
        generation_api_key_env=_optional_name(
            generation.get("api_key_env"), "generation.api_key_env"
        ),
        generation_api_key_token_file=_token_file_ref(
            generation.get("api_key_token_file"), "generation.api_key_token_file"
        ),
        embedding_endpoint=emb_endpoint,
        embedding_model=emb_model,
        embedding_dimensions=emb_dimensions,
        embedding_api_key_env=_optional_name(
            embedding.get("api_key_env"), "embedding.api_key_env"
        ),
        embedding_api_key_token_file=_token_file_ref(
            embedding.get("api_key_token_file"), "embedding.api_key_token_file"
        ),
        embedding_batch_size=_positive_int(
            embedding.get("batch_size", 32), "embedding.batch_size"
        ),
        embedding_max_concurrency=_positive_int(
            embedding.get("max_concurrency", 16), "embedding.max_concurrency"
        ),
        embedding_max_wait_seconds=float(emb_wait),
        embedding_timeout_seconds=_positive_float(
            embedding.get("timeout_seconds", 120), "embedding.timeout_seconds"
        ),
        embedding_max_retries=_non_negative_int(
            embedding.get("max_retries", 0), "embedding.max_retries"
        ),
        reranker_endpoint=rr_endpoint,
        reranker_model=rr_model,
        reranker_api_key_env=_optional_name(
            reranker.get("api_key_env"), "reranker.api_key_env"
        ),
        reranker_api_key_token_file=_token_file_ref(
            reranker.get("api_key_token_file"), "reranker.api_key_token_file"
        ),
        reranker_timeout_seconds=rr_timeout,
        reranker_soft_budget=rr_soft,
        reranker_selection_policy=str(rr_policy),
        resolution_decision=str(resolution),
        resolution_api_key_env=resolution_env,
        resolution_api_key_token_file=resolution_file,
        generation_concurrency=generation_concurrency,
        semantic_language=semantic_language,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# Transcript synthesis (one benchmark round -> Claude-style JSONL records)
# ---------------------------------------------------------------------------


def _as_text(value: Any) -> str:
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


def _tool_call_parts(message: Mapping[str, Any]) -> list[tuple[str, str, Any]]:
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


def _tool_result_id(message: Mapping[str, Any]) -> str:
    for key in ("tool_call_id", "toolCallId", "tool_use_id", "toolUseId", "id"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def build_round_transcript(
    round_messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, str, bool]:
    """Synthesize Claude-style JSONL records for one benchmark round.

    Returns (records, orphan_tool_results, last_assistant_text,
    has_assistant_text). Tool results whose id does not match a tool_use
    emitted earlier in the same round are dropped here and counted.
    """

    records: list[dict[str, Any]] = []
    tool_use_ids: set[str] = set()
    orphans = 0
    last_assistant_text = ""
    has_assistant_text = False
    for message in round_messages:
        role = str(message.get("role") or "")
        if role == "user":
            text = _as_text(message.get("content"))
            if text.strip():
                records.append(
                    {
                        "type": "user",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": text}],
                        },
                    }
                )
        elif role == "assistant":
            text = _as_text(message.get("content"))
            if text.strip():
                records.append(
                    {
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": text}],
                        },
                    }
                )
                last_assistant_text = text
                has_assistant_text = True
            for call_id, name, arguments in _tool_call_parts(message):
                if not call_id:
                    continue
                tool_use_ids.add(call_id)
                records.append(
                    {
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": call_id,
                                    "name": name,
                                    "input": arguments,
                                }
                            ],
                        },
                    }
                )
        elif role == "tool":
            result_id = _tool_result_id(message)
            if result_id and result_id in tool_use_ids:
                records.append(
                    {
                        "type": "user",
                        "message": {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": result_id,
                                    "content": _as_text(message.get("content")),
                                }
                            ],
                        },
                    }
                )
            else:
                orphans += 1
        # system and unknown roles are skipped.
    return records, orphans, last_assistant_text, has_assistant_text


def _first_user_text(round_messages: Sequence[Mapping[str, Any]]) -> str:
    for message in round_messages:
        if str(message.get("role") or "") == "user":
            text = _as_text(message.get("content")).strip()
            if text:
                return text
    return ""


_CONTEXT_HEADER_PREFIX = "[LEDGERMIND CONTEXT"


def _chunk_context(text: str) -> list[str]:
    """Split additionalContext text into whole context chunks."""

    lines = [
        line
        for line in text.splitlines()
        if not line.strip().startswith(_CONTEXT_HEADER_PREFIX)
        and line.strip() != "[/LEDGERMIND CONTEXT]"
    ]
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return []
    if any(line.startswith("- ") for line in lines):
        chunks: list[str] = []
        current: list[str] = []
        for line in lines:
            if line.startswith("- "):
                if current:
                    chunks.append("\n".join(current).strip())
                current = [line]
            elif line.strip():
                current.append(line)
        if current:
            chunks.append("\n".join(current).strip())
        return [chunk for chunk in chunks if chunk]
    return [part.strip() for part in re.split(r"\n\s*\n", cleaned) if part.strip()]


def _extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
        value = hook_output.get("additional_context")
        if isinstance(value, str):
            return value
    for key in ("additional_context", "additionalContext"):
        value = result.get(key)
        if isinstance(value, str):
            return value
    return ""


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


class _SharedTelemetryCursor:
    """One shared read offset per telemetry file (review MEDIUM-2).

    Parallel probes share one ``provider-telemetry.jsonl``; per-probe
    cursors double-counted overlapping events. The first reader to reach
    a byte range owns it: totals across probes count every event exactly
    once. ``initialize`` (first ``prepare``) pins the offset past any
    pre-arm history such as startup profile probes.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.offset = 0
        self.initialized = False

    def initialize(self, telemetry_path: Path) -> None:
        with self.lock:
            if self.initialized:
                return
            self.initialized = True
            try:
                self.offset = telemetry_path.stat().st_size
            except OSError:
                self.offset = 0

    def read_tail(self, telemetry_path: Path) -> tuple[str | None, bool]:
        """Return (new text since shared offset, window-complete flag)."""

        with self.lock:
            if not telemetry_path.is_file():
                return None, False
            rotated = False
            try:
                size = telemetry_path.stat().st_size
                if size < self.offset:
                    rotated = True
                    self.offset = 0
                with telemetry_path.open("rb") as handle:
                    handle.seek(self.offset)
                    raw = handle.read().decode("utf-8", errors="replace")
                    self.offset = handle.tell()
            except OSError:
                return None, False
            return raw, not rotated


_TELEMETRY_REGISTRY_LOCK = threading.Lock()
_TELEMETRY_CURSORS: dict[str, _SharedTelemetryCursor] = {}


def _telemetry_cursor_for(telemetry_path: Path) -> _SharedTelemetryCursor:
    key = str(telemetry_path)
    with _TELEMETRY_REGISTRY_LOCK:
        cursor = _TELEMETRY_CURSORS.get(key)
        if cursor is None:
            cursor = _SharedTelemetryCursor()
            _TELEMETRY_CURSORS[key] = cursor
        return cursor


HookRunner = Callable[..., tuple[int, str, str]]


def _subprocess_hook_runner(
    argv: Sequence[str],
    payload_text: str,
    *,
    timeout: float,
    cwd: Path | None,
    env: Mapping[str, str],
) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        input=payload_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env),
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


@dataclass
class _Counters:
    rounds: int = 0
    rounds_submitted: int = 0
    rounds_terminal: int = 0
    rounds_hook_failed: int = 0
    skipped_no_user: int = 0
    skipped_orphan_tool_results: int = 0
    rounds_fabricated_final: int = 0
    rounds_delivered: int = 0
    drain_delivered_explicit: int = 0
    drain_failed: int = 0
    live_rounds_submitted: int = 0
    live_skipped_budget: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    recall_calls: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cost_usd: float = 0.0
    telemetry_complete: bool = False
    cap_exceeded: bool = False


class LedgerMindBackend:
    """Per-probe LedgerMind backend over the Codex hook subprocess.

    Retention invariant (benchmark evidence): ``close()`` retention
    is governed solely by the global ``KEEP_STORE_DEFAULT`` constant
    (``harness/run_retention.py``) — ``"always"`` preserves the full
    run trace (the probe directory: spool, transcripts, lifecycle
    config) after every run, on success and on error alike. There is
    no per-instance policy knob; the shipped path never removes the
    probe directory (the removal in ``close()`` runs only if the
    global constant itself were changed to a non-retaining policy).
    """

    name = "ledgermind"

    def __init__(
        self,
        resolved_config: ResolvedLedgerMindConfig,
        *,
        probe_id: str,
        workdir: str | Path,
        budget_tokens: int,
        top_k: int,
        server: Any,
        hook_runner: HookRunner | None = None,
        run_token: str | None = None,
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        guard: BudgetGuard | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
        memory_space_id: str | None = None,
        prior_rounds_submitted: int = 0,
    ) -> None:
        if budget_tokens <= 0 or top_k <= 0:
            raise SessionActionError("ledgermind backend budgets must be positive")
        if memory_space_id is None or not str(memory_space_id).strip():
            # No silent per-probe legacy default (``memroi-{probe_id}``):
            # the runner always passes the shared family space explicitly;
            # a facade without it would silently re-seed per probe.
            raise SessionActionError(
                "ledgermind backend requires an explicit memory_space_id "
                "(the shared family space); got none"
            )
        if (
            isinstance(prior_rounds_submitted, bool)
            or not isinstance(prior_rounds_submitted, int)
            or prior_rounds_submitted < 0
        ):
            raise SessionActionError(
                "prior_rounds_submitted must be a non-negative integer"
            )
        self.config = resolved_config
        self.probe_id = str(probe_id)
        # Absolute spool/config/transcript paths are load-bearing: hook
        # subprocesses run with cwd=<spool>, so any relative path written
        # into LifecycleConfig or a Stop payload resolves against the
        # spool dir in the bridge process and silently breaks the chain
        # (live incident 3: bridge never loaded its config, fail-open {}
        # swallowed every event, terminal poll waited on phantom rounds).
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = int(budget_tokens)
        self.top_k = int(top_k)
        self.server = server
        self._hook_runner = hook_runner
        # Family facades share one memory space across probes of a
        # scenario: ``memory_space_id`` overrides the per-probe default
        # and ``prior_rounds_submitted`` counts rounds earlier facades
        # of the same family already submitted to that space (the
        # server-side terminal count is cumulative over the space).
        self._memory_space_override = (
            str(memory_space_id) if memory_space_id is not None else None
        )
        self._prior_rounds_submitted = int(prior_rounds_submitted)
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter = run_counter if run_counter is not None else {"rounds": 0}
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self.guard = guard
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        self._stats = _Counters()
        self._error: BaseException | None = None
        self._prepared = False
        self._closed = False
        self.hook_records: list[dict[str, Any]] = []
        self._config_path: Path | None = None
        self._spool_dir: Path | None = None
        self._hook_binary: Path | None = None

    # -- paths / ids --------------------------------------------------------

    @property
    def memory_space_id(self) -> str:
        # Guaranteed non-None by __init__ (loud error instead of the
        # old per-probe ``memroi-{probe_id}`` legacy default).
        return str(self._memory_space_override)

    @property
    def prior_rounds_submitted(self) -> int:
        return self._prior_rounds_submitted

    @property
    def _probe_dir(self) -> Path:
        return self.workdir / f"{self.probe_id}-{self.run_token}"

    def _seed_session_id(self) -> str:
        """Stable seed session of the family space across its facades.

        Derived from the shared family ``memory_space_id`` (not the
        per-probe id), so every facade of one family in one run seeds
        the same session and stable round ids dedupe server-side.
        """

        return f"{self.memory_space_id}-{self.run_token}-seed"

    def _fork_session_id(self) -> str:
        """Temporary probe-fork session (never the family seed session)."""

        return f"{self.probe_id}-{self.run_token}-fork"

    def _fork_turn_id(self) -> str:
        return f"{self.probe_id}-fork"

    def _session_id(self, kind: str) -> str:
        if kind == "seed":
            return self._seed_session_id()
        if kind in ("fork", "live"):
            return self._fork_session_id()
        return f"{self.probe_id}-{self.run_token}-{kind}"

    # -- prepare ------------------------------------------------------------

    def prepare(self) -> None:
        """Resolve the hook binary, write the lifecycle config, SessionStart.

        Failures here are configuration errors (``SessionActionError``) so
        the runner aborts before the probe loop instead of emitting
        per-probe ``memory_error`` traces.
        """

        if self._prepared:
            return
        hook_binary = self.config.resolved_hook_binary_path()
        if not hook_binary.is_file() or not os.access(hook_binary, os.X_OK):
            raise SessionActionError(
                f"ledgermind: hook binary is missing or not executable: {hook_binary}"
            )
        self._hook_binary = hook_binary
        self._verify_hook_bridge_marker(hook_binary)
        bind_space = getattr(self.server, "bind_space", None)
        if callable(bind_space):
            bind_space(self.memory_space_id)
        spool_dir = self._probe_dir / "spool"
        (spool_dir / "transcripts").mkdir(mode=0o700, parents=True, exist_ok=True)
        self._spool_dir = spool_dir
        token_file = getattr(self.server, "token_file", None)
        if token_file is None:
            token_file = Path(self.server.home) / "server.token"
        token_file = Path(token_file).expanduser().resolve()
        lifecycle: dict[str, Any] = {
            "target": "codex",
            "endpoint": str(self.server.base_url).rstrip("/"),
            "token_file": str(token_file),
            "memory_space_id": self.memory_space_id,
            "source_instance_id": f"memroi-{self.run_token}",
            "profile_id": "memroi-codex",
            "spool_dir": str(spool_dir),
            "runtime_command": str(hook_binary),
            "enabled": True,
            "context_limit": self.top_k,
            "retrieval_schema_version": 5,
            "request_timeout_seconds": 30.0,
            "managed_runtime": True,
            "model_residency_mode": "idle",
            "drain_max_seconds": self.config.limits.drain_timeout_s,
        }
        # Deliberately NO semantic_language here (live incident 4): the
        # bridge forwards LifecycleConfig.semantic_language into its HTTP
        # client, which injects it into every POST /rounds body; the
        # server-side RawRoundRequest model forbids extra fields, so each
        # round died with 422. The bridge's retrieve path does not use the
        # language at all. The server-side LocalConfig.semantic_language
        # is a separate config (driver spec -> config_for) and stays set.
        config_path = spool_dir.parent / "lifecycle.json"
        config_path.write_text(
            json.dumps(lifecycle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        try:
            os.chmod(config_path, 0o600)
        except OSError:
            pass
        self._config_path = config_path
        self._validate_lifecycle_config(config_path, hook_binary)
        self._prepared = True
        _telemetry_cursor_for(
            Path(self.server.home) / "provider-telemetry.jsonl"
        ).initialize(Path(self.server.home) / "provider-telemetry.jsonl")
        self._seed_session_start_once()

    def _seed_session_start_once(self) -> None:
        """Send the seed ``SessionStart(startup)`` once per family space.

        Repeated facades of one family share the stable seed session;
        re-sending ``SessionStart`` for it could reset the visibility
        epoch of already-submitted segments, so the shared run counter
        (keyed by space + run token) records that it already happened.
        """

        key = f"seed_started:{self.memory_space_id}:{self.run_token}"
        with self._run_lock:
            if self._run_counter.get(key):
                return
            self._run_counter[key] = True
        self._call_hook(
            "SessionStart",
            {
                "session_id": self._seed_session_id(),
                "source": "startup",
                "cwd": str(ROOT),
            },
        )

    def _hook_interpreter(self, hook_binary: Path) -> str:
        try:
            with hook_binary.open("rb") as handle:
                first_line = handle.readline(256).decode("utf-8", errors="replace")
        except OSError as exc:
            raise SessionActionError(
                f"ledgermind: hook binary is not readable: {hook_binary}"
            ) from exc
        if first_line.startswith("#!"):
            parts = first_line[2:].strip().split()
            if parts:
                if Path(parts[0]).name == "env" and len(parts) >= 2:
                    found = shutil.which(parts[1])
                    if found:
                        return found
                else:
                    return parts[0]
        raise SessionActionError(
            "ledgermind: cannot determine the hook binary interpreter "
            f"from its shebang: {hook_binary}"
        )

    def _validate_lifecycle_config(self, config_path: Path, hook_binary: Path) -> None:
        """Prove the generated lifecycle.json loads in the real bridge.

        Runs through the hook binary's own interpreter (same gate as the
        marker probe: real ``ledgermind-integrations`` name, no injected
        hook_runner). Invariants asserted inside the subprocess:
        ``semantic_language`` absent (the 422 regression), spool/token/
        runtime paths absolute, memory_space_id present.
        """

        if self._hook_runner is not None:
            return
        if hook_binary.name != "ledgermind-integrations":
            return
        interpreter = self._hook_interpreter(hook_binary)
        probe_code = (
            "import os, sys\n"
            "from ledgermind_integrations.adapters.lifecycle.config import load_lifecycle_config\n"
            "cfg = load_lifecycle_config(sys.argv[1])\n"
            "problems = []\n"
            "problems += ['semantic_language must be absent'] if cfg.semantic_language is not None else []\n"
            "problems += ['spool_dir is not absolute'] if not os.path.isabs(cfg.spool_dir) else []\n"
            "problems += ['token_file is not absolute'] if not os.path.isabs(cfg.token_file) else []\n"
            "problems += ['runtime_command is not absolute'] if not os.path.isabs(cfg.runtime_command) else []\n"
            "problems += ['memory_space_id is missing'] if not cfg.memory_space_id else []\n"
            "print('PROBLEMS:' + ','.join(problems) if problems else 'ok')\n"
        )
        try:
            completed = subprocess.run(
                [interpreter, "-c", probe_code, str(config_path)],
                capture_output=True,
                text=True,
                timeout=30,
                env=self._hook_env(),
                shell=False,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SessionActionError(
                "ledgermind: failed to validate the generated lifecycle "
                f"config {config_path} ({hook_binary}): {type(exc).__name__}: {exc}"
            ) from exc
        if completed.returncode != 0 or completed.stdout.strip() != "ok":
            detail = (completed.stdout or "").strip() or (
                completed.stderr or ""
            ).strip()
            raise SessionActionError(
                "ledgermind: generated lifecycle config "
                f"{config_path} failed bridge validation: {detail[-500:]}"
            )

    def _verify_hook_bridge_marker(self, hook_binary: Path) -> None:
        """Abort early when the configured binary's bridge cannot rebuild
        rounds from transcripts (review HIGH-1: the cloud-venv bridge lacks
        the transcript round builder and silently drops intermediate/tool
        events). Checked through the binary's own interpreter (shebang);
        skipped for test fakes (custom ``hook_runner`` or non-standard
        binary name) so offline seams stay usable.

        Either bridge generation is accepted: the legacy
        ``_round_from_transcript`` (K-src editable venv) or the native
        dispatcher ``round_from_native_transcript`` (installed venv,
        owner-verified transport change). The check's meaning is
        unchanged: the bridge must be able to rebuild a round from a
        transcript under one of the two names.
        """

        if self._hook_runner is not None:
            return
        if hook_binary.name != "ledgermind-integrations":
            return
        interpreter = self._hook_interpreter(hook_binary)
        probe_code = (
            "import ledgermind_integrations.adapters.lifecycle.bridge as b;"
            "print(hasattr(b, '_round_from_transcript') "
            "or hasattr(b, 'round_from_native_transcript'))"
        )
        try:
            completed = subprocess.run(
                [interpreter, "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=15,
                env=self._hook_env(),
                shell=False,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SessionActionError(
                "ledgermind: failed to probe the hook binary bridge "
                f"({hook_binary}): {type(exc).__name__}: {exc}"
            ) from exc
        if completed.returncode != 0 or completed.stdout.strip() != "True":
            raise SessionActionError(
                "ledgermind: hook binary bridge does not provide "
                "_round_from_transcript/round_from_native_transcript "
                "(transcript-based seeding is unsupported by: "
                f"{hook_binary}); point hook_binary at the K-src "
                "editable integrations venv"
            )

    # -- hook subprocess ----------------------------------------------------

    def _hook_env(self) -> dict[str, str]:
        env = {
            key: os.environ[key]
            for key in _HOOK_ENV_ALLOWLIST
            if os.environ.get(key) is not None
        }
        for key, value in os.environ.items():
            if key.startswith("FAKE_LM_"):
                env[key] = value
        return env

    def _run_hook_argv(
        self, argv: list[str], payload_text: str, *, timeout: float
    ) -> tuple[int, str, str]:
        runner = self._hook_runner or _subprocess_hook_runner
        return runner(
            argv,
            payload_text,
            timeout=timeout,
            cwd=self._spool_dir,
            env=self._hook_env(),
        )

    def _record_hook(
        self,
        event: str,
        payload_text: str,
        exit_code: Any,
        stdout_text: str,
        duration_ms: float,
    ) -> None:
        self.hook_records.append(
            {
                "event": event,
                "payload_digest": hashlib.sha256(
                    payload_text.encode("utf-8")
                ).hexdigest(),
                "stdout_digest": hashlib.sha256(
                    stdout_text.encode("utf-8")
                ).hexdigest(),
                "exit_code": exit_code,
                "duration_ms": round(float(duration_ms), 3),
            }
        )

    def _call_hook_result(
        self, event: str, payload: Mapping[str, Any], *, timeout: float | None = None
    ) -> tuple[dict[str, Any], bool]:
        """Call the hook binary; fail-open ``({}, False)`` on any failure."""

        if self._config_path is None or self._hook_binary is None:
            self.prepare()
        assert self._config_path is not None and self._hook_binary is not None
        argv = [
            str(self._hook_binary),
            "hook",
            "--config",
            str(self._config_path),
            "--event",
            event,
        ]
        payload_text = json.dumps(payload, ensure_ascii=False)
        effective_timeout = (
            float(timeout) if timeout is not None else self.config.limits.hook_timeout_s
        )
        started = time.perf_counter()
        self._stats.hook_calls += 1
        try:
            exit_code, stdout_text, _stderr = self._run_hook_argv(
                argv, payload_text, timeout=effective_timeout
            )
        except Exception:
            duration_ms = (time.perf_counter() - started) * 1000.0
            self._stats.hook_failures += 1
            self._record_hook(event, payload_text, None, "", duration_ms)
            return {}, False
        duration_ms = (time.perf_counter() - started) * 1000.0
        self._record_hook(event, payload_text, exit_code, stdout_text, duration_ms)
        if exit_code != 0:
            self._stats.hook_failures += 1
            return {}, False
        text = (stdout_text or "").strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            self._stats.hook_failures += 1
            return {}, False
        if not isinstance(parsed, Mapping):
            self._stats.hook_failures += 1
            return {}, False
        return dict(parsed), True

    def _call_hook(
        self, event: str, payload: Mapping[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        result, _ok = self._call_hook_result(event, payload, timeout=timeout)
        return result

    def _call_drain(self) -> tuple[dict[str, Any], bool]:
        if self._config_path is None or self._hook_binary is None:
            return {}, False
        argv = [str(self._hook_binary), "drain", "--config", str(self._config_path)]
        started = time.perf_counter()
        self._stats.hook_calls += 1
        try:
            exit_code, stdout_text, _stderr = self._run_hook_argv(
                argv, "", timeout=self.config.limits.drain_timeout_s
            )
        except Exception:
            self._stats.hook_failures += 1
            self._record_hook(
                "drain", "", None, "", (time.perf_counter() - started) * 1000.0
            )
            return {}, False
        duration_ms = (time.perf_counter() - started) * 1000.0
        self._record_hook("drain", "", exit_code, stdout_text, duration_ms)
        if exit_code != 0:
            self._stats.hook_failures += 1
            return {}, False
        text = (stdout_text or "").strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            self._stats.hook_failures += 1
            return {}, False
        return (dict(parsed) if isinstance(parsed, Mapping) else {}), True

    # -- failure helper -----------------------------------------------------

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        self._error = error
        mark_dirty = getattr(self.server, "mark_dirty", None)
        if callable(mark_dirty):
            try:
                mark_dirty()
            except Exception:
                pass
        raise error from exc

    # -- caps / guard -------------------------------------------------------

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        if (
            self._prior_rounds_submitted
            + self._stats.rounds_submitted
            + self._stats.rounds_hook_failed
            >= limits.max_rounds_per_probe
        ):
            self._stats.cap_exceeded = True
            self._fail(
                f"ledgermind: round cap per probe reached ({limits.max_rounds_per_probe}) "
                f"for probe {self.probe_id}"
            )
        with self._run_lock:
            if self._run_counter.get("rounds", 0) >= limits.max_rounds_per_run:
                self._stats.cap_exceeded = True
                self._fail(
                    f"ledgermind: round cap per run reached ({limits.max_rounds_per_run}) "
                    f"at probe {self.probe_id}"
                )
            self._run_counter["rounds"] = self._run_counter.get("rounds", 0) + 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                self._fail(
                    f"ledgermind: budget guard rejected round for probe "
                    f"{self.probe_id}: {type(exc).__name__}: {exc}",
                    exc,
                )

    # -- ingest -------------------------------------------------------------

    def ingest(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self._ingest_rounds(split_rounds(messages))

    def ingest_rounds(self, rounds: Sequence[Any]) -> dict[str, Any]:
        """Ingest planner segments (or bare rounds) without re-splitting.

        Family facades submit segment records built by the runner
        planner: ``{"round_id", "messages", "part", "ordinal"}`` (plus
        a ``prompt`` hint on a user-less continuation fragment). The
        stable ``round_id`` is used verbatim as the hook ``turn_id`` so
        a repeated submission of the same segment dedupes server-side
        by ``source_round_key``. Bare round lists (legacy direct
        callers/tests) keep the old ``{probe}-r{index}`` ids.
        """

        return self._ingest_rounds(list(rounds))

    def _normalize_ingest_records(self, items: list[Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            if isinstance(item, Mapping):
                messages = list(item.get("messages") or [])
                round_id = str(item.get("round_id") or f"{self.probe_id}-r{index}")
                prompt = item.get("prompt")
                records.append(
                    {
                        "round_id": round_id,
                        "messages": messages,
                        "prompt": str(prompt).strip() if prompt else "",
                    }
                )
            else:
                records.append(
                    {
                        "round_id": f"{self.probe_id}-r{index}",
                        "messages": list(item),
                        "prompt": "",
                    }
                )
        return records

    def _ingest_rounds(self, items: list[Any]) -> dict[str, Any]:
        self.prepare()
        records = self._normalize_ingest_records(items)
        self._stats.rounds = len(records)
        telemetry_path = Path(self.server.home) / "provider-telemetry.jsonl"
        seed_session = self._seed_session_id()
        attempted = 0
        for record in records:
            round_messages = record["messages"]
            turn_id = str(record["round_id"])
            # A clean-split continuation fragment (part 2) has no
            # opening user message of its own; the planner carries the
            # boundary round's user text as the hook prompt hint so
            # the fragment is submitted instead of skipped. The
            # transcript itself stays the pure continuation messages.
            first_user = _first_user_text(round_messages) or record["prompt"]
            if not first_user:
                self._stats.skipped_no_user += 1
                continue
            transcript_records, orphans, last_text, has_text = build_round_transcript(
                round_messages
            )
            self._stats.skipped_orphan_tool_results += orphans
            if not has_text:
                self._stats.rounds_fabricated_final += 1
            self._claim_round_slot()
            attempted += 1
            self._call_hook(
                "UserPromptSubmit",
                {
                    "session_id": seed_session,
                    "turn_id": turn_id,
                    "cwd": str(ROOT),
                    "prompt": first_user,
                },
            )
            assert self._spool_dir is not None
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", turn_id)
            transcript_path = self._spool_dir / "transcripts" / f"{safe_name}.jsonl"
            transcript_path.write_text(
                "".join(
                    json.dumps(rec, ensure_ascii=False) + "\n"
                    for rec in transcript_records
                ),
                encoding="utf-8",
            )
            try:
                os.chmod(transcript_path, 0o600)
            except OSError:
                pass
            _result, stop_ok = self._call_hook_result(
                "Stop",
                {
                    "session_id": seed_session,
                    "turn_id": turn_id,
                    "cwd": str(ROOT),
                    "transcript_path": str(transcript_path.resolve()),
                    "last_assistant_message": last_text,
                },
            )
            if not stop_ok:
                self._stats.rounds_hook_failed += 1
                continue
            self._stats.rounds_submitted += 1
        if records and self._stats.rounds_submitted == 0:
            self._fail(
                f"ledgermind: no rounds submitted for probe {self.probe_id} "
                f"(rounds={len(records)}, hook_failures={self._stats.hook_failures})"
            )
        if self._stats.rounds_submitted > 0:
            self._drain_until_empty()
            self._wait_terminal()
            self._read_telemetry(telemetry_path)
        return self.stats()

    def _drain_until_empty(self) -> None:
        """Drain the bridge spool and verify delivery accounting.

        Fast-fails with numbers instead of falling through to the long
        terminal poll when the chain is broken: a failed drain call, or
        spool residue (ready/pending/inflight/failed) after the attempts,
        means delivered < submitted. ``delivered`` here is spool-accounted
        (submitted minus residue): bridge background drains launched at
        Stop deliver through the same spool, so explicit-drain counts
        alone would under-report; an empty spool proves delivery happened.
        """

        submitted = self._stats.rounds_submitted
        status: dict[str, Any] = {}
        for _attempt in range(10):
            status, ok = self._call_drain()
            if not ok:
                self._fail(
                    f"ledgermind: drain call failed for probe {self.probe_id} "
                    f"(submitted={submitted}, "
                    f"delivered_explicit={self._stats.drain_delivered_explicit}, "
                    f"hook_failures={self._stats.hook_failures})"
                )
            self._stats.drain_delivered_explicit += int(status.get("delivered") or 0)
            ready = int(status.get("ready_delivery") or 0)
            pending = int(status.get("pending_capture") or 0)
            inflight = int(status.get("inflight") or 0)
            failed = int(status.get("failed") or 0)
            if ready == 0 and pending == 0 and inflight == 0 and failed == 0:
                break
            self._sleep(self.config.limits.poll_interval_s)
        ready = int(status.get("ready_delivery") or 0)
        pending = int(status.get("pending_capture") or 0)
        inflight = int(status.get("inflight") or 0)
        failed = int(status.get("failed") or 0)
        residue = ready + pending + inflight + failed
        delivered = max(0, submitted - residue)
        self._stats.rounds_delivered = delivered
        self._stats.drain_failed = failed
        if residue > 0 or delivered < submitted:
            self._fail(
                f"ledgermind: drain incomplete for probe {self.probe_id}: "
                f"delivered={delivered} submitted={submitted} "
                f"delivered_explicit={self._stats.drain_delivered_explicit} "
                f"ready_delivery={ready} pending_capture={pending} "
                f"inflight={inflight} failed={failed}"
            )

    def _wait_terminal(self) -> None:
        wait = getattr(self.server, "wait_space_terminal", None)
        if not callable(wait):
            return
        limits = self.config.limits
        # The server-side terminal count is cumulative over the whole
        # memory space; a family facade must therefore wait for
        # prior facades' rounds plus its own, and report only its
        # local delta as rounds_terminal.
        expected_total = self._prior_rounds_submitted + self._stats.rounds_submitted
        try:
            result = wait(
                self.memory_space_id,
                expected_total,
                terminal_timeout_s=limits.terminal_timeout_s,
                probe_deadline_s=limits.probe_deadline_s,
                interval_s=limits.poll_interval_s,
                sleep_fn=self._sleep,
                clock=self._clock,
            )
        except MemoryBackendError as exc:
            self._error = exc
            mark_dirty = getattr(self.server, "mark_dirty", None)
            if callable(mark_dirty):
                try:
                    mark_dirty()
                except Exception:
                    pass
            raise
        except Exception as exc:
            self._fail(
                f"ledgermind: terminal wait failed for probe {self.probe_id}: "
                f"{type(exc).__name__}: {exc}",
                exc,
            )
        terminal: int
        if isinstance(result, Mapping):
            terminal = int(result.get("terminal") or 0)
        elif isinstance(result, int):
            terminal = int(result)
        else:
            terminal = 0
        local_terminal = terminal - self._prior_rounds_submitted
        self._stats.rounds_terminal = local_terminal
        if local_terminal < self._stats.rounds_submitted:
            submitted = self._stats.rounds_submitted
            self._fail(
                f"ledgermind: rounds missing at terminal wait for probe "
                f"{self.probe_id}: submitted={submitted} "
                f"terminal={local_terminal} missing={submitted - local_terminal} "
                f"delivered={self._stats.rounds_delivered}"
            )

    def _read_telemetry(self, telemetry_path: Path) -> None:
        # Shared cursor: each event is drained by exactly one probe, so
        # parallel totals never double-count. ``telemetry_complete`` here
        # only means this probe's window was read to EOF without rotation;
        # the arm aggregate still reports unmetered because live-phase
        # extraction postdates the last probe read (see runner aggregate).
        raw, window_complete = _telemetry_cursor_for(telemetry_path).read_tail(
            telemetry_path
        )
        if raw is None:
            self._stats.telemetry_complete = False
            return
        calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        cost = 0.0
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, Mapping) or event.get("event") != "http":
                continue
            calls += 1
            prompt_tokens += int(
                event.get("input_tokens") or event.get("prompt_tokens") or 0
            )
            completion_tokens += int(
                event.get("output_tokens") or event.get("completion_tokens") or 0
            )
            reported = event.get("reported_cost")
            if isinstance(reported, (int, float)) and not isinstance(reported, bool):
                cost += float(reported)
            elif isinstance(event.get("cost"), (int, float)):
                cost += float(event["cost"])  # type: ignore[arg-type]
        self._stats.extraction_calls += calls
        self._stats.extraction_prompt_tokens += prompt_tokens
        self._stats.extraction_completion_tokens += completion_tokens
        self._stats.extraction_cost_usd += cost
        self._stats.telemetry_complete = bool(window_complete)
        if self.guard is not None and cost > 0:
            self.guard.record_cost(cost)

    # -- recall -------------------------------------------------------------

    def _retrieval_trace_diagnostics(self) -> Any:
        if self._spool_dir is None:
            return None
        trace_path = self._spool_dir / "retrieval-trace.jsonl"
        try:
            lines = trace_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            return None
        for line in reversed(lines[-5:]):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(row, Mapping) and isinstance(
                row.get("selection_diagnostics"), Mapping
            ):
                return dict(row["selection_diagnostics"])
        return None

    def recall(self, query: str) -> MemoryContext:
        """Probe read through a temporary hook fork session.

        The probe question goes through ``SessionStart(clear)`` +
        ``UserPromptSubmit`` in a dedicated fork session (never the
        family seed session), so the hook injects family memory from
        the shared space exactly like an ordinary question — but the
        fork is discarded afterwards: no live capture of the probe's
        steps and no ``Stop`` seal write anything into the family
        space for any probe. The probe answer lives only in the run
        artifacts. Hook failures raise ``MemoryBackendError`` so the
        runner marks the probe ``memory_error`` and poisons the rest
        of the family instead of silently injecting nothing.
        """

        self.prepare()
        self._stats.recall_calls += 1
        fork_session = self._fork_session_id()
        _start_result, start_ok = self._call_hook_result(
            "SessionStart",
            {"session_id": fork_session, "source": "clear", "cwd": str(ROOT)},
        )
        if not start_ok:
            self._fail(
                f"ledgermind: fork SessionStart failed for probe {self.probe_id}"
            )
        result, prompt_ok = self._call_hook_result(
            "UserPromptSubmit",
            {
                "session_id": fork_session,
                "turn_id": self._fork_turn_id(),
                "cwd": str(ROOT),
                "prompt": query,
            },
        )
        if not prompt_ok:
            self._fail(
                f"ledgermind: fork UserPromptSubmit failed for probe {self.probe_id}"
            )
        text = _extract_additional_context(result)
        chunks = _chunk_context(text) if text else []
        returned_count = len(chunks)
        truncated_by_top_k = 0
        if len(chunks) > self.top_k:
            truncated_by_top_k = len(chunks) - self.top_k
            chunks = chunks[: self.top_k]
        packed_text, tokens, truncated, omitted, selected = pack_complete_context(
            chunks, self.budget_tokens
        )
        omitted_total = int(omitted) + int(truncated_by_top_k)
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": LEDGERMIND_RENDER_DEVIATION,
            "context_limit": self.top_k,
            "returned_count": returned_count,
            "selected_indices": selected,
            "omitted": omitted_total,
            "omitted_count": omitted_total,
            "truncated": bool(truncated or truncated_by_top_k),
            "hook_failures": self._stats.hook_failures,
            "probe_read_path": "hook_fork",
        }
        trace_diagnostics = self._retrieval_trace_diagnostics()
        if trace_diagnostics is not None:
            diagnostics["selection_diagnostics"] = trace_diagnostics
        return MemoryContext(
            text=packed_text,
            chunks=[chunks[index] for index in selected],
            tokens=tokens,
            item_count=len(selected),
            omitted_count=omitted_total,
            diagnostics=diagnostics,
        )

    # -- stats / close --------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        s = self._stats
        return {
            "probe_id": self.probe_id,
            "memory_space_id": self.memory_space_id,
            "rounds": s.rounds,
            "rounds_submitted": s.rounds_submitted,
            "add_calls": s.rounds_submitted,
            "rounds_terminal": s.rounds_terminal,
            "rounds_missing": max(0, s.rounds_submitted - s.rounds_terminal),
            "rounds_hook_failed": s.rounds_hook_failed,
            "skipped_no_user": s.skipped_no_user,
            "skipped_orphan_tool_results": s.skipped_orphan_tool_results,
            "rounds_fabricated_final": s.rounds_fabricated_final,
            "rounds_delivered": s.rounds_delivered,
            "drain_delivered_explicit": s.drain_delivered_explicit,
            "drain_failed": s.drain_failed,
            "live_rounds_submitted": s.live_rounds_submitted,
            "live_skipped_budget": s.live_skipped_budget,
            "hook_calls": s.hook_calls,
            "hook_failures": s.hook_failures,
            "hook_records_count": len(self.hook_records),
            "recall_calls": s.recall_calls,
            "search_calls": s.recall_calls,
            "extraction_calls": s.extraction_calls,
            "extraction_prompt_tokens": s.extraction_prompt_tokens,
            "extraction_completion_tokens": s.extraction_completion_tokens,
            "extraction_cost_usd": s.extraction_cost_usd,
            "telemetry_complete": s.telemetry_complete,
            "cap_exceeded": s.cap_exceeded,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._error is not None
        )
        probe_dir = self._probe_dir
        if not keep and probe_dir.exists():
            try:
                resolved = probe_dir.resolve()
                root = self.workdir.resolve()
                if resolved == root or resolved.is_relative_to(root):
                    shutil.rmtree(resolved)
            except OSError:
                pass
