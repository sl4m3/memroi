"""Cognee memory arm (``cognee``) via its native Codex hooks.

The adapter emulates a Codex CLI host for the pinned official Cognee
Codex plugin (``topoteretes/cognee-integrations``,
``integrations/codex/plugins/cognee`` v1.8.2 @ commit 3c7614cf; pins
in ``configs/cognee.json``): it spawns the plugin's real Python hook
entrypoints (through the pinned ``hook_runner.py`` wrapper, exactly
as the pinned ``hooks.json`` registers them) as subprocesses with
Codex-shaped JSON on stdin and parses
``hookSpecificOutput.additionalContext`` back into the benchmark's
``MemoryContext`` slot. Memory delivery happens inside the plugin
hooks (UserPromptSubmit stores the prompt, Stop stores the paired
QA entry into the server session cache, and the barrier sync bridges
the session into the permanent graph via the plugin's own improve
submit); recall happens inside the UserPromptSubmit lookup hook of a
recall-only fork. No direct remember/recall API calls are made from
this module: the sibling server module only makes observational
calls (health, datasets list/status, pipeline runs, login).

Phase-0 facts frozen here (cognee plan gates G0-G6, 2026-12-11):

- Case C delayed cognify: a per-round Stop writes only the session
  cache (``/remember/entry``); the permanent graph learns the fact
  only after the plugin's manual session sync
  (``sync-session-to-graph.py`` without ``--session-end`` ->
  improve submit with ``session_ids``). The server improve
  is watermark-incremental per session, so re-syncs extract only new
  entries. The stage barrier therefore submits the sync itself and
  waits for its receipts.
- Native Codex hook feeding (owner decision 2026-12-10: the former
  dialogue-only benchmark contract is lifted for this arm): per
  round the harness fires UserPromptSubmitLookup + prompt store,
  then a detached PostToolUse for every completed tool pair of the
  segment in source order (emitted at the result message), then a
  detached Stop with the final assistant text. The plugin hooks
  read only the hook payloads (``prompt`` / ``tool_name`` /
  ``tool_input`` / ``tool_response`` / ``last_assistant_message`` /
  ``turn_id``); they never read the transcript file. Intermediate
  commentary and system/developer texts are not fed because no
  native hook carries them (Stop sees only the last assistant
  message, PostToolUse only completed tool pairs); orphan tool
  results and calls without a result in the segment are not
  emitted (no completed PostToolUse moment exists for them). The
  shared renderer produces the evidence transcript including tool
  rows; ``codex_transcript.py`` unchanged.
- Plugin-native caps: prompts are truncated to 4000 chars,
  assistant texts to 8000 bytes, tool params per field to 4000
  bytes and tool returns to 8000 bytes inside the plugin; the
  backend counts affected prompt/assistant segments
  (``prompt_truncated`` / ``assistant_truncated``) and fed tool
  events (``tool_fed``) instead of hiding them.
- Barrier receipts are the improve operation rows of
  ``GET /api/v1/activity/pipeline-runs`` for this family's dataset
  (an ``improve`` run created after the barrier's sync submit with
  outcome ``succeeded``) plus dataset status
  ``DATASET_PROCESSING_COMPLETED`` stable for ``settle_s`` plus
  health plus no live detached writers of this family. Bare status
  completion is NOT a receipt: phase 0 measured a stale-COMPLETED
  window right after a sync submit while the improve had not
  registered yet. There is no global proxy-quiet condition (retry2
  defect 2) and no canary search. A re-sync flush is issued only
  when the receipt is missing (no improve run / terminal error /
  absent status) with no live writers, at most once per signature —
  except a transient sync-hook failure (``hook_failed`` / drain
  error diag under server saturation, tools1 I1-P2): while the
  receipt is still missing it repeats with backoff (at most once
  per ``_HOOK_FAILED_RESYNC_BACKOFF_S``) until the barrier budget
  is exhausted; a successful sync (``sync_reason == ""``) is never
  retried.
- Accounting settles telescopically exactly like the hindsight arm:
  one run-wide baseline seeded from the server's pre-preflight
  ``proxy_baseline0``, advanced under the run lock at each settle,
  metered-zero judged run-wide.
- Recall shaping: the plugin lookup returns one graph item whose
  text is the only-context sectioned context with per-passage
  ``[dataset <name>]`` marks, wrapped in a status line, a memory
  header and a credit instruction; the backend keeps that preamble
  as shipped (first item), splits the body at its section headers,
  entry tags and marks into items, keeping every header, tag and
  mark line in the text (counting foreign-dataset marks), and
  injects every item whole, with no harness item cap and
  no benchmark injection cap: the plugin already applied its own
  ``top_k=5`` to the server search (``recall.top_k`` in the arm
  config records that product value; the harness does not cut by
  it) and real Codex injects the whole lookup output, including the
  ``Relevant entities`` / ``Related facts`` blocks that ride on the
  last passage item. The plugin recall trim stays at its
  product defaults (passage 2000 chars / context 12000 chars /
  top_k 5): the harness sets no recall-trim env overrides, exactly
  as in real Codex life.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from harness.config_env import ConfigEnvError, expand_config_env
from harness.codex_transcript import (
    REAL_TIME_STEP,
    first_segment_timestamp,
    as_text,
    render_codex_rollout,
    session_meta_record,
    tool_call_parts,
    tool_result_id,
)
from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
)
from harness.session_action_providers import BudgetGuard

ROOT = Path(__file__).resolve().parents[1]

COGNEE_RENDER_DEVIATION = (
    "codex-hook ingest (payload-shaped, case C delayed cognify; "
    "native Codex feeding — the former dialogue-only contract is "
    "lifted for this arm by owner decision): per round the harness "
    "fires UserPromptSubmit (lookup discarded + prompt store with "
    "the first user text verbatim), then a detached PostToolUse "
    "for every completed tool call/result pair of the segment in "
    "source order (emitted at the result message; tool_name, "
    "tool_input as a dict parsed from the JSON arguments string, "
    "tool_response as the result text), then a detached Stop with "
    "the last assistant text as final, verbatim; intermediate "
    "commentary and system/developer texts are not fed because no "
    "native hook carries them (PostToolUse sees only completed "
    "tool pairs, Stop only last_assistant_message), and orphan "
    "tool results / calls without a result in the segment are not "
    "emitted (no completed PostToolUse moment exists for them; "
    "counted as dropped); the plugin hooks read only the payload "
    "(prompt/tool_name/tool_input/tool_response/"
    "last_assistant_message/turn_id) and never the transcript "
    "file, while its own capture policy (allow_tool/sanitize/"
    "low-signal) and caps apply inside the plugin as in real "
    "Codex life; Stop writes the paired QA entry and PostToolUse "
    "the trace entries into the server session cache only, and "
    "the permanent graph learns them through the plugin manual "
    "session sync (sync-session-to-graph improve submit, "
    "watermark-incremental per session) which the stage barrier "
    "submits and waits on; a mid-turn checkpoint interrupts the "
    "turn manually (Stop with the last assistant message as-is) "
    "and part2 re-seals the full boundary turn verbatim (declared "
    "part2 asymmetry: the opening user turn and its completed "
    "tool traces are stored twice in the session); segments "
    "without a user+final-assistant pair capture no QA entry "
    "(their completed tool traces are still fed via PostToolUse, "
    "pending prompt carries to the next complete segment); the "
    "plugin truncates prompts at 4000 chars, assistant texts at "
    "8000 bytes, tool params per field at 4000 bytes and tool "
    "returns at 8000 bytes natively (prompt/assistant truncation "
    "counted per segment); delivery submits rounds one by one "
    "through detached PostToolUse/Stop subprocesses without "
    "waiting between spawns (Stop spawned after the round's "
    "PostToolUse spawns, no harness gluing); plugin recall trim "
    "stays at product defaults (passage 2000 chars / context "
    "12000 chars / top_k 5), no harness env overrides; fork recall "
    "retries the lookup hook up to 2 times with 5s/15s backoff only "
    "when the lookup diag reports recall_error / "
    "context_lookup_exception (transient server saturation, tools1 "
    "R2-P1) — a legitimate empty recall (no error diag) is not "
    "retried; the stage "
    "barrier waits for this "
    "dataset's improve receipt (pipeline-runs operation succeeded "
    "after the sync submit) + dataset status COMPLETED stable for "
    "settle_s + health + no live writers of this family (no global "
    "proxy-quiet condition, no canary search; a re-sync flush only "
    "when the receipt is missing, never while processing; a "
    "transient sync failure — hook_failed, a drain_error diag or "
    "incomplete_drain — "
    "repeats the sync with backoff, at most once per 60s, until the "
    "barrier budget is exhausted instead of the once-per-signature "
    "flush, while a successful sync is not retried); "
    "extraction runs inside the Cognee server beyond memroi "
    "GenerationGate (counted via the metering proxy gateway route, "
    "BudgetGuard.reserve per capture + record_cost settle; proxy "
    "counters settle telescopically run-wide from the "
    "pre-preflight baseline0; metered-zero judged run-wide); "
    "budget/barrier for this arm only, raised by owner decision: "
    "the scenario budget cap is $10 because the tools cognify "
    "projection ($6.5, range 5.2-9.4) does not fit the canonical "
    "$3.0 cap, and the stage barrier is 2400s with 90s per turn "
    "because the posttooluse smoke hit the 600s barrier on I1-P2 "
    "while its improve extraction was still running under "
    "cross-family contention (measured wall for the full tools "
    "run at barrier 2400/90: 45-75 min at workers=12)"
)

COGNEE_INGEST_FORMAT = (
    "plugin-hook: SessionStart+UserPromptSubmit(lookup discarded + "
    "prompt store)+PostToolUse(detached per completed tool pair, "
    "source order)+Stop(per-round detached session QA store) "
    "seeding, barrier sync via manual sync-session-to-graph "
    "(improve submit, case C); probe-fork recall-only "
    "SessionStart+UserPromptSubmit lookup (no store, no Stop)"
)

_BARRIER_REAP_SLICE_S = 2.0
_TERMINAL_RUN_OUTCOMES = frozenset(
    {"succeeded", "errored", "failed", "cancelled", "error"}
)
# Transient barrier-sync failures (tools1 I1-P2: the sync hook timed
# out / drain errored under server saturation while the dataset
# signature stayed stale-COMPLETED): re-submit the sync with backoff
# until the barrier budget runs out instead of the once-per-
# signature flush. A successful sync (reason "") is never retried.
_HOOK_FAILED_RESYNC_BACKOFF_S = 60.0
_SYNC_RETRYABLE_REASONS = frozenset({"hook_failed", "drain_error", "incomplete_drain"})
# Fork-recall lookup retries (tools1 R2-P1: graph-scope read deadline
# exhausted -> recall_error diag, hit minutes later): retry the
# lookup hook only on an error diag, never on a legitimate empty
# recall. Each attempt is its own hook subprocess bounded by
# limits.hook_timeout_s.
_RECALL_ERROR_RETRY_BACKOFFS_S = (5.0, 15.0)

_TELESCOPE_SETTLED_KEYS: dict[str, str] = {
    "llm_calls": "cognee_settled_llm_calls",
    "llm_prompt_tokens": "cognee_settled_llm_prompt_tokens",
    "llm_completion_tokens": "cognee_settled_llm_completion_tokens",
    "llm_cached_tokens": "cognee_settled_llm_cached_tokens",
    "llm_cost_usd": "cognee_settled_llm_cost_usd",
    "embedding_calls": "cognee_settled_embedding_calls",
    "embedding_tokens": "cognee_settled_embedding_tokens",
}

_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_RECALL_PREAMBLE_MARKER = "Relevant context from this session's memory:"
_SECTION_HEADER_RE = re.compile(r"^=== .* ===$", re.MULTILINE)
_ENTRY_TAG_RE = re.compile(
    r"^\[(?:cognee-memory|agent-guidance|code-graph|trace)\][^\n]*$", re.MULTILINE
)
_MARK_LINE_RE = re.compile(r"^\[([^\]]+)\]\s*$", re.MULTILINE)

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "image",
        "plugin",
        "service",
        "llm",
        "embedding",
        "reranker",
        "cognify",
        "recall",
        "limits",
    }
)
_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_PLUGIN_KEYS = frozenset(
    {
        "root",
        "package",
        "version",
        "commit",
        "tarball_sha256",
        "plugin_json_sha256",
        "hooks_json_sha256",
        "entrypoints",
        "entrypoint_sha256",
        "runtime",
    }
)
_ENTRYPOINT_KEYS = frozenset(
    {
        "session_start",
        "user_prompt_submit",
        "user_prompt_store",
        "stop",
        "stop_send_unit",
        "stop_credits_refresh",
        "sync",
        "hook_runner",
    }
)
_SERVICE_KEYS = frozenset({"port", "timezone"})
_LLM_KEYS = frozenset(
    {
        "model",
        "base_url",
        "temperature",
        "api_key_env",
        "api_key_token_file",
        "max_concurrent",
    }
)
_EMBEDDING_KEYS = frozenset(
    {
        "upstream_base_url",
        "model",
        "dimensions",
        "max_input_tokens",
        "api_key_env",
        "api_key_token_file",
    }
)
_RERANKER_KEYS = frozenset({"mode"})
_COGNIFY_KEYS = frozenset({"mode", "dataset_queue_max_concurrent"})
_RECALL_KEYS = frozenset({"search_type", "only_context", "top_k"})
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_probe",
        "max_rounds_per_run",
        "hook_timeout_s",
        "capture_timeout_s",
        "async_timeout_s",
        "barrier_timeout_s",
        "barrier_turn_allowance_s",
        "poll_interval_s",
        "settle_s",
        "startup_timeout_s",
    }
)

_HOOK_TO_ENTRYPOINT = {
    "SessionStart": "session_start",
    "UserPromptSubmitLookup": "user_prompt_submit",
    "UserPromptSubmitStore": "user_prompt_store",
    # PostToolUse and Stop are the same pinned script
    # (scripts/store-to-session.py): hooks.json registers it without
    # flags for PostToolUse and with --stop for Stop, and the script
    # branches on argv alone. No separate config entrypoint exists.
    "PostToolUse": "stop",
    "Stop": "stop",
    "StopSendUnit": "stop_send_unit",
    "StopCreditsRefresh": "stop_credits_refresh",
    "Sync": "sync",
}

# Plugin-native capture caps (scripts/store-user-prompt.py MAX_TEXT=4000
# chars; scripts/store-to-session.py _MAX_ASSISTANT_BYTES=8000).
_PROMPT_CAP_CHARS = 4000
_ASSISTANT_CAP_BYTES = 8000
_UPSTREAM_USER_EMAIL = "default_user@example.com"


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise SessionActionError(f"cognee config: unknown keys in {label}: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise SessionActionError(f"cognee config: '{key}' must be an object")
    return value


def _no_placeholder(value: Any, label: str) -> None:
    if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
        raise SessionActionError(
            f"cognee config: {label} still holds a placeholder: {value!r}"
        )


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(f"cognee config: {label} must be a non-empty string")
    _no_placeholder(value, label)
    return value


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"cognee config: {label} must be a non-empty string or null"
        )
    return value


def _require_absolute_path(value: str, label: str) -> str:
    if not Path(value).expanduser().is_absolute():
        raise SessionActionError(
            f"cognee config: {label} must be an absolute path, got {value!r}"
        )
    return value


def _token_file_ref(value: Any, label: str) -> str | None:
    resolved = _optional_name(value, label)
    return _require_absolute_path(resolved, label) if resolved is not None else None


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SessionActionError(f"cognee config: {label} must be a positive integer")
    return value


def _non_negative_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) < 0
    ):
        raise SessionActionError(f"cognee config: {label} must be a number >= 0")
    return float(value)


def _positive_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) <= 0
    ):
        raise SessionActionError(f"cognee config: {label} must be > 0")
    return float(value)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.fullmatch(text):
        raise SessionActionError(f"cognee config: {label} must be a 64-hex sha256")
    return text


def _digest_ref(value: Any, label: str) -> str:
    text = _required_string(value, label)
    core = text[len("sha256:") :] if text.startswith("sha256:") else text
    _sha256_value(core, label)
    return f"sha256:{core}"


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env wins, else token file).

    Values stay in memory only; callers must never log or persist them.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SessionActionError(
                f"cognee config: {label} token file is not readable: {path}"
            ) from exc
        if value:
            return value
        raise SessionActionError(f"cognee config: {label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise SessionActionError(
        f"cognee config: {label} credential is not available (expected env {expected})"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cognee_dataset_name(run_token: str, scenario_id: str) -> str:
    """Deterministic per-family dataset name (server + backend agree)."""

    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(scenario_id))
    return f"memroi-cog-{run_token}-{safe}"


@dataclass(frozen=True)
class CogneeLimits:
    max_rounds_per_probe: int
    max_rounds_per_run: int
    hook_timeout_s: float
    capture_timeout_s: float
    async_timeout_s: float
    barrier_timeout_s: float
    barrier_turn_allowance_s: float
    poll_interval_s: float
    settle_s: float
    startup_timeout_s: float


@dataclass(frozen=True)
class ResolvedCogneeConfig:
    image_name: str
    image_tag: str
    image_digest: str
    plugin_root: str
    plugin_package: str
    plugin_version: str
    plugin_commit: str
    tarball_sha256: str
    plugin_json_sha256: str
    hooks_json_sha256: str
    entrypoints: dict[str, str]
    entrypoint_sha256: dict[str, str]
    runtime: str
    service_port: int
    timezone: str
    llm_model: str
    llm_base_url: str
    llm_temperature: float
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    llm_max_concurrent: int
    embedding_upstream_base_url: str
    embedding_model: str
    embedding_dimensions: int
    embedding_max_input_tokens: int
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    reranker_mode: str
    cognify_mode: str
    dataset_queue_max_concurrent: int
    recall_search_type: str
    recall_only_context: bool
    recall_top_k: int
    limits: CogneeLimits

    def resolved_entrypoint_path(self, key: str) -> Path:
        return Path(self.plugin_root).expanduser() / self.entrypoints[key]

    def resolved_tarball_path(self) -> Path:
        return Path(self.plugin_root).expanduser() / "cognee-codex-plugin.tar.gz"

    def resolved_plugin_json_path(self) -> Path:
        return Path(self.plugin_root).expanduser() / ".codex-plugin" / "plugin.json"

    def resolved_hooks_json_path(self) -> Path:
        return Path(self.plugin_root).expanduser() / "hooks.json"

    def resolved_runtime_path(self) -> Path:
        return Path(self.runtime).expanduser()

    @property
    def image_ref(self) -> str:
        return f"{self.image_name}:{self.image_tag}@{self.image_digest}"

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "image": {
                "name": self.image_name,
                "tag": self.image_tag,
                "digest": self.image_digest,
            },
            "plugin": {
                "root": self.plugin_root,
                "package": self.plugin_package,
                "version": self.plugin_version,
                "commit": self.plugin_commit,
                "tarball_sha256": self.tarball_sha256,
                "plugin_json_sha256": self.plugin_json_sha256,
                "hooks_json_sha256": self.hooks_json_sha256,
                "entrypoints": dict(self.entrypoints),
                "entrypoint_sha256": dict(self.entrypoint_sha256),
                "runtime": self.runtime,
            },
            "service": {"port": self.service_port, "timezone": self.timezone},
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "temperature": self.llm_temperature,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
                "max_concurrent": self.llm_max_concurrent,
            },
            "embedding": {
                "upstream_base_url": self.embedding_upstream_base_url,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "max_input_tokens": self.embedding_max_input_tokens,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
            },
            "reranker": {"mode": self.reranker_mode},
            "cognify": {
                "mode": self.cognify_mode,
                "dataset_queue_max_concurrent": self.dataset_queue_max_concurrent,
            },
            "recall": {
                "search_type": self.recall_search_type,
                "only_context": self.recall_only_context,
                "top_k": self.recall_top_k,
            },
            "limits": {
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "capture_timeout_s": self.limits.capture_timeout_s,
                "async_timeout_s": self.limits.async_timeout_s,
                "barrier_timeout_s": self.limits.barrier_timeout_s,
                "barrier_turn_allowance_s": self.limits.barrier_turn_allowance_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "settle_s": self.limits.settle_s,
                "startup_timeout_s": self.limits.startup_timeout_s,
            },
        }


def validate_cognee_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
) -> ResolvedCogneeConfig:
    """Validate the cognee template strictly; inherit run model/url."""

    if not isinstance(raw, Mapping):
        raise SessionActionError("cognee config: expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise SessionActionError(f"cognee config: {exc}") from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise SessionActionError("cognee config: schema_version must be 1")

    image = _section(raw, "image")
    _check_keys(image, _IMAGE_KEYS, "image")
    image_name = _required_string(image.get("name"), "image.name")
    image_tag = _required_string(image.get("tag"), "image.tag")
    if image_tag == "latest" or "latest" in image_tag:
        raise SessionActionError(
            "cognee config: image.tag must be a pinned version, not latest"
        )
    image_digest = _digest_ref(image.get("digest"), "image.digest")

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _require_absolute_path(
        _required_string(plugin.get("root"), "plugin.root"), "plugin.root"
    )
    plugin_package = _required_string(plugin.get("package"), "plugin.package")
    plugin_version = _required_string(plugin.get("version"), "plugin.version")
    plugin_commit = _required_string(plugin.get("commit"), "plugin.commit")
    if not _COMMIT_RE.fullmatch(plugin_commit):
        raise SessionActionError(
            "cognee config: plugin.commit must be a 40-hex git commit"
        )
    tarball_sha = _sha256_value(plugin.get("tarball_sha256"), "plugin.tarball_sha256")
    plugin_json_sha = _sha256_value(
        plugin.get("plugin_json_sha256"), "plugin.plugin_json_sha256"
    )
    hooks_sha = _sha256_value(
        plugin.get("hooks_json_sha256"), "plugin.hooks_json_sha256"
    )
    entrypoints_raw = _section(plugin, "entrypoints")
    _check_keys(entrypoints_raw, _ENTRYPOINT_KEYS, "plugin.entrypoints")
    entrypoint_sha_raw = _section(plugin, "entrypoint_sha256")
    _check_keys(entrypoint_sha_raw, _ENTRYPOINT_KEYS, "plugin.entrypoint_sha256")
    root_path = Path(plugin_root).expanduser()
    entrypoints: dict[str, str] = {}
    entrypoint_sha256: dict[str, str] = {}
    for key in sorted(_ENTRYPOINT_KEYS):
        rel = _required_string(entrypoints_raw.get(key), f"plugin.entrypoints.{key}")
        resolved = (root_path / rel).resolve()
        if not resolved.is_relative_to(root_path.resolve()):
            raise SessionActionError(
                f"cognee config: plugin.entrypoints.{key} escapes plugin.root"
            )
        entrypoints[key] = rel
        entrypoint_sha256[key] = _sha256_value(
            entrypoint_sha_raw.get(key), f"plugin.entrypoint_sha256.{key}"
        )
    runtime = _require_absolute_path(
        _required_string(plugin.get("runtime"), "plugin.runtime"), "plugin.runtime"
    )

    service = _section(raw, "service")
    _check_keys(service, _SERVICE_KEYS, "service")
    service_port = _positive_int(service.get("port"), "service.port")
    timezone_name = _required_string(service.get("timezone"), "service.timezone")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    llm_model = llm.get("model")
    if llm_model is None:
        if not run_model:
            raise SessionActionError(
                "cognee config: llm.model is null and no run model to inherit"
            )
        llm_model = run_model
    llm_model = _required_string(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise SessionActionError(
                "cognee config: llm.base_url is null and no run base_url to inherit"
            )
        llm_base_url = run_base_url
    llm_base_url = _required_string(llm_base_url, "llm.base_url")
    llm_temperature = _non_negative_float(
        llm.get("temperature", 0.0), "llm.temperature"
    )
    llm_key_env = _optional_name(llm.get("api_key_env"), "llm.api_key_env")
    llm_key_file = _token_file_ref(
        llm.get("api_key_token_file"), "llm.api_key_token_file"
    )
    if not llm_key_env and not llm_key_file:
        raise SessionActionError(
            "cognee config: llm credential reference is required (api_key_env or api_key_token_file)"
        )
    llm_max_concurrent = _positive_int(llm.get("max_concurrent"), "llm.max_concurrent")

    embedding = _section(raw, "embedding")
    _check_keys(embedding, _EMBEDDING_KEYS, "embedding")
    emb_base = _required_string(
        embedding.get("upstream_base_url"), "embedding.upstream_base_url"
    )
    emb_model = _required_string(embedding.get("model"), "embedding.model")
    emb_dims = _positive_int(embedding.get("dimensions"), "embedding.dimensions")
    if emb_dims != 2048:
        raise SessionActionError(
            "cognee config: embedding.dimensions must be 2048 "
            "(pinned Nemotron model parity with the other arms; a silent "
            "fall-back to the keyless 1024d embedder is a NO-GO)"
        )
    emb_max_input = _positive_int(
        embedding.get("max_input_tokens"), "embedding.max_input_tokens"
    )
    emb_key_env = _optional_name(embedding.get("api_key_env"), "embedding.api_key_env")
    emb_key_file = _token_file_ref(
        embedding.get("api_key_token_file"), "embedding.api_key_token_file"
    )
    if not emb_key_env and not emb_key_file:
        raise SessionActionError(
            "cognee config: embedding credential reference is required "
            "(api_key_env or api_key_token_file)"
        )

    reranker = _section(raw, "reranker")
    _check_keys(reranker, _RERANKER_KEYS, "reranker")
    reranker_mode = _required_string(reranker.get("mode"), "reranker.mode")
    if reranker_mode != "none_on_pin":
        raise SessionActionError(
            "cognee config: reranker.mode must be 'none_on_pin' (the pinned "
            "server has no reranker provider; a local reranker model would "
            "be a second model copy in the contour)"
        )

    cognify = _section(raw, "cognify")
    _check_keys(cognify, _COGNIFY_KEYS, "cognify")
    cognify_mode = _required_string(cognify.get("mode"), "cognify.mode")
    if cognify_mode != "C":
        raise SessionActionError(
            "cognee config: cognify.mode must be 'C' (phase-0 G1 measured "
            "delayed cognify through the session improve bridge)"
        )
    queue_max = _positive_int(
        cognify.get("dataset_queue_max_concurrent"),
        "cognify.dataset_queue_max_concurrent",
    )

    recall_cfg = _section(raw, "recall")
    _check_keys(recall_cfg, _RECALL_KEYS, "recall")
    search_type = _required_string(recall_cfg.get("search_type"), "recall.search_type")
    if search_type != "HYBRID_COMPLETION":
        raise SessionActionError(
            "cognee config: recall.search_type must be 'HYBRID_COMPLETION' "
            "(the plugin lookup hook's graph scope; phase-0 G5)"
        )
    only_context = recall_cfg.get("only_context")
    if only_context is not True:
        raise SessionActionError(
            "cognee config: recall.only_context must be true (the plugin "
            "lookup is only-context; a generated completion would be "
            "incomparable and would double-charge)"
        )
    recall_top_k = _positive_int(recall_cfg.get("top_k"), "recall.top_k")

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = CogneeLimits(
        max_rounds_per_probe=_positive_int(
            limits_raw.get("max_rounds_per_probe"), "limits.max_rounds_per_probe"
        ),
        max_rounds_per_run=_positive_int(
            limits_raw.get("max_rounds_per_run"), "limits.max_rounds_per_run"
        ),
        hook_timeout_s=_positive_float(
            limits_raw.get("hook_timeout_s"), "limits.hook_timeout_s"
        ),
        capture_timeout_s=_positive_float(
            limits_raw.get("capture_timeout_s"), "limits.capture_timeout_s"
        ),
        async_timeout_s=_positive_float(
            limits_raw.get("async_timeout_s"), "limits.async_timeout_s"
        ),
        barrier_timeout_s=_positive_float(
            limits_raw.get("barrier_timeout_s"), "limits.barrier_timeout_s"
        ),
        barrier_turn_allowance_s=_positive_float(
            limits_raw.get("barrier_turn_allowance_s"),
            "limits.barrier_turn_allowance_s",
        ),
        poll_interval_s=_positive_float(
            limits_raw.get("poll_interval_s"), "limits.poll_interval_s"
        ),
        settle_s=_non_negative_float(limits_raw.get("settle_s"), "limits.settle_s"),
        startup_timeout_s=_positive_float(
            limits_raw.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
    )

    return ResolvedCogneeConfig(
        image_name=image_name,
        image_tag=image_tag,
        image_digest=image_digest,
        plugin_root=plugin_root,
        plugin_package=plugin_package,
        plugin_version=plugin_version,
        plugin_commit=plugin_commit,
        tarball_sha256=tarball_sha,
        plugin_json_sha256=plugin_json_sha,
        hooks_json_sha256=hooks_sha,
        entrypoints=entrypoints,
        entrypoint_sha256=entrypoint_sha256,
        runtime=runtime,
        service_port=service_port,
        timezone=timezone_name,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_temperature=llm_temperature,
        llm_api_key_env=llm_key_env,
        llm_api_key_token_file=llm_key_file,
        llm_max_concurrent=llm_max_concurrent,
        embedding_upstream_base_url=emb_base,
        embedding_model=emb_model,
        embedding_dimensions=emb_dims,
        embedding_max_input_tokens=emb_max_input,
        embedding_api_key_env=emb_key_env,
        embedding_api_key_token_file=emb_key_file,
        reranker_mode=reranker_mode,
        cognify_mode=cognify_mode,
        dataset_queue_max_concurrent=queue_max,
        recall_search_type=search_type,
        recall_only_context=bool(only_context),
        recall_top_k=recall_top_k,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# Evidence post-filter, tool-pair extraction + recall shaping
# ---------------------------------------------------------------------------


def filter_evidence_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Keep what native Codex hooks can see in the evidence transcript.

    The plugin hooks read only payloads, but the harness still writes
    the evidence transcript as run evidence: session_meta, user
    texts, the final assistant text (event + response twins) and the
    tool records (``FunctionCall``/``FunctionCallOutput`` events and
    ``function_call``/``function_call_output`` responses) in source
    order — those are exactly the events fed via PostToolUse.
    Commentary assistant twins are dropped and counted (no native
    hook carries intermediate commentary); system records never
    reach the renderer.
    """

    kept: list[dict[str, Any]] = []
    dropped_commentary = 0
    for record in records:
        rec = dict(record)
        rec_type = rec.get("type")
        payload = rec.get("payload") if isinstance(rec.get("payload"), Mapping) else {}
        if rec_type == "session_meta":
            kept.append(rec)
        elif rec_type == "event_msg":
            item = (
                payload.get("item") if isinstance(payload.get("item"), Mapping) else {}
            )
            item_type = item.get("type")
            if item_type == "UserMessage":
                kept.append(rec)
            elif item_type == "AgentMessage":
                if item.get("phase") == "final_answer":
                    kept.append(rec)
                else:
                    dropped_commentary += 1
            elif item_type in ("FunctionCall", "FunctionCallOutput"):
                kept.append(rec)
        elif rec_type == "response_item":
            payload_type = payload.get("type")
            if payload_type == "message":
                role = payload.get("role")
                if role == "user":
                    kept.append(rec)
                elif role == "assistant" and payload.get("phase") == "final_answer":
                    kept.append(rec)
            elif payload_type in ("function_call", "function_call_output"):
                kept.append(rec)
    return kept, dropped_commentary


# Legacy name kept for import compatibility; the contract is no
# longer dialogue-only (tool rows are kept, see above).
filter_dialogue_records = filter_evidence_records


def _normalize_tool_input(arguments: Any) -> Any:
    """Tool input as the plugin expects it: dict for object arguments.

    ``tool_call_parts`` already JSON-parses string arguments when
    possible; a mapping is copied, anything else (unparseable string,
    list, scalar) passes through as-is — the plugin's non-dict branch
    stores it as ``{"value": truncated}`` exactly as a native
    non-object tool_input would be stored.
    """

    if isinstance(arguments, Mapping):
        return dict(arguments)
    return arguments


def _extract_tool_events(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Completed tool pairs of a segment, in result (completion) order.

    Walks the source messages once: assistant ``tool_calls`` register
    pending calls by id (both ``function.{name,arguments}`` and direct
    ``{name,arguments|input}`` shapes, via the shared
    ``tool_call_parts``); a ``role=tool`` message whose
    ``tool_call_id`` matches a pending call emits one PostToolUse
    event at that moment. Orphan results (no pending call) and calls
    still pending at segment end are **not** emitted — natively no
    completed PostToolUse moment exists for them — and are returned
    as honest dropped counts ``(events, orphan_results,
    calls_without_result)``.
    """

    pending: dict[str, tuple[str, Any]] = {}
    events: list[dict[str, Any]] = []
    orphan_results = 0
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "")
        if role == "assistant":
            for call_id, name, arguments in tool_call_parts(message):
                if call_id:
                    pending[call_id] = (name, arguments)
        elif role == "tool":
            result_id = tool_result_id(message)
            call = pending.pop(result_id, None) if result_id else None
            if call is None:
                orphan_results += 1
                continue
            name, arguments = call
            events.append(
                {
                    "tool_name": name,
                    "tool_input": _normalize_tool_input(arguments),
                    "tool_response": as_text(message.get("content")),
                }
            )
    return events, orphan_results, len(pending)


def _extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
    value = result.get("additionalContext")
    return value if isinstance(value, str) else ""


def _split_cognee_recall(additional_context: str) -> tuple[str, str]:
    """(preamble, body) of the plugin lookup output.

    The preamble is everything up to and including the
    ``Relevant context from this session's memory:`` line: the status
    line, the memory header and the credit instruction. Real Codex
    injects it with the body, so the arm keeps it as shipped. Without
    the marker the whole text is body.
    """

    text = additional_context or ""
    marker_at = text.find(_RECALL_PREAMBLE_MARKER)
    if marker_at < 0:
        return "", text
    newline = text.find("\n", marker_at)
    if newline < 0:
        return text.strip(), ""
    return text[:newline].strip(), text[newline + 1 :]


def _cognee_recall_preamble(additional_context: str) -> str:
    return _split_cognee_recall(additional_context)[0]


def _cognee_recall_items(
    additional_context: str, *, own_dataset: str
) -> tuple[list[str], int]:
    """Split the plugin lookup body into injection items, text kept whole.

    The body (after the preamble, see ``_split_cognee_recall``) is cut
    into items at its structure lines: ``=== ... ===`` section headers,
    entry tags (``[cognee-memory]`` ...) and ``[<mark>]`` lines
    (``[dataset <name>]`` for graph passages). A run of consecutive
    structure lines opens one item, so headers, tags and marks stay
    in the text with the passage they introduce; the preamble tells
    the agent the items are tagged that way. Returns the item texts
    and the count of marks naming a dataset other than this family's
    (foreign visibility, must stay 0).
    """

    _preamble, body = _split_cognee_recall(additional_context)
    if not body.strip():
        return [], 0
    foreign = 0
    items: list[str] = []
    current: list[str] = []
    previous_structural = False
    for line in body.splitlines():
        stripped = line.strip()
        is_header = bool(_SECTION_HEADER_RE.fullmatch(stripped))
        is_tag = bool(_ENTRY_TAG_RE.fullmatch(stripped))
        mark = _MARK_LINE_RE.fullmatch(stripped)
        structural = is_header or is_tag or mark is not None
        if mark is not None:
            inner = mark.group(1).strip()
            if inner.startswith("dataset "):
                tag_name = inner[len("dataset ") :].strip()
                if tag_name and tag_name != own_dataset:
                    foreign += 1
        if structural and not previous_structural and current:
            text = "\n".join(current).strip()
            if text:
                items.append(text)
            current = []
        current.append(line)
        if stripped:
            previous_structural = structural
    text = "\n".join(current).strip()
    if text:
        items.append(text)
    return items, foreign


def _parse_run_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

HookRunner = Callable[..., Any]


class _CompletedHandle:
    """Handle wrapping an already-finished synchronous hook result."""

    def __init__(self, exit_code: int, stdout: str = "", stderr: str = "") -> None:
        self._exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr

    def poll(self) -> int:
        return self._exit_code

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return self._exit_code


def _subprocess_hook_runner(
    argv: Sequence[str],
    payload_text: str,
    *,
    timeout: float,
    cwd: Path | None,
    env: Mapping[str, str],
    detached: bool = False,
) -> Any:
    """Sync hooks run to completion; detached hooks spawn and return."""

    if detached:
        del timeout  # reap/barrier owns the wait budget
        process = subprocess.Popen(
            [str(item) for item in argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env),
            shell=False,
        )
        if process.stdin is not None:
            process.stdin.write(payload_text)
            process.stdin.close()
        return process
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
    rounds_claimed: int = 0
    captures: int = 0
    capture_missing: int = 0
    segments_incomplete: int = 0
    dropped_tool_messages: int = 0
    dropped_intermediate_assistant: int = 0
    dropped_system_messages: int = 0
    prompt_truncated: int = 0
    assistant_truncated: int = 0
    tool_fed: int = 0
    tool_stored: int = 0
    tool_buffered: int = 0
    tool_dropped_by_policy: int = 0
    tool_orphan_results: int = 0
    tool_calls_without_result: int = 0
    seed_recall_calls: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    recall_calls: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    metering_complete: bool = False
    cap_exceeded: bool = False
    flush_calls: int = 0
    dataset_completed_last: bool = False
    missing_receipts_last: bool = False
    foreign_datasets_observed: int = 0


_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_intermediate_assistant",
    "dropped_system_messages",
    "prompt_truncated",
    "assistant_truncated",
    "tool_fed",
    "tool_stored",
    "tool_buffered",
    "tool_dropped_by_policy",
    "tool_orphan_results",
    "tool_calls_without_result",
    "seed_recall_calls",
    "hook_calls",
    "hook_failures",
    "recall_calls",
    "search_calls",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "embedding_calls",
    "embedding_tokens",
    "flush_calls",
    "foreign_datasets_observed",
)


class CogneeBackend:
    """Per-family Cognee backend over the plugin hook subprocesses.

    Retention invariant: ``close()`` retention follows the global
    ``KEEP_STORE_DEFAULT`` constant (``harness/run_retention.py``);
    with the shipped ``"always"`` policy the family directory
    (transcript, seed/fork homes, plugin state) is preserved as run
    evidence after every run.
    """

    name = "cognee"

    def __init__(
        self,
        resolved_config: ResolvedCogneeConfig,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int | None,
        top_k: int,
        server: Any,
        hook_runner: HookRunner | None = None,
        run_token: str | None = None,
        run_counter: dict[str, Any] | None = None,
        run_lock: threading.Lock | None = None,
        guard: BudgetGuard | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if (budget_tokens is not None and budget_tokens <= 0) or top_k <= 0:
            raise SessionActionError("cognee backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("cognee backend requires a scenario_id")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.top_k = int(top_k)
        self.server = server
        self._hook_runner = hook_runner
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter: dict[str, Any] = (
            run_counter if run_counter is not None else {"rounds": 0}
        )
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        with self._run_lock:
            self._ensure_telescope_baseline_locked()
        self.guard = guard
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        self._stats = _Counters()
        self._error: BaseException | None = None
        self._prepared = False
        self._closed = False
        self.hook_records: list[dict[str, Any]] = []
        self._fork_seq = 0
        self._ts_base: float | None = None
        self._ts_tick = 0.0
        # Real-time clock (corpus timestamps): start of the family's
        # history and the last real row written, so host rows never go
        # back in time and never use the benchmark run's wall clock.
        self._history_start: float | None = None
        self._history_floor: float | None = None
        self._diag_offsets: dict[str, int] = {}
        self._tool_diag_offset = 0
        self._pending_async: list[Any] = []

    # -- paths / ids ---------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.scenario_id)
        return self.workdir / f"{safe}-{self.run_token}"

    @property
    def _seed_home(self) -> Path:
        return self.family_dir / "home_seed"

    @property
    def _fork_home(self) -> Path:
        return self.family_dir / "home_fork"

    @property
    def _seed_tmp(self) -> Path:
        return self.family_dir / "tmp_seed"

    @property
    def _fork_tmp(self) -> Path:
        return self.family_dir / "tmp_fork"

    @property
    def _cwd(self) -> Path:
        return self.family_dir / "cwd"

    @property
    def _transcript_path(self) -> Path:
        return self.family_dir / "transcript.jsonl"

    @property
    def dataset_name(self) -> str:
        return cognee_dataset_name(self.run_token, self.scenario_id)

    def _seed_session_id(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.scenario_id)
        return f"memroi-cog-{safe}-{self.run_token}-seed"

    def _next_ts(self) -> float:
        if self._ts_base is None:
            self._ts_base = (
                self._history_start
                if self._history_start is not None
                else time.time()
            )
        value = self._ts_base + self._ts_tick
        self._ts_tick += 1.0
        if self._history_floor is not None and value <= self._history_floor:
            value = self._history_floor + REAL_TIME_STEP
            self._history_floor = value
        return value

    def _api_url(self) -> str:
        base = getattr(self.server, "base_url", None)
        if callable(base):
            base = base()
        if not base:
            raise SessionActionError("cognee backend: server exposes no base_url")
        return str(base).rstrip("/")

    def _auth_password(self) -> str:
        value = getattr(self.server, "auth_password", None)
        if callable(value):
            value = value()
        return str(value or "")

    # -- plugin home -----------------------------------------------------------

    def _write_home(self, home: Path) -> None:
        hooks_path = home / ".codex" / "hooks.json"
        hooks_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pinned_hooks = self.config.resolved_hooks_json_path().read_text(
            encoding="utf-8"
        )
        rendered = pinned_hooks.replace("${PLUGIN_ROOT}", self.config.plugin_root)
        hooks_path.write_text(rendered, encoding="utf-8")
        try:
            os.chmod(hooks_path, 0o600)
        except OSError:
            pass

    # -- prepare ---------------------------------------------------------------

    def _check_pin(self, path: Path, expected: str, label: str) -> None:
        if not path.is_file():
            raise SessionActionError(f"cognee: {label} is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"cognee: {label} sha256 mismatch (template {expected}, actual {actual}): {path}"
            )

    def prepare(self) -> None:
        """Verify pins, write seed home + transcript, SessionStart once.

        Pin/interpreter problems are configuration errors
        (``SessionActionError``) so the runner aborts before probes
        instead of emitting per-probe ``memory_error`` traces.
        """

        if self._prepared:
            return
        root = Path(self.config.plugin_root).expanduser()
        for key in sorted(_ENTRYPOINT_KEYS):
            self._check_pin(
                self.config.resolved_entrypoint_path(key),
                self.config.entrypoint_sha256[key],
                f"plugin entrypoint {key}",
            )
        self._check_pin(
            self.config.resolved_plugin_json_path(),
            self.config.plugin_json_sha256,
            "plugin.json",
        )
        self._check_pin(
            self.config.resolved_hooks_json_path(),
            self.config.hooks_json_sha256,
            "hooks.json",
        )
        self._check_pin(
            self.config.resolved_tarball_path(),
            self.config.tarball_sha256,
            "plugin tarball",
        )
        runtime_bin = self.config.resolved_runtime_path()
        if not runtime_bin.is_file():
            raise SessionActionError(
                f"cognee: python runtime is missing: {runtime_bin}"
            )
        self.family_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._seed_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._fork_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._write_home(self._seed_home)
        transcript = self._transcript_path
        if not transcript.exists():
            meta = session_meta_record(
                self._seed_session_id(),
                timestamp=self._next_ts(),
                cwd=str(self._cwd),
            )
            transcript.write_text(
                json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            try:
                os.chmod(transcript, 0o600)
            except OSError:
                pass
        self._prepared = True
        self._call_hook_result(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": self._seed_session_id(),
                "source": "startup",
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
            tmp=self._seed_tmp,
            session_key=self._seed_session_id(),
            timeout=self.config.limits.hook_timeout_s,
        )

    # -- hook subprocess ---------------------------------------------------------

    def _hook_env(self, home: Path, tmp: Path, session_key: str) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "TMPDIR": str(tmp),
            "TZ": "UTC",
            "COGNEE_BASE_URL": self._api_url(),
            "COGNEE_MANAGED_ENDPOINT": "true",
            "COGNEE_CODEX_BACKEND": "cloud",
            "COGNEE_PLUGIN_DATASET": self.dataset_name,
            "COGNEE_PLUGIN_IDENTITY": "false",
            "COGNEE_SHARED_AGENT_MEMORY": "false",
            "COGNEE_PLUGIN_RECALL_MODE": "pinned",
            "COGNEE_IDLE_DISABLED": "true",
            "COGNEE_AUTO_IMPROVE_EVERY": "0",
            "COGNEE_RECALL_BUDGET": "60",
            "COGNEE_USER_EMAIL": _UPSTREAM_USER_EMAIL,
            "COGNEE_SESSION_KEY": session_key,
        }
        password = self._auth_password()
        if password:
            env["COGNEE_USER_PASSWORD"] = password
        for key, value in os.environ.items():
            if key.startswith("FAKE_COGNEE_"):
                env[key] = value
        return env

    def _argv_for(self, event: str, *, args: Sequence[str] = ()) -> list[str]:
        key = _HOOK_TO_ENTRYPOINT[event]
        return [
            str(self.config.resolved_runtime_path()),
            str(self.config.resolved_entrypoint_path("hook_runner")),
            str(self.config.resolved_entrypoint_path(key)),
            *[str(item) for item in args],
        ]

    def _run_hook_argv(
        self,
        argv: list[str],
        payload_text: str,
        *,
        timeout: float,
        home: Path,
        tmp: Path,
        session_key: str,
        detached: bool = False,
    ) -> Any:
        runner = self._hook_runner or _subprocess_hook_runner
        return runner(
            argv,
            payload_text,
            timeout=timeout,
            cwd=self._cwd,
            env=self._hook_env(home, tmp, session_key),
            detached=detached,
        )

    def _spawn_async_hook(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        tmp: Path,
        session_key: str,
        args: Sequence[str] = (),
        timeout: float | None = None,
    ) -> bool:
        """Launch a detached hook process without waiting for it to finish."""

        argv = self._argv_for(event, args=args)
        payload_text = json.dumps(payload, ensure_ascii=False)
        effective_timeout = (
            float(timeout)
            if timeout is not None
            else self.config.limits.async_timeout_s
        )
        self._stats.hook_calls += 1
        started = time.perf_counter()
        try:
            result = self._run_hook_argv(
                argv,
                payload_text,
                timeout=effective_timeout,
                home=home,
                tmp=tmp,
                session_key=session_key,
                detached=True,
            )
        except Exception:
            self._stats.hook_failures += 1
            self.hook_records.append(
                {
                    "event": event,
                    "args": list(args),
                    "detached": True,
                    "payload_digest": hashlib.sha256(
                        payload_text.encode("utf-8")
                    ).hexdigest(),
                    "stdout_digest": hashlib.sha256(b"").hexdigest(),
                    "exit_code": None,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
                }
            )
            return False
        self.hook_records.append(
            {
                "event": event,
                "args": list(args),
                "detached": True,
                "payload_digest": hashlib.sha256(
                    payload_text.encode("utf-8")
                ).hexdigest(),
                "stdout_digest": hashlib.sha256(b"").hexdigest(),
                "exit_code": None,
                "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }
        )
        if isinstance(result, tuple):
            exit_code = int(result[0]) if result else 0
            self._pending_async.append(
                _CompletedHandle(exit_code, str(result[1]) if len(result) > 1 else "")
            )
            if exit_code != 0:
                self._stats.hook_failures += 1
                return False
            return True
        self._pending_async.append(result)
        return True

    def _reap_async(
        self, deadline: float | None = None, *, slice_s: float = _BARRIER_REAP_SLICE_S
    ) -> int:
        """One bounded reap slice over tracked detached handles."""

        remaining: list[Any] = []
        for handle in list(self._pending_async):
            poll = getattr(handle, "poll", None)
            try:
                done_code = poll() if callable(poll) else None
            except Exception:
                done_code = 0
            if done_code is not None:
                continue
            remaining.append(handle)
        self._pending_async = remaining
        if not remaining:
            return 0
        wait = getattr(remaining[0], "wait", None)
        if not callable(wait):
            return len(remaining)
        now = float(self._clock())
        budget_end = float(deadline) if deadline is not None else now + float(slice_s)
        timeout = min(float(slice_s), max(0.0, budget_end - now))
        try:
            wait(timeout=timeout)
        except Exception:
            pass
        still: list[Any] = []
        for handle in list(self._pending_async):
            poll = getattr(handle, "poll", None)
            try:
                done_code = poll() if callable(poll) else None
            except Exception:
                done_code = None
            if done_code is None:
                still.append(handle)
        self._pending_async = still
        return len(still)

    def _call_hook_raw(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        tmp: Path,
        session_key: str,
        args: Sequence[str] = (),
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], bool, str, int | None]:
        """Run a hook entrypoint; fail-open ``({}, False, stderr, rc)``."""

        argv = self._argv_for(event, args=args)
        payload_text = json.dumps(payload, ensure_ascii=False)
        effective_timeout = (
            float(timeout) if timeout is not None else self.config.limits.hook_timeout_s
        )
        self._stats.hook_calls += 1
        started = time.perf_counter()
        try:
            exit_code, stdout_text, stderr_text = self._run_hook_argv(
                argv,
                payload_text,
                timeout=effective_timeout,
                home=home,
                tmp=tmp,
                session_key=session_key,
            )
        except Exception:
            self._stats.hook_failures += 1
            self.hook_records.append(
                {
                    "event": event,
                    "args": list(args),
                    "payload_digest": hashlib.sha256(
                        payload_text.encode("utf-8")
                    ).hexdigest(),
                    "stdout_digest": hashlib.sha256(b"").hexdigest(),
                    "exit_code": None,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
                }
            )
            return {}, False, "", None
        duration_ms = (time.perf_counter() - started) * 1000.0
        self.hook_records.append(
            {
                "event": event,
                "args": list(args),
                "payload_digest": hashlib.sha256(
                    payload_text.encode("utf-8")
                ).hexdigest(),
                "stdout_digest": hashlib.sha256(
                    (stdout_text or "").encode("utf-8")
                ).hexdigest(),
                "exit_code": exit_code,
                "duration_ms": round(duration_ms, 3),
            }
        )
        if exit_code != 0:
            self._stats.hook_failures += 1
            return {}, False, stderr_text or "", exit_code
        text = (stdout_text or "").strip()
        if not text:
            return {}, True, stderr_text or "", exit_code
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            self._stats.hook_failures += 1
            return {}, False, stderr_text or "", exit_code
        if not isinstance(parsed, Mapping):
            self._stats.hook_failures += 1
            return {}, False, stderr_text or "", exit_code
        return dict(parsed), True, stderr_text or "", exit_code

    def _call_hook_result(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        tmp: Path,
        session_key: str,
        args: Sequence[str] = (),
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        parsed, ok, _stderr, _rc = self._call_hook_raw(
            event,
            payload,
            home=home,
            tmp=tmp,
            session_key=session_key,
            args=args,
            timeout=timeout,
        )
        return parsed, ok

    # -- diag log ---------------------------------------------------------------

    def _diag_path(self, home: Path) -> Path:
        return home / ".cognee-plugin" / "codex" / "hook.log"

    def _new_diag_events(self, home: Path, *, consume: bool = True) -> list[str]:
        key = str(home)
        offset = self._diag_offsets.get(key, 0)
        path = self._diag_path(home)
        events: list[str] = []
        try:
            size = path.stat().st_size
            if size < offset:
                offset = 0
            with path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.read().decode("utf-8", errors="replace")
                new_offset = handle.tell()
        except OSError:
            return events
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(row, Mapping) and isinstance(row.get("event"), str):
                events.append(str(row["event"]))
        if consume:
            self._diag_offsets[key] = new_offset
        return events

    def _harvest_tool_diag(self) -> None:
        """Incrementally count plugin tool outcomes from the seed hook.log.

        Reads only complete JSON lines appended since the last harvest
        (a trailing partial line stays for the next call). Counts, by
        structured ``event``/``detail`` fields of the plugin's own log
        lines: ``trace_stored`` → ``tool_stored``;
        ``store_buffered_warming`` with ``detail.hook=="tool"`` and
        ``trace_buffered_after_error`` → ``tool_buffered`` (buffered
        for warmup replay, not yet a direct server write);
        ``trace_skipped_low_signal`` / ``skip_self_cognee_bash`` /
        ``capture_tools_invalid`` → ``tool_dropped_by_policy``.
        Note: the plugin's ``allow_tool==False`` path returns without
        logging, so silent policy drops are not countable here; the
        deterministic harness counters remain ``tool_fed`` plus the
        orphan/no-result counts.
        """

        path = self._diag_path(self._seed_home)
        try:
            size = path.stat().st_size
            if size < self._tool_diag_offset:
                self._tool_diag_offset = 0
            if size == self._tool_diag_offset:
                return
            with path.open("rb") as handle:
                handle.seek(self._tool_diag_offset)
                raw = handle.read()
        except OSError:
            return
        last_newline = raw.rfind(b"\n")
        if last_newline < 0:
            return
        complete = raw[: last_newline + 1]
        self._tool_diag_offset += len(complete)
        for line in complete.decode("utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError:
                continue
            if not isinstance(row, Mapping):
                continue
            event = row.get("event")
            detail = row.get("detail") if isinstance(row.get("detail"), Mapping) else {}
            if event == "trace_stored":
                self._stats.tool_stored += 1
            elif event == "store_buffered_warming" and detail.get("hook") == "tool":
                self._stats.tool_buffered += 1
            elif event == "trace_buffered_after_error":
                self._stats.tool_buffered += 1
            elif event in (
                "trace_skipped_low_signal",
                "skip_self_cognee_bash",
                "capture_tools_invalid",
            ):
                self._stats.tool_dropped_by_policy += 1

    # -- failure helper -------------------------------------------------------------

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        self._error = error
        raise error from exc

    # -- caps / guard ------------------------------------------------------------------

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        if self._stats.rounds_claimed >= limits.max_rounds_per_probe:
            self._stats.cap_exceeded = True
            self._fail(
                f"cognee: round cap per probe reached ({limits.max_rounds_per_probe}) "
                f"for scenario {self.scenario_id}"
            )
        with self._run_lock:
            if (
                int(self._run_counter.get("rounds", 0) or 0)
                >= limits.max_rounds_per_run
            ):
                self._stats.cap_exceeded = True
                self._fail(
                    f"cognee: round cap per run reached ({limits.max_rounds_per_run}) "
                    f"at scenario {self.scenario_id}"
                )
            self._run_counter["rounds"] = (
                int(self._run_counter.get("rounds", 0) or 0) + 1
            )
        self._stats.rounds_claimed += 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                self._fail(
                    f"cognee: budget guard rejected round for scenario "
                    f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                    exc,
                )

    # -- ingest -------------------------------------------------------------------------

    def ingest(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self.ingest_rounds(split_rounds(messages))

    def _normalize_records(self, items: Sequence[Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            if isinstance(item, Mapping):
                records.append(
                    {
                        "round_id": str(
                            item.get("round_id") or f"{self.scenario_id}-r{index + 1}"
                        ),
                        "messages": list(item.get("messages") or []),
                        "part": item.get("part"),
                    }
                )
            else:
                records.append(
                    {
                        "round_id": f"{self.scenario_id}-r{index + 1}",
                        "messages": list(item),
                    }
                )
        return records

    def ingest_rounds(self, segments: Sequence[Any]) -> dict[str, Any]:
        """Seed planner segments through the plugin hooks + barrier."""

        if self._history_start is None and self._ts_base is None:
            self._history_start = first_segment_timestamp(list(segments))
        self.prepare()
        records = self._normalize_records(list(segments))
        captures_before = self._stats.captures
        seed_session = self._seed_session_id()
        attempted_complete = 0
        stage_turn_ids: list[str] = []
        for record in records:
            turn_id = str(record["round_id"])
            rendered = render_codex_rollout(
                record["messages"],
                turn_id=turn_id,
                session_id=seed_session,
                base_ts=self._next_ts(),
                floor_ts=self._history_floor,
            )
            if rendered.real_time:
                self._history_floor = rendered.last_ts
            if len(rendered.records) > 1:
                self._ts_tick += float(len(rendered.records) - 1)
            built, dropped_commentary = filter_evidence_records(rendered.records)
            self._stats.dropped_intermediate_assistant += int(
                rendered.dropped_intermediate_assistant
            ) + int(dropped_commentary)
            self._stats.dropped_system_messages += int(rendered.dropped_system_messages)
            user_text = rendered.first_user_text
            final_text = rendered.final_text
            complete = rendered.complete
            if not user_text:
                self._stats.segments_incomplete += 1
                continue
            self._claim_round_slot()
            if len(user_text) > _PROMPT_CAP_CHARS:
                self._stats.prompt_truncated += 1
            if len((final_text or "").encode("utf-8")) > _ASSISTANT_CAP_BYTES:
                self._stats.assistant_truncated += 1
            self._stats.seed_recall_calls += 1
            base_payload = {
                "session_id": seed_session,
                "turn_id": turn_id,
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            }
            self._call_hook_result(
                "UserPromptSubmitLookup",
                {
                    **base_payload,
                    "hook_event_name": "UserPromptSubmit",
                    "prompt": user_text,
                },
                home=self._seed_home,
                tmp=self._seed_tmp,
                session_key=seed_session,
                timeout=self.config.limits.hook_timeout_s,
            )
            self._call_hook_result(
                "UserPromptSubmitStore",
                {
                    **base_payload,
                    "hook_event_name": "UserPromptSubmit",
                    "prompt": user_text,
                },
                home=self._seed_home,
                tmp=self._seed_tmp,
                session_key=seed_session,
                timeout=self.config.limits.hook_timeout_s,
            )
            # Native PostToolUse feeding: completed tool pairs of this
            # segment in result order, spawned detached one by one
            # (same async mechanism/barrier accounting as Stop). Fed
            # for incomplete segments too — natively a trace is
            # written at tool completion, independent of the pending
            # prompt/Stop pairing. Orphan results and calls without
            # a result are not emitted and counted as dropped.
            tool_events, orphan_results, calls_without_result = _extract_tool_events(
                record["messages"]
            )
            self._stats.tool_orphan_results += int(orphan_results)
            self._stats.tool_calls_without_result += int(calls_without_result)
            self._stats.dropped_tool_messages += int(orphan_results) + int(
                calls_without_result
            )
            for tool_event in tool_events:
                spawned_tool = self._spawn_async_hook(
                    "PostToolUse",
                    {
                        **base_payload,
                        "hook_event_name": "PostToolUse",
                        "tool_name": tool_event["tool_name"],
                        "tool_input": tool_event["tool_input"],
                        "tool_response": tool_event["tool_response"],
                    },
                    home=self._seed_home,
                    tmp=self._seed_tmp,
                    session_key=seed_session,
                    args=(),
                    timeout=self.config.limits.async_timeout_s,
                )
                if spawned_tool:
                    self._stats.tool_fed += 1
            skip_meta = (
                bool(built)
                and built[0].get("type") == "session_meta"
                and self._transcript_path.exists()
                and self._transcript_path.stat().st_size > 0
            )
            with self._transcript_path.open("a", encoding="utf-8") as handle:
                for row in built[1:] if skip_meta else built:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not complete:
                self._stats.segments_incomplete += 1
                continue
            attempted_complete += 1
            stage_turn_ids.append(turn_id)
            spawned = self._spawn_async_hook(
                "Stop",
                {
                    **base_payload,
                    "hook_event_name": "Stop",
                    "last_assistant_message": final_text,
                },
                home=self._seed_home,
                tmp=self._seed_tmp,
                session_key=seed_session,
                args=("--stop",),
                timeout=self.config.limits.async_timeout_s,
            )
            # The remaining pinned Stop hooks (coding-memory send-unit is a
            # no-op unless coding memory is on; credits-refresh no-ops on a
            # local server) run synchronously, fail-open, for fidelity with
            # the pinned hooks.json Stop list.
            stop_payload = {
                **base_payload,
                "hook_event_name": "Stop",
                "last_assistant_message": final_text,
            }
            self._call_hook_result(
                "StopSendUnit",
                stop_payload,
                home=self._seed_home,
                tmp=self._seed_tmp,
                session_key=seed_session,
                timeout=self.config.limits.hook_timeout_s,
            )
            self._call_hook_result(
                "StopCreditsRefresh",
                stop_payload,
                home=self._seed_home,
                tmp=self._seed_tmp,
                session_key=seed_session,
                timeout=self.config.limits.hook_timeout_s,
            )
            if not spawned:
                self._stats.capture_missing += 1
                continue
            self._stats.captures += 1
        stage_captures = self._stats.captures - captures_before
        if attempted_complete > 0 and stage_captures == 0:
            self._fail(
                f"cognee: no captures for scenario {self.scenario_id} "
                f"(complete={attempted_complete}, "
                f"capture_missing={self._stats.capture_missing}, "
                f"hook_failures={self._stats.hook_failures})"
            )
        if stage_captures > 0:
            self._wait_barrier(
                stage_captures=stage_captures,
                stage_turn_ids=stage_turn_ids,
            )
        return self.stats()

    # -- barrier ---------------------------------------------------------------------------

    def _ensure_telescope_baseline_locked(self) -> dict[str, Any]:
        """Pin the run-wide settle baseline (caller holds the run lock)."""

        existing = self._run_counter.get("cognee_proxy_baseline")
        if isinstance(existing, Mapping) and existing:
            return dict(existing)
        baseline0 = getattr(self.server, "proxy_baseline0", None)
        if callable(baseline0):
            baseline0 = baseline0()
        if not (isinstance(baseline0, Mapping) and baseline0):
            baseline0 = self._proxy_snapshot()
        if not (isinstance(baseline0, Mapping) and baseline0):
            return {}
        stored = dict(baseline0)
        self._run_counter["cognee_proxy_baseline0"] = dict(stored)
        self._run_counter["cognee_proxy_baseline"] = stored
        return stored

    def _proxy_snapshot(self) -> dict[str, Any]:
        proxy = getattr(self.server, "proxy", None)
        snapshot = getattr(proxy, "snapshot", None)
        if not callable(snapshot):
            return {}
        try:
            result = snapshot()
        except Exception:
            return {}
        return dict(result) if isinstance(result, Mapping) else {}

    def _server_health(self) -> bool:
        health = getattr(self.server, "health", None)
        if not callable(health):
            return True
        try:
            return bool(health())
        except Exception:
            return False

    def _dataset_status(self) -> str:
        fn = getattr(self.server, "dataset_status", None)
        if not callable(fn):
            return ""
        try:
            value = fn(self.dataset_name)
        except Exception:
            return ""
        return str(value or "")

    def _pipeline_runs(self) -> list[dict[str, Any]]:
        fn = getattr(self.server, "pipeline_runs", None)
        if not callable(fn):
            return []
        try:
            rows = fn(self.dataset_name)
        except Exception:
            return []
        return [dict(row) for row in (rows or []) if isinstance(row, Mapping)]

    def _improve_runs(self, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in rows
            if str(row.get("operation_name") or row.get("pipeline_name") or "")
            == "improve"
        ]

    def _latest_improve_created(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> float | None:
        stamps = [
            ts
            for ts in (
                _parse_run_ts(row.get("created_at")) for row in self._improve_runs(rows)
            )
            if ts is not None
        ]
        return max(stamps) if stamps else None

    def _sync_now(self) -> tuple[bool, str]:
        """Submit the plugin manual session sync; return (wrote, reason)."""

        _parsed, ok, stderr, _rc = self._call_hook_raw(
            "Sync",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": self._seed_session_id(),
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
            tmp=self._seed_tmp,
            session_key=self._seed_session_id(),
            timeout=self.config.limits.hook_timeout_s,
        )
        text = stderr or ""
        # Consume this sync's diag lines on every outcome so the
        # drain classification below only sees events from this sync.
        diag_events = self._new_diag_events(self._seed_home)
        if "wrote=True" in text:
            return True, ""
        reason = ""
        for token in (
            "busy",
            "unreachable",
            "incomplete_drain",
            "drain_error",
            "failed",
            "unsupported",
        ):
            if f"reason={token}" in text:
                reason = token
                break
        reason = reason or ("hook_failed" if not ok else "not_written")
        if reason == "not_written":
            # The sync hook swallowed the failure (exit 0, no wrote=
            # line) but its own warmup drain errored under server
            # saturation (tools1 I1-P2 hook.log: warmup_drain_error /
            # improve_incomplete_drain): classify it as the retryable
            # drain failure so the barrier re-submits with backoff
            # instead of giving up after one flush per signature.
            if any(
                event.endswith("drain_error") or event == "improve_incomplete_drain"
                for event in diag_events
            ):
                reason = "drain_error"
        return False, reason

    def _wait_barrier(
        self,
        *,
        stage_captures: int,
        stage_turn_ids: Sequence[str] = (),
    ) -> None:
        """Improve receipt + dataset-status settle barrier (phase-0 G4).

        Ready when an ``improve`` pipeline run for this family's
        dataset created after the pre-submit watermark has outcome
        ``succeeded``, the dataset status reads
        ``DATASET_PROCESSING_COMPLETED``, the server is healthy, no
        detached writer of this family is live, and this family's
        own signature (status + latest improve run) has been stable
        for ``settle_s``. Deliberately NO global proxy-quiet
        condition (retry2 defect 2) and no canary search. A re-sync
        flush is issued at most once per signature, only when the
        receipt is missing (sync wrote=False without an in-flight
        newer run, dataset status absent/terminal-error, or no
        improve run yet) and no writer is live — pending PROCESSING
        alone never spawns a flush. Exception (tools1 I1-P2): a
        transient sync failure (``hook_failed`` / drain-error diag /
        ``incomplete_drain``) with the receipt still missing repeats
        the sync with backoff (at most once per
        ``_HOOK_FAILED_RESYNC_BACKOFF_S``) until the barrier budget
        is exhausted, instead of the once-per-signature flush; a
        successful sync (``sync_reason == ""``) is never retried.
        The receipt criterion itself is unchanged. Detached handles
        are reaped in slices so a live writer never eats the budget
        in one wait.
        """

        limits = self.config.limits
        stage_turns = len(stage_turn_ids) or int(stage_captures or 0)
        budget_s = max(
            float(limits.barrier_timeout_s),
            stage_turns * float(limits.barrier_turn_allowance_s),
        )
        deadline = self._clock() + budget_s
        settle_s = float(limits.settle_s)
        watermark = self._latest_improve_created(self._pipeline_runs())
        sync_done = False
        sync_reason = ""
        last_signature: Any = None
        stable_since = self._clock()
        flushed_signatures: set[Any] = set()
        flush_streak = 0
        next_retry_sync_at = 0.0
        last_status = ""
        last_receipt = False
        last_live_handles = 0
        last_healthy = False
        while True:
            self._reap_async(deadline=deadline)
            now = self._clock()
            live_handles = len(self._pending_async)
            if not sync_done and live_handles == 0:
                _wrote, sync_reason = self._sync_now()
                sync_done = True
                now = self._clock()
                if sync_reason in _SYNC_RETRYABLE_REASONS:
                    next_retry_sync_at = now + float(_HOOK_FAILED_RESYNC_BACKOFF_S)
            status = self._dataset_status()
            runs = self._pipeline_runs()
            improve_rows = self._improve_runs(runs)
            receipt_run: Mapping[str, Any] | None = None
            for row in improve_rows:
                created = _parse_run_ts(row.get("created_at"))
                if created is None:
                    continue
                if watermark is not None and created <= watermark:
                    continue
                if receipt_run is None or created >= (
                    _parse_run_ts(receipt_run.get("created_at")) or 0.0
                ):
                    receipt_run = row
            receipt_ok = bool(
                receipt_run
                and str(receipt_run.get("outcome") or "").lower() == "succeeded"
            )
            signature = (
                status,
                str((receipt_run or {}).get("created_at") or ""),
                str((receipt_run or {}).get("outcome") or ""),
                sync_done,
                sync_reason,
            )
            status_terminal_error = status.upper().endswith(
                ("ERRORED", "ERROR", "FAILED")
            )
            receipt_missing = sync_done and not receipt_ok
            flush_candidate = bool(
                receipt_missing
                and live_handles == 0
                and status != "DATASET_PROCESSING_STARTED"
                and (
                    status_terminal_error
                    or not status
                    or (
                        status == "DATASET_PROCESSING_COMPLETED"
                        and sync_reason not in ("", "busy")
                    )
                    or (not receipt_run and sync_reason not in ("", "busy"))
                )
            )
            # Grace: the server's status/run listings lag the improve
            # submit by a poll or two (measured live: the first poll
            # after submit reads absent status while the submit already
            # wrote). Flush only when missing evidence persists.
            if flush_candidate:
                flush_streak += 1
            else:
                flush_streak = 0
            # Transient sync failures (hook_failed / drain_error /
            # incomplete_drain) bypass the once-per-signature guard
            # but are rate-limited by the backoff schedule until the
            # barrier budget expires; every other reason keeps the
            # once-per-signature flush, and a successful sync ("")
            # is never a flush candidate at all.
            retryable_sync_failure = bool(
                sync_done and not receipt_ok and sync_reason in _SYNC_RETRYABLE_REASONS
            )
            signature_blocked = (
                signature in flushed_signatures and not retryable_sync_failure
            )
            backoff_blocked = bool(retryable_sync_failure and now < next_retry_sync_at)
            flush_warranted = bool(
                flush_candidate
                and flush_streak >= 2
                and not signature_blocked
                and not backoff_blocked
            )
            if flush_warranted and now < deadline:
                if not retryable_sync_failure:
                    flushed_signatures.add(signature)
                self._stats.flush_calls += 1
                _wrote, sync_reason = self._sync_now()
                flush_streak = 0
                now = self._clock()
                if sync_reason in _SYNC_RETRYABLE_REASONS:
                    next_retry_sync_at = now + float(_HOOK_FAILED_RESYNC_BACKOFF_S)
                signature = (
                    status,
                    str((receipt_run or {}).get("created_at") or ""),
                    str((receipt_run or {}).get("outcome") or ""),
                    sync_done,
                    sync_reason,
                )
            last_status = status
            last_receipt = receipt_ok
            last_live_handles = live_handles
            if signature != last_signature:
                last_signature = signature
                stable_since = now
            healthy = self._server_health()
            last_healthy = healthy
            ready = (
                sync_done
                and receipt_ok
                and status == "DATASET_PROCESSING_COMPLETED"
                and live_handles == 0
                and healthy
                and (now - stable_since) >= settle_s
            )
            self._stats.dataset_completed_last = (
                status == "DATASET_PROCESSING_COMPLETED"
            )
            self._stats.missing_receipts_last = not receipt_ok
            if ready:
                break
            if now >= deadline:
                self._fail(
                    f"cognee: barrier timeout for scenario {self.scenario_id} "
                    f"(dataset={self.dataset_name}, status={status!r}, "
                    f"receipt={receipt_ok}, sync_reason={sync_reason!r}, "
                    f"live_writers={last_live_handles}, healthy={last_healthy}, "
                    f"signature_stable_s={max(0.0, now - stable_since):.1f}, "
                    f"captures={self._stats.captures}, budget_s={budget_s:.0f})"
                )
            self._sleep(float(limits.poll_interval_s))
        self._settle_proxy(stage_captures=stage_captures)

    def _settle_proxy(
        self,
        *,
        stage_captures: int,
    ) -> None:
        """Telescoping settle against the shared route counters."""

        with self._run_lock:
            baseline = self._ensure_telescope_baseline_locked()
            now = self._proxy_snapshot()
            if not baseline or not now:
                self._fail(
                    f"cognee: proxy snapshot unavailable at settle for "
                    f"scenario {self.scenario_id} (baseline={'set' if baseline else 'empty'}, "
                    f"now={'set' if now else 'empty'}); refusing delta from zero"
                )
            missing_keys = [
                key
                for key in _TELESCOPE_SETTLED_KEYS
                if key not in now or key not in baseline
            ]
            if missing_keys:
                self._fail(
                    f"cognee: proxy snapshot missing counters "
                    f"{missing_keys} at settle for scenario "
                    f"{self.scenario_id}; refusing partial delta"
                )

            def _delta(key: str) -> float:
                try:
                    return float(now.get(key) or 0.0) - float(baseline.get(key) or 0.0)
                except (TypeError, ValueError):
                    self._fail(
                        f"cognee: non-numeric proxy counter {key!r} "
                        f"at settle for scenario {self.scenario_id}"
                    )
                    return 0.0  # unreachable; _fail raises

            negative = [key for key in _TELESCOPE_SETTLED_KEYS if _delta(key) < 0]
            if negative:
                self._fail(
                    f"cognee: proxy counters moved backwards "
                    f"{negative} at settle for scenario "
                    f"{self.scenario_id} (counter reset breaks the "
                    f"telescoping baseline); refusing settle"
                )
            deltas: dict[str, float] = {
                key: _delta(key) for key in _TELESCOPE_SETTLED_KEYS
            }
            self._run_counter["cognee_proxy_baseline"] = dict(now)
            for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                if key == "llm_cost_usd":
                    total = float(self._run_counter.get(settled_key, 0.0) or 0.0)
                    self._run_counter[settled_key] = total + deltas[key]
                else:
                    total_int = int(self._run_counter.get(settled_key, 0) or 0)
                    self._run_counter[settled_key] = total_int + int(deltas[key])
            settled_usd = float(
                self._run_counter.get("cognee_memory_settled_usd", 0.0) or 0.0
            )
            self._run_counter["cognee_memory_settled_usd"] = (
                settled_usd + deltas["llm_cost_usd"]
            )
            global_llm_calls = int(
                self._run_counter.get("cognee_settled_llm_calls", 0) or 0
            )
        llm_calls = int(deltas["llm_calls"])
        llm_cost = float(deltas["llm_cost_usd"])
        self._stats.extraction_calls += llm_calls
        self._stats.extraction_prompt_tokens += int(deltas["llm_prompt_tokens"])
        self._stats.extraction_completion_tokens += int(deltas["llm_completion_tokens"])
        self._stats.extraction_cached_tokens += int(deltas["llm_cached_tokens"])
        self._stats.extraction_cost_usd += llm_cost
        self._stats.embedding_calls += int(deltas["embedding_calls"])
        self._stats.embedding_tokens += int(deltas["embedding_tokens"])
        self._stats.embedding_cost_usd = 0.0
        if llm_cost > 0 and self.guard is not None:
            self.guard.record_cost(llm_cost)
        if stage_captures > 0 and global_llm_calls == 0:
            self._fail(
                f"cognee: metered zero for scenario {self.scenario_id} "
                f"(stage_captures={stage_captures}, "
                f"settled_llm_calls_run_wide=0); "
                f"refusing silent unmetered memory"
            )
        self._stats.metering_complete = stage_captures == 0 or global_llm_calls > 0

    # -- recall (probe-fork) -------------------------------------------------------------------

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read through a recall-only hook fork (no Stop ever)."""

        self.prepare()
        self._stats.recall_calls += 1
        self._write_home(self._fork_home)
        self._fork_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        if probe_id:
            fork_session = f"{probe_id}-{self.run_token}-fork"
            fork_turn = f"{probe_id}-fork"
        else:
            self._fork_seq += 1
            fork_session = f"fork-{self.run_token}-{self._fork_seq}"
            fork_turn = f"fork-{self._fork_seq}-fork"
        _baseline = self._new_diag_events(self._fork_home)
        del _baseline
        _start_result, start_ok = self._call_hook_result(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": fork_session,
                "source": "clear",
                "cwd": str(self._cwd),
                "transcript_path": str(self._transcript_path),
            },
            home=self._fork_home,
            tmp=self._fork_tmp,
            session_key=fork_session,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not start_ok:
            raise MemoryBackendError(
                f"cognee: fork SessionStart failed for probe {probe_id or fork_session}"
            )
        # Transient saturation (tools1 R2-P1: graph-scope read
        # deadline exhausted -> recall_error diag, a hit minutes
        # later) retries the lookup hook with backoff; a legitimate
        # empty recall (hits=0, no error diag) is returned as-is and
        # never retried. Each attempt is its own hook subprocess
        # bounded by limits.hook_timeout_s.
        backoffs = tuple(float(value) for value in _RECALL_ERROR_RETRY_BACKOFFS_S)
        result: dict[str, Any] = {}
        lookup_attempts = 0
        for attempt_index in range(len(backoffs) + 1):
            lookup_attempts = attempt_index + 1
            result, prompt_ok = self._call_hook_result(
                "UserPromptSubmitLookup",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": fork_session,
                    "turn_id": fork_turn,
                    "prompt": query,
                    "cwd": str(self._cwd),
                    "transcript_path": str(self._transcript_path),
                },
                home=self._fork_home,
                tmp=self._fork_tmp,
                session_key=fork_session,
                timeout=self.config.limits.hook_timeout_s,
            )
            new_events = self._new_diag_events(self._fork_home)
            if not prompt_ok:
                raise MemoryBackendError(
                    f"cognee: fork UserPromptSubmit failed for probe {probe_id or fork_session}"
                )
            failed = [
                e for e in new_events if e.endswith("_failed") or e == "recall_error"
            ]
            if "recall_error" in new_events or "context_lookup_exception" in new_events:
                if attempt_index < len(backoffs):
                    self._sleep(backoffs[attempt_index])
                    continue
                raise MemoryBackendError(
                    f"cognee: fork recall failed for probe {probe_id or fork_session} "
                    f"(diag: {failed})"
                )
            break
        items_all, foreign = _cognee_recall_items(
            _extract_additional_context(result), own_dataset=self.dataset_name
        )
        self._stats.foreign_datasets_observed += int(foreign)
        returned_count = len(items_all)
        # No harness item cap: the plugin already applied its own
        # TOP_K=5 to the server search and its own passage/context
        # trim, and real Codex injects the whole lookup output, its
        # preamble included (first item, not counted as a hit). The
        # item split is only for accounting (entities and facts ride
        # on the last passage item, so a cap here dropped them).
        preamble = _cognee_recall_preamble(_extract_additional_context(result))
        chunks = ([preamble] if preamble else []) + items_all
        packed_text, tokens, truncated, omitted, selected = pack_complete_context(
            chunks, self.budget_tokens
        )
        omitted_total = int(omitted)
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": COGNEE_RENDER_DEVIATION,
            "probe_read_path": "plugin_hook_fork_recall_only",
            "context_limit": None,
            "plugin_top_k": self.top_k,
            "returned_count": returned_count,
            "selected_indices": selected,
            "omitted_count": omitted_total,
            "hook_failures": self._stats.hook_failures,
            "seed_recall_discarded": self._stats.seed_recall_calls,
            "dataset_name": self.dataset_name,
            "foreign_datasets_observed": int(foreign),
            "cognify_mode": self.config.cognify_mode,
            "recall_lookup_attempts": int(lookup_attempts),
        }
        return MemoryContext(
            text=packed_text,
            chunks=[chunks[index] for index in selected],
            tokens=tokens,
            item_count=len(selected),
            omitted_count=omitted_total,
            diagnostics=diagnostics,
        )

    # -- stats / close -----------------------------------------------------------------------------

    def _model_downloads_observed(self) -> int:
        fn = getattr(self.server, "model_downloads_observed", None)
        if not callable(fn):
            return 0
        try:
            return int(fn() or 0)
        except Exception:
            return 0

    def stats(self) -> dict[str, Any]:
        self._harvest_tool_diag()
        s = self._stats
        return {
            "scenario_id": self.scenario_id,
            "captures": s.captures,
            "rounds_submitted": s.captures,
            "capture_missing": s.capture_missing,
            "segments_incomplete": s.segments_incomplete,
            "dropped_tool_messages": s.dropped_tool_messages,
            "dropped_intermediate_assistant": s.dropped_intermediate_assistant,
            "dropped_system_messages": s.dropped_system_messages,
            "prompt_truncated": s.prompt_truncated,
            "assistant_truncated": s.assistant_truncated,
            "tool_fed": s.tool_fed,
            "tool_stored": s.tool_stored,
            "tool_buffered": s.tool_buffered,
            "tool_dropped_by_policy": s.tool_dropped_by_policy,
            "tool_orphan_results": s.tool_orphan_results,
            "tool_calls_without_result": s.tool_calls_without_result,
            "seed_recall_calls": s.seed_recall_calls,
            "hook_calls": s.hook_calls,
            "hook_failures": s.hook_failures,
            "recall_calls": s.recall_calls,
            "search_calls": s.recall_calls,
            "extraction_calls": s.extraction_calls,
            "extraction_prompt_tokens": s.extraction_prompt_tokens,
            "extraction_completion_tokens": s.extraction_completion_tokens,
            "extraction_cached_tokens": s.extraction_cached_tokens,
            "extraction_cost_usd": s.extraction_cost_usd,
            "embedding_calls": s.embedding_calls,
            "embedding_tokens": s.embedding_tokens,
            "embedding_cost_usd": 0.0,
            "metering_complete": bool(s.metering_complete),
            "cap_exceeded": bool(s.cap_exceeded),
            "flush_calls": int(s.flush_calls),
            "mcp_tool_calls": 0,
            "dataset_completed_last": bool(s.dataset_completed_last),
            "pending_pipelines_last": 0 if s.dataset_completed_last else 1,
            "missing_receipts_last": bool(s.missing_receipts_last),
            "cognify_mode": self.config.cognify_mode,
            "completion_recall_calls": 0,
            "only_context_recall_calls": int(s.recall_calls),
            "model_downloads_observed": self._model_downloads_observed(),
            "foreign_datasets_observed": int(s.foreign_datasets_observed),
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
        }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _STATS_INT_KEYS:
            row[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        row["extraction_cost_usd"] = float(
            after.get("extraction_cost_usd") or 0.0
        ) - float(before.get("extraction_cost_usd") or 0.0)
        row["embedding_cost_usd"] = 0.0
        row["rounds_submitted"] = row["captures"]
        row["dataset_completed_last"] = bool(after.get("dataset_completed_last"))
        row["pending_pipelines_last"] = int(after.get("pending_pipelines_last") or 0)
        row["missing_receipts_last"] = bool(after.get("missing_receipts_last"))
        row["cognify_mode"] = str(after.get("cognify_mode") or self.config.cognify_mode)
        row["completion_recall_calls"] = int(after.get("completion_recall_calls") or 0)
        row["only_context_recall_calls"] = int(
            after.get("only_context_recall_calls") or 0
        ) - int(before.get("only_context_recall_calls") or 0)
        row["model_downloads_observed"] = int(
            after.get("model_downloads_observed") or 0
        )
        row["mcp_tool_calls"] = 0
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["error"] = after.get("error")
        return row

    def _stop_watchers(self) -> None:
        """Terminate this family's detached plugin watchers (exit/idle).

        The exit watcher would otherwise fire a final improve when
        the runner process exits — after the server is closed — and
        the idle watcher is already disabled by env. Pids come from
        pidfiles the plugin itself wrote under the family homes.
        """

        for home in (self._seed_home, self._fork_home):
            state = home / ".cognee-plugin" / "codex"
            pidfiles: list[Path] = []
            watcher_pid = state / "watcher.pid"
            if watcher_pid.is_file():
                pidfiles.append(watcher_pid)
            watchers_dir = state / "exit-watchers"
            if watchers_dir.is_dir():
                pidfiles.extend(sorted(watchers_dir.glob("*.pid")))
            for pidfile in pidfiles:
                try:
                    pid = int(pidfile.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    continue
                if pid <= 1:
                    continue
                try:
                    os.kill(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._reap_async(deadline=self._clock() + 5.0)
        except Exception:
            pass
        for handle in list(self._pending_async):
            try:
                handle.wait(timeout=5)
            except Exception:
                pass
        self._pending_async.clear()
        try:
            self._harvest_tool_diag()
        except Exception:
            pass
        try:
            self._stop_watchers()
        except Exception:
            pass
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._error is not None
        )
        if not keep and self.family_dir.exists():
            try:
                resolved = self.family_dir.resolve()
                root = self.workdir.resolve()
                if resolved.is_relative_to(root) and resolved != root:
                    shutil.rmtree(resolved)
            except OSError:
                pass
