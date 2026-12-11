"""Hindsight memory arm (``hindsight``) via its native Codex hooks.

The adapter emulates a Codex CLI host for the pinned Coding Agents
plugin (``@vectorize-io/hindsight-coding-agents`` 0.9.1; pins in
``configs/hindsight.json``): it spawns the plugin's real Codex hook
entrypoints (``codex-sessionstart-hook.js`` /
``codex-hook.js`` / ``codex-stop-hook.js``) as subprocesses with
Codex-shaped JSON on stdin and parses
``hookSpecificOutput.additionalContext`` back into the benchmark's
``MemoryContext`` slot. Memory delivery happens inside the plugin's
Stop hook (session write-back to the local Hindsight server); recall
happens inside the plugin's UserPromptSubmit injection. No direct
retain/recall API calls are made from this module: the sibling server
module only makes observational calls (health, operations list).

Phase-0 facts frozen here (hindsight plan gates G0'-G5, 2026-12-10):

- retain path is automatic: each Stop writes the session back
  (first Stop = whole-transcript replace, later Stops append only
  new turns with deterministic ``operation_id``s tracked in the
  plugin cursor file under ``$TMPDIR/hindsight-codex/``; a repeated
  Stop of the same state is a no-op skip). No MCP call is involved.
- the harness feeds the plugin the native Codex rollout transcript
  as a real Codex session would (shared renderer rows verbatim:
  user, intermediate commentary assistant texts, tool calls, tool
  results, final assistant — append-only, source order); what the
  plugin retains from that transcript is product-side and decided
  by the pinned plugin's own parser (see ``HINDSIGHT_RENDER_DEVIATION``).
- background seeding (git history, codebase survey, past-session
  import) is disabled in every synthesized plugin config
  (``autoSeed=false``, ``gitIngest="none"``, ``codebaseSurvey=false``);
  ``--import-conversations`` is never used. Justification: the fork
  has no pre-existing git history or past sessions to import;
  importing past conversations would re-retain the same rounds from
  ``transcript.jsonl`` (double retain); a codebase-survey spawn
  would raise an agent bypassing the gateway, making the money
  unaccountable and breaking the canon. On the owner's real machine
  seeding works for real; in the benchmark the bank starts empty
  for every arm alike.
- probe injection is UserPromptSubmit with ``autoInject="reflect"``
  (the pinned plugin's product default: server-side synthesis over
  the bank, exactly as on the owner's machine with the plugin
  installed; retry4's ``recall`` probe was a non-default ablation,
  superseded) with ``recallOptions`` left at the plugin defaults.
  The reflect answer is injected whole, as the plugin delivers it,
  with no benchmark injection cap. Seeding keeps ``autoInject="none"`` (replay without a live
  agent; the plugin strips injected memory on retain).
- barrier receipts are the plugin cursor op ids checked by
  per-operation status (retain/batch_retain completed AND
  consolidation completed, no pending), health, and the per-bank
  signature stable for ``settle_s`` — never a canary search and
  never a global proxy-quiet condition (one route serves every
  family, so other families keep the proxy busy legitimately;
  requiring route-wide quiet made small families time out with
  ``pending=0, missing=[]`` — retry2 defect 2). Receipts are
  looked up by id, never by membership in the operations list
  first page: the server lists operations most-recent-first with
  a default limit of 20, so at multi-family scale later
  maintenance operations (consolidation/graph upkeep created as
  earlier retains complete) evict the cursor retains from that
  page while the server is already idle — the 2026-12-10
  ``all-live-hindsight`` stall.

Accounting mirrors the ReMe arm but settles telescopically:
post-barrier, each family advances the one run-wide proxy
baseline (shared ``run_counter``, snapshot taken under the run
lock) and books only the delta since the previous settle, so
overlapping family windows partition the ``/hindsight/`` route
total exactly once (the pre-preflight baseline0 includes the
server's embedding probe). Metered-zero is judged run-wide:
loud family failure only when the run's settled LLM calls are
still zero with captures outstanding. A second telescoping
settle runs after each probe-fork reflect (``settle_after_probes``)
so reflect-window calls are booked by their own family instead
of forming an unbooked ledger tail after the last ingest
settle; ``metering_complete`` is set only when the settled
run-wide totals equal the route snapshot minus baseline0.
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

from harness.config_env import ConfigEnvError, expand_config_env
from harness.codex_transcript import (
    REAL_TIME_STEP,
    first_segment_timestamp,
    render_codex_rollout,
    session_meta_record,
)
from harness.mem0_oss_backend import MemoryBackendError, split_rounds
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import (
    _TOOL_RE as _BUDGET_TOKEN_RE,
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)
from harness.session_action_providers import BudgetGuard

ROOT = Path(__file__).resolve().parents[1]

HINDSIGHT_RENDER_DEVIATION = (
    "codex-hook ingest: transcript fed natively incl. tool "
    "calls/results as a real Codex session (session_meta once per "
    "file + event_msg/response_item twins from the shared renderer "
    "written verbatim in source order — user texts, intermediate "
    "commentary assistant texts, tool calls, tool results, final "
    "assistant — append-only per session, already-written rows never "
    "rewritten because the plugin cursor fingerprints the turn "
    "prefix; turn_id = planner round_id); the shared renderer "
    "declares the last assistant text final (phase=final_answer, "
    "verbatim, no fabricated text); a mid-turn checkpoint interrupts "
    "the turn manually (Stop with the last assistant message as-is, "
    "verbatim) and the session continues, and part2 re-seals the "
    "full boundary turn verbatim (measured phase-0 consequence: the "
    "opening user turn appears twice in the retained session "
    "document — append-only cursor semantics); retain content "
    "decided by pinned plugin (0.9.1 dist/codex-stop-hook.js "
    "readCodexTranscript reads the transcript file itself): plugin "
    "takes event UserMessage turns and response_item assistant "
    "messages (commentary and final alike; only analysis/reasoning "
    "phase/channel excluded by the plugin), response_item "
    "function_call/custom_tool_call become compact action turns "
    "(tool name + first line of the first target field "
    "file_path/path/notebook_path/command/pattern/query/url/name/id, "
    "capped at 100 chars — no other arguments, and tool outputs are "
    "never read: function_call_output rows are ignored by the "
    "plugin), event_msg McpToolCall/CommandExecution likewise "
    "become action turns; user/assistant texts are retained verbatim "
    "(only injected-memory tag blocks stripped, no length cap); "
    "tool calls writing memory paths keep the written text "
    "(capped 8000 chars); system/developer/turn_context rows are "
    "whatever the shared renderer emits (none — same set as the "
    "LedgerMind arm); segments without a user+assistant pair are "
    "not captured; delivery submits rounds one by one "
    "through detached Stop subprocesses without waiting for "
    "extraction (the host neither serializes nor glues rounds — the "
    "plugin appends only new turns per Stop with deterministic "
    "operation ids, and the server processes asynchronously); the "
    "stage barrier waits for cursor operation receipts checked by "
    "per-operation status (never by first-page list membership: "
    "the server lists most-recent operations first with default "
    "limit 20, which evicts older cursor retains at multi-family "
    "scale) + retain/consolidation completion (pending counted "
    "through paginated status-filtered listing with a per-bank "
    "non-terminal client filter — terminal lexicon "
    "completed/failed/cancelled/error, confirmed against the "
    "pinned plugin TERMINAL set) + health + per-bank signature "
    "stable for settle_s (no global proxy-quiet condition: other "
    "families on the shared route keep the proxy busy "
    "legitimately) (conditional Stop flush only, and only when "
    "cursor receipts are missing or incomplete — never on "
    "pending-set changes alone; the flush is idempotent in the "
    "plugin); extraction runs inside the "
    "Hindsight server beyond "
    "memroi GenerationGate (counted via the metering proxy "
    "gateway route, BudgetGuard.reserve per capture + record_cost "
    "settle; proxy counters settle telescopically run-wide — the "
    "shared baseline advances under the run lock at each settle "
    "so overlapping family windows partition the route total "
    "exactly once, the server embedding-preflight call included "
    "via the pre-preflight baseline0; metered-zero is judged on "
    "the run-wide settled LLM total, not a per-family delta); "
    "the gateway on the hindsight route only normalizes "
    'tool_choice ("required"/"none"/named function choice -> '
    '"auto") on the LLM leg — the Meta upstream supports only '
    '"auto" for tool_choice and answers 400 otherwise (measured: '
    "the pinned server's reflect agent sends tools with "
    'tool_choice="required"; the server retried the 400s and the '
    "plugin's reflect timeout degraded the probe to the recall "
    "fallback); the rewrite is flagged per-row in the ledger "
    "(tool_choice_rewritten/tool_choice_original, the original "
    "value as a string or compact JSON) and every other route "
    "forwards bodies byte-for-byte; this extends the same "
    "route-scoped proxy normalization already used for embedding "
    "encoding_format base64->float; "
    "probe injection (UserPromptSubmit fork) is reflect synthesis "
    "over the bank — the pinned plugin's (0.9.1) product default "
    "(resolveAutoInject default reflect; writeTools defaults true), "
    "exactly as on the owner's machine with the plugin installed; "
    "retry4's recall probe was a non-default ablation, superseded "
    "as the canonical mode (recallOptions stay at the plugin "
    "defaults; the reflect answer is injected whole with no "
    "benchmark injection cap; the reflect-fallback "
    "recall path's unavailable-synthesis lead is stripped and its "
    "items are packed whole with no harness top_k cap); "
    "seeding keeps autoInject=none with autoSeed/gitIngest/"
    "codebaseSurvey off — in the fork there is no pre-existing git "
    "history or past sessions to import, importing past "
    "conversations would re-retain the same rounds from "
    "transcript.jsonl (double retain), and a codebase-survey spawn "
    "would raise an agent bypassing the gateway so the money would "
    "be unaccountable and break the canon; on the owner's real "
    "machine that seeding works for real, in the benchmark the bank "
    "starts empty for every arm alike; on reflect failure the "
    "backend delivers the plugin's recall fallback (flagged "
    "reflect_failed in probe diagnostics) and fails loud only when "
    "no memory block arrives; fork-only latency accommodation: the "
    "product default reflectTimeoutMs=15s is sized for a fast cloud; "
    "in this benchmark the muse upstream takes 2-10s per call times "
    "agent iterations, so synthesis over full banks timed out into "
    "the observations fallback (retry5, superseded); the probe fork "
    "therefore sets reflectTimeoutMs=240000 (240s) and the harness "
    "raises only the fork UserPromptSubmit subprocess timeout to "
    "300s — the reflect mode is unchanged and seeding timeouts are "
    "not touched)"
)

HINDSIGHT_INGEST_FORMAT = (
    "plugin-hook: SessionStart+UserPromptSubmit(seed, autoInject=none)"
    "+Stop(per-round detached session write-back) seeding with "
    "git/survey/past-session seeding disabled (no pre-existing "
    "git history/past sessions in the fork to import; past-session "
    "import would double-retain the transcript rounds; a survey "
    "spawn would bypass the gateway and make money unaccountable — "
    "on the owner's real machine seeding works for real, in the "
    "benchmark the bank starts empty for every arm alike); "
    "probe-fork SessionStart+UserPromptSubmit(autoInject=reflect "
    "(pinned-plugin product default), writeTools=true (product "
    "default), no Stop; fork-only reflectTimeoutMs=240000 (240s, "
    "plugin product default 15s sized for a fast cloud — see the "
    "render deviation latency accommodation) and fork-only "
    "UserPromptSubmit hook timeout 300s)"
)

# Detached-handle reap is sliced so a live writer never eats the whole
# barrier budget in one wait: receipts are re-polled between slices.
_BARRIER_REAP_SLICE_S = 2.0
_TERMINAL_OP_STATUSES = frozenset({"completed", "failed", "cancelled", "error"})

# Telescoping settle (retry2 defect 1): one run-wide proxy baseline
# lives in the shared run_counter; each settle snapshots under the
# run lock, books now-baseline, and advances baseline=now. Snapshot
# key -> run_counter settled-total key.
_TELESCOPE_SETTLED_KEYS: dict[str, str] = {
    "llm_calls": "hindsight_settled_llm_calls",
    "llm_prompt_tokens": "hindsight_settled_llm_prompt_tokens",
    "llm_completion_tokens": "hindsight_settled_llm_completion_tokens",
    "llm_cached_tokens": "hindsight_settled_llm_cached_tokens",
    "llm_cost_usd": "hindsight_settled_llm_cost_usd",
    "embedding_calls": "hindsight_settled_embedding_calls",
    "embedding_tokens": "hindsight_settled_embedding_tokens",
}
_TELESCOPE_INT_KEYS = tuple(
    key for key in _TELESCOPE_SETTLED_KEYS if key != "llm_cost_usd"
)
_SEEDING_DOC_PREFIXES = ("git:", "gitlog:", "chat:", "survey-baseline:")

# Probe-fork reflect latency accommodation (retry5 defect 1): the
# pinned plugin's product default reflectTimeoutMs is 15s
# (dist/codex-hook.js DEFAULT_REFLECT_TIMEOUT_MS = 15e3), sized for
# fast cloud synthesis; on full banks every probe reflect timed out
# there into the observations fallback (22/22 reflect_failed at
# ~15010ms, 0 reflect_ok). The fork raises reflectTimeoutMs to
# 240s and the harness raises only the fork UserPromptSubmit
# subprocess timeout (limits.hook_timeout_s stays the seeding
# default) to 300s. Reflect mode itself is unchanged.
_FORK_REFLECT_TIMEOUT_MS = 240_000
_FORK_HOOK_TIMEOUT_S = 300.0

_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MEMORY_BLOCK_RE = re.compile(r"<hindsight_memory>(.*?)</hindsight_memory>", re.DOTALL)

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "image",
        "database",
        "plugin",
        "service",
        "llm",
        "embedding",
        "reranker",
        "limits",
    }
)
_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_DATABASE_KEYS = frozenset({"name", "tag", "digest", "vector_extension"})
_PLUGIN_KEYS = frozenset(
    {
        "root",
        "package",
        "version",
        "tarball_sha256",
        "plugin_json_sha256",
        "hooks_json_sha256",
        "entrypoints",
        "entrypoint_sha256",
        "node",
    }
)
_ENTRYPOINT_KEYS = frozenset(
    {"session_start", "user_prompt_submit", "stop", "mcp_server"}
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
_RERANKER_KEYS = frozenset({"provider", "endpoint", "model"})
# Reranker providers the arm accepts: "cohere" is the product's own
# Cohere-compatible reranker client pointed at the operator's reranker
# service; "rrf" (fusion only, no reranker) is kept for ablations.
_RERANKER_PROVIDERS = frozenset({"cohere", "rrf"})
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

_ENTRYPOINT_FOR_EVENT = {
    "SessionStart": "session_start",
    "UserPromptSubmit": "user_prompt_submit",
    "Stop": "stop",
}


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise SessionActionError(
            f"hindsight config: unknown keys in {label}: {unknown}"
        )


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise SessionActionError(f"hindsight config: '{key}' must be an object")
    return value


def _no_placeholder(value: Any, label: str) -> None:
    if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
        raise SessionActionError(
            f"hindsight config: {label} still holds a placeholder: {value!r}"
        )


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"hindsight config: {label} must be a non-empty string"
        )
    _no_placeholder(value, label)
    return value


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"hindsight config: {label} must be a non-empty string or null"
        )
    _no_placeholder(value, label)
    return value


def _require_absolute_path(value: str, label: str) -> str:
    if not Path(value).expanduser().is_absolute():
        raise SessionActionError(
            f"hindsight config: {label} must be an absolute path, got {value!r}"
        )
    return value


def _token_file_ref(value: Any, label: str) -> str | None:
    resolved = _optional_name(value, label)
    return _require_absolute_path(resolved, label) if resolved is not None else None


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SessionActionError(
            f"hindsight config: {label} must be a positive integer"
        )
    return value


def _non_negative_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) < 0
    ):
        raise SessionActionError(f"hindsight config: {label} must be a number >= 0")
    return float(value)


def _positive_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) <= 0
    ):
        raise SessionActionError(f"hindsight config: {label} must be > 0")
    return float(value)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.fullmatch(text):
        raise SessionActionError(f"hindsight config: {label} must be a 64-hex sha256")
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
                f"hindsight config: {label} token file is not readable: {path}"
            ) from exc
        if value:
            return value
        raise SessionActionError(
            f"hindsight config: {label} token file is empty: {path}"
        )
    expected = env_name or token_file or "<unset>"
    raise SessionActionError(
        f"hindsight config: {label} credential is not available (expected env {expected})"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hindsight_bank_id(run_token: str, scenario_id: str) -> str:
    """Deterministic per-family bank id (server + backend agree)."""

    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(scenario_id))
    return f"memroi-hs-{run_token}-{safe}"


@dataclass(frozen=True)
class HindsightLimits:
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
class ResolvedHindsightConfig:
    image_name: str
    image_tag: str
    image_digest: str
    database_name: str
    database_tag: str
    database_digest: str
    vector_extension: str
    plugin_root: str
    plugin_package: str
    plugin_version: str
    tarball_sha256: str
    plugin_json_sha256: str
    hooks_json_sha256: str
    entrypoints: dict[str, str]
    entrypoint_sha256: dict[str, str]
    node: str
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
    reranker_provider: str
    limits: HindsightLimits
    reranker_endpoint: str | None = None
    reranker_model: str | None = None

    def resolved_entrypoint_path(self, key: str) -> Path:
        return Path(self.plugin_root).expanduser() / self.entrypoints[key]

    def resolved_tarball_path(self) -> Path:
        # npm flattens the scope into the tarball file name:
        # @vectorize-io/hindsight-coding-agents -> vectorize-io-....tgz
        pkg = self.plugin_package.lstrip("@").replace("/", "-")
        return Path(self.plugin_root).expanduser() / f"{pkg}-{self.plugin_version}.tgz"

    def resolved_node_path(self) -> Path:
        return Path(self.node).expanduser()

    @property
    def image_ref(self) -> str:
        return f"{self.image_name}:{self.image_tag}@{self.image_digest}"

    @property
    def database_ref(self) -> str:
        return f"{self.database_name}:{self.database_tag}@{self.database_digest}"

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "image": {
                "name": self.image_name,
                "tag": self.image_tag,
                "digest": self.image_digest,
            },
            "database": {
                "name": self.database_name,
                "tag": self.database_tag,
                "digest": self.database_digest,
                "vector_extension": self.vector_extension,
            },
            "plugin": {
                "root": self.plugin_root,
                "package": self.plugin_package,
                "version": self.plugin_version,
                "tarball_sha256": self.tarball_sha256,
                "plugin_json_sha256": self.plugin_json_sha256,
                "hooks_json_sha256": self.hooks_json_sha256,
                "entrypoints": dict(self.entrypoints),
                "entrypoint_sha256": dict(self.entrypoint_sha256),
                "node": self.node,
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
            "reranker": {
                "provider": self.reranker_provider,
                "endpoint": self.reranker_endpoint,
                "model": self.reranker_model,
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


def validate_hindsight_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
) -> ResolvedHindsightConfig:
    """Validate the hindsight template strictly; inherit run model/url."""

    if not isinstance(raw, Mapping):
        raise SessionActionError("hindsight config: expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise SessionActionError(f"hindsight config: {exc}") from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise SessionActionError("hindsight config: schema_version must be 1")

    image = _section(raw, "image")
    _check_keys(image, _IMAGE_KEYS, "image")
    image_name = _required_string(image.get("name"), "image.name")
    image_tag = _required_string(image.get("tag"), "image.tag")
    image_digest = _digest_ref(image.get("digest"), "image.digest")

    database = _section(raw, "database")
    _check_keys(database, _DATABASE_KEYS, "database")
    database_name = _required_string(database.get("name"), "database.name")
    database_tag = _required_string(database.get("tag"), "database.tag")
    database_digest = _digest_ref(database.get("digest"), "database.digest")
    vector_extension = _required_string(
        database.get("vector_extension"), "database.vector_extension"
    )
    if vector_extension != "pgvectorscale":
        raise SessionActionError(
            "hindsight config: database.vector_extension must be "
            "'pgvectorscale' (plain pgvector HNSW caps at 2000 dims; "
            "the pinned embedding model is 2048d — phase-0 G5)"
        )

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _require_absolute_path(
        _required_string(plugin.get("root"), "plugin.root"), "plugin.root"
    )
    plugin_package = _required_string(plugin.get("package"), "plugin.package")
    plugin_version = _required_string(plugin.get("version"), "plugin.version")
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
                f"hindsight config: plugin.entrypoints.{key} escapes plugin.root"
            )
        entrypoints[key] = rel
        entrypoint_sha256[key] = _sha256_value(
            entrypoint_sha_raw.get(key), f"plugin.entrypoint_sha256.{key}"
        )
    node = _require_absolute_path(
        _required_string(plugin.get("node"), "plugin.node"), "plugin.node"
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
                "hindsight config: llm.model is null and no run model to inherit"
            )
        llm_model = run_model
    llm_model = _required_string(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise SessionActionError(
                "hindsight config: llm.base_url is null and no run base_url to inherit"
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
            "hindsight config: llm credential reference is required "
            "(api_key_env or api_key_token_file)"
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
            "hindsight config: embedding.dimensions must be 2048 "
            "(pinned Nemotron model parity with the other arms)"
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
            "hindsight config: embedding credential reference is required "
            "(api_key_env or api_key_token_file)"
        )

    reranker = _section(raw, "reranker")
    _check_keys(reranker, _RERANKER_KEYS, "reranker")
    reranker_provider = _required_string(reranker.get("provider"), "reranker.provider")
    if reranker_provider not in _RERANKER_PROVIDERS:
        raise SessionActionError(
            "hindsight config: reranker.provider must be 'cohere' (the "
            "product's Cohere-compatible reranker client pointed at the "
            "operator's reranker service) or 'rrf'"
        )
    reranker_endpoint = reranker.get("endpoint")
    reranker_model = reranker.get("model")
    if reranker_provider == "cohere":
        reranker_endpoint = _required_string(reranker_endpoint, "reranker.endpoint")
        if not re.match(r"^https?://[^\s/]+(/\S*)?$", reranker_endpoint):
            raise SessionActionError(
                "hindsight config: reranker.endpoint must be an http(s) URL"
            )
        reranker_model = _required_string(reranker_model, "reranker.model")
    elif reranker_endpoint is not None or reranker_model is not None:
        raise SessionActionError(
            "hindsight config: reranker.endpoint/model apply only to provider 'cohere'"
        )

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = HindsightLimits(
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

    return ResolvedHindsightConfig(
        image_name=image_name,
        image_tag=image_tag,
        image_digest=image_digest,
        database_name=database_name,
        database_tag=database_tag,
        database_digest=database_digest,
        vector_extension=vector_extension,
        plugin_root=plugin_root,
        plugin_package=plugin_package,
        plugin_version=plugin_version,
        tarball_sha256=tarball_sha,
        plugin_json_sha256=plugin_json_sha,
        hooks_json_sha256=hooks_sha,
        entrypoints=entrypoints,
        entrypoint_sha256=entrypoint_sha256,
        node=node,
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
        reranker_provider=reranker_provider,
        reranker_endpoint=reranker_endpoint,
        reranker_model=reranker_model,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# Codex transcript feeding (native, no harness post-filter)
# ---------------------------------------------------------------------------

# Tool events fed to the plugin per round, by definition: rendered
# response_item rows with payload type function_call /
# custom_tool_call / function_call_output (the event_msg twins are
# the same events repeated, so they are not double-counted).
_TOOL_FED_PAYLOAD_TYPES = frozenset(
    {"function_call", "custom_tool_call", "function_call_output"}
)


def count_tool_fed(records: Sequence[Mapping[str, Any]]) -> int:
    """Count tool events in transcript rows written to the plugin file."""

    count = 0
    for record in records:
        if record.get("type") != "response_item":
            continue
        payload = record.get("payload")
        if isinstance(payload, Mapping) and (
            str(payload.get("type") or "") in _TOOL_FED_PAYLOAD_TYPES
        ):
            count += 1
    return count


def _extract_hindsight_memory(additional_context: str) -> str:
    match = _MEMORY_BLOCK_RE.search(additional_context or "")
    return match.group(1) if match else ""


def _chunk_hindsight_recall(inner: str) -> list[str]:
    """Split recall evidence into chunks (one ``- item`` line each)."""

    text = (inner or "").strip()
    if not text:
        return []
    lines = [line for line in text.splitlines() if line.strip()]
    while lines and (
        lines[0].startswith("(These memories were recalled")
        or lines[0].startswith("(Hindsight's synthesis was unavailable")
    ):
        lines.pop(0)
    chunks: list[str] = []
    current: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- "):
            if current:
                chunks.append(" ".join(current).strip())
            current = [stripped[2:].strip()]
        elif current:
            current.append(stripped)
        else:
            current = [stripped]
    if current:
        chunks.append(" ".join(current).strip())
    return [chunk for chunk in chunks if chunk]


def _reflect_answer_text(inner: str) -> str:
    """Reflect synthesis as the plugin injects it (lead notes stripped)."""

    lines = (inner or "").strip().splitlines()
    while lines and (
        not lines[0].strip()
        or lines[0].startswith("(These memories were recalled")
        or lines[0].startswith("(Hindsight's synthesis was unavailable")
    ):
        lines.pop(0)
    return "\n".join(lines).strip()


def _clip_to_budget(text: str, budget_tokens: int | None) -> tuple[str, int, bool]:
    """Cut ``text`` at a token budget (whole when it fits; None = no cap)."""

    if budget_tokens is None:
        return text, (token_count(text) if text else 0), False
    if budget_tokens <= 0:
        raise SessionActionError("memory injection budget must be positive")
    if not text:
        return "", 0, False
    size = token_count(text)
    if size <= budget_tokens:
        return text, size, False
    end = 0
    for count, match in enumerate(_BUDGET_TOKEN_RE.finditer(text), start=1):
        end = match.end()
        if count >= budget_tokens:
            break
    clipped = text[:end].rstrip()
    return clipped, token_count(clipped), True


def _extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
    value = result.get("additionalContext")
    return value if isinstance(value, str) else ""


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
    # Honest post-native-feeding semantics: the harness itself drops
    # no tool/intermediate rows (the plugin decides retain content).
    # dropped_tool_messages counts only orphan tool results the
    # shared renderer cannot pair/render; dropped_system_messages
    # counts system roles the shared renderer does not emit (the
    # LedgerMind reference set).
    dropped_tool_messages: int = 0
    dropped_intermediate_assistant: int = 0
    dropped_system_messages: int = 0
    tool_fed: int = 0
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
    retain_operations_completed: int = 0
    pending_operations: int = 0
    seeding_operations_observed: int = 0
    pages_refreshed: int = 0
    flush_calls: int = 0


_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_intermediate_assistant",
    "dropped_system_messages",
    "tool_fed",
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
    "retain_operations_completed",
    "seeding_operations_observed",
    "pages_refreshed",
    "flush_calls",
)


class HindsightBackend:
    """Per-family Hindsight backend over the plugin hook subprocesses.

    Retention invariant: ``close()`` retention follows the global
    ``KEEP_STORE_DEFAULT`` constant (``harness/run_retention.py``);
    with the shipped ``"always"`` policy the family directory
    (transcript, seed/fork homes, plugin tmp state) is preserved as
    run evidence after every run.
    """

    name = "hindsight"

    def __init__(
        self,
        resolved_config: ResolvedHindsightConfig,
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
            raise SessionActionError("hindsight backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("hindsight backend requires a scenario_id")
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
        # Telescoping-settle baseline: first backend of the run pins
        # baseline0/baseline in the shared counter (preferring the
        # server's pre-preflight snapshot so the embedding probe is
        # inside the settled total; fakes without one pin the current
        # snapshot at construction). An empty snapshot defers to the
        # settle-time re-check, which fails loud rather than
        # computing a delta from zero.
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
        self._pending_async: list[Any] = []
        # Probe-fork failure texts (home creation, SessionStart,
        # UserPromptSubmit, post-probe settle): surfaced via stats()
        # diagnostics and the runner aggregate so a fork failure
        # never degrades to a traceless memory_error.
        self._fork_errors: list[str] = []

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
    def bank_id(self) -> str:
        return hindsight_bank_id(self.run_token, self.scenario_id)

    def _seed_session_id(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.scenario_id)
        return f"memroi-hs-{safe}-{self.run_token}-seed"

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
            raise SessionActionError("hindsight backend: server exposes no base_url")
        return str(base).rstrip("/")

    # -- plugin config ---------------------------------------------------------

    def _plugin_config(self, *, fork: bool) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "serverMode": "self-hosted",
            "apiUrl": self._api_url(),
            "bankId": self.bank_id,
            "dynamicBankId": False,
            "autoUpdate": False,
            "autoSeed": False,
            "gitIngest": "none",
            "codebaseSurvey": False,
            "surveyRefreshCommits": 0,
            "retainSessions": True,
            "retainExtractionMode": "concise",
            "manageBankConfig": not fork,
            # Product defaults of the pinned plugin on both homes:
            # writeTools defaults true; probe-fork autoInject=reflect
            # (seed replay keeps autoInject=none — no live agent, the
            # plugin strips injected memory on retain).
            "writeTools": True,
            "pageTriggerType": "manual",
            "autoInject": "reflect" if fork else "none",
            "logLevel": "debug",
        }
        if fork:
            # recallOptions stay the plugin defaults (no override).
            # Latency accommodation only (see _FORK_REFLECT_TIMEOUT_MS
            # and HINDSIGHT_RENDER_DEVIATION): the pinned default
            # 15s cannot cover server-side reflect iterations over a
            # full bank through this benchmark's upstream.
            cfg["reflectTimeoutMs"] = _FORK_REFLECT_TIMEOUT_MS
        return cfg

    def _hooks_registration(self) -> dict[str, Any]:
        node = str(self.config.resolved_node_path())
        return {
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": (
                                    f'node "{self.config.resolved_entrypoint_path("session_start")}"'
                                ),
                                "timeout": 30,
                            }
                        ]
                    }
                ],
                "UserPromptSubmit": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": (
                                    f'node "{self.config.resolved_entrypoint_path("user_prompt_submit")}"'
                                ),
                                "timeout": 30,
                            }
                        ]
                    }
                ],
                "Stop": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": (
                                    f'node "{self.config.resolved_entrypoint_path("stop")}"'
                                ),
                                "timeout": 60,
                            }
                        ]
                    }
                ],
            }
        }

    def _write_home(self, home: Path, *, fork: bool) -> None:
        config_path = home / ".hindsight" / "coding-agent.json"
        config_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(self._plugin_config(fork=fork), indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            os.chmod(config_path, 0o600)
        except OSError:
            pass
        hooks_path = home / ".codex" / "hooks.json"
        hooks_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        hooks_path.write_text(
            json.dumps(self._hooks_registration(), indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            os.chmod(hooks_path, 0o600)
        except OSError:
            pass
        # The generated registration names the interpreter `node` exactly
        # like the installer's output; our own subprocess argv uses the
        # pinned absolute interpreter from the template.

    # -- prepare ---------------------------------------------------------------

    def _check_pin(self, path: Path, expected: str, label: str) -> None:
        if not path.is_file():
            raise SessionActionError(f"hindsight: {label} is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                "hindsight: "
                f"{label} sha256 mismatch (template {expected}, actual {actual}): {path}"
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
            root / "plugin.json",
            self.config.plugin_json_sha256,
            "plugin.json",
        )
        self._check_pin(
            root / "hooks" / "hooks.json",
            self.config.hooks_json_sha256,
            "hooks.json",
        )
        self._check_pin(
            self.config.resolved_tarball_path(),
            self.config.tarball_sha256,
            "plugin tarball",
        )
        node_bin = self.config.resolved_node_path()
        if not node_bin.is_file():
            raise SessionActionError(
                f"hindsight: node interpreter is missing: {node_bin}"
            )
        self.family_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._seed_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._fork_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._write_home(self._seed_home, fork=False)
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
            timeout=self.config.limits.hook_timeout_s,
        )

    # -- hook subprocess ---------------------------------------------------------

    def _hook_env(self, home: Path, tmp: Path) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(home),
            "TMPDIR": str(tmp),
            "HINDSIGHT_CONFIG": str(home / ".hindsight" / "coding-agent.json"),
            "TZ": "UTC",
        }
        for key, value in os.environ.items():
            if key.startswith("FAKE_HINDSIGHT_"):
                env[key] = value
        return env

    def _argv_for(self, event: str) -> list[str]:
        key = _ENTRYPOINT_FOR_EVENT[event]
        return [
            str(self.config.resolved_node_path()),
            str(self.config.resolved_entrypoint_path(key)),
        ]

    def _run_hook_argv(
        self,
        argv: list[str],
        payload_text: str,
        *,
        timeout: float,
        home: Path,
        tmp: Path,
        detached: bool = False,
    ) -> Any:
        runner = self._hook_runner or _subprocess_hook_runner
        return runner(
            argv,
            payload_text,
            timeout=timeout,
            cwd=self._cwd,
            env=self._hook_env(home, tmp),
            detached=detached,
        )

    def _spawn_async_hook(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        tmp: Path,
        timeout: float | None = None,
    ) -> bool:
        """Launch a detached Stop process without waiting for extraction."""

        argv = self._argv_for(event)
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
                detached=True,
            )
        except Exception:
            self._stats.hook_failures += 1
            self.hook_records.append(
                {
                    "event": event,
                    "args": [],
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
                "args": [],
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
                done_code = 0
            if done_code is None:
                still.append(handle)
        self._pending_async = still
        return len(still)

    def _call_hook_result(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        home: Path,
        tmp: Path,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Run a hook entrypoint; fail-open ``({}, False)`` on any failure."""

        argv = self._argv_for(event)
        payload_text = json.dumps(payload, ensure_ascii=False)
        effective_timeout = (
            float(timeout) if timeout is not None else self.config.limits.hook_timeout_s
        )
        self._stats.hook_calls += 1
        started = time.perf_counter()
        try:
            exit_code, stdout_text, _stderr = self._run_hook_argv(
                argv, payload_text, timeout=effective_timeout, home=home, tmp=tmp
            )
        except Exception:
            self._stats.hook_failures += 1
            self.hook_records.append(
                {
                    "event": event,
                    "args": [],
                    "payload_digest": hashlib.sha256(
                        payload_text.encode("utf-8")
                    ).hexdigest(),
                    "stdout_digest": hashlib.sha256(b"").hexdigest(),
                    "exit_code": None,
                    "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
                }
            )
            return {}, False
        duration_ms = (time.perf_counter() - started) * 1000.0
        self.hook_records.append(
            {
                "event": event,
                "args": [],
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

    # -- diag log ---------------------------------------------------------------

    def _diag_path(self, home: Path) -> Path:
        return home / ".hindsight" / "coding-agents-logs" / "diag.jsonl"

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

    # -- failure helper -------------------------------------------------------------

    def _fail(self, message: str, exc: BaseException | None = None) -> Any:
        error = MemoryBackendError(message)
        self._error = error
        # Any loud backend failure leaves metering unproven until a
        # later successful settle re-establishes equality.
        self._stats.metering_complete = False
        raise error from exc

    def _record_fork_error(self, text: str) -> None:
        self._fork_errors.append(str(text))

    # -- caps / guard ------------------------------------------------------------------

    def _claim_round_slot(self) -> None:
        limits = self.config.limits
        if self._stats.rounds_claimed >= limits.max_rounds_per_probe:
            self._stats.cap_exceeded = True
            self._fail(
                f"hindsight: round cap per probe reached ({limits.max_rounds_per_probe}) "
                f"for scenario {self.scenario_id}"
            )
        with self._run_lock:
            if (
                int(self._run_counter.get("rounds", 0) or 0)
                >= limits.max_rounds_per_run
            ):
                self._stats.cap_exceeded = True
                self._fail(
                    f"hindsight: round cap per run reached ({limits.max_rounds_per_run}) "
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
                    f"hindsight: budget guard rejected round for scenario "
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
            # Native feeding: the whole rendered round is appended
            # verbatim (no harness post-filter); the pinned plugin
            # decides what it retains from the transcript file.
            built = list(rendered.records)
            self._stats.dropped_tool_messages += int(rendered.orphan_tool_results)
            self._stats.dropped_system_messages += int(rendered.dropped_system_messages)
            user_text = rendered.first_user_text
            final_text = rendered.final_text
            complete = rendered.complete
            if not user_text:
                self._stats.segments_incomplete += 1
                continue
            self._claim_round_slot()
            self._stats.seed_recall_calls += 1
            self._call_hook_result(
                "UserPromptSubmit",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": seed_session,
                    "turn_id": turn_id,
                    "transcript_path": str(self._transcript_path),
                    "prompt": user_text,
                    "cwd": str(self._cwd),
                },
                home=self._seed_home,
                tmp=self._seed_tmp,
                timeout=self.config.limits.hook_timeout_s,
            )
            skip_meta = (
                bool(built)
                and built[0].get("type") == "session_meta"
                and self._transcript_path.exists()
                and self._transcript_path.stat().st_size > 0
            )
            written = built[1:] if skip_meta else built
            self._stats.tool_fed += count_tool_fed(written)
            with self._transcript_path.open("a", encoding="utf-8") as handle:
                for row in written:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not complete:
                self._stats.segments_incomplete += 1
                continue
            attempted_complete += 1
            stage_turn_ids.append(turn_id)
            spawned = self._spawn_async_hook(
                "Stop",
                {
                    "hook_event_name": "Stop",
                    "session_id": seed_session,
                    "turn_id": turn_id,
                    "transcript_path": str(self._transcript_path),
                    "last_assistant_message": final_text,
                    "cwd": str(self._cwd),
                },
                home=self._seed_home,
                tmp=self._seed_tmp,
                timeout=self.config.limits.async_timeout_s,
            )
            if not spawned:
                self._stats.capture_missing += 1
                continue
            self._stats.captures += 1
        stage_captures = self._stats.captures - captures_before
        if attempted_complete > 0 and stage_captures == 0:
            self._fail(
                f"hindsight: no captures for scenario {self.scenario_id} "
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
        """Pin the run-wide settle baseline (caller holds the run lock).

        Returns the stored baseline mapping, or ``{}`` when no usable
        snapshot exists yet (the settle path then fails loud; see
        ``_settle_proxy``). ``proxy_baseline0`` is stored alongside
        for the arm-end reconciliation in the runner.
        """

        existing = self._run_counter.get("hindsight_proxy_baseline")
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
        self._run_counter["hindsight_proxy_baseline0"] = dict(stored)
        self._run_counter["hindsight_proxy_baseline"] = stored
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

    @staticmethod
    def _op_row_id(op: Mapping[str, Any]) -> str:
        return str(op.get("operation_id") or op.get("id") or "")

    @staticmethod
    def _op_type(op: Mapping[str, Any]) -> str:
        return str(
            op.get("operation_type") or op.get("type") or op.get("task_type") or ""
        )

    @staticmethod
    def _op_status(op: Mapping[str, Any] | None) -> str:
        if not isinstance(op, Mapping):
            return ""
        nested = op.get("operation")
        row = nested if isinstance(nested, Mapping) else op
        return str(row.get("status") or "").lower()

    def _operations_by_id(self) -> dict[str, dict[str, Any]]:
        fn = getattr(self.server, "operations", None)
        if not callable(fn):
            return {}
        try:
            ops = fn(self.bank_id)
        except Exception:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for op in ops or []:
            if not isinstance(op, Mapping):
                continue
            op_id = self._op_row_id(op)
            if op_id:
                out[op_id] = dict(op)
        return out

    def _cursor_statuses(self, cursor_ops: Sequence[str]) -> dict[str, str]:
        """Per-id receipt statuses for cursor operations.

        The operations list is most-recent-first with a default
        limit of 20, so completed cursor retains fall out of the
        first page once enough later operations (consolidation and
        other maintenance spawned as those retains complete) exist
        in the bank. Receipts must therefore be checked by id
        (``GET .../operations/{id}``), as the plugin's own drain
        does; list membership is only a fallback for servers/fakes
        without the per-id lookup.
        """

        fn = getattr(self.server, "operation_status", None)
        if callable(fn):
            statuses: dict[str, str] = {}
            for op_id in cursor_ops:
                try:
                    row = fn(self.bank_id, op_id)
                except Exception:
                    row = None
                statuses[op_id] = self._op_status(row)
            return statuses
        by_id = self._operations_by_id()
        return {op_id: self._op_status(by_id.get(op_id)) for op_id in cursor_ops}

    def _pending_operations(self) -> list[dict[str, Any]]:
        """Non-terminal operations of this bank, across all pages.

        Uses the server's paginated status-filtered pending listing
        when available; falls back to a client-side filter over the
        plain listing for servers/fakes without it. A single
        unfiltered first page would both hide still-pending older
        operations and (for receipts) evict completed ones.
        """

        fn = getattr(self.server, "pending_operations", None)
        if callable(fn):
            try:
                rows = fn(self.bank_id)
            except Exception:
                rows = []
            return [
                dict(row)
                for row in (rows or [])
                if isinstance(row, Mapping)
                and self._op_status(row) not in _TERMINAL_OP_STATUSES
            ]
        ops_fn = getattr(self.server, "operations", None)
        if not callable(ops_fn):
            return []
        collected: list[dict[str, Any]] = []
        seen: set[str] = set()
        page_size = 100
        for status_filter in ("pending", "processing"):
            offset = 0
            for _page in range(1000):
                try:
                    page = ops_fn(
                        self.bank_id,
                        status=status_filter,
                        limit=page_size,
                        offset=offset,
                    )
                except TypeError:
                    try:
                        plain = ops_fn(self.bank_id)
                    except Exception:
                        return collected
                    return [
                        dict(row)
                        for row in (plain or [])
                        if isinstance(row, Mapping)
                        and self._op_status(row) not in _TERMINAL_OP_STATUSES
                    ]
                except Exception:
                    break
                fresh = 0
                for row in page or []:
                    if not isinstance(row, Mapping):
                        continue
                    row_id = self._op_row_id(row)
                    if row_id and row_id in seen:
                        continue
                    if row_id:
                        seen.add(row_id)
                    fresh += 1
                    if self._op_status(row) not in _TERMINAL_OP_STATUSES:
                        collected.append(dict(row))
                if len(page or []) < page_size or fresh == 0:
                    break
                offset += len(page or [])
        return collected

    def _recent_operations(self, limit: int = 100) -> list[dict[str, Any]]:
        """Best-effort recent operations page (barrier-ready stats)."""

        fn = getattr(self.server, "operations", None)
        if not callable(fn):
            return []
        try:
            rows = fn(self.bank_id, limit=limit, offset=0)
        except TypeError:
            try:
                rows = fn(self.bank_id)
            except Exception:
                return []
        except Exception:
            return []
        return [dict(row) for row in (rows or []) if isinstance(row, Mapping)]

    def _recheck_pending_by_id(
        self, pending_ops: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Drop phantom pending rows by per-id status recheck.

        The pending listing is the barrier's only view of
        non-cursor operations (consolidation included); like the
        cursor receipts (retry defect: first-page eviction), a
        listing row that the per-operation lookup reports terminal
        must not block the barrier forever. A missing per-id row
        (404/unavailable) keeps the listing verdict — conservative,
        never a mask: genuinely pending operations still block.
        """

        fn = getattr(self.server, "operation_status", None)
        if not callable(fn) or not pending_ops:
            return pending_ops
        checked: list[dict[str, Any]] = []
        for op in pending_ops:
            op_id = self._op_row_id(op)
            if not op_id:
                checked.append(op)
                continue
            try:
                row = fn(self.bank_id, op_id)
            except Exception:
                row = None
            status = self._op_status(row)
            if status in _TERMINAL_OP_STATUSES:
                continue
            if status:
                refreshed = dict(op)
                refreshed["status"] = status
                checked.append(refreshed)
            else:
                checked.append(op)
        return checked

    def _barrier_state(
        self,
    ) -> tuple[list[str], dict[str, str], list[str], list[dict[str, Any]], Any]:
        cursor_ops, _cursor_turns = self._cursor_state()
        statuses = self._cursor_statuses(cursor_ops)
        pending_ops = self._recheck_pending_by_id(self._pending_operations())
        missing = [op_id for op_id in cursor_ops if statuses.get(op_id) != "completed"]
        signature = (
            tuple(cursor_ops),
            tuple(sorted(statuses.items())),
            tuple(
                sorted((self._op_row_id(op), self._op_status(op)) for op in pending_ops)
            ),
        )
        return cursor_ops, statuses, missing, pending_ops, signature

    def _cursor_state(self) -> tuple[list[str], int | None]:
        path = (
            self._seed_tmp
            / "hindsight-codex"
            / f"{self._seed_session_id()}.retain.json"
        )
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return [], None
        if not isinstance(row, Mapping):
            return [], None
        ops = [str(op) for op in (row.get("ops") or []) if op]
        last_op = row.get("lastOp")
        if last_op and str(last_op) not in ops:
            ops.append(str(last_op))
        turns = row.get("turns")
        return ops, int(turns) if isinstance(turns, (int, float)) else None

    def _flush_via_stop(self) -> None:
        """Conditional barrier flush: one synchronous Stop re-delivery.

        The plugin Stop is idempotent for an unchanged transcript
        (cursor skip) and appends deterministically the turns the
        cursor has not submitted yet, so re-delivery is safe exactly
        here (phase-0 G1').
        """

        self._stats.flush_calls += 1
        self._call_hook_result(
            "Stop",
            {
                "hook_event_name": "Stop",
                "session_id": self._seed_session_id(),
                "transcript_path": str(self._transcript_path),
                "cwd": str(self._cwd),
            },
            home=self._seed_home,
            tmp=self._seed_tmp,
            timeout=self.config.limits.hook_timeout_s,
        )

    def _wait_barrier(
        self,
        *,
        stage_captures: int,
        stage_turn_ids: Sequence[str] = (),
    ) -> None:
        """Receipts + health + per-bank stability settle barrier.

        Ready when every cursor operation of this family is
        ``completed`` on the server (checked by per-operation id —
        the operations list is most-recent-first with default
        limit 20, so at scale completed cursor retains are evicted
        from the first page by later maintenance operations while
        the server sits idle), no operation of this bank (retain /
        batch_retain / consolidation included, counted through the
        paginated status-filtered pending listing with the
        per-bank non-terminal client filter) is pending, no
        detached writer of this family is still live, the health
        endpoint answers, and this bank's own signature (cursor
        ids + per-id statuses + pending set) has been stable for
        ``settle_s``. Deliberately NO global proxy-quiet /
        proxy_calls condition (retry2 defect 2): the route is
        shared by every family, so foreign activity legitimately
        keeps ``last_activity``/counters moving forever and a
        route-wide quiet requirement deadlocks small families
        (600s timeout at ``pending=0, missing=[]``). Detached
        handles are reaped in slices so a live writer never eats
        the budget in one wait. A synchronous Stop flush is issued
        at most once per distinct incomplete signature, only when
        cursor receipts are missing or not completed (``missing``
        non-empty or no cursor ops at all) and no writer is live
        — a pending-set change alone (e.g. consolidation churn)
        never spawns a flush (the plugin Stop is idempotent —
        phase-0 G1'). No search is ever issued for polling
        (canary-search is forbidden).
        """

        limits = self.config.limits
        stage_turns = len(stage_turn_ids) or int(stage_captures or 0)
        budget_s = max(
            float(limits.barrier_timeout_s),
            stage_turns * float(limits.barrier_turn_allowance_s),
        )
        deadline = self._clock() + budget_s
        settle_s = float(limits.settle_s)
        last_signature: Any = None
        stable_since = self._clock()
        flushed_signatures: set[Any] = set()
        last_pending_ops: list[dict[str, Any]] = []
        last_cursor_ops: list[str] = []
        last_missing: list[str] = []
        last_live_handles = 0
        last_healthy = False
        while True:
            self._reap_async(deadline=deadline)
            now = self._clock()
            cursor_ops, _statuses, missing, pending_ops, signature = (
                self._barrier_state()
            )
            live_handles = len(self._pending_async)
            # Flush only makes sense when receipts are missing or
            # incomplete; pending-only churn (consolidation coming
            # and going) must not spawn Stop re-deliveries (P1).
            flush_warranted = bool(missing or not cursor_ops)
            if (
                flush_warranted
                and live_handles == 0
                and now < deadline
                and signature not in flushed_signatures
            ):
                flushed_signatures.add(signature)
                self._flush_via_stop()
                cursor_ops, _statuses, missing, pending_ops, signature = (
                    self._barrier_state()
                )
                now = self._clock()
            last_pending_ops = pending_ops
            last_cursor_ops = list(cursor_ops)
            last_missing = list(missing)
            last_live_handles = live_handles
            # Per-bank stability only: the signature covers this
            # bank's cursor ids/statuses and pending set. Foreign
            # families' proxy activity (last_activity, route-wide
            # call counters) is deliberately excluded — it is not
            # this bank's readiness signal (retry2 defect 2).
            if signature != last_signature:
                last_signature = signature
                stable_since = now
            healthy = self._server_health()
            last_healthy = healthy
            ready = (
                bool(cursor_ops)
                and not missing
                and not pending_ops
                and live_handles == 0
                and healthy
                and (now - stable_since) >= settle_s
            )
            if ready:
                recent_ops = self._recent_operations()
                completed_retain = [
                    op
                    for op in recent_ops
                    if self._op_status(op) == "completed"
                    and self._op_type(op) in ("retain", "batch_retain")
                ]
                self._stats.retain_operations_completed = max(
                    self._stats.retain_operations_completed, len(completed_retain)
                )
                self._stats.pending_operations = 0
                seeding = [
                    op
                    for op in recent_ops
                    if str(op.get("document_id") or "").startswith(
                        _SEEDING_DOC_PREFIXES
                    )
                ]
                self._stats.seeding_operations_observed = max(
                    self._stats.seeding_operations_observed, len(seeding)
                )
                pages = [op for op in recent_ops if "page" in self._op_type(op).lower()]
                self._stats.pages_refreshed = max(
                    self._stats.pages_refreshed, len(pages)
                )
                break
            self._stats.pending_operations = len(pending_ops)
            if now >= deadline:
                self._fail(
                    f"hindsight: barrier timeout for scenario {self.scenario_id} "
                    f"(per-bank causes: "
                    f"pending_ops={len(last_pending_ops)} "
                    f"types={[self._op_type(o) for o in last_pending_ops][:5]}, "
                    f"pending_ids={[self._op_row_id(o) for o in last_pending_ops][:5]}, "
                    f"pending_statuses={[self._op_status(o) for o in last_pending_ops][:5]}, "
                    f"cursor_ops={len(last_cursor_ops)}, missing={last_missing[:5]}"
                    f"({len(last_missing)}), live_writers={last_live_handles}, "
                    f"healthy={last_healthy}, "
                    f"signature_stable_s={max(0.0, now - stable_since):.1f}, "
                    f"captures={self._stats.captures}, "
                    f"budget_s={budget_s:.0f})"
                )
            self._sleep(float(limits.poll_interval_s))
        self._settle_proxy(stage_captures=stage_captures)

    def _settle_proxy(
        self,
        *,
        stage_captures: int,
    ) -> None:
        """Telescoping settle against the shared route counters.

        Under the run lock: snapshot the proxy now, book
        ``now - baseline`` into this family's stats and the
        run-wide settled totals, then advance ``baseline = now``.
        Overlapping family windows therefore partition the route
        ledger exactly once (retry2 defect 1: the old per-family
        ``proxy_before`` snapshot re-booked the whole global delta
        to every overlapping family, inflating extraction ~7.8x).
        An empty/broken snapshot or a negative delta (counter
        reset) is a loud failure — never a delta computed from
        zero. Metered-zero is judged run-wide: fail only when
        captures were made and the run's settled LLM calls are
        still zero; a per-family zero delta caused by the
        telescope (a sibling settle already booked those calls)
        is not a failure.
        """

        with self._run_lock:
            baseline = self._ensure_telescope_baseline_locked()
            now = self._proxy_snapshot()
            if not baseline or not now:
                self._fail(
                    f"hindsight: proxy snapshot unavailable at settle for "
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
                    f"hindsight: proxy snapshot missing counters "
                    f"{missing_keys} at settle for scenario "
                    f"{self.scenario_id}; refusing partial delta"
                )

            def _delta(key: str) -> float:
                try:
                    return float(now.get(key) or 0.0) - float(baseline.get(key) or 0.0)
                except (TypeError, ValueError):
                    self._fail(
                        f"hindsight: non-numeric proxy counter {key!r} "
                        f"at settle for scenario {self.scenario_id}"
                    )
                    return 0.0  # unreachable; _fail raises

            negative = [key for key in _TELESCOPE_SETTLED_KEYS if _delta(key) < 0]
            if negative:
                self._fail(
                    f"hindsight: proxy counters moved backwards "
                    f"{negative} at settle for scenario "
                    f"{self.scenario_id} (counter reset breaks the "
                    f"telescoping baseline); refusing settle"
                )
            deltas: dict[str, float] = {
                key: _delta(key) for key in _TELESCOPE_SETTLED_KEYS
            }
            self._run_counter["hindsight_proxy_baseline"] = dict(now)
            for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                if key == "llm_cost_usd":
                    total = float(self._run_counter.get(settled_key, 0.0) or 0.0)
                    self._run_counter[settled_key] = total + deltas[key]
                else:
                    total_int = int(self._run_counter.get(settled_key, 0) or 0)
                    self._run_counter[settled_key] = total_int + int(deltas[key])
            settled_usd = float(
                self._run_counter.get("hindsight_memory_settled_usd", 0.0) or 0.0
            )
            self._run_counter["hindsight_memory_settled_usd"] = (
                settled_usd + deltas["llm_cost_usd"]
            )
            global_llm_calls = int(
                self._run_counter.get("hindsight_settled_llm_calls", 0) or 0
            )
            # Honest metering_complete (retry5 defect 3): proven
            # only when the run-wide settled totals booked so far
            # equal the route snapshot minus the pinned baseline0
            # at this settle instant — i.e. no ledger tail is known
            # to be outstanding.
            baseline0 = self._run_counter.get("hindsight_proxy_baseline0")
            reconciles = isinstance(baseline0, Mapping) and bool(baseline0)
            if reconciles:
                for key, settled_key in _TELESCOPE_SETTLED_KEYS.items():
                    try:
                        expected = float(now.get(key) or 0.0) - float(
                            baseline0.get(key) or 0.0
                        )
                        settled_total = float(
                            self._run_counter.get(settled_key, 0) or 0
                        )
                    except (TypeError, ValueError):
                        reconciles = False
                        break
                    if key == "llm_cost_usd":
                        if abs(settled_total - expected) > 1e-9:
                            reconciles = False
                            break
                    elif int(settled_total) != int(expected):
                        reconciles = False
                        break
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
                f"hindsight: metered zero for scenario {self.scenario_id} "
                f"(stage_captures={stage_captures}, "
                f"settled_llm_calls_run_wide=0); "
                f"refusing silent unmetered memory"
            )
        self._stats.metering_complete = bool(reconciles) and (
            stage_captures == 0 or global_llm_calls > 0
        )

    def settle_after_probes(self) -> None:
        """Final telescoping settle after probe reflect calls.

        The ingest barrier settle cannot see probe-fork reflect
        LLM calls (they happen after it) nor server-side reflect
        work that completes after the fork hook returns; without
        this settle they form an unbooked ledger tail
        (retry5 defect 3: ledger 546 calls vs 543 settled,
        metering_complete=False). Booking the post-probe delta
        under the same run lock keeps the telescope partition
        exact across parallel families. ``stage_captures=0``:
        metered-zero is already judged at the ingest settle.
        """

        self._settle_proxy(stage_captures=0)

    def _settle_after_probes_quiet(self, context: str) -> None:
        """Best-effort post-probe settle on a failure path.

        A secondary settle failure must not mask the primary
        probe failure: it is recorded in fork diagnostics and
        leaves metering_complete=False (via _fail) instead.
        """

        try:
            self._settle_proxy(stage_captures=0)
        except Exception as exc:  # noqa: BLE001 - recorded, not masking
            self._record_fork_error(
                f"{context}: post-probe settle failed: {type(exc).__name__}: {exc}"
            )

    # -- recall (probe-fork) -------------------------------------------------------------------

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read through the reflect-injection hook fork (no Stop ever)."""

        self.prepare()
        self._stats.recall_calls += 1
        if probe_id:
            fork_session = f"{probe_id}-{self.run_token}-fork"
            fork_turn = f"{probe_id}-fork"
        else:
            self._fork_seq += 1
            fork_session = f"fork-{self.run_token}-{self._fork_seq}"
            fork_turn = f"fork-{self._fork_seq}-fork"
        probe_label = str(probe_id or fork_session)
        # Fork-home creation failures (retry5 defect 2) must land in
        # diagnostics with the exception text, never as an uncaught
        # OSError escaping the family thread or a traceless
        # memory_error.
        try:
            self._write_home(self._fork_home, fork=True)
            self._fork_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
        except Exception as exc:
            text = (
                f"hindsight: fork home creation failed for probe {probe_label}: "
                f"{type(exc).__name__}: {exc}"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text) from exc
        _baseline = self._new_diag_events(self._fork_home)
        del _baseline
        _start_result, start_ok = self._call_hook_result(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": fork_session,
                "source": "clear",
                "cwd": str(self._cwd),
            },
            home=self._fork_home,
            tmp=self._fork_tmp,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not start_ok:
            text = (
                f"hindsight: fork SessionStart failed for probe {probe_label} "
                f"(diag: {self._new_diag_events(self._fork_home)})"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        result, prompt_ok = self._call_hook_result(
            "UserPromptSubmit",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": fork_session,
                "turn_id": fork_turn,
                "prompt": query,
                "cwd": str(self._cwd),
            },
            home=self._fork_home,
            tmp=self._fork_tmp,
            # Fork-only hook timeout (retry5 defect 1): reflect over
            # a full bank through this upstream needs far more than
            # the seeding hook_timeout_s; seeding paths keep it.
            timeout=_FORK_HOOK_TIMEOUT_S,
        )
        new_events = self._new_diag_events(self._fork_home)
        if not prompt_ok:
            # Reflect LLM calls may already have been spent
            # server-side before the hook died; book them before
            # failing so the telescope stays exact.
            self._settle_after_probes_quiet(
                f"fork UserPromptSubmit failed for probe {probe_label}"
            )
            text = (
                f"hindsight: fork UserPromptSubmit failed for probe {probe_label} "
                f"(diag: {[e for e in new_events if e.endswith('_failed')]})"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        failed = [e for e in new_events if e.endswith("_failed")]
        inner = _extract_hindsight_memory(_extract_additional_context(result))
        # Reflect synthesis unavailable (e.g. plugin-side timeout):
        # the plugin falls back to a recall injection whose
        # unavailable-synthesis lead _chunk_hindsight_recall strips —
        # that fallback is the product behaviour on the owner's
        # machine, so it is delivered and flagged in diagnostics.
        # Loud failure only when no memory block arrived at all.
        if "inject_recall_failed" in new_events or (
            "reflect_failed" in new_events and not inner.strip()
        ):
            self._settle_after_probes_quiet(
                f"fork recall failed for probe {probe_label}"
            )
            text = (
                f"hindsight: fork recall failed for probe {probe_label} "
                f"(diag: {failed})"
            )
            self._record_fork_error(text)
            raise MemoryBackendError(text)
        # Book the reflect-window LLM calls this probe just spent
        # (retry5 defect 3): without a post-probe settle they are
        # an unbooked ledger tail once the last ingest settle has
        # passed. Loud on failure — a broken snapshot at this
        # point means metering cannot be proven for the stage.
        try:
            self.settle_after_probes()
        except MemoryBackendError as exc:
            self._record_fork_error(
                f"hindsight: post-probe settle failed for probe "
                f"{probe_label}: {type(exc).__name__}: {exc}"
            )
            raise
        reflect_ok = "reflect_failed" not in new_events
        if reflect_ok:
            # The plugin injects reflect's synthesized answer as one
            # block; it is delivered whole (no benchmark cap).
            whole = _reflect_answer_text(inner)
            chunks = [whole] if whole else []
            returned_count = len(chunks)
            omitted_total = 0
            packed_text, tokens, clipped = _clip_to_budget(whole, self.budget_tokens)
            selected = [0] if chunks else []
            chunks = [packed_text] if chunks else []
        else:
            # Plugin recall fallback: every item the plugin injects is
            # delivered whole (no top_k cap, no benchmark cap); the
            # plugin's own recall max_tokens=2000 bounds them.
            clipped = False
            chunks = _chunk_hindsight_recall(inner)
            returned_count = len(chunks)
            packed_text, tokens, truncated, omitted, selected = pack_complete_context(
                chunks, self.budget_tokens
            )
            omitted_total = int(omitted)
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": HINDSIGHT_RENDER_DEVIATION,
            "probe_read_path": "plugin_hook_fork_recall_only",
            "context_limit": None,
            "returned_count": returned_count,
            "reflect_delivered_whole": reflect_ok,
            "reflect_clipped_to_budget": clipped,
            "selected_indices": selected,
            "omitted_count": omitted_total,
            "hook_failures": self._stats.hook_failures,
            "seed_recall_discarded": self._stats.seed_recall_calls,
            "bank_id": self.bank_id,
            "seeding_operations_observed": int(self._stats.seeding_operations_observed),
            "reflect_failed": "reflect_failed" in new_events,
            "reflect_timeout_ms": _FORK_REFLECT_TIMEOUT_MS,
            "fork_diag_events": list(new_events),
            "fork_errors": list(self._fork_errors),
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

    def stats(self) -> dict[str, Any]:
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
            "tool_fed": s.tool_fed,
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
            "retain_operations_completed": int(s.retain_operations_completed),
            "pending_operations": int(s.pending_operations),
            "seeding_operations_observed": int(s.seeding_operations_observed),
            "pages_refreshed": int(s.pages_refreshed),
            "flush_calls": int(s.flush_calls),
            "mcp_tool_calls": 0,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
            "fork_errors": list(self._fork_errors),
            "diagnostics": {
                "fork_errors": list(self._fork_errors),
                "bank_id": self.bank_id,
            },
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
        row["pending_operations"] = int(after.get("pending_operations") or 0)
        row["mcp_tool_calls"] = 0
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["error"] = after.get("error")
        before_fork_errors = before.get("fork_errors") or []
        after_fork_errors = after.get("fork_errors") or []
        if isinstance(before_fork_errors, list) and isinstance(after_fork_errors, list):
            row["fork_errors"] = list(after_fork_errors[len(before_fork_errors) :])
        else:
            row["fork_errors"] = list(after_fork_errors)  # type: ignore[arg-type]
        return row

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
