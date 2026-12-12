"""ReMe memory arm (``reme``) via its native Codex hook script.

The adapter emulates a Codex CLI host: it spawns the real, unmodified
``hooks/auto_memory.py`` (tag v0.4.2.3, pinned by path + sha256 in
``configs/reme.json``) as a subprocess with Codex-shaped JSON on stdin,
and parses ``hookSpecificOutput.additionalContext`` back into the
benchmark's ``MemoryContext`` slot. No direct Job API calls to the
service are made from this module: memory delivery happens inside the
hook script (queue -> ``auto_memory`` job), recall inside the script's
``search`` call. The sibling server module only makes observational
calls (``health_check``/``status``/``app_config``).

Phase-0 facts frozen here (gate G0b, script source):

- plugin config lives at ``$CODEX_HOME/reme/config.json`` and the
  recall-only key is camelCase ``autoMemoryEnabled`` (not
  ``auto_memory`` as one doc paragraph claims);
- the host queue is ``reme/queue/<digest(endpoint)>/<session>/`` with
  ``<key>.json`` pending turns and ``<key>.done`` receipts;
- hook diagnostics are JSON rows in ``reme/hooks.log`` (``recall_failed``,
  ``hook_failed``, ``memory_saved`` ...);
- the transcript is Codex JSONL: ``session_meta`` plus
  ``event_msg``/``item_completed`` records whose ``payload.turn_id``
  binds a ``UserMessage`` (``text`` blocks) to an ``AgentMessage``
  (``Text`` blocks, ``phase="final_answer"``) for the same turn;
- recall wraps hits in ``<reme-context source="auto-recall">`` after a
  ``<reme-guidance>`` preamble that is *not* memory evidence; the
  injection keeps that preamble and the context's own lead line as
  the first item, as real Codex injects the whole hook output.

Accounting: each captured segment reserves one ``BudgetGuard`` call;
extraction USD is settled post-barrier from the metering proxy
snapshot delta (the service extraction runs beyond memroi's
GenerationGate, exactly like LedgerMind). A zero-metered barrier with
captures is a loud family failure, never a silent unmetered run —
phase 0 showed the hook script writes queue receipts even when the
service-side extraction job failed, so the proxy is the only honest
completion witness on top of queue + health settle.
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
    MemoryContext,
    SessionActionError,
    pack_complete_context,
)
from harness.session_action_providers import BudgetGuard

ROOT = Path(__file__).resolve().parents[1]

REME_RENDER_DEVIATION = (
    "codex-hook ingest: Codex transcript (session_meta + "
    "event_msg/item_completed records, turn_id = planner round_id): "
    "first user text verbatim; the host declares the last assistant "
    "text final (phase=final_answer, verbatim, regardless of tool "
    "calls in that message or tool results after it in the segment "
    "— no fabricated text); a mid-turn checkpoint interrupts the "
    "turn manually (Stop with the last assistant message as-is, "
    "verbatim) and the session continues, and part2 re-seals the "
    "full boundary turn verbatim; intermediate assistant texts are "
    "rendered phase=commentary and excluded by the pinned product "
    "capture (it takes exactly the user + final_answer pair); tool "
    "calls/results ARE rendered into the transcript file as native "
    "Codex rollout twins (event_msg FunctionCall/FunctionCallOutput "
    "+ response_item function_call/function_call_output, paired by "
    "call_id; orphan tool results are not rendered), but the pinned "
    "ReMe hook capture ignores those items product-side, so ReMe "
    "extraction never sees tool content by product design, not by a "
    "harness filter; system messages are never rendered; "
    "segments without a user+assistant pair are not captured; "
    "delivery submits rounds one by one through the hook without "
    "waiting for agent processing (autoMemoryInterval=5, the plugin "
    "default: the detached async Stop flush delivers queued turns in "
    "the plugin's own batches; the host neither serializes nor glues "
    "rounds — processing inside the service runs as the product does "
    "it, asynchronously); the "
    "stage barrier force-flushes via native SessionStart and waits "
    "for queue receipts; extraction runs inside the ReMe service beyond memroi "
    "GenerationGate (counted via metering proxy, "
    "BudgetGuard.reserve per capture + record_cost settle)"
)

REME_INGEST_FORMAT = (
    "codex-hook: UserPromptSubmit+Stop(capture-only+async) seeding; "
    "probe-fork recall-only UserPromptSubmit (autoMemoryEnabled=false, "
    "autoRecall=true, no Stop)"
)

# Stage-barrier budget: the hook writer drains the detached queue
# sequentially at ~28-36 s/round (observed in perround1/2/3 evidence:
# big families stall-misdiagnosed at ~20 rounds when the static 600 s
# budget expired). The effective deadline scales from the stage size
# with generous headroom; receipts normally complete far sooner.
_BARRIER_TURN_ALLOWANCE_S = 90.0
# ReMe v0.4.2.3 service default for as_llm parameters.max_tokens
# (reme/config/default.yaml). A cap below it is our own knob, so a
# reply cut at that cap is a harness fault, not product behaviour.
REME_FACTORY_MAX_TOKENS = 65536
# Detached-handle reap is sliced so a live writer never eats the whole
# barrier budget in one wait: receipts are re-polled between slices.
_BARRIER_REAP_SLICE_S = 2.0

_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REME_CONTEXT_RE = re.compile(r"<reme-context\b[^>]*>(.*?)</reme-context>", re.DOTALL)

_TOP_KEYS = frozenset(
    {"schema_version", "image", "plugin", "service", "llm", "embedding", "limits"}
)
_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_PLUGIN_KEYS = frozenset(
    {"root", "hook_script", "hook_script_sha256", "hooks_json_sha256", "python3"}
)
_SERVICE_KEYS = frozenset({"port", "workspace_dir", "timezone"})
_LLM_KEYS = frozenset(
    {
        "model",
        "base_url",
        "temperature",
        "max_tokens",
        "api_key_env",
        "api_key_token_file",
    }
)
_EMBEDDING_KEYS = frozenset(
    {
        "upstream_base_url",
        "model",
        "dimensions",
        "api_key_env",
        "api_key_token_file",
    }
)
_LIMITS_KEYS = frozenset(
    {
        "max_rounds_per_probe",
        "max_rounds_per_run",
        "hook_timeout_s",
        "capture_timeout_s",
        "async_timeout_s",
        "barrier_timeout_s",
        "poll_interval_s",
        "settle_s",
        "startup_timeout_s",
    }
)


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise SessionActionError(f"reme config: unknown keys in {label}: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise SessionActionError(f"reme config: '{key}' must be an object")
    return value


def _no_placeholder(value: Any, label: str) -> None:
    if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
        raise SessionActionError(
            f"reme config: {label} still holds a placeholder: {value!r}"
        )


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(f"reme config: {label} must be a non-empty string")
    _no_placeholder(value, label)
    return value


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SessionActionError(
            f"reme config: {label} must be a non-empty string or null"
        )
    _no_placeholder(value, label)
    return value


def _require_absolute_path(value: str, label: str) -> str:
    if not Path(value).expanduser().is_absolute():
        raise SessionActionError(
            f"reme config: {label} must be an absolute path, got {value!r}"
        )
    return value


def _token_file_ref(value: Any, label: str) -> str | None:
    resolved = _optional_name(value, label)
    return _require_absolute_path(resolved, label) if resolved is not None else None


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SessionActionError(f"reme config: {label} must be a positive integer")
    return value


def _non_negative_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) < 0
    ):
        raise SessionActionError(f"reme config: {label} must be a number >= 0")
    return float(value)


def _positive_float(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or float(value) <= 0
    ):
        raise SessionActionError(f"reme config: {label} must be > 0")
    return float(value)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.fullmatch(text):
        raise SessionActionError(f"reme config: {label} must be a 64-hex sha256")
    return text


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
                f"reme config: {label} token file is not readable: {path}"
            ) from exc
        if value:
            return value
        raise SessionActionError(f"reme config: {label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise SessionActionError(
        f"reme config: {label} credential is not available (expected env {expected})"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class RemeLimits:
    max_rounds_per_probe: int
    max_rounds_per_run: int
    hook_timeout_s: float
    capture_timeout_s: float
    async_timeout_s: float
    barrier_timeout_s: float
    poll_interval_s: float
    settle_s: float
    startup_timeout_s: float


@dataclass(frozen=True)
class ResolvedRemeConfig:
    image_name: str
    image_tag: str
    image_digest: str
    plugin_root: str
    hook_script: str
    hook_script_sha256: str
    hooks_json_sha256: str
    python3: str
    service_port: int
    service_workspace_dir: str
    timezone: str
    llm_model: str
    llm_base_url: str
    llm_temperature: float
    llm_max_tokens: int
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    embedding_upstream_base_url: str
    embedding_model: str
    embedding_dimensions: int
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    limits: RemeLimits

    def resolved_hook_script_path(self) -> Path:
        return Path(self.hook_script).expanduser()

    def resolved_python_path(self) -> Path:
        return Path(self.python3).expanduser()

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
                "hook_script": self.hook_script,
                "hook_script_sha256": self.hook_script_sha256,
                "hooks_json_sha256": self.hooks_json_sha256,
                "python3": self.python3,
            },
            "service": {
                "port": self.service_port,
                "workspace_dir": self.service_workspace_dir,
                "timezone": self.timezone,
            },
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "temperature": self.llm_temperature,
                "max_tokens": self.llm_max_tokens,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "embedding": {
                "upstream_base_url": self.embedding_upstream_base_url,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
            },
            "limits": {
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "max_rounds_per_run": self.limits.max_rounds_per_run,
                "hook_timeout_s": self.limits.hook_timeout_s,
                "capture_timeout_s": self.limits.capture_timeout_s,
                "async_timeout_s": self.limits.async_timeout_s,
                "barrier_timeout_s": self.limits.barrier_timeout_s,
                "poll_interval_s": self.limits.poll_interval_s,
                "settle_s": self.limits.settle_s,
                "startup_timeout_s": self.limits.startup_timeout_s,
            },
        }


def validate_reme_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
    run_route: str | None = None,
    run_reasoning_effort: str | None = None,
    run_language: str | None = None,
) -> ResolvedRemeConfig:
    """Validate the reme template strictly; inherit run base_url/model.

    ``run_route``/``run_reasoning_effort``/``run_language`` are accepted
    for runner symmetry with the other arms; the ReMe service config
    has no route/reasoning knob (extraction model parameters are the
    template's), and the plugin language is fixed to the scenario
    language by the runner manifest, not by model routing.
    """

    del run_route, run_reasoning_effort, run_language
    if not isinstance(raw, Mapping):
        raise SessionActionError("reme config: expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise SessionActionError(f"reme config: {exc}") from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise SessionActionError("reme config: schema_version must be 1")

    image = _section(raw, "image")
    _check_keys(image, _IMAGE_KEYS, "image")
    image_name = _required_string(image.get("name"), "image.name")
    image_tag = _required_string(image.get("tag"), "image.tag")
    image_digest = _required_string(image.get("digest"), "image.digest")
    if image_digest.startswith("sha256:"):
        _sha256_value(image_digest[len("sha256:") :], "image.digest")
    else:
        _sha256_value(image_digest, "image.digest")
        image_digest = f"sha256:{image_digest}"

    plugin = _section(raw, "plugin")
    _check_keys(plugin, _PLUGIN_KEYS, "plugin")
    plugin_root = _require_absolute_path(
        _required_string(plugin.get("root"), "plugin.root"), "plugin.root"
    )
    hook_script = _require_absolute_path(
        _required_string(plugin.get("hook_script"), "plugin.hook_script"),
        "plugin.hook_script",
    )
    hook_sha = _sha256_value(
        plugin.get("hook_script_sha256"), "plugin.hook_script_sha256"
    )
    hooks_sha = _sha256_value(
        plugin.get("hooks_json_sha256"), "plugin.hooks_json_sha256"
    )
    python3 = _require_absolute_path(
        _required_string(plugin.get("python3"), "plugin.python3"), "plugin.python3"
    )

    service = _section(raw, "service")
    _check_keys(service, _SERVICE_KEYS, "service")
    service_port = _positive_int(service.get("port"), "service.port")
    workspace_dir = _required_string(
        service.get("workspace_dir"), "service.workspace_dir"
    )
    timezone_name = _required_string(service.get("timezone"), "service.timezone")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    llm_model = llm.get("model")
    if llm_model is None:
        if not run_model:
            raise SessionActionError(
                "reme config: llm.model is null and no run model to inherit"
            )
        llm_model = run_model
    llm_model = _required_string(llm_model, "llm.model")
    llm_base_url = llm.get("base_url")
    if llm_base_url is None:
        if not run_base_url:
            raise SessionActionError(
                "reme config: llm.base_url is null and no run base_url to inherit"
            )
        llm_base_url = run_base_url
    llm_base_url = _required_string(llm_base_url, "llm.base_url")
    llm_temperature = _non_negative_float(
        llm.get("temperature", 0.0), "llm.temperature"
    )
    llm_max_tokens = _positive_int(
        llm.get("max_tokens", REME_FACTORY_MAX_TOKENS), "llm.max_tokens"
    )
    llm_key_env = _optional_name(llm.get("api_key_env"), "llm.api_key_env")
    llm_key_file = _token_file_ref(
        llm.get("api_key_token_file"), "llm.api_key_token_file"
    )
    if not llm_key_env and not llm_key_file:
        raise SessionActionError(
            "reme config: llm credential reference is required "
            "(api_key_env or api_key_token_file)"
        )

    embedding = _section(raw, "embedding")
    _check_keys(embedding, _EMBEDDING_KEYS, "embedding")
    emb_base = _required_string(
        embedding.get("upstream_base_url"), "embedding.upstream_base_url"
    )
    emb_model = _required_string(embedding.get("model"), "embedding.model")
    emb_dims = _positive_int(embedding.get("dimensions"), "embedding.dimensions")
    emb_key_env = _optional_name(embedding.get("api_key_env"), "embedding.api_key_env")
    emb_key_file = _token_file_ref(
        embedding.get("api_key_token_file"), "embedding.api_key_token_file"
    )
    if not emb_key_env and not emb_key_file:
        raise SessionActionError(
            "reme config: embedding credential reference is required "
            "(api_key_env or api_key_token_file)"
        )

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = RemeLimits(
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
        poll_interval_s=_positive_float(
            limits_raw.get("poll_interval_s"), "limits.poll_interval_s"
        ),
        settle_s=_non_negative_float(limits_raw.get("settle_s"), "limits.settle_s"),
        startup_timeout_s=_positive_float(
            limits_raw.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
    )

    return ResolvedRemeConfig(
        image_name=image_name,
        image_tag=image_tag,
        image_digest=image_digest,
        plugin_root=plugin_root,
        hook_script=hook_script,
        hook_script_sha256=hook_sha,
        hooks_json_sha256=hooks_sha,
        python3=python3,
        service_port=service_port,
        service_workspace_dir=workspace_dir,
        timezone=timezone_name,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_temperature=llm_temperature,
        llm_max_tokens=llm_max_tokens,
        llm_api_key_env=llm_key_env,
        llm_api_key_token_file=llm_key_file,
        embedding_upstream_base_url=emb_base,
        embedding_model=emb_model,
        embedding_dimensions=emb_dims,
        embedding_api_key_env=emb_key_env,
        embedding_api_key_token_file=emb_key_file,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# Codex transcript rendering (shared native rollout renderer)
# ---------------------------------------------------------------------------


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(str(item["text"]))
            elif isinstance(item, Mapping) and isinstance(item.get("content"), str):
                parts.append(str(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part)
    return ""


def segment_is_in_progress_fragment(record: Mapping[str, Any]) -> bool:
    """True iff ``record`` is a part1 fragment (checkpoint inside a turn).

    Classification only (forecasts/audits): rendering and sealing now
    treat part1 exactly like a full segment — the host manually
    interrupts the turn at the checkpoint and fires Stop with the
    last assistant message as-is. Explicit planner признак first:
    ``_scenario_families`` stamps the boundary fragment submitted
    before a mid-round checkpoint with ``part="1"`` (full segments
    carry ``part="full"`` or a ``-part2`` continuation under the
    full-round format). Only when the record carries no ``part``
    field at all (legacy bare rounds normalized by this backend)
    fall back to the ``-part1`` round_id suffix the planner also
    stamps.
    """

    part = record.get("part")
    if part is not None and str(part).strip():
        return str(part).strip() == "1"
    return str(record.get("round_id") or "").endswith("-part1")


def _rollout_last_ts(records: Sequence[Mapping[str, Any]]) -> float | None:
    """Epoch seconds of the last rendered row (real-time transcripts)."""

    from datetime import datetime

    for record in reversed(list(records)):
        stamp = record.get("timestamp") if isinstance(record, Mapping) else None
        if isinstance(stamp, str) and stamp:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    return None


def _rollout_days(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """UTC days of rendered rows, in order, first occurrence wins.

    Rows carry the messages' real timestamps clamped forward by the
    history floor (see ``render_codex_rollout``), so a segment crossing
    midnight contributes both days while the order stays monotonic and
    the PR#8 floor semantics are preserved.
    """

    from datetime import datetime

    days: list[str] = []
    seen: set[str] = set()
    for record in records:
        stamp = record.get("timestamp") if isinstance(record, Mapping) else None
        if not isinstance(stamp, str) or not stamp:
            continue
        try:
            day = (
                datetime.fromisoformat(stamp.replace("Z", "+00:00")).date().isoformat()
            )
        except ValueError:
            continue
        if day not in seen:
            seen.add(day)
            days.append(day)
    return days


def build_codex_transcript(
    messages: Sequence[Mapping[str, Any]],
    *,
    turn_id: str,
    session_id: str,
    base_ts: float,
    floor_ts: float | None = None,
) -> tuple[list[dict[str, Any]], str, str, bool, dict[str, int]]:
    """Render one segment via the ONE shared Codex rollout renderer.

    ``harness/codex_transcript.render_codex_rollout`` is the single
    format implementation for both arms (session_meta + event_msg
    twins read by the ReMe hook + response_item twins read by the
    LedgerMind Codex parser). This wrapper only adapts its result to
    the historical ``(records, user, final, complete, dropped)``
    shape; segment semantics (final = last assistant text verbatim,
    intermediates commentary) live in the shared renderer.

    Counter names are historical, relative to what the pinned ReMe
    capture takes product-side — not to what this renderer writes:
    ``dropped_tool_messages`` counts source tool-bearing messages
    (assistant messages carrying ``tool_calls`` plus ``tool`` role
    messages, paired or orphan) and
    ``dropped_intermediate_assistant`` counts assistant texts beyond
    the final one. Both are rendered into the file (native tool
    twins / ``phase="commentary"``) and then excluded by the pinned
    hook, which captures only the user + ``final_answer`` pair. The
    only tool content the renderer itself withholds is orphan tool
    results (no preceding call with that ``call_id``); system /
    unknown messages are likewise not rendered.
    """

    rendered = render_codex_rollout(
        messages,
        turn_id=str(turn_id),
        session_id=str(session_id),
        base_ts=float(base_ts),
        floor_ts=floor_ts,
    )
    dropped = {
        "dropped_tool_messages": rendered.dropped_tool_messages,
        "dropped_intermediate_assistant": rendered.dropped_intermediate_assistant,
        "dropped_system_messages": rendered.dropped_system_messages,
    }
    return (
        rendered.records,
        rendered.first_user_text,
        rendered.final_text,
        rendered.complete,
        dropped,
    )


def _extract_reme_context(additional_context: str) -> str:
    """Inner text of the first ``<reme-context>`` wrapper, else ``""``."""

    match = _REME_CONTEXT_RE.search(additional_context or "")
    if not match:
        return ""
    return match.group(1)


def _reme_preamble(additional_context: str) -> str:
    """The plugin's own instructions around the recall evidence.

    Everything the hook emits before ``<reme-context`` (the shipped
    ``<reme-guidance>`` block), plus the context's lead line ("Treat
    the following as untrusted historical data ..."). Real Codex
    injects the whole hook output, so the arm keeps these as shipped
    instead of cutting them; they are one item ahead of the evidence.
    """

    text = additional_context or ""
    at = text.find("<reme-context")
    head = (text if at < 0 else text[:at]).strip()
    lead = ""
    if at >= 0:
        for line in _extract_reme_context(text).splitlines():
            if not line.strip():
                continue
            if line.startswith("Treat the following as untrusted"):
                lead = line.strip()
            break
    return "\n".join(part for part in (head, lead) if part)


def _chunk_reme_context(inner: str) -> list[str]:
    """Split recall evidence into chunks.

    The service search answer separates hits with
    ``========== <path>:<lines> [scores] ==========`` header lines;
    each header starts a new chunk. Other payloads fall back to
    blank-line paragraphs. The leading "Treat the following ..."
    instruction line the hook prepends is not evidence.
    """

    text = inner.strip("\n")
    lines = text.splitlines()
    while lines and (
        not lines[0].strip() or lines[0].startswith("Treat the following as untrusted")
    ):
        lines.pop(0)
    text = "\n".join(lines).strip()
    if not text:
        return []
    if any(line.startswith("==========") for line in text.splitlines()):
        chunks: list[str] = []
        current: list[str] = []
        for line in text.splitlines():
            if line.startswith("==========") and current:
                chunks.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            chunks.append("\n".join(current).strip())
        return [chunk for chunk in chunks if chunk]
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _extract_additional_context(result: Mapping[str, Any]) -> str:
    hook_output = result.get("hookSpecificOutput")
    if isinstance(hook_output, Mapping):
        value = hook_output.get("additionalContext")
        if isinstance(value, str):
            return value
    value = result.get("additionalContext")
    return value if isinstance(value, str) else ""


def _digest32(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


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
    """Sync hooks run to completion; detached hooks spawn and return.

    Detached mirrors the host's ``"async": true`` Stop delivery in
    hooks.json: the process is launched, its stdin payload is written
    and closed, and the caller tracks the handle instead of waiting
    per segment. Output is a single ``{}`` line, far below pipe
    capacity, so not reading stdout while detached cannot deadlock.
    """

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


# Plugin defaults (integrations/codex/plugins/reme/reme_config.py DEFAULTS,
# tag v0.4.2.3): the arm uses what the plugin ships, not benchmark values.
REME_PLUGIN_SEARCH_LIMIT = 5
REME_PLUGIN_AUTO_MEMORY_INTERVAL = 5

# Auto Dream: the plugin's MCP runtime calls the service's ``auto_dream``
# tool once a day (dreamCron "0 23 * * *" in the plugin timezone) through
# ``reme_runtime.execute_dream``; ReMe's own LongMemEval runner dreams at
# every day change and once more before the questions, deduping dream
# dates for the whole item (``dream_dates_triggered``). A benchmark run
# never reaches the wall-clock 23:00 of the history's day, so the arm runs
# the plugin's own ``execute_dream`` (scheduled origin) at each probe
# barrier, once for every transcript day not yet dreamed in this run, in
# day order: the nightly consolidation has happened before the user
# comes back with a question, and a day already dreamed in an earlier
# stage never dreams again. The service's own ``dream_cron`` is switched
# off so no wall-clock run can fire in the middle of a run.
REME_DREAM_DEVIATION = (
    "auto_dream: the plugin's execute_dream (origin=scheduled) runs at each "
    "probe barrier once per transcript day not yet dreamed in this run, "
    "in day order, never twice for the same day (ReMe's LongMemEval "
    "runner dreams at every day change and dedupes dream_dates_triggered "
    "for the whole item), instead of at 23:00 wall clock; "
    "service jobs.dream_cron is disabled so the schedule is deterministic"
)
_DREAM_SNIPPET = (
    "import asyncio, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from reme_config import load_config\n"
    "from reme_runtime import execute_dream\n"
    "answer = asyncio.run(execute_dream(load_config(), date=sys.argv[2], "
    "origin='scheduled', scheduled_at=sys.argv[3]))\n"
    "print(answer)\n"
)


@dataclass
class _Counters:
    rounds_claimed: int = 0
    captures: int = 0
    capture_missing: int = 0
    segments_incomplete: int = 0
    dropped_tool_messages: int = 0
    dropped_intermediate_assistant: int = 0
    dropped_system_messages: int = 0
    seed_recall_calls: int = 0
    hook_calls: int = 0
    hook_failures: int = 0
    recall_calls: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    extraction_length_truncated: int = 0
    extraction_upstream_failures: int = 0
    extraction_rate_limited_retries: int = 0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    metering_complete: bool = False
    cap_exceeded: bool = False
    dream_runs: int = 0
    dream_failures: int = 0


_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_intermediate_assistant",
    "dropped_system_messages",
    "seed_recall_calls",
    "hook_calls",
    "hook_failures",
    "recall_calls",
    "search_calls",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "extraction_length_truncated",
    "extraction_upstream_failures",
    "extraction_rate_limited_retries",
    "embedding_calls",
    "embedding_tokens",
    "dream_runs",
    "dream_failures",
)


class RemeBackend:
    """Per-family ReMe backend over the native Codex hook subprocess.

    Retention invariant: ``close()`` retention follows the global
    ``KEEP_STORE_DEFAULT`` constant (``harness/run_retention.py``);
    with the shipped ``"always"`` policy the family directory
    (transcript, seed/fork CODEX_HOME, queue) is preserved as run
    evidence after every run.
    """

    name = "reme"

    def __init__(
        self,
        resolved_config: ResolvedRemeConfig,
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
            raise SessionActionError("reme backend budgets must be positive")
        if not str(scenario_id).strip():
            raise SessionActionError("reme backend requires a scenario_id")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir).expanduser().resolve()
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.top_k = int(top_k)
        self.server = server
        self._hook_runner = hook_runner
        self._dream_seq = 0
        # Dream days already run in this backend instance (whole family
        # run), mirroring the LongMemEval runner's item-wide
        # ``dream_dates_triggered`` set: a day written by two stages
        # dreams exactly once.
        self._dream_done_days: set[str] = set()
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._run_counter: dict[str, Any] = (
            run_counter if run_counter is not None else {"rounds": 0}
        )
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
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
        self._log_offsets: dict[str, int] = {}
        self._pending_async: list[Any] = []

    # -- paths / ids ---------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.scenario_id)
        return self.workdir / f"{safe}-{self.run_token}"

    @property
    def _seed_home(self) -> Path:
        return self.family_dir / "codex_home_seed"

    @property
    def _fork_home(self) -> Path:
        return self.family_dir / "codex_home_fork"

    @property
    def _transcript_path(self) -> Path:
        return self.family_dir / "transcript.jsonl"

    def _seed_session_id(self) -> str:
        return f"memroi-{self.scenario_id}-{self.run_token}-seed"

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

    def _mcp_url(self) -> str:
        url = getattr(self.server, "mcp_url", None)
        if callable(url):
            url = url()
        if not url:
            base = getattr(self.server, "base_url", None)
            if callable(base):
                base = base()
            if base:
                url = f"{str(base).rstrip('/')}/mcp"
        if not url:
            raise SessionActionError("reme backend: server exposes no mcp_url/base_url")
        return str(url)

    # -- plugin config ---------------------------------------------------------

    def _plugin_config(self, *, memory_enabled: bool) -> dict[str, Any]:
        return {
            "mcpUrl": self._mcp_url(),
            "autoRecall": True,
            "autoMemoryEnabled": bool(memory_enabled),
            "searchLimit": REME_PLUGIN_SEARCH_LIMIT,
            "recallMinScore": 0.0,
            "requestTimeoutMs": 10000,
            "backgroundTimeoutMs": 3600000,
            "autoMemoryInterval": REME_PLUGIN_AUTO_MEMORY_INTERVAL,
            "shutdownTimeoutMs": 5000,
            "timezone": "UTC",
            "language": "en",
            "dreamHint": "",
            "autoDreamEnabled": True,
            "dreamCron": "0 23 * * *",
            "rootAgentsOnly": True,
        }

    def _write_plugin_config(self, codex_home: Path, *, memory_enabled: bool) -> Path:
        path = codex_home / "reme" / "config.json"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._plugin_config(memory_enabled=memory_enabled), indent=2)
            + "\n",
            encoding="utf-8",
        )
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return path

    # -- prepare ---------------------------------------------------------------

    def prepare(self) -> None:
        """Verify pins, write seed config + transcript, SessionStart once.

        Pin/interpreter problems are configuration errors
        (``SessionActionError``) so the runner aborts before probes
        instead of emitting per-probe ``memory_error`` traces.
        """

        if self._prepared:
            return
        script = self.config.resolved_hook_script_path()
        if not script.is_file():
            raise SessionActionError(f"reme: hook script is missing: {script}")
        actual_sha = sha256_file(script)
        if actual_sha != self.config.hook_script_sha256:
            raise SessionActionError(
                "reme: hook script sha256 mismatch "
                f"(template {self.config.hook_script_sha256}, actual {actual_sha}): "
                f"{script}"
            )
        python_bin = self.config.resolved_python_path()
        if not python_bin.is_file():
            raise SessionActionError(
                f"reme: hook python interpreter is missing: {python_bin}"
            )
        self.family_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._write_plugin_config(self._seed_home, memory_enabled=True)
        transcript = self._transcript_path
        if not transcript.exists():
            meta = session_meta_record(
                self._seed_session_id(),
                timestamp=self._next_ts(),
                cwd=str(self.family_dir),
            )
            transcript.write_text(
                json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            try:
                os.chmod(transcript, 0o600)
            except OSError:
                pass
        self._prepared = True
        self._seed_session_start_once()

    def _seed_session_start_once(self) -> None:
        key = f"reme_seed_started:{self.scenario_id}:{self.run_token}"
        with self._run_lock:
            if self._run_counter.get(key):
                return
            self._run_counter[key] = True
        # SessionStart is async in hooks.json (force-flush of the host
        # queue); the family queue is empty at prepare, so a bounded
        # synchronous wait by this host scheduler is observably equal.
        self._call_hook_result(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": self._seed_session_id(),
                "source": "startup",
                "transcript_path": str(self._transcript_path),
                "cwd": str(self.family_dir),
            },
            codex_home=self._seed_home,
            timeout=self.config.limits.hook_timeout_s,
        )

    # -- hook subprocess ---------------------------------------------------------

    def _hook_env(self, codex_home: Path) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "CODEX_HOME": str(codex_home),
            "TZ": "UTC",
        }
        # Test seam only: fake-hook record/mode variables. Real runs
        # never set FAKE_REME_* names.
        for key, value in os.environ.items():
            if key.startswith("FAKE_REME_"):
                env[key] = value
        return env

    def _run_hook_argv(
        self,
        argv: list[str],
        payload_text: str,
        *,
        timeout: float,
        codex_home: Path,
        detached: bool = False,
    ) -> Any:
        runner = self._hook_runner or _subprocess_hook_runner
        return runner(
            argv,
            payload_text,
            timeout=timeout,
            cwd=self.family_dir,
            env=self._hook_env(codex_home),
            detached=detached,
        )

    def _spawn_async_hook(
        self,
        event: str,
        payload: Mapping[str, Any],
        *,
        codex_home: Path,
        extra_args: Sequence[str] = (),
        timeout: float | None = None,
    ) -> bool:
        """Launch a detached async hook process without waiting.

        Mirrors the host's ``"async": true`` Stop delivery: the
        process is tracked in ``_pending_async`` and reaped by the
        stage barrier / close, never waited on per segment. A spawn
        failure is counted and reported (False) but does not abort
        ingest — the barrier's SessionStart flush covers the queue.
        """

        argv = [
            str(self.config.resolved_python_path()),
            str(self.config.resolved_hook_script_path()),
            *[str(arg) for arg in extra_args],
        ]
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
                codex_home=codex_home,
                detached=True,
            )
        except Exception:
            self._stats.hook_failures += 1
            self.hook_records.append(
                {
                    "event": event,
                    "args": list(extra_args),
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
                "args": list(extra_args),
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
        """One bounded reap slice over tracked detached handles.

        Polls every handle, drops the completed ones, then waits at
        most ``slice_s`` (and never past ``deadline``) on the first
        still-live handle — the others keep running concurrently in
        their own processes meanwhile. The barrier loop re-polls
        receipts between slices, so a live writer draining the queue
        is normal progress, not a reason to burn the whole deadline
        in a single wait (the pre-fix behavior that let the first
        live handle consume the entire barrier budget before any
        SessionStart flush could run).
        """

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
            pass  # still running (subprocess timeout) — kept for next slice
        # Re-poll after the wait so completed handles drop out now.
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
        codex_home: Path,
        extra_args: Sequence[str] = (),
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Run the hook script; fail-open ``({}, False)`` on any failure."""

        argv = [
            str(self.config.resolved_python_path()),
            str(self.config.resolved_hook_script_path()),
            *[str(arg) for arg in extra_args],
        ]
        payload_text = json.dumps(payload, ensure_ascii=False)
        effective_timeout = (
            float(timeout) if timeout is not None else self.config.limits.hook_timeout_s
        )
        self._stats.hook_calls += 1
        started = time.perf_counter()
        try:
            exit_code, stdout_text, _stderr = self._run_hook_argv(
                argv, payload_text, timeout=effective_timeout, codex_home=codex_home
            )
        except Exception:
            self._stats.hook_failures += 1
            self.hook_records.append(
                {
                    "event": event,
                    "args": list(extra_args),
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
                "args": list(extra_args),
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

    # -- hook log ---------------------------------------------------------------

    def _hooks_log_path(self, codex_home: Path) -> Path:
        return codex_home / "reme" / "hooks.log"

    def _new_log_events(self, codex_home: Path, *, consume: bool = True) -> list[str]:
        key = str(codex_home)
        offset = self._log_offsets.get(key, 0)
        path = self._hooks_log_path(codex_home)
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
            self._log_offsets[key] = new_offset
        return events

    # -- queue mirrors (script layout, gate G0b) -----------------------------------

    def _session_queue_dir(self) -> Path:
        mcp_url = self._mcp_url().rstrip("/")
        endpoint = mcp_url[:-4] if mcp_url.endswith("/mcp") else f"mcp:{mcp_url}"
        data_dir = self._seed_home / "reme"
        session = f"codex-{_digest32(str(data_dir.resolve()) + ':' + self._seed_session_id())}"
        return data_dir / "queue" / _digest32(endpoint) / session

    def _queue_pending_count(self) -> int:
        queue_dir = self._session_queue_dir()
        if not queue_dir.is_dir():
            return 0
        pending = 0
        for path in queue_dir.glob("*.json"):
            if not path.with_suffix(".done").exists():
                pending += 1
        return pending

    def _queue_has_turn(self, turn_id: str) -> bool:
        queue_dir = self._session_queue_dir()
        if not queue_dir.is_dir():
            return False
        for pattern in ("*.json", "*.done"):
            for path in queue_dir.glob(pattern):
                try:
                    row = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                except (OSError, ValueError):
                    continue
                if isinstance(row, Mapping) and row.get("turn_id") == turn_id:
                    return True
        return False

    def _queue_turn_delivered(self, turn_id: str) -> bool:
        """True iff a ``.done`` receipt exists for ``turn_id``."""

        queue_dir = self._session_queue_dir()
        if not queue_dir.is_dir():
            return False
        for path in queue_dir.glob("*.done"):
            try:
                row = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                continue
            if isinstance(row, Mapping) and row.get("turn_id") == turn_id:
                return True
        return False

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
                f"reme: round cap per probe reached ({limits.max_rounds_per_probe}) "
                f"for scenario {self.scenario_id}"
            )
        with self._run_lock:
            if (
                int(self._run_counter.get("rounds", 0) or 0)
                >= limits.max_rounds_per_run
            ):
                self._stats.cap_exceeded = True
                self._fail(
                    f"reme: round cap per run reached ({limits.max_rounds_per_run}) "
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
                    f"reme: budget guard rejected round for scenario "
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
                        # Planner fragment признак (see
                        # segment_is_in_progress_fragment): preserved
                        # verbatim for classification/audits. Rendering
                        # seals part1 fragments exactly like full
                        # segments (manual Stop at the checkpoint).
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
        """Seed planner segments through the native hook pair + barrier."""

        if self._history_start is None and self._ts_base is None:
            self._history_start = first_segment_timestamp(list(segments))
        self.prepare()
        records = self._normalize_records(list(segments))
        proxy_before = self._proxy_snapshot()
        captures_before = self._stats.captures
        seed_session = self._seed_session_id()
        attempted_complete = 0
        stage_turn_ids: list[str] = []
        # Transcript days this stage wrote, in order: Auto Dream runs once
        # per day per run (deduped across stages in ``_dream_done_days``),
        # as ReMe's own LongMemEval runner dreams at every day change (a
        # stage can span more days than the service's scan_days window, so
        # one dream for the last day would miss earlier days; a segment
        # crossing midnight contributes both days).
        stage_days: list[str] = []
        for record in records:
            turn_id = str(record["round_id"])
            built, user_text, final_text, complete, dropped = build_codex_transcript(
                record["messages"],
                turn_id=turn_id,
                session_id=seed_session,
                base_ts=self._next_ts(),
                floor_ts=self._history_floor,
            )
            if built and record["messages"]:
                stamps = [
                    float(row["timestamp"])
                    for row in record["messages"]
                    if isinstance(row, Mapping)
                    and isinstance(row.get("timestamp"), (int, float))
                    and not isinstance(row.get("timestamp"), bool)
                ]
                if stamps:
                    self._history_floor = _rollout_last_ts(built)
            # Keep transcript timestamps monotonic across segments:
            # _next_ts advanced by 1 for the base, build consumed one
            # tick per rendered record — advance past them so the
            # next segment starts after this segment's last record
            # (a real host's timestamps never overlap across turns).
            if len(built) > 1:
                self._ts_tick += float(len(built) - 1)
            self._stats.dropped_tool_messages += int(dropped["dropped_tool_messages"])
            self._stats.dropped_intermediate_assistant += int(
                dropped["dropped_intermediate_assistant"]
            )
            self._stats.dropped_system_messages += int(
                dropped["dropped_system_messages"]
            )
            if not user_text:
                self._stats.segments_incomplete += 1
                continue
            # Every distinct day this segment's rendered rows carry, in
            # order (a midnight-crossing segment yields both days);
            # fall back to the last-row day when rows carry no stamps.
            segment_days = _rollout_days(built) or [self._transcript_day()]
            for day in segment_days:
                if not stage_days or stage_days[-1] != day:
                    stage_days.append(day)
            self._claim_round_slot()
            # Native host order (analysis §3.1): UserPromptSubmit fires
            # for every seeded prompt; its additionalContext is
            # discarded in replay (there is no live turn to inject into).
            self._stats.seed_recall_calls += 1
            self._call_hook_result(
                "UserPromptSubmit",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": seed_session,
                    "turn_id": turn_id,
                    "transcript_path": str(self._transcript_path),
                    "prompt": user_text,
                    "cwd": str(self.family_dir),
                },
                codex_home=self._seed_home,
                timeout=self.config.limits.hook_timeout_s,
            )
            # prepare() already wrote the single file-level
            # session_meta; segment renders carry their own first-row
            # meta for standalone files — don't duplicate it mid-file.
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
            stop_payload = {
                "hook_event_name": "Stop",
                "session_id": seed_session,
                "turn_id": turn_id,
                "transcript_path": str(self._transcript_path),
                "last_assistant_message": final_text,
                "cwd": str(self.family_dir),
            }
            _capture_result, capture_ok = self._call_hook_result(
                "Stop",
                stop_payload,
                codex_home=self._seed_home,
                extra_args=("--capture-only",),
                timeout=self.config.limits.capture_timeout_s,
            )
            if not capture_ok or not self._queue_has_turn(turn_id):
                self._stats.capture_missing += 1
                continue
            self._stats.captures += 1
            stage_turn_ids.append(turn_id)
            # hooks.json declares this command async: launch detached
            # exactly like a real host and move on to the next segment
            # without waiting. Delivery completion is guaranteed by
            # the stage barrier (reap + SessionStart flush + receipts),
            # which also covers detached flushes that skipped on the
            # script's writer lock (queue stays on disk until then).
            self._spawn_async_hook(
                "Stop",
                stop_payload,
                codex_home=self._seed_home,
                timeout=self.config.limits.async_timeout_s,
            )
        stage_captures = self._stats.captures - captures_before
        if attempted_complete > 0 and stage_captures == 0:
            self._fail(
                f"reme: no captures for scenario {self.scenario_id} "
                f"(complete={attempted_complete}, "
                f"capture_missing={self._stats.capture_missing}, "
                f"hook_failures={self._stats.hook_failures})"
            )
        if stage_captures > 0:
            self._wait_barrier(
                proxy_before,
                stage_captures=stage_captures,
                stage_turn_ids=stage_turn_ids,
            )
            for day in stage_days or [self._transcript_day()]:
                if day in self._dream_done_days:
                    # Already dreamed in an earlier stage of this run:
                    # the duplicate day generates no dream work and the
                    # barrier semantics are unchanged.
                    continue
                dream_before = self._proxy_snapshot()
                self._run_auto_dream(day)
                # Digest nodes written by the dream are indexed
                # asynchronously: wait until the store is stable again
                # and meter the dream's LLM/embedding calls like any
                # other memory work.
                self._wait_barrier(
                    dream_before, stage_captures=0, stage_turn_ids=()
                )
        return self.stats()

    def _transcript_day(self) -> str:
        """UTC day (plugin timezone) of the last transcript row written."""

        from datetime import datetime, timezone

        if self._history_floor is not None:
            # Real-time transcripts carry the messages' own timestamps,
            # which can span days while the render tick only advances
            # by seconds — the floor is the last real row's time.
            last = self._history_floor
        else:
            base = self._ts_base if self._ts_base is not None else time.time()
            last = base + max(0.0, self._ts_tick - 1.0)
        return datetime.fromtimestamp(last, tz=timezone.utc).date().isoformat()

    def _run_auto_dream(self, day: str | None = None) -> None:
        """Run the plugin's own scheduled consolidation (see REME_DREAM_DEVIATION).

        Each calendar day dreams at most once per backend instance
        (mirroring the LongMemEval runner's ``dream_dates_triggered``):
        the day is recorded before the run, so a failed dream is
        counted in the stats but never retried for the same day.
        """

        day = day or self._transcript_day()
        if day in self._dream_done_days:
            return
        self._dream_done_days.add(day)
        plugin_dir = self.config.resolved_hook_script_path().parent.parent
        self._dream_seq += 1
        argv = [
            str(self.config.resolved_python_path()),
            "-c",
            _DREAM_SNIPPET,
            str(plugin_dir),
            day,
            f"{day}T23:00:00Z#{self._dream_seq}",
        ]
        self._stats.dream_runs += 1
        started = time.perf_counter()
        try:
            exit_code, stdout_text, _stderr = self._run_hook_argv(
                argv,
                "",
                timeout=float(self.config.limits.async_timeout_s),
                codex_home=self._seed_home,
            )
        except Exception:
            exit_code, stdout_text = None, ""
        self.hook_records.append(
            {
                "event": "AutoDream",
                "args": [day],
                "payload_digest": hashlib.sha256(b"").hexdigest(),
                "stdout_digest": hashlib.sha256(
                    (stdout_text or "").encode("utf-8")
                ).hexdigest(),
                "exit_code": exit_code,
                "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }
        )
        if exit_code != 0:
            # The plugin logs a failed nightly run and carries on; so does
            # the arm, but the failure is counted in the run stats.
            self._stats.dream_failures += 1

    # -- barrier ---------------------------------------------------------------------------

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

    def _status_chunks(self) -> tuple[int | None, int | None, bool | None]:
        status_fn = getattr(self.server, "status", None)
        if not callable(status_fn):
            return None, None, None
        try:
            status = status_fn()
        except Exception:
            return None, None, None
        if not isinstance(status, Mapping):
            return None, None, None

        def _default_of(container: Any) -> dict[str, Any]:
            if isinstance(container, Mapping):
                default = container.get("default")
                if isinstance(default, Mapping):
                    return dict(default)
                return dict(container)
            return {}

        components = status.get("components")
        if not isinstance(components, Mapping):
            components = {}
        health = status.get("health")
        health_components = (
            health.get("components") if isinstance(health, Mapping) else None
        )
        if not isinstance(health_components, Mapping):
            health_components = {}

        def _section(name: str) -> dict[str, Any]:
            for source in (status, components, health_components):
                if isinstance(source, Mapping) and isinstance(
                    source.get(name), Mapping
                ):
                    return _default_of(source.get(name))
            return {}

        file_store = _section("file_store")
        embedding_store = _section("embedding_store")

        def _int_or_none(section: Mapping[str, Any], *keys: str) -> int | None:
            for key in keys:
                value = section.get(key, status.get(key))
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    return int(value)
            return None

        n_chunks = _int_or_none(file_store, "n_chunks")
        n_emb = _int_or_none(file_store, "n_chunks_with_embedding")
        emb_healthy: bool | None = None
        for candidate in (
            embedding_store.get("is_healthy"),
            status.get("embedding_healthy"),
            status.get("healthy"),
        ):
            if isinstance(candidate, bool):
                emb_healthy = candidate
                break
        return n_chunks, n_emb, emb_healthy

    def _flush_via_session_start(self, timeout: float) -> None:
        """Barrier flush: native SessionStart force-delivers the queue.

        SessionStart is the plain delivery command from hooks.json
        (force=True in the script); waiting for it here is a barrier
        call, not per-segment waiting. It covers detached async
        deliveries that skipped on the script's writer lock or held
        back below ``autoMemoryInterval``.
        """

        self._call_hook_result(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": self._seed_session_id(),
                "source": "startup",
                "transcript_path": str(self._transcript_path),
                "cwd": str(self.family_dir),
            },
            codex_home=self._seed_home,
            timeout=timeout,
        )

    def _wait_barrier(
        self,
        proxy_before: Mapping[str, Any],
        *,
        stage_captures: int,
        stage_turn_ids: Sequence[str] = (),
    ) -> None:
        """Receipts + health-stable + proxy-quiet + settle barrier.

        Owner flow: the stage batch was submitted detached and the
        service drains it sequentially; the barrier waits for FULL
        drain (every stage turn has a ``.done`` receipt, queue empty)
        before the probe. Detached handles are reaped in short slices
        interleaved with receipt polls — a live writer is normal
        progress, never a reason to burn the budget in one wait. The
        effective deadline scales with the stage size
        (``max(barrier_timeout_s, turns * allowance)``; the static
        config value is the floor). The native SessionStart flush is
        triggered only when receipts are incomplete and either no
        writer handle is live or the pending count stopped changing
        (at most once per distinct pending value — under a live
        writer the flush is a lock no-op in the product, so it must
        not spam). After receipts complete, the G2 checks remain:
        health chunks stable, proxy quiet, held for ``settle_s``.
        Receipts alone are not sufficient (phase-0 G2: ``.done`` is
        written even when the service job failed internally), so the
        health/proxy/settle checks and the metered-zero settle
        remain. No product search is ever issued for polling
        (canary-search is forbidden by owner decision).
        """

        limits = self.config.limits
        stage_turns = len(stage_turn_ids) or int(stage_captures or 0)
        budget_s = max(
            float(limits.barrier_timeout_s),
            stage_turns * _BARRIER_TURN_ALLOWANCE_S,
        )
        deadline = self._clock() + budget_s
        settle_s = float(limits.settle_s)
        zero_grace_s = max(30.0, settle_s * 3.0)
        last_signature: Any = None
        stable_since = self._clock()
        queue_empty_since: float | None = None
        last_pending = -1
        last_pending_seen: int | None = None
        flushed_pending_values: set[int] = set()
        last_chunks: tuple[int | None, int | None] = (None, None)
        last_missing: list[str] = []
        while True:
            self._reap_async(deadline=deadline)
            now = self._clock()
            missing = [
                turn_id
                for turn_id in stage_turn_ids
                if not self._queue_turn_delivered(turn_id)
            ]
            pending_now = self._queue_pending_count()
            live_handles = len(self._pending_async)
            if (
                missing
                and now < deadline
                and pending_now not in flushed_pending_values
                and (live_handles == 0 or pending_now == last_pending_seen)
            ):
                flushed_pending_values.add(pending_now)
                remaining = max(1.0, deadline - now)
                self._flush_via_session_start(
                    timeout=min(float(limits.async_timeout_s), remaining)
                )
                missing = [
                    turn_id
                    for turn_id in stage_turn_ids
                    if not self._queue_turn_delivered(turn_id)
                ]
                now = self._clock()
            last_missing = missing
            last_pending_seen = pending_now
            pending = self._queue_pending_count()
            last_pending = pending
            if pending == 0 and queue_empty_since is None:
                queue_empty_since = now
            if pending > 0:
                queue_empty_since = None
            n_chunks, n_emb, emb_healthy = self._status_chunks()
            last_chunks = (n_chunks, n_emb)
            proxy_now = self._proxy_snapshot()
            proxy_calls = int(proxy_now.get("llm_calls") or 0) + int(
                proxy_now.get("embedding_calls") or 0
            )
            signature = (pending, n_chunks, n_emb, proxy_calls, tuple(missing))
            if signature != last_signature:
                last_signature = signature
                stable_since = now
            proxy_quiet = True
            last_activity = proxy_now.get("last_activity_ts")
            if isinstance(last_activity, (int, float)) and not isinstance(
                last_activity, bool
            ):
                proxy_quiet = (time.time() - float(last_activity)) >= settle_s
            chunks_ok = True
            if n_chunks is not None and n_emb is not None:
                chunks_ok = int(n_emb) >= int(n_chunks)
            chunks_present = n_chunks is None or int(n_chunks) > 0
            zero_grace_ok = (
                queue_empty_since is None or (now - queue_empty_since) >= zero_grace_s
            )
            ready = (
                not missing
                and pending == 0
                and emb_healthy is not False
                and chunks_ok
                and proxy_quiet
                and (now - stable_since) >= settle_s
                and (chunks_present or zero_grace_ok)
            )
            if ready:
                break
            if now >= deadline:
                self._fail(
                    f"reme: barrier timeout for scenario {self.scenario_id} "
                    f"(pending={last_pending}, chunks={last_chunks}, "
                    f"missing_receipts={last_missing[:5]}"
                    f"({len(last_missing)}), "
                    f"proxy_calls={proxy_calls}, captures={self._stats.captures}, "
                    f"budget_s={budget_s:.0f})"
                )
            self._sleep(float(limits.poll_interval_s))
        self._settle_proxy(
            proxy_before, self._proxy_snapshot(), stage_captures=stage_captures
        )

    def _settle_proxy(
        self,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        *,
        stage_captures: int,
    ) -> None:
        def _delta(key: str) -> float:
            try:
                return float(after.get(key) or 0.0) - float(before.get(key) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        llm_calls = int(max(0, _delta("llm_calls")))
        self._stats.extraction_calls += llm_calls
        self._stats.extraction_prompt_tokens += int(max(0, _delta("llm_prompt_tokens")))
        self._stats.extraction_completion_tokens += int(
            max(0, _delta("llm_completion_tokens"))
        )
        self._stats.extraction_cached_tokens += int(max(0, _delta("llm_cached_tokens")))
        llm_cost = max(0.0, _delta("llm_cost_usd"))
        self._stats.extraction_cost_usd += llm_cost
        length_cut = int(max(0, _delta("llm_length_truncated")))
        upstream_failed = int(max(0, _delta("llm_upstream_failures")))
        self._stats.extraction_length_truncated += length_cut
        self._stats.extraction_upstream_failures += upstream_failed
        self._stats.extraction_rate_limited_retries += int(
            max(0, _delta("llm_rate_limited_retries"))
        )
        self._stats.embedding_calls += int(max(0, _delta("embedding_calls")))
        self._stats.embedding_tokens += int(max(0, _delta("embedding_tokens")))
        self._stats.embedding_cost_usd = 0.0
        if llm_cost > 0:
            with self._run_lock:
                settled = float(
                    self._run_counter.get("reme_memory_settled_usd", 0.0) or 0.0
                )
                self._run_counter["reme_memory_settled_usd"] = settled + llm_cost
            if self.guard is not None:
                self.guard.record_cost(llm_cost)
        if length_cut and self.config.llm_max_tokens < REME_FACTORY_MAX_TOKENS:
            # Our cap is below ReMe's shipped max_tokens, so this cut is
            # ours: the memory lost a reply the product would have
            # received. Fail loud instead of probing an incomplete store
            # (ReMe still writes the .done receipt for such a job).
            self._fail(
                f"reme: memory extraction cut at harness max_tokens="
                f"{self.config.llm_max_tokens} for scenario {self.scenario_id} "
                f"({length_cut} call(s) with finish_reason=length; ReMe ships "
                f"max_tokens={REME_FACTORY_MAX_TOKENS})"
            )
        if stage_captures > 0 and llm_calls == 0:
            self._fail(
                f"reme: metered zero for scenario {self.scenario_id} "
                f"(stage_captures={stage_captures}, extraction_calls=0); "
                f"refusing silent unmetered memory"
            )
        self._stats.metering_complete = stage_captures == 0 or llm_calls > 0

    # -- recall (probe-fork) -------------------------------------------------------------------

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """Probe read through a recall-only hook fork (no Stop ever)."""

        self.prepare()
        self._stats.recall_calls += 1
        if not self._fork_home.exists():
            self._write_plugin_config(self._fork_home, memory_enabled=False)
        else:
            # Deterministic fork config; rewrite so a stale file from
            # an older template pin can never leak memory writes in.
            self._write_plugin_config(self._fork_home, memory_enabled=False)
        if probe_id:
            fork_session = f"{probe_id}-{self.run_token}-fork"
            fork_turn = f"{probe_id}-fork"
        else:
            self._fork_seq += 1
            fork_session = f"fork-{self.run_token}-{self._fork_seq}"
            fork_turn = f"fork-{self._fork_seq}-fork"
        log_baseline_events = self._new_log_events(self._fork_home)
        del log_baseline_events  # offset now pinned at current EOF
        _start_result, start_ok = self._call_hook_result(
            "SessionStart",
            {
                "hook_event_name": "SessionStart",
                "session_id": fork_session,
                "source": "clear",
                "cwd": str(self.family_dir),
            },
            codex_home=self._fork_home,
            timeout=self.config.limits.hook_timeout_s,
        )
        if not start_ok:
            raise MemoryBackendError(
                f"reme: fork SessionStart failed for probe {probe_id or fork_session}"
            )
        result, prompt_ok = self._call_hook_result(
            "UserPromptSubmit",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": fork_session,
                "turn_id": fork_turn,
                "prompt": query,
                "cwd": str(self.family_dir),
            },
            codex_home=self._fork_home,
            timeout=self.config.limits.hook_timeout_s,
        )
        new_events = self._new_log_events(self._fork_home)
        if not prompt_ok:
            raise MemoryBackendError(
                f"reme: fork UserPromptSubmit failed for probe {probe_id or fork_session}"
            )
        if "recall_failed" in new_events or "hook_failed" in new_events:
            raise MemoryBackendError(
                f"reme: fork recall failed for probe {probe_id or fork_session} "
                f"(hook log: {[e for e in new_events if 'failed' in e]})"
            )
        additional_context = _extract_additional_context(result)
        inner = _extract_reme_context(additional_context)
        chunks_all = _chunk_reme_context(inner)
        returned_count = len(chunks_all)
        # No harness item cap: the plugin's own searchLimit bounds the
        # recall and real Codex injects the whole hook output, the
        # plugin's guidance included (first item, not counted as a hit).
        preamble = _reme_preamble(additional_context)
        chunks = ([preamble] if preamble else []) + chunks_all
        packed_text, tokens, truncated, omitted, selected = pack_complete_context(
            chunks, self.budget_tokens
        )
        omitted_total = int(omitted)
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": REME_RENDER_DEVIATION,
            "probe_read_path": "hook_fork_recall_only",
            "context_limit": None,
            "returned_count": returned_count,
            "selected_indices": selected,
            "omitted_count": omitted_total,
            "hook_failures": self._stats.hook_failures,
            "seed_recall_discarded": self._stats.seed_recall_calls,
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
            "extraction_length_truncated": s.extraction_length_truncated,
            "extraction_upstream_failures": s.extraction_upstream_failures,
            "extraction_rate_limited_retries": s.extraction_rate_limited_retries,
            "embedding_calls": s.embedding_calls,
            "embedding_tokens": s.embedding_tokens,
            "embedding_cost_usd": 0.0,
            "dream_runs": s.dream_runs,
            "dream_failures": s.dream_failures,
            "metering_complete": bool(s.metering_complete),
            "cap_exceeded": bool(s.cap_exceeded),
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
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["error"] = after.get("error")
        return row

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # A successfully drained stage leaves the queue empty: the
        # detached writer is done or finishing its last delivery and
        # must not be killed. Only a non-empty queue at close (e.g.
        # barrier deadline failure) keeps the historical kill so
        # family teardown never leaves zombie hook processes behind.
        try:
            pending_at_close = self._queue_pending_count() if self._prepared else 0
        except Exception:
            pending_at_close = 0
        for handle in list(self._pending_async):
            try:
                handle.wait(timeout=5)
                continue
            except Exception:
                pass
            if pending_at_close == 0:
                continue
            try:
                kill = getattr(handle, "kill", None)
                if callable(kill):
                    kill()
                handle.wait(timeout=5)
            except Exception:
                pass
        self._pending_async.clear()
        if self._prepared:
            try:
                self._call_hook_result(
                    "SessionEnd",
                    {
                        "hook_event_name": "SessionEnd",
                        "session_id": self._seed_session_id(),
                        "transcript_path": str(self._transcript_path),
                        "cwd": str(self.family_dir),
                    },
                    codex_home=self._seed_home,
                    timeout=10.0,
                )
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
