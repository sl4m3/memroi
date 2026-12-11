"""Memobase self-hosted memory arm (``memobase``) for the action-task benchmark.

Memobase (memodb-io, Apache-2.0) is a user-profile and event memory
server. Its documented integration for an LLM application is the
insert / flush / context cycle of the official Python SDK
(``memobase`` on PyPI), the same cycle its OpenAI patch
(``memobase.patch.openai``) runs around every chat completion:

* conversation turns go in as ``ChatBlob`` messages
  (``user.insert(ChatBlob(messages=[...]))``); each message may carry
  ``created_at``, the time the message really happened ("internal
  timestamp", docs ``features/message.mdx``), which the server puts in
  front of the line it shows its extraction model;
* the server buffers blobs per user and processes the buffer into a
  structured profile and an event timeline once the buffer passes
  ``max_chat_blob_buffer_token_size`` (default 1024 tokens) or when the
  application calls ``user.flush()``;
* before a reply the application calls ``user.context(...)``, which
  returns one ready-to-inject memory prompt (profile + events); passing
  recent ``chats`` is an optional extra the default path does not use.

This arm runs exactly that, against a **self-hosted** Memobase server
(the developer's own docker-compose stack: ``pgvector/pgvector:pg17``,
``redis:7.4`` and the pinned ``ghcr.io/memodb-io/memobase`` image, see
``harness/memobase_server.py``). Nothing in this arm talks to Memobase
Cloud.

Run order per scenario family (one Memobase user per family):

1. scenario ingestion: each planner record (a whole round, or a
   boundary fragment of one) becomes one ``ChatBlob`` inserted with
   ``sync=True``, so a buffer flush that the insert triggers finishes
   before the next record goes in (history order is kept);
2. the memory's own processing: ``user.flush(sync=True)`` on the
   remaining buffer -- the product's explicit "process now" call;
3. the probe: ``user.context()`` with every parameter at the shipped
   default, as a user gets it from the developer's default path: the
   SDK's and the server's ``max_token_size`` default is 1000 (the OpenAI
   patch's ``max_context_size=1000`` too), and the README's
   ``u.context(...)`` and the OpenAI patch both call ``context`` without
   ``chats`` (the optional context-aware search of docs
   ``features/context`` is not turned on). The benchmark adds no cap of
   its own: Memobase's 1000-token limit is the only one.

Server configuration is the shipped default (the upstream
``config.yaml.example`` sets nothing but the LLM key): the default
profile slots, buffer sizes, prompt language and event settings are not
touched. Only the endpoints, the model names and the embedding size are
set, because the benchmark's shared model and embedder replace OpenAI.

``ChatBlob`` messages carry only ``role`` (``user``/``assistant``),
``content``, ``alias`` and ``created_at``. Tool calls and tool results
have no place in that format, so they are not sent (and are counted),
as in the developer's OpenAI patch, which stores the user message and
the assistant's text reply only. ``system`` messages are not sent.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from harness.codex_transcript import as_text, iso_ts
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    token_count,
)

MEMOBASE_SERVER_VERSION = "0.0.42"
MEMOBASE_SDK_PIN = "0.0.27"
# ``User.context(max_token_size=1000)`` in SDK 0.0.27 (core/entry.py) and
# the server's GET /users/context default (api_layer/context.py): the
# memory's own injection limit, used whenever the benchmark sets no cap.
MEMOBASE_CONTEXT_MAX_TOKEN_SIZE = 1000
# Server-side defaults of GET /api/v1/users/context (memobase_server
# api_layer/context.py, v0.0.42). The arm passes only max_token_size
# and chats; these are recorded in the manifest so a reader can see
# nothing else was tuned.
MEMOBASE_CONTEXT_DEFAULTS: dict[str, Any] = {
    "prefer_topics": None,
    "only_topics": None,
    "max_subtopic_size": None,
    "topic_limits_json": None,
    "profile_event_ratio": 0.6,
    "require_event_summary": False,
    "event_similarity_threshold": 0.2,
    "time_range_in_days": 180,
    "customize_context_prompt": None,
    "full_profile_and_only_search_event": True,
    "fill_window_with_events": False,
}
MEMOBASE_RENDER_DEVIATION = (
    "memobase self-hosted server 0.0.42 with the official Python SDK 0.0.27 "
    "(insert/flush/context cycle of the SDK docs and its OpenAI patch): one "
    "Memobase user per scenario family; each planner record (whole round or "
    "boundary fragment) is one ChatBlob of its user and assistant text "
    "messages with created_at = the real message time, inserted with "
    "sync=True in history order; tool calls, tool results and system "
    "messages are not sent (ChatBlob has no field for them). After the "
    "stage the remaining buffer is processed with flush(sync=True). The "
    "probe injects user.context() with every context parameter at the "
    "shipped default (max_token_size=1000, the SDK and server default and "
    "the OpenAI patch's max_context_size) and no chats, as the README and "
    "the developer's OpenAI patch call it; no benchmark cap is added. Server config is the shipped default except the LLM and "
    "embedding endpoints, model names and embedding size. Inserts are "
    "retried on transient failures and are not idempotent: a blob the "
    "server committed before the reply was lost can be stored twice "
    "(counted in retried_inserts)."
)

_TRANSIENT_MARKERS = (
    "429",
    "502",
    "503",
    "504",
    "rate limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
)
_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "image",
        "database",
        "redis",
        "sdk",
        "service",
        "llm",
        "embedding",
        "limits",
    }
)
_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_SDK_KEYS = frozenset({"package", "version", "wheel_sha256"})
_SERVICE_KEYS = frozenset({"port", "project_id"})
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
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
        "max_rounds_per_family",
        "max_rounds_per_run",
        "startup_timeout_s",
        "request_timeout_s",
        "insert_max_retries",
        "context_max_retries",
    }
)


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"memobase config: {message}")


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise _fail(f"unknown {label} keys: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _fail(f"{label} still holds a template placeholder")
    return value.strip()


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _string(value, label)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return int(value)


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail(f"{label} must be a non-negative integer")
    return int(value)


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(f"{label} must be a positive number")
    return float(value)


def _pinned_tag(value: Any, label: str) -> str:
    tag = _string(value, label)
    if "latest" in tag:
        raise _fail(f"{label} must be a pinned version, not latest")
    return tag


def _digest(value: Any, label: str) -> str:
    text = _string(value, label)
    core = text[len("sha256:") :] if text.startswith("sha256:") else text
    if not _SHA256_RE.match(core):
        raise _fail(f"{label} must be a sha256 digest")
    return f"sha256:{core}"


@dataclass(frozen=True)
class PinnedImage:
    name: str
    tag: str
    digest: str

    @property
    def ref(self) -> str:
        return f"{self.name}:{self.tag}@{self.digest}"


def _image(raw: Mapping[str, Any], key: str) -> PinnedImage:
    section = _section(raw, key)
    _check_keys(section, _IMAGE_KEYS, key)
    return PinnedImage(
        name=_string(section.get("name"), f"{key}.name"),
        tag=_pinned_tag(section.get("tag"), f"{key}.tag"),
        digest=_digest(section.get("digest"), f"{key}.digest"),
    )


@dataclass(frozen=True)
class ResolvedMemobaseConfig:
    image: PinnedImage
    database: PinnedImage
    redis: PinnedImage
    sdk_package: str
    sdk_version: str
    sdk_wheel_sha256: str
    service_port: int
    project_id: str
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    embedding_upstream_base_url: str
    embedding_model: str
    embedding_dimensions: int
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    max_rounds_per_family: int
    max_rounds_per_run: int
    startup_timeout_s: float
    request_timeout_s: float
    insert_max_retries: int
    context_max_retries: int
    reasoning_effort: str | None = None

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "image": self.image.ref,
            "database": self.database.ref,
            "redis": self.redis.ref,
            "sdk": {
                "package": self.sdk_package,
                "version": self.sdk_version,
                "wheel_sha256": self.sdk_wheel_sha256,
            },
            "service": {"port": self.service_port, "project_id": self.project_id},
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
                "reasoning_effort": self.reasoning_effort,
            },
            "embedding": {
                "upstream_base_url": self.embedding_upstream_base_url,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
            },
            "limits": {
                "max_rounds_per_family": self.max_rounds_per_family,
                "max_rounds_per_run": self.max_rounds_per_run,
                "startup_timeout_s": self.startup_timeout_s,
                "request_timeout_s": self.request_timeout_s,
                "insert_max_retries": self.insert_max_retries,
                "context_max_retries": self.context_max_retries,
            },
        }


def validate_memobase_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
) -> ResolvedMemobaseConfig:
    """Validate the memobase template strictly; inherit run model/url."""

    if not isinstance(raw, Mapping):
        raise _fail("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")

    image = _image(raw, "image")
    database = _image(raw, "database")
    redis = _image(raw, "redis")

    sdk = _section(raw, "sdk")
    _check_keys(sdk, _SDK_KEYS, "sdk")
    sdk_package = _string(sdk.get("package"), "sdk.package")
    sdk_version = _pinned_tag(sdk.get("version"), "sdk.version")
    # Recorded expected release-wheel sha, kept for provenance only: it
    # is not recomputed at runtime (an installed package exposes no
    # wheel hash to compare against), so only the version is checked.
    wheel = _string(sdk.get("wheel_sha256"), "sdk.wheel_sha256")
    if not _SHA256_RE.match(wheel):
        raise _fail("sdk.wheel_sha256 must be a 64-hex sha256")

    service = _section(raw, "service")
    _check_keys(service, _SERVICE_KEYS, "service")
    port = _positive_int(service.get("port", 8000), "service.port")
    project_id = _string(
        service.get("project_id", "memobase_dev"), "service.project_id"
    )

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    model = llm.get("model") if llm.get("model") is not None else run_model
    base_url = llm.get("base_url") if llm.get("base_url") is not None else run_base_url
    llm_model = _string(model, "llm.model (or the run model)")
    llm_base_url = _string(base_url, "llm.base_url (or the run base_url)")
    llm_env = _optional_string(llm.get("api_key_env"), "llm.api_key_env")
    llm_file = _optional_string(llm.get("api_key_token_file"), "llm.api_key_token_file")
    if not llm_env and not llm_file:
        raise _fail("llm needs api_key_env or api_key_token_file")

    embedding = _section(raw, "embedding")
    _check_keys(embedding, _EMBEDDING_KEYS, "embedding")
    emb_env = _optional_string(embedding.get("api_key_env"), "embedding.api_key_env")
    emb_file = _optional_string(
        embedding.get("api_key_token_file"), "embedding.api_key_token_file"
    )
    if not emb_env and not emb_file:
        raise _fail("embedding needs api_key_env or api_key_token_file")

    limits = _section(raw, "limits")
    _check_keys(limits, _LIMITS_KEYS, "limits")
    return ResolvedMemobaseConfig(
        image=image,
        database=database,
        redis=redis,
        sdk_package=sdk_package,
        sdk_version=sdk_version,
        sdk_wheel_sha256=wheel,
        service_port=port,
        project_id=project_id,
        llm_model=llm_model,
        llm_base_url=llm_base_url.rstrip("/"),
        llm_api_key_env=llm_env,
        llm_api_key_token_file=llm_file,
        embedding_upstream_base_url=_string(
            embedding.get("upstream_base_url"), "embedding.upstream_base_url"
        ).rstrip("/"),
        embedding_model=_string(embedding.get("model"), "embedding.model"),
        embedding_dimensions=_positive_int(
            embedding.get("dimensions"), "embedding.dimensions"
        ),
        embedding_api_key_env=emb_env,
        embedding_api_key_token_file=emb_file,
        max_rounds_per_family=_positive_int(
            limits.get("max_rounds_per_family", 240), "limits.max_rounds_per_family"
        ),
        max_rounds_per_run=_positive_int(
            limits.get("max_rounds_per_run", 4000), "limits.max_rounds_per_run"
        ),
        startup_timeout_s=_positive_float(
            limits.get("startup_timeout_s", 180), "limits.startup_timeout_s"
        ),
        request_timeout_s=_positive_float(
            limits.get("request_timeout_s", 900), "limits.request_timeout_s"
        ),
        insert_max_retries=_non_negative_int(
            limits.get("insert_max_retries", 2), "limits.insert_max_retries"
        ),
        context_max_retries=_non_negative_int(
            limits.get("context_max_retries", 2), "limits.context_max_retries"
        ),
    )


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env wins, else token file)."""

    import os
    from pathlib import Path

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise _fail(f"{label} token file is not readable: {path}") from exc
        if value:
            return value
        raise _fail(f"{label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise _fail(f"{label} credential is not available (expected env {expected})")


def memobase_sdk_installed_version() -> str:
    try:
        return importlib.metadata.version("memobase")
    except importlib.metadata.PackageNotFoundError:
        return ""


# ---------------------------------------------------------------------------
# Record rendering: corpus messages -> ChatBlob messages
# ---------------------------------------------------------------------------


@dataclass
class RecordCounts:
    user_messages: int = 0
    assistant_messages: int = 0
    tool_calls_dropped: int = 0
    tool_results_dropped: int = 0
    system_dropped: int = 0
    empty_dropped: int = 0
    timestamps_passed: int = 0
    timestamps_missing: int = 0


def chat_blob_messages(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], RecordCounts]:
    """One planner record as the ``ChatBlob`` messages Memobase reads.

    Only ``user`` and ``assistant`` messages with text are kept, in
    source order, each with ``created_at`` set to the recorded message
    time (ISO 8601, UTC). Tool calls on an assistant message are not
    representable and are counted; an assistant message that is only a
    tool call is dropped. ``tool`` and ``system`` messages are counted
    and dropped.
    """

    out: list[dict[str, str]] = []
    counts = RecordCounts()
    for message in messages:
        role = str(message.get("role") or "")
        if role == "system":
            counts.system_dropped += 1
            continue
        if role == "tool":
            counts.tool_results_dropped += 1
            continue
        if role not in {"user", "assistant"}:
            counts.empty_dropped += 1
            continue
        if role == "assistant":
            calls = message.get("tool_calls")
            if isinstance(calls, Sequence) and not isinstance(calls, (str, bytes)):
                counts.tool_calls_dropped += len(calls)
        content = as_text(message.get("content"))
        if not content.strip():
            counts.empty_dropped += 1
            continue
        row: dict[str, str] = {"role": role, "content": content}
        timestamp = message.get("timestamp")
        if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
            row["created_at"] = iso_ts(float(timestamp))
            counts.timestamps_passed += 1
        else:
            counts.timestamps_missing += 1
        out.append(row)
        if role == "user":
            counts.user_messages += 1
        else:
            counts.assistant_messages += 1
    return out, counts


def expected_inserts(segments: Sequence[Mapping[str, Any]]) -> int:
    """Offline count of ChatBlob inserts a planner stage will make."""

    return sum(
        1 for record in segments if chat_blob_messages(record.get("messages") or ())[0]
    )


def fit_context(text: str, budget_tokens: int | None) -> tuple[str, int, bool, int]:
    """Keep the context prompt's leading whole lines inside the budget.

    Memobase's ``max_token_size`` bounds the profile and event content
    with its own tokenizer, not the final prompt string; the shared
    budget is counted with the benchmark tokenizer. If the prompt is
    over, whole lines are dropped from the end. ``None`` means no
    benchmark cap: the text is kept as Memobase returns it. Returns
    (text, tokens, clipped, lines_dropped).
    """

    if budget_tokens is None:
        return text, (token_count(text) if text else 0), False, 0
    if budget_tokens <= 0:
        raise SessionActionError("memory injection budget must be positive")
    if token_count(text) <= budget_tokens:
        return text, token_count(text), False, 0
    lines = text.split("\n")
    kept: list[str] = []
    for line in lines:
        candidate = "\n".join(kept + [line])
        if token_count(candidate) > budget_tokens:
            break
        kept.append(line)
    clipped = "\n".join(kept).rstrip()
    return clipped, token_count(clipped), True, len(lines) - len(kept)


# ---------------------------------------------------------------------------
# Client seam (production: the official SDK)
# ---------------------------------------------------------------------------


class MemobaseClient(Protocol):
    def add_user(self) -> str: ...

    def insert(self, user_id: str, messages: list[dict[str, str]]) -> str: ...

    def flush(self, user_id: str) -> None: ...

    def context(
        self, user_id: str, *, max_token_size: int, chats: list[dict[str, str]]
    ) -> str: ...

    def close(self) -> None: ...


class SdkMemobaseClient:
    """The official ``memobase`` SDK, used as its docs show."""

    def __init__(
        self,
        project_url: str,
        api_key: str,
        timeout_s: float,
        *,
        expected_version: str = MEMOBASE_SDK_PIN,
    ) -> None:
        installed = memobase_sdk_installed_version()
        if installed != expected_version:
            raise SessionActionError(
                f"memobase SDK {expected_version} is required (installed: "
                f"{installed or 'none'}); run pip install '.[memobase]'"
            )
        from memobase import ChatBlob, MemoBaseClient  # lazy optional dependency

        self._chat_blob = ChatBlob
        self._client = MemoBaseClient(project_url=project_url, api_key=api_key)
        inner = getattr(self._client, "_client", None)
        if inner is not None and hasattr(inner, "timeout"):
            import httpx

            # The SDK's httpx client defaults to 60 s; a synchronous
            # flush of a large buffer can take longer.
            inner.timeout = httpx.Timeout(float(timeout_s))

    def add_user(self) -> str:
        return str(self._client.add_user())

    def _user(self, user_id: str) -> Any:
        return self._client.get_user(user_id, no_get=True)

    def insert(self, user_id: str, messages: list[dict[str, str]]) -> str:
        return str(
            self._user(user_id).insert(self._chat_blob(messages=messages), sync=True)
        )

    def flush(self, user_id: str) -> None:
        self._user(user_id).flush(sync=True)

    def context(
        self, user_id: str, *, max_token_size: int, chats: list[dict[str, str]]
    ) -> str:
        # Same request as ``User.context(max_token_size=..., chats=...)``
        # (``chats_str`` is sent only when chats are given, as in the SDK)
        # in SDK 0.0.27, sent through the SDK's own HTTP client, except
        # that the query is URL-encoded: the SDK pastes ``chats_str``
        # into the URL unencoded, so a goal with "#" or "&" would be cut
        # off. Every other context parameter is left to the server.
        from memobase.core.blob import OpenAICompatibleMessage
        from memobase.network import unpack_response

        for chat in chats:
            OpenAICompatibleMessage(**chat)
        params: dict[str, Any] = {"max_token_size": int(max_token_size)}
        if chats:
            params["chats_str"] = json.dumps(chats, ensure_ascii=False)
        response = unpack_response(
            self._client.client.get(f"/users/context/{user_id}", params=params)
        )
        data = response.data if isinstance(response.data, Mapping) else {}
        return str(data.get("context") or "")

    def close(self) -> None:
        inner = getattr(self._client, "_client", None)
        close = getattr(inner, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def _is_transient(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


@dataclass
class _Counters:
    inserts: int = 0
    retried_inserts: int = 0
    flush_calls: int = 0
    context_calls: int = 0
    retried_context_calls: int = 0
    records_submitted: int = 0
    empty_records: int = 0
    user_messages_fed: int = 0
    assistant_messages_fed: int = 0
    tool_calls_dropped: int = 0
    tool_results_dropped: int = 0
    system_dropped: int = 0
    timestamps_passed: int = 0
    timestamps_missing: int = 0
    fed_benchmark_tokens: int = 0
    context_clipped: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    insert_duration_ms_max: float = 0.0
    flush_duration_ms_max: float = 0.0
    context_duration_ms_max: float = 0.0
    cap_exceeded: bool = False
    metering_complete: bool = True


_SETTLED_KEYS = (
    "llm_calls",
    "llm_prompt_tokens",
    "llm_completion_tokens",
    "llm_cached_tokens",
    "llm_cost_usd",
    "embedding_calls",
    "embedding_tokens",
)


class MemobaseBackend:
    """Continuous Memobase memory of one scenario family (one Memobase user).

    ``client`` is the SDK seam; ``proxy_snapshot`` returns the metering
    route counters (``MeteringProxy.snapshot``). Memory LLM spend is
    settled telescopically against the run-wide route counters under
    ``run_lock`` after every stage, into ``guard.record_cost``; with
    families running in parallel, each settle books whatever the route
    metered since the previous settle, so the run total is exact and the
    per-family split is approximate (same scheme as the cognee arm).
    """

    name = "memobase"

    def __init__(
        self,
        config: ResolvedMemobaseConfig,
        *,
        scenario_id: str,
        budget_tokens: int | None,
        client: MemobaseClient,
        guard: Any | None = None,
        proxy_snapshot: Callable[[], Mapping[str, Any]] | None = None,
        run_counter: dict[str, Any] | None = None,
        run_lock: threading.Lock | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.scenario_id = str(scenario_id)
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self._client = client
        self.guard = guard
        self._proxy_snapshot = proxy_snapshot
        self._run_counter = run_counter if run_counter is not None else {}
        self._run_counter.setdefault("rounds", 0)
        self._run_lock = run_lock or threading.Lock()
        self._stats = _Counters()
        self._stats_lock = threading.Lock()
        self._sleep = sleep
        self._error: BaseException | None = None
        self.user_id: str | None = None

    # -- lifecycle -------------------------------------------------------------

    def prepare(self) -> None:
        if self.user_id is None:
            try:
                self.user_id = self._client.add_user()
            except Exception as exc:
                self._error = exc
                raise MemoryBackendError(
                    f"memobase add_user failed for family {self.scenario_id}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    def close(self) -> None:
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    # -- ingest ----------------------------------------------------------------

    def _claim_round(self) -> None:
        cfg = self.config
        with self._stats_lock:
            if self._stats.records_submitted >= cfg.max_rounds_per_family:
                self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"memobase family {self.scenario_id} exceeded "
                    f"max_rounds_per_family={cfg.max_rounds_per_family}"
                )
        with self._run_lock:
            if int(self._run_counter["rounds"]) >= cfg.max_rounds_per_run:
                with self._stats_lock:
                    self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"memobase run exceeded max_rounds_per_run={cfg.max_rounds_per_run}"
                )
            self._run_counter["rounds"] = int(self._run_counter["rounds"]) + 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                raise MemoryBackendError(
                    f"memobase family {self.scenario_id}: budget guard refused "
                    f"the insert: {exc}"
                ) from exc

    def _call(
        self,
        kind: str,
        retries: int,
        call: Callable[[], Any],
        what: str,
    ) -> Any:
        attempts = 0
        while True:
            started = time.perf_counter()
            try:
                result = call()
            except Exception as exc:
                self._record_duration(kind, started)
                if attempts < retries and _is_transient(exc):
                    attempts += 1
                    with self._stats_lock:
                        if kind == "insert":
                            self._stats.retried_inserts += 1
                        elif kind == "context":
                            self._stats.retried_context_calls += 1
                    self._sleep(0.5 * (2 ** (attempts - 1)))
                    continue
                self._error = exc
                raise MemoryBackendError(
                    f"memobase {what} failed for family {self.scenario_id}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._record_duration(kind, started)
            return result

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Insert the stage's records in order, then flush the buffer.

        The return is the stage barrier: every insert (and any buffer
        processing it triggered) and the final ``flush(sync=True)`` have
        finished, and the route's memory spend is settled.
        """

        self.prepare()
        assert self.user_id is not None
        user_id = self.user_id
        submitted = 0
        try:
            for record in segments:
                messages, counts = chat_blob_messages(record.get("messages") or ())
                with self._stats_lock:
                    s = self._stats
                    s.tool_calls_dropped += counts.tool_calls_dropped
                    s.tool_results_dropped += counts.tool_results_dropped
                    s.system_dropped += counts.system_dropped
                    if not messages:
                        s.empty_records += 1
                if not messages:
                    continue
                self._claim_round()
                with self._stats_lock:
                    s = self._stats
                    s.records_submitted += 1
                    s.user_messages_fed += counts.user_messages
                    s.assistant_messages_fed += counts.assistant_messages
                    s.timestamps_passed += counts.timestamps_passed
                    s.timestamps_missing += counts.timestamps_missing
                    s.fed_benchmark_tokens += token_count(
                        json.dumps(messages, ensure_ascii=False)
                    )
                round_id = str(record.get("round_id") or "")
                self._call(
                    "insert",
                    self.config.insert_max_retries,
                    lambda: self._client.insert(user_id, messages),
                    f"insert of record {round_id}",
                )
                with self._stats_lock:
                    self._stats.inserts += 1
                submitted += 1
            # The memory's own processing pass before the probe.
            with self._stats_lock:
                self._stats.flush_calls += 1
            self._call("flush", 0, lambda: self._client.flush(user_id), "flush")
        finally:
            self._settle_proxy(stage_inserts=submitted)
        return {"records_submitted": submitted}

    def _settle_proxy(self, *, stage_inserts: int) -> None:
        if self._proxy_snapshot is None:
            return
        with self._run_lock:
            now = dict(self._proxy_snapshot() or {})
            baseline = self._run_counter.get("proxy_baseline")
            if baseline is None:
                baseline = {key: 0 for key in _SETTLED_KEYS}
            deltas = {
                key: float(now.get(key) or 0.0) - float(baseline.get(key) or 0.0)
                for key in _SETTLED_KEYS
            }
            if any(value < 0 for value in deltas.values()):
                raise MemoryBackendError(
                    f"memobase: proxy counters moved backwards at settle for "
                    f"family {self.scenario_id}"
                )
            self._run_counter["proxy_baseline"] = now
            self._run_counter["settled_llm_calls"] = int(
                self._run_counter.get("settled_llm_calls", 0)
            ) + int(deltas["llm_calls"])
            run_llm_calls = int(self._run_counter["settled_llm_calls"])
        cost = float(deltas["llm_cost_usd"])
        with self._stats_lock:
            s = self._stats
            s.extraction_calls += int(deltas["llm_calls"])
            s.extraction_prompt_tokens += int(deltas["llm_prompt_tokens"])
            s.extraction_completion_tokens += int(deltas["llm_completion_tokens"])
            s.extraction_cached_tokens += int(deltas["llm_cached_tokens"])
            s.extraction_cost_usd += cost
            s.embedding_calls += int(deltas["embedding_calls"])
            s.embedding_tokens += int(deltas["embedding_tokens"])
            # A stage that inserted text while the whole route has never
            # metered an LLM call means the server bypassed the proxy.
            s.metering_complete = s.metering_complete and (
                stage_inserts == 0 or run_llm_calls > 0
            )
        if cost > 0 and self.guard is not None:
            self.guard.record_cost(cost)

    def _record_duration(self, kind: str, started: float) -> None:
        duration = (time.perf_counter() - started) * 1000.0
        with self._stats_lock:
            s = self._stats
            if kind == "insert":
                s.insert_duration_ms_max = max(s.insert_duration_ms_max, duration)
            elif kind == "flush":
                s.flush_duration_ms_max = max(s.flush_duration_ms_max, duration)
            else:
                s.context_duration_ms_max = max(s.context_duration_ms_max, duration)

    # -- recall ----------------------------------------------------------------

    def recall(self, query: str) -> MemoryContext:
        self.prepare()
        assert self.user_id is not None
        user_id = self.user_id
        # Default path: no chats (README and OpenAI patch); the query is
        # not sent, as for a user who installs Memobase as shipped.
        del query
        chats: list[dict[str, str]] = []
        max_token_size = (
            MEMOBASE_CONTEXT_MAX_TOKEN_SIZE
            if self.budget_tokens is None
            else self.budget_tokens
        )
        with self._stats_lock:
            self._stats.context_calls += 1
        raw = self._call(
            "context",
            self.config.context_max_retries,
            lambda: self._client.context(
                user_id, max_token_size=max_token_size, chats=chats
            ),
            "context",
        )
        raw_text = str(raw or "").strip()
        text, tokens, clipped, dropped = fit_context(raw_text, self.budget_tokens)
        if clipped:
            with self._stats_lock:
                self._stats.context_clipped += 1
        chunks = [text] if text else []
        return MemoryContext(
            text=text,
            chunks=chunks,
            tokens=tokens if text else 0,
            item_count=1 if text else 0,
            omitted_count=0,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "deviation": MEMOBASE_RENDER_DEVIATION,
                "context_max_token_size": max_token_size,
                "context_chats": len(chats),
                "raw_tokens": token_count(raw_text),
                "clipped_to_budget": clipped,
                "lines_dropped": dropped,
            },
        )

    # -- stats -----------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            s = self._stats
            row = {
                key: getattr(s, key)
                for key in s.__dataclass_fields__  # type: ignore[attr-defined]
            }
        for key in (
            "insert_duration_ms_max",
            "flush_duration_ms_max",
            "context_duration_ms_max",
        ):
            row[key] = round(float(row[key]), 3)
        row["scenario_id"] = self.scenario_id
        row["error"] = (
            f"{type(self._error).__name__}: {self._error}"
            if self._error is not None
            else None
        )
        return row

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        delta: dict[str, Any] = {}
        for key, value in after.items():
            if key.endswith("_ms_max"):
                delta[key] = value
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                delta[key] = value
            else:
                delta[key] = value - (before.get(key) or 0)
        if isinstance(delta.get("extraction_cost_usd"), float):
            delta["extraction_cost_usd"] = round(delta["extraction_cost_usd"], 10)
        return delta
