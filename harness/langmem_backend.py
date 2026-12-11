"""LangMem in-process memory arm (``langmem``) for the action-task benchmark.

LangMem (LangChain, ``pip install langmem``) ships two ways to give an
agent long-term memory: *hot-path* tools the agent itself calls
(``create_manage_memory_tool`` / ``create_search_memory_tool``) and the
*background* memory manager (``create_memory_store_manager``) that reads
finished conversation turns and extracts, updates and consolidates
memories into a LangGraph ``BaseStore``. The benchmark agent speaks a
fixed action protocol and cannot call extra tools, so this arm uses the
background manager, wired exactly like LangMem's own background
quickstart (``docs/background_quickstart.md``, read 2026-12-11):

* one ``create_memory_store_manager(model, namespace=("memories",))``
  per scenario family, every other argument left at the shipped default
  (``schemas`` = the built-in ``Memory`` string schema, the built-in
  ``_MEMORY_INSTRUCTIONS``, ``enable_inserts=True``,
  ``enable_deletes=False``, ``query_limit=5``, no ``query_model``, no
  ``phases``, no ``default``, no ``default_factory``). The fixed
  ``("memories",)`` namespace is the background quickstart's pattern,
  not the factory default (``("memories", "{langgraph_user_id}")``);
  ``enable_updates`` is not a factory parameter at all (see
  ``LANGMEM_MANAGER_DEFAULTS``);
* the store is LangGraph's ``InMemoryStore`` with an embedding index
  (``{"dims": ..., "embed": ...}``, default ``fields=["$"]``), as in the
  quickstart; the embedder is the benchmark's shared embedding endpoint;
* after each finished turn the manager is invoked with that turn's
  messages in OpenAI chat format (``{"messages": [...]}``). A benchmark
  turn is one planner record (a whole round, or a boundary fragment of
  one): the user message plus the assistant messages, their tool calls
  and the tool results, verbatim and in source order. ``system``
  messages are not conversation turns and are not passed;
* LangMem has no separate reflection/consolidation pass beyond the
  manager itself (``phases`` are opt-in and off by default). The
  ``ReflectionExecutor`` only debounces manager calls in wall-clock
  time; a replay has no idle gaps, so each turn is processed to
  completion before the next one (equivalent to the executor with
  ``after_seconds=0`` awaited per turn), which is the family's stage
  barrier before the probe;
* the probe reads with ``store.search(("memories",), query=...)`` at the
  store's default ``limit=10`` -- the retrieval the LangMem docs put in
  the agent's prompt function -- and injects each hit's memory text in
  rank order, whole records only, with no benchmark injection cap.
  The scenario ``top_k=8`` is not applied by this arm: the probe limit
  stays at the shipped ``store.search`` default of 10.

LangMem takes no event-time input: memory items carry the store's write
time, which is never shown to the extraction model or the agent here.
The real session timestamps on the corpus messages are therefore not
passed (there is no field for them in the shipped API).

The heavy optional dependencies (``langmem``, ``langchain-openai``,
``langgraph``) are imported lazily, only inside the production factory.
Unit tests inject a fake ``engine_factory``.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

from harness.codex_transcript import as_text, tool_call_parts, tool_result_id
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    reasoning_style,
    token_count,
)
from harness.session_action_providers import GenerationGate, estimate_prompt_tokens

LANGMEM_PIN = "0.0.30"
# LangMem's quickstarts store memories under a fixed namespace; the
# per-user template ``("memories", "{langgraph_user_id}")`` is the
# function default, but the background quickstart passes ``("memories",)``
# and every family here owns its own store anyway.
LANGMEM_NAMESPACE: tuple[str, ...] = ("memories",)
# ``BaseStore.search`` default ``limit`` (langgraph.store.base); the
# scenario ``top_k=8`` is not applied by this arm.
LANGMEM_SEARCH_LIMIT = 10
# Shipped ``create_memory_store_manager`` defaults, recorded in the
# manifest so a reader can see nothing was tuned. ``enable_updates``
# is recorded as the effective value only: it is NOT a factory
# parameter (``MemoryStoreManager`` never passes it), so the shipped
# ``create_memory_manager`` default (True) governs. ``namespace`` here
# is the quickstart pattern this arm passes explicitly, not the
# factory default.
LANGMEM_MANAGER_DEFAULTS: dict[str, Any] = {
    "schemas": "Memory (built-in)",
    "instructions": "_MEMORY_INSTRUCTIONS (built-in)",
    "enable_inserts": True,
    "enable_updates": True,
    "enable_deletes": False,
    "query_model": None,
    "query_limit": 5,
    "phases": [],
    "default": None,
    "default_factory": None,
    "namespace": list(LANGMEM_NAMESPACE),
}
# trustcall (LangMem's extractor) validates every tool call and may
# re-ask the model to patch invalid ones, up to DEFAULT_MAX_ATTEMPTS=3.
# Guard reserve per manager call for the derived ``max_calls``.
LANGMEM_CALLS_PER_INVOKE_RESERVE = 3

LANGMEM_RENDER_DEVIATION = (
    "langmem background memory manager (create_memory_store_manager, "
    "langmem 0.0.30, background_quickstart pattern): one manager invoke "
    "per finished turn (planner record: whole round or boundary "
    "fragment) with that turn's messages in OpenAI chat format -- user, "
    "assistant text, assistant tool_calls and tool results verbatim in "
    "source order; system messages are not passed. The namespace "
    '("memories",) is the background quickstart\'s pattern, not the '
    'factory default ("memories", "{langgraph_user_id}"); each '
    "family owns its own store, so no per-user templating applies. "
    "Shipped manager defaults (Memory schema, built-in instructions, "
    "inserts on, deletes off, query_limit 5, no query_model, no "
    "phases, no default, no default_factory). enable_updates is not a "
    "create_memory_store_manager parameter and MemoryStoreManager does "
    "not pass one, so create_memory_manager's shipped default (True) "
    "is the effective value. InMemoryStore with an embedding index on "
    "the shared embedder. No separate reflection pass exists in the "
    "product; ReflectionExecutor debouncing collapses to per-turn "
    "processing in a replay. Probe reads store.search at the shipped "
    "BaseStore.search default limit 10 (the scenario top_k=8 is not "
    "applied by this arm) and injects memory texts in rank order "
    "with no benchmark injection cap. Session timestamps are not passed: "
    "LangMem has no event-time input."
)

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

_TOP_KEYS = frozenset({"schema_version", "llm", "embedder", "limits"})
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
_EMBEDDER_KEYS = frozenset(
    {"base_url", "model", "dimensions", "api_key_env", "api_key_token_file"}
)
_LIMITS_KEYS = frozenset(
    {
        "max_manager_calls_per_family",
        "max_manager_calls_per_run",
        "timeout_s",
        "manager_max_retries",
        "search_max_retries",
    }
)


# ---------------------------------------------------------------------------
# Config validation / resolution
# ---------------------------------------------------------------------------


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"langmem config: {message}")


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        raise _fail(f"unknown keys in {label}: {extra}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _non_empty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _fail(f"{label} still contains a <placeholder>")
    return value


def _optional_name(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string or null")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return value


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail(f"{label} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ResolvedLangMemConfig:
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    embedder_base_url: str
    embedder_model: str
    embedder_dimensions: int
    embedder_api_key_env: str | None
    embedder_api_key_token_file: str | None
    max_manager_calls_per_family: int
    max_manager_calls_per_run: int
    timeout_s: float
    manager_max_retries: int
    search_max_retries: int
    # Shared run settings (provider.json), filled by the runner.
    temperature: float = 0.0
    reasoning_effort: str | None = None

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "llm": {
                "client": "langchain_openai.ChatOpenAI",
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "temperature": self.temperature,
                "reasoning_effort": self.reasoning_effort,
                "api_key": None,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "embedder": {
                "client": "langchain_openai.OpenAIEmbeddings",
                "base_url": self.embedder_base_url,
                "model": self.embedder_model,
                "dimensions": self.embedder_dimensions,
                "api_key": None,
                "api_key_env": self.embedder_api_key_env,
                "api_key_token_file": self.embedder_api_key_token_file,
            },
            "store": {
                "provider": "langgraph.store.memory.InMemoryStore",
                "index_fields": ["$"],
                "scope": "one store per scenario family",
            },
            "manager": dict(LANGMEM_MANAGER_DEFAULTS),
            "search": {"limit": LANGMEM_SEARCH_LIMIT},
            "limits": {
                "max_manager_calls_per_family": self.max_manager_calls_per_family,
                "max_manager_calls_per_run": self.max_manager_calls_per_run,
                "timeout_s": self.timeout_s,
                "manager_max_retries": self.manager_max_retries,
                "search_max_retries": self.search_max_retries,
            },
        }


def validate_langmem_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None,
    run_model: str | None = None,
) -> ResolvedLangMemConfig:
    """Validate the LangMem template strictly; resolve run inheritance."""

    if not isinstance(raw, Mapping):
        raise _fail("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    model = llm.get("model")
    if model is None:
        model = run_model
    llm_model = _non_empty(model, "llm.model")
    base_url = llm.get("base_url")
    if base_url is None:
        if not run_base_url:
            raise _fail("llm.base_url is null and no run base_url to inherit")
        base_url = run_base_url
    llm_base_url = _non_empty(base_url, "llm.base_url")

    embedder = _section(raw, "embedder")
    _check_keys(embedder, _EMBEDDER_KEYS, "embedder")
    emb_base = _non_empty(embedder.get("base_url"), "embedder.base_url")
    emb_model = _non_empty(embedder.get("model"), "embedder.model")
    dimensions = _positive_int(embedder.get("dimensions"), "embedder.dimensions")

    limits = _section(raw, "limits")
    _check_keys(limits, _LIMITS_KEYS, "limits")
    timeout_raw = limits.get("timeout_s", 300)
    if (
        isinstance(timeout_raw, bool)
        or not isinstance(timeout_raw, (int, float))
        or float(timeout_raw) <= 0
    ):
        raise _fail("limits.timeout_s must be > 0")

    return ResolvedLangMemConfig(
        llm_model=llm_model,
        llm_base_url=llm_base_url,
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
        max_manager_calls_per_family=_positive_int(
            limits.get("max_manager_calls_per_family"),
            "limits.max_manager_calls_per_family",
        ),
        max_manager_calls_per_run=_positive_int(
            limits.get("max_manager_calls_per_run"),
            "limits.max_manager_calls_per_run",
        ),
        timeout_s=float(timeout_raw),
        manager_max_retries=_non_negative_int(
            limits.get("manager_max_retries", 0), "limits.manager_max_retries"
        ),
        search_max_retries=_non_negative_int(
            limits.get("search_max_retries", 0), "limits.search_max_retries"
        ),
    )


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env name wins, else token file).

    Values are returned for in-memory use only and are never logged or
    placed into manifests/digests.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        from pathlib import Path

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


# ---------------------------------------------------------------------------
# Turn rendering: corpus messages -> OpenAI chat messages
# ---------------------------------------------------------------------------


def _raw_tool_calls(message: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(id, name, arguments-string) per call; the source string kept verbatim."""

    out: list[tuple[str, str, str]] = []
    raw = message.get("tool_calls")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return out
    parsed = tool_call_parts(message)
    position = 0
    for call in raw:
        if not isinstance(call, Mapping):
            continue
        call_id, name, parsed_args = parsed[position]
        position += 1
        function = call.get("function")
        source = (
            function.get("arguments")
            if isinstance(function, Mapping)
            else call.get("arguments", call.get("input"))
        )
        if isinstance(source, str):
            arguments = source
        else:
            arguments = json.dumps(
                parsed_args if parsed_args is not None else {}, ensure_ascii=False
            )
        out.append((call_id, name, arguments))
    return out


@dataclass
class TurnCounts:
    messages_fed: int = 0
    user_messages: int = 0
    assistant_messages: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    system_dropped: int = 0
    empty_dropped: int = 0
    tool_results_without_id: int = 0


def openai_turn(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], TurnCounts]:
    """One finished turn as the OpenAI-format messages LangMem reads.

    Only the fields of the chat format are kept (``role``, ``content``,
    ``tool_calls``, ``tool_call_id``); harness-only keys such as the
    recorded ``timestamp`` are dropped because the format has no field
    for them. ``system`` messages and assistant messages with neither
    text nor tool calls are dropped; a tool result without a call id
    cannot be expressed in the format and is dropped and counted.
    """

    out: list[dict[str, Any]] = []
    counts = TurnCounts()
    for message in messages:
        role = str(message.get("role") or "")
        content = as_text(message.get("content"))
        if role == "user":
            if not content.strip():
                counts.empty_dropped += 1
                continue
            out.append({"role": "user", "content": content})
            counts.user_messages += 1
        elif role == "assistant":
            calls = _raw_tool_calls(message)
            if not content.strip() and not calls:
                counts.empty_dropped += 1
                continue
            row: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                row["tool_calls"] = [
                    {
                        "id": call_id or f"call_{len(out)}_{position}",
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                    for position, (call_id, name, arguments) in enumerate(calls)
                ]
                counts.tool_calls += len(calls)
            out.append(row)
            counts.assistant_messages += 1
        elif role == "tool":
            call_id = tool_result_id(message)
            if not call_id:
                counts.tool_results_without_id += 1
                continue
            out.append({"role": "tool", "content": content, "tool_call_id": call_id})
            counts.tool_results += 1
        elif role == "system":
            counts.system_dropped += 1
        else:
            counts.empty_dropped += 1
    counts.messages_fed = len(out)
    return out, counts


# ---------------------------------------------------------------------------
# Metering of manager LLM calls
# ---------------------------------------------------------------------------


def _usage_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _usage_from_chat_result(
    result: Any,
) -> tuple[tuple[int, int, int], bool]:
    """(prompt, completion, cached) tokens plus whether usage was found.

    ``parsed`` is False when neither a generation's ``usage_metadata``
    mapping nor the result's ``llm_output`` token-usage mapping is
    present: the generation happened but its token usage could not be
    read, so its cost cannot be settled honestly.
    """

    prompt = completion = cached = 0
    found = False
    for generation in getattr(result, "generations", None) or ():
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, Mapping):
            found = True
            prompt += _usage_int(usage.get("input_tokens"))
            completion += _usage_int(usage.get("output_tokens"))
            details = usage.get("input_token_details")
            if isinstance(details, Mapping):
                cached += _usage_int(details.get("cache_read"))
    if found:
        return (prompt, completion, cached), True
    llm_output = getattr(result, "llm_output", None)
    token_usage = (
        llm_output.get("token_usage") if isinstance(llm_output, Mapping) else None
    )
    if isinstance(token_usage, Mapping):
        prompt = _usage_int(token_usage.get("prompt_tokens"))
        completion = _usage_int(token_usage.get("completion_tokens"))
        details = token_usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            cached = _usage_int(details.get("cached_tokens"))
        return (prompt, completion, cached), True
    return (prompt, completion, cached), False


def usage_from_chat_result(result: Any) -> tuple[int, int, int]:
    """(prompt, completion, cached) tokens from a LangChain ``ChatResult``."""

    return _usage_from_chat_result(result)[0]


class ManagerMeter:
    """Routes every manager LLM generation through the arm's GenerationGate.

    Order per generation: semaphore -> guard.reserve() -> limiter.acquire()
    -> HTTP, then the USD cost is settled from the provider-reported
    usage. A failed generation keeps its reserved guard slot and settles
    zero. ``settle_hook(prompt, completion, cached, cost, failed,
    unparsed)`` feeds the backend's counters: ``failed`` marks a call
    that raised (its upstream spend, if any, is unknown) and
    ``unparsed`` a completed call whose token usage could not be read.
    """

    def __init__(
        self,
        gate: GenerationGate | None,
        settle_hook: Callable[[int, int, int, float, bool, bool], None] | None = None,
    ) -> None:
        self.gate = gate
        self.settle_hook = settle_hook

    def run(self, messages: Any, call: Callable[[], Any]) -> Any:
        gate = self.gate
        if gate is None:
            try:
                result = call()
            except BaseException:
                if self.settle_hook is not None:
                    self.settle_hook(0, 0, 0, 0.0, True, False)
                raise
            (prompt, completion, cached), parsed = _usage_from_chat_result(result)
            if self.settle_hook is not None:
                self.settle_hook(prompt, completion, cached, 0.0, False, not parsed)
            return result
        with gate.semaphore:
            gate.guard.reserve()
            prompt = completion = cached = 0
            failed = False
            unparsed = False
            try:
                if gate.limiter is not None:
                    gate.limiter.acquire(estimate_prompt_tokens(_jsonable(messages)))
                result = call()
                (prompt, completion, cached), parsed = _usage_from_chat_result(result)
                unparsed = not parsed
                return result
            except BaseException:
                failed = True
                raise
            finally:
                cost = gate.cost_usd(prompt, completion, cached)
                gate.guard.record_cost(cost)
                if self.settle_hook is not None:
                    self.settle_hook(prompt, completion, cached, cost, failed, unparsed)


def _jsonable(messages: Any) -> Any:
    out = []
    for message in messages or ():
        content = getattr(message, "content", message)
        out.append(content if isinstance(content, (str, list, dict)) else str(content))
    return out


def metered_chat_class(base_cls: type) -> type:
    """Subclass a LangChain chat model so each generation is metered.

    LangMem binds tools on the model and calls it through trustcall; every
    path ends in ``_generate``/``_agenerate`` of the same instance, so the
    override sees every generation exactly once.
    """

    from pydantic import PrivateAttr

    class MeteredChatModel(base_cls):  # type: ignore[misc, valid-type]
        _memroi_meter: Any = PrivateAttr(default=None)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            meter = self._memroi_meter
            parent = super()._generate
            if meter is None:
                return parent(messages, stop=stop, run_manager=run_manager, **kwargs)
            return meter.run(
                messages,
                lambda: parent(messages, stop=stop, run_manager=run_manager, **kwargs),
            )

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            # The arm only calls the sync path; keep async metered too by
            # delegating to the sync generation in a worker thread.
            import asyncio

            return await asyncio.to_thread(
                self._generate, messages, stop, None, **kwargs
            )

    MeteredChatModel.__name__ = f"Metered{base_cls.__name__}"
    return MeteredChatModel


# ---------------------------------------------------------------------------
# Engine: the LangMem store + manager of one family
# ---------------------------------------------------------------------------


class LangMemEngine:
    """One family's LangMem objects: an indexed store and its manager."""

    def __init__(self, manager: Any, store: Any) -> None:
        self.manager = manager
        self.store = store

    def process_turn(self, messages: list[dict[str, Any]]) -> Any:
        return self.manager.invoke({"messages": messages})

    def search(self, query: str) -> list[Any]:
        return list(
            self.store.search(LANGMEM_NAMESPACE, query=query, limit=LANGMEM_SEARCH_LIMIT)
        )

    def close(self) -> None:
        self.manager = None
        self.store = None


def build_engine(chat_model: Any, embeddings: Any, dims: int) -> LangMemEngine:
    """Wire LangMem exactly as the background quickstart does."""

    from langgraph.store.memory import InMemoryStore
    from langmem import create_memory_store_manager

    store = InMemoryStore(index={"dims": int(dims), "embed": embeddings})
    manager = create_memory_store_manager(
        chat_model, namespace=LANGMEM_NAMESPACE, store=store
    )
    return LangMemEngine(manager, store)


def langmem_installed_version() -> str:
    try:
        return importlib.metadata.version("langmem")
    except importlib.metadata.PackageNotFoundError:
        return ""


def dependency_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("langmem", "langgraph", "langchain-core", "langchain-openai", "trustcall"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = ""
    return out


def production_engine(
    config: ResolvedLangMemConfig, meter: ManagerMeter
) -> LangMemEngine:
    """Build the real LangMem engine. Lazy imports; version pinned."""

    version = langmem_installed_version()
    if not version:
        raise SessionActionError(
            "langmem arm requires the langmem extra: pip install '.[langmem]' "
            f"(langmem=={LANGMEM_PIN})"
        )
    if version != LANGMEM_PIN:
        raise SessionActionError(
            f"langmem arm requires langmem=={LANGMEM_PIN}, found {version}: "
            "pip install '.[langmem]'"
        )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    llm_key = resolve_secret(
        config.llm_api_key_env, config.llm_api_key_token_file, "llm"
    )
    emb_key = resolve_secret(
        config.embedder_api_key_env, config.embedder_api_key_token_file, "embedder"
    )
    chat_kwargs: dict[str, Any] = {
        "model": config.llm_model,
        "base_url": config.llm_base_url,
        "api_key": llm_key,
        "temperature": config.temperature,
        "timeout": config.timeout_s,
    }
    if config.reasoning_effort:
        # Same request style as the benchmark's own provider client.
        if reasoning_style(config.llm_base_url) == "nested_openrouter":
            chat_kwargs["extra_body"] = {
                "reasoning": {"effort": config.reasoning_effort}
            }
        else:
            chat_kwargs["reasoning_effort"] = config.reasoning_effort
    chat_model = metered_chat_class(ChatOpenAI)(**chat_kwargs)
    chat_model._memroi_meter = meter
    # check_embedding_ctx_length=False: send text, not tiktoken ids, to a
    # non-OpenAI OpenAI-compatible embedding server.
    embeddings = OpenAIEmbeddings(
        model=config.embedder_model,
        base_url=config.embedder_base_url,
        api_key=emb_key,
        check_embedding_ctx_length=False,
        timeout=config.timeout_s,
    )
    probe = embeddings.embed_query("dimension probe")
    if len(probe) != config.embedder_dimensions:
        raise SessionActionError(
            "langmem config: embedder returned "
            f"{len(probe)} dims, config says {config.embedder_dimensions}"
        )
    return build_engine(chat_model, embeddings, config.embedder_dimensions)


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def _is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int) and status in (429, 502, 503, 504):
        return True
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def memory_text(item: Any) -> str:
    """The memory text of one store hit (``Memory`` schema: its content)."""

    value = getattr(item, "value", item)
    if not isinstance(value, Mapping):
        return ""
    content = value.get("content", value)
    if isinstance(content, Mapping):
        if set(content) == {"content"} and isinstance(content["content"], str):
            return content["content"]
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


@dataclass
class _Counters:
    manager_calls: int = 0
    retried_manager_calls: int = 0
    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_cached_tokens: int = 0
    llm_cost_usd: float = 0.0
    failed_generations: int = 0
    unparsed_generations: int = 0
    metering_complete: bool = False
    search_calls: int = 0
    retried_search_calls: int = 0
    records_submitted: int = 0
    empty_records: int = 0
    messages_fed: int = 0
    tool_calls_fed: int = 0
    tool_results_fed: int = 0
    system_dropped: int = 0
    tool_results_without_id: int = 0
    fed_benchmark_tokens: int = 0
    manager_duration_ms_max: float = 0.0
    manager_duration_ms_last: float = 0.0
    search_duration_ms_max: float = 0.0
    search_duration_ms_last: float = 0.0
    cap_exceeded: bool = False


EngineFactory = Callable[[ResolvedLangMemConfig, ManagerMeter], Any]


class LangMemBackend:
    """Continuous LangMem memory of one scenario family."""

    name = "langmem"

    def __init__(
        self,
        config: ResolvedLangMemConfig,
        *,
        scenario_id: str,
        budget_tokens: int | None,
        engine_factory: EngineFactory | None = None,
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        generation_gate: GenerationGate | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.scenario_id = str(scenario_id)
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self._engine_factory = engine_factory or production_engine
        self._run_counter = run_counter if run_counter is not None else {}
        self._run_counter.setdefault("manager_calls", 0)
        self._run_lock = run_lock or threading.Lock()
        self._stats = _Counters()
        self._stats_lock = threading.Lock()
        self._error: BaseException | None = None
        self._engine: Any = None
        self._sleep = sleep
        self._meter = ManagerMeter(generation_gate, settle_hook=self._settle)

    # -- lifecycle -------------------------------------------------------------

    def prepare(self) -> None:
        if self._engine is None:
            self._engine = self._engine_factory(self.config, self._meter)

    def close(self) -> None:
        engine = self._engine
        self._engine = None
        close = getattr(engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _settle(
        self,
        prompt: int,
        completion: int,
        cached: int,
        cost: float,
        failed: bool = False,
        unparsed: bool = False,
    ) -> None:
        with self._stats_lock:
            s = self._stats
            s.llm_calls += 1
            s.llm_prompt_tokens += int(prompt)
            s.llm_completion_tokens += int(completion)
            s.llm_cached_tokens += int(cached)
            s.llm_cost_usd += float(cost)
            if failed:
                s.failed_generations += 1
            if unparsed:
                s.unparsed_generations += 1
            # Metering is complete only when every generation so far
            # completed and its usage was parsed and settled; a failed
            # or unparsed generation may have spent upstream money we
            # did not book, so the settled cost is a lower bound.
            s.metering_complete = (
                s.failed_generations == 0 and s.unparsed_generations == 0
            )

    # -- ingest ----------------------------------------------------------------

    def _claim_call(self) -> None:
        cfg = self.config
        with self._stats_lock:
            if self._stats.manager_calls >= cfg.max_manager_calls_per_family:
                self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    f"langmem family {self.scenario_id} exceeded "
                    f"max_manager_calls_per_family={cfg.max_manager_calls_per_family}"
                )
        with self._run_lock:
            if self._run_counter["manager_calls"] >= cfg.max_manager_calls_per_run:
                with self._stats_lock:
                    self._stats.cap_exceeded = True
                raise MemoryBackendError(
                    "langmem run exceeded "
                    f"max_manager_calls_per_run={cfg.max_manager_calls_per_run}"
                )
            self._run_counter["manager_calls"] += 1
        with self._stats_lock:
            self._stats.manager_calls += 1

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Process each planner record as one finished turn, in order.

        The return is the stage barrier: every manager call (and its
        store writes) has finished before this method returns.
        """

        self.prepare()
        submitted = 0
        for record in segments:
            messages, counts = openai_turn(record.get("messages") or ())
            with self._stats_lock:
                s = self._stats
                s.system_dropped += counts.system_dropped
                s.tool_results_without_id += counts.tool_results_without_id
                if not messages:
                    s.empty_records += 1
            if not messages:
                continue
            self._claim_call()
            with self._stats_lock:
                s = self._stats
                s.records_submitted += 1
                s.messages_fed += counts.messages_fed
                s.tool_calls_fed += counts.tool_calls
                s.tool_results_fed += counts.tool_results
                s.fed_benchmark_tokens += token_count(
                    json.dumps(messages, ensure_ascii=False)
                )
            self._process(messages, str(record.get("round_id") or ""))
            submitted += 1
        return {"records_submitted": submitted}

    def _process(self, messages: list[dict[str, Any]], round_id: str) -> None:
        attempts = 0
        while True:
            started = time.perf_counter()
            try:
                self._engine.process_turn(messages)
            except Exception as exc:
                self._record_duration("manager", started)
                if attempts < self.config.manager_max_retries and _is_transient(exc):
                    attempts += 1
                    with self._stats_lock:
                        self._stats.retried_manager_calls += 1
                    self._sleep(0.5 * (2 ** (attempts - 1)))
                    continue
                self._error = exc
                raise MemoryBackendError(
                    f"langmem manager failed for family {self.scenario_id} "
                    f"record {round_id}: {type(exc).__name__}: {exc}"
                ) from exc
            self._record_duration("manager", started)
            return

    def _record_duration(self, kind: str, started: float) -> None:
        duration = (time.perf_counter() - started) * 1000.0
        with self._stats_lock:
            s = self._stats
            if kind == "manager":
                s.manager_duration_ms_last = duration
                s.manager_duration_ms_max = max(s.manager_duration_ms_max, duration)
            else:
                s.search_duration_ms_last = duration
                s.search_duration_ms_max = max(s.search_duration_ms_max, duration)

    # -- recall ----------------------------------------------------------------

    def recall(self, query: str) -> MemoryContext:
        self.prepare()
        attempts = 0
        while True:
            started = time.perf_counter()
            with self._stats_lock:
                self._stats.search_calls += 1
            try:
                hits = self._engine.search(query)
            except Exception as exc:
                self._record_duration("search", started)
                if attempts < self.config.search_max_retries and _is_transient(exc):
                    attempts += 1
                    with self._stats_lock:
                        self._stats.retried_search_calls += 1
                    self._sleep(0.5 * (2 ** (attempts - 1)))
                    continue
                self._error = exc
                raise MemoryBackendError(
                    f"langmem search failed for family {self.scenario_id}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._record_duration("search", started)
            break
        chunks = [text for text in (memory_text(hit) for hit in hits) if text.strip()]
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
                "deviation": LANGMEM_RENDER_DEVIATION,
                "search_limit": LANGMEM_SEARCH_LIMIT,
                "returned_count": len(chunks),
                "selected_indices": selected,
                "omitted_count": omitted,
                "truncated": truncated,
            },
        )

    # -- stats -----------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            s = self._stats
            return {
                "scenario_id": self.scenario_id,
                "manager_calls": s.manager_calls,
                "retried_manager_calls": s.retried_manager_calls,
                "extraction_calls": s.llm_calls,
                "extraction_prompt_tokens": s.llm_prompt_tokens,
                "extraction_completion_tokens": s.llm_completion_tokens,
                "extraction_cached_tokens": s.llm_cached_tokens,
                "extraction_cost_usd": s.llm_cost_usd,
                "failed_generations": s.failed_generations,
                "unparsed_generations": s.unparsed_generations,
                "metering_complete": bool(s.metering_complete),
                "search_calls": s.search_calls,
                "retried_search_calls": s.retried_search_calls,
                "records_submitted": s.records_submitted,
                "empty_records": s.empty_records,
                "messages_fed": s.messages_fed,
                "tool_calls_fed": s.tool_calls_fed,
                "tool_results_fed": s.tool_results_fed,
                "system_dropped": s.system_dropped,
                "tool_results_without_id": s.tool_results_without_id,
                "fed_benchmark_tokens": s.fed_benchmark_tokens,
                "manager_duration_ms_max": round(s.manager_duration_ms_max, 3),
                "manager_duration_ms_last": round(s.manager_duration_ms_last, 3),
                "search_duration_ms_max": round(s.search_duration_ms_max, 3),
                "search_duration_ms_last": round(s.search_duration_ms_last, 3),
                "cap_exceeded": s.cap_exceeded,
                "error": (
                    f"{type(self._error).__name__}: {self._error}"
                    if self._error is not None
                    else None
                ),
            }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        delta: dict[str, Any] = {}
        for key, value in after.items():
            if key.endswith("_ms_max") or key.endswith("_ms_last"):
                delta[key] = value
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                delta[key] = value
            else:
                delta[key] = value - (before.get(key) or 0)
        if isinstance(delta.get("extraction_cost_usd"), float):
            delta["extraction_cost_usd"] = round(delta["extraction_cost_usd"], 10)
        return delta


def expected_manager_calls(segments: Sequence[Mapping[str, Any]]) -> int:
    """Offline count of manager calls a planner stage will make."""

    return sum(1 for record in segments if openai_turn(record.get("messages") or ())[0])
