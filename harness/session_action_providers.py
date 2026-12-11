"""Chat providers for the action-task baseline contour.

Offline runs use a deterministic recorder that writes the exact wire messages
and returns valid v3 action objects. Live calls are gated by explicit flags,
a key resolved from the environment, and a budget check performed *before*
every request. No provider is constructed for network access in offline mode.
"""

from __future__ import annotations

import email.utils
import json
import os
import re
import threading
import time
import urllib.error
import uuid
import urllib.request
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from .session_action_baselines import (
    ACTION_PROTOCOL,
    AGENT_PROTOCOL_VERSION,
    DEFAULT_MAX_ACTIONS,
    SessionActionError,
    compact_json,
    digest_text,
    reasoning_style,
)

_TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504})
_MAX_TRANSIENT_RETRIES = 2
_MAX_RETRY_DELAY_S = 60.0

_REASONING_BLOCK = re.compile(
    r"<(?:think|thought|analysis)\b[^>]*>.*?</(?:think|thought|analysis)>",
    re.IGNORECASE | re.DOTALL,
)
_CODE_FENCE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)


def parse_json_object_response(content: Any) -> dict[str, Any]:
    """Parse a provider message content payload into a JSON object."""

    if isinstance(content, dict):
        return dict(content)
    if isinstance(content, str):
        cleaned = _REASONING_BLOCK.sub("", content).strip()
        fence = _CODE_FENCE.match(cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        parsed: Any
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start == -1 or end <= start:
                raise
            parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return dict(parsed)
    raise ValueError("agent provider returned a non-object answer")


def _retry_after_seconds(headers: Any, attempt: int) -> float:
    default_delay = min(_MAX_RETRY_DELAY_S, 1.0 * (2**attempt))
    if headers is None:
        return default_delay
    raw = headers.get("Retry-After")
    if not raw:
        return default_delay
    text = str(raw).strip()
    try:
        return min(_MAX_RETRY_DELAY_S, max(0.0, float(text)))
    except ValueError:
        pass
    try:
        target = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return default_delay
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    delta = (target - datetime.now(timezone.utc)).total_seconds()
    return min(_MAX_RETRY_DELAY_S, max(0.0, delta))


_LENGTH_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context length",
    "too many tokens",
    "token limit",
    "input is too long",
    "string too long",
    "maximum prompt length",
    "request entity too large",
)


class ProviderError(RuntimeError):
    """A provider call failed before producing a usable action."""


class ProviderContextLengthError(ProviderError):
    """The provider rejected the payload for length, not for content."""


class BudgetExceeded(SessionActionError):
    """The configured call or dollar budget was exhausted."""


def is_context_length_error(exc: BaseException) -> bool:
    if isinstance(exc, ProviderContextLengthError):
        return True
    text = str(exc).casefold()
    code = str(getattr(exc, "code", "") or "").casefold()
    kind = str(getattr(exc, "error_type", "") or "").casefold()
    return any(
        marker in text or marker in code or marker in kind for marker in _LENGTH_MARKERS
    )


def _structured_parameters(output_contract: Any, action: str) -> frozenset[str]:
    """Parameters of ``action`` whose contract schema is an array or object."""

    if not isinstance(output_contract, Mapping):
        return frozenset()
    for tool in output_contract.get("tools") or ():
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping) or function.get("name") != action:
            continue
        schema = function.get("parameters")
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        if not isinstance(properties, Mapping):
            return frozenset()
        out = set()
        for name, prop in properties.items():
            kind = prop.get("type") if isinstance(prop, Mapping) else None
            kinds = set(kind) if isinstance(kind, list) else {kind}
            if kinds & {"array", "object"}:
                out.add(str(name))
        return frozenset(out)
    return frozenset()


class BudgetGuard:
    """Pre-call budget enforcement shared by offline and live providers."""

    def __init__(self, *, max_calls: int, budget_cap_usd: float) -> None:
        if max_calls <= 0:
            raise SessionActionError("max_calls must be positive")
        if budget_cap_usd < 0:
            raise SessionActionError("budget_cap_usd must not be negative")
        self.max_calls = int(max_calls)
        self.cap_usd = float(budget_cap_usd)
        self.calls = 0
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(
                    f"call budget exhausted ({self.calls}/{self.max_calls})"
                )
            if self.cap_usd > 0 and self.spent_usd >= self.cap_usd:
                raise BudgetExceeded(
                    f"dollar budget exhausted (${self.spent_usd:.6f} >= ${self.cap_usd:.6f})"
                )

    def record(self, cost_usd: float = 0.0) -> None:
        with self._lock:
            self.calls += 1
            self.spent_usd += max(0.0, float(cost_usd))

    def reserve(self) -> None:
        """Atomically check the budgets and consume one call slot.

        Providers must reserve before the HTTP attempt and settle the cost
        with :meth:`record_cost` afterwards. Under concurrency the slot is
        already counted while the call is in flight, so parallel workers
        cannot all pass the check against the same remaining budget. A
        failed call keeps its reserved slot; only calls that never reach a
        provider (e.g. simulated context rejections raised beforehand) do
        not consume budget.
        """

        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(
                    f"call budget exhausted ({self.calls}/{self.max_calls})"
                )
            if self.cap_usd > 0 and self.spent_usd >= self.cap_usd:
                raise BudgetExceeded(
                    f"dollar budget exhausted (${self.spent_usd:.6f} >= ${self.cap_usd:.6f})"
                )
            self.calls += 1

    def record_cost(self, cost_usd: float = 0.0) -> None:
        """Settle the USD spent by a previously reserved call."""

        with self._lock:
            self.spent_usd += max(0.0, float(cost_usd))

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "budget_cap_usd": self.cap_usd,
                "calls": self.calls,
                "spent_usd": self.spent_usd,
            }


_QUOTA_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_prompt_tokens(messages: Any) -> int:
    """Cheap deterministic prompt-size estimate for quota accounting."""

    text = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return len(_QUOTA_TOKEN_RE.findall(text))


class ProviderQuotaLimiter:
    """Token-bucket TPM/RPM limiter shared across parallel workers.

    Worker parallelism is configured elsewhere and is never reduced here;
    when the provider quota is exhausted, acquiring a call waits for
    refilled tokens, so the quota is the bottleneck.

    ``burst_cap`` optionally caps the RPM bucket below ``rpm`` (cap and
    initial fill both use it, clamped to ``rpm``): the worst-case
    number of attempts in any 60s window then becomes
    ``burst_cap + rpm`` instead of ``2 * rpm``. Default ``None`` keeps
    the historical behavior (bucket starts full at ``rpm``, cap is
    ``rpm``) for direct callers/tests. TPM bucket is unchanged.
    """

    def __init__(
        self,
        *,
        rpm: int | None = None,
        tpm: int | None = None,
        burst_cap: int | None = None,
        clock: Any = time.monotonic,
        sleep: Any = time.sleep,
    ) -> None:
        if rpm is not None and int(rpm) <= 0:
            raise SessionActionError("provider_rpm must be positive")
        if tpm is not None and int(tpm) <= 0:
            raise SessionActionError("provider_tpm must be positive")
        if burst_cap is not None and int(burst_cap) <= 0:
            raise SessionActionError("burst_cap must be positive")
        self.rpm = int(rpm) if rpm is not None else None
        self.tpm = int(tpm) if tpm is not None else None
        self.burst_cap = int(burst_cap) if burst_cap is not None else None
        if self.rpm is not None and self.burst_cap is not None:
            self._rpm_cap = float(min(self.burst_cap, self.rpm))
        elif self.rpm is not None:
            self._rpm_cap = float(self.rpm)
        else:
            self._rpm_cap = 0.0
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._rpm_tokens = self._rpm_cap
        self._tpm_tokens = float(self.tpm) if self.tpm else 0.0
        self._last_refill = float(self._clock())

    @property
    def enabled(self) -> bool:
        return self.rpm is not None or self.tpm is not None

    def _refill_locked(self) -> None:
        now = float(self._clock())
        elapsed = max(0.0, now - self._last_refill)
        self._last_refill = now
        if elapsed <= 0:
            return
        if self.rpm is not None:
            self._rpm_tokens = min(
                self._rpm_cap, self._rpm_tokens + elapsed * self.rpm / 60.0
            )
        if self.tpm is not None:
            self._tpm_tokens = min(
                float(self.tpm), self._tpm_tokens + elapsed * self.tpm / 60.0
            )

    def acquire(self, estimated_tokens: int = 1) -> None:
        if not self.enabled:
            return
        cost = max(1, int(estimated_tokens or 1))
        if self.tpm is not None:
            cost = min(cost, self.tpm)
        while True:
            with self._lock:
                self._refill_locked()
                wait = 0.0
                if self.rpm is not None and self._rpm_tokens < 1.0:
                    wait = max(wait, (1.0 - self._rpm_tokens) / (self.rpm / 60.0))
                if self.tpm is not None and self._tpm_tokens < cost:
                    wait = max(wait, (cost - self._tpm_tokens) / (self.tpm / 60.0))
                if wait <= 0:
                    if self.rpm is not None:
                        self._rpm_tokens -= 1.0
                    if self.tpm is not None:
                        self._tpm_tokens -= cost
                    return
            self._sleep(wait)


def make_provider_quota_limiter(
    config: dict[str, Any],
    *,
    burst_cap: int | None = None,
) -> ProviderQuotaLimiter | None:
    rpm = config.get("provider_rpm")
    tpm = config.get("provider_tpm")
    if rpm is None and tpm is None:
        return None
    return ProviderQuotaLimiter(rpm=rpm, tpm=tpm, burst_cap=burst_cap)


class _UnlimitedSemaphore:
    """No-op semaphore for counting-only gates (no concurrency cap)."""

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        del blocking, timeout
        return True

    def release(self) -> None:
        return None

    def __enter__(self) -> "_UnlimitedSemaphore":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


class GenerationGate:
    """Shared ceiling on simultaneous LLM generations for one arm run.

    One gate instance is shared by every worker thread and by both call
    types (agent ``act`` and mem0 extraction): a ``BoundedSemaphore`` caps
    in-flight generations, the quota limiter gates RPM/TPM, and the budget
    guard reserves one call slot + settles the USD cost. Acquisition order
    is always semaphore -> guard.reserve() -> limiter.acquire() -> HTTP, so
    a rejected reserve never touches the limiter and never leaks a slot.

    ``semaphore=None`` selects the counting-only unlimited mode: the
    semaphore becomes a no-op (workers remain the sole parallelism
    limiter) while guard reserve/settle and cost accounting stay intact.
    Finite-semaphore behavior is unchanged.
    """

    def __init__(
        self,
        *,
        semaphore: threading.BoundedSemaphore | _UnlimitedSemaphore | None = None,
        limiter: ProviderQuotaLimiter | None,
        guard: BudgetGuard,
        input_rate: float = 0.0,
        cached_input_rate: float | None = None,
        output_rate: float = 0.0,
        concurrency: int | None = None,
    ) -> None:
        if semaphore is None:
            self.semaphore = _UnlimitedSemaphore()
            self.concurrency = None
        else:
            self.semaphore = semaphore
            # Nominal slot count (e.g. generation_concurrency=50), exposed so
            # callers such as the mem0 segment pool can size themselves to the
            # same ceiling instead of inventing a second limit. The semaphore
            # itself remains the enforcement point; when concurrency is not
            # passed explicitly it is recovered from the semaphore's initial
            # value (manual gates in tests construct the semaphore directly).
            if concurrency is not None:
                self.concurrency = int(concurrency)
            else:
                self.concurrency = getattr(semaphore, "_initial_value", None)
        self.limiter = limiter
        self.guard = guard
        self.input_rate = float(input_rate)
        self.cached_input_rate = (
            float(cached_input_rate)
            if cached_input_rate is not None
            else self.input_rate
        )
        self.output_rate = float(output_rate)

    def cost_usd(
        self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0
    ) -> float:
        prompt = int(prompt_tokens or 0)
        cached = min(int(cached_tokens or 0), prompt)
        return (
            (prompt - cached) * self.input_rate
            + cached * self.cached_input_rate
            + int(completion_tokens or 0) * self.output_rate
        ) / 1_000_000


def _validated_generation_concurrency(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SessionActionError("generation_concurrency must be a positive integer")
    return int(value)


def make_generation_gate(
    config: dict[str, Any],
    guard: BudgetGuard,
    *,
    unlimited: bool = False,
    limiter: ProviderQuotaLimiter | None = None,
) -> GenerationGate | None:
    """Build a gate from config, or a counting-only unlimited gate.

    Finite mode (default, unchanged): reads ``generation_concurrency``
    from config; absent/None returns None. Unlimited mode ignores any
    config concurrency entirely and returns a gate whose semaphore
    never blocks (guard reserve/settle and limiter still apply; an
    explicitly passed shared ``limiter`` is reused as-is).
    """

    cached_rate = config.get("cached_input_rate_usd_per_million")
    rates = {
        "input_rate": float(config.get("input_rate_usd_per_million") or 0.0),
        "cached_input_rate": (float(cached_rate) if cached_rate is not None else None),
        "output_rate": float(config.get("output_rate_usd_per_million") or 0.0),
    }
    if unlimited:
        return GenerationGate(
            semaphore=None,
            limiter=limiter
            if limiter is not None
            else make_provider_quota_limiter(config),
            guard=guard,
            **rates,
        )
    value = config.get("generation_concurrency")
    if value is None:
        return None
    concurrency = _validated_generation_concurrency(value)
    return GenerationGate(
        semaphore=threading.BoundedSemaphore(concurrency),
        limiter=make_provider_quota_limiter(config),
        guard=guard,
        concurrency=concurrency,
        **rates,
    )


@runtime_checkable
class ChatProvider(Protocol):
    records: list[dict[str, Any]]

    def act(
        self,
        messages: list[dict[str, str]],
        *,
        task_id: str,
        step: int,
        output_contract: dict[str, Any],
    ) -> dict[str, Any]: ...


def _catalog_from_messages(
    messages: list[dict[str, str]],
) -> tuple[list[str], list[str], str]:
    catalog: list[dict[str, Any]] = []
    memory = ""
    for message in messages:
        if message.get("role") != "user":
            continue
        try:
            parsed = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, dict):
            continue
        if "available_actions" in parsed:
            catalog = list(parsed.get("available_actions") or [])
            for item in parsed.get("action_history") or []:
                if isinstance(item, dict) and item.get("type") == "memory_injection":
                    memory = str(item.get("content") or "")
    names = [
        str(entry.get("action") or "") for entry in catalog if isinstance(entry, dict)
    ]
    fields: list[str] = []
    for entry in catalog:
        if isinstance(entry, dict) and entry.get("action") == "finish":
            fields = [
                str(item.get("name") or "")
                for item in entry.get("parameters") or []
                if isinstance(item, dict) and item.get("name")
            ]
    return names, fields, memory


def _extract_value(field: str, memory: str) -> str:
    """Read a literal from memory text; never consult hidden gold."""

    aliases = [field.replace("_", " "), field.split("_")[0]]
    best = ""
    for alias in aliases:
        if not alias:
            continue
        pattern = re.compile(
            r"\b" + re.escape(alias) + r"\b[^\w]{0,12}([\w][\w.+-]*)", re.IGNORECASE
        )
        for match in pattern.finditer(memory):
            best = match.group(1).strip(".,:;!?")
    return best or "unknown"


class RecordingMockProvider:
    """Deterministic offline provider recording the exact wire payload."""

    name = "recording_mock"

    def __init__(
        self,
        *,
        reject_probe_ids: set[str] | None = None,
        guard: BudgetGuard | None = None,
        max_actions: int = DEFAULT_MAX_ACTIONS,
    ) -> None:
        self.reject_probe_ids = set(reject_probe_ids or ())
        self.guard = guard
        self.max_actions = max_actions
        self.records: list[dict[str, Any]] = []
        self._issued: dict[str, dict[str, str]] = {}

    def act(
        self,
        messages: list[dict[str, str]],
        *,
        task_id: str,
        step: int,
        output_contract: dict[str, Any],
    ) -> dict[str, Any]:
        if task_id in self.reject_probe_ids:
            raise ProviderContextLengthError(
                "context_length_exceeded: simulated length rejection for this probe"
            )
        if self.guard is not None:
            self.guard.reserve()
        names, fields, memory = _catalog_from_messages(messages)
        issued = self._issued.setdefault(task_id, {})
        remaining = self.max_actions
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            try:
                parsed = json.loads(message.get("content") or "")
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict) and isinstance(
                parsed.get("remaining_actions"), int
            ):
                remaining = int(parsed["remaining_actions"])
                break
        pending = [name for name in fields if name not in issued]
        action: dict[str, Any]
        if pending and remaining > 1:
            field = pending[0]
            value = _extract_value(field, memory)
            action_name = f"record_{field}"
            if action_name not in names:
                action_name = next(
                    (name for name in names if name.startswith("record_")), ""
                )
            if action_name:
                action = {
                    "action": action_name,
                    "parameters": [{"name": "value", "value": value}],
                    "summary": f"Record {field}",
                }
                if action_name.startswith("record_"):
                    recorded_field = action_name[len("record_") :] or field
                    issued[recorded_field] = value
            else:
                action = self._finish(fields, issued)
        else:
            action = self._finish(fields, issued)
        action["tool_call_id"] = f"call_{task_id}_{step}"
        self.records.append(
            {
                "task_id": task_id,
                "step": step,
                "status": "ok",
                "protocol": ACTION_PROTOCOL,
                "messages": [dict(message) for message in messages],
                "tool_count": len(output_contract.get("tools") or ()),
                "mode": "tool_calls",
                "output_contract_digest": output_contract.get("schema_digest"),
                "agent_protocol_version": AGENT_PROTOCOL_VERSION,
                "cost_usd": 0.0,
                "provider": self.name,
                "action": action.get("action"),
            }
        )
        if self.guard is not None:
            self.guard.record_cost(0.0)
        return action

    @staticmethod
    def _finish(fields: list[str], issued: dict[str, str]) -> dict[str, Any]:
        return {
            "action": "finish",
            "parameters": [
                {"name": name, "value": issued.get(name) or "unknown"}
                for name in fields
            ],
            "summary": "Submit recorded fields and finish",
        }


class OpenAICompatibleChatProvider:
    """Strict-JSON-schema Chat Completions client with pre-call budget checks."""

    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str,
        guard: BudgetGuard,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        input_rate: float = 0.0,
        cached_input_rate: float | None = None,
        output_rate: float = 0.0,
        reasoning_effort: str | None = None,
        route: str | None = None,
        allow_fallbacks: bool = False,
        quota_limiter: ProviderQuotaLimiter | None = None,
        prompt_cache_key: bool = False,
        prompt_cache_run_id: str | None = None,
        sleep_fn: Any = time.sleep,
        generation_semaphore: threading.BoundedSemaphore | None = None,
    ) -> None:
        if not model:
            raise SessionActionError("live mode requires a model")
        if not api_key_env:
            raise SessionActionError("live mode requires api_key_env")
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise SessionActionError(f"environment variable {api_key_env} is not set")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.guard = guard
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.input_rate = float(input_rate)
        # Cached input falls back to the plain input rate when unpriced.
        self.cached_input_rate = (
            float(cached_input_rate)
            if cached_input_rate is not None
            else self.input_rate
        )
        self.output_rate = float(output_rate)
        self.reasoning_effort = str(reasoning_effort) if reasoning_effort else None
        self.reasoning_style = reasoning_style(base_url)
        self.route = str(route) if route else None
        self.allow_fallbacks = bool(allow_fallbacks)
        self.quota_limiter = quota_limiter
        self.generation_semaphore = generation_semaphore
        self.sleep_fn = sleep_fn
        self.prompt_cache_key = bool(prompt_cache_key)
        # One nonce per runner run, supplied by the runner (stable across
        # every provider instance/arm of that run) or generated here for
        # standalone construction. Combined with the task id it routes
        # every step of a probe to the same backend, where the probe's
        # prefix actually lives in cache, while a fresh run starts cold
        # instead of inheriting another run's cache state.
        supplied_run_id = (
            str(prompt_cache_run_id).strip() if prompt_cache_run_id else ""
        )
        if supplied_run_id:
            self._cache_run_id = supplied_run_id
        elif self.prompt_cache_key:
            self._cache_run_id = uuid.uuid4().hex[:12]
        else:
            self._cache_run_id = ""
        self.records: list[dict[str, Any]] = []

    def _cache_key_for(self, task_id: str) -> str | None:
        if not self.prompt_cache_key:
            return None
        return f"memroi-{self._cache_run_id}-{task_id}"

    def _payload(
        self,
        messages: list[dict[str, Any]],
        *,
        with_reasoning: bool,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        cache_key: str | None = None,
        temperature: float | None = None,
        effort: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model if model is None else str(model),
            "messages": [dict(message) for message in messages],
            "temperature": (
                self.temperature if temperature is None else float(temperature)
            ),
            "max_tokens": (
                self.max_output_tokens if max_tokens is None else int(max_tokens)
            ),
        }
        # tools=None is the judge (no-tools) path: tools/tool_choice are
        # omitted entirely.  The agent path passes its tool list and keeps
        # the previous byte-identical payload shape.
        if tools is not None:
            payload["tools"] = tools
            # Meta Model API accepts only "auto" for tool_choice.
            payload["tool_choice"] = "auto"
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        if self.route:
            payload["provider"] = {
                "only": [self.route],
                "allow_fallbacks": self.allow_fallbacks,
            }
        effective_effort = self.reasoning_effort if effort is None else effort
        if with_reasoning and effective_effort:
            if self.reasoning_style == "nested_openrouter":
                payload["reasoning"] = {"effort": effective_effort}
            else:
                payload["reasoning_effort"] = effective_effort
        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=compact_json(payload).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self._api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
        if not isinstance(body, dict):
            raise ProviderError("provider response is not a JSON object")
        return body

    def _base_record(
        self,
        messages: list[dict[str, str]],
        task_id: str,
        step: int,
        output_contract: dict[str, Any],
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "task_id": task_id,
            "step": step,
            "status": "ok",
            "protocol": ACTION_PROTOCOL,
            "reasoning_style": self.reasoning_style,
            "messages": [dict(message) for message in messages],
            "tool_count": len(output_contract.get("tools") or ()),
            "mode": "tool_calls",
            "output_contract_digest": output_contract.get("schema_digest"),
            "agent_protocol_version": AGENT_PROTOCOL_VERSION,
            "provider": self.name,
            "cost_usd": 0.0,
        }
        if cache_key:
            record["prompt_cache_key"] = cache_key
        return record

    @staticmethod
    def _usage(body: dict[str, Any]) -> dict[str, int]:
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        details = usage.get("completion_tokens_details")
        reasoning = (
            int(details.get("reasoning_tokens") or 0)
            if isinstance(details, dict)
            else 0
        )
        prompt_details = usage.get("prompt_tokens_details")
        cached = 0
        if isinstance(prompt_details, dict):
            cached = int(prompt_details.get("cached_tokens") or 0)
        if not cached:
            cached = int(usage.get("cached_tokens") or 0)
        return {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": cached,
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": reasoning,
        }

    @staticmethod
    def _note_content(record: dict[str, Any], body: dict[str, Any]) -> None:
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            return
        if "finish_reason" in choice:
            record["finish_reason"] = choice["finish_reason"]
        message = choice.get("message")
        if not isinstance(message, dict):
            return
        content = message.get("content")
        if content is not None:
            record["content_digest"] = digest_text(str(content))
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            summarized = []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = (
                    call.get("function")
                    if isinstance(call.get("function"), dict)
                    else {}
                )
                summarized.append({"id": call.get("id"), "name": fn.get("name")})
            if summarized:
                record["tool_calls"] = summarized

    def _fail(
        self,
        record: dict[str, Any],
        message: str,
        *,
        body: dict[str, Any] | None = None,
    ) -> None:
        record["status"] = "failed"
        record["error"] = message[:500]
        if body is not None:
            self._note_content(record, body)
        self.records.append(record)

    def act(
        self,
        messages: list[dict[str, str]],
        *,
        task_id: str,
        step: int,
        output_contract: dict[str, Any],
    ) -> dict[str, Any]:
        # One semaphore slot per logical call: acquired before
        # guard.reserve() and held across in-call retries (which never
        # take a second slot); released on every exit path.
        if self.generation_semaphore is None:
            return self._act_inner(
                messages, task_id=task_id, step=step, output_contract=output_contract
            )
        self.generation_semaphore.acquire()
        try:
            return self._act_inner(
                messages, task_id=task_id, step=step, output_contract=output_contract
            )
        finally:
            self.generation_semaphore.release()

    def _act_inner(
        self,
        messages: list[dict[str, str]],
        *,
        task_id: str,
        step: int,
        output_contract: dict[str, Any],
    ) -> dict[str, Any]:
        self.guard.reserve()
        cache_key = self._cache_key_for(task_id)
        record = self._base_record(messages, task_id, step, output_contract, cache_key)
        reasoning_retry = False
        transient_retries = 0
        length_retried = False
        max_tokens = self.max_output_tokens
        attempts: list[dict[str, Any]] = []
        usage_records: list[dict[str, int]] = []
        content: Any = None
        body: dict[str, Any] = {}
        while True:
            payload = self._payload(
                messages,
                with_reasoning=not reasoning_retry,
                tools=output_contract["tools"],
                max_tokens=max_tokens,
                cache_key=cache_key,
            )
            if self.quota_limiter is not None:
                self.quota_limiter.acquire(estimate_prompt_tokens(messages))
            try:
                body = self._post(payload)
            except urllib.error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                if is_context_length_error(details) or is_context_length_error(exc):
                    self._fail(record, f"HTTP {exc.code}: {details}")
                    raise ProviderContextLengthError(details) from exc
                message = f"HTTP {exc.code}: {details}"
                if (
                    exc.code == 400
                    and self.reasoning_effort
                    and "reasoning" in details.casefold()
                    and not reasoning_retry
                ):
                    self._fail(record, message)
                    reasoning_retry = True
                    record = self._base_record(
                        messages, task_id, step, output_contract, cache_key
                    )
                    continue
                if (
                    exc.code in _TRANSIENT_HTTP_CODES
                    and transient_retries < _MAX_TRANSIENT_RETRIES
                ):
                    self._fail(record, message)
                    self.sleep_fn(_retry_after_seconds(exc.headers, transient_retries))
                    transient_retries += 1
                    record = self._base_record(
                        messages, task_id, step, output_contract, cache_key
                    )
                    continue
                self._fail(record, message)
                raise ProviderError(
                    f"provider HTTP {exc.code}: {details[:400]}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                self._fail(record, f"provider call failed: {exc}")
                if is_context_length_error(exc):
                    raise ProviderContextLengthError(str(exc)) from exc
                raise ProviderError(f"provider call failed: {exc}") from exc

            try:
                choice = body["choices"][0]
                finish_reason = choice.get("finish_reason")
                message = choice.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                raw_calls = (
                    message.get("tool_calls") if isinstance(message, dict) else None
                )
                tool_call = (
                    raw_calls[0]
                    if isinstance(raw_calls, list)
                    and raw_calls
                    and isinstance(raw_calls[0], dict)
                    else None
                )
            except (KeyError, IndexError, TypeError) as exc:
                self._fail(
                    record, "provider returned an unparsable action object", body=body
                )
                raise ProviderError(
                    "provider returned an unparsable action object"
                ) from exc
            usage = self._usage(body)
            usage_records.append(usage)
            attempts.append(
                {
                    "max_tokens": max_tokens,
                    "finish_reason": finish_reason,
                    "usage": dict(usage),
                }
            )
            if not length_retried and (finish_reason == "length" or tool_call is None):
                length_retried = True
                max_tokens *= 4
                continue
            break

        if tool_call is None:
            self._fail(record, "provider returned no tool calls", body=body)
            raise ProviderError("provider returned no tool calls")
        function = tool_call.get("function")
        function = function if isinstance(function, dict) else {}
        action_name = function.get("name")
        raw_arguments = function.get("arguments")
        try:
            if isinstance(raw_arguments, str):
                arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
            elif isinstance(raw_arguments, dict):
                arguments = raw_arguments
            else:
                raise ValueError("tool arguments must be a JSON object string")
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
        except ValueError as exc:
            self._fail(record, "provider returned unparsable tool arguments", body=body)
            raise ProviderError("provider returned unparsable tool arguments") from exc
        if not isinstance(action_name, str) or not action_name:
            self._fail(record, "provider tool call has no function name", body=body)
            raise ProviderError("provider tool call has no function name")
        parameters: list[dict[str, str]] = []
        structured = _structured_parameters(output_contract, action_name)
        for key, value in arguments.items():
            if isinstance(value, bool):
                text_value = "true" if value else "false"
            elif isinstance(value, (str, int, float)):
                text_value = str(value)
            elif isinstance(value, (list, dict)) and key in structured:
                # Only a tool whose own schema declares an array/object
                # parameter (claude-mem's MCP search tools) gets one; the
                # value travels as compact JSON text like every argument.
                text_value = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                )
            else:
                self._fail(record, "provider tool argument is not a scalar", body=body)
                raise ProviderError("provider tool argument is not a scalar")
            parameters.append({"name": str(key), "value": text_value})
        decision = {
            "action": action_name,
            "parameters": parameters,
            "summary": content if isinstance(content, str) else "",
            "tool_call_id": str(tool_call.get("id") or f"call_{task_id}_{step}"),
        }

        def _attempt_cost(item: dict[str, Any]) -> float:
            prompt = int(item.get("prompt_tokens") or 0)
            cached = min(int(item.get("cached_tokens") or 0), prompt)
            return (
                (prompt - cached) * self.input_rate
                + cached * self.cached_input_rate
                + int(item.get("completion_tokens") or 0) * self.output_rate
            ) / 1_000_000

        cost = sum(_attempt_cost(item) for item in usage_records)
        self.guard.record_cost(cost)
        self._note_content(record, body)
        record["usage"] = usage_records[-1]
        record["usage_attempts"] = usage_records
        record["attempts"] = attempts
        record["max_tokens"] = max_tokens
        record["cost_usd"] = cost
        record["action"] = decision["action"]
        if reasoning_retry:
            record["reasoning_retry"] = "dropped_after_400"
        if length_retried:
            record["length_retry"] = "x4_once"
        self.records.append(record)
        return decision

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, int], float]:
        """One no-tools JSON-object completion for the semantic judge.

        Goes through the same semaphore -> ``guard.reserve()`` -> quota
        limiter -> HTTP order as agent calls and settles the USD cost on
        the shared guard.  Unlike :meth:`act` it never appends to
        ``self.records`` (the agent ``calls.jsonl``), so judge traffic can
        never leak into the bundle's call log; the caller
        (``LiveSemanticJudge``) keeps its own records.  An unparseable
        reply body raises ``ValueError`` from
        :func:`parse_json_object_response`, after the cost was settled.
        """

        if self.generation_semaphore is None:
            return self._complete_json_inner(
                messages,
                effort=effort,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
            )
        self.generation_semaphore.acquire()
        try:
            return self._complete_json_inner(
                messages,
                effort=effort,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
            )
        finally:
            self.generation_semaphore.release()

    def _complete_json_inner(
        self,
        messages: list[dict[str, str]],
        *,
        effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, int], float]:
        self.guard.reserve()
        payload = self._payload(
            messages,
            with_reasoning=True,
            tools=None,
            max_tokens=max_tokens,
            temperature=temperature,
            effort=effort,
            model=model,
        )
        # Same transient-HTTP policy as agent calls (``_act_inner``): a
        # 429/502/503/504 is retried up to ``_MAX_TRANSIENT_RETRIES``
        # times inside the one reserved call slot, honouring Retry-After.
        # Without it a single provider 429 turned every adjudicable field
        # of a probe into ``provider_error`` and the literal fallback
        # scored them incorrect.
        transient_retries = 0
        while True:
            if self.quota_limiter is not None:
                self.quota_limiter.acquire(estimate_prompt_tokens(messages))
            try:
                body = self._post(payload)
            except urllib.error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                if is_context_length_error(details) or is_context_length_error(exc):
                    raise ProviderContextLengthError(details) from exc
                if (
                    exc.code in _TRANSIENT_HTTP_CODES
                    and transient_retries < _MAX_TRANSIENT_RETRIES
                ):
                    self.sleep_fn(_retry_after_seconds(exc.headers, transient_retries))
                    transient_retries += 1
                    continue
                raise ProviderError(
                    f"provider HTTP {exc.code}: {details[:400]}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                if is_context_length_error(exc):
                    raise ProviderContextLengthError(str(exc)) from exc
                raise ProviderError(f"provider call failed: {exc}") from exc
            break
        try:
            choice = body["choices"][0]
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("provider returned an unparsable JSON object") from exc
        if content is None:
            raise ProviderError("provider returned no content")
        usage = self._usage(body)
        prompt = int(usage.get("prompt_tokens") or 0)
        cached = min(int(usage.get("cached_tokens") or 0), prompt)
        cost = (
            (prompt - cached) * self.input_rate
            + cached * self.cached_input_rate
            + int(usage.get("completion_tokens") or 0) * self.output_rate
        ) / 1_000_000
        self.guard.record_cost(cost)
        try:
            parsed = parse_json_object_response(content)
        except ValueError as exc:
            # The call was answered and paid for; carry its own usage and
            # cost on the error so the judge books this call, not the
            # previous one.
            exc.usage = dict(usage)  # type: ignore[attr-defined]
            exc.cost_usd = cost  # type: ignore[attr-defined]
            raise
        return parsed, usage, cost

    def close(self) -> None:
        return None


def create_chat_provider(
    config: dict[str, Any],
    *,
    guard: BudgetGuard,
    mock_reject_probe_ids: set[str] | None = None,
    quota_limiter: ProviderQuotaLimiter | None = None,
    generation_semaphore: threading.BoundedSemaphore | None = None,
) -> ChatProvider:
    # ``quota_limiter=None`` builds one from the config; parallel runners
    # pass a single shared instance so every worker draws on one bucket.
    mode = str(config.get("mode") or "offline")
    provider_name = str(config.get("provider") or "recording_mock")
    if mode == "offline":
        if provider_name != "recording_mock":
            raise SessionActionError("offline mode supports only recording_mock")
        return RecordingMockProvider(
            reject_probe_ids=mock_reject_probe_ids,
            guard=guard,
            max_actions=int(config.get("max_actions") or DEFAULT_MAX_ACTIONS),
        )
    if mode != "live":
        raise SessionActionError(f"unknown run mode: {mode}")
    if provider_name != "openai_compatible":
        raise SessionActionError("live mode requires provider openai_compatible")
    if config.get("allow_live") is not True:
        raise SessionActionError("live mode requires allow_live: true")
    if not config.get("model"):
        raise SessionActionError("live mode requires a model")
    if float(config.get("budget_cap_usd") or 0.0) <= 0:
        raise SessionActionError("live mode requires budget_cap_usd > 0")
    if int(config.get("max_calls") or 0) <= 0:
        raise SessionActionError("live mode requires max_calls > 0")
    if not config.get("api_key_env"):
        raise SessionActionError(
            "live mode requires api_key_env (environment variable name)"
        )
    reasoning_effort = config.get("reasoning_effort") or config.get(
        "agent_reasoning_effort"
    )
    if not reasoning_effort:
        raise SessionActionError("live mode requires an explicit reasoning_effort")
    cached_rate = config.get("cached_input_rate_usd_per_million")
    return OpenAICompatibleChatProvider(
        base_url=str(config.get("base_url") or "https://api.meta.ai/v1"),
        model=str(config["model"]),
        api_key_env=str(config["api_key_env"]),
        guard=guard,
        timeout_s=float(config.get("timeout_s") or 120.0),
        temperature=float(config.get("temperature") or 0.0),
        max_output_tokens=int(config.get("max_output_tokens") or 4096),
        input_rate=float(config.get("input_rate_usd_per_million") or 0.0),
        cached_input_rate=(float(cached_rate) if cached_rate is not None else None),
        output_rate=float(config.get("output_rate_usd_per_million") or 0.0),
        reasoning_effort=str(reasoning_effort),
        route=config.get("route"),
        allow_fallbacks=bool(config.get("allow_fallbacks", False)),
        quota_limiter=quota_limiter or make_provider_quota_limiter(config),
        prompt_cache_key=bool(config.get("prompt_cache_key", False)),
        prompt_cache_run_id=(
            str(config["prompt_cache_run_id"])
            if config.get("prompt_cache_run_id")
            else None
        ),
        generation_semaphore=generation_semaphore,
    )
