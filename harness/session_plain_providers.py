"""Providers for the plain Chat Completions contour.

Offline uses a deterministic recorder that reads only the wire. Live calls are
gated exactly like the action-task contour, but send no response_format and no
tools, accept the developer role, and retry a rejected developer injection by
merging it into the system message once.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
from typing import Any

from .providers.openai_compatible import _retry_after_seconds
from .session_action_baselines import (
    SessionActionError,
    canonical_json,
    digest_text,
    reasoning_style,
)
from .session_action_providers import (
    BudgetGuard,
    BudgetExceeded,  # noqa: F401
    ProviderContextLengthError,
    ProviderError,
    _extract_value,
    _MAX_TRANSIENT_RETRIES,
    _TRANSIENT_HTTP_CODES,
    is_context_length_error,
)
from .session_plain_protocol import (
    PLAIN_PROTOCOL,
    PROMPT_POLICY,
    REDUCER_VERSION,
    fold_developer_into_system,
)

_FIELDS_RE = re.compile(
    r"Response fields \(one literal value per field\):\s*(.+)", re.IGNORECASE
)
_DEVELOPER_MARKERS = ("developer", "unsupported role", "invalid role", "role")


def _fields_from_wire(messages: list[dict[str, Any]]) -> list[str]:
    """Read requested field names from the public final user message only."""

    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        match = _FIELDS_RE.search(str(message.get("content") or ""))
        if match:
            return [
                field.strip() for field in match.group(1).split(",") if field.strip()
            ]
    return []


def _memory_text_from_wire(messages: list[dict[str, Any]], arm: str) -> str:
    """Find the injection in the wire; never consult the rubric."""

    for message in messages:
        if message.get("role") == "developer":
            return str(message.get("content") or "")
    if arm == "raw_history":
        return canonical_json(
            [
                message
                for message in messages
                if message.get("role") not in {"system", "user"}
            ]
        )
    for message in messages:
        if message.get("role") == "system" and "M1: " in str(
            message.get("content") or ""
        ):
            return str(message.get("content") or "")
    return ""


class PlainRecordingMockProvider:
    """Deterministic offline provider recording the exact wire payload."""

    name = "recording_mock"

    def __init__(
        self,
        *,
        guard: BudgetGuard | None = None,
        reject_probe_ids: set[str] | None = None,
    ) -> None:
        self.guard = guard
        self.reject_probe_ids = set(reject_probe_ids or ())
        self.records: list[dict[str, Any]] = []

    def respond(
        self,
        messages: list[dict[str, Any]],
        *,
        probe_id: str,
        arm: str,
        prompt_reduction: dict[str, Any],
        injection_role: str | None = None,
        injected_item_count: int = 0,
        step: int = 1,
    ) -> str:
        if probe_id in self.reject_probe_ids:
            raise ProviderContextLengthError(
                "context_length_exceeded: simulated length rejection for this probe"
            )
        if self.guard is not None:
            self.guard.check()
        fields = _fields_from_wire(messages)
        memory = _memory_text_from_wire(messages, arm)
        values = {field: _extract_value(field, memory) for field in fields}
        content = "\n".join(f"{field}: {value}" for field, value in values.items())
        record = {
            "probe_id": probe_id,
            "step": step,
            "status": "ok",
            "protocol": PLAIN_PROTOCOL,
            "prompt_policy": PROMPT_POLICY,
            "prompt_reduction": prompt_reduction,
            "arm": arm,
            "injection_role": injection_role,
            "injected_item_count": injected_item_count,
            "injection_role_fallback": None,
            "messages": [dict(message) for message in messages],
            "response_format": None,
            "mode": "free_text",
            "fields": fields,
            "content_digest": digest_text(content),
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
            },
            "cost_usd": 0.0,
            "provider": self.name,
        }
        if self.guard is not None:
            self.guard.record(0.0)
        self.records.append(record)
        return content


class PlainOpenAICompatProvider:
    """Free-text Chat Completions client with the plain contour's policies."""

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
        output_rate: float = 0.0,
        reasoning_effort: str | None = None,
        route: str | None = None,
        allow_fallbacks: bool = False,
        sleep_fn: Any = time.sleep,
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
        self.output_rate = float(output_rate)
        self.reasoning_effort = str(reasoning_effort) if reasoning_effort else None
        self.reasoning_style = reasoning_style(self.base_url)
        self.route = str(route) if route else None
        self.allow_fallbacks = bool(allow_fallbacks)
        self.sleep_fn = sleep_fn
        self.records: list[dict[str, Any]] = []

    def _payload(
        self,
        messages: list[dict[str, Any]],
        *,
        with_reasoning: bool,
        max_tokens: int,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "temperature": self.temperature,
            "max_tokens": int(max_tokens),
        }
        if self.route:
            payload["provider"] = {
                "only": [self.route],
                "allow_fallbacks": self.allow_fallbacks,
            }
        if with_reasoning and self.reasoning_effort:
            if self.reasoning_style == "nested_openrouter":
                payload["reasoning"] = {"effort": self.reasoning_effort}
            else:
                payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=canonical_json(payload).encode("utf-8"),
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

    @staticmethod
    def _usage(body: dict[str, Any]) -> dict[str, int]:
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        details = usage.get("completion_tokens_details")
        reasoning = (
            int(details.get("reasoning_tokens") or 0)
            if isinstance(details, dict)
            else 0
        )
        return {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": reasoning,
        }

    def _base_record(
        self,
        messages: list[dict[str, Any]],
        *,
        probe_id: str,
        arm: str,
        prompt_reduction: dict[str, Any],
        injection_role: str | None,
        injected_item_count: int,
        step: int,
        injection_role_fallback: str | None,
    ) -> dict[str, Any]:
        return {
            "probe_id": probe_id,
            "step": step,
            "status": "ok",
            "protocol": PLAIN_PROTOCOL,
            "prompt_policy": PROMPT_POLICY,
            "reasoning_style": self.reasoning_style,
            "prompt_reduction": prompt_reduction,
            "arm": arm,
            "injection_role": injection_role,
            "injected_item_count": injected_item_count,
            "injection_role_fallback": injection_role_fallback,
            "messages": [dict(message) for message in messages],
            "response_format": None,
            "mode": "free_text",
            "cost_usd": 0.0,
            "provider": self.name,
        }

    def _fail(self, record: dict[str, Any], message: str) -> None:
        record["status"] = "failed"
        record["error"] = message[:500]
        self.records.append(record)

    def respond(
        self,
        messages: list[dict[str, Any]],
        *,
        probe_id: str,
        arm: str,
        prompt_reduction: dict[str, Any],
        injection_role: str | None = None,
        injected_item_count: int = 0,
        step: int = 1,
    ) -> str:
        self.guard.check()
        wire = [dict(message) for message in messages]
        injection_role_fallback: str | None = None
        record = self._base_record(
            wire,
            probe_id=probe_id,
            arm=arm,
            prompt_reduction=prompt_reduction,
            injection_role=injection_role,
            injected_item_count=injected_item_count,
            step=step,
            injection_role_fallback=None,
        )
        reasoning_retry = False
        developer_retry = False
        transient_retries = 0
        length_retried = False
        max_tokens = self.max_output_tokens
        attempts: list[dict[str, Any]] = []
        usage_records: list[dict[str, int]] = []
        content: Any = None
        body: dict[str, Any] = {}

        def base() -> dict[str, Any]:
            return self._base_record(
                wire,
                probe_id=probe_id,
                arm=arm,
                prompt_reduction=prompt_reduction,
                injection_role=injection_role,
                injected_item_count=injected_item_count,
                step=step,
                injection_role_fallback=injection_role_fallback,
            )

        while True:
            payload = self._payload(
                wire,
                with_reasoning=not reasoning_retry,
                max_tokens=max_tokens,
            )
            try:
                body = self._post(payload)
            except urllib.error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                lowered = details.casefold()
                if is_context_length_error(details) or is_context_length_error(exc):
                    self._fail(record, f"HTTP {exc.code}: {details}")
                    raise ProviderContextLengthError(details) from exc
                message = f"HTTP {exc.code}: {details}"
                if (
                    exc.code == 400
                    and self.reasoning_effort
                    and "reasoning" in lowered
                    and not reasoning_retry
                ):
                    self._fail(record, message)
                    reasoning_retry = True
                    record = base()
                    continue
                if (
                    exc.code == 400
                    and injection_role == "developer"
                    and any(marker in lowered for marker in _DEVELOPER_MARKERS)
                    and not developer_retry
                ):
                    self._fail(record, message)
                    wire = fold_developer_into_system(wire)
                    injection_role_fallback = "developer->system"
                    developer_retry = True
                    record = base()
                    continue
                if (
                    exc.code in _TRANSIENT_HTTP_CODES
                    and transient_retries < _MAX_TRANSIENT_RETRIES
                ):
                    self._fail(record, message)
                    self.sleep_fn(_retry_after_seconds(exc.headers, transient_retries))
                    transient_retries += 1
                    record = base()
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
            except (KeyError, IndexError, TypeError) as exc:
                self._fail(record, "provider returned an unusable message", body=body)
                raise ProviderError("provider returned an unusable message") from exc
            usage = self._usage(body)
            usage_records.append(usage)
            attempts.append(
                {
                    "max_tokens": max_tokens,
                    "finish_reason": finish_reason,
                    "usage": dict(usage),
                }
            )
            if not length_retried and (
                finish_reason == "length"
                or not isinstance(content, str)
                or not content.strip()
            ):
                length_retried = True
                max_tokens *= 4
                continue
            break

        if not isinstance(content, str) or not content.strip():
            self._fail(record, "provider returned empty content", body=body)
            raise ProviderError("provider returned empty content")
        cost = sum(
            (
                item["prompt_tokens"] * self.input_rate
                + item["completion_tokens"] * self.output_rate
            )
            / 1_000_000
            for item in usage_records
        )
        self.guard.record(cost)
        record["content_digest"] = digest_text(content)
        record["finish_reason"] = finish_reason
        record["usage"] = usage_records[-1]
        record["usage_attempts"] = usage_records
        record["attempts"] = attempts
        record["max_tokens"] = max_tokens
        record["cost_usd"] = cost
        if reasoning_retry:
            record["reasoning_retry"] = "dropped_after_400"
        if developer_retry:
            record["injection_role_fallback"] = "developer->system"
        if length_retried:
            record["length_retry"] = "x4_once"
        self.records.append(record)
        return content

    def close(self) -> None:
        return None


def create_plain_chat_provider(
    config: dict[str, Any],
    *,
    guard: BudgetGuard,
    mock_reject_probe_ids: set[str] | None = None,
) -> Any:
    mode = str(config.get("mode") or "offline")
    provider_name = str(config.get("provider") or "recording_mock")
    if mode == "offline":
        if provider_name != "recording_mock":
            raise SessionActionError("offline mode supports only recording_mock")
        return PlainRecordingMockProvider(
            guard=guard,
            reject_probe_ids=mock_reject_probe_ids,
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
    if not config.get("reasoning_effort"):
        raise SessionActionError("live mode requires an explicit reasoning_effort")
    return PlainOpenAICompatProvider(
        base_url=str(config.get("base_url") or "https://openrouter.ai/api/v1"),
        model=str(config["model"]),
        api_key_env=str(config["api_key_env"]),
        guard=guard,
        timeout_s=float(config.get("timeout_s") or 120.0),
        temperature=float(config.get("temperature") or 0.0),
        max_output_tokens=int(config.get("max_output_tokens") or 4096),
        input_rate=float(config.get("input_rate_usd_per_million") or 0.0),
        output_rate=float(config.get("output_rate_usd_per_million") or 0.0),
        reasoning_effort=str(config["reasoning_effort"]),
        route=config.get("route"),
        allow_fallbacks=bool(config.get("allow_fallbacks", False)),
    )
