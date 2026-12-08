"""Optional OpenAI-compatible HTTP provider.

Uses only the standard library. The endpoint, model and key come from
``MEMROI_*`` environment variables; no credential is stored in code or in
reports. The provider returns a JSON object (field-shaped or action-shaped)
and reports the usage fields supplied by the endpoint; the runner normalises
the shape before scoring.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

from ..cost import Usage

SYSTEM_PROMPT_TEMPLATE = (
    "Answer only with a JSON object. {spec} "
    "Use current applicable values; do not include explanations."
)
PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()

_REASONING_BLOCK = re.compile(
    r"<(?:think|thought|analysis)\b[^>]*>.*?</(?:think|thought|analysis)>",
    re.IGNORECASE | re.DOTALL,
)
_CODE_FENCE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
_MAX_RETRY_DELAY_S = 60.0
_TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504})
_RESPONSE_FORMAT_UNSUPPORTED_CODES = frozenset({400, 422})


class ProviderParseError(ValueError):
    """Raised when a billed HTTP 200 response cannot be parsed into a JSON object."""

    def __init__(
        self,
        message: str,
        *,
        usage: Usage,
        provider_cost_usd: float | None = None,
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.provider_cost_usd = provider_cost_usd


def parse_json_object_response(content: Any) -> dict[str, Any]:
    """Parse an OpenAI-compatible message content payload into a JSON object."""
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


class OpenAICompatibleProvider:
    name = "openai_compatible"
    version = "0.1.0"
    prompt_hash = PROMPT_HASH

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        use_response_format: bool = True,
        reasoning_effort: str | None = None,
        temperature: float = 0.0,
        route: str | None = None,
        allow_fallbacks: bool = False,
        service_tier: str | None = None,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._use_response_format = use_response_format
        self._reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.route = route
        self.allow_fallbacks = allow_fallbacks
        self.service_tier = service_tier
        self.max_retries = max(0, int(max_retries))
        self._sleep = sleep_fn
        self._usage = Usage()
        self._provider_cost_usd: float | None = None

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def provider_cost_usd(self) -> float | None:
        return self._provider_cost_usd

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        route: str | None = None,
        allow_fallbacks: bool | None = None,
    ) -> tuple[dict[str, Any], Usage, float | None]:
        """Send chat messages and return ``(parsed_json, call_usage, provider_usd)``."""
        transient_attempt = 0
        effective_route = route if route is not None else self.route
        effective_fallbacks = (
            self.allow_fallbacks if allow_fallbacks is None else allow_fallbacks
        )
        body: dict[str, Any]
        while True:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            if effective_route:
                payload["provider"] = {
                    "only": [effective_route],
                    "allow_fallbacks": effective_fallbacks,
                }
            if self._use_response_format:
                payload["response_format"] = {"type": "json_object"}
            if self._reasoning_effort:
                if "openrouter.ai" in self.base_url.lower():
                    payload["reasoning"] = {"effort": self._reasoning_effort}
                else:
                    payload["reasoning_effort"] = self._reasoning_effort
            if self.service_tier:
                payload["service_tier"] = self.service_tier
            try:
                body = self._post_chat(payload)
                break
            except urllib.error.HTTPError as exc:
                if exc.code in _RESPONSE_FORMAT_UNSUPPORTED_CODES:
                    if self._use_response_format:
                        self._use_response_format = False
                        continue
                    if self._reasoning_effort:
                        self._reasoning_effort = None
                        continue
                if exc.code in _TRANSIENT_HTTP_CODES and transient_attempt < self.max_retries:
                    delay = _retry_after_seconds(exc.headers, transient_attempt)
                    self._sleep(delay)
                    transient_attempt += 1
                    continue
                self._usage = self._usage.add(Usage(failed_calls=1))
                raise RuntimeError(
                    f"agent provider request failed with HTTP {exc.code}"
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                self._usage = self._usage.add(Usage(failed_calls=1))
                raise RuntimeError("agent provider request failed") from exc

        usage = body.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens", 0))
        reasoning_tokens = int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        )
        # OpenAI-compatible usage includes reasoning_tokens inside completion_tokens;
        # store visible output separately so usage_cost() never double-counts reasoning.
        visible_output = max(0, completion_tokens - reasoning_tokens)
        call_usage = Usage(
            input_tokens=int(usage.get("prompt_tokens", 0)),
            cached_input_tokens=int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ),
            output_tokens=visible_output,
            reasoning_tokens=reasoning_tokens,
            successful_calls=1,
        )
        self._usage = self._usage.add(call_usage)
        raw_cost = usage.get("cost")
        provider_usd: float | None = None
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
            provider_usd = float(raw_cost)
            self._provider_cost_usd = (self._provider_cost_usd or 0.0) + provider_usd

        content = body["choices"][0]["message"]["content"]
        try:
            answer = parse_json_object_response(content)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ProviderParseError(
                str(exc), usage=call_usage, provider_cost_usd=provider_usd
            ) from exc
        return dict(answer), call_usage, provider_usd

    def answer(
        self,
        *,
        probe_id: str,
        goal: str,
        context: list[str],
        response_fields: list[str],
        agent_view: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del probe_id
        history = "\n".join(context)
        if agent_view and agent_view.get("actions"):
            spec = (
                "Use the action names as keys and objects with their "
                'parameters as values, e.g. {"record_x": {"value": "..."}}.'
            )
        else:
            spec = (
                "Keys must be the requested response fields: "
                + ", ".join(response_fields)
                + "."
            )
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(spec=spec)
        user_content = f"Goal: {goal}\nHistory:\n{history}"
        if agent_view is not None:
            user_content += "\nAgent view:\n" + json.dumps(
                agent_view, ensure_ascii=False
            )
        answer, _, _ = self.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]
        )
        return answer

    def close(self) -> None:
        return None
