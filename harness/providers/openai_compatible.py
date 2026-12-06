"""Optional OpenAI-compatible HTTP provider.

Uses only the standard library. The endpoint, model and key come from
``MEMROI_*`` environment variables; no credential is stored in code or in
reports. The provider returns a JSON object (field-shaped or action-shaped)
and reports the usage fields supplied by the endpoint; the runner normalises
the shape before scoring.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from typing import Any

from ..cost import Usage

SYSTEM_PROMPT_TEMPLATE = (
    "Answer only with a JSON object. {spec} "
    "Use current applicable values; do not include explanations."
)
PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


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
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._usage = Usage()

    @property
    def usage(self) -> Usage:
        return self._usage

    def answer(
        self,
        *,
        probe_id: str,
        goal: str,
        context: list[str],
        response_fields: list[str],
        agent_view: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            self._usage = self._usage.add(Usage(failed_calls=1))
            raise RuntimeError("agent provider request failed") from exc

        content = body["choices"][0]["message"]["content"]
        if isinstance(content, str):
            answer = json.loads(content)
        else:
            answer = content
        # Any JSON object is accepted here; the runner normalises action-shaped
        # answers into the public field shape before scoring.
        if not isinstance(answer, dict):
            raise ValueError("agent provider returned a non-object answer")

        usage = body.get("usage") or {}
        self._usage = self._usage.add(
            Usage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                cached_input_tokens=int(
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                ),
                output_tokens=int(usage.get("completion_tokens", 0)),
                reasoning_tokens=int(
                    (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens", 0
                    )
                ),
                successful_calls=1,
            )
        )
        return dict(answer)

    def close(self) -> None:
        return None
