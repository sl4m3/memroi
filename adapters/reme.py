"""Public ReMe HTTP adapter with a deterministic in-process fallback.

Live mode uses the documented stdlib HTTP contract: ``POST /auto_memory``
for chronological events and ``POST /search`` for retrieval. ReMe has no
native ``top_k``; ``top_k`` is mapped to ``limit`` and the departure is
declared in ``deviations``. No live service is started by this module.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts


class ReMeAdapter:
    name = "reme"
    version = "0.4.2.3"
    docs_url = "https://reme.agentscope.io/en/services"
    license = "Apache-2.0"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_REME_BASE_URL")
            or "http://127.0.0.1:2333"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("MEMROI_REME_API_KEY") or None
        configured = mode or adapter_mode("reme")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = timeout_s
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def deviations(self) -> list[str]:
        if self.fallback:
            return ["limit_instead_of_top_k", "fallback_retrieval"]
        # Public docs describe main, not the pinned tag; 2048d hybrid and the
        # index-ready signal are not documented (see D0 analysis).
        return [
            "limit_instead_of_top_k",
            "embedding_2048_unverified",
            "index_wait_unverified",
            "reme_filters_tool_results",
        ]

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "embedding_dimensions": 2048,
            "embedding_dimensions_verified": False,
            "min_score": 0.0,
            "search_candidates_cap": 200,
            "request_id_max_length": 128,
            "index_wait": "unverified",
        }

    def reset(self) -> None:
        """Fresh session namespace per scenario; no data survives."""
        self._session_id = uuid.uuid4().hex
        self._store = {}

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-ReMe-API-Token"] = self.api_key
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"reme request to {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"reme request to {path} failed") from exc
        self._meter.record(body)
        return body

    def ingest(self, events: list[dict[str, Any]]) -> None:
        contents = [str(event.get("content", "")) for event in events]
        if self.fallback:
            self._store.setdefault(self._session_id, []).extend(contents)
            return
        now = datetime.now(timezone.utc)
        messages = [
            {
                "role": str(event.get("role", "user")),
                "content": content,
                "date": now.isoformat(),
            }
            for event, content in zip(events, contents)
        ]
        # request_id is the documented idempotency key (1-128 characters).
        self._post(
            "/auto_memory",
            {
                "messages": messages,
                "session_id": self._session_id,
                "date": now.strftime("%Y-%m-%d"),
                "request_id": uuid.uuid4().hex,
            },
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get(self._session_id, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        # ReMe exposes ``limit`` (default 5), not ``top_k``.
        response = self._post(
            "/search", {"query": query, "limit": top_k, "min_score": 0.0}
        )
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        try:
            response = self._post("/health_check", {})
        except RuntimeError:
            return False
        if not isinstance(response, dict) or not response.get("success"):
            return False
        metadata = response.get("metadata")
        health = metadata.get("health") if isinstance(metadata, dict) else None
        return bool(health.get("healthy")) if isinstance(health, dict) else False

    def drain_usage(self) -> Usage | None:
        return self._meter.drain()

    def close(self) -> None:
        return None
