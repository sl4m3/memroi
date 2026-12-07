"""Thin Mem0 REST adapter.

Only two endpoints are used: ``POST /memories`` and ``POST /search``.
Every scenario gets a fresh ``user_id``. Credentials are supplied at runtime
through ``X-API-Key`` and are never logged or stored in reports.

A deterministic in-process fallback implements the same contract when no
service or key is available. Fallback runs are labelled as mocks in the report
and must not be presented as Mem0 results.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from typing import Any


class Mem0Adapter:
    name = "mem0"
    version = "0.1.0"
    service_version = "2.2.1"

    @property
    def mode(self) -> str:
        return "fallback" if self.mock else "live"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8888",
        api_key: str | None = None,
        mock: bool = False,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.mock = mock
        self.timeout_s = timeout_s
        self._user_id = uuid.uuid4().hex
        self._store: dict[str, list[str]] = {}

    def reset(self) -> None:
        self._user_id = uuid.uuid4().hex

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                raw_err = exc.read().decode("utf-8", errors="replace").strip()
                if raw_err:
                    detail = f": {' '.join(raw_err.split())[:240]}"
            except OSError:
                pass
            raise RuntimeError(
                f"mem0 request to {path} failed with HTTP {exc.code}{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"mem0 request to {path} failed") from exc

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        if self.mock:
            for event in events:
                self._store.setdefault(self._user_id, []).append(
                    str(event.get("content", ""))
                )
            return
        # Pass the native role/content array verbatim per Mem0 API docs (no
        # envelope wrapping and no client-side role filtering).
        native_messages = [
            {
                "role": str(event.get("role", "user")),
                "content": str(event.get("content", "")),
            }
            for event in events
        ]
        self._post(
            "/memories",
            {
                "messages": native_messages,
                "user_id": self._user_id,
            },
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.mock:
            stored = self._store.get(self._user_id, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[:top_k]] if top_k > 0 else stored

        # Mem0 OSS SearchRequest uses ``top_k`` plus a ``user_id`` filter;
        # ``limit`` is not part of the public API and would be ignored.
        response = self._post(
            "/search",
            {
                "query": query,
                "user_id": self._user_id,
                "top_k": top_k,
                "filters": {"user_id": self._user_id},
            },
        )
        return [
            str(item["memory"])
            for item in response.get("results", [])
            if "memory" in item
        ]

    def close(self) -> None:
        return None
