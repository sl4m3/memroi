"""Zep HTTP adapter with a deterministic in-process fallback.

Live mode supports Zep CE ``v1`` session search and Zep ``v2`` session memory
over the documented REST API (no MCP). Neither mode implements MemROI's native
``top_k`` semantics: ``v1`` uses ``search?limit=...`` and ``v2`` uses
``memory?lastn=...``; both departures are declared in ``deviations``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts


def _extract_zep_texts(payload: Any) -> list[str]:
    """Extract text chunks from Zep v1/v2 search and memory responses."""
    chunks: list[str] = []
    seen: set[str] = set()

    def _add(text: Any) -> None:
        if isinstance(text, str):
            stripped = text.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                chunks.append(stripped)

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                msg = item.get("message")
                if isinstance(msg, dict):
                    _add(msg.get("content"))
                _add(item.get("content"))
                _add(item.get("fact"))
            for text in extract_texts(item):
                _add(text)
        return chunks

    if isinstance(payload, dict):
        _add(payload.get("context"))
        facts = payload.get("facts")
        if isinstance(facts, list):
            for fact in facts:
                if isinstance(fact, str):
                    _add(fact)
                elif isinstance(fact, dict):
                    _add(fact.get("fact") or fact.get("content") or fact.get("text"))
        messages = payload.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict):
                    _add(msg.get("content"))
        for text in extract_texts(payload):
            _add(text)
    return chunks


class ZepAdapter:
    name = "zep"
    version = "0.27.2"
    license = "Apache-2.0"
    docs_url = "https://help.getzep.com/ce/"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_version: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_ZEP_BASE_URL")
            or "http://127.0.0.1:8000"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("MEMROI_ZEP_API_KEY") or None
        resolved_version = (
            api_version or os.environ.get("MEMROI_ZEP_API_VERSION") or "v1"
        ).strip().lower()
        if resolved_version not in {"v1", "v2"}:
            raise ValueError(f"unsupported Zep API version: {resolved_version}")
        self.api_version = resolved_version
        configured = mode or adapter_mode("zep")
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = timeout_s
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self._user_id = ""
        self._session_id = ""
        self._session_created = False
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def deviations(self) -> list[str]:
        base = (
            "session_search_limit_not_top_k"
            if self.api_version == "v1"
            else "session_memory_lastn_not_top_k"
        )
        deviations = [base]
        if self.fallback:
            deviations.append("fallback_retrieval")
        return deviations

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "native_top_k": False,
            "api_version": self.api_version,
        }

    def reset(self) -> None:
        token = uuid.uuid4().hex[:12]
        self._user_id = f"memroi-user-{token}"
        self._session_id = f"memroi-session-{token}"
        self._session_created = False
        self._store = {}

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        allow_conflict: bool = False,
    ) -> Any:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
                if not raw:
                    return {}
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    return {"raw": raw.decode("utf-8", errors="replace")}
        except urllib.error.HTTPError as exc:
            if allow_conflict and exc.code == 409:
                return {}
            raise RuntimeError(
                f"zep {method} {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"zep {method} {path} failed") from exc
        if isinstance(body, dict):
            self._meter.record(body)
        return body

    def _ensure_session(self) -> None:
        if self._session_created:
            return
        user_payload = {
            "user_id": self._user_id,
            "first_name": "memroi",
            "last_name": "benchmark",
        }
        session_payload = {
            "session_id": self._session_id,
            "user_id": self._user_id,
        }
        if self.api_version == "v1":
            self._request("POST", "/api/v1/user", user_payload, allow_conflict=True)
            self._request(
                "POST", "/api/v1/sessions", session_payload, allow_conflict=True
            )
        else:
            self._request("POST", "/api/v2/users", user_payload, allow_conflict=True)
            self._request(
                "POST", "/api/v2/sessions", session_payload, allow_conflict=True
            )
        self._session_created = True

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        contents = [str(event.get("content", "")) for event in events]
        if self.fallback:
            self._store.setdefault(self._session_id, []).extend(contents)
            return
        self._ensure_session()
        if self.api_version == "v1":
            messages = [
                {"role": str(event.get("role", "user")), "content": content}
                for event, content in zip(events, contents)
            ]
            self._request(
                "POST",
                f"/api/v1/sessions/{self._session_id}/memory",
                {"messages": messages},
            )
            return
        messages = [
            {
                "role": str(event.get("role", "user")),
                "role_type": "user" if event.get("role", "user") == "user" else "assistant",
                "content": content,
            }
            for event, content in zip(events, contents)
        ]
        self._request(
            "POST",
            f"/api/v2/sessions/{self._session_id}/messages",
            {"messages": messages},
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
        self._ensure_session()
        limit = max(1, int(top_k))
        if self.api_version == "v1":
            response = self._request(
                "POST",
                f"/api/v1/sessions/{self._session_id}/search?limit={limit}",
                {
                    "text": query,
                    "search_scope": "messages",
                    "search_type": "similarity",
                },
            )
            return _extract_zep_texts(response)
        response = self._request(
            "GET",
            f"/api/v2/sessions/{self._session_id}/memory?lastn={limit}",
        )
        return _extract_zep_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        try:
            response = self._request("GET", "/healthz")
        except RuntimeError:
            return False
        if isinstance(response, dict):
            if response.get("healthy") is False or response.get("status") == "error":
                return False
            return True
        return False

    def drain_usage(self) -> Usage | None:
        return self._meter.drain()

    def close(self) -> None:
        self._store = {}
        self._session_created = False
