"""Configurable HTTP adapter for external memory services (no fork required).

Allows any team to benchmark an arbitrary HTTP memory service declaratively via
``ArmSpec.adapter_options`` or ``MEMROI_HTTP_GENERIC_*`` environment variables.
Standard library only.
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


def _extract_dotted(payload: Any, dotted_path: str) -> Any:
    current = payload
    for part in dotted_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit():
            idx = int(part)
            current = current[idx] if 0 <= idx < len(current) else None
        else:
            return None
    return current


class HttpGenericAdapter:
    """Declarative stdlib HTTP adapter configurable via JSON/CLI options."""

    name = "http_generic"
    license = "Apache-2.0"
    docs_url = ""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer ",
        ingest_path: str = "/ingest",
        retrieve_path: str = "/retrieve",
        reset_path: str | None = None,
        reset_method: str = "POST",
        health_path: str | None = "/health",
        ingest_body_key: str = "events",
        retrieve_query_key: str = "query",
        retrieve_top_k_key: str | None = "top_k",
        namespace_key: str | None = "namespace",
        response_items_path: str | None = None,
        extra_headers: dict[str, str] | None = None,
        version: str | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_HTTP_GENERIC_BASE_URL")
            or "http://127.0.0.1:8000"
        ).rstrip("/")
        self.api_key = (
            api_key or os.environ.get("MEMROI_HTTP_GENERIC_API_KEY") or None
        )
        configured = mode or adapter_mode("http_generic")
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = float(timeout_s)
        self.auth_header = auth_header
        self.auth_prefix = auth_prefix
        self.ingest_path = ingest_path if ingest_path.startswith("/") else f"/{ingest_path}"
        self.retrieve_path = (
            retrieve_path if retrieve_path.startswith("/") else f"/{retrieve_path}"
        )
        self.reset_path = (
            (reset_path if reset_path.startswith("/") else f"/{reset_path}")
            if reset_path
            else None
        )
        self.reset_method = (reset_method or "POST").upper()
        self.health_path = (
            (health_path if health_path.startswith("/") else f"/{health_path}")
            if health_path
            else None
        )
        self.ingest_body_key = ingest_body_key
        self.retrieve_query_key = retrieve_query_key
        self.retrieve_top_k_key = retrieve_top_k_key
        self.namespace_key = namespace_key
        self.response_items_path = response_items_path
        self.extra_headers = dict(extra_headers or {})
        self.version = version or "1.0.0"

        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self.namespace = ""
        self._written = False
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def deviations(self) -> list[str]:
        return ["fallback_retrieval"] if self.fallback else []

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "ingest_path": self.ingest_path,
            "retrieve_path": self.retrieve_path,
            "response_items_path": self.response_items_path,
        }

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        headers: dict[str, str] = {"Accept": "application/json"}
        headers.update(self.extra_headers)
        if self.api_key and self.auth_header:
            headers[self.auth_header] = f"{self.auth_prefix}{self.api_key}"
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
                body = json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"http_generic {method} {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"http_generic {method} {path} failed") from exc
        if isinstance(body, dict):
            self._meter.record(body)
        return body

    def _reset_remote(self, namespace: str) -> None:
        if self.fallback or not self.reset_path or not self._written or not namespace:
            return
        target = self.reset_path.replace("{namespace}", namespace)
        payload = (
            {self.namespace_key: namespace}
            if self.namespace_key and self.reset_method == "POST"
            else None
        )
        try:
            self._request(self.reset_method, target, payload)
        except RuntimeError:
            pass

    def reset(self) -> None:
        previous = getattr(self, "namespace", "")
        if previous and getattr(self, "_written", False):
            self._reset_remote(previous)
        self.namespace = f"memroi-{uuid.uuid4().hex[:12]}"
        self._written = False
        self._store = {}

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        if self.fallback:
            self._store.setdefault(self.namespace, []).extend(
                str(event.get("content", "")) for event in events
            )
            self._written = True
            return
        payload: dict[str, Any] = {self.ingest_body_key: events}
        if self.namespace_key:
            payload[self.namespace_key] = self.namespace
        self._request("POST", self.ingest_path, payload)
        self._written = True

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get(self.namespace, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), idx, item)
                for idx, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        payload: dict[str, Any] = {self.retrieve_query_key: query}
        if self.retrieve_top_k_key:
            payload[self.retrieve_top_k_key] = top_k
        if self.namespace_key:
            payload[self.namespace_key] = self.namespace
        response = self._request("POST", self.retrieve_path, payload)
        if self.response_items_path:
            extracted = _extract_dotted(response, self.response_items_path)
            if extracted is not None:
                texts = extract_texts(extracted)
                if texts or isinstance(extracted, list):
                    return texts
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        if not self.health_path:
            return True
        try:
            response = self._request("GET", self.health_path)
        except RuntimeError:
            return False
        if isinstance(response, dict):
            return bool(
                response.get("status") in {"ok", "ready"}
                or response.get("healthy")
                or response.get("success")
                or not response
            )
        return True

    def drain_usage(self) -> Usage | None:
        return self._meter.drain()

    def close(self) -> None:
        if getattr(self, "_written", False) and getattr(self, "namespace", ""):
            try:
                self._reset_remote(self.namespace)
            finally:
                self._written = False
