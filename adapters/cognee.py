"""Public Cognee HTTP adapter with a deterministic in-process fallback.

Live mode uses the documented stdlib contract: multipart ``remember`` (with
``raw_data``, never files under ``session_id`` — D0 trap) and JSON ``recall``
(``HYBRID_COMPLETION``). Each scenario gets a fresh dataset name. No live
service is started by this module.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
import uuid
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts


class CogneeAdapter:
    name = "cognee"
    version = "1.6.10"
    docs_url = "https://docs.cognee.ai/api-reference/introduction"
    license = "Apache-2.0"
    _pool_lock = threading.Lock()
    _pool_counter = 0

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        dataset_prefix: str | None = None,
        mode: str | None = None,
        only_context: bool | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_COGNEE_BASE_URL")
            or "http://127.0.0.1:8000"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("MEMROI_COGNEE_API_KEY") or None
        self.dataset_prefix = (
            dataset_prefix or os.environ.get("MEMROI_COGNEE_DATASET") or "memroi"
        )
        configured = mode or adapter_mode("cognee")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        # Without an explicit LLM configuration, completion search returns a
        # built prompt via onlyContext instead of inventing an answer.
        self.only_context = (
            not bool(self.api_key) if only_context is None else only_context
        )
        self.timeout_s = timeout_s
        raw_pools = os.environ.get("MEMROI_COGNEE_WORKER_POOLS", "").strip()
        self._worker_pools: list[str] | None = (
            [str(u).rstrip("/") for u in json.loads(raw_pools)] if raw_pools else None
        )
        self._init_done = False
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self.reset()
        self._init_done = True

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def deviations(self) -> list[str]:
        deviations = ["top_k_6_pilot_to_8", "keyless_embedding_1024d"]
        if self.fallback:
            deviations.append("fallback_retrieval")
        return deviations

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "embedding_dimensions": 1024,
            "pilot_embedding_dimensions": 2048,
            "search_type": "HYBRID_COMPLETION",
            "async_wait": "run_in_background=false",
            "dataset_isolation": "datasetName",
        }

    def reset(self) -> None:
        """Fresh dataset namespace per scenario; no data survives."""
        if self._worker_pools:
            if not self._init_done:
                self.base_url = self._worker_pools[0]
            else:
                with type(self)._pool_lock:
                    idx = type(self)._pool_counter
                    type(self)._pool_counter += 1
                self.base_url = self._worker_pools[idx % len(self._worker_pools)]
        self.dataset = f"{self.dataset_prefix}-{uuid.uuid4().hex[:12]}"
        self._store = {}

    def _headers(self, content_type: str) -> dict[str, str]:
        headers = {"Content-Type": content_type}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _open(self, request: urllib.request.Request) -> Any:
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                raw_err = exc.read().decode("utf-8", errors="replace").strip()
                if raw_err:
                    detail = f": {' '.join(raw_err.split())[:240]}"
            except OSError:
                pass
            raise RuntimeError(
                f"cognee request to {request.full_url} failed with HTTP {exc.code}{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"cognee request to {request.full_url} failed") from exc
        self._meter.record(body)
        return body

    def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers("application/json"),
            method="POST",
        )
        return self._open(request)

    def _post_multipart(self, path: str, fields: list[tuple[str, str]]) -> Any:
        boundary = uuid.uuid4().hex
        chunks: list[bytes] = []
        for name, value in fields:
            part = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            )
            chunks.append(part.encode("utf-8"))
        chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=b"".join(chunks),
            headers=self._headers(f"multipart/form-data; boundary={boundary}"),
            method="POST",
        )
        return self._open(request)

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        contents = [str(event.get("content", "")) for event in events]
        if self.fallback:
            self._store.setdefault(self.dataset, []).extend(contents)
            return
        # No session_id: with it Cognee only fills a session cache and files
        # are silently not parsed (HTTP 200 "session_stored", see D0).
        doc_content = (
            contents[0]
            if len(events) == 1
            else "\n".join(
                f"{event.get('role', 'user')}: {content}"
                for event, content in zip(events, contents)
            )
        )
        fields = [
            ("raw_data", doc_content),
            ("datasetName", self.dataset),
            ("run_in_background", "false"),
        ]
        self._post_multipart("/api/v1/remember", fields)

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get(self.dataset, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        payload: dict[str, Any] = {
            "query": query,
            "topK": top_k,
            "searchType": "HYBRID_COMPLETION",
            "datasets": [self.dataset],
        }
        if self.only_context:
            payload["onlyContext"] = True
        response = self._post_json("/api/v1/recall", payload)
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        request = urllib.request.Request(
            f"{self.base_url}/health", headers=self._headers("application/json")
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            return False
        if isinstance(body, dict):
            return bool(body.get("status") == "ok" or body.get("healthy"))
        return False

    def drain_usage(self) -> Usage | None:
        return self._meter.drain()

    def close(self) -> None:
        return None
