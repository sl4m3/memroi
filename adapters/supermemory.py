"""Supermemory Local HTTP adapter with a deterministic in-process fallback.

Live mode supports the current ``v5`` namespace API (default) and the pilot's
legacy ``v3``/``v4`` API (sunset 2026-12-31). The two modes are never mixed in
one run. The server binary is not the MIT-licensed public repository; see the
``license`` descriptor. No live service is started by this module.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts

VALID_API_MODES = ("v5", "legacy")


def _mock_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


class SupermemoryAdapter:
    name = "supermemory_local"
    version = "0.0.9"
    # The public repo is MIT, but the self-hosted binary is closed source.
    license = "Service binary: proprietary/lite (SPDX unverified); public repo MIT"
    docs_url = "https://supermemory.ai/docs/self-hosting/overview"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_mode: str | None = None,
        namespace_prefix: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_SUPERMEMORY_LOCAL_BASE_URL")
            or os.environ.get("MEMROI_SUPERMEMORY_BASE_URL")
            or "http://127.0.0.1:6767"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("MEMROI_SUPERMEMORY_LOCAL_API_KEY")
            or os.environ.get("MEMROI_SUPERMEMORY_API_KEY")
            or None
        )
        self.api_mode = (
            (
                api_mode
                or os.environ.get("MEMROI_SUPERMEMORY_LOCAL_API_MODE")
                or os.environ.get("MEMROI_SUPERMEMORY_API_MODE")
                or "v5"
            )
            .strip()
            .lower()
        )
        if self.api_mode not in VALID_API_MODES:
            raise ValueError(f"api_mode must be one of {', '.join(VALID_API_MODES)}")
        self.namespace_prefix = (
            namespace_prefix
            or os.environ.get("MEMROI_SUPERMEMORY_LOCAL_NAMESPACE_PREFIX")
            or os.environ.get("MEMROI_SUPERMEMORY_NAMESPACE_PREFIX")
            or "memroi"
        )
        if mode is not None:
            configured = mode
        elif _mock_enabled("MEMROI_SUPERMEMORY_LOCAL_MOCK"):
            configured = "fallback"
        elif os.environ.get("MEMROI_SUPERMEMORY_LOCAL_MODE"):
            configured = os.environ["MEMROI_SUPERMEMORY_LOCAL_MODE"].strip().lower()
        else:
            configured = adapter_mode("supermemory")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        if not self.fallback and not self.api_key:
            raise ValueError(
                "supermemory live mode requires MEMROI_SUPERMEMORY_API_KEY"
            )
        self.timeout_s = timeout_s
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self._namespace = ""
        self._written = False
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def deviations(self) -> list[str]:
        deviations = [
            "top_k_10_to_8",
            "limit_10_to_8",
            "threshold_0_0_vs_default",
            "embedding_768_local_vs_pilot_2000_unverified",
        ]
        if self.api_mode == "v5":
            deviations.append("api_v5_vs_pilot_v4")
        else:
            deviations.append("api_legacy_v3_v4_sunset_2026_12_31")
        if self.fallback:
            deviations.append("fallback_retrieval")
        return deviations

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "limit": 8,
            "limit_max": 100,
            "threshold": 0.0,
            "search_mode": "hybrid",
            "api_mode": self.api_mode,
            "embedding_dimensions": 768,
            "pilot_embedding_dimensions": 2000,
            "benchmark_embedding_dimensions": 2048,
            "pilot_embedding_dimensions_verified": False,
            "lite_document_limit": 10000,
        }

    def reset(self) -> None:
        """Fresh namespace/tag per scenario; the previous one is deleted."""
        previous = getattr(self, "_namespace", "")
        if previous and not self.fallback and getattr(self, "_written", False):
            path = (
                f"/ns/{previous}"
                if self.api_mode == "v5"
                else f"/v3/container-tags/{previous}"
            )
            try:
                self._request("DELETE", path)
            except RuntimeError:
                pass
        self._namespace = f"{self.namespace_prefix}-{uuid.uuid4().hex[:12]}"
        self._written = False
        self._store = {}

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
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
                body = json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"supermemory {method} {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"supermemory {method} {path} failed") from exc
        if isinstance(body, dict):
            self._meter.record(body)
        return body

    def _wait_legacy_document(self, document_id: str) -> None:
        deadline = time.monotonic() + max(self.timeout_s, 120.0)
        done_since: float | None = None
        while time.monotonic() < deadline:
            status = self._request("GET", f"/v3/documents/{document_id}")
            if not isinstance(status, dict) or not status:
                return
            state = str(status.get("status") or "").lower()
            dreaming_state = str(status.get("dreamingStatus") or "").lower()
            if state in {"failed", "error"} or dreaming_state in {"failed", "error"}:
                raise RuntimeError(
                    f"supermemory document processing failed: status={state}, dreamingStatus={dreaming_state}"
                )
            has_dreaming = status.get("dreamingStatus") is not None
            if state == "done":
                if not has_dreaming or dreaming_state == "done":
                    return
                now = time.monotonic()
                if done_since is None:
                    done_since = now
                elif now - done_since >= 20.0:
                    return
            time.sleep(0.25)
        raise RuntimeError(f"supermemory document {document_id} timed out")

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        contents = [str(event.get("content", "")) for event in events]
        if self.fallback:
            self._store.setdefault(self._namespace, []).extend(contents)
            self._written = True
            return
        if self.api_mode == "v5":
            path = f"/ns/{self._namespace}/document"
            for content in contents:
                # dreaming=instant makes the following read see the document.
                self._request(
                    "POST",
                    path,
                    {"content": content, "id": uuid.uuid4().hex, "dreaming": "instant"},
                )
                self._written = True
            return

        doc_content = (
            contents[0]
            if len(events) == 1
            else "\n".join(
                f"{event.get('role', 'user')}: {content}"
                for event, content in zip(events, contents)
            )
        )
        resp = self._request(
            "POST",
            "/v3/documents",
            {
                "content": doc_content,
                "containerTag": self._namespace,
                "customId": uuid.uuid4().hex,
                "dreaming": "instant",
            },
        )
        self._written = True
        doc_id = resp.get("id") if isinstance(resp, dict) else None
        initial_state = (
            str((resp or {}).get("status") or "").lower()
            if isinstance(resp, dict)
            else ""
        )
        if isinstance(doc_id, str) and doc_id and initial_state != "done":
            self._wait_legacy_document(doc_id)

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get(self._namespace, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        if self.api_mode == "v5":
            response = self._request(
                "POST",
                f"/ns/{self._namespace}/search",
                {
                    "query": query,
                    "searchMode": "hybrid",
                    "limit": top_k,
                    "threshold": 0.0,
                },
            )
        else:
            response = self._request(
                "POST",
                "/v4/search",
                {
                    "q": query,
                    "containerTag": self._namespace,
                    "limit": top_k,
                    "searchMode": "hybrid",
                    "threshold": 0.0,
                    "include": {"relatedMemories": True},
                },
            )
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        try:
            response = self._request("GET", "/v3/health")
        except RuntimeError:
            return False
        if isinstance(response, dict):
            return bool(
                response.get("status") == "ok"
                or response.get("healthy")
                or response.get("success")
            )
        return False

    def drain_usage(self) -> Usage | None:
        return self._meter.drain()

    def close(self) -> None:
        if self.fallback or not self._written or not self._namespace:
            return
        path = (
            f"/ns/{self._namespace}"
            if self.api_mode == "v5"
            else f"/v3/container-tags/{self._namespace}"
        )
        try:
            self._request("DELETE", path)
        except RuntimeError:
            pass
        finally:
            self._written = False
