"""Public ReMe HTTP adapter with a deterministic in-process fallback.

Live mode uses the documented stdlib HTTP contract: ``POST /auto_memory``
for chronological events and ``POST /search`` for retrieval. ReMe has no
native ``top_k``; ``top_k`` is mapped to ``limit`` and the departure is
declared in ``deviations``. No live service is started by this module.
"""

from __future__ import annotations

import json
import os
import threading
import time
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
    TOOL_EXCERPT_CHARS = 200
    _pool_lock = threading.Lock()
    _pool_counter = 0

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
        raw_pools = os.environ.get("MEMROI_REME_WORKER_POOLS", "").strip()
        self._worker_pools: list[str] | None = (
            [str(u).rstrip("/") for u in json.loads(raw_pools)] if raw_pools else None
        )
        self._init_done = False
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self._needs_index_wait = False
        self.reset()
        self._init_done = True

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
            "tool_excerpt_chars": self.TOOL_EXCERPT_CHARS,
            "official_hook_source": "reme/steps/evolve/auto_memory_cc.py:_TOOL_EXCERPT",
            "index_wait": "unverified",
        }

    def reset(self) -> None:
        """Fresh session namespace per scenario; no data survives."""
        if self._worker_pools:
            if not self._init_done:
                self.base_url = self._worker_pools[0]
            else:
                with type(self)._pool_lock:
                    idx = type(self)._pool_counter
                    type(self)._pool_counter += 1
                self.base_url = self._worker_pools[idx % len(self._worker_pools)]
        self._session_id = uuid.uuid4().hex
        self._store = {}
        self._needs_index_wait = False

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
        now_iso = now.isoformat()
        messages = []
        for event, content in zip(events, contents):
            raw_role = str(event.get("role", "user")).strip().lower() or "user"
            if raw_role in {"user", "assistant", "system"}:
                msg_role = raw_role
                msg_name = str(event.get("name") or raw_role)
                msg_content = content
            else:
                msg_role = "user"
                tool_name = str(event.get("tool_name") or "").strip()
                msg_name = str(
                    event.get("name") or (f"tool:{tool_name}" if tool_name else raw_role)
                )
                excerpt = content.strip()
                if len(excerpt) > self.TOOL_EXCERPT_CHARS:
                    excerpt = f"{excerpt[:self.TOOL_EXCERPT_CHARS]}..."
                msg_content = f"[tool_result {excerpt}]"
            messages.append(
                {
                    "id": str(event.get("id") or uuid.uuid4().hex),
                    "role": msg_role,
                    "name": msg_name,
                    "content": msg_content,
                    "date": now_iso,
                    "timestamp": now_iso,
                }
            )
        # request_id is the documented idempotency key (1-128 characters).
        response = self._post(
            "/auto_memory",
            {
                "messages": messages,
                "session_id": self._session_id,
                "date": now.strftime("%Y-%m-%d"),
                "memory_hint": "",
                "request_id": uuid.uuid4().hex,
            },
        )
        if isinstance(response, dict) and response.get("success") is False:
            detail = str(response.get("answer") or "unspecified failure")[:240]
            raise RuntimeError(f"reme /auto_memory returned success=false: {detail}")
        if isinstance(response, dict):
            meta = response.get("metadata")
            if isinstance(meta, dict) and (
                meta.get("path") or meta.get("created") or meta.get("modified")
            ):
                self._needs_index_wait = True

    def _wait_for_index_sync(self) -> None:
        if not self._needs_index_wait:
            return
        deadline = time.monotonic() + max(self.timeout_s, 60.0)
        while time.monotonic() < deadline:
            try:
                health = self._post("/health_check", {})
            except RuntimeError:
                break
            meta = health.get("metadata") if isinstance(health, dict) else None
            health_obj = meta.get("health") if isinstance(meta, dict) else None
            comps = (
                health_obj.get("components")
                if isinstance(health_obj, dict)
                else None
            )
            fs = (comps.get("file_store") or {}).get("default") if isinstance(comps, dict) else None
            kw = (comps.get("keyword_index") or {}).get("default") if isinstance(comps, dict) else None
            n_chunks = int((fs or {}).get("n_chunks") or 0)
            n_emb = int((fs or {}).get("n_chunks_with_embedding") or 0)
            n_docs = int((kw or {}).get("n_docs") or 0)

            watcher_idle = True
            try:
                jobs = self._post("/job_status", {})
                ans = jobs.get("answer") if isinstance(jobs, dict) else None
                loop_rows = ans.get("index_update_loop") if isinstance(ans, dict) else None
                if isinstance(loop_rows, list) and loop_rows and isinstance(loop_rows[0], dict):
                    step_path = loop_rows[0].get("step_path")
                    watcher_idle = step_path in (None, ["watch_changes_step"])
            except RuntimeError:
                pass

            if (
                isinstance(health_obj, dict)
                and health_obj.get("healthy") is True
                and watcher_idle
                and n_docs > 0
                and n_chunks > 0
                and n_chunks == n_emb
            ):
                self._needs_index_wait = False
                return
            time.sleep(0.5)
        self._needs_index_wait = False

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
        self._wait_for_index_sync()
        # ReMe exposes ``limit`` (default 5), not ``top_k``.
        response = self._post(
            "/search", {"query": query, "limit": top_k, "min_score": 0.0}
        )
        if isinstance(response, dict):
            meta = response.get("metadata")
            results = meta.get("results") if isinstance(meta, dict) else None
            if isinstance(results, list):
                chunks: list[str] = []
                for item in results:
                    if isinstance(item, dict):
                        text = str(item.get("text") or "").strip()
                        if text and text not in chunks:
                            chunks.append(text)
                if chunks:
                    return chunks[: max(0, top_k)]
                answer = str(response.get("answer") or "").strip()
                if answer.startswith("No matching"):
                    return []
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
