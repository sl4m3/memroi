"""Hindsight HTTP adapter with a deterministic in-process fallback.

Live mode uses the documented REST contract: retain into a per-scenario bank
and recall with a token budget. Hindsight has no native ``top_k``, so the
benchmark's ``top_k=8`` is never presented as a ranking result; the departure
is declared in ``deviations``. No live service is started by this module.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts


class HindsightAdapter:
    name = "hindsight"
    version = "1.2.3"
    license = "MIT"
    docs_url = "https://hindsight.ai/oss/developer/api/quickstart"
    TOOL_RESULT_MAX_CHARS = 2000

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        bank_prefix: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
        async_retain: bool | None = None,
        wait_timeout_s: float | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_HINDSIGHT_BASE_URL")
            or "http://127.0.0.1:8888"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("MEMROI_HINDSIGHT_API_KEY") or None
        self.bank_prefix = (
            bank_prefix or os.environ.get("MEMROI_HINDSIGHT_BANK_PREFIX") or "memroi"
        )
        configured = mode or adapter_mode("hindsight")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = timeout_s
        if async_retain is None:
            raw_async = os.environ.get("MEMROI_HINDSIGHT_ASYNC", "").strip().lower()
            self.async_retain = raw_async in {"1", "true", "yes"}
        else:
            self.async_retain = bool(async_retain)
        if wait_timeout_s is None:
            raw_wait = os.environ.get("MEMROI_HINDSIGHT_WAIT_TIMEOUT_S", "").strip()
            self.wait_timeout_s = float(raw_wait) if raw_wait else 1200.0
        else:
            self.wait_timeout_s = float(wait_timeout_s)
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self._bank_id = ""
        self._bank_written = False
        self._pending_operations: list[str] = []
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def bank_id(self) -> str:
        return self._bank_id

    @property
    def deviations(self) -> list[str]:
        deviations = ["recall_budget_not_top_k", "token_budget_not_result_count"]
        if self.fallback:
            deviations.append("fallback_retrieval")
        return deviations

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "native_top_k": False,
            "budget": "mid",
            "max_tokens": 4096,
            "embedding_dimensions": 2048,
            "embedding_dimensions_pilot_only": True,
            "embedding_dimensions_verified": False,
            "vector_extension": "non-pgvector (vchord) needed for pilot dimensions",
            "default_local_embedding_dimensions": 384,
            "tool_result_max_chars": self.TOOL_RESULT_MAX_CHARS,
            "official_hook_source": "hindsight-integrations/openclaw/src/index.ts:TOOL_RESULT_MAX_CHARS",
            # D0 does not document an official health endpoint.
            "health_endpoint": "/health (unverified)",
        }

    def reset(self) -> None:
        """Fresh bank per scenario; the previous bank is deleted in live."""
        previous = getattr(self, "_bank_id", "")
        if previous and not self.fallback and getattr(self, "_bank_written", False):
            try:
                self._request("DELETE", f"/v1/default/banks/{previous}")
            except RuntimeError:
                pass
        self._bank_id = f"{self.bank_prefix}-{uuid.uuid4().hex[:12]}"
        self._bank_written = False
        self._pending_operations = []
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
                f"hindsight {method} {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"hindsight {method} {path} failed") from exc
        if isinstance(body, dict):
            self._meter.record(body)
        return body

    def _format_event_content(self, event: dict[str, Any]) -> tuple[str, str]:
        role = str(event.get("role", "user")).strip().lower() or "user"
        content = str(event.get("content", ""))
        if role not in {"user", "assistant", "system"} and len(content) > self.TOOL_RESULT_MAX_CHARS:
            content = f"{content[:self.TOOL_RESULT_MAX_CHARS]}... (truncated)"
        return role, content

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        formatted = [self._format_event_content(event) for event in events]
        if self.fallback:
            self._store.setdefault(self._bank_id, []).extend(
                content for _, content in formatted
            )
            self._bank_written = True
            return
        timestamp = datetime.now(timezone.utc).isoformat()
        if len(formatted) == 1:
            context, doc_content = formatted[0]
        else:
            doc_content = "\n".join(
                f"{role}: {content}" for role, content in formatted
            )
            context = "round"
        items = [
            {
                "content": doc_content,
                "context": context,
                "document_id": uuid.uuid4().hex,
                "timestamp": timestamp,
            }
        ]
        # Synchronous retain by default; opt-in async + operation polling via MEMROI_HINDSIGHT_ASYNC=1.
        response = self._request(
            "POST",
            f"/v1/default/banks/{self._bank_id}/memories",
            {"async": self.async_retain, "items": items},
        )
        if self.async_retain and isinstance(response, dict):
            op_id = response.get("operation_id")
            if isinstance(op_id, str) and op_id:
                self._pending_operations.append(op_id)
            op_ids = response.get("operation_ids")
            if isinstance(op_ids, list):
                for item in op_ids:
                    if isinstance(item, str) and item:
                        self._pending_operations.append(item)
        self._bank_written = True

    def _wait_for_operations(self) -> None:
        if self.fallback or not self.async_retain or not self._bank_written:
            return
        deadline = time.monotonic() + max(1.0, self.wait_timeout_s)
        while time.monotonic() < deadline:
            remaining: list[str] = []
            for op_id in self._pending_operations:
                status_resp = self._request(
                    "GET",
                    f"/v1/default/banks/{self._bank_id}/operations/{op_id}",
                )
                status = (
                    str(status_resp.get("status", "")).lower()
                    if isinstance(status_resp, dict)
                    else ""
                )
                if status in {"failed", "cancelled"}:
                    err = (
                        status_resp.get("error_message", "")
                        if isinstance(status_resp, dict)
                        else ""
                    )
                    raise RuntimeError(f"hindsight operation {op_id} {status}: {err}")
                if status not in {"completed", "not_found"}:
                    remaining.append(op_id)
            self._pending_operations = remaining
            if not self._pending_operations:
                listed = self._request(
                    "GET",
                    f"/v1/default/banks/{self._bank_id}/operations?limit=100",
                )
                ops = listed.get("operations", []) if isinstance(listed, dict) else []
                active = [
                    op
                    for op in ops
                    if isinstance(op, dict)
                    and str(op.get("status", "")).lower() in {"pending", "processing"}
                ]
                if not active:
                    return
            time.sleep(0.5)
        raise RuntimeError(
            f"hindsight timed out waiting for operations in bank {self._bank_id}"
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get(self._bank_id, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        self._wait_for_operations()
        # No native top_k: budget + max_tokens is a token budget, not a rank.
        response = self._request(
            "POST",
            f"/v1/default/banks/{self._bank_id}/memories/recall",
            {"query": query, "budget": "mid", "max_tokens": 4096},
        )
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        try:
            response = self._request("GET", "/health")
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
        # ``total_tokens`` in a service response is diagnostic only; the
        # harness prices explicit input/output token fields, never estimates.
        return self._meter.drain()

    def close(self) -> None:
        if self.fallback or not self._bank_written or not self._bank_id:
            return
        try:
            self._request("DELETE", f"/v1/default/banks/{self._bank_id}")
        except RuntimeError:
            pass
        finally:
            self._bank_written = False
