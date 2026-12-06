"""LedgerMind local-product HTTP adapter with a deterministic fallback.

Conflict-of-interest disclosure: the MemROI maintainer also maintains this
product. Any future live run must be disclosed and run on equal terms, on the
owner's machine only. This adapter uses only the public loopback HTTP contract
(`/rounds`, `/context/retrieve`, `/health/live`); no implementation from the
product's closed core is imported or vendored. Live results cannot be claimed
as parity with the archived pilot without that closed configuration.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
import uuid
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts


class LedgerMindAdapter:
    name = "ledgermind"
    version = "5.0.0"
    license = "BUSL-1.1 (local/); Apache-2.0 (protocol/integrations/cloud); closed Core"
    docs_url = "https://ledgermind.org/"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_token: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_LEDGERMIND_BASE_URL")
            or "http://127.0.0.1:8765"
        ).rstrip("/")
        self.api_token = (
            api_token or os.environ.get("MEMROI_LEDGERMIND_API_TOKEN") or None
        )
        configured = mode or adapter_mode("ledgermind")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = timeout_s
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self.memory_space_id = ""
        self.idempotency_key = ""
        self._round = 0
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def round(self) -> int:
        return self._round

    @property
    def deviations(self) -> list[str]:
        deviations = [
            "limit_instead_of_top_k",
            "raw_round_schema_unverified",
            "closed_core_required_for_live",
            "pilot_config_unavailable",
        ]
        if self.fallback:
            deviations.append("fallback_retrieval")
        return deviations

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "limit": 8,
            "limit_min": 1,
            "limit_max": 50,
            "schema_version": 2,
            "health_endpoint": "/health/live",
            "capture": "asynchronous RawRound delivery",
            "retrieval_usage": "outbox-based, queued is not confirmed",
        }

    def reset(self) -> None:
        """Fresh memory space and idempotency namespace per scenario."""
        self.memory_space_id = f"memroi-{uuid.uuid4().hex[:12]}"
        seed = uuid.uuid4().hex
        self.idempotency_key = "sha256:" + hashlib.sha256(seed.encode()).hexdigest()
        self._round = 0
        self._store = {}

    def _round_key(self, number: int) -> str:
        material = f"{self.idempotency_key}:{number}"
        return "sha256:" + hashlib.sha256(material.encode()).hexdigest()

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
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
                f"ledgermind {method} {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"ledgermind {method} {path} failed") from exc
        if isinstance(body, dict):
            self._meter.record(body)
        return body

    def ingest(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            self._round += 1
            content = str(event.get("content", ""))
            if self.fallback:
                self._store.setdefault(self.memory_space_id, []).append(content)
                continue
            digest = hashlib.sha256(
                json.dumps(event, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            self._request(
                "POST",
                "/rounds",
                {
                    "schema_version": 2,
                    "idempotency_key": self._round_key(self._round),
                    "memory_space_id": self.memory_space_id,
                    "source": "memroi",
                    "round": self._round,
                    "payload_digest": "sha256:" + digest,
                },
            )

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get(self.memory_space_id, [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        response = self._request(
            "POST",
            "/context/retrieve",
            {
                "schema_version": 2,
                "memory_space_id": self.memory_space_id,
                "query": query,
                "limit": top_k,
            },
        )
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        try:
            response = self._request("GET", "/health/live")
        except RuntimeError:
            return False
        if isinstance(response, dict):
            return bool(
                response.get("status") == "ok"
                or response.get("healthy")
                or response.get("live")
            )
        return False

    def drain_usage(self) -> Usage | None:
        return self._meter.drain()

    def close(self) -> None:
        return None
