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


def _rfc3339_utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


class LedgerMindAdapter:
    name = "ledgermind"
    version = "5.0.0"
    license = "BUSL-1.1 (local/); Apache-2.0 (protocol/integrations/cloud); closed Core"
    docs_url = "https://ledgermind.org/"
    _space_lock = threading.Lock()
    _space_counter = 0

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_token: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
        wait_seconds: float | None = None,
        wait_ready: bool | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("MEMROI_LEDGERMIND_BASE_URL")
            or "http://127.0.0.1:8765"
        ).rstrip("/")
        self.api_token = (
            api_token or os.environ.get("MEMROI_LEDGERMIND_API_TOKEN") or None
        )
        self._fixed_memory_space_id = (
            os.environ.get("MEMROI_LEDGERMIND_MEMORY_SPACE_ID") or None
        )
        self._memory_space_prefix = (
            os.environ.get("MEMROI_LEDGERMIND_MEMORY_SPACE_PREFIX") or None
        )
        configured = mode or adapter_mode("ledgermind")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = timeout_s
        if wait_seconds is None:
            raw_wait = os.environ.get("MEMROI_LEDGERMIND_WAIT_SECONDS", "")
            self.wait_seconds = float(raw_wait) if raw_wait.strip() else 0.0
        else:
            self.wait_seconds = float(wait_seconds)
        if wait_ready is None:
            self.wait_ready = (
                os.environ.get("MEMROI_LEDGERMIND_WAIT_READY", "").strip().lower()
                in {"1", "true", "yes", "on"}
            )
        else:
            self.wait_ready = bool(wait_ready)
        self._wait_mode = (
            os.environ.get("MEMROI_LEDGERMIND_WAIT_MODE", "round").strip().lower()
        )
        raw_pools = os.environ.get("MEMROI_LEDGERMIND_WORKER_POOLS", "").strip()
        self._worker_pools: list[dict[str, Any]] | None = (
            json.loads(raw_pools) if raw_pools else None
        )
        self._dirty = False
        self._init_done = False
        self._meter = UsageMeter()
        self._store: dict[str, list[str]] = {}
        self.memory_space_id = ""
        self.idempotency_key = ""
        self._round = 0
        self.reset()
        self._init_done = True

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
            "retrieval_schema_version": 5,
            "health_endpoint": "/health/live",
            "capture": "asynchronous RawRound delivery",
            "retrieval_usage": "outbox-based, queued is not confirmed",
        }

    def reset(self) -> None:
        """Fresh memory space and idempotency namespace per scenario."""
        if self._worker_pools:
            if not self._init_done:
                entry = self._worker_pools[0]
            else:
                with type(self)._space_lock:
                    idx = type(self)._space_counter
                    type(self)._space_counter += 1
                entry = self._worker_pools[idx % len(self._worker_pools)]
            self.base_url = str(entry["base_url"]).rstrip("/")
            if entry.get("api_token"):
                self.api_token = str(entry["api_token"])
            self.memory_space_id = str(entry["memory_space_id"])
        elif self._fixed_memory_space_id:
            self.memory_space_id = self._fixed_memory_space_id
        elif self._memory_space_prefix:
            with type(self)._space_lock:
                type(self)._space_counter += 1
                idx = type(self)._space_counter
            self.memory_space_id = f"{self._memory_space_prefix}-{idx}"
        else:
            self.memory_space_id = f"memroi-{uuid.uuid4().hex[:12]}"
        seed = uuid.uuid4().hex
        self.idempotency_key = "sha256:" + hashlib.sha256(seed.encode()).hexdigest()
        self._round = 0
        self._dirty = False
        self._store = {}

    def _build_raw_round(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        round_num = self._round
        converted: list[dict[str, Any]] = []
        has_user = any(str(ev.get("role", "user")) == "user" for ev in events)
        if not has_user:
            converted.append(
                {
                    "event_id": f"memroi-{round_num}-user-boundary",
                    "sequence": 0,
                    "kind": "message",
                    "role": "user",
                    "content": [],
                    "final": False,
                }
            )

        last_assistant_idx: int | None = None
        for idx, event in enumerate(events):
            role = str(event.get("role", "user"))
            content = str(event.get("content", ""))
            if role == "tool":
                call_id = f"call-{round_num}-{idx}"
                tool_name = str(event.get("tool_name") or "tool")
                converted.append(
                    {
                        "event_id": f"memroi-{round_num}-call-{idx}",
                        "sequence": len(converted),
                        "kind": "tool_call",
                        "tool_call_id": call_id,
                        "tool_name": tool_name,
                        "content": [],
                        "final": False,
                    }
                )
                exit_code = event.get("exit_code")
                status = "error" if exit_code not in (None, 0) else "success"
                converted.append(
                    {
                        "event_id": f"memroi-{round_num}-res-{idx}",
                        "sequence": len(converted),
                        "kind": "tool_result",
                        "tool_call_id": call_id,
                        "status": status,
                        "content": [{"type": "text", "text": content}],
                        "final": False,
                    }
                )
            else:
                norm_role = (
                    role if role in {"user", "assistant", "system"} else "user"
                )
                if norm_role == "assistant":
                    last_assistant_idx = len(converted)
                converted.append(
                    {
                        "event_id": f"memroi-{round_num}-msg-{idx}",
                        "sequence": len(converted),
                        "kind": "message",
                        "role": norm_role,
                        "content": [{"type": "text", "text": content}],
                        "final": False,
                    }
                )

        if last_assistant_idx is not None:
            converted[last_assistant_idx]["final"] = True
        else:
            converted.append(
                {
                    "event_id": f"memroi-{round_num}-final",
                    "sequence": len(converted),
                    "kind": "message",
                    "role": "assistant",
                    "content": [],
                    "final": True,
                }
            )

        now_z = _rfc3339_utc_now()
        source = {
            "system": "memroi",
            "instance_id": self.memory_space_id,
            "profile_id": "benchmark",
            "session_id": self.memory_space_id,
            "round_id": f"round-{round_num}",
            "first_event_id": converted[0]["event_id"],
            "final_event_id": converted[-1]["event_id"],
            "event_ids": [item["event_id"] for item in converted],
            "source_schema_version": 1,
            "adapter_version": "0.3.0",
        }
        round_obj = {
            "started_at": now_z,
            "completed_at": now_z,
            "events": converted,
        }
        canonical = json.dumps(
            {"source": source, "round": round_obj},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        payload_digest = "sha256:" + hashlib.sha256(canonical).hexdigest()
        return {
            "schema_version": 2,
            "idempotency_key": payload_digest,
            "memory_space_id": self.memory_space_id,
            "source": source,
            "round": round_obj,
            "payload_digest": payload_digest,
        }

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

    @staticmethod
    def _is_activity_quiescent(activity: Any) -> bool:
        if not isinstance(activity, dict):
            return False
        if activity.get("quiescent") is not True:
            return False
        if int(activity.get("pending_writes") or 0) > 0:
            return False
        if int(activity.get("leased_tasks") or 0) > 0:
            return False
        local = activity.get("local")
        if isinstance(local, dict):
            if int(local.get("pending_commands") or 0) > 0:
                return False
            if int(local.get("delivering_commands") or 0) > 0:
                return False
        core = activity.get("core")
        if isinstance(core, dict):
            if int(core.get("operational_backlog") or 0) > 0:
                return False
            if int(core.get("embedding_backlog") or 0) > 0:
                return False
        return True

    def _probe_ready(self) -> bool:
        try:
            activity = self._request("GET", "/runtime/activity")
        except RuntimeError as exc:
            if "HTTP 404" not in str(exc):
                return False
        else:
            if not self._is_activity_quiescent(activity):
                return False
        try:
            details = self._request("GET", "/health/details")
        except RuntimeError:
            return False
        if not isinstance(details, dict):
            return False
        if details.get("full_ready") is True:
            return True
        if (
            details.get("readiness_reason") == "control_integrity_not_ready"
            and int(details.get("blocking_control_findings") or 0) == 0
        ):
            components = details.get("components")
            if isinstance(components, dict):
                object_facet = components.get("object_facet")
                control = components.get("control")
                if (
                    isinstance(object_facet, dict)
                    and object_facet.get("ready") is True
                    and isinstance(control, dict)
                    and control.get("status") == "failed"
                ):
                    return True
        return False

    def _wait_full_ready(self) -> None:
        deadline = time.monotonic() + max(self.timeout_s, 1800.0)
        last_control = 0.0
        while time.monotonic() < deadline:
            if self._probe_ready():
                self._dirty = False
                return
            now = time.monotonic()
            if now - last_control >= 2.0:
                last_control = now
                try:
                    self._request("POST", "/maintenance/control", {})
                except RuntimeError:
                    pass
                if self._probe_ready():
                    self._dirty = False
                    return
            time.sleep(0.5)
        raise RuntimeError("ledgermind did not reach full_ready before timeout")

    def ingest(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        if self.fallback:
            for event in events:
                self._round += 1
                self._store.setdefault(self.memory_space_id, []).append(
                    str(event.get("content", ""))
                )
            return
        self._round += 1
        payload = self._build_raw_round(events)
        self._request("POST", "/rounds", payload)
        self._dirty = True
        if self.wait_ready and self._wait_mode != "stage":
            self._wait_full_ready()
        elif self.wait_seconds > 0:
            time.sleep(self.wait_seconds)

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
        if self.wait_ready and self._dirty:
            self._wait_full_ready()
        response = self._request(
            "POST",
            "/context/retrieve",
            {
                "schema_version": 5,
                "memory_space_id": self.memory_space_id,
                "query": query,
                "limit": top_k,
            },
        )
        if isinstance(response, dict):
            injection = response.get("memory_injection")
            if isinstance(injection, dict):
                text = injection.get("text")
                if isinstance(text, str) and text.strip():
                    return [text]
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
