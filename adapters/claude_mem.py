"""Claude-Mem worker adapter with a deterministic in-process fallback.

Live mode follows the v16.0.4 session lifecycle over the worker's loopback
HTTP API: init → observations → summarize → session-end, then waits for
``/api/processing-status``. Retrieval uses ``GET /api/search`` with ``limit``,
not ``top_k``; ``/api/context/inject`` is only a documented fallback and is
never used as the primary path. Exact request bodies are declared as an
unverified deviation until checked against the pinned tag. The runner calls
``ingest()`` once per stage, so the live lifecycle repeats init, summarize and
session-end with the same session id; that risk is declared as
``session_lifecycle_per_stage_unverified``. No service is started by this
module.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from harness.config import adapter_mode
from harness.cost import Usage

from ._http import UsageMeter, extract_texts


def _worker_base_url() -> str:
    configured = os.environ.get("MEMROI_CLAUDE_MEM_BASE_URL")
    if configured:
        return configured.rstrip("/")
    port_raw = os.environ.get("CLAUDE_MEM_WORKER_PORT")
    if port_raw:
        try:
            port = int(port_raw)
        except ValueError as exc:
            raise ValueError("CLAUDE_MEM_WORKER_PORT must be an integer") from exc
    else:
        port = 37700 + os.getuid() % 100
    return f"http://127.0.0.1:{port}"


class ClaudeMemAdapter:
    name = "claude_mem"
    version = "16.0.4"
    license = "Apache-2.0"
    docs_url = "https://docs.claude-mem.ai/platform-integration"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or _worker_base_url()).rstrip("/")
        configured = mode or adapter_mode("claude_mem")
        # Any non-live configuration is an honest in-process fallback.
        self.mode = "live" if configured == "live" else "fallback"
        self.timeout_s = timeout_s
        self._meter = UsageMeter()
        self._store: dict[tuple[str, str], list[str]] = {}
        self._session_id = ""
        self._project = ""
        self.reset()

    @property
    def fallback(self) -> bool:
        return self.mode != "live"

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def project(self) -> str:
        return self._project

    @property
    def deviations(self) -> list[str]:
        deviations = [
            "limit_instead_of_top_k",
            "mixed_search_results",
            "embedding_384d_vs_benchmark_2048",
            "version_drift_16_0_4_vs_17_2_4",
            "format_json_unverified",
            "payload_contract_unverified",
        ]
        if self.fallback:
            deviations.append("fallback_retrieval")
        else:
            deviations.append("session_lifecycle_per_stage_unverified")
        return deviations

    @property
    def limits(self) -> dict[str, Any]:
        return {
            "top_k": 8,
            "limit": 8,
            "search_type": "observations",
            "search_format": "json (unverified value)",
            "embedding_dimensions": 384,
            "benchmark_embedding_dimensions": 2048,
            "embedding_dimensions_verified": False,
            "reset": "fresh session_id + project per scenario",
            "context_inject": "documented fallback only, not the primary path",
            "processing_wait": "GET /api/processing-status until isProcessing=false",
            "lifecycle_per_stage": (
                "repeated init/summarize/session-end with the same session id "
                "(unverified for live)"
            ),
        }

    def reset(self) -> None:
        """Fresh session and project namespace; no data survives a scenario."""
        self._session_id = uuid.uuid4().hex
        self._project = f"memroi-{uuid.uuid4().hex[:12]}"
        self._store = {}

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        if params:
            path = f"{path}?{urllib.parse.urlencode(params)}"
        headers = {"Accept": "application/json"}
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
                f"claude_mem {method} {path} failed with HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"claude_mem {method} {path} failed") from exc
        if isinstance(body, dict):
            self._meter.record(body)
        return body

    def _wait_for_processing(self) -> None:
        deadline = time.monotonic() + self.timeout_s
        while True:
            status = self._request(
                "GET",
                "/api/processing-status",
                params={"session_id": self._session_id},
            )
            if not (isinstance(status, dict) and status.get("isProcessing")):
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("claude_mem processing did not finish in time")
            time.sleep(0.05)

    def ingest(self, events: list[dict[str, Any]]) -> None:
        contents = [str(event.get("content", "")) for event in events]
        if self.fallback:
            self._store.setdefault((self._session_id, self._project), []).extend(
                contents
            )
            return
        self._request(
            "POST",
            "/api/sessions/init",
            {"session_id": self._session_id, "project": self._project},
        )
        observations = [
            {
                "session_id": self._session_id,
                "project": self._project,
                "tool_name": str(event.get("tool_name", "")),
                "tool_input": content,
                "tool_response": "",
                "cwd": ".",
            }
            for event, content in zip(events, contents)
        ]
        self._request(
            "POST",
            "/api/sessions/observations",
            {
                "session_id": self._session_id,
                "project": self._project,
                "observations": observations,
            },
        )
        self._request(
            "POST",
            "/api/sessions/summarize",
            {"session_id": self._session_id, "project": self._project},
        )
        self._request(
            "POST",
            "/api/sessions/session-end",
            {"session_id": self._session_id, "project": self._project},
        )
        self._wait_for_processing()

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        if self.fallback:
            stored = self._store.get((self._session_id, self._project), [])
            terms = {term for term in query.lower().split() if len(term) > 3}
            scored = [
                (sum(term in item.lower() for term in terms), index, item)
                for index, item in enumerate(stored)
            ]
            scored.sort(key=lambda row: (-row[0], row[1]))
            return [item for _, _, item in scored[: max(0, top_k)]]
        response = self._request(
            "GET",
            "/api/search",
            params={
                "query": query,
                "type": "observations",
                "format": "json",
                "limit": top_k,
            },
        )
        return extract_texts(response)

    def healthcheck(self) -> bool:
        if self.fallback:
            return True
        try:
            response = self._request("GET", "/api/health")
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
        return None
