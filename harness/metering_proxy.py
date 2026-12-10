"""Local metering proxy in front of the ReMe service's LLM/embedding calls.

Phase-0 gate G1/G2 facts this module is built on:

- the ReMe service accepts a proxy ``base_url`` for both its OpenAI LLM
  component and its OpenAI embedding component (``app_config`` shows the
  effective endpoints), so all extraction traffic can be funnelled
  through one local hop;
- the service is configured ``stream: false`` and sends non-streaming
  requests (usage present in the JSON reply), so ``stream: true`` is
  rejected with 400 instead of silently becoming unmetered;
- the local Nemotron embedding upstream returns **no** ``usage`` object,
  so embedding tokens fall back to the repo's deterministic text-token
  estimate (``estimate_prompt_tokens`` pattern) and are labelled as
  estimated in the ledger (``tokens_source``);
- a proxy bound to loopback only is unreachable from the service
  container via ``host.docker.internal`` (G2 failure), so the proxy
  binds all interfaces but requires a per-start random dummy bearer
  key: the service credential is that dummy, the real upstream keys
  never leave this process, and a wrong/missing dummy gets a 401
  without touching upstream.

Request/response bodies and keys are never written to the ledger;
only counters, token counts, cost, status and latency are recorded.
USD for LLM calls uses the provider rate table (same formula as
``harness/session_action_providers.py``); embedding USD is always 0.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _estimate_tokens(text: str) -> int:
    """Deterministic text-token estimate (repo quota pattern)."""

    return len(_TOKEN_RE.findall(text))


def _usage_int(usage: Mapping[str, Any], *names: str) -> int:
    for name in names:
        value = usage.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def _embedding_input_texts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, Mapping):
                for key in ("text", "content"):
                    inner = item.get(key)
                    if isinstance(inner, str):
                        out.append(inner)
                        break
        return out
    return []


class MeteringProxy:
    """One metering hop per ReMe shard server."""

    def __init__(
        self,
        *,
        upstream_llm_base_url: str,
        upstream_embedding_base_url: str,
        llm_api_key: str,
        embedding_api_key: str,
        rates: Mapping[str, float],
        ledger_path: str | Path,
        client_api_key: str | None = None,
        request_timeout_s: float = 900.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not upstream_llm_base_url.strip():
            raise ValueError("metering proxy: upstream LLM base_url is required")
        if not upstream_embedding_base_url.strip():
            raise ValueError("metering proxy: upstream embedding base_url is required")
        if not llm_api_key:
            raise ValueError("metering proxy: LLM api key is required")
        if not embedding_api_key:
            raise ValueError("metering proxy: embedding api key is required")
        self._upstream_llm = upstream_llm_base_url.rstrip("/")
        self._upstream_embedding = upstream_embedding_base_url.rstrip("/")
        self._llm_api_key = llm_api_key
        self._embedding_api_key = embedding_api_key
        self._rates = {
            "input": float(rates.get("input", 0.0)),
            "cached_input": float(rates.get("cached_input", rates.get("input", 0.0))),
            "output": float(rates.get("output", 0.0)),
        }
        self.ledger_path = Path(ledger_path)
        self._client_api_key = client_api_key or secrets.token_urlsafe(32)
        self._request_timeout_s = float(request_timeout_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._counters: dict[str, Any] = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "embedding_estimated_token_calls": 0,
            "rejected_stream_calls": 0,
            "rejected_auth_calls": 0,
            "last_activity_ts": None,
        }
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    @property
    def client_api_key(self) -> str:
        return self._client_api_key

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise RuntimeError("metering proxy is not started")
        return f"http://host.docker.internal:{self.port}/v1"

    def start(self) -> None:
        if self._server is not None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                proxy._handle(self)

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        # 0.0.0.0 is load-bearing: the service container reaches this
        # proxy via host.docker.internal (the host gateway address),
        # which a loopback-only bind does not serve (phase-0 G2).
        self._server = ThreadingHTTPServer(("0.0.0.0", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="reme-metering-proxy",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        server, self._server = self._server, None
        self.port = None
        server.shutdown()
        server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._counters)

    # -- internals ---------------------------------------------------------

    def _record(self, row: dict[str, Any]) -> None:
        with self._lock:
            if row.get("kind") == "llm" and row.get("upstream_status") == 200:
                self._counters["llm_calls"] += 1
                self._counters["llm_prompt_tokens"] += int(
                    row.get("prompt_tokens") or 0
                )
                self._counters["llm_completion_tokens"] += int(
                    row.get("completion_tokens") or 0
                )
                self._counters["llm_cached_tokens"] += int(
                    row.get("cached_tokens") or 0
                )
                self._counters["llm_cost_usd"] += float(row.get("cost_usd") or 0.0)
            elif row.get("kind") == "embedding" and row.get("upstream_status") == 200:
                self._counters["embedding_calls"] += 1
                self._counters["embedding_tokens"] += int(row.get("prompt_tokens") or 0)
                if row.get("tokens_source") == "estimated":
                    self._counters["embedding_estimated_token_calls"] += 1
            if row.get("rejected_stream"):
                self._counters["rejected_stream_calls"] += 1
            if row.get("rejected_auth"):
                self._counters["rejected_auth_calls"] += 1
            self._counters["last_activity_ts"] = float(row.get("ts") or self._clock())
        try:
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _send_json(
        self, handler: BaseHTTPRequestHandler, status: int, body: bytes
    ) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        started = self._clock()
        path = (handler.path or "").split("?", 1)[0].rstrip("/")
        if path.endswith("/chat/completions"):
            kind = "llm"
        elif path.endswith("/embeddings"):
            kind = "embedding"
        else:
            self._send_json(handler, 404, b'{"error":{"message":"not found"}}')
            return
        length = int(handler.headers.get("Content-Length") or 0)
        raw = handler.rfile.read(length) if length > 0 else b""
        try:
            request_body: dict[str, Any] = json.loads(raw) if raw else {}
        except (ValueError, UnicodeDecodeError):
            request_body = {}
        if not isinstance(request_body, dict):
            request_body = {}

        auth = handler.headers.get("Authorization") or ""
        if auth != f"Bearer {self._client_api_key}":
            row = {
                "ts": self._clock(),
                "kind": kind,
                "model": request_body.get("model"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": 0,
                "latency_ms": 0,
                "rejected_auth": True,
                "tokens_source": "none",
            }
            self._record(row)
            self._send_json(handler, 401, b'{"error":{"message":"unauthorized"}}')
            return

        if kind == "llm" and request_body.get("stream") is True:
            row = {
                "ts": self._clock(),
                "kind": kind,
                "model": request_body.get("model"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": 0,
                "latency_ms": round((self._clock() - started) * 1000),
                "rejected_stream": True,
                "tokens_source": "none",
            }
            self._record(row)
            self._send_json(
                handler,
                400,
                b'{"error":{"message":"streaming requests are not metered; '
                b'use stream=false"}}',
            )
            return

        if kind == "llm":
            upstream_url = f"{self._upstream_llm}/chat/completions"
            upstream_key = self._llm_api_key
        else:
            upstream_url = f"{self._upstream_embedding}/embeddings"
            upstream_key = self._embedding_api_key
        upstream_request = urllib.request.Request(
            upstream_url,
            data=raw,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {upstream_key}",
            },
            method="POST",
        )
        status = 0
        response_body = b""
        content_type = "application/json"
        try:
            with urllib.request.urlopen(
                upstream_request, timeout=self._request_timeout_s
            ) as response:
                status = int(response.status)
                content_type = response.headers.get("Content-Type") or content_type
                response_body = response.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if exc.headers is not None:
                content_type = exc.headers.get("Content-Type") or content_type
            try:
                response_body = exc.read()
            except OSError:
                response_body = b""
        except (urllib.error.URLError, OSError, TimeoutError):
            status = 0
            response_body = b'{"error":{"message":"upstream connection failed"}}'

        latency_ms = round((self._clock() - started) * 1000)
        row: dict[str, Any] = {
            "ts": self._clock(),
            "kind": kind,
            "model": request_body.get("model"),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0.0,
            "upstream_status": status,
            "latency_ms": latency_ms,
            "tokens_source": "none",
            "has_max_tokens": (
                "max_tokens" in request_body or "max_completion_tokens" in request_body
            ),
            "stream": request_body.get("stream"),
        }
        try:
            parsed = json.loads(response_body) if response_body else {}
        except (ValueError, UnicodeDecodeError):
            parsed = {}
        if status == 200 and isinstance(parsed, dict):
            usage = parsed.get("usage")
            if isinstance(usage, Mapping):
                details = usage.get("prompt_tokens_details")
                cached = 0
                if isinstance(details, Mapping):
                    cached = _usage_int(details, "cached_tokens")
                if not cached:
                    cached = _usage_int(usage, "cached_tokens")
                row["prompt_tokens"] = _usage_int(
                    usage, "prompt_tokens", "input_tokens"
                )
                row["completion_tokens"] = _usage_int(
                    usage, "completion_tokens", "output_tokens"
                )
                row["cached_tokens"] = cached
                if row["prompt_tokens"] or row["completion_tokens"]:
                    row["tokens_source"] = "usage"
            if kind == "llm":
                prompt = int(row["prompt_tokens"])
                cached_tokens = min(int(row["cached_tokens"]), prompt)
                completion = int(row["completion_tokens"])
                row["cost_usd"] = (
                    (prompt - cached_tokens) * self._rates["input"]
                    + cached_tokens * self._rates["cached_input"]
                    + completion * self._rates["output"]
                ) / 1_000_000
                choices = parsed.get("choices")
                if (
                    isinstance(choices, list)
                    and choices
                    and isinstance(choices[0], Mapping)
                ):
                    row["finish_reason"] = choices[0].get("finish_reason")
            else:
                row["cost_usd"] = 0.0
                if row.get("tokens_source") != "usage":
                    estimated = sum(
                        _estimate_tokens(text)
                        for text in _embedding_input_texts(request_body.get("input"))
                    )
                    row["prompt_tokens"] = estimated
                    row["tokens_source"] = "estimated" if estimated else "none"
                data = parsed.get("data")
                if isinstance(data, list):
                    row["embedding_count"] = len(data)
                    first = data[0] if data else None
                    if isinstance(first, Mapping) and isinstance(
                        first.get("embedding"), list
                    ):
                        row["embedding_dims"] = len(first["embedding"])
        self._record(row)

        handler.send_response(status if status else 502)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(response_body)))
        handler.end_headers()
        if response_body:
            handler.wfile.write(response_body)
