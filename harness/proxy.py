"""Loopback service-side metering proxy and identity firewall.

Intercepts OpenAI-compatible ``/chat/completions`` and ``/embeddings`` calls
made by external memory services so token usage is metered independently at
the provider boundary without trusting vendor self-reports or vendoring code.
Standard library only.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .cost import Usage
from .guards import JsonlLedger


@dataclass(frozen=True)
class UpstreamConfig:
    """Target OpenAI-compatible upstream for chat or embedding traffic."""

    base_url: str
    api_key: str | None = None
    model: str | None = None
    dimensions: int | None = None
    model_aliases: tuple[str, ...] = ()
    provider_route: str | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    service_tier: str | None = None
    timeout_s: float = 120.0


def _int_field(mapping: Any, key: str) -> int | None:
    if not isinstance(mapping, dict):
        return None
    value = mapping.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _extract_call_usage(
    raw_body: bytes, *, is_embedding: bool, success: bool
) -> tuple[Usage, float | None]:
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    provider_cost: float | None = None
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = None

    if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict):
        usage = parsed["usage"]
        prompt = _int_field(usage, "prompt_tokens")
        if prompt is None:
            prompt = _int_field(usage, "input_tokens")
        if prompt is None and is_embedding:
            prompt = _int_field(usage, "total_tokens")
        input_tokens = max(0, prompt or 0)

        cached = _int_field(usage.get("prompt_tokens_details"), "cached_tokens")
        if cached is None:
            cached = _int_field(usage.get("input_tokens_details"), "cached_tokens")
        cached_tokens = max(0, cached or 0)

        completion = _int_field(usage, "completion_tokens")
        if completion is None:
            completion = _int_field(usage, "output_tokens")

        reasoning = _int_field(
            usage.get("completion_tokens_details"), "reasoning_tokens"
        )
        if reasoning is None:
            reasoning = _int_field(
                usage.get("output_tokens_details"), "reasoning_tokens"
            )
        reasoning_tokens = max(0, reasoning or 0)
        # Subtract reasoning_tokens from completion_tokens so output_tokens
        # represents visible output only (no double-counting in usage_cost()).
        raw_out = max(0, completion or 0)
        output_tokens = max(0, raw_out - reasoning_tokens)

        raw_cost = usage.get("cost")
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
            provider_cost = float(raw_cost)

    return (
        Usage(
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            successful_calls=1 if success else 0,
            failed_calls=0 if success else 1,
        ),
        provider_cost,
    )


def _clamp_bedrock_json_schema(node: Any, max_limit: int = 10000) -> None:
    """Clamp JSON Schema ``maxLength``/``maxItems``/``maxProperties`` to Bedrock's 10,000 cap."""
    if isinstance(node, dict):
        for key in ("maxLength", "maxItems", "maxProperties"):
            val = node.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > max_limit:
                node[key] = max_limit
        for child in node.values():
            _clamp_bedrock_json_schema(child, max_limit=max_limit)
    elif isinstance(node, list):
        for item in node:
            _clamp_bedrock_json_schema(item, max_limit=max_limit)


def _apply_identity_firewall(
    body: dict[str, Any], upstream: UpstreamConfig, *, is_embedding: bool
) -> str | None:
    """Validate and canonicalize model, dimensions, and provider route in place.

    Returns an error message when the request violates pinned identity rules,
    or ``None`` when the sanitized payload may be forwarded upstream.
    """
    if upstream.model is not None:
        observed = body.get("model")
        if observed == f"openai/{upstream.model}":
            body["model"] = upstream.model
        elif is_embedding and observed in upstream.model_aliases:
            body["model"] = upstream.model
        elif observed != upstream.model:
            return "proxy rejected unexpected model identity"

    if is_embedding and upstream.dimensions is not None:
        if "dimensions" not in body or body["dimensions"] is None:
            body["dimensions"] = upstream.dimensions
        elif body["dimensions"] != upstream.dimensions:
            return "proxy rejected unexpected embedding dimensions"

    if not is_embedding and upstream.provider_route is not None:
        provider_routing = body.get("provider")
        if provider_routing is None:
            body["provider"] = {
                "only": [upstream.provider_route],
                "allow_fallbacks": False,
            }
        elif not (
            isinstance(provider_routing, dict)
            and provider_routing.get("only") == [upstream.provider_route]
            and provider_routing.get("allow_fallbacks") is False
        ):
            return "proxy rejected unexpected provider route"

    if (
        not is_embedding
        and upstream.reasoning_effort is not None
        and "reasoning" not in body
        and "reasoning_effort" not in body
    ):
        if "openrouter.ai" in upstream.base_url.lower():
            body["reasoning"] = {
                "effort": upstream.reasoning_effort,
                "exclude": True,
            }
        else:
            body["reasoning_effort"] = upstream.reasoning_effort

    if not is_embedding and upstream.temperature is not None:
        body["temperature"] = upstream.temperature

    if not is_embedding and upstream.service_tier is not None:
        body["service_tier"] = upstream.service_tier

    if not is_embedding and "bedrock-runtime" in upstream.base_url.lower():
        rf = body.get("response_format")
        if isinstance(rf, dict):
            js = rf.get("json_schema")
            if isinstance(js, dict) and isinstance(js.get("schema"), dict):
                _clamp_bedrock_json_schema(js["schema"])

    return None


class ServiceMeteringProxy:
    """Loopback OpenAI-compatible HTTP proxy that meters memory-service usage."""

    def __init__(
        self,
        *,
        chat_upstream: UpstreamConfig,
        embedding_upstream: UpstreamConfig | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        ledger_path: Path | None = None,
        operation_prefix: str = "memory",
    ) -> None:
        self.chat_upstream = chat_upstream
        self.embedding_upstream = embedding_upstream
        self.host = host
        self.port = port
        self.operation_prefix = operation_prefix
        self._ledger = JsonlLedger(ledger_path)
        self._lock = threading.Lock()
        self._pending_usage = Usage()
        self._total_usage = Usage()
        self._chat_usage = Usage()
        self._embedding_usage = Usage()
        self._provider_cost_usd: float | None = None
        self._pending_calls = 0
        self._total_calls = 0
        self._call_events: list[dict[str, Any]] = []
        self._cached_health_ready: dict[str, Any] | None = None
        self._local_embed_sem = threading.Semaphore(2)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def total_usage(self) -> Usage:
        with self._lock:
            return self._total_usage

    @property
    def chat_usage(self) -> Usage:
        with self._lock:
            return self._chat_usage

    @property
    def embedding_usage(self) -> Usage:
        with self._lock:
            return self._embedding_usage

    @property
    def provider_cost_usd(self) -> float | None:
        with self._lock:
            return self._provider_cost_usd

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._total_calls

    def drain_calls(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._call_events)
            self._call_events.clear()
            return items

    def drain_usage(self) -> Usage | None:
        with self._lock:
            if self._pending_calls == 0:
                return None
            chunk = self._pending_usage
            self._pending_usage = Usage()
            self._pending_calls = 0
            return chunk

    def _record_call(
        self,
        *,
        operation: str,
        status_code: int,
        model: str | None,
        call_usage: Usage,
        latency_ms: float,
        is_embedding: bool = False,
        provider_cost: float | None = None,
    ) -> None:
        event = {
            "operation": operation,
            "status_code": status_code,
            "model": model,
            "usage": call_usage.as_dict(),
            "provider_cost_usd": provider_cost,
            "latency_ms": round(latency_ms, 2),
        }
        with self._lock:
            self._pending_usage = self._pending_usage.add(call_usage)
            self._total_usage = self._total_usage.add(call_usage)
            if is_embedding:
                self._embedding_usage = self._embedding_usage.add(call_usage)
            else:
                self._chat_usage = self._chat_usage.add(call_usage)
            if provider_cost is not None:
                self._provider_cost_usd = (self._provider_cost_usd or 0.0) + provider_cost
            self._pending_calls += 1
            self._total_calls += 1
            self._call_events.append(event)
            self._ledger.write(event)

    def _models_payload(self) -> dict[str, Any]:
        seen: list[str] = []
        for cfg in (self.chat_upstream, self.embedding_upstream):
            if cfg and cfg.model and cfg.model not in seen:
                seen.append(cfg.model)
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model"} for model_id in seen],
        }

    def _embedding_health_ready_payload(self) -> dict[str, Any]:
        """Return upstream `/health/ready` metadata or a deterministic fallback."""
        with self._lock:
            if self._cached_health_ready is not None:
                return dict(self._cached_health_ready)

        upstream = self.embedding_upstream
        if upstream is None:
            return {"status": "ready"}

        base = upstream.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        req = urllib.request.Request(
            f"{base}/health/ready",
            headers={"Accept": "application/json"},
            method="GET",
        )
        result: dict[str, Any] | None = None
        try:
            with urllib.request.urlopen(req, timeout=min(upstream.timeout_s, 5.0)) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if isinstance(payload, dict):
                        fp = str(payload.get("embedding_fingerprint") or "").strip()
                        if fp and fp != "unknown":
                            result = dict(payload)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
            pass

        if result is not None:
            with self._lock:
                self._cached_health_ready = dict(result)
            return result

        identity = (
            f"{upstream.base_url.rstrip('/')}|{upstream.model}|{upstream.dimensions}"
        )
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return {
            "status": "ready",
            "embedding_model": upstream.model,
            "embedding_dimensions": upstream.dimensions,
            "embedding_fingerprint": f"sha256:{digest}",
        }

    def start(self) -> str:
        if self._server is not None:
            return f"http://{self.host}:{self.port}/v1"

        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def _send_json(self, status: int, payload: Any) -> None:
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _send_raw(self, status: int, content_type: str, body: bytes) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                path = urlsplit(self.path).path.rstrip("/") or "/"
                if path in {"/health", "/v1/health"}:
                    self._send_json(200, {"status": "ok"})
                    return
                if path in {"/health/ready", "/v1/health/ready"}:
                    self._send_json(200, owner._embedding_health_ready_payload())
                    return
                if path == "/v1/models":
                    self._send_json(200, owner._models_payload())
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path.rstrip("/")
                is_decision = False
                if path.endswith("/embeddings"):
                    is_embedding = True
                    upstream = owner.embedding_upstream or owner.chat_upstream
                    suffix = "/embeddings"
                    operation = f"{owner.operation_prefix}_embedding"
                elif path.endswith("/chat/completions"):
                    is_embedding = False
                    upstream = owner.chat_upstream
                    suffix = "/chat/completions"
                    operation = f"{owner.operation_prefix}_generation"
                elif path.endswith("/decisions"):
                    is_embedding = False
                    is_decision = True
                    upstream = owner.chat_upstream
                    suffix = "/alpha/decisions"
                    operation = f"{owner.operation_prefix}_decision"
                else:
                    self._send_json(404, {"error": "not_found"})
                    return

                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"error": "invalid_json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"error": "request_must_be_object"})
                    return

                if not is_decision:
                    rejection = _apply_identity_firewall(
                        body, upstream, is_embedding=is_embedding
                    )
                    if rejection is not None:
                        self._send_json(400, {"error": rejection})
                        return

                base_root = (
                    upstream.base_url.rstrip("/").removesuffix("/v1")
                    if is_decision
                    else upstream.base_url.rstrip("/")
                )
                target_url = f"{base_root}{suffix}"
                headers = {"Content-Type": "application/json"}
                if upstream.api_key:
                    headers["Authorization"] = f"Bearer {upstream.api_key}"
                started = time.monotonic()
                content_type = "application/json"
                status_code = 502
                resp_bytes = b""
                transient_codes = {429, 502, 503, 504, 529}
                max_proxy_retries = 5
                net_exc: Exception | None = None
                use_local_sem = is_embedding and upstream.base_url.startswith(
                    ("http://127.0.0.1", "http://localhost")
                )
                sem = owner._local_embed_sem if use_local_sem else nullcontext()
                for attempt in range(max_proxy_retries + 1):
                    req = urllib.request.Request(
                        target_url,
                        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    net_exc = None
                    try:
                        with sem:
                            with urllib.request.urlopen(req, timeout=upstream.timeout_s) as resp:
                                status_code = resp.status
                                content_type = resp.headers.get(
                                    "Content-Type", "application/json"
                                )
                                resp_bytes = resp.read()
                        break
                    except urllib.error.HTTPError as exc:
                        status_code = exc.code
                        content_type = (
                            exc.headers.get("Content-Type", "application/json")
                            if exc.headers
                            else "application/json"
                        )
                        resp_bytes = exc.read()
                        if status_code in transient_codes and attempt < max_proxy_retries:
                            raw_ra = exc.headers.get("Retry-After") if exc.headers else None
                            try:
                                delay = min(30.0, max(0.5, float(raw_ra))) if raw_ra else min(30.0, 1.0 * (2**attempt))
                            except ValueError:
                                delay = min(30.0, 1.0 * (2**attempt))
                            time.sleep(delay)
                            continue
                        break
                    except (urllib.error.URLError, TimeoutError) as exc:
                        net_exc = exc
                        if attempt < max_proxy_retries:
                            time.sleep(min(30.0, 1.0 * (2**attempt)))
                            continue
                        break
                recorded_model = (
                    (body.get("model") or upstream.model)
                    if is_decision
                    else (upstream.model or body.get("model"))
                )
                if net_exc is not None:
                    latency_ms = (time.monotonic() - started) * 1000.0
                    owner._record_call(
                        operation=operation,
                        status_code=502,
                        model=recorded_model,
                        call_usage=Usage(failed_calls=1),
                        latency_ms=latency_ms,
                        is_embedding=is_embedding,
                    )
                    self._send_json(
                        502, {"error": "upstream_error", "detail": type(net_exc).__name__}
                    )
                    return

                latency_ms = (time.monotonic() - started) * 1000.0
                success = 200 <= status_code < 300
                call_usage, provider_cost = _extract_call_usage(
                    resp_bytes, is_embedding=is_embedding, success=success
                )
                owner._record_call(
                    operation=operation,
                    status_code=status_code,
                    model=recorded_model,
                    call_usage=call_usage,
                    latency_ms=latency_ms,
                    is_embedding=is_embedding,
                    provider_cost=provider_cost,
                )
                self._send_raw(status_code, content_type, resp_bytes)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()
        return f"http://{self.host}:{self.port}/v1"

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None

    def __enter__(self) -> "ServiceMeteringProxy":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-base-url", required=True)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--chat-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--embedding-base-url", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-dimensions", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--ledger", type=Path, default=None)
    args = parser.parse_args()

    chat_key = os.environ.get(args.chat_api_key_env) or None
    chat_upstream = UpstreamConfig(
        base_url=args.chat_base_url,
        api_key=chat_key,
        model=args.chat_model,
    )
    embedding_upstream = None
    if args.embedding_base_url or args.embedding_model:
        embedding_upstream = UpstreamConfig(
            base_url=args.embedding_base_url or args.chat_base_url,
            api_key=chat_key,
            model=args.embedding_model,
            dimensions=args.embedding_dimensions,
        )

    proxy = ServiceMeteringProxy(
        chat_upstream=chat_upstream,
        embedding_upstream=embedding_upstream,
        host=args.host,
        port=args.port,
        ledger_path=args.ledger,
    )
    url = proxy.start()
    print(json.dumps({"listen": url}), flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        proxy.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
