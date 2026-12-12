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

The same hop also serves as the benchmark's network egress balancer:
when a shared ``limiter`` (one run-wide RPM/TPM token bucket) is
passed, every LLM attempt through ANY proxy instance of the run —
ReMe shard proxies, the runner-client proxy (agent/judge/mem0), the
LedgerMind core proxy — acquires from that one bucket before
forwarding, retries included (each retry is a new HTTP request).
Host-process clients use :attr:`MeteringProxy.host_base_url`
(127.0.0.1); container clients use :attr:`MeteringProxy.base_url`
(host.docker.internal). The embedding leg is optional: with no
embedding upstream configured the proxy answers 404 there (local
embedding endpoints are never routed through the provider proxy).

``GatewayProxy`` is the single physical door: ONE listener for the
whole run dispatching by path prefix (``/reme-s<i>/``, ``/runner/``,
``/ledgermind-core/``) to embedded per-route ``MeteringProxy``
instances with the prefix stripped. Per-route proxies keep their own
ledger files, counters and ``snapshot()`` semantics (ReMe backend
settle reads per-shard snapshots exactly as before); ledger rows
gain a ``route`` tag. Unknown prefixes get 404, never a blind
forward. A proxy in embedded mode never binds its own listener.
"""

from __future__ import annotations

import email.utils
import json
import math
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _estimate_tokens(text: str) -> int:
    """Deterministic text-token estimate (repo quota pattern)."""

    return len(_TOKEN_RE.findall(text))


def _estimate_request_tokens(request_body: Mapping[str, Any]) -> int:
    """Prompt-token estimate for one LLM request body (quota cost).

    Same cheap regex estimator as
    ``harness.session_action_providers.estimate_prompt_tokens`` (kept
    local so this import-light module does not pull the provider stack
    into every shard proxy): serialize the whole request body (messages,
    tools, parameters) and count word/punctuation tokens.
    """

    text = json.dumps(request_body, ensure_ascii=False, separators=(",", ":"))
    return _estimate_tokens(text)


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


_RATE_LIMIT_MAX_RETRIES = 6
_RATE_LIMIT_MAX_DELAY_S = 60.0


def _retry_after_delay(raw: str | None, attempt: int) -> float:
    """Retry-After (seconds or HTTP date), else 1, 2, 4 ... s, capped."""

    default_delay = min(_RATE_LIMIT_MAX_DELAY_S, float(2**attempt))
    if not raw:
        return default_delay
    text = str(raw).strip()
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is not None:
        # A negative or non-finite header is invalid, not an immediate
        # retry: fall back to the same exponential backoff as a missing
        # or unparseable header.
        if not math.isfinite(value) or value < 0:
            return default_delay
        return min(_RATE_LIMIT_MAX_DELAY_S, value)
    try:
        target = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return default_delay
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    delta = (target - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(delta) or delta < 0:
        return default_delay
    return min(_RATE_LIMIT_MAX_DELAY_S, delta)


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
        limiter: Any | None = None,
        accept_upstream_key_as_client: bool = False,
        additional_client_api_keys: Iterable[str] | None = None,
        embedded: bool = False,
        normalize_embedding_encoding_format: bool = False,
        normalize_tool_choice: bool = False,
        reasoning_effort: str | None = None,
        reasoning_style: str = "flat",
        upstream_rerank_url: str | None = None,
        retry_rate_limited: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not upstream_llm_base_url.strip():
            raise ValueError("metering proxy: upstream LLM base_url is required")
        if not llm_api_key:
            raise ValueError("metering proxy: LLM api key is required")
        # The embedding leg is optional: host-side egress proxies for
        # LLM-only clients (runner agent/judge/mem0, LedgerMind core
        # generation) pass an empty embedding upstream and the proxy
        # answers 404 on /embeddings instead of forwarding. ReMe shard
        # proxies always pass a real local embedding upstream.
        self._upstream_llm = upstream_llm_base_url.rstrip("/")
        self._upstream_embedding = (
            upstream_embedding_base_url.rstrip("/")
            if upstream_embedding_base_url
            else None
        )
        self._llm_api_key = llm_api_key
        self._embedding_api_key = embedding_api_key or ""
        self._rates = {
            "input": float(rates.get("input", 0.0)),
            "cached_input": float(rates.get("cached_input", rates.get("input", 0.0))),
            "output": float(rates.get("output", 0.0)),
        }
        self.ledger_path = Path(ledger_path)
        self._client_api_key = client_api_key or secrets.token_urlsafe(32)
        self._request_timeout_s = float(request_timeout_s)
        self._clock = clock
        # Monotonic seam for the retry deadline/elapsed latency only;
        # ``clock`` above stays the wall clock stamped into ledger rows
        # (``last_activity_ts`` is compared against ``time.time()``).
        self._monotonic_clock = monotonic_clock
        # Optional shared provider quota limiter (one token bucket per
        # run, shared by every shard proxy in this process; see
        # ``harness.session_action_providers.ProviderQuotaLimiter``).
        # ``None`` keeps the pre-limiter behavior (smoke/tests). Duck-
        # typed on ``acquire(estimated_tokens)`` to stay import-light.
        self._limiter = limiter
        # Accepted client credentials. Default: the per-start dummy
        # only. Host-side egress proxies (runner/core clients send
        # their real provider key, resolved by their own secret
        # machinery) additionally accept the upstream key itself
        # and/or caller-supplied extra keys (e.g. the mem0 LLM key
        # when it differs from the runner key). Forwarding always
        # stamps the upstream key; keys are never ledgered.
        client_keys = {self._client_api_key}
        if accept_upstream_key_as_client:
            client_keys.add(llm_api_key)
        for extra in additional_client_api_keys or ():
            if extra:
                client_keys.add(str(extra))
        self._client_keys = frozenset(client_keys)
        # Embedded mode (behind GatewayProxy): this instance owns no
        # listener; the gateway sets _route_name/_gateway_*_base_url
        # and this proxy's port at registration. start() refuses.
        self._embedded = bool(embedded)
        # Opt-in encoding_format normalization (base64 -> float) on the
        # embedding leg only. Only the hindsight route enables it (its
        # server's OpenAI embeddings client sends the SDK-default
        # "base64" that the local Nemotron upstream rejects); runner /
        # ledgermind / reme routes keep byte-for-byte bodies.
        self._normalize_embedding_encoding_format = bool(
            normalize_embedding_encoding_format
        )
        # Opt-in tool_choice normalization ("required"/"none"/named
        # dict -> "auto") on the LLM leg only. Only the hindsight route
        # enables it (its server's reflect agent sends
        # tool_choice="required" with tools, which the Meta upstream
        # rejects: only "auto" is supported for tool_choice); runner /
        # ledgermind / reme routes keep byte-for-byte bodies.
        self._normalize_tool_choice = bool(normalize_tool_choice)
        # One memory reasoning effort for every arm (provider.json
        # ``memory_reasoning_effort``). When set, every LLM request on
        # this route carries exactly that effort in the provider's own
        # style (flat ``reasoning_effort`` or OpenRouter's nested
        # ``reasoning.effort``); any effort the memory product sent on
        # its own is replaced, and the ledger row records both.
        if reasoning_style not in {"flat", "nested_openrouter"}:
            raise ValueError(
                f"metering proxy: unknown reasoning_style {reasoning_style!r}"
            )
        self._reasoning_effort = (
            str(reasoning_effort).strip() if reasoning_effort else None
        ) or None
        self._reasoning_style = reasoning_style
        # Optional rerank leg: a Cohere-compatible ``/rerank`` endpoint
        # on the host (the reranker service the operator runs). Only
        # routes whose product ships a reranker opt in; containers
        # cannot reach host loopback directly, so the call goes through
        # this hop. No tokens or cost are metered for it.
        self._upstream_rerank = (
            upstream_rerank_url.rstrip("/") if upstream_rerank_url else None
        )
        # Opt-in 429 retry on the LLM leg (memory routes only). The
        # 429s a memory product sees here come from the benchmark
        # itself: every arm, shard and the agent share one provider
        # quota at once, which a real user running one memory with
        # their own key never hits. A failed extraction call would
        # silently cost that product memory (v5: ReMe lost 17 calls
        # this way), so the hop waits (Retry-After, else exponential
        # backoff) and tries again, re-acquiring the shared limiter
        # each time, within this proxy's request timeout. The runner
        # route keeps it off: the agent and judge clients count and
        # retry their own 429s.
        self._retry_rate_limited = bool(retry_rate_limited)
        self._sleep = sleep
        self._route_name: str | None = None
        self._gateway_container_base_url: str | None = None
        self._gateway_host_base_url: str | None = None
        self._lock = threading.Lock()
        self._counters: dict[str, Any] = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            # finish_reason == "length": the reply was cut at the
            # request's max_tokens (the memory got a truncated answer).
            "llm_length_truncated": 0,
            # LLM calls that reached no 200 answer: upstream error,
            # connection failure or this proxy's own request timeout
            # (auth/stream rejections are counted separately below).
            "llm_upstream_failures": 0,
            # 429 answers this proxy absorbed by waiting and retrying
            # (``retry_rate_limited`` routes only). A call that still
            # fails after the last retry counts in llm_upstream_failures.
            "llm_rate_limited_retries": 0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "embedding_estimated_token_calls": 0,
            "rerank_calls": 0,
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
    def limiter(self) -> Any | None:
        return self._limiter

    @property
    def embedded(self) -> bool:
        return self._embedded

    @property
    def route_name(self) -> str | None:
        return self._route_name

    @property
    def base_url(self) -> str:
        if self._gateway_container_base_url is not None:
            return self._gateway_container_base_url
        if self.port is None:
            raise RuntimeError("metering proxy is not started")
        return f"http://host.docker.internal:{self.port}/v1"

    @property
    def host_base_url(self) -> str:
        """Loopback URL for host-process clients (runner/mem0/core)."""

        if self._gateway_host_base_url is not None:
            return self._gateway_host_base_url
        if self.port is None:
            raise RuntimeError("metering proxy is not started")
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> None:
        if self._embedded:
            raise RuntimeError(
                "embedded metering proxy has no own listener; "
                "register it with GatewayProxy"
            )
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
                if row.get("finish_reason") == "length":
                    self._counters["llm_length_truncated"] += 1
            elif row.get("kind") == "llm" and row.get("rate_limited_retry"):
                self._counters["llm_rate_limited_retries"] += 1
            elif (
                row.get("kind") == "llm"
                and not row.get("rejected_auth")
                and not row.get("rejected_stream")
            ):
                self._counters["llm_upstream_failures"] += 1
            elif row.get("kind") == "rerank" and row.get("upstream_status") == 200:
                self._counters["rerank_calls"] += 1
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
        if self._route_name is not None:
            row.setdefault("route", self._route_name)
        try:
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _forward(
        self,
        kind: str,
        raw: bytes,
        request_body: Mapping[str, Any],
        deadline: float | None = None,
    ) -> tuple[int, str, bytes, str | None, bool]:
        """One upstream attempt.

        Returns (status, content type, body, Retry-After, forwarded).
        ``forwarded`` is False only when a ``deadline`` was given and
        had already passed after the limiter wait: no attempt was made
        and status 0 (the usual connection-failure answer) is returned
        for the caller to replace with the last upstream answer.
        Without a deadline the attempt always gets the full request
        timeout, exactly as before.
        """

        if kind == "llm" and self._limiter is not None:
            # Shared provider quota gate: every LLM HTTP attempt —
            # including service-side retries, which arrive as new
            # requests — acquires from the one run-wide token bucket
            # before forwarding. Embedding traffic (local Nemotron) is
            # deliberately not limited. Blocks (sleeping outside the
            # bucket lock) until RPM/TPM tokens are available.
            self._limiter.acquire(_estimate_request_tokens(request_body))

        attempt_timeout_s = self._request_timeout_s
        if deadline is not None:
            # Recompute after the (possibly long) limiter wait: an
            # attempt never starts past the deadline, and never gets
            # more than the time remaining up to it.
            remaining_s = deadline - self._monotonic_clock()
            if remaining_s <= 0:
                return (
                    0,
                    "application/json",
                    b'{"error":{"message":"upstream connection failed"}}',
                    None,
                    False,
                )
            attempt_timeout_s = min(attempt_timeout_s, remaining_s)

        upstream_headers = {"Content-Type": "application/json"}
        if kind == "llm":
            upstream_url = f"{self._upstream_llm}/chat/completions"
            upstream_headers["Authorization"] = f"Bearer {self._llm_api_key}"
        elif kind == "rerank":
            assert self._upstream_rerank is not None
            upstream_url = self._upstream_rerank
        else:
            upstream_url = f"{self._upstream_embedding}/embeddings"
            upstream_headers["Authorization"] = f"Bearer {self._embedding_api_key}"
        upstream_request = urllib.request.Request(
            upstream_url,
            data=raw,
            headers=upstream_headers,
            method="POST",
        )
        status = 0
        retry_after: str | None = None
        response_body = b""
        content_type = "application/json"
        try:
            with urllib.request.urlopen(
                upstream_request, timeout=attempt_timeout_s
            ) as response:
                status = int(response.status)
                content_type = response.headers.get("Content-Type") or content_type
                response_body = response.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if exc.headers is not None:
                content_type = exc.headers.get("Content-Type") or content_type
                retry_after = exc.headers.get("Retry-After")
            try:
                response_body = exc.read()
            except OSError:
                response_body = b""
        except (urllib.error.URLError, OSError, TimeoutError):
            status = 0
            response_body = b'{"error":{"message":"upstream connection failed"}}'
        return status, content_type, response_body, retry_after, True

    def _rate_limit_delay(
        self,
        kind: str,
        status: int,
        retry_after: str | None,
        attempt: int,
        started: float,
    ) -> float | None:
        """Seconds to wait before retrying a 429, or ``None`` to stop.

        Only LLM calls on ``retry_rate_limited`` routes retry, at most
        ``_RATE_LIMIT_MAX_RETRIES`` times, and never past this proxy's
        own request timeout counted from the first attempt.
        """

        if (
            kind != "llm"
            or status != 429
            or not self._retry_rate_limited
            or attempt >= _RATE_LIMIT_MAX_RETRIES
        ):
            return None
        delay = _retry_after_delay(retry_after, attempt)
        remaining = self._request_timeout_s - (self._monotonic_clock() - started)
        if delay >= remaining:
            return None
        return delay

    def _send_json(
        self, handler: BaseHTTPRequestHandler, status: int, body: bytes
    ) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        # Monotonic start: the retry deadline and latencies are elapsed
        # spans; ledger ``ts`` stamps below keep using the wall clock.
        started = self._monotonic_clock()
        path = (handler.path or "").split("?", 1)[0].rstrip("/")
        if path.endswith("/chat/completions"):
            kind = "llm"
        elif path.endswith("/embeddings"):
            kind = "embedding"
        elif path.endswith("/rerank") and self._upstream_rerank is not None:
            kind = "rerank"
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
        presented_key = auth[len("Bearer ") :] if auth.startswith("Bearer ") else ""
        if presented_key not in self._client_keys:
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
                "latency_ms": round((self._monotonic_clock() - started) * 1000),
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

        if kind == "embedding" and self._upstream_embedding is None:
            # LLM-only egress proxy: local embedding endpoints are
            # never routed through the provider proxy.
            self._send_json(handler, 404, b'{"error":{"message":"not found"}}')
            return

        # Measured compatibility gap (hindsight phase-0 G4, 2026-12-10):
        # the Hindsight server's OpenAI embeddings client sends
        # ``encoding_format="base64"`` (openai SDK default), but the local
        # Nemotron embedding upstream validates ``encoding_format`` as the
        # literal ``"float"`` and answers 422 — every retain/recall then
        # fails server-side after retries. Normalize base64 -> float on
        # the embedding leg only (LLM bodies stay byte-for-byte), and flag
        # the rewrite in the ledger row so the deviation is auditable.
        # Scoped by ``normalize_embedding_encoding_format``: only the
        # hindsight route opts in; every other route forwards bodies
        # unchanged.
        encoding_format_rewritten = False
        if (
            self._normalize_embedding_encoding_format
            and kind == "embedding"
            and request_body.get("encoding_format") == "base64"
        ):
            request_body = {**request_body, "encoding_format": "float"}
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            encoding_format_rewritten = True

        # Measured compatibility gap (hindsight reflect smoke,
        # 2026-12-11): the Hindsight server's reflect agent sends its
        # first LLM call with tools and ``tool_choice="required"``,
        # but the Meta upstream (api.meta.ai/v1, muse-ember-1.1)
        # answers 400: only ``"auto"`` is supported for ``tool_choice``
        # (``"none"``, ``"required"`` and named function choices are
        # not). The server retries, the plugin's 15s reflect timeout
        # expires, and the probe silently degrades to the recall
        # fallback. Normalize any non-"auto" choice -> "auto" on the
        # LLM leg only (extension of the scoped encoding_format
        # normalization above), flagging the rewrite in the ledger row
        # (``tool_choice_rewritten`` / ``tool_choice_original``) so the
        # deviation stays auditable. Scoped by
        # ``normalize_tool_choice``: only the hindsight route opts in;
        # every other route forwards bodies unchanged.
        tool_choice_rewritten = False
        tool_choice_original: str | None = None
        if (
            self._normalize_tool_choice
            and kind == "llm"
            and "tool_choice" in request_body
            and request_body.get("tool_choice") != "auto"
        ):
            original_tool_choice = request_body.get("tool_choice")
            if isinstance(original_tool_choice, str):
                tool_choice_original = original_tool_choice[:512]
            else:
                tool_choice_original = json.dumps(
                    original_tool_choice, ensure_ascii=False, separators=(",", ":")
                )[:512]
            request_body = {**request_body, "tool_choice": "auto"}
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            tool_choice_rewritten = True

        reasoning_effort_original: str | None = None
        if kind == "llm" and self._reasoning_effort is not None:
            previous = request_body.get("reasoning_effort")
            if previous is None and isinstance(request_body.get("reasoning"), Mapping):
                previous = request_body["reasoning"].get("effort")
            if previous is not None:
                reasoning_effort_original = str(previous)[:64]
            request_body = {
                key: value
                for key, value in request_body.items()
                if key not in {"reasoning_effort", "reasoning"}
            }
            if self._reasoning_style == "nested_openrouter":
                request_body["reasoning"] = {"effort": self._reasoning_effort}
            else:
                request_body["reasoning_effort"] = self._reasoning_effort
            raw = json.dumps(
                request_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")

        # Real deadline for retrying routes: every attempt — the first
        # included — must finish within this route's own request
        # timeout counted from the first attempt. Non-retry routes and
        # non-LLM legs keep the pre-deadline behavior (full timeout per
        # attempt, no post-limiter check).
        deadline = (
            started + self._request_timeout_s
            if kind == "llm" and self._retry_rate_limited
            else None
        )
        attempt = 0
        retries_forwarded = 0
        pending_retry_row: dict[str, Any] | None = None
        last_status = 0
        last_content_type = "application/json"
        last_response_body = b'{"error":{"message":"upstream connection failed"}}'
        while True:
            status, content_type, response_body, retry_after, forwarded = self._forward(
                kind, raw, request_body, deadline=deadline
            )
            if not forwarded:
                # The deadline passed during the sleep/limiter wait, so
                # no attempt followed the pending 429: it is not counted
                # as a retry, and the last upstream answer stands as the
                # final failure (counted exactly once below).
                status, content_type, response_body = (
                    last_status,
                    last_content_type,
                    last_response_body,
                )
                break
            if pending_retry_row is not None:
                # Only now is it certain another attempt really followed
                # the absorbed 429, so only now is it ledgered/counted.
                self._record(pending_retry_row)
                retries_forwarded += 1
                pending_retry_row = None
            delay = self._rate_limit_delay(kind, status, retry_after, attempt, started)
            if delay is None:
                break
            pending_retry_row = {
                "ts": self._clock(),
                "kind": kind,
                "model": request_body.get("model"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
                "upstream_status": status,
                "latency_ms": round((self._monotonic_clock() - started) * 1000),
                "tokens_source": "none",
                "rate_limited_retry": True,
                "retry_attempt": attempt + 1,
                "retry_delay_s": round(delay, 3),
            }
            last_status, last_content_type, last_response_body = (
                status,
                content_type,
                response_body,
            )
            self._sleep(delay)
            attempt += 1

        latency_ms = round((self._monotonic_clock() - started) * 1000)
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
            "tool_choice_rewritten": tool_choice_rewritten,
            "tool_choice_original": tool_choice_original,
        }
        if retries_forwarded:
            row["rate_limited_retries"] = retries_forwarded
        if encoding_format_rewritten:
            row["encoding_format_rewritten"] = True
        if kind == "llm" and self._reasoning_effort is not None:
            row["reasoning_effort"] = self._reasoning_effort
            row["reasoning_effort_original"] = reasoning_effort_original
        try:
            parsed = json.loads(response_body) if response_body else {}
        except (ValueError, UnicodeDecodeError):
            parsed = {}
        if kind == "rerank":
            if status == 200 and isinstance(parsed, dict):
                results = parsed.get("results")
                if isinstance(results, list):
                    row["rerank_results"] = len(results)
            documents = request_body.get("documents")
            if isinstance(documents, list):
                row["rerank_documents"] = len(documents)
        elif status == 200 and isinstance(parsed, dict):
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


class GatewayProxy:
    """One physical listener fronting every provider-egress route.

    Routes are path prefixes (``/reme-s<i>/``, ``/runner/``,
    ``/ledgermind-core/``) mapped to embedded ``MeteringProxy``
    instances. The prefix is stripped before the route proxy handles
    the request, so each route's upstream sees the clean provider
    path (``/v1/chat/completions``). Unknown prefixes get a 404 and
    are never forwarded. All routes share the one run-wide token
    bucket object they were constructed with; per-route ledgers and
    snapshots stay separate (route-tagged rows).
    """

    def __init__(self, routes: Mapping[str, MeteringProxy] | None = None) -> None:
        self._routes: dict[str, MeteringProxy] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None
        for name, proxy in dict(routes or {}).items():
            self.register_route(name, proxy)

    @property
    def routes(self) -> dict[str, MeteringProxy]:
        with self._lock:
            return dict(self._routes)

    def _attach(self, name: str, proxy: MeteringProxy) -> None:
        assert self.port is not None
        proxy.port = self.port
        proxy._gateway_container_base_url = (
            f"http://host.docker.internal:{self.port}/{name}/v1"
        )
        proxy._gateway_host_base_url = f"http://127.0.0.1:{self.port}/{name}/v1"

    def register_route(self, name: str, proxy: MeteringProxy) -> None:
        if not name or "/" in name:
            raise ValueError(f"gateway route name must be one path segment: {name!r}")
        if proxy._server is not None:
            raise ValueError(
                "gateway route proxy already owns a listener; "
                "construct it embedded=True instead"
            )
        proxy._embedded = True
        proxy._route_name = name
        proxy.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._routes[name] = proxy
        if self.port is not None:
            self._attach(name, proxy)

    def container_route_url(self, name: str) -> str:
        if self.port is None:
            raise RuntimeError("gateway proxy is not started")
        return f"http://host.docker.internal:{self.port}/{name}/v1"

    def host_route_url(self, name: str) -> str:
        if self.port is None:
            raise RuntimeError("gateway proxy is not started")
        return f"http://127.0.0.1:{self.port}/{name}/v1"

    def _dispatch(self, handler: BaseHTTPRequestHandler) -> None:
        raw = handler.path or ""
        path_part, sep, query = raw.partition("?")
        parts = path_part.strip("/").split("/", 1)
        route: MeteringProxy | None = None
        rest = ""
        if len(parts) == 2:
            with self._lock:
                route = self._routes.get(parts[0])
            rest = parts[1]
        if route is None:
            body = b'{"error":{"message":"not found"}}'
            handler.send_response(404)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return
        handler.path = "/" + rest + (sep + query if sep else "")
        route._handle(handler)

    def start(self) -> None:
        if self._server is not None:
            return
        gateway = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                gateway._dispatch(self)

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        # 0.0.0.0: containers reach the gateway via host.docker.internal.
        self._server = ThreadingHTTPServer(("0.0.0.0", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        with self._lock:
            routes = dict(self._routes)
        for name, proxy in routes.items():
            self._attach(name, proxy)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="provider-egress-gateway",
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
