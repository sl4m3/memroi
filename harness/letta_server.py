"""Letta Code runtime for the ``letta`` arm: model front + dream runs.

Every Letta Code process runs in the pinned ``letta/letta`` image (by
digest) with the family's own state directory mounted at
``/root/.letta`` and the checkpoint corpus mounted read-only at
``/corpus``. The image's own entrypoint is kept.

Model egress. Letta Code's OpenAI-compatible client always streams
(``stream: true`` with ``stream_options.include_usage``) and never sends
``reasoning_effort`` for a model it discovered through ``GET /models``
(measured with 0.34.98). The run's metering proxy rejects streamed calls
(it cannot meter them) and every memory arm runs its LLM calls at the
run's ``memory_reasoning_effort``. So the containers talk to a small
model front on the host, which:

- answers ``GET /models`` with the run model only (what
  ``letta connect openai-compatible`` validates and lists);
- relays ``POST /chat/completions`` to the metering route without
  ``stream``/``stream_options``, adding ``reasoning_effort`` when the
  request has none, and re-emits the JSON answer as the SSE chunks the
  client parses (content, reasoning, tool calls, finish reason, usage).
  The metering route is the final arbiter for reasoning effort (as on
  every memory route): it replaces whatever the request carries with
  the run's ``memory_reasoning_effort`` in the upstream's style and
  records the product's original value in the ledger;
- authenticates each family with its own random key and counts its
  calls, tokens and cost with the proxy's own rules, so the arm can
  report per-family usage and reconcile it with the route ledger.

Real upstream credentials stay in the host process (metering proxy).
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from harness.letta_backend import (
    LETTA_CORPUS_MOUNT,
    LETTA_STATE_MOUNT,
    ResolvedLettaConfig,
    resolve_secret,
)
from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_baselines import SessionActionError, reasoning_style
from harness.session_action_providers import BudgetExceeded

DockerRunner = Callable[[Sequence[str], float], tuple[int, str, str]]

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Per-call upstream timeout for the model front and the /letta/ metering
# route. Letta Code 0.34.98 calls the model through the OpenAI SDK with
# its default 600 s request timeout (OpenAI.DEFAULT_TIMEOUT = 600000 ms;
# no timeoutMs is passed for dream calls), so the harness must not cut a
# call earlier than the product itself would: a dream turn that the
# product would still wait for is never broken by the benchmark.
LETTA_PROXY_REQUEST_TIMEOUT_S = 600.0
LETTA_CONTAINER_ENV = {
    # Letta Code's own telemetry switch; the run must not phone home.
    "LETTA_CODE_TELEM": "0",
    "DO_NOT_TRACK": "1",
}

_USAGE_KEYS = (
    "llm_calls",
    "llm_prompt_tokens",
    "llm_completion_tokens",
    "llm_cached_tokens",
    "llm_cost_usd",
    "rejected_calls",
    "budget_rejected_calls",
)


def _subprocess_docker_runner(argv: Sequence[str], timeout_s: float) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return 124, str(exc.stdout or ""), f"timeout after {timeout_s}s"
    except OSError as exc:
        return 127, "", str(exc)
    return completed.returncode, completed.stdout, completed.stderr


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _usage_int(usage: Mapping[str, Any], *names: str) -> int:
    for name in names:
        value = usage.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def usage_cost(usage: Mapping[str, Any], rates: Mapping[str, float]) -> dict[str, Any]:
    """Tokens and cost of one answer, by the metering proxy's own rules."""

    details = usage.get("prompt_tokens_details")
    cached = _usage_int(details, "cached_tokens") if isinstance(details, Mapping) else 0
    if not cached:
        cached = _usage_int(usage, "cached_tokens")
    prompt = _usage_int(usage, "prompt_tokens", "input_tokens")
    completion = _usage_int(usage, "completion_tokens", "output_tokens")
    cached_for_cost = min(cached, prompt)
    cost = (
        (prompt - cached_for_cost) * float(rates["input"])
        + cached_for_cost * float(rates["cached_input"])
        + completion * float(rates["output"])
    ) / 1_000_000
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "cost_usd": cost,
    }


def completion_to_sse(body: Mapping[str, Any]) -> bytes:
    """Re-emit a non-streamed chat completion as OpenAI SSE chunks."""

    base = {
        "id": body.get("id") or "chatcmpl-memroi-letta",
        "object": "chat.completion.chunk",
        "created": body.get("created") or int(time.time()),
        "model": body.get("model") or "",
    }
    choices = body.get("choices") if isinstance(body.get("choices"), list) else []
    choice = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
    delta: dict[str, Any] = {"role": "assistant"}
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            delta[key] = value
    content = message.get("content")
    if isinstance(content, str) and content:
        delta["content"] = content
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        rendered = []
        for index, call in enumerate(tool_calls):
            if not isinstance(call, Mapping):
                continue
            function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
            rendered.append(
                {
                    "index": index,
                    "id": call.get("id") or f"call_{index}",
                    "type": call.get("type") or "function",
                    "function": {
                        "name": function.get("name") or "",
                        "arguments": function.get("arguments") or "",
                    },
                }
            )
        if rendered:
            delta["tool_calls"] = rendered
    chunks = [
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": choice.get("finish_reason") or "stop",
                }
            ],
        },
    ]
    usage = body.get("usage")
    if isinstance(usage, Mapping):
        chunks.append({**base, "choices": [], "usage": dict(usage)})
    out = b"".join(
        b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"
        for chunk in chunks
    )
    return out + b"data: [DONE]\n\n"


class _Family:
    def __init__(self, slug: str, key: str, guard: Any | None) -> None:
        self.slug = slug
        self.key = key
        self.guard = guard
        self.cap_hit = False
        self.usage: dict[str, Any] = {name: 0 for name in _USAGE_KEYS}
        self.usage["llm_cost_usd"] = 0.0


class LettaModelFront:
    """Host-side OpenAI-compatible front for Letta Code containers."""

    def __init__(
        self,
        *,
        model: str,
        upstream_base_url: str,
        upstream_key: str,
        rates: Mapping[str, float],
        reasoning_effort: str | None,
        request_timeout_s: float = LETTA_PROXY_REQUEST_TIMEOUT_S,
        bind_host: str = "0.0.0.0",
    ) -> None:
        self.model = model
        self._upstream = upstream_base_url.rstrip("/")
        self._upstream_key = upstream_key
        self._rates = dict(rates)
        self.reasoning_effort = reasoning_effort
        self._timeout = float(request_timeout_s)
        self._bind_host = bind_host
        self._families: dict[str, _Family] = {}
        self._by_key: dict[str, _Family] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    # -- families ------------------------------------------------------------

    def register_family(self, slug: str, *, guard: Any | None = None) -> str:
        with self._lock:
            existing = self._families.get(slug)
            if existing is not None:
                if guard is not None:
                    existing.guard = guard
                return existing.key
            key = "lt-" + secrets.token_urlsafe(24)
            family = _Family(slug, key, guard)
            self._families[slug] = family
            self._by_key[key] = family
            return key

    def family_usage(self, slug: str) -> dict[str, Any]:
        with self._lock:
            family = self._families.get(slug)
            return dict(family.usage) if family else {name: 0 for name in _USAGE_KEYS}

    def family_cap_hit(self, slug: str) -> bool:
        with self._lock:
            family = self._families.get(slug)
            return bool(family and family.cap_hit)

    def totals(self) -> dict[str, Any]:
        with self._lock:
            total: dict[str, Any] = {name: 0 for name in _USAGE_KEYS}
            total["llm_cost_usd"] = 0.0
            for family in self._families.values():
                for name in _USAGE_KEYS:
                    total[name] += family.usage[name]
            return total

    # -- urls ----------------------------------------------------------------

    def container_base_url(self, slug: str) -> str:
        assert self.port is not None
        return f"http://host.docker.internal:{self.port}/f/{slug}/v1"

    def host_base_url(self, slug: str) -> str:
        assert self.port is not None
        return f"http://127.0.0.1:{self.port}/f/{slug}/v1"

    # -- server --------------------------------------------------------------

    def start(self) -> None:
        if self._server is not None:
            return
        front = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:  # quiet
                return

            def do_GET(self) -> None:
                front._handle(self, "GET")

            def do_POST(self) -> None:
                front._handle(self, "POST")

        self._server = ThreadingHTTPServer((self._bind_host, 0), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._server = None
        self._thread = None

    # -- request handling ----------------------------------------------------

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, status: int, body: bytes, ctype: str) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", ctype)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _error(self, handler: BaseHTTPRequestHandler, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "memroi_letta_front"}})
        self._send(handler, status, body.encode("utf-8"), "application/json")

    def _handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        path = (handler.path or "").split("?", 1)[0].rstrip("/")
        parts = path.split("/")
        # /f/<slug>/v1/<endpoint...>
        if len(parts) < 5 or parts[1] != "f" or parts[3] != "v1":
            self._error(handler, 404, "not found")
            return
        slug = parts[2]
        endpoint = "/".join(parts[4:])
        auth = handler.headers.get("Authorization") or ""
        presented = auth[len("Bearer ") :] if auth.startswith("Bearer ") else ""
        with self._lock:
            family = self._by_key.get(presented)
        if family is None or family.slug != slug:
            self._error(handler, 401, "invalid api key")
            return
        if method == "GET" and endpoint == "models":
            body = {"object": "list", "data": [{"id": self.model, "object": "model"}]}
            self._send(handler, 200, json.dumps(body).encode("utf-8"), "application/json")
            return
        if method != "POST" or endpoint != "chat/completions":
            self._error(handler, 404, "not found")
            return
        length = int(handler.headers.get("Content-Length") or 0)
        raw = handler.rfile.read(length) if length > 0 else b""
        try:
            request = json.loads(raw) if raw else {}
        except (ValueError, UnicodeDecodeError):
            request = None
        if not isinstance(request, dict):
            self._error(handler, 400, "request body must be a JSON object")
            return
        wants_stream = bool(request.pop("stream", False))
        request.pop("stream_options", None)
        if self.reasoning_effort and "reasoning_effort" not in request:
            request["reasoning_effort"] = self.reasoning_effort
        if family.guard is not None:
            try:
                family.guard.reserve()
            except BudgetExceeded as exc:
                with self._lock:
                    family.cap_hit = True
                    family.usage["budget_rejected_calls"] += 1
                self._error(handler, 429, f"memroi budget exhausted: {exc}")
                return
        status, body = self._relay(request)
        if status != 200:
            with self._lock:
                family.usage["rejected_calls"] += 1
            self._send(handler, status, body, "application/json")
            return
        try:
            parsed = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            parsed = None
        if not isinstance(parsed, dict):
            with self._lock:
                family.usage["rejected_calls"] += 1
            self._error(handler, 502, "upstream answer is not a JSON object")
            return
        usage = parsed.get("usage") if isinstance(parsed.get("usage"), Mapping) else {}
        counted = usage_cost(usage, self._rates)
        with self._lock:
            family.usage["llm_calls"] += 1
            family.usage["llm_prompt_tokens"] += counted["prompt_tokens"]
            family.usage["llm_completion_tokens"] += counted["completion_tokens"]
            family.usage["llm_cached_tokens"] += counted["cached_tokens"]
            family.usage["llm_cost_usd"] += counted["cost_usd"]
        if family.guard is not None:
            family.guard.record_cost(counted["cost_usd"])
        if wants_stream:
            self._send(handler, 200, completion_to_sse(parsed), "text/event-stream")
        else:
            self._send(handler, 200, body, "application/json")

    def _relay(self, request: Mapping[str, Any]) -> tuple[int, bytes]:
        data = json.dumps(request).encode("utf-8")
        req = urllib.request.Request(
            f"{self._upstream}/chat/completions",
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._upstream_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as response:
                return int(response.status), response.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read() or b"{}"
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            body = json.dumps({"error": {"message": f"upstream unreachable: {exc}"}})
            return 502, body.encode("utf-8")


class LettaServer:
    """Run-wide Letta runtime: metering route, model front, docker runs."""

    def __init__(
        self,
        resolved: ResolvedLettaConfig,
        *,
        workdir: str | Path,
        run_token: str,
        reasoning_effort: str | None = None,
        rates: Mapping[str, float] | None = None,
        docker_runner: DockerRunner | None = None,
        limiter: Any | None = None,
        gateway: GatewayProxy | None = None,
        uid_gid: tuple[int, int] | None = None,
    ) -> None:
        self.config = resolved
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = str(run_token)
        self.reasoning_effort = reasoning_effort
        self._rates = dict(rates) if rates else dict(_DEFAULT_RATES)
        self._docker_runner = docker_runner or _subprocess_docker_runner
        self._limiter = limiter
        self._gateway = gateway
        self._uid_gid = uid_gid or (os.getuid(), os.getgid())
        self.proxy: MeteringProxy | None = None
        self.front: LettaModelFront | None = None
        self.proxy_baseline0: dict[str, Any] = {}
        self._connected: set[str] = set()
        self._lock = threading.Lock()
        self._started = False
        self.closed = False
        self.image_digest = resolved.image_digest
        self.letta_version: str | None = None
        self.dream_runs_ms: list[float] = []

    # -- lifecycle -----------------------------------------------------------

    def _docker(self, argv: Sequence[str], timeout_s: float) -> tuple[int, str, str]:
        return self._docker_runner(list(argv), float(timeout_s))

    def start(self) -> None:
        if self._started:
            return
        cfg = self.config
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            upstream_embedding_base_url="",
            llm_api_key=llm_key,
            embedding_api_key=llm_key,
            rates=self._rates,
            ledger_path=self.workdir / f"letta-proxy-ledger-{self.run_token}.jsonl",
            limiter=self._limiter,
            request_timeout_s=LETTA_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # Reasoning effort is set at the proxy level like every
            # other memory route: the route replaces the product's
            # value with the run's memory_reasoning_effort (in the
            # upstream's style) and records the original in the ledger,
            # so an explicit effort from Letta/dream cannot leak through.
            reasoning_effort=self.reasoning_effort,
            reasoning_style=reasoning_style(cfg.llm_base_url),
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        if embedded:
            assert self._gateway is not None
            self._gateway.register_route("letta", self.proxy)
        else:
            self.proxy.start()
        self.front = LettaModelFront(
            model=cfg.llm_model,
            upstream_base_url=self.proxy.host_base_url,
            upstream_key=self.proxy.client_api_key,
            rates=self._rates,
            reasoning_effort=self.reasoning_effort,
        )
        self.front.start()
        try:
            self._preflight()
        except BaseException:
            self.close()
            raise
        self._started = True

    def _preflight(self) -> None:
        timeout = self.config.limits.startup_timeout_s
        code, out, err = self._docker(
            ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", self.config.image_ref],
            timeout,
        )
        if code != 0:
            raise SessionActionError(
                f"letta: pinned image {self.config.image_ref} is not available locally "
                f"(docker pull it first): {(err or out).strip()[-300:]}"
            )
        code, out, err = self._docker(
            [
                "docker",
                "run",
                "--rm",
                *self._env_args(),
                self.config.image_ref,
                "letta",
                "--version",
            ],
            timeout,
        )
        if code != 0:
            raise SessionActionError(f"letta: version check failed: {(err or out).strip()[-300:]}")
        text = (out or "").strip()
        self.letta_version = text.splitlines()[-1].strip() if text else None
        if not self.letta_version or self.config.version not in self.letta_version:
            raise SessionActionError(
                f"letta: image reports {self.letta_version!r}, pinned {self.config.version}"
            )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.front is not None:
            self.front.stop()
        if self.proxy is not None and not self.proxy.embedded:
            self.proxy.stop()
        self._started = False

    # -- docker argv ---------------------------------------------------------

    @staticmethod
    def _env_args() -> list[str]:
        args: list[str] = []
        for key, value in LETTA_CONTAINER_ENV.items():
            args += ["-e", f"{key}={value}"]
        return args

    def _run_argv(
        self,
        letta_argv: Sequence[str],
        *,
        state_dir: Path,
        corpus_dir: Path | None,
        env: Mapping[str, str],
        name: str,
    ) -> list[str]:
        uid, gid = self._uid_gid
        argv = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--add-host=host.docker.internal:host-gateway",
            "-v",
            f"{Path(state_dir).resolve()}:{LETTA_STATE_MOUNT}",
        ]
        if corpus_dir is not None:
            argv += ["-v", f"{Path(corpus_dir).resolve()}:{LETTA_CORPUS_MOUNT}:ro"]
        argv += self._env_args()
        for key, value in env.items():
            argv += ["-e", f"{key}={value}"]
        # The image entrypoint needs root (cron); give the state back to
        # the host user afterwards so the harness can read MemFS.
        script = f'"$@"; rc=$?; chown -R {int(uid)}:{int(gid)} {LETTA_STATE_MOUNT}; exit $rc'
        argv += [self.config.image_ref, "sh", "-c", script, "letta-run", *letta_argv]
        return argv

    def _container_name(self, slug: str, suffix: str) -> str:
        return f"{slug}-{suffix}"[:120]

    # -- families ------------------------------------------------------------

    def connect_family(self, slug: str, *, state_dir: Path, guard: Any | None = None) -> None:
        """``letta connect openai-compatible`` for the family's state (once)."""

        if not self._started or self.front is None:
            raise SessionActionError("letta: server is not started")
        key = self.front.register_family(slug, guard=guard)
        with self._lock:
            if slug in self._connected:
                return
        argv = self._run_argv(
            [
                "letta",
                "connect",
                "openai-compatible",
                "--base-url",
                self.front.container_base_url(slug),
                "--api-key",
                key,
                "--backend",
                "local",
            ],
            state_dir=state_dir,
            corpus_dir=None,
            env={},
            name=self._container_name(slug, "connect"),
        )
        code, out, err = self._docker(argv, self.config.limits.startup_timeout_s)
        if code != 0:
            raise SessionActionError(
                f"letta connect failed (exit {code}): {(err or out).strip()[-300:]}"
            )
        with self._lock:
            self._connected.add(slug)

    def run_letta(
        self,
        slug: str,
        letta_argv: Sequence[str],
        *,
        state_dir: Path,
        corpus_dir: Path | None,
        env: Mapping[str, str],
        timeout_s: float,
        name_suffix: str,
    ) -> dict[str, Any]:
        argv = self._run_argv(
            letta_argv,
            state_dir=state_dir,
            corpus_dir=corpus_dir,
            env=env,
            name=self._container_name(slug, name_suffix),
        )
        started = time.monotonic()
        code, out, err = self._docker(argv, timeout_s)
        self.dream_runs_ms.append((time.monotonic() - started) * 1000.0)
        if code == 124:
            # A timed-out ``docker run`` client leaves the container alive.
            self._docker(["docker", "rm", "-f", self._container_name(slug, name_suffix)], 60)
        return {"exit_code": code, "stdout": out, "stderr": err}

    def family_usage(self, slug: str) -> dict[str, Any]:
        assert self.front is not None
        return self.front.family_usage(slug)

    def family_cap_hit(self, slug: str) -> bool:
        return bool(self.front and self.front.family_cap_hit(slug))

    # -- accounting ----------------------------------------------------------

    def reconcile(self) -> dict[str, Any]:
        """Front totals vs the route ledger since the server started."""

        if self.front is None or self.proxy is None:
            return {"complete": False, "reason": "not started"}
        front = self.front.totals()
        snap = self.proxy.snapshot()
        base = self.proxy_baseline0
        proxy_calls = int(snap.get("llm_calls", 0)) - int(base.get("llm_calls", 0))
        proxy_prompt = int(snap.get("llm_prompt_tokens", 0)) - int(
            base.get("llm_prompt_tokens", 0)
        )
        proxy_completion = int(snap.get("llm_completion_tokens", 0)) - int(
            base.get("llm_completion_tokens", 0)
        )
        proxy_cost = float(snap.get("llm_cost_usd", 0.0)) - float(base.get("llm_cost_usd", 0.0))
        complete = (
            proxy_calls == int(front["llm_calls"])
            and proxy_prompt == int(front["llm_prompt_tokens"])
            and proxy_completion == int(front["llm_completion_tokens"])
            and abs(proxy_cost - float(front["llm_cost_usd"])) < 1e-9
        )
        return {
            "complete": complete,
            "front": front,
            "proxy": {
                "llm_calls": proxy_calls,
                "llm_prompt_tokens": proxy_prompt,
                "llm_completion_tokens": proxy_completion,
                "llm_cost_usd": proxy_cost,
                "rejected_stream_calls": int(snap.get("rejected_stream_calls", 0))
                - int(base.get("rejected_stream_calls", 0)),
            },
        }
