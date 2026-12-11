"""Offline tests for the cognee gateway route (plan phase 1).

The cognee route is an embedded ``MeteringProxy`` behind the one
``GatewayProxy`` listener, exactly like the hindsight route. Phase-0
G2 measured that the pinned Cognee server's ``openai_compatible``
embedding engine sends ``encoding_format="float"`` itself, so this
route must NOT normalize: bodies pass byte-for-byte (except
Authorization) and no ``encoding_format_rewritten`` ledger flag is
ever set. The runner route keeps the same default.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from harness.cognee_server import COGNEE_PROXY_REQUEST_TIMEOUT_S
from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_providers import ProviderQuotaLimiter

REAL_LLM_KEY = "real-llm-key-for-test-only"
REAL_EMB_KEY = "real-embedding-key-for-test-only"
DUMMY_KEY = "dummy-client-key"


class FakeUpstreamCG(BaseHTTPRequestHandler):
    seen_auth: list[str] = []
    seen_paths: list[str] = []
    seen_bodies: list[dict] = []
    hang_s: float = 0.0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        type(self).seen_auth.append(self.headers.get("Authorization") or "")
        type(self).seen_paths.append(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {}
        type(self).seen_bodies.append(body)
        if type(self).hang_s > 0:
            time.sleep(type(self).hang_s)
        if self.path.endswith("/chat/completions"):
            payload = {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            }
            status = 200
        elif body.get("encoding_format") == "base64":
            # Mirrors the real 8766 validation (Literal['float'] only).
            payload = {"detail": "encoding_format must be float"}
            status = 422
        else:
            payload = {
                "object": "list",
                "model": "nemotron-3-embed-1b-bf16",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [0.1] * 2048}
                ],
            }
            status = 200
        out = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture()
def upstream():
    FakeUpstreamCG.seen_auth = []
    FakeUpstreamCG.seen_paths = []
    FakeUpstreamCG.seen_bodies = []
    FakeUpstreamCG.hang_s = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstreamCG)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    FakeUpstreamCG.hang_s = 0.0
    server.shutdown()
    server.server_close()


def _upstream_base(server) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}/v1"


def _embedded(tmp_path: Path, server, name: str, **kwargs) -> MeteringProxy:
    return MeteringProxy(
        upstream_llm_base_url=_upstream_base(server),
        upstream_embedding_base_url=_upstream_base(server),
        llm_api_key=REAL_LLM_KEY,
        embedding_api_key=REAL_EMB_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / f"{name}-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        embedded=True,
        **kwargs,
    )


def _post_gateway(gateway, route, path, payload, key=DUMMY_KEY, timeout=10):
    url = f"{gateway.host_route_url(route)}{path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _rows(proxy: MeteringProxy) -> list[dict]:
    path = Path(proxy.ledger_path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _gateway(tmp_path, server, **cognee_kwargs):
    runner = _embedded(tmp_path, server, "runner", accept_upstream_key_as_client=True)
    cognee = _embedded(tmp_path, server, "cognee", **cognee_kwargs)
    gateway = GatewayProxy({"runner": runner, "cognee": cognee})
    gateway.start()
    try:
        yield gateway, runner, cognee
    finally:
        gateway.stop()


@pytest.fixture()
def gw(upstream, tmp_path):
    yield from _gateway(tmp_path, upstream)


def test_gateway_cognee_route_strips_prefix_and_ledger_attribution(gw, upstream):
    gateway, runner, cognee = gw
    status, _ = _post_gateway(
        gateway,
        "cognee",
        "/chat/completions",
        {"model": "muse-ember-1.1", "messages": []},
    )
    assert status == 200
    status, _ = _post_gateway(
        gateway,
        "cognee",
        "/embeddings",
        {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["x"],
            "encoding_format": "float",
        },
    )
    assert status == 200
    status, _ = _post_gateway(
        gateway,
        "runner",
        "/chat/completions",
        {"model": "muse-ember-1.1", "messages": []},
    )
    assert status == 200
    # Prefix stripped before upstream; both legs reached the fake upstream.
    assert FakeUpstreamCG.seen_paths == [
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/chat/completions",
    ]
    cognee_rows = _rows(cognee)
    assert [row["route"] for row in cognee_rows] == ["cognee", "cognee"]
    runner_rows = _rows(runner)
    assert [row["route"] for row in runner_rows] == ["runner"]
    # Snapshot isolation between routes.
    assert cognee.snapshot()["llm_calls"] == 1
    assert runner.snapshot()["llm_calls"] == 1
    assert cognee.snapshot()["embedding_calls"] == 1
    assert runner.snapshot()["embedding_calls"] == 0


def test_cognee_embedding_dims_recorded_2048_and_cost_zero(gw):
    gateway, _runner, cognee = gw
    status, payload = _post_gateway(
        gateway,
        "cognee",
        "/embeddings",
        {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["hello world"],
            "encoding_format": "float",
        },
    )
    assert status == 200
    assert len(payload["data"][0]["embedding"]) == 2048
    rows = _rows(cognee)
    assert len(rows) == 1
    assert rows[0]["kind"] == "embedding"
    assert rows[0]["embedding_dims"] == 2048
    assert rows[0]["cost_usd"] == 0.0
    # Nemotron returns no usage: tokens are the deterministic estimate.
    assert rows[0]["tokens_source"] == "estimated"
    assert rows[0]["prompt_tokens"] > 0


def test_cognee_route_does_not_rewrite_encoding_format(gw, upstream):
    """G2: cognee's engine sends float itself; no normalization on this route."""
    gateway, runner, cognee = gw
    status, _ = _post_gateway(
        gateway,
        "cognee",
        "/embeddings",
        {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["x"],
            "encoding_format": "float",
        },
    )
    assert status == 200
    assert FakeUpstreamCG.seen_bodies[-1]["encoding_format"] == "float"
    # A (hypothetical) base64 body is forwarded unchanged and rejected by
    # the strict upstream — the route never rewrites it.
    status, _ = _post_gateway(
        gateway,
        "cognee",
        "/embeddings",
        {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["x"],
            "encoding_format": "base64",
        },
    )
    assert status == 422
    assert FakeUpstreamCG.seen_bodies[-1]["encoding_format"] == "base64"
    for proxy in (cognee, runner):
        assert all(not row.get("encoding_format_rewritten") for row in _rows(proxy))
    # The deliberate opt-in still works when a route asks for it (hindsight
    # precedent) — proving the flag is route-scoped, not global.
    status, _ = _post_gateway(
        gateway,
        "runner",
        "/embeddings",
        {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["x"],
            "encoding_format": "base64",
        },
    )
    assert status == 422


def test_gateway_bucket_global_across_runner_and_cognee(upstream, tmp_path):
    limiter = ProviderQuotaLimiter(rpm=60)
    for _ in range(60):
        limiter.acquire(1)
    runner = _embedded(
        tmp_path,
        upstream,
        "runner",
        limiter=limiter,
        accept_upstream_key_as_client=True,
    )
    cognee = _embedded(tmp_path, upstream, "cognee", limiter=limiter)
    gateway = GatewayProxy({"runner": runner, "cognee": cognee})
    gateway.start()
    try:
        results: list[tuple[int, str]] = []
        lock = threading.Lock()

        def client(route: str) -> None:
            for _ in range(2):
                status, _body = _post_gateway(
                    gateway,
                    route,
                    "/chat/completions",
                    {
                        "model": "muse-ember-1.1",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                with lock:
                    results.append((status, route))

        start = time.monotonic()
        threads = [
            threading.Thread(target=client, args=("runner",)),
            threading.Thread(target=client, args=("cognee",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        elapsed = time.monotonic() - start
        assert not any(thread.is_alive() for thread in threads)
        assert sorted(results) == [
            (200, "cognee"),
            (200, "cognee"),
            (200, "runner"),
            (200, "runner"),
        ]
        assert elapsed >= 2.8
        assert runner.snapshot()["llm_calls"] == 2
        assert cognee.snapshot()["llm_calls"] == 2
    finally:
        gateway.stop()


def test_cognee_stream_true_rejected_without_upstream_call(gw, upstream):
    gateway, _runner, cognee = gw
    before = len(FakeUpstreamCG.seen_paths)
    status, _ = _post_gateway(
        gateway,
        "cognee",
        "/chat/completions",
        {"model": "muse-ember-1.1", "messages": [], "stream": True},
    )
    assert status == 400
    assert len(FakeUpstreamCG.seen_paths) == before
    rows = _rows(cognee)
    assert rows[-1].get("rejected_stream") is True
    assert cognee.snapshot()["llm_calls"] == 0


def test_wrong_dummy_key_rejected(gw, upstream):
    gateway, _runner, _cognee = gw
    before = len(FakeUpstreamCG.seen_paths)
    status, _ = _post_gateway(
        gateway,
        "cognee",
        "/chat/completions",
        {"model": "muse-ember-1.1", "messages": []},
        key="not-the-dummy",
    )
    assert status == 401
    assert len(FakeUpstreamCG.seen_paths) == before


def test_hanging_upstream_times_out(upstream, tmp_path):
    proxy = _embedded(tmp_path, upstream, "cognee", request_timeout_s=0.5)
    gateway = GatewayProxy({"cognee": proxy})
    gateway.start()
    FakeUpstreamCG.hang_s = 5.0
    try:
        started = time.monotonic()
        status, _ = _post_gateway(
            gateway,
            "cognee",
            "/chat/completions",
            {"model": "muse-ember-1.1", "messages": []},
            timeout=10,
        )
        waited = time.monotonic() - started
        assert status == 502
        assert waited < 4.0
    finally:
        FakeUpstreamCG.hang_s = 0.0
        gateway.stop()
    # The proxy is never stricter than Cognee itself: the pinned server
    # sets no per-call timeout, so litellm's default 6000s applies.
    assert COGNEE_PROXY_REQUEST_TIMEOUT_S == 6000.0
