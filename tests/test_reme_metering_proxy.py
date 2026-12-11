"""Offline tests for the metering proxy (plan §8).

A fake upstream records the Authorization header it sees; the proxy
must inject the real upstream key (never the client dummy), meter
usage into the ledger + snapshot at provider rates, keep bodies and
keys out of the ledger, reject streaming, and estimate embedding
tokens when the upstream returns no usage (the real Nemotron
endpoint behavior found in phase-0 G1).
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

ROOT = Path(__file__).resolve().parents[1]

from harness.metering_proxy import GatewayProxy, MeteringProxy  # noqa: E402
from harness.session_action_providers import ProviderQuotaLimiter  # noqa: E402

REAL_LLM_KEY = "real-llm-key-for-test-only"
REAL_EMB_KEY = "real-embedding-key-for-test-only"
DUMMY_KEY = "dummy-client-key"


class FakeUpstream(BaseHTTPRequestHandler):
    seen_auth: list[str] = []
    seen_paths: list[str] = []
    embedding_usage: dict | None = None
    hang_s: float = 0.0
    finish_reason: str = "stop"
    status: int = 200

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        type(self).seen_auth.append(self.headers.get("Authorization") or "")
        type(self).seen_paths.append(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if type(self).hang_s > 0:
            time.sleep(type(self).hang_s)
        if self.path.endswith("/chat/completions"):
            payload = {
                "choices": [
                    {
                        "message": {"content": "ok"},
                        "finish_reason": type(self).finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            }
        else:
            payload = {
                "object": "list",
                "model": "nemotron-3-embed-1b-bf16",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                    {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
                ],
            }
            if type(self).embedding_usage is not None:
                payload["usage"] = type(self).embedding_usage
        body = json.dumps(payload).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def upstream():
    FakeUpstream.seen_auth = []
    FakeUpstream.seen_paths = []
    FakeUpstream.embedding_usage = None
    FakeUpstream.hang_s = 0.0
    FakeUpstream.finish_reason = "stop"
    FakeUpstream.status = 200
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    FakeUpstream.hang_s = 0.0
    FakeUpstream.finish_reason = "stop"
    FakeUpstream.status = 200
    server.shutdown()
    server.server_close()


@pytest.fixture()
def proxy(tmp_path: Path, upstream):
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    meter = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_LLM_KEY,
        embedding_api_key=REAL_EMB_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / "ledger.jsonl",
        client_api_key=DUMMY_KEY,
    )
    meter.start()
    yield meter
    meter.stop()


def _post(proxy: MeteringProxy, path: str, payload: dict, key: str = DUMMY_KEY):
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _ledger_rows(proxy: MeteringProxy) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(proxy.ledger_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_llm_call_is_metered_at_provider_rates(proxy):
    status, body = _post(
        proxy,
        "/v1/chat/completions",
        {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert status == 200
    assert body["choices"][0]["message"]["content"] == "ok"
    # Upstream saw the real key, never the dummy.
    assert FakeUpstream.seen_auth == [f"Bearer {REAL_LLM_KEY}"]
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 1
    assert snap["llm_prompt_tokens"] == 1000
    assert snap["llm_completion_tokens"] == 100
    assert snap["llm_cached_tokens"] == 400
    # (1000-400)*0.07 + 400*0.002 + 100*0.35 = 77.8 per 1M
    assert snap["llm_cost_usd"] == pytest.approx(77.8 / 1_000_000)
    rows = _ledger_rows(proxy)
    assert len(rows) == 1
    assert rows[0]["kind"] == "llm"
    assert rows[0]["upstream_status"] == 200
    ledger_text = Path(proxy.ledger_path).read_text(encoding="utf-8")
    assert REAL_LLM_KEY not in ledger_text
    assert DUMMY_KEY not in ledger_text
    assert '"hi"' not in ledger_text


def test_length_cut_and_upstream_failure_are_counted(proxy):
    payload = {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]}
    status, _ = _post(proxy, "/v1/chat/completions", payload)
    assert status == 200
    snap = proxy.snapshot()
    assert snap["llm_length_truncated"] == 0
    assert snap["llm_upstream_failures"] == 0

    FakeUpstream.finish_reason = "length"
    status, _ = _post(proxy, "/v1/chat/completions", payload)
    assert status == 200
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 2
    assert snap["llm_length_truncated"] == 1
    assert _ledger_rows(proxy)[-1]["finish_reason"] == "length"

    FakeUpstream.status = 500
    status, _ = _post(proxy, "/v1/chat/completions", payload)
    assert status == 500
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 2
    assert snap["llm_upstream_failures"] == 1

    # Client-side rejections are not upstream failures.
    _post(proxy, "/v1/chat/completions", payload, key="wrong-key")
    _post(proxy, "/v1/chat/completions", {**payload, "stream": True})
    assert proxy.snapshot()["llm_upstream_failures"] == 1


def test_embedding_call_costs_zero_and_tokens_estimated_without_usage(proxy):
    status, _body = _post(
        proxy,
        "/v1/embeddings",
        {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["hello metering world", "second input here"],
        },
    )
    assert status == 200
    assert FakeUpstream.seen_auth == [f"Bearer {REAL_EMB_KEY}"]
    snap = proxy.snapshot()
    assert snap["embedding_calls"] == 1
    assert snap["embedding_tokens"] == 6  # 3 + 3 words, estimated
    assert snap["embedding_cost_usd"] == 0.0
    assert snap["embedding_estimated_token_calls"] == 1
    rows = _ledger_rows(proxy)
    assert rows[0]["tokens_source"] == "estimated"
    assert rows[0]["embedding_dims"] == 2


def test_embedding_tokens_from_usage_when_present(proxy, upstream):
    FakeUpstream.embedding_usage = {"prompt_tokens": 42, "total_tokens": 42}
    status, _body = _post(
        proxy,
        "/v1/embeddings",
        {"model": "nemotron-3-embed-1b-bf16", "input": ["hello world"]},
    )
    assert status == 200
    snap = proxy.snapshot()
    assert snap["embedding_tokens"] == 42
    assert snap["embedding_estimated_token_calls"] == 0
    assert _ledger_rows(proxy)[0]["tokens_source"] == "usage"


def test_wrong_dummy_key_rejected_without_upstream_call(proxy):
    status, _body = _post(
        proxy, "/v1/chat/completions", {"model": "muse-ember-1.1"}, key="nope"
    )
    assert status == 401
    assert FakeUpstream.seen_auth == []
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    assert snap["rejected_auth_calls"] == 1


def test_stream_true_rejected_without_upstream_call(proxy):
    status, _body = _post(
        proxy,
        "/v1/chat/completions",
        {"model": "muse-ember-1.1", "stream": True},
    )
    assert status == 400
    assert FakeUpstream.seen_auth == []
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    assert snap["rejected_stream_calls"] == 1


# -- shared run-wide token bucket (network egress balancer) ----------------


def _make_proxy(tmp_path: Path, upstream, name: str, **kwargs) -> MeteringProxy:
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    meter = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_LLM_KEY,
        embedding_api_key=REAL_EMB_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / f"{name}-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        **kwargs,
    )
    meter.start()
    return meter


def _drain(limiter: ProviderQuotaLimiter, tokens: int) -> None:
    for _ in range(tokens):
        limiter.acquire(1)


def test_shared_bucket_aggregate_rate_under_concurrency() -> None:
    # rpm=60: burst 60 tokens, refill 1/s. 63 concurrent acquires must
    # therefore take >= ~3s for the last ones (margins below theory).
    limiter = ProviderQuotaLimiter(rpm=60)
    completions: list[float] = []
    lock = threading.Lock()
    start = time.monotonic()

    def worker() -> None:
        for _ in range(3):
            limiter.acquire(1)
            with lock:
                completions.append(time.monotonic() - start)

    threads = [threading.Thread(target=worker) for _ in range(21)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert len(completions) == 63
    ordered = sorted(completions)
    assert ordered[60] >= 0.8  # 61st token needs ~1s of refill
    assert ordered[62] >= 2.4  # 63rd token needs ~3s of refill
    assert ordered[-1] < 20


def test_two_proxies_one_bucket_and_embedding_bypass(tmp_path, upstream):
    limiter = ProviderQuotaLimiter(rpm=60)  # burst 60, refill 1/s
    _drain(limiter, 60)
    first = _make_proxy(tmp_path, upstream, "first", limiter=limiter)
    second = _make_proxy(tmp_path, upstream, "second", limiter=limiter)
    try:
        assert first.limiter is limiter and second.limiter is limiter
        # Embedding traffic is never bucket-limited (bucket is empty).
        emb_start = time.monotonic()
        for meter in (first, second):
            status, _body = _post(
                meter, "/v1/embeddings", {"model": "e", "input": ["hello world"]}
            )
            assert status == 200
        assert time.monotonic() - emb_start < 2.0

        # 4 LLM attempts across both proxies (the second request per
        # client thread stands in for a service retry — a new HTTP
        # request that must re-acquire). Bucket refills 1/s from ~0,
        # so the 4th completion lands at ~4s (assert with margin).
        results: list[tuple[int, str]] = []
        results_lock = threading.Lock()

        def client(meter: MeteringProxy, label: str) -> None:
            for _ in range(2):
                status, _body = _post(
                    meter,
                    "/v1/chat/completions",
                    {
                        "model": "muse-ember-1.1",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                with results_lock:
                    results.append((status, label))

        start = time.monotonic()
        threads = [
            threading.Thread(target=client, args=(first, "first")),
            threading.Thread(target=client, args=(second, "second")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        elapsed = time.monotonic() - start
        assert not any(thread.is_alive() for thread in threads)
        assert sorted(results) == [
            (200, "first"),
            (200, "first"),
            (200, "second"),
            (200, "second"),
        ]
        assert elapsed >= 2.8
        assert elapsed < 20
        assert first.snapshot()["llm_calls"] == 2
        assert second.snapshot()["llm_calls"] == 2
        assert first.snapshot()["embedding_calls"] == 1
        assert second.snapshot()["embedding_calls"] == 1
    finally:
        first.stop()
        second.stop()


def test_proxy_and_direct_client_acquires_share_one_bucket(
    tmp_path, upstream, monkeypatch
):
    monkeypatch.setenv("MODEL_API_KEY", REAL_LLM_KEY)
    # The runner provider-client path acquires from its quota limiter
    # object directly (session_action_providers); the proxy path
    # acquires from the same object. Combined tempo must be capped.
    from harness.session_action_providers import OpenAICompatibleChatProvider

    limiter = ProviderQuotaLimiter(rpm=60)
    _drain(limiter, 60)
    meter = _make_proxy(tmp_path, upstream, "shared", limiter=limiter)
    try:
        provider = OpenAICompatibleChatProvider(
            base_url="http://127.0.0.1:9/v1",
            model="muse-ember-1.1",
            api_key_env="MODEL_API_KEY",
            guard=None,  # type: ignore[arg-type]  # construction only
            quota_limiter=limiter,
        )
        assert provider.quota_limiter is limiter

        outcomes: list[str] = []
        lock = threading.Lock()

        def direct() -> None:
            limiter.acquire(1)
            with lock:
                outcomes.append("direct")

        def via_proxy() -> None:
            status, _body = _post(
                meter,
                "/v1/chat/completions",
                {
                    "model": "muse-ember-1.1",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            with lock:
                outcomes.append(f"proxy:{status}")

        start = time.monotonic()
        threads = [
            threading.Thread(target=direct),
            threading.Thread(target=direct),
            threading.Thread(target=via_proxy),
            threading.Thread(target=via_proxy),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        elapsed = time.monotonic() - start
        assert not any(thread.is_alive() for thread in threads)
        assert sorted(outcomes) == ["direct", "direct", "proxy:200", "proxy:200"]
        # 4 tokens beyond the drained burst at 1/s refill.
        assert elapsed >= 2.8
        assert meter.snapshot()["llm_calls"] == 2
    finally:
        meter.stop()


def test_runner_style_proxy_accepts_upstream_key_and_disables_embedding(
    tmp_path, upstream
):
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    meter = MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url="",
        llm_api_key=REAL_LLM_KEY,
        embedding_api_key="",
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / "runner-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        accept_upstream_key_as_client=True,
        additional_client_api_keys=["extra-client-key"],
    )
    meter.start()
    try:
        assert meter.host_base_url == f"http://127.0.0.1:{meter.port}/v1"
        # Host clients that send their real provider key (or an extra
        # registered key, e.g. mem0's) authenticate; the upstream sees
        # the substituted real key either way.
        for key in (REAL_LLM_KEY, "extra-client-key", DUMMY_KEY):
            status, _body = _post(
                meter,
                "/v1/chat/completions",
                {
                    "model": "muse-ember-1.1",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                key=key,
            )
            assert status == 200
        assert FakeUpstream.seen_auth == [f"Bearer {REAL_LLM_KEY}"] * 3
        status, _body = _post(
            meter, "/v1/chat/completions", {"model": "m"}, key="wrong-key"
        )
        assert status == 401
        # LLM-only proxy: embeddings are not forwarded anywhere.
        status, _body = _post(
            meter, "/v1/embeddings", {"model": "e", "input": ["hello"]}
        )
        assert status == 404
        assert FakeUpstream.seen_auth == [f"Bearer {REAL_LLM_KEY}"] * 3
    finally:
        meter.stop()


def test_hanging_upstream_times_out_instead_of_hanging(tmp_path, upstream):
    # A hung upstream must surface as a 502 to the client after about
    # request_timeout_s, not block for the upstream's full hang (this
    # bounds the ReMe service-job stall seen in perround1/2, where a
    # request that never answered wrote no ledger row at all).
    FakeUpstream.hang_s = 2.0
    meter = _make_proxy(tmp_path, upstream, "hang", request_timeout_s=0.3)
    try:
        start = time.monotonic()
        status, _body = _post(
            meter,
            "/v1/chat/completions",
            {
                "model": "muse-ember-1.1",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        elapsed = time.monotonic() - start
        assert status == 502
        assert 0.25 <= elapsed < 1.5
        rows = _ledger_rows(meter)
        assert len(rows) == 1
        assert rows[0]["upstream_status"] == 0
        assert meter.snapshot()["llm_calls"] == 0
        assert meter.snapshot()["llm_upstream_failures"] == 1
    finally:
        meter.stop()


def _make_embedded_proxy(
    tmp_path: Path, upstream, name: str, **kwargs
) -> MeteringProxy:
    base = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
    return MeteringProxy(
        upstream_llm_base_url=base,
        upstream_embedding_base_url=base,
        llm_api_key=REAL_LLM_KEY,
        embedding_api_key=REAL_EMB_KEY,
        rates={"input": 0.07, "cached_input": 0.002, "output": 0.35},
        ledger_path=tmp_path / f"{name}-ledger.jsonl",
        client_api_key=DUMMY_KEY,
        embedded=True,
        **kwargs,
    )


def _post_gateway(
    gateway: GatewayProxy, route: str, path: str, payload: dict, key: str = DUMMY_KEY
):
    url = f"{gateway.host_route_url(route)}{path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_gateway_one_listener_two_routes_strips_prefix(tmp_path, upstream):
    runner_proxy = _make_embedded_proxy(
        tmp_path, upstream, "runner", accept_upstream_key_as_client=True
    )
    shard_proxy = _make_embedded_proxy(tmp_path, upstream, "shard0")
    gateway = GatewayProxy({"runner": runner_proxy, "reme-s0": shard_proxy})
    gateway.start()
    try:
        assert runner_proxy.port == gateway.port == shard_proxy.port
        assert runner_proxy.route_name == "runner"
        assert shard_proxy.route_name == "reme-s0"
        payload = {
            "model": "muse-ember-1.1",
            "messages": [{"role": "user", "content": "hi"}],
        }
        status, _ = _post_gateway(
            gateway, "runner", "/chat/completions", payload, key=REAL_LLM_KEY
        )
        assert status == 200
        status, _ = _post_gateway(gateway, "reme-s0", "/chat/completions", payload)
        assert status == 200
        # Prefix stripped: upstream only ever sees the clean provider path.
        assert FakeUpstream.seen_paths == ["/v1/chat/completions"] * 2
        # Unknown prefix: 404, never forwarded.
        status, _ = _post_gateway(gateway, "bogus", "/chat/completions", payload)
        assert status == 404
        assert FakeUpstream.seen_paths == ["/v1/chat/completions"] * 2
    finally:
        gateway.stop()


def test_gateway_bucket_global_across_routes(tmp_path, upstream):
    limiter = ProviderQuotaLimiter(rpm=60)  # burst 60, refill 1/s
    _drain(limiter, 60)
    runner_proxy = _make_embedded_proxy(tmp_path, upstream, "runner", limiter=limiter)
    shard_proxy = _make_embedded_proxy(tmp_path, upstream, "shard1", limiter=limiter)
    gateway = GatewayProxy({"runner": runner_proxy, "reme-s1": shard_proxy})
    gateway.start()
    try:
        results: list[tuple[int, str]] = []
        lock = threading.Lock()

        def client(route: str) -> None:
            for _ in range(2):  # second request stands in for a retry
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
            threading.Thread(target=client, args=("reme-s1",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        elapsed = time.monotonic() - start
        assert not any(thread.is_alive() for thread in threads)
        assert sorted(results) == [
            (200, "reme-s1"),
            (200, "reme-s1"),
            (200, "runner"),
            (200, "runner"),
        ]
        # 4 attempts beyond the drained burst at 1/s aggregate refill.
        assert elapsed >= 2.8
        assert runner_proxy.snapshot()["llm_calls"] == 2
        assert shard_proxy.snapshot()["llm_calls"] == 2
    finally:
        gateway.stop()


def test_gateway_ledger_attribution_and_snapshot_isolation(tmp_path, upstream):
    runner_proxy = _make_embedded_proxy(tmp_path, upstream, "runner")
    shard_proxy = _make_embedded_proxy(tmp_path, upstream, "shard2")
    gateway = GatewayProxy({"runner": runner_proxy, "reme-s2": shard_proxy})
    gateway.start()
    try:
        payload = {
            "model": "muse-ember-1.1",
            "messages": [{"role": "user", "content": "hi"}],
        }
        assert _post_gateway(gateway, "runner", "/chat/completions", payload)[0] == 200
        assert _post_gateway(gateway, "reme-s2", "/chat/completions", payload)[0] == 200
        assert (
            _post_gateway(
                gateway,
                "reme-s2",
                "/embeddings",
                {"model": "e", "input": ["hello world"]},
            )[0]
            == 200
        )
        runner_rows = _ledger_rows(runner_proxy)
        shard_rows = _ledger_rows(shard_proxy)
        assert [r["route"] for r in runner_rows] == ["runner"]
        assert [r["route"] for r in shard_rows] == ["reme-s2", "reme-s2"]
        # Per-route snapshots count only their own traffic (this is
        # what ReMe backend settle reads per shard).
        assert runner_proxy.snapshot()["llm_calls"] == 1
        assert runner_proxy.snapshot()["embedding_calls"] == 0
        assert shard_proxy.snapshot()["llm_calls"] == 1
        assert shard_proxy.snapshot()["embedding_calls"] == 1
    finally:
        gateway.stop()


def test_limiter_none_leaves_behavior_unchanged(proxy):
    # The shared fixture proxy is constructed without a limiter.
    assert proxy.limiter is None
    status, _body = _post(
        proxy,
        "/v1/chat/completions",
        {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert status == 200
    assert proxy.snapshot()["llm_calls"] == 1
