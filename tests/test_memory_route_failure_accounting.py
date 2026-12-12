"""Memory-route 429 retry and arm-wide failure counters (v5 audit).

The v5 runs showed 17 failed ReMe extraction calls (429 from the one
provider quota every arm shares at once) and no way to see the same
failures, or memory replies cut at ``max_tokens``, on the Hindsight,
Cognee and LedgerMind arms. These tests pin both fixes:

- a memory route proxy (``retry_rate_limited=True``) waits and retries
  a 429 instead of handing it to the memory product, counts each
  absorbed 429 as ``llm_rate_limited_retries`` and only a call that
  still fails as ``llm_upstream_failures``; the runner route keeps the
  old pass-through behavior;
- the arm-end route deltas (length cuts, upstream failures, absorbed
  429s) reach the arm's ``memory_extraction`` metrics.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.metering_proxy import MeteringProxy, _retry_after_delay  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

LLM_KEY = "llm-key-for-test-only"
CLIENT_KEY = "client-key-for-test-only"
PAYLOAD = {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]}


class RateLimitedUpstream(BaseHTTPRequestHandler):
    """Answers 429 for the first ``limited`` calls, then 200."""

    limited = 0
    retry_after: str | None = "3"
    calls = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        cls = type(self)
        cls.calls += 1
        if cls.calls <= cls.limited:
            body = b'{"error":{"message":"rate limited"}}'
            self.send_response(429)
            if cls.retry_after is not None:
                self.send_header("Retry-After", cls.retry_after)
        else:
            body = json.dumps(
                {
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def upstream():
    RateLimitedUpstream.limited = 0
    RateLimitedUpstream.retry_after = "3"
    RateLimitedUpstream.calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), RateLimitedUpstream)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


class CountingLimiter:
    def __init__(self) -> None:
        self.acquired = 0

    def acquire(self, estimated_tokens: int) -> None:
        self.acquired += 1


def _make_proxy(tmp_path: Path, upstream, **kwargs) -> tuple[MeteringProxy, list]:
    sleeps: list[float] = []
    proxy = MeteringProxy(
        upstream_llm_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
        upstream_embedding_base_url="",
        llm_api_key=LLM_KEY,
        embedding_api_key="",
        rates={"input": 0.0, "output": 0.0},
        ledger_path=tmp_path / "ledger.jsonl",
        client_api_key=CLIENT_KEY,
        sleep=sleeps.append,
        **kwargs,
    )
    proxy.start()
    return proxy, sleeps


def _post(proxy: MeteringProxy) -> int:
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
        data=json.dumps(PAYLOAD).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {CLIENT_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def _rows(proxy: MeteringProxy) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(proxy.ledger_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_memory_route_retries_429_and_counts_it_apart(tmp_path, upstream):
    RateLimitedUpstream.limited = 2
    limiter = CountingLimiter()
    proxy, sleeps = _make_proxy(
        tmp_path, upstream, retry_rate_limited=True, limiter=limiter
    )
    try:
        assert _post(proxy) == 200
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 1
    assert snap["llm_rate_limited_retries"] == 2
    assert snap["llm_upstream_failures"] == 0
    # Retry-After honored; every attempt goes through the shared limiter.
    assert sleeps == [3.0, 3.0]
    assert limiter.acquired == 3
    rows = _rows(proxy)
    assert [row.get("rate_limited_retry", False) for row in rows] == [
        True,
        True,
        False,
    ]
    assert [row["upstream_status"] for row in rows] == [429, 429, 200]
    assert rows[-1]["rate_limited_retries"] == 2


def test_runner_route_keeps_passing_429_through(tmp_path, upstream):
    RateLimitedUpstream.limited = 1
    proxy, sleeps = _make_proxy(tmp_path, upstream)
    try:
        assert _post(proxy) == 429
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_upstream_failures"] == 1
    assert snap["llm_rate_limited_retries"] == 0
    assert sleeps == []
    assert RateLimitedUpstream.calls == 1


def test_retries_stop_after_the_limit_and_count_one_failure(tmp_path, upstream):
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = None
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 429
    finally:
        proxy.stop()
    snap = proxy.snapshot()
    assert snap["llm_rate_limited_retries"] == 6
    assert snap["llm_upstream_failures"] == 1
    # Exponential backoff without Retry-After.
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    assert RateLimitedUpstream.calls == 7


def test_no_retry_past_the_proxy_request_timeout(tmp_path, upstream):
    RateLimitedUpstream.limited = 1
    RateLimitedUpstream.retry_after = "30"
    proxy, sleeps = _make_proxy(
        tmp_path, upstream, retry_rate_limited=True, request_timeout_s=5.0
    )
    try:
        assert _post(proxy) == 429
    finally:
        proxy.stop()
    assert sleeps == []
    assert proxy.snapshot()["llm_upstream_failures"] == 1


def test_retry_after_delay_parsing():
    assert _retry_after_delay("2.5", 0) == 2.5
    assert _retry_after_delay("600", 0) == 60.0
    assert _retry_after_delay(None, 3) == 8.0
    assert _retry_after_delay("not a date", 1) == 2.0


@pytest.mark.parametrize(
    "relative_path",
    [
        "harness/reme_server.py",
        "harness/hindsight_server.py",
        "harness/cognee_server.py",
        "harness/letta_server.py",
        "harness/honcho_server.py",
        "harness/supermemory_server.py",
    ],
)
def test_every_memory_server_route_opts_into_429_retry(relative_path):
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    assert "self.proxy = MeteringProxy(" in source
    assert "retry_rate_limited=True" in source


def test_memobase_and_runner_built_memory_routes_opt_in():
    memobase = (ROOT / "harness/memobase_server.py").read_text(encoding="utf-8")
    assert '"retry_rate_limited": True' in memobase
    tools = (ROOT / "tools/run_session_baselines.py").read_text(encoding="utf-8")
    # ledgermind-core, mem0, claude-mem routes + the graphiti kwargs dict.
    assert tools.count("retry_rate_limited=True") == 3
    assert tools.count('"retry_rate_limited": True') == 1


class FakeSnapshotProxy:
    def __init__(self, snapshot: dict) -> None:
        self._snapshot = snapshot

    def snapshot(self) -> dict:
        return dict(self._snapshot)


def test_route_failure_counts_reach_rows_and_metrics():
    baseline0 = {
        "llm_length_truncated": 1,
        "llm_upstream_failures": 2,
        "llm_rate_limited_retries": 0,
    }
    proxy = FakeSnapshotProxy(
        {
            "llm_length_truncated": 4,
            "llm_upstream_failures": 2,
            "llm_rate_limited_retries": 9,
        }
    )
    counts = runner._route_failure_counts(proxy, baseline0)
    assert counts == {
        "extraction_length_truncated": 3,
        "extraction_upstream_failures": 0,
        "extraction_rate_limited_retries": 9,
    }
    results = {
        "a": ({}, [], {"scenario_id": "I1"}),
        "b": ({}, [], {"scenario_id": "I2"}),
    }
    runner._stamp_route_failure_counts(results, counts)
    rows = [row for _t, _c, row in results.values()]
    # Arm-wide values: every row carries them, the aggregate reads them once.
    assert runner._route_failure_metrics(rows) == counts


def test_route_failure_counts_need_a_proxy_and_baseline():
    assert runner._route_failure_counts(None, {"llm_calls": 1}) is None
    assert runner._route_failure_counts(FakeSnapshotProxy({"x": 1}), None) is None
    results = {"a": ({}, [], {})}
    runner._stamp_route_failure_counts(results, None)
    assert results["a"][2] == {}


def _limits() -> SimpleNamespace:
    return SimpleNamespace(
        limits=SimpleNamespace(max_rounds_per_probe=1, max_rounds_per_run=1),
        cognify_mode="default",
    )


@pytest.mark.parametrize(
    ("aggregate", "config_key"),
    [
        (runner._aggregate_hindsight_stats, "_hindsight_config"),
        (runner._aggregate_cognee_stats, "_cognee_config"),
        (runner._aggregate_ledgermind_stats, "_ledgermind_config"),
    ],
)
def test_aggregates_report_route_failure_counts(aggregate, config_key):
    row = {
        "scenario_id": "I1",
        "probe_id": "I1-P1",
        "metering_complete": True,
        "route_extraction_length_truncated": 2,
        "route_extraction_upstream_failures": 5,
        "route_extraction_rate_limited_retries": 7,
    }
    metrics = aggregate({config_key: _limits()}, [row, dict(row)])
    assert metrics["extraction_length_truncated"] == 2
    assert metrics["extraction_upstream_failures"] == 5
    assert metrics["extraction_rate_limited_retries"] == 7
