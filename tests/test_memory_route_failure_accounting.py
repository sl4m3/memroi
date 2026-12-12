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

import email.utils
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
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
    limited_status = 429
    retry_after: str | None = "3"
    calls = 0
    # Deadline-test hooks: advance a fake monotonic clock by this much
    # per call (simulated attempt duration), or really sleep this long
    # before answering 200.
    clock = None
    advance_per_call_s = 0.0
    delay_before_200_s = 0.0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        cls = type(self)
        cls.calls += 1
        if cls.clock is not None and cls.advance_per_call_s:
            cls.clock.advance(cls.advance_per_call_s)
        if cls.calls <= cls.limited:
            body = b'{"error":{"message":"rate limited"}}'
            self.send_response(cls.limited_status)
            if cls.retry_after is not None:
                self.send_header("Retry-After", cls.retry_after)
        else:
            if cls.delay_before_200_s:
                time.sleep(cls.delay_before_200_s)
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
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The proxy cut this attempt off at its deadline.
            pass


@pytest.fixture()
def upstream():
    RateLimitedUpstream.limited = 0
    RateLimitedUpstream.limited_status = 429
    RateLimitedUpstream.retry_after = "3"
    RateLimitedUpstream.calls = 0
    RateLimitedUpstream.clock = None
    RateLimitedUpstream.advance_per_call_s = 0.0
    RateLimitedUpstream.delay_before_200_s = 0.0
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


class FakeMonotonicClock:
    """Controllable monotonic time: only moves when a test advances it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class AdvancingLimiter:
    """Limiter whose acquire advances the fake clock, per call."""

    def __init__(self, clock: FakeMonotonicClock, advances: list[float]) -> None:
        self._clock = clock
        self._advances = list(advances)
        self.acquired = 0

    def acquire(self, estimated_tokens: int) -> None:
        self.acquired += 1
        idx = min(self.acquired - 1, len(self._advances) - 1)
        self._clock.advance(self._advances[idx])


def _fake_sleep(clock: FakeMonotonicClock, sleeps: list[float]):
    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)

    return _sleep


def _make_proxy(tmp_path: Path, upstream, **kwargs) -> tuple[MeteringProxy, list]:
    sleeps: list[float] = []
    sleep_fn = kwargs.pop("sleep", sleeps.append)
    embedding_url = kwargs.pop("upstream_embedding_base_url", "")
    proxy = MeteringProxy(
        upstream_llm_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1",
        upstream_embedding_base_url=embedding_url,
        llm_api_key=LLM_KEY,
        embedding_api_key="",
        rates={"input": 0.0, "output": 0.0},
        ledger_path=tmp_path / "ledger.jsonl",
        client_api_key=CLIENT_KEY,
        sleep=sleep_fn,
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


def _post_embedding(proxy: MeteringProxy) -> int:
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}/v1/embeddings",
        data=json.dumps({"model": "nomic", "input": "hi"}).encode(),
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


def test_deadline_passed_during_limiter_wait_forwards_no_attempt(tmp_path, upstream):
    # Retry-After (1 s) fits the 2 s deadline, but the second attempt's
    # limiter wait carries the clock past it: the attempt must not be
    # forwarded, the absorbed 429 must not count as a retry (no attempt
    # followed it), the last 429 stands, and the failure counts once.
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = "1"
    clock = FakeMonotonicClock()
    sleeps: list[float] = []
    limiter = AdvancingLimiter(clock, [0.0, 1.5])
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=2.0,
        limiter=limiter,
        monotonic_clock=clock,
        sleep=_fake_sleep(clock, sleeps),
    )
    try:
        status = _post(proxy)
    finally:
        proxy.stop()
    assert status == 429
    assert RateLimitedUpstream.calls == 1
    assert limiter.acquired == 2
    assert sleeps == [1.0]
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 1
    rows = _rows(proxy)
    assert len(rows) == 1
    assert rows[0]["upstream_status"] == 429
    assert not rows[0].get("rate_limited_retry", False)
    assert rows[0].get("rate_limited_retries", 0) == 0


def test_deadline_counts_sleeps_and_attempt_durations(tmp_path, upstream):
    # Each attempt lasts 0.5 s on the fake clock and the sleep lasts
    # 1 s: after the second attempt the cumulative 2.0 s reaches the
    # 2 s route timeout exactly, so no third attempt is forwarded.
    clock = FakeMonotonicClock()
    sleeps: list[float] = []
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = "1"
    RateLimitedUpstream.clock = clock
    RateLimitedUpstream.advance_per_call_s = 0.5
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=2.0,
        monotonic_clock=clock,
        sleep=_fake_sleep(clock, sleeps),
    )
    try:
        status = _post(proxy)
    finally:
        proxy.stop()
    assert status == 429
    assert RateLimitedUpstream.calls == 2
    assert sleeps == [1.0]
    assert clock.now == 2.0
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    # Only the first 429 was followed by a real attempt.
    assert snap["llm_rate_limited_retries"] == 1
    assert snap["llm_upstream_failures"] == 1
    rows = _rows(proxy)
    assert [row["upstream_status"] for row in rows] == [429, 429]
    assert [bool(row.get("rate_limited_retry", False)) for row in rows] == [
        True,
        False,
    ]
    assert rows[-1]["rate_limited_retries"] == 1


def test_slow_retry_attempt_is_cut_off_at_the_route_deadline(tmp_path, upstream):
    # Real-clock version of the reviewer probe: the retry would answer
    # 0.9 s after starting its attempt, but only ~0.7 s of the 1 s route
    # timeout remains after the 0.3 s Retry-After wait, so the attempt
    # is cut off instead of being accepted past the deadline.
    RateLimitedUpstream.limited = 1
    RateLimitedUpstream.retry_after = "0.3"
    RateLimitedUpstream.delay_before_200_s = 0.9
    proxy, _unused = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        request_timeout_s=1.0,
        sleep=time.sleep,
    )
    try:
        started_real = time.monotonic()
        status = _post(proxy)
        elapsed_s = time.monotonic() - started_real
    finally:
        proxy.stop()
    assert status == 502
    assert elapsed_s < 1.6
    assert RateLimitedUpstream.calls == 2
    snap = proxy.snapshot()
    assert snap["llm_calls"] == 0
    assert snap["llm_rate_limited_retries"] == 1
    assert snap["llm_upstream_failures"] == 1


def test_embedding_429_is_never_retried(tmp_path, upstream):
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.retry_after = "1"
    proxy, sleeps = _make_proxy(
        tmp_path,
        upstream,
        retry_rate_limited=True,
        upstream_embedding_base_url=(
            f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        ),
    )
    try:
        assert _post_embedding(proxy) == 429
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 1
    assert sleeps == []
    snap = proxy.snapshot()
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 0
    assert snap["embedding_calls"] == 0


def test_llm_500_is_never_retried(tmp_path, upstream):
    RateLimitedUpstream.limited = 100
    RateLimitedUpstream.limited_status = 500
    RateLimitedUpstream.retry_after = "1"
    proxy, sleeps = _make_proxy(tmp_path, upstream, retry_rate_limited=True)
    try:
        assert _post(proxy) == 500
    finally:
        proxy.stop()
    assert RateLimitedUpstream.calls == 1
    assert sleeps == []
    snap = proxy.snapshot()
    assert snap["llm_rate_limited_retries"] == 0
    assert snap["llm_upstream_failures"] == 1


def test_retry_after_delay_parsing():
    assert _retry_after_delay("2.5", 0) == 2.5
    assert _retry_after_delay("600", 0) == 60.0
    assert _retry_after_delay(None, 3) == 8.0
    assert _retry_after_delay("not a date", 1) == 2.0


def test_retry_after_delay_falls_back_for_negative_and_non_finite():
    # Negative/non-finite values are invalid headers, not an immediate
    # retry: exponential backoff 2**attempt, like a missing header.
    assert _retry_after_delay("-3", 0) == 1.0
    assert _retry_after_delay("-3", 2) == 4.0
    assert _retry_after_delay("nan", 1) == 2.0
    assert _retry_after_delay("NaN", 3) == 8.0
    assert _retry_after_delay("inf", 0) == 1.0
    assert _retry_after_delay("-inf", 2) == 4.0


def test_retry_after_delay_parses_http_date():
    future = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True
    )
    assert 20.0 < _retry_after_delay(future, 0) <= 30.0
    # A date in the past gives a negative delta: exponential fallback.
    past = email.utils.format_datetime(
        datetime.now(timezone.utc) - timedelta(seconds=30), usegmt=True
    )
    assert _retry_after_delay(past, 2) == 4.0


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
