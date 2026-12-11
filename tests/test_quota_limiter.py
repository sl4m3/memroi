"""Token-bucket quota limiter tests (fake clock, no real sleeping)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_providers import (  # noqa: E402
    BudgetExceeded,
    BudgetGuard,
    ProviderQuotaLimiter,
    estimate_prompt_tokens,
    make_provider_quota_limiter,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_limiter(clock: FakeClock, **kwargs: object) -> ProviderQuotaLimiter:
    return ProviderQuotaLimiter(clock=clock.time, sleep=clock.sleep, **kwargs)


def test_rpm_bucket_blocks_third_call_until_refill() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, rpm=2)
    limiter.acquire(1)
    limiter.acquire(1)
    assert clock.sleeps == []
    limiter.acquire(1)
    assert clock.sleeps == [pytest.approx(30.0)]


def test_tpm_bucket_waits_for_token_deficit() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, tpm=100)
    limiter.acquire(60)
    assert clock.sleeps == []
    limiter.acquire(60)
    assert clock.sleeps == [pytest.approx(12.0)]
    # Bucket is empty after the second call; a small follow-up waits 6s.
    limiter.acquire(10)
    assert clock.sleeps == [pytest.approx(12.0), pytest.approx(6.0)]


def test_oversized_estimate_is_capped_at_bucket_capacity() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, tpm=10)
    limiter.acquire(999)
    assert clock.sleeps == []


def test_burst_cap_limits_initial_fill_and_refill_cap() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, rpm=60, burst_cap=2)
    assert limiter.burst_cap == 2
    limiter.acquire(1)
    limiter.acquire(1)
    assert clock.sleeps == []
    # Third call waits for 1 token at 60/min refill (1/s), not a full
    # rpm-sized bucket.
    limiter.acquire(1)
    assert clock.sleeps == [pytest.approx(1.0)]
    # Long idle refills only up to burst_cap, never up to rpm.
    clock.sleep(1000)
    limiter.acquire(1)
    limiter.acquire(1)
    assert clock.sleeps == [pytest.approx(1.0), pytest.approx(1000.0)]
    limiter.acquire(1)
    assert clock.sleeps[-1] == pytest.approx(1.0)


def test_burst_cap_is_clamped_to_rpm() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, rpm=10, burst_cap=999)
    for _ in range(10):
        limiter.acquire(1)
    assert clock.sleeps == []
    limiter.acquire(1)
    assert clock.sleeps == [pytest.approx(6.0)]


def test_burst_cap_invalid_rejected() -> None:
    with pytest.raises(Exception):
        ProviderQuotaLimiter(rpm=60, burst_cap=0)
    with pytest.raises(Exception):
        ProviderQuotaLimiter(rpm=60, burst_cap=-3)


def test_make_provider_quota_limiter_burst_cap_passthrough() -> None:
    default = make_provider_quota_limiter({"provider_rpm": 150, "provider_tpm": 1000})
    assert default is not None
    assert default.burst_cap is None
    capped = make_provider_quota_limiter(
        {"provider_rpm": 150, "provider_tpm": 1000}, burst_cap=15
    )
    assert capped is not None
    assert capped.burst_cap == 15
    assert capped._rpm_cap == 15.0
    assert capped._rpm_tokens == 15.0


def test_disabled_limiter_never_blocks() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock)
    for _ in range(5):
        limiter.acquire(10000)
    assert clock.sleeps == []
    assert limiter.enabled is False


def test_invalid_limits_rejected() -> None:
    with pytest.raises(Exception):
        ProviderQuotaLimiter(rpm=0)
    with pytest.raises(Exception):
        ProviderQuotaLimiter(tpm=-5)


def test_budget_guard_reserve_is_atomic_under_concurrency() -> None:
    import threading

    guard = BudgetGuard(max_calls=5, budget_cap_usd=1.0)
    barrier = threading.Barrier(20)
    outcomes: list[str] = []
    outcomes_lock = threading.Lock()

    def worker() -> None:
        barrier.wait(timeout=5)
        try:
            guard.reserve()
            outcome = "reserved"
        except BudgetExceeded:
            outcome = "exceeded"
        with outcomes_lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert outcomes.count("reserved") == 5
    assert outcomes.count("exceeded") == 15
    assert guard.as_dict()["calls"] == 5


def test_budget_guard_record_cost_settles_without_double_counting() -> None:
    guard = BudgetGuard(max_calls=2, budget_cap_usd=0.01)
    guard.reserve()
    guard.record_cost(0.02)
    assert guard.as_dict() == {
        "max_calls": 2,
        "budget_cap_usd": 0.01,
        "calls": 1,
        "spent_usd": 0.02,
    }
    # Settled spend at/over the dollar cap blocks the next reservation.
    with pytest.raises(BudgetExceeded):
        guard.reserve()


def test_estimate_prompt_tokens_counts_words_and_punctuation() -> None:
    messages = [{"role": "user", "content": "hello world, again"}]
    estimate = estimate_prompt_tokens(messages)
    assert estimate > 3
    assert estimate_prompt_tokens(messages) == estimate
