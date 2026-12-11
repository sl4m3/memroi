"""GenerationGate: shared ceiling for agent + mem0 extraction generations.

Covers plan §7: factory/config validation, agent semaphore bounds (incl.
the 50-slot specification case), single-slot retries, extraction through
the gate offline (unit wrapper, FakeMemory integration, guard exhaustion),
workers=1 byte-identity apart from the conditional manifest key, wiring
instance identity, and the gated ``max_calls`` derivation.
"""

from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import mem0_oss_backend as mob  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetExceeded,
    BudgetGuard,
    GenerationGate,
    OpenAICompatibleChatProvider,
    create_chat_provider,
    make_generation_gate,
)
from tools import run_session_baselines as runner  # noqa: E402

MINI = ROOT / "configs" / "scenarios" / "mini.json"
LIVE_FILES = (
    "mini.json",
    "all.json",
    "all-baselines.json",
    "all-mem0.json",
    "all-ledgermind.json",
    "all-reme.json",
)
LIVE_BUDGETS = {
    "mini.json": 3.0,
    "all.json": 3.0,
    "all-baselines.json": 3.0,
    "all-mem0.json": 3.0,
    "all-ledgermind.json": 3.0,
    "all-reme.json": 3.0,
}


def config_for(tmp_path: Path, **overrides: object) -> dict:
    config = runner.load_config(MINI)
    # The shipped mini.json is a live all-arms config; these tests drive
    # the offline recording-mock contour, so trim it back to the legacy
    # offline base in memory (callers override arms/workers/generation).
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        name="mini-session-actions",
        arms=list(runner.LEGACY_ARMS),
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    config.pop("_mem0_config", None)
    config.pop("_ledgermind_config", None)
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config["ledgermind_file"] = None
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind_hook_sha256"] = ""
    config["ledgermind_core_sha256"] = ""
    config["ledgermind"] = {}
    config.pop("_reme_config", None)
    config["reme_file"] = None
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme"] = {}
    config["out_dir"] = str(tmp_path)
    config.update(overrides)
    runner.validate_config(config)
    return config


def read_bundle(out_dir: Path, name: str, arm: str) -> dict:
    bundle = out_dir / name / arm
    return {
        "dir": bundle,
        "manifest": json.loads((bundle / "manifest.json").read_text(encoding="utf-8")),
        "metrics": json.loads((bundle / "metrics.json").read_text(encoding="utf-8")),
        "probes": [
            json.loads(line)
            for line in (bundle / "probes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ],
        "calls": [
            json.loads(line)
            for line in (bundle / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ],
    }


def _mini_task_and_contract():
    corpus = sab.load_json(ROOT / "examples/mini-15-rounds/corpus.json")
    entry = next(sab.iter_corpus_probes(corpus))
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    return task, sab.output_contract(sab.action_catalog(task))


def _success_body() -> dict:
    return {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_test",
                            "type": "function",
                            "function": {"name": "finish", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
    }


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self.body = body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.body).encode("utf-8")


def _provider_messages() -> list[dict[str, str]]:
    task, _contract = _mini_task_and_contract()
    return [
        {
            "role": "user",
            "content": sab.compact_json(
                sab.first_user_payload(task, sab.NoMemoryBackend().recall(""), 12)
            ),
        }
    ]


def _valid_raw() -> dict:
    return {
        "schema_version": 1,
        "llm": {
            "provider": "openai",
            "model": "muse-ember-1.1",
            "base_url": None,
            "temperature": 0.0,
            "api_key_env": "TEST_LLM_KEY",
            "api_key_token_file": None,
        },
        "embedder": {
            "provider": "openai",
            "base_url": "http://127.0.0.1:8766/v1",
            "model": "test-embed",
            "dimensions": 4,
            "api_key_env": None,
            "api_key_token_file": None,
        },
        "reranker": {"mode": "off", "base_url": None, "model": None},
        "vector_store": {
            "provider": "qdrant",
            "collection_name": "memroi_test",
            "path": None,
        },
        "history_db_path": None,
        "ingest": {
            "rounds_per_add": 1,
            "max_messages_per_add": None,
            "max_rendered_benchmark_tokens_per_add": 3500,
        },
        "limits": {
            "max_add_calls_per_family": 240,
            "max_add_calls_per_run": 2000,
            "timeout_s": 300,
            "add_max_retries": 0,
            "search_max_retries": 2,
        },
    }


def _resolved() -> mob.ResolvedMem0Config:
    return mob.validate_mem0_config(_valid_raw(), run_base_url="https://api.meta.ai/v1")


def _mini_messages(probe_id: str) -> list[dict]:
    sessions = sab.load_json(ROOT / "examples" / "mini-15-rounds" / "sessions.json")
    scenario = sab.session_scenario(sessions, "LF")
    return sab.probe_messages(scenario, probe_id)


def _records(messages: list[dict]) -> list[dict]:
    """Planner-shaped segment records (one record per round)."""

    return [
        {
            "round_id": f"T-r{ordinal}",
            "messages": round_messages,
            "part": "full",
            "ordinal": ordinal,
        }
        for ordinal, round_messages in enumerate(mob.split_rounds(messages), start=1)
    ]


def _drain(semaphore, limit: int = 10000) -> int:
    count = 0
    while count < limit and semaphore.acquire(blocking=False):
        count += 1
    return count


def _release(semaphore, count: int) -> None:
    for _ in range(count):
        semaphore.release()


# ---------------------------------------------------------------------------
# §7.1 factory and config
# ---------------------------------------------------------------------------


def test_factory_none_without_field_and_fifty_slots():
    guard = BudgetGuard(max_calls=100, budget_cap_usd=1.0)
    assert make_generation_gate({}, guard) is None
    assert make_generation_gate({"generation_concurrency": None}, guard) is None
    assert "generation_concurrency" not in runner.DEFAULTS
    assert runner.DEFAULTS["workers"] == 1

    gate = make_generation_gate(
        {
            "generation_concurrency": 50,
            "provider_rpm": 150,
            "input_rate_usd_per_million": 0.07,
            "cached_input_rate_usd_per_million": 0.002,
            "output_rate_usd_per_million": 0.35,
        },
        guard,
    )
    assert gate is not None
    assert isinstance(gate.semaphore, threading.BoundedSemaphore)
    assert gate.guard is guard
    assert gate.limiter is not None
    slots = _drain(gate.semaphore)
    assert slots == 50
    _release(gate.semaphore, slots)
    assert _drain(gate.semaphore) == 50
    _release(gate.semaphore, 50)


def test_unlimited_gate_never_blocks_and_still_counts():
    guard = BudgetGuard(max_calls=1000, budget_cap_usd=10.0)
    # No generation_concurrency anywhere in config: unlimited mode
    # is explicit, finite factory behavior above is unchanged.
    gate = make_generation_gate({}, guard, unlimited=True)
    assert gate is not None
    assert gate.concurrency is None
    # Deep nesting never blocks (a finite semaphore of any size would).
    with gate.semaphore:
        with gate.semaphore:
            with gate.semaphore:
                pass
    # Many concurrent holders proceed without waiting on the semaphore.
    errors: list[BaseException] = []

    def _hold() -> None:
        try:
            with gate.semaphore:
                gate.guard.reserve()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=_hold) for _ in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert guard.calls == 50  # counting/reserve still works

    # Direct construction with semaphore=None is the same unlimited mode.
    direct = GenerationGate(semaphore=None, limiter=None, guard=guard)
    assert direct.concurrency is None
    with direct.semaphore:
        with direct.semaphore:
            pass


class _CountingFakeLlm:
    def __init__(self) -> None:
        self.config = {}
        self.calls = 0

    def generate_response(self, messages, tools=None, tool_choice="auto", **kwargs):
        self.calls += 1
        return "ok"


class _CountingFakeMemory:
    def __init__(self) -> None:
        self.llm = _CountingFakeLlm()

    def add(self, messages, **kwargs):
        self.llm.generate_response(messages)
        return {"results": []}

    def search(self, query, **kwargs):
        return {"results": [{"memory": "parallel fact"}]}

    def close(self) -> None:
        pass


def test_mem0_extraction_metered_without_generation_concurrency(tmp_path, monkeypatch):
    # (a) No generation_concurrency anywhere: mem0 extraction still
    # goes through the counting-only gate — stats are metered and
    # extraction calls are counted per add (fake LLM path, no live).
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    config = _mem0_runner_config(tmp_path, gated=False)
    config.pop("generation_concurrency", None)
    config["_mem0_memory_factory"] = lambda _cfg: _CountingFakeMemory()
    runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "mem0_oss")
    extraction = bundle["metrics"]["memory_extraction"]
    assert extraction["status"] == "metered_generation_gate"
    assert extraction["extraction_calls"] > 0
    assert extraction["extraction_calls"] == extraction["add_calls"]
    assert "extraction_prompt_tokens" in extraction
    assert "extraction_completion_tokens" in extraction
    assert "extraction_cached_tokens" in extraction
    assert "extraction_cost_usd" in extraction


@pytest.mark.parametrize("value", [0, -1, True, "50", 2.5])
def test_legacy_generation_concurrency_ignored_by_runner_but_factory_validates(
    value,
):
    # Retired scenario knob: the runner ignores the legacy field
    # entirely (never validated, never wired into a limit); the
    # provider factory still validates values when called directly.
    config = runner.load_config(MINI)
    config["generation_concurrency"] = value
    runner.validate_config(config)
    with pytest.raises(sab.SessionActionError):
        make_generation_gate(
            {"generation_concurrency": value},
            BudgetGuard(max_calls=1, budget_cap_usd=1.0),
        )


def test_scenario_configs_have_workers_12_and_no_generation_concurrency():
    for name in LIVE_FILES:
        config = runner.load_config(ROOT / "configs" / "scenarios" / name)
        assert "generation_concurrency" not in config, name
        assert config["workers"] == 12, name
        raw = json.loads(
            (ROOT / "configs" / "scenarios" / name).read_text(encoding="utf-8")
        )
        assert raw["workers"] == 12
        assert "generation_concurrency" not in raw
        assert float(raw["budget_cap_usd"]) == LIVE_BUDGETS[name]


# ---------------------------------------------------------------------------
# §7.2 agent semaphore bounds
# ---------------------------------------------------------------------------


def _make_live_provider(monkeypatch, guard, semaphore):
    monkeypatch.setenv("MEMROI_GATE_TEST_KEY", "dummy-key")
    return OpenAICompatibleChatProvider(
        base_url="https://api.meta.ai/v1",
        model="test-model",
        api_key_env="MEMROI_GATE_TEST_KEY",
        guard=guard,
        reasoning_effort="low",
        generation_semaphore=semaphore,
    )


def test_agent_semaphore_caps_concurrency_at_three(monkeypatch):
    _task, contract = _mini_task_and_contract()
    guard = BudgetGuard(max_calls=1000, budget_cap_usd=10.0)
    provider = _make_live_provider(monkeypatch, guard, threading.BoundedSemaphore(3))
    messages = _provider_messages()

    lock = threading.Lock()
    state = {"current": 0, "max": 0}
    start = threading.Barrier(8)

    def fake_urlopen(request, timeout=None):
        with lock:
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
        try:
            time.sleep(0.05)
            return _FakeResponse(_success_body())
        finally:
            with lock:
                state["current"] -= 1

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            start.wait(timeout=10)
            provider.act(
                messages,
                task_id=f"P{index}",
                step=1,
                output_contract=contract,
            )
        except BaseException as exc:  # surfaced by assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert state["max"] <= 3
    assert state["max"] > 1
    assert guard.calls == 8


def test_agent_semaphore_limit_50_never_exceeded_with_64_threads(monkeypatch):
    _task, contract = _mini_task_and_contract()
    guard = BudgetGuard(max_calls=10000, budget_cap_usd=100.0)
    provider = _make_live_provider(monkeypatch, guard, threading.BoundedSemaphore(50))
    messages = _provider_messages()

    lock = threading.Lock()
    state = {"current": 0, "max": 0}
    reached_cap = threading.Event()
    start = threading.Barrier(64)

    def fake_urlopen(request, timeout=None):
        with lock:
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
            if state["current"] >= 50:
                reached_cap.set()
        try:
            # Hold the first wave until the cap is actually reached, so a
            # missing/oversized semaphore shows up as max > 50 (or a timeout
            # and max < 50) instead of passing by scheduling luck.
            reached_cap.wait(timeout=5)
            return _FakeResponse(_success_body())
        finally:
            with lock:
                state["current"] -= 1

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            start.wait(timeout=10)
            provider.act(
                messages,
                task_id=f"P{index}",
                step=1,
                output_contract=contract,
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(64)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert state["max"] == 50
    assert guard.calls == 64


# ---------------------------------------------------------------------------
# §7.3 retry takes exactly one slot
# ---------------------------------------------------------------------------


class _SpySemaphore(threading.BoundedSemaphore):
    def __init__(self, value: int) -> None:
        super().__init__(value)
        self.acquire_count = 0
        self.release_count = 0
        self._spy_lock = threading.Lock()

    def acquire(self, *args, **kwargs):  # type: ignore[override]
        with self._spy_lock:
            self.acquire_count += 1
        return super().acquire(*args, **kwargs)

    def release(self) -> None:
        with self._spy_lock:
            self.release_count += 1
        return super().release()


def test_retry_takes_single_semaphore_slot(monkeypatch):
    _task, contract = _mini_task_and_contract()
    semaphore = _SpySemaphore(2)
    guard = BudgetGuard(max_calls=10, budget_cap_usd=10.0)
    provider = _make_live_provider(monkeypatch, guard, semaphore)
    messages = _provider_messages()
    calls: list[dict] = []

    def fake_urlopen(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                "https://api.meta.ai/v1/chat/completions",
                429,
                "Too Many Requests",
                {"Retry-After": "0"},
                io.BytesIO(b'{"error":"rate-limited"}'),
            )
        return _FakeResponse(_success_body())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider.sleep_fn = lambda _s: None
    decision = provider.act(messages, task_id="P1", step=1, output_contract=contract)
    assert decision["action"] == "finish"
    assert len(calls) == 2
    assert semaphore.acquire_count == 1
    assert semaphore.release_count == 1
    assert guard.calls == 1
    # Semaphore fully restored after the retried logical call.
    assert _drain(semaphore) == 2
    _release(semaphore, 2)


def test_create_chat_provider_live_branch_passes_semaphore(monkeypatch):
    monkeypatch.setenv("MEMROI_GATE_FACTORY_KEY", "dummy-key")
    config = runner.load_config(ROOT / "configs" / "scenarios" / "mini.json")
    config["api_key_env"] = "MEMROI_GATE_FACTORY_KEY"
    config["max_calls"] = 10
    semaphore = threading.BoundedSemaphore(7)
    provider = create_chat_provider(
        config,
        guard=BudgetGuard(max_calls=10, budget_cap_usd=1.0),
        generation_semaphore=semaphore,
    )
    assert provider.generation_semaphore is semaphore


# ---------------------------------------------------------------------------
# §7.4 extraction through the gate (offline, no mem0ai)
# ---------------------------------------------------------------------------


class _SpyLimiter:
    def __init__(self) -> None:
        self.acquired: list[int] = []

    def acquire(self, estimated_tokens: int = 1) -> None:
        self.acquired.append(int(estimated_tokens))


def _fake_usage_response(prompt=100, completion=20, cached=30):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
        )
    )


class _FakeDelegate:
    """Fake mem0 LLM delegate: fires the response_callback like OpenAILLM."""

    def __init__(self, sink: list) -> None:
        self.calls = 0
        self.last_kwargs: dict = {}
        self.config = SimpleNamespace(
            response_callback=lambda llm, response, params: sink.append(
                mob._extract_usage_entry(response)
            )
        )

    def generate_response(self, messages, tools=None, tool_choice="auto", **kwargs):
        self.calls += 1
        self.last_kwargs = dict(kwargs)
        callback = getattr(self.config, "response_callback", None)
        if callback is not None:
            callback(
                self,
                _fake_usage_response(),
                {"response_format": kwargs.get("response_format")},
            )
        return "extracted-sentinel"


def _manual_gate(*, slots=2, max_calls=100, limiter=None) -> GenerationGate:
    return GenerationGate(
        semaphore=threading.BoundedSemaphore(slots),
        limiter=limiter if limiter is not None else _SpyLimiter(),
        guard=BudgetGuard(max_calls=max_calls, budget_cap_usd=10.0),
        input_rate=0.10,
        cached_input_rate=0.01,
        output_rate=0.50,
    )


def test_extraction_wrapper_unit_settles_through_gate():
    gate = _manual_gate()
    sink: list[dict] = []
    delegate = _FakeDelegate(sink)
    llm = mob._GatedMem0Llm(delegate, gate, sink)
    messages = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "user facts here"},
    ]
    result = llm.generate_response(messages, response_format={"type": "json_object"})
    # Delegate response passes through unchanged; response_format forwarded.
    assert result == "extracted-sentinel"
    assert delegate.last_kwargs.get("response_format") == {"type": "json_object"}
    assert gate.guard.calls == 1
    expected_cost = ((100 - 30) * 0.10 + 30 * 0.01 + 20 * 0.50) / 1_000_000
    assert gate.guard.spent_usd == pytest.approx(expected_cost)
    assert len(gate.limiter.acquired) == 1
    assert gate.limiter.acquired[0] > 0
    # Semaphore fully free again.
    assert _drain(gate.semaphore) == 2
    _release(gate.semaphore, 2)


def test_extraction_wrapper_guard_exhaustion_blocks_before_delegate():
    gate = _manual_gate(max_calls=1)
    sink: list[dict] = []
    delegate = _FakeDelegate(sink)
    llm = mob._GatedMem0Llm(delegate, gate, sink)
    messages = [{"role": "user", "content": "hello world facts"}]
    llm.generate_response(messages, response_format={"type": "json_object"})
    assert delegate.calls == 1
    limiter_calls = len(gate.limiter.acquired)
    with pytest.raises(BudgetExceeded):
        llm.generate_response(messages, response_format={"type": "json_object"})
    assert delegate.calls == 1
    assert len(gate.limiter.acquired) == limiter_calls
    assert _drain(gate.semaphore) == 2
    _release(gate.semaphore, 2)


class _TrackingDelegate:
    def __init__(self, callback, tracker: dict, lock: threading.Lock) -> None:
        self.config = SimpleNamespace(response_callback=callback)
        self._tracker = tracker
        self._lock = lock

    def generate_response(self, messages, tools=None, tool_choice="auto", **kwargs):
        with self._lock:
            self._tracker["current"] += 1
            self._tracker["max"] = max(self._tracker["max"], self._tracker["current"])
        try:
            time.sleep(0.05)
            callback = getattr(self.config, "response_callback", None)
            if callback is not None:
                callback(self, _fake_usage_response(10, 5, 2), {})
            return '{"memories": []}'
        finally:
            with self._lock:
                self._tracker["current"] -= 1


class _FakeMemoryWithLlm:
    """Mimics mem0 2.2.1 call site: add() -> one llm.generate_response."""

    def __init__(self, llm) -> None:
        self.llm = llm
        self.add_calls = 0

    def add(self, messages, **kwargs):
        self.add_calls += 1
        self.llm.generate_response(
            messages=[
                {"role": "system", "content": "extract facts"},
                {"role": "user", "content": json.dumps(messages)},
            ],
            response_format={"type": "json_object"},
        )
        return {"results": []}

    def search(self, query, **kwargs):
        return {"results": [{"memory": "a fact"}]}

    def close(self) -> None:
        pass


def _gated_backend(tmp_path, scenario_id, gate, factory, run_token="tok-gate1"):
    return mob.Mem0OssBackend(
        _resolved(),
        scenario_id=scenario_id,
        workdir=tmp_path,
        budget_tokens=4096,
        top_k=8,
        memory_factory=factory,
        run_token=run_token,
        sleep_fn=lambda _s: None,
        generation_gate=gate,
    )


def test_extraction_backend_integration_stats_and_callback_only_gated(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    gate = _manual_gate(slots=4, limiter=None)
    # No rpm/tpm on this manual gate: limiter None is legitimate.
    captured_configs: list[dict] = []
    created: list[_FakeMemoryWithLlm] = []

    def factory(cfg):
        captured_configs.append(cfg)
        callback = cfg["llm"]["config"].get("response_callback")
        tracker = {"current": 0, "max": 0}
        memory = _FakeMemoryWithLlm(
            _TrackingDelegate(callback, tracker, threading.Lock())
        )
        created.append(memory)
        return memory

    backend = _gated_backend(tmp_path, "LF", gate, factory)
    backend.ingest_rounds(_records(_mini_messages("P1")))
    stats = backend.stats()
    assert stats["add_calls"] >= 1
    assert stats["extraction_calls"] == stats["add_calls"]
    assert stats["extraction_prompt_tokens"] == stats["extraction_calls"] * 10
    assert stats["extraction_completion_tokens"] == stats["extraction_calls"] * 5
    expected_per_call = ((10 - 2) * 0.10 + 2 * 0.01 + 5 * 0.50) / 1_000_000
    assert stats["extraction_cost_usd"] == pytest.approx(
        expected_per_call * stats["extraction_calls"]
    )
    assert stats["extraction_cost_usd"] > 0
    assert gate.guard.calls == stats["extraction_calls"]
    # response_callback registered only because the gate is on.
    assert captured_configs[0]["llm"]["config"].get("response_callback") is not None
    backend.close()

    ungated_backend = mob.Mem0OssBackend(
        _resolved(),
        scenario_id="LF",
        workdir=tmp_path,
        budget_tokens=4096,
        top_k=8,
        memory_factory=lambda cfg: _FakeMemoryWithLlm(
            _TrackingDelegate(None, {"current": 0, "max": 0}, threading.Lock())
        ),
        run_token="tok-plain",
        sleep_fn=lambda _s: None,
    )
    ungated_cfg = ungated_backend._mem0_config_dict()
    assert "response_callback" not in ungated_cfg["llm"]["config"]


def test_extraction_parallel_backends_share_gate_ceiling(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    gate = _manual_gate(slots=2, limiter=None)
    tracker = {"current": 0, "max": 0}
    lock = threading.Lock()

    def factory(cfg):
        callback = cfg["llm"]["config"].get("response_callback")
        return _FakeMemoryWithLlm(_TrackingDelegate(callback, tracker, lock))

    backends = [
        _gated_backend(tmp_path, "P1", gate, factory, run_token="tok-par1"),
        _gated_backend(tmp_path, "P2", gate, factory, run_token="tok-par2"),
    ]
    errors: list[BaseException] = []
    start = threading.Barrier(2)

    def worker(backend, probe_id):
        try:
            start.wait(timeout=10)
            backend.ingest_rounds(_records(_mini_messages(probe_id)))
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(backends[0], "P1")),
        threading.Thread(target=worker, args=(backends[1], "P2")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert tracker["max"] <= 2
    assert tracker["max"] > 1
    for backend in backends:
        stats = backend.stats()
        assert stats["extraction_calls"] == stats["add_calls"] >= 1
        backend.close()


# ---------------------------------------------------------------------------
# Gated parallel segments: one probe's segments dispatched as a batch on a
# single Memory instance (spike-verified concurrent add), ceiling still
# enforced only by the GenerationGate semaphore inside the LLM wrapper.
# ---------------------------------------------------------------------------

_SEGMENT_RE = re.compile(r"SEG(\d+)")


def _segment_messages(count: int) -> list[dict]:
    """One round per segment (rounds_per_add=1 in _valid_raw), marker SEG<i>."""
    messages: list[dict] = []
    for i in range(count):
        messages.append({"role": "user", "content": f"SEG{i} user unique text {i}"})
        messages.append({"role": "assistant", "content": f"SEG{i} assistant reply {i}"})
    return messages


class _IndexedDelegate:
    """Fake mem0 LLM delegate keyed by the SEG<i> marker of its segment.

    Sleeps while holding a tracker slot (so concurrent generations are
    observable), optionally raises for chosen indices, otherwise fires the
    response_callback with per-segment usage (prompt=100+i,
    completion=10+i, cached=i) exactly like the synchronous OpenAILLM.
    """

    def __init__(self, callback, tracker, lock, *, fail_indices=()) -> None:
        self.config = SimpleNamespace(response_callback=callback)
        self._tracker = tracker
        self._lock = lock
        self._fail = set(fail_indices)
        self.attempted: list[int] = []

    def generate_response(self, messages, tools=None, tool_choice="auto", **kwargs):
        index = int(_SEGMENT_RE.search(json.dumps(messages)).group(1))  # type: ignore[union-attr]
        with self._lock:
            self.attempted.append(index)
            self._tracker["current"] += 1
            self._tracker["max"] = max(self._tracker["max"], self._tracker["current"])
        try:
            time.sleep(0.05)
            if index in self._fail:
                raise RuntimeError(f"boom-{index}")
            callback = getattr(self.config, "response_callback", None)
            if callback is not None:
                callback(self, _fake_usage_response(100 + index, 10 + index, index), {})
            return '{"memory": []}'
        finally:
            with self._lock:
                self._tracker["current"] -= 1


class _IndexedFakeMemory:
    """Mimics mem0 add(): records the segment, then one gated generation."""

    def __init__(self, llm) -> None:
        self.llm = llm
        self._lock = threading.Lock()
        self.added: list[str] = []

    def add(self, messages, **kwargs):
        with self._lock:
            self.added.append(json.dumps(messages))
        self.llm.generate_response(
            messages=[
                {"role": "system", "content": "extract facts"},
                {"role": "user", "content": json.dumps(messages)},
            ],
            response_format={"type": "json_object"},
        )
        return {"results": []}

    def search(self, query, **kwargs):
        return {"results": [{"memory": "a fact"}]}

    def close(self) -> None:
        pass

    def added_indices(self) -> list[int]:
        return sorted(
            int(_SEGMENT_RE.search(text).group(1))  # type: ignore[union-attr]
            for text in self.added
        )


def _indexed_backend(tmp_path, gate, *, fail_indices=(), run_token="tok-segpar"):
    tracker = {"current": 0, "max": 0}
    lock = threading.Lock()
    created: list[_IndexedFakeMemory] = []
    delegates: list[_IndexedDelegate] = []

    def factory(cfg):
        callback = cfg["llm"]["config"].get("response_callback")
        delegate = _IndexedDelegate(callback, tracker, lock, fail_indices=fail_indices)
        memory = _IndexedFakeMemory(delegate)
        delegates.append(delegate)
        created.append(memory)
        return memory

    backend = _gated_backend(tmp_path, "PSEG", gate, factory, run_token=run_token)
    return backend, created, delegates, tracker


def test_gated_segment_batch_runs_in_parallel_within_gate_ceiling(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    gate = _manual_gate(slots=3)
    assert gate.concurrency == 3
    backend, created, _delegates, tracker = _indexed_backend(
        tmp_path, gate, run_token="tok-segpar1"
    )
    stats = backend.ingest_rounds(_records(_segment_messages(9)))
    assert stats["segments"] == 9
    # Real parallelism happened and the combined ceiling held. Note pool
    # size and gate slots are both 3 here by construction, so this test
    # does not distinguish which of the two bound concurrency -- it only
    # pins that concurrent generations stayed within the configured
    # limit of 3 (gate/semaphore enforcement itself is pinned by the
    # §7.2 agent-semaphore and extraction-ceiling tests above).
    assert 1 < tracker["max"] <= 3
    assert tracker["current"] == 0
    # Every segment added exactly once.
    assert created[0].added_indices() == list(range(9))
    assert stats["add_calls"] == 9
    assert stats["extraction_calls"] == 9
    assert gate.guard.calls == 9
    backend.close()


def test_gated_segment_batch_raises_lowest_index_error_after_all_futures(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    gate = _manual_gate(slots=3)
    backend, created, delegates, tracker = _indexed_backend(
        tmp_path, gate, fail_indices=(2, 5), run_token="tok-segpar2"
    )
    with pytest.raises(mob.MemoryBackendError) as excinfo:
        backend.ingest_rounds(_records(_segment_messages(9)))
    # Deterministic by segment index, not by completion order.
    assert "boom-2" in str(excinfo.value)
    assert "boom-5" not in str(excinfo.value)
    # All futures were awaited: every segment generation was attempted.
    assert sorted(delegates[0].attempted) == list(range(9))
    assert tracker["current"] == 0
    stats = backend.stats()
    # Successful adds exclude the two failures; extraction settles in the
    # wrapper's finally for every attempt, failures included.
    assert stats["add_calls"] == 7
    assert stats["extraction_calls"] == 9
    assert stats["error"] == "RuntimeError: boom-2"
    assert gate.guard.calls == 9
    backend.close()


def test_gated_segment_batch_usage_is_not_cross_attributed(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    gate = _manual_gate(slots=4)
    backend, _created, _delegates, _tracker = _indexed_backend(
        tmp_path, gate, run_token="tok-segpar3"
    )
    count = 8
    stats = backend.ingest_rounds(_records(_segment_messages(count)))
    assert stats["extraction_calls"] == count
    assert stats["add_calls"] == count
    # Per-segment usage (100+i / 10+i / cached=i) summed exactly: with a
    # shared sink list, concurrent mark/slice settling double-counts or
    # loses entries and these totals drift.
    assert stats["extraction_prompt_tokens"] == sum(100 + i for i in range(count))
    assert stats["extraction_completion_tokens"] == sum(10 + i for i in range(count))
    expected_cost = sum(
        ((100 + i - i) * 0.10 + i * 0.01 + (10 + i) * 0.50) / 1_000_000
        for i in range(count)
    )
    assert stats["extraction_cost_usd"] == pytest.approx(expected_cost)
    assert gate.guard.spent_usd == pytest.approx(expected_cost)
    backend.close()


def test_extraction_usage_sink_is_thread_local():
    sink = mob._ExtractionUsageSink()
    barrier = threading.Barrier(2)
    drained: dict[str, list[dict[str, int]]] = {}

    def worker(name: str, prompt: int) -> None:
        sink.append(
            {"prompt_tokens": prompt, "completion_tokens": 1, "cached_tokens": 0}
        )
        barrier.wait(timeout=10)
        drained[name] = sink.drain()

    threads = [
        threading.Thread(target=worker, args=("a", 11)),
        threading.Thread(target=worker, args=("b", 22)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert drained["a"] == [
        {"prompt_tokens": 11, "completion_tokens": 1, "cached_tokens": 0}
    ]
    assert drained["b"] == [
        {"prompt_tokens": 22, "completion_tokens": 1, "cached_tokens": 0}
    ]
    # The main thread never appended: its drain is empty, nothing leaked.
    assert sink.drain() == []


class _TrackedStore:
    """Fake vector store tracking concurrent write calls across instances."""

    def __init__(self, tracker: dict, lock: threading.Lock) -> None:
        self._tracker = tracker
        self._lock = lock
        self.client = "sentinel-client"

    def _write(self, name: str) -> str:
        with self._lock:
            self._tracker["current"] += 1
            self._tracker["max"] = max(self._tracker["max"], self._tracker["current"])
            self._tracker["writes"].append(name)
        try:
            time.sleep(0.05)
            return name
        finally:
            with self._lock:
                self._tracker["current"] -= 1

    def insert(self, vectors=None, ids=None, payloads=None):
        return self._write("insert")

    def update(self, vector_id=None, vector=None, payload=None):
        return self._write("update")

    def search(self, query=None, vectors=None, top_k=5, filters=None):
        return ["read-ok"]


class _FakeMemoryWithStores:
    """Mimics mem0 2.2.1 surface: writable vector_store, read-only
    entity_store property backed by _entity_store."""

    def __init__(self, tracker, lock) -> None:
        self.vector_store = _TrackedStore(tracker, lock)
        self._entity_store = _TrackedStore(tracker, lock)

    @property
    def entity_store(self):
        return self._entity_store


def test_write_locked_proxy_serializes_writes_across_both_stores():
    tracker = {"current": 0, "max": 0, "writes": []}
    lock = threading.Lock()
    memory = _FakeMemoryWithStores(tracker, lock)
    mob._install_store_write_locks(memory)

    assert isinstance(memory.vector_store, mob._WriteLockedStoreProxy)
    assert isinstance(memory._entity_store, mob._WriteLockedStoreProxy)
    assert memory.entity_store is memory._entity_store
    # One shared lock instance: entity writes cannot race main inserts.
    assert memory.vector_store._lock is memory._entity_store._lock
    # Plain attributes delegate untouched.
    assert memory.vector_store.client == "sentinel-client"

    errors: list[BaseException] = []

    def writer(store, use_update: bool) -> None:
        try:
            if use_update:
                store.update(vector_id="x")
            else:
                store.insert(vectors=[[]], ids=["i"], payloads=[{}])
        except BaseException as exc:  # surfaced by assertion below
            errors.append(exc)

    threads = []
    for i in range(8):
        store = memory.vector_store if i % 2 == 0 else memory.entity_store
        threads.append(threading.Thread(target=writer, args=(store, i % 3 == 0)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert tracker["max"] == 1
    assert len(tracker["writes"]) == 8


def test_write_locked_proxy_reads_do_not_wait_for_write_lock():
    tracker = {"current": 0, "max": 0, "writes": []}
    # Distinct locks on purpose: the store's internal tracker lock must
    # not be the proxy write lock (a write holding the proxy lock then
    # taking the tracker lock would self-deadlock on a shared Lock).
    tracker_lock = threading.Lock()
    write_lock = threading.Lock()
    delegate = _TrackedStore(tracker, tracker_lock)
    proxy = mob._WriteLockedStoreProxy(delegate, write_lock)

    # Hold the write lock externally: reads must still complete, writes
    # must wait. Deterministic: while the main thread holds the lock, a
    # locked read could only finish after release (join times out) and a
    # locked write could not finish at all.
    write_lock.acquire()
    read_result: list = []
    read_thread = threading.Thread(
        target=lambda: read_result.append(proxy.search("q")), daemon=True
    )
    read_thread.start()
    read_thread.join(timeout=10)
    assert not read_thread.is_alive()
    assert read_result == [["read-ok"]]

    write_done = threading.Event()

    def writer() -> None:
        proxy.insert(vectors=[[]], ids=["i"], payloads=[{}])
        write_done.set()

    write_thread = threading.Thread(target=writer, daemon=True)
    write_thread.start()
    write_thread.join(timeout=0.5)
    assert write_thread.is_alive()
    assert not write_done.is_set()
    write_lock.release()
    write_thread.join(timeout=10)
    assert not write_thread.is_alive()
    assert write_done.is_set()


# ---------------------------------------------------------------------------
# §7.5 byte identity / trace equivalence
# ---------------------------------------------------------------------------


def test_legacy_generation_concurrency_ignored_offline_mini_identical(tmp_path):
    arms = ["no_memory", "raw_history", "sqlite_fts5"]
    plain_dir, gated_dir = tmp_path / "plain", tmp_path / "gated"
    plain = config_for(plain_dir, workers=1, arms=arms)
    gated = config_for(gated_dir, workers=1, arms=arms, generation_concurrency=50)
    runner.run(plain)
    runner.run(gated)
    for arm in arms:
        plain_bundle = read_bundle(plain_dir, plain["name"], arm)
        gated_bundle = read_bundle(gated_dir, gated["name"], arm)
        # Legacy field ignored entirely: every bundle file, manifest
        # included, stays byte-identical and carries no such key.
        for name in ("manifest.json", "metrics.json", "probes.jsonl", "calls.jsonl"):
            assert (plain_bundle["dir"] / name).read_bytes() == (
                gated_bundle["dir"] / name
            ).read_bytes(), f"{arm}/{name}"
        assert "generation_concurrency" not in plain_bundle["manifest"]
        assert "generation_concurrency" not in gated_bundle["manifest"]


def test_gated_workers2_traces_match_ungated(tmp_path):
    arms = ["no_memory", "sqlite_fts5"]
    seq_dir, par_dir = tmp_path / "gated-par", tmp_path / "plain-par"
    plain = config_for(seq_dir, workers=2, arms=arms)
    gated = config_for(par_dir, workers=2, arms=arms, generation_concurrency=50)
    runner.run(plain)
    runner.run(gated)
    for arm in arms:
        plain_bundle = read_bundle(seq_dir, plain["name"], arm)
        gated_bundle = read_bundle(par_dir, gated["name"], arm)

        def signature(bundle):
            return [
                (
                    row["probe_id"],
                    row["status"],
                    row["memory_injected_item_count"],
                    row["memory_injection_tokens"],
                    row["evaluation"]["success"],
                    row["evaluation"]["correct_field_count"],
                )
                for row in bundle["probes"]
            ]

        assert signature(gated_bundle) == signature(plain_bundle)
        assert len(gated_bundle["calls"]) == len(plain_bundle["calls"])


# ---------------------------------------------------------------------------
# §7.6 wiring identity + max_calls derivation
# ---------------------------------------------------------------------------


class _PlainFakeMemory:
    def add(self, messages, **kwargs):
        return {"results": []}

    def search(self, query, **kwargs):
        return {"results": [{"memory": "parallel fact"}]}

    def close(self) -> None:
        pass


def _mem0_runner_config(tmp_path, *, gated: bool, workers: int = 1) -> dict:
    overrides: dict = {
        "arms": ["mem0_oss"],
        "_mem0_config": _resolved(),
        "_mem0_memory_factory": lambda _cfg: _PlainFakeMemory(),
        "workers": workers,
    }
    if gated:
        overrides["generation_concurrency"] = 50
    return config_for(tmp_path, **overrides)


def test_max_calls_derivation_counts_extraction_via_unlimited_gate(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    gated_dir, plain_dir = tmp_path / "gated", tmp_path / "plain"
    gated = _mem0_runner_config(gated_dir, gated=True)
    runner.run(gated)
    gated_bundle = read_bundle(gated_dir, gated["name"], "mem0_oss")
    # Legacy field ignored (no knob returns), but extraction metering
    # is back via the counting-only unlimited gate: derived
    # max_calls includes the extraction reserve (expected adds * K)
    # and the aggregate reports metered_generation_gate.
    observed_adds = gated_bundle["metrics"]["memory_extraction"]["add_calls"]
    assert (
        gated_bundle["metrics"]["budget_guard"]["max_calls"] == 3 * 12 + observed_adds
    )
    assert observed_adds > 0
    extraction = gated_bundle["metrics"]["memory_extraction"]
    assert extraction["status"] == "metered_generation_gate"
    assert extraction["extraction_calls"] == 0  # plain fake never calls the llm
    assert "extraction_prompt_tokens" in extraction
    assert "extraction_completion_tokens" in extraction
    assert "extraction_cost_usd" in extraction

    plain = _mem0_runner_config(plain_dir, gated=False)
    runner.run(plain)
    plain_bundle = read_bundle(plain_dir, plain["name"], "mem0_oss")
    assert (
        plain_bundle["metrics"]["budget_guard"]["max_calls"] == 3 * 12 + observed_adds
    )
    plain_extraction = plain_bundle["metrics"]["memory_extraction"]
    assert plain_extraction["status"] == "metered_generation_gate"
    assert "extraction_calls" in plain_extraction


def test_parallel_wiring_without_config_gate_uses_workers_and_shared_limiter(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    original_create = runner.create_chat_provider
    provider_kwargs: list[dict] = []

    def spy_create(config, **kwargs):
        provider_kwargs.append(kwargs)
        return original_create(config, **kwargs)

    monkeypatch.setattr(runner, "create_chat_provider", spy_create)

    original_make = runner._make_mem0_backend
    backend_gates: list[object] = []

    def spy_make(config, scenario_id, **kwargs):
        backend_gates.append(kwargs.get("generation_gate"))
        return original_make(config, scenario_id, **kwargs)

    monkeypatch.setattr(runner, "_make_mem0_backend", spy_make)

    config = _mem0_runner_config(tmp_path, gated=True, workers=2)
    runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "mem0_oss")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True

    # Backends share one counting-only unlimited extraction gate
    # (metering without a concurrency cap); agent providers get no
    # generation semaphore, and the shared quota limiter (provider
    # RPM/TPM) is the one shared instance.
    assert backend_gates
    gate = backend_gates[0]
    assert gate is not None
    assert gate.concurrency is None
    assert all(seen is gate for seen in backend_gates)
    assert provider_kwargs
    limiters = {id(kwargs.get("quota_limiter")) for kwargs in provider_kwargs}
    for kwargs in provider_kwargs:
        assert kwargs.get("generation_semaphore") is None
        assert kwargs.get("quota_limiter") is not None
    assert len(limiters) == 1
