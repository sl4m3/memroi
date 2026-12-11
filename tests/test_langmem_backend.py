"""Offline tests for the LangMem arm (``langmem``).

Three layers, none of which touch the network:

* unit tests with a recording fake engine injected through the
  ``engine_factory`` seam (no langmem install needed);
* integration tests that wire the *real* ``langmem`` background manager
  and ``InMemoryStore`` exactly like the production engine, with a fake
  LangChain chat model and fake embeddings (skipped when the
  ``langmem`` extra is not installed);
* runner tests driving the offline recording-mock contour end to end.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import langmem_backend as lmb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetExceeded,
    BudgetGuard,
    GenerationGate,
)
from tools import run_session_baselines as runner  # noqa: E402

MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
SHIPPED = ROOT / "configs" / "langmem.json"


def valid_raw() -> dict:
    return {
        "schema_version": 1,
        "llm": {
            "model": "muse-ember-1.1",
            "base_url": None,
            "api_key_env": "TEST_LLM_KEY",
            "api_key_token_file": None,
        },
        "embedder": {
            "base_url": "http://127.0.0.1:8766/v1",
            "model": "nemotron-3-embed-1b-bf16",
            "dimensions": 8,
            "api_key_env": "TEST_EMB_KEY",
            "api_key_token_file": None,
        },
        "limits": {
            "max_manager_calls_per_family": 240,
            "max_manager_calls_per_run": 2000,
            "timeout_s": 300,
            "manager_max_retries": 0,
            "search_max_retries": 2,
        },
    }


def resolved(**overrides: Any) -> lmb.ResolvedLangMemConfig:
    import dataclasses

    cfg = lmb.validate_langmem_config(
        valid_raw(), run_base_url="https://api.example/v1"
    )
    return dataclasses.replace(cfg, **overrides) if overrides else cfg


class FakeEngine:
    """Records every manager turn; search returns stored texts in order."""

    def __init__(self) -> None:
        self.turns: list[list[dict[str, Any]]] = []
        self.searches: list[str] = []
        self.process_errors: list[BaseException | None] = []
        self.search_errors: list[BaseException | None] = []
        self.memories: list[str] = []
        self.closed = False

    def process_turn(self, messages):
        if self.process_errors:
            error = self.process_errors.pop(0)
            if error is not None:
                raise error
        self.turns.append(messages)
        for message in messages:
            if message["role"] == "user":
                self.memories.append(f"user said: {message['content']}")

    def search(self, query):
        if self.search_errors:
            error = self.search_errors.pop(0)
            if error is not None:
                raise error
        self.searches.append(query)
        return [{"kind": "Memory", "content": {"content": m}} for m in self.memories]

    def close(self):
        self.closed = True


def make_backend(engine: FakeEngine | None = None, **kwargs: Any) -> lmb.LangMemBackend:
    engine = engine or FakeEngine()
    return lmb.LangMemBackend(
        kwargs.pop("config", resolved()),
        scenario_id=kwargs.pop("scenario_id", "S1"),
        budget_tokens=kwargs.pop("budget_tokens", 4096),
        engine_factory=lambda _cfg, _meter: engine,
        sleep=lambda _s: None,
        **kwargs,
    )


ROUND = [
    {"role": "system", "content": "you are codex"},
    {"role": "user", "content": "set the port to 8080", "timestamp": 1_700_000_000},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "shell", "arguments": '{"cmd":  "ls -la"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "a.txt b.txt"},
    {"role": "assistant", "content": "Port set to 8080."},
]


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_shipped_config_validates_and_inherits_run_settings():
    raw = json.loads(SHIPPED.read_text(encoding="utf-8"))
    cfg = lmb.validate_langmem_config(raw, run_base_url="https://api.example/v1")
    assert cfg.llm_base_url == "https://api.example/v1"
    assert cfg.llm_model == "muse-ember-1.1"
    assert cfg.embedder_model == "nemotron-3-embed-1b-bf16"
    assert cfg.embedder_dimensions == 2048
    assert cfg.llm_api_key_env == "MODEL_API_KEY"
    # The embedder base and token file come from the same env pattern as
    # every other arm; no secret value is in the template.
    assert "${" not in cfg.embedder_base_url
    assert "inference.token" in str(cfg.embedder_api_key_token_file)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.update(extra=1), "unknown keys in top level"),
        (lambda r: r.update(schema_version=2), "schema_version"),
        (lambda r: r["llm"].update(temperature=0.5), "unknown keys in llm"),
        (lambda r: r["embedder"].update(dimensions=0), "embedder.dimensions"),
        (lambda r: r["embedder"].update(model="<model>"), "placeholder"),
        (lambda r: r["limits"].update(timeout_s=0), "timeout_s"),
        (lambda r: r["limits"].update(max_manager_calls_per_run=0), "per_run"),
    ],
)
def test_config_rejects_bad_templates(mutate, message):
    raw = valid_raw()
    mutate(raw)
    with pytest.raises(sab.SessionActionError, match=message):
        lmb.validate_langmem_config(raw, run_base_url="https://api.example/v1")


def test_config_needs_a_base_url():
    with pytest.raises(sab.SessionActionError, match="base_url"):
        lmb.validate_langmem_config(valid_raw(), run_base_url=None)


def test_redacted_dict_holds_references_never_values(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-secret-value")
    blob = json.dumps(resolved().redacted_dict())
    assert "sk-secret-value" not in blob
    assert "TEST_LLM_KEY" in blob
    assert '"enable_deletes": false' in blob


def test_resolve_secret_env_then_file(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    token = tmp_path / "token"
    token.write_text("from-file\n", encoding="utf-8")
    assert lmb.resolve_secret("TEST_LLM_KEY", str(token), "llm") == "from-file"
    monkeypatch.setenv("TEST_LLM_KEY", "from-env")
    assert lmb.resolve_secret("TEST_LLM_KEY", str(token), "llm") == "from-env"
    monkeypatch.delenv("TEST_LLM_KEY")
    with pytest.raises(sab.SessionActionError, match="not available"):
        lmb.resolve_secret("TEST_LLM_KEY", None, "llm")


# ---------------------------------------------------------------------------
# turn rendering
# ---------------------------------------------------------------------------


def test_openai_turn_keeps_chat_fields_verbatim():
    messages, counts = lmb.openai_turn(ROUND)
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert "timestamp" not in messages[0]
    # Tool-call arguments are the source string, byte for byte.
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd":  "ls -la"}'
    assert messages[2] == {
        "role": "tool",
        "content": "a.txt b.txt",
        "tool_call_id": "call_1",
    }
    assert counts.system_dropped == 1
    assert counts.tool_calls == 1 and counts.tool_results == 1
    assert counts.messages_fed == 4


def test_openai_turn_drops_unexpressible_messages():
    messages, counts = lmb.openai_turn(
        [
            {"role": "assistant", "content": "   "},
            {"role": "tool", "content": "orphan"},
            {"role": "user", "content": ""},
        ]
    )
    assert messages == []
    assert counts.tool_results_without_id == 1
    assert counts.empty_dropped == 2


# ---------------------------------------------------------------------------
# backend
# ---------------------------------------------------------------------------


def test_ingest_is_one_manager_call_per_record_in_order():
    engine = FakeEngine()
    backend = make_backend(engine)
    segments = [
        {"round_id": "r1", "messages": ROUND, "part": None},
        {"round_id": "r2", "messages": [{"role": "system", "content": "x"}]},
        {"round_id": "r3", "messages": [{"role": "user", "content": "second"}]},
    ]
    assert backend.ingest_rounds(segments) == {"records_submitted": 2}
    assert len(engine.turns) == 2
    assert engine.turns[1] == [{"role": "user", "content": "second"}]
    stats = backend.stats()
    assert stats["manager_calls"] == 2
    assert stats["empty_records"] == 1
    assert stats["system_dropped"] == 2
    assert stats["tool_calls_fed"] == 1
    assert lmb.expected_manager_calls(segments) == 2


def test_recall_injects_memory_texts_in_rank_order_within_budget():
    engine = FakeEngine()
    engine.memories = ["alpha fact", "beta fact " * 50, "gamma fact"]
    backend = make_backend(engine, budget_tokens=60)
    memory = backend.recall("what port?")
    assert engine.searches == ["what port?"]
    assert memory.chunks[0] == "alpha fact"
    assert "beta fact" not in memory.text  # too big for the budget: omitted whole
    assert memory.chunks[-1] == "gamma fact"
    assert memory.omitted_count == 1
    assert memory.tokens <= 60
    assert memory.diagnostics["search_limit"] == lmb.LANGMEM_SEARCH_LIMIT
    assert memory.diagnostics["returned_count"] == 3


def test_memory_text_renders_custom_schemas_as_json():
    assert lmb.memory_text({"kind": "Memory", "content": {"content": "x"}}) == "x"
    assert (
        lmb.memory_text({"kind": "Other", "content": {"b": 1, "a": 2}})
        == '{"a": 2, "b": 1}'
    )


def test_manager_failure_raises_memory_backend_error_without_retry():
    engine = FakeEngine()
    engine.process_errors = [RuntimeError("HTTP 503 service unavailable")]
    backend = make_backend(engine)
    with pytest.raises(MemoryBackendError, match="manager failed"):
        backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    assert backend.stats()["error"].startswith("RuntimeError")


def test_manager_retries_transient_errors_when_configured():
    engine = FakeEngine()
    engine.process_errors = [RuntimeError("429 Too Many Requests")]
    backend = make_backend(engine, config=resolved(manager_max_retries=1))
    backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    assert backend.stats()["retried_manager_calls"] == 1
    assert len(engine.turns) == 1


def test_search_retries_then_fails():
    engine = FakeEngine()
    engine.search_errors = [TimeoutError("timed out"), TimeoutError("timed out")]
    backend = make_backend(engine, config=resolved(search_max_retries=1))
    with pytest.raises(MemoryBackendError, match="search failed"):
        backend.recall("q")
    assert backend.stats()["retried_search_calls"] == 1


def test_family_and_run_caps():
    backend = make_backend(config=resolved(max_manager_calls_per_family=1))
    backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    with pytest.raises(MemoryBackendError, match="per_family"):
        backend.ingest_rounds([{"round_id": "r2", "messages": ROUND}])
    assert backend.stats()["cap_exceeded"] is True

    counter = {"manager_calls": 0}
    lock = threading.Lock()
    cfg = resolved(max_manager_calls_per_run=1)
    first = make_backend(config=cfg, run_counter=counter, run_lock=lock)
    second = make_backend(config=cfg, run_counter=counter, run_lock=lock)
    first.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    with pytest.raises(MemoryBackendError, match="per_run"):
        second.ingest_rounds([{"round_id": "r1", "messages": ROUND}])


def test_stats_delta_and_close():
    engine = FakeEngine()
    backend = make_backend(engine)
    backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    before = backend.stats()
    backend.ingest_rounds([{"round_id": "r2", "messages": ROUND}])
    backend.recall("q")
    delta = backend.stats_delta(before)
    assert delta["manager_calls"] == 1
    assert delta["search_calls"] == 1
    backend.close()
    assert engine.closed is True


# ---------------------------------------------------------------------------
# metering
# ---------------------------------------------------------------------------


class _Result:
    def __init__(self, usage=None, llm_output=None):
        message = type("M", (), {"usage_metadata": usage})()
        self.generations = [type("G", (), {"message": message})()]
        self.llm_output = llm_output


def test_usage_from_chat_result_prefers_usage_metadata():
    result = _Result(
        usage={
            "input_tokens": 100,
            "output_tokens": 7,
            "input_token_details": {"cache_read": 40},
        }
    )
    assert lmb.usage_from_chat_result(result) == (100, 7, 40)
    fallback = _Result(
        usage=None,
        llm_output={
            "token_usage": {
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 2},
            }
        },
    )
    assert lmb.usage_from_chat_result(fallback) == (9, 3, 2)


def _gate(max_calls: int = 100) -> GenerationGate:
    return GenerationGate(
        semaphore=threading.BoundedSemaphore(2),
        limiter=None,
        guard=BudgetGuard(max_calls=max_calls, budget_cap_usd=0.0),
        input_rate=1.0,
        cached_input_rate=0.5,
        output_rate=2.0,
    )


def test_meter_reserves_and_settles_on_the_arm_guard():
    gate = _gate()
    settled: list[tuple] = []
    meter = lmb.ManagerMeter(gate, settle_hook=lambda *row: settled.append(row))
    result = _Result(
        usage={
            "input_tokens": 1_000_000,
            "output_tokens": 1_000_000,
            "input_token_details": {"cache_read": 0},
        }
    )
    assert meter.run(["hi"], lambda: result) is result
    assert gate.guard.calls == 1
    assert settled[0][:3] == (1_000_000, 1_000_000, 0)
    assert settled[0][3] == pytest.approx(3.0)
    assert settled[0][4:] == (False, False)
    assert gate.guard.spent_usd == pytest.approx(3.0)


def test_meter_failure_keeps_the_reserved_slot_and_settles_zero():
    gate = _gate()
    meter = lmb.ManagerMeter(gate)

    def boom():
        raise RuntimeError("HTTP 500")

    with pytest.raises(RuntimeError):
        meter.run(["hi"], boom)
    assert gate.guard.calls == 1
    assert gate.guard.spent_usd == 0.0


def test_meter_respects_the_guard_call_cap():
    gate = _gate(max_calls=1)
    meter = lmb.ManagerMeter(gate)
    meter.run(["a"], lambda: _Result(usage={"input_tokens": 1, "output_tokens": 1}))
    with pytest.raises(BudgetExceeded):
        meter.run(["b"], lambda: _Result())


def _backend_driving_meter(call) -> lmb.LangMemBackend:
    """Backend whose engine runs every turn through the backend meter."""

    def factory(_cfg, meter):
        engine = FakeEngine()

        def process(messages):
            meter.run(messages, call)
            engine.turns.append(messages)

        engine.process_turn = process
        return engine

    return lmb.LangMemBackend(
        resolved(),
        scenario_id="S1",
        budget_tokens=4096,
        engine_factory=factory,
        generation_gate=_gate(),
        sleep=lambda _s: None,
    )


def test_parsed_metered_generations_complete_the_metering():
    backend = _backend_driving_meter(
        lambda: _Result(
            usage={
                "input_tokens": 120,
                "output_tokens": 12,
                "input_token_details": {"cache_read": 3},
            }
        )
    )
    backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    stats = backend.stats()
    assert stats["extraction_calls"] == 1
    assert stats["extraction_prompt_tokens"] == 120
    assert stats["failed_generations"] == 0
    assert stats["unparsed_generations"] == 0
    assert stats["metering_complete"] is True


def test_failed_generation_leaves_metering_incomplete():
    def boom():
        raise RuntimeError("HTTP 500")

    backend = _backend_driving_meter(boom)
    with pytest.raises(MemoryBackendError, match="manager failed"):
        backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    stats = backend.stats()
    assert stats["failed_generations"] == 1
    assert stats["unparsed_generations"] == 0
    assert stats["metering_complete"] is False


def test_unparsed_generation_leaves_metering_incomplete():
    backend = _backend_driving_meter(lambda: _Result())
    backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    stats = backend.stats()
    assert stats["extraction_calls"] == 1
    assert stats["failed_generations"] == 0
    assert stats["unparsed_generations"] == 1
    assert stats["metering_complete"] is False


def test_production_engine_refuses_a_missing_or_wrong_install(monkeypatch):
    monkeypatch.setattr(lmb, "langmem_installed_version", lambda: "")
    with pytest.raises(sab.SessionActionError, match=r"pip install '\.\[langmem\]'"):
        lmb.production_engine(resolved(), lmb.ManagerMeter(None))
    monkeypatch.setattr(lmb, "langmem_installed_version", lambda: "0.0.1")
    with pytest.raises(sab.SessionActionError, match=lmb.LANGMEM_PIN):
        lmb.production_engine(resolved(), lmb.ManagerMeter(None))


# ---------------------------------------------------------------------------
# real langmem, fake model + embeddings (no network)
# ---------------------------------------------------------------------------


def _real_langmem_fakes():
    pytest.importorskip("langmem")
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class FakeChat(BaseChatModel):
        prompts: list = []

        @property
        def _llm_type(self) -> str:
            return "fake"

        def bind_tools(self, tools, **kwargs):
            return self.bind(tools=tools, **kwargs)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.prompts.append((messages, kwargs))
            number = len(self.prompts)
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "Memory",
                        "args": {"content": f"port is 8080 (note {number})"},
                        "id": f"mem{number}",
                    }
                ],
                usage_metadata={
                    "input_tokens": 120,
                    "output_tokens": 12,
                    "total_tokens": 132,
                },
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    class FakeEmbeddings(Embeddings):
        def _vector(self, text):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            return [byte / 255 for byte in digest[:8]]

        def embed_documents(self, texts):
            return [self._vector(text) for text in texts]

        def embed_query(self, text):
            return self._vector(text)

    return FakeChat, FakeEmbeddings


def test_real_langmem_manager_stores_and_search_reads_back():
    FakeChat, FakeEmbeddings = _real_langmem_fakes()
    gate = _gate()
    chat_cls = lmb.metered_chat_class(FakeChat)
    model = chat_cls(prompts=[])

    def factory(_cfg, meter):
        # Same wiring as production_engine: the backend's meter on the model.
        model._memroi_meter = meter
        return lmb.build_engine(model, FakeEmbeddings(), 8)

    backend = lmb.LangMemBackend(
        resolved(),
        scenario_id="S1",
        budget_tokens=4096,
        engine_factory=factory,
        generation_gate=gate,
    )
    backend.ingest_rounds([{"round_id": "r1", "messages": ROUND}])
    # The manager saw the whole turn, tool call and tool result included,
    # and wrote its extracted memory into the indexed store.
    prompt_messages, kwargs = model.prompts[0]
    rendered = "\n".join(str(m.content) for m in prompt_messages)
    assert "set the port to 8080" in rendered
    assert "a.txt b.txt" in rendered
    assert "timestamp" not in rendered
    assert [tool["function"]["name"] for tool in kwargs["tools"]][0] == "Memory"
    memory = backend.recall("which port?")
    assert memory.chunks == ["port is 8080 (note 1)"]
    assert gate.guard.calls == 1
    stats = backend.stats()
    assert stats["extraction_calls"] == 1
    assert stats["extraction_prompt_tokens"] == 120
    assert stats["extraction_cost_usd"] == pytest.approx((120 + 2 * 12) / 1e6)


def test_manager_defaults_record_effective_values_honestly():
    # Offline guard: these declarations must stay true even where the
    # langmem extra is not installed (the inspect-based test below is
    # skipped there).
    assert lmb.LANGMEM_MANAGER_DEFAULTS["namespace"] == ["memories"]
    assert lmb.LANGMEM_MANAGER_DEFAULTS["enable_updates"] is True
    assert lmb.LANGMEM_MANAGER_DEFAULTS["default_factory"] is None
    assert lmb.LANGMEM_MANAGER_DEFAULTS["default"] is None
    assert "{langgraph_user_id}" in lmb.LANGMEM_RENDER_DEVIATION
    assert "top_k=8 is not applied" in lmb.LANGMEM_RENDER_DEVIATION
    assert "create_memory_manager's shipped default (True)" in (
        lmb.LANGMEM_RENDER_DEVIATION
    )


def test_real_langmem_shipped_manager_defaults_match_the_manifest():
    pytest.importorskip("langmem")
    import inspect

    from langmem import create_memory_manager, create_memory_store_manager

    params = inspect.signature(create_memory_store_manager).parameters
    for key in ("enable_inserts", "enable_deletes", "query_limit", "phases"):
        default = params[key].default
        expected = lmb.LANGMEM_MANAGER_DEFAULTS[key]
        assert (default or []) == expected if key == "phases" else default == expected
    assert params["query_model"].default is None
    assert params["default"].default is None
    assert lmb.LANGMEM_MANAGER_DEFAULTS["default"] is None
    assert params["default_factory"].default is None
    assert lmb.LANGMEM_MANAGER_DEFAULTS["default_factory"] is None
    # The factory's namespace default is the per-user template; this
    # arm passes the background quickstart's fixed ("memories",).
    assert params["namespace"].default == ("memories", "{langgraph_user_id}")
    assert lmb.LANGMEM_NAMESPACE == ("memories",)
    assert lmb.LANGMEM_MANAGER_DEFAULTS["namespace"] == ["memories"]
    # enable_updates is not a factory parameter: the effective value is
    # create_memory_manager's shipped default, which the store manager
    # does not pass or override.
    assert "enable_updates" not in params
    manager_params = inspect.signature(create_memory_manager).parameters
    assert manager_params["enable_updates"].default is True
    assert lmb.LANGMEM_MANAGER_DEFAULTS["enable_updates"] is True
    # The deviation text must keep these distinctions honest.
    assert "{langgraph_user_id}" in lmb.LANGMEM_RENDER_DEVIATION
    assert "top_k=8 is not applied" in lmb.LANGMEM_RENDER_DEVIATION


# ---------------------------------------------------------------------------
# runner (offline recording mock + fake engine)
# ---------------------------------------------------------------------------


def _langmem_runner_config(tmp_path: Path, factory) -> dict:
    config = runner.load_config(MINI_CONFIG)
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    for prefix in ("mem0", "ledgermind", "reme", "hindsight", "cognee"):
        config.pop(f"_{prefix}_config", None)
        for key in list(config):
            if key.startswith(f"{prefix}_file") or key.startswith(f"{prefix}_config"):
                config[key] = None if key.endswith("_file") else ""
        config[prefix] = {}
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["langmem"]
    config["_langmem_config"] = resolved()
    config["langmem_file_sha256"] = "0" * 64
    config["langmem_config_digest"] = sab.digest_json(resolved().redacted_dict())
    config["langmem"] = {"render_deviation": lmb.LANGMEM_RENDER_DEVIATION}
    config["_langmem_engine_factory"] = factory
    runner.validate_config(config)
    return config


def _read_bundle(out_dir: Path, name: str, arm: str) -> dict:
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
    }


def test_runner_offline_requires_the_engine_seam(tmp_path):
    config = _langmem_runner_config(tmp_path, lambda _c, _m: FakeEngine())
    config.pop("_langmem_engine_factory")
    with pytest.raises(sab.SessionActionError, match="_langmem_engine_factory"):
        runner.validate_config(config)
    config["_langmem_engine_factory"] = lambda _c, _m: FakeEngine()
    config.pop("_langmem_config")
    with pytest.raises(sab.SessionActionError, match="langmem_file"):
        runner.validate_config(config)


def test_aggregate_langmem_stats_metering_is_fail_closed():
    config = {"_langmem_config": resolved()}
    complete = runner._aggregate_langmem_stats(
        config,
        [
            {"metering_complete": True, "failed_generations": 0},
            {"metering_complete": True, "unparsed_generations": 0},
        ],
    )
    assert complete["metering_complete"] is True
    assert complete["status"] == "metered_generation_gate"

    incomplete = runner._aggregate_langmem_stats(
        config,
        [
            {"metering_complete": True},
            {
                "metering_complete": False,
                "failed_generations": 2,
                "unparsed_generations": 1,
            },
        ],
    )
    assert incomplete["metering_complete"] is False
    assert incomplete["failed_generations"] == 2
    assert incomplete["unparsed_generations"] == 1

    # A row without the flag at all is incomplete, and so is no row.
    assert runner._aggregate_langmem_stats(config, [{}])["metering_complete"] is False
    assert runner._aggregate_langmem_stats(config, [])["metering_complete"] is False


def test_runner_family_path_ingests_once_and_probes_only_read(tmp_path):
    engines: list[FakeEngine] = []

    def factory(_cfg, _meter):
        engine = FakeEngine()
        engines.append(engine)
        return engine

    config = _langmem_runner_config(tmp_path, factory)
    result = runner.run(config)
    assert "langmem" in str(result)
    bundle = _read_bundle(tmp_path, config["name"], "langmem")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    jobs, _hashes, _derived = runner.build_jobs(config)
    families = runner._scenario_families(jobs, part2_full_round=False)
    assert len(engines) == len(families)
    expected = runner._langmem_expected_calls(families)
    assert sum(len(engine.turns) for engine in engines) == expected
    assert sum(len(engine.searches) for engine in engines) == len(jobs)
    extraction = bundle["metrics"]["memory_extraction"]
    assert extraction["manager_calls"] == expected
    assert extraction["status"] == "metered_generation_gate"
    # The fake engine never drives the meter, so no generation was
    # settled: metering stays incomplete instead of claiming complete.
    assert extraction["metering_complete"] is False
    assert extraction["failed_generations"] == 0
    assert extraction["unparsed_generations"] == 0
    assert bundle["metrics"]["costs"]["memory_cost_status"] == "metered_generation_gate"
    manifest = bundle["manifest"]
    assert manifest["langmem_file_sha256"] == "0" * 64
    continuous = manifest["langmem"]["continuous"]
    assert continuous["expected_manager_calls"] == expected
    assert continuous["calls_per_invoke_reserve"] == 3
    for probe in bundle["probes"]:
        assert probe["status"] != "memory_error"


def test_runner_ingest_failure_poisons_only_later_stages(tmp_path):
    def factory(_cfg, _meter):
        engine = FakeEngine()
        engine.process_errors = [None, RuntimeError("boom")]
        return engine

    config = _langmem_runner_config(tmp_path, factory)
    config["max_calls"] = 10**6
    jobs, hashes, derived = runner.build_jobs(config)
    guard = runner.BudgetGuard(max_calls=10**6, budget_cap_usd=0.0)
    runner.run_arm(config, "langmem", jobs, hashes, derived, guard)
    bundle = _read_bundle(tmp_path, config["name"], "langmem")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    families = runner._scenario_families(jobs, part2_full_round=False)
    first_stage_calls = lmb.expected_manager_calls(
        families[0]["entries"][0]["segments"]
    )
    statuses = [row["status"] for row in bundle["probes"]]
    if first_stage_calls >= 2:
        assert statuses[0] == "memory_error"
    else:
        assert statuses[0] != "memory_error"
    assert "memory_error" in statuses


def test_scenario_config_loads_the_langmem_template():
    config = runner.load_config(ROOT / "configs" / "scenarios" / "all-langmem.json")
    assert config["arms"] == ["langmem"]
    resolved_cfg = config["_langmem_config"]
    assert resolved_cfg.reasoning_effort == config["memory_reasoning_effort"]
    assert resolved_cfg.temperature == config["temperature"]
    assert resolved_cfg.llm_base_url == config["base_url"]
    assert config["langmem"]["search_limit"] == lmb.LANGMEM_SEARCH_LIMIT
    assert config["langmem"]["timestamps_passed"] is False
    assert len(config["langmem_file_sha256"]) == 64
