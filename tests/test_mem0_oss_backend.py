"""Offline unit tests for the mem0_oss backend (plan §7.1, §7.2).

No network, no real mem0ai: a recording FakeMemory is injected through the
``memory_factory`` seam. The production factory is exercised only in the
negative install/version tests (§7.1.9), which never reach a live call.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import mem0_oss_backend as mob  # noqa: E402
from harness import run_retention  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402

MINI = ROOT / "examples" / "mini-15-rounds"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"

from tools import run_session_baselines as runner  # noqa: E402


def valid_raw() -> dict:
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
            "max_add_calls_per_probe": 240,
            "max_add_calls_per_run": 2000,
            "timeout_s": 300,
            "add_max_retries": 0,
            "search_max_retries": 2,
        },
    }


def resolved(raw: dict | None = None) -> mob.ResolvedMem0Config:
    return mob.validate_mem0_config(
        raw or valid_raw(), run_base_url="https://api.meta.ai/v1"
    )


class FakeMemory:
    """Recording stand-in for mem0.Memory (add/search/close only)."""

    def __init__(self, script: dict | None = None) -> None:
        script = script or {}
        self.add_calls: list[dict] = []
        self.search_calls: list[dict] = []
        self.closed = False
        self._add_errors = list(script.get("add_errors") or ())
        self._search_errors = list(script.get("search_errors") or ())
        self._search_results = list(script.get("search_results") or ())

    def add(self, messages, **kwargs):
        self.add_calls.append({"messages": messages, "kwargs": dict(kwargs)})
        if self._add_errors:
            raise self._add_errors.pop(0)
        return {"results": []}

    def search(self, query, **kwargs):
        self.search_calls.append({"query": query, "kwargs": dict(kwargs)})
        if self._search_errors:
            raise self._search_errors.pop(0)
        results = list(self._search_results)
        # Emulate mem0 2.2.1: search(rerank=True) calls memory.reranker.rerank
        # internally and swallows its exceptions (spike 0.5).
        reranker = getattr(self, "reranker", None)
        if kwargs.get("rerank") and reranker is not None and results:
            try:
                results = reranker.rerank(query, results, kwargs.get("top_k"))
            except Exception:
                pass
        return {"results": results}

    def close(self) -> None:
        self.closed = True


def make_backend(
    tmp_path,
    probe_id="P1",
    *,
    script=None,
    raw=None,
    run_token="tok12345",
    factory_log=None,
    sleep_fn=None,
):
    fake = FakeMemory(script)
    factory_calls: list[dict] = []

    def factory(cfg):
        factory_calls.append(cfg)
        if factory_log is not None:
            factory_log.append(fake)
        return fake

    backend = mob.Mem0OssBackend(
        resolved(raw),
        probe_id=probe_id,
        workdir=tmp_path,
        budget_tokens=4096,
        top_k=8,
        memory_factory=factory,
        run_token=run_token,
        sleep_fn=sleep_fn or (lambda _s: None),
    )
    return backend, fake, factory_calls


def mini_messages(probe_id: str) -> list[dict]:
    sessions = sab.load_json(MINI / "sessions.json")
    scenario = sab.session_scenario(sessions, "LF")
    return sab.probe_messages(scenario, probe_id)


# ---------------------------------------------------------------------------
# §7.1.1 render
# ---------------------------------------------------------------------------


def test_render_dialogue_only_drops_tool_call_and_result():
    # New dialogue-only semantics (user-directed simplification, replacing
    # the old Appendix-A expectation that pinned a [tool_call]/[tool_result]
    # turn): memory receives only meaningful dialogue, so the tool-only
    # assistant message and its tool result produce no turns at all.
    rnd = [
        {
            "role": "user",
            "content": "We are planning the Lumen Freight rollout. Initial deployment window: 2026-07-10. Owner: Ava Chen. Budget: 120000 USD.",
        },
        {
            "role": "assistant",
            "content": "Noted. The rollout is scheduled for 2026-07-10 with Ava Chen as owner and a 120000 USD budget.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_3_0",
                    "type": "function",
                    "function": {"name": "unknown_tool", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_3_0",
            "content": "Ticket LF-101 opened for the rollout planning.",
        },
    ]
    assert mob.render_round(rnd) == [
        {
            "role": "user",
            "content": "We are planning the Lumen Freight rollout. Initial deployment window: 2026-07-10. Owner: Ava Chen. Budget: 120000 USD.",
        },
        {
            "role": "assistant",
            "content": "Noted. The rollout is scheduled for 2026-07-10 with Ava Chen as owner and a 120000 USD budget.",
        },
    ]


def test_render_keeps_assistant_text_verbatim_and_drops_tool_payloads():
    # Replaces the old verbatim-arguments/results expectation: arguments
    # and tool results are no longer sent to mem0 at all. What must stay
    # verbatim under the new semantics is the assistant text itself.
    args = '{"z": 1, "a": "→ café \\"quoted\\"", "arr": [1, 2]}'
    result = '<untrusted_tool_result>{"success": true, "analysis": "naïve — 42"}</untrusted_tool_result>'
    assistant_text = 'trying → café "quoted"'
    rnd = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "vision_analyze", "arguments": args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": result},
    ]
    turns = mob.render_round(rnd)
    assert turns == [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": assistant_text},
    ]
    joined = "\n".join(turn["content"] for turn in turns)
    assert args not in joined
    assert result not in joined
    assert "[tool_call]" not in joined
    assert "[tool_result]" not in joined


def test_render_skips_empty_and_system_and_tool_messages():
    # The orphan tool result used to render as an assistant
    # "[tool_result] ..." turn; under dialogue-only semantics tool
    # messages are skipped entirely, like system/empty messages.
    rnd = [
        {"role": "system", "content": "internal"},
        {"role": "assistant", "content": "   "},
        {"role": "tool", "tool_call_id": "nope", "content": "orphan output"},
        {"role": "user", "content": "  "},
        {"role": "user", "content": "real ask"},
    ]
    assert mob.render_round(rnd) == [
        {"role": "user", "content": "real ask"},
    ]


def test_render_assistant_with_only_tool_calls_produces_no_turn():
    rnd = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "record_x", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "record_y", "arguments": "{}"},
                }
            ],
        },
    ]
    assert mob.render_round(rnd) == [{"role": "user", "content": "go"}]


def test_render_tool_role_message_is_skipped():
    rnd = [
        {"role": "user", "content": "ask"},
        {
            "role": "assistant",
            "content": "working on it",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "record_x", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "tool payload text"},
        {"role": "assistant", "content": "follow-up reply"},
    ]
    turns = mob.render_round(rnd)
    assert turns == [
        {"role": "user", "content": "ask"},
        {"role": "assistant", "content": "working on it"},
        {"role": "assistant", "content": "follow-up reply"},
    ]
    assert all("tool payload text" not in turn["content"] for turn in turns)


def test_render_user_assistant_dialogue_unchanged_verbatim():
    user_text = "  padded user text  "
    assistant_text = "\ta padded assistant reply → café\n"
    rnd = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    assert mob.render_round(rnd) == [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]


def test_render_multiple_assistant_text_pieces_between_calls_keep_order():
    rnd = [
        {"role": "user", "content": "do the thing"},
        {
            "role": "assistant",
            "content": "first piece",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "record_x", "arguments": '{"a": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result one payload"},
        {
            "role": "assistant",
            "content": "second piece",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "record_y", "arguments": '{"b": 2}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "result two payload"},
        {"role": "assistant", "content": "third piece"},
    ]
    turns = mob.render_round(rnd)
    assert turns == [
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "first piece"},
        {"role": "assistant", "content": "second piece"},
        {"role": "assistant", "content": "third piece"},
    ]
    joined = "\n".join(turn["content"] for turn in turns)
    assert "result one payload" not in joined
    assert "result two payload" not in joined
    assert "[tool_call]" not in joined
    assert "[tool_result]" not in joined


# ---------------------------------------------------------------------------
# §7.1.2 segmentation
# ---------------------------------------------------------------------------


def test_mini_p2_rounds_and_pairing(tmp_path):
    msgs = mini_messages("P2")
    rounds = mob.split_rounds(msgs)
    assert len(rounds) == 6
    segs, n_rounds, _ = mob.segment_messages(
        msgs,
        rounds_per_add=1,
        max_messages_per_add=None,
        max_rendered_tokens_per_add=None,
    )
    assert n_rounds == 6
    assert len(segs) == 6
    paired, _, _ = mob.segment_messages(
        msgs,
        rounds_per_add=2,
        max_messages_per_add=None,
        max_rendered_tokens_per_add=None,
    )
    assert len(paired) == 3


def test_segmentation_drops_tool_only_pairs_and_cuts_between_units():
    # Replaces the old "never splits a call/result pair" expectation,
    # which pinned [tool_call] turns paired with [tool_result] turns in
    # one segment. Under dialogue-only semantics those pairs render to
    # nothing: no tool text exists to split or leak. With a message cap
    # active the empty units still count their source messages (user +
    # first empty pair reach the cap of 3, the next empty unit flushes
    # the [user] segment); the remaining empty units form no segment.
    msgs = [{"role": "user", "content": "start"}]
    for i in range(6):
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "t", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": f"result {i} " + "x " * 40,
            }
        )
    segs, _, _ = mob.segment_messages(
        msgs,
        rounds_per_add=1,
        max_messages_per_add=3,
        max_rendered_tokens_per_add=None,
    )
    assert segs == [[{"role": "user", "content": "start"}]]
    for seg in segs:
        for turn in seg:
            assert "[tool_call]" not in turn["content"]
            assert "[tool_result]" not in turn["content"]
            assert "result" not in turn["content"]


def test_segmentation_message_cap_counts_tool_messages_between_text_turns():
    # Pins the preserved aggregate accounting under a message cap: the
    # tool message renders to nothing but still counts its one source
    # message, so the cut falls after the second text turn; rendered
    # segments contain only the dialogue turns, in order.
    msgs = [
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "a1",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "t", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "tool payload"},
        {"role": "assistant", "content": "a2"},
        {"role": "assistant", "content": "a3"},
    ]
    segs, _, _ = mob.segment_messages(
        msgs,
        rounds_per_add=1,
        max_messages_per_add=3,
        max_rendered_tokens_per_add=None,
    )
    assert segs == [
        [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a1"},
        ],
        [
            {"role": "assistant", "content": "a2"},
            {"role": "assistant", "content": "a3"},
        ],
    ]


def test_segmentation_token_cap_cuts_between_text_turns_preserving_order():
    texts = [
        "alpha alpha alpha alpha",
        "bravo bravo bravo bravo",
        "charlie charlie charlie charlie",
        "delta delta delta delta",
    ]
    msgs = [{"role": "user", "content": "start"}] + [
        {"role": "assistant", "content": text} for text in texts
    ]
    segs, _, _ = mob.segment_messages(
        msgs,
        rounds_per_add=1,
        max_messages_per_add=None,
        max_rendered_tokens_per_add=9,
    )
    expected_turns = [{"role": "user", "content": "start"}] + [
        {"role": "assistant", "content": text} for text in texts
    ]
    assert [turn for seg in segs for turn in seg] == expected_turns
    assert len(segs) == 2
    for seg in segs:
        joined = "\n".join(turn["content"] for turn in seg)
        assert sab.token_count(joined) <= 9


# ---------------------------------------------------------------------------
# §7.1.3 isolation
# ---------------------------------------------------------------------------


def test_probe_isolation_scopes_and_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    log: list[FakeMemory] = []
    b1, f1, _ = make_backend(tmp_path, "P1", factory_log=log)
    b2, f2, _ = make_backend(tmp_path, "P2", factory_log=log)
    msgs = mini_messages("P1")
    b1.ingest(msgs)
    b2.ingest(msgs)
    assert f1 is log[0] and f2 is log[1] and f1 is not f2
    kw1 = f1.add_calls[0]["kwargs"]
    kw2 = f2.add_calls[0]["kwargs"]
    assert kw1["user_id"] == "memroi:P1"
    assert kw2["user_id"] == "memroi:P2"
    assert kw1["agent_id"] == kw2["agent_id"] == "mem0_oss"
    assert kw1["run_id"] != kw2["run_id"]
    assert (tmp_path / "P1-tok12345").is_dir()
    assert (tmp_path / "P2-tok12345").is_dir()
    b1.close()
    # Global retention (KEEP_STORE_DEFAULT): the default close keeps
    # the probe store — traces are benchmark evidence, never deleted
    # on success. (Previously this asserted the old on_error default
    # removed P1's store; the policy knob was removed by user decision
    # in favour of the single global constant.)
    assert (tmp_path / "P1-tok12345").exists()
    assert (tmp_path / "P2-tok12345").exists()
    b2.close()
    assert (tmp_path / "P2-tok12345").exists()


def test_close_retains_store_on_error(tmp_path, monkeypatch):
    # Renamed from test_close_keeps_store_on_error: retention is no
    # longer an on_error policy — the global KEEP_STORE_DEFAULT
    # ("always") retains the store on the error path too.
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    backend, fake, _ = make_backend(
        tmp_path, "P1", script={"add_errors": [RuntimeError("boom")]}
    )
    with pytest.raises(mob.MemoryBackendError):
        backend.ingest(mini_messages("P1"))
    backend.close()
    assert (tmp_path / "P1-tok12345").is_dir()


def test_default_close_retains_probe_traces(tmp_path, monkeypatch):
    # Analogue of the ledgermind retention test: default (global)
    # retention — a successful close keeps the probe store untouched.
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    backend, fake, _ = make_backend(tmp_path, "P1")
    backend.ingest(mini_messages("P1"))
    store = tmp_path / "P1-tok12345"
    assert store.is_dir()
    assert run_retention.KEEP_STORE_DEFAULT == "always"
    assert not hasattr(backend, "keep_store")  # no per-instance knob
    # Real mem0 writes its qdrant files under the store; the fake
    # factory does not, so leave a stand-in trace file to prove the
    # default close does not touch store contents.
    (store / "qdrant" / "trace.bin").write_bytes(b"mem0-trace-bytes")
    files_before = {
        str(path.relative_to(store)): path.read_bytes()
        for path in sorted(store.rglob("*"))
        if path.is_file()
    }
    assert files_before == {"qdrant/trace.bin": b"mem0-trace-bytes"}
    backend.close()
    files_after = {
        str(path.relative_to(store)): path.read_bytes()
        for path in sorted(store.rglob("*"))
        if path.is_file()
    }
    assert files_after == files_before  # retained, byte-identical
    assert fake.closed is True  # memory itself is still closed


def test_reset_cleans_only_own_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    b1, _, _ = make_backend(tmp_path, "P1")
    b2, _, _ = make_backend(tmp_path, "P2")
    b1.reset()
    b2.reset()
    marker = tmp_path / "P2-tok12345" / "keep.txt"
    marker.write_text("x", encoding="utf-8")
    b1.reset()
    assert marker.exists()


# ---------------------------------------------------------------------------
# §7.1.4 recall + packer
# ---------------------------------------------------------------------------


def test_recall_packs_whole_records_and_forwards_query(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    big = "word " * 5000
    script = {
        "search_results": [
            {"memory": "alpha fact"},
            {"text": "beta fact"},
            {"memory": "   "},
            {"memory": big},
            {"memory": "gamma fact"},
        ]
    }
    backend, fake, _ = make_backend(tmp_path, "P1", script=script)
    backend.ingest(mini_messages("P1"))
    ctx = backend.recall("the exact retrieval query")
    assert fake.search_calls[0]["query"] == "the exact retrieval query"
    assert fake.search_calls[0]["kwargs"]["filters"]["user_id"] == "memroi:P1"
    assert "alpha fact" in ctx.text
    assert "beta fact" in ctx.text
    assert big not in ctx.text  # whole-record packing: oversized record omitted
    assert "gamma fact" in ctx.text
    assert ctx.item_count == 3
    assert ctx.omitted_count == 1
    assert ctx.tokens <= 4096
    assert ctx.diagnostics["returned_count"] == 4
    assert ctx.diagnostics["backend"] == "mem0_oss"
    assert ctx.diagnostics["deviation"] == mob.MEM0_RENDER_DEVIATION


# ---------------------------------------------------------------------------
# §7.1.6 caps and retries
# ---------------------------------------------------------------------------


def test_probe_add_cap_stops_before_call(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    raw = valid_raw()
    raw["limits"]["max_add_calls_per_probe"] = 2
    backend, fake, _ = make_backend(tmp_path, "P1", raw=raw)
    with pytest.raises(mob.MemoryBackendError):
        backend.ingest(mini_messages("P2"))  # 6 rounds -> 6 segments > cap 2
    assert len(fake.add_calls) == 2


class _HttpError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.status_code = code


def test_search_retries_transient_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    script = {
        "search_errors": [_HttpError(503), _HttpError(503)],
        "search_results": [{"memory": "recovered fact"}],
    }
    backend, fake, _ = make_backend(tmp_path, "P1", script=script)
    backend.ingest(mini_messages("P1"))
    ctx = backend.recall("q")
    assert "recovered fact" in ctx.text
    assert backend.stats()["retried_search_calls"] == 2
    assert len(fake.search_calls) == 3


def test_search_non_transient_fails_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    script = {"search_errors": [_HttpError(400)]}
    backend, fake, _ = make_backend(tmp_path, "P1", script=script)
    backend.ingest(mini_messages("P1"))
    with pytest.raises(mob.MemoryBackendError):
        backend.recall("q")
    assert len(fake.search_calls) == 1
    assert backend.stats()["retried_search_calls"] == 0


def test_add_not_retried_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    backend, fake, _ = make_backend(
        tmp_path, "P1", script={"add_errors": [_HttpError(503)]}
    )
    with pytest.raises(mob.MemoryBackendError):
        backend.ingest(mini_messages("P1"))
    assert len(fake.add_calls) == 1


def test_reranker_error_becomes_memory_error(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    raw = valid_raw()
    raw["reranker"] = {
        "mode": "vllm_http",
        "base_url": "http://127.0.0.1:8768",
        "model": "Qwen/Qwen3-Reranker-0.6B",
    }

    class FailingReranker:
        error = RuntimeError("rerank down")

        def rerank(self, query, documents, top_k=None):
            raise self.error

    fake = FakeMemory({"search_results": [{"memory": "fact"}]})

    def factory(_cfg):
        fake.reranker = FailingReranker()
        return fake

    backend = mob.Mem0OssBackend(
        resolved(raw),
        probe_id="P1",
        workdir=tmp_path,
        budget_tokens=4096,
        top_k=8,
        memory_factory=factory,
        run_token="tok12345",
        sleep_fn=lambda _s: None,
    )
    backend.ingest(mini_messages("P1"))
    with pytest.raises(mob.MemoryBackendError):
        backend.recall("q")


def test_vllm_reranker_maps_response_via_fake_opener():
    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.1},
                    ]
                }
            ).encode()

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        seen["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    reranker = mob.VllmHttpReranker(
        base_url="http://127.0.0.1:8768/",
        model="Qwen/Qwen3-Reranker-0.6B",
        timeout_s=12,
        opener=opener,
    )
    out = reranker.rerank("query", [{"memory": "doc zero"}, {"memory": "doc one"}], 5)
    assert seen["url"] == "http://127.0.0.1:8768/rerank"
    assert seen["timeout"] == 12
    assert seen["payload"]["documents"] == ["doc zero", "doc one"]
    assert seen["payload"]["top_n"] == 5
    assert [d["memory"] for d in out] == ["doc one", "doc zero"]
    assert out[0]["rerank_score"] == 0.9
    assert reranker.error is None


def test_vllm_reranker_records_http_error():
    def opener(request, timeout=None):
        raise OSError("connection refused")

    reranker = mob.VllmHttpReranker(
        base_url="http://127.0.0.1:8768", model="m", opener=opener
    )
    with pytest.raises(OSError):
        reranker.rerank("q", [{"memory": "d"}])
    assert isinstance(reranker.error, OSError)


# ---------------------------------------------------------------------------
# §7.1.7 config validation
# ---------------------------------------------------------------------------


def test_config_llm_base_url_inherits_run_value():
    cfg = mob.validate_mem0_config(valid_raw(), run_base_url="https://api.meta.ai/v1")
    assert cfg.llm_base_url == "https://api.meta.ai/v1"


def test_config_temperature_above_02_rejected():
    raw = valid_raw()
    raw["llm"]["temperature"] = 0.3
    with pytest.raises(sab.SessionActionError):
        mob.validate_mem0_config(raw, run_base_url="https://api.meta.ai/v1")


def test_config_placeholder_rejected():
    raw = valid_raw()
    raw["embedder"]["base_url"] = "<LOCAL_EMBEDDER_BASE_URL>"
    with pytest.raises(sab.SessionActionError):
        mob.validate_mem0_config(raw, run_base_url="https://api.meta.ai/v1")


def test_config_unknown_key_rejected():
    raw = valid_raw()
    raw["llm"]["surprise"] = 1
    with pytest.raises(sab.SessionActionError):
        mob.validate_mem0_config(raw, run_base_url="https://api.meta.ai/v1")


def test_config_fixed_store_path_rejected():
    raw = valid_raw()
    raw["vector_store"]["path"] = "/tmp/shared"
    with pytest.raises(sab.SessionActionError):
        mob.validate_mem0_config(raw, run_base_url="https://api.meta.ai/v1")


def test_battle_template_config_validates():
    raw = sab.load_json(ROOT / "configs" / "mem0_oss.json")
    cfg = mob.validate_mem0_config(raw, run_base_url="https://api.meta.ai/v1")
    assert cfg.embedder_model == "nemotron-3-embed-1b-bf16"
    assert cfg.embedder_dimensions == 2048
    assert cfg.reranker_mode == "vllm_http"
    assert cfg.max_rendered_benchmark_tokens_per_add == 3500
    assert cfg.llm_temperature == 0.0


# ---------------------------------------------------------------------------
# §7.1.8 digest redaction
# ---------------------------------------------------------------------------


def test_digest_never_contains_secret_value(tmp_path, monkeypatch):
    secret = "sk-DO-NOT-LEAK-12345"
    monkeypatch.setenv("TEST_LLM_KEY", secret)
    cfg = resolved()
    redacted = cfg.redacted_dict()
    blob = json.dumps(redacted)
    assert secret not in blob
    digest1 = sab.digest_json(redacted)
    monkeypatch.setenv("TEST_LLM_KEY", "sk-other-value")
    assert sab.digest_json(resolved().redacted_dict()) == digest1
    # The live mem0-config dict does carry the key in memory only.
    backend, _, factory_calls = make_backend(tmp_path, "P1")
    backend.prepare()
    assert factory_calls[0]["llm"]["config"]["api_key"] == "sk-other-value"
    assert secret not in json.dumps(factory_calls[0]["embedder"])
    backend.close()


# ---------------------------------------------------------------------------
# §7.1.9 no package / wrong version
# ---------------------------------------------------------------------------


def test_import_without_mem0_package_succeeds():
    assert mob.MEM0AI_PIN == "2.2.1"
    assert "mem0" not in sys.modules or sys.modules.get("mem0") is not None


def test_production_factory_rejects_wrong_version(monkeypatch):
    monkeypatch.setattr(mob.importlib.metadata, "version", lambda _n: "9.9.9")
    cfg = resolved()
    with pytest.raises(sab.SessionActionError) as excinfo:
        mob._production_factory({}, cfg, reranker=None)
    message = str(excinfo.value)
    assert "mem0ai==2.2.1" in message
    assert "9.9.9" in message


def test_production_factory_missing_package_hint(monkeypatch):
    def missing(_name):
        raise mob.importlib.metadata.PackageNotFoundError("mem0ai")

    monkeypatch.setattr(mob.importlib.metadata, "version", missing)
    with pytest.raises(sab.SessionActionError) as excinfo:
        mob._production_factory({}, resolved(), reranker=None)
    assert ".[mem0]" in str(excinfo.value)


# ---------------------------------------------------------------------------
# §7.1.5 runner-level memory_error isolation
# ---------------------------------------------------------------------------


def _mem0_runner_config(tmp_path: Path, factory) -> dict:
    config = runner.load_config(MINI_CONFIG)
    # The shipped mini.json is a live all-arms config; these tests drive
    # the offline recording-mock contour with a fake memory factory, so
    # trim it back to the offline base in memory (the factory seam below
    # is what licenses the mem0_oss arm offline).
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    config.pop("_ledgermind_config", None)
    config["ledgermind_file"] = None
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind_hook_sha256"] = ""
    config["ledgermind_core_sha256"] = ""
    config["ledgermind"] = {}
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["mem0_oss"]
    config["_mem0_config"] = resolved()
    config["_mem0_memory_factory"] = factory
    runner.validate_config(config)
    return config


def _read_runner_bundle(out_dir: Path, name: str, arm: str) -> dict:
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


def test_runner_memory_error_isolated_per_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")

    def factory(_cfg):
        return FakeMemory({"add_errors": [RuntimeError("HTTP 503")]})

    config = _mem0_runner_config(tmp_path, factory)
    runner.run(config)
    bundle = _read_runner_bundle(tmp_path, config["name"], "mem0_oss")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    assert len(bundle["probes"]) == 3
    for row in bundle["probes"]:
        assert row["status"] == "memory_error"
        assert row["evaluation"]["success"] is False
    assert bundle["calls"] == []
    extraction = bundle["metrics"]["memory_extraction"]
    assert extraction["add_calls"] == 0
    assert extraction["status"] == "calls_counted_tokens_unmetered"
    assert bundle["metrics"]["costs"]["memory_cost_status"] == (
        "unmetered_calls_capped"
    )


def test_runner_memory_error_only_on_failing_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    created: list[FakeMemory] = []

    def factory(_cfg):
        fake = FakeMemory()
        if len(created) == 1:  # second probe (P2) fails at ingest
            fake._add_errors = [RuntimeError("HTTP 503")]
        created.append(fake)
        return fake

    config = _mem0_runner_config(tmp_path, factory)
    runner.run(config)
    bundle = _read_runner_bundle(tmp_path, config["name"], "mem0_oss")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    by_id = {row["probe_id"]: row for row in bundle["probes"]}
    assert by_id["P2"]["status"] == "memory_error"
    assert by_id["P1"]["status"] != "memory_error"
    assert by_id["P3"]["status"] != "memory_error"
    assert bundle["metrics"]["memory_extraction"]["add_calls"] >= 3


# ---------------------------------------------------------------------------
# §7.1.7 runner sidecar + §7.1.10 legacy surface
# ---------------------------------------------------------------------------


def _scenario_dict(tmp_path: Path, **extra) -> Path:
    scenario = {
        "schema_version": 1,
        "name": "mem0-sidecar-test",
        "out_dir": str(tmp_path / "out"),
        "corpus": "examples/mini-15-rounds/corpus.json",
        "sessions": "examples/mini-15-rounds/sessions.json",
        "rubric": "examples/mini-15-rounds/rubric.json",
        "mode": "live",
        "allow_live": True,
        "judge_enabled": True,
        "model": "muse-ember-1.1",
        "budget_cap_usd": 1.0,
        "reasoning_effort": "low",
        "arms": ["mem0_oss"],
        "workers": 1,
        "generation_concurrency": 50,
    }
    scenario.update(extra)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    return path


def test_sidecar_resolves_next_to_scenario(tmp_path):
    (tmp_path / "mem0conf.json").write_text(json.dumps(valid_raw()), encoding="utf-8")
    config = runner.load_config(_scenario_dict(tmp_path, mem0_file="mem0conf.json"))
    assert config["_mem0_config"] is not None
    assert config["mem0_file_sha256"] == sab.digest_file(tmp_path / "mem0conf.json")
    assert config["mem0_config_digest"].startswith("sha256:")
    assert config["mem0"]["reranker_mode"] == "off"
    assert config["mem0"]["ingest"]["max_rendered_benchmark_tokens_per_add"] == 3500


def test_sidecar_missing_file_raises(tmp_path):
    with pytest.raises(sab.SessionActionError):
        runner.load_config(_scenario_dict(tmp_path, mem0_file="absent.json"))


def test_arm_without_mem0_file_rejected_at_load(tmp_path):
    with pytest.raises(sab.SessionActionError):
        runner.load_config(_scenario_dict(tmp_path))


def test_offline_mem0_without_factory_rejected(tmp_path):
    (tmp_path / "mem0conf.json").write_text(json.dumps(valid_raw()), encoding="utf-8")
    with pytest.raises(sab.SessionActionError):
        runner.load_config(
            _scenario_dict(tmp_path, mem0_file="mem0conf.json", mode="offline")
        )


def test_load_config_baselines_has_no_mem0_config():
    # The shipped mini.json now carries mem0_file; all-baselines.json is
    # the canonical shipped config without one.
    config = runner.load_config(ROOT / "configs" / "scenarios" / "all-baselines.json")
    assert "_mem0_config" not in config
    assert config["mem0_file"] is None
    assert config["mem0_file_sha256"] == ""


def test_defaults_keep_legacy_arms():
    assert "mem0_oss" in runner.VALID_ARMS
    assert runner.DEFAULTS["arms"] == list(runner.LEGACY_ARMS)
    assert runner.LEGACY_ARMS == ("no_memory", "raw_history", "sqlite_fts5")


# ---------------------------------------------------------------------------
# §7.2 live gate (opt-in)
# ---------------------------------------------------------------------------


@pytest.mark.live_mem0
@pytest.mark.skipif(
    os.environ.get("MEMROI_MEM0_LIVE") != "1"
    or not os.environ.get("MEMROI_MEM0_CONFIG"),
    reason="live mem0 checks require MEMROI_MEM0_LIVE=1 and MEMROI_MEM0_CONFIG",
)
def test_live_mini_mem0_recall_nonempty(tmp_path):
    # Go through the runner config path so ensure_api_key resolves the LLM
    # credential exactly as in live runs (env or provider token file).
    raw = sab.load_json(Path(os.environ["MEMROI_MEM0_CONFIG"]))
    assert raw.get("schema_version") == 1
    live_config = runner.load_config(ROOT / "configs" / "scenarios" / "mini.json")
    runner.ensure_api_key(live_config)
    cfg = live_config["_mem0_config"]
    corpus = sab.load_json(MINI / "corpus.json")
    entry = next(iter(sab.iter_corpus_probes(corpus)))
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    backend = mob.Mem0OssBackend(
        cfg, probe_id="P1", workdir=tmp_path, budget_tokens=4096, top_k=8
    )
    try:
        backend.ingest(mini_messages("P1"))
        ctx = backend.recall(sab.retrieval_query(task))
        assert ctx.item_count > 0
        assert ctx.tokens <= 4096
        assert backend.stats()["add_calls"] >= 1
    finally:
        backend.close()
