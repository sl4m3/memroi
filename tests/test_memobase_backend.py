"""Offline tests for the self-hosted Memobase arm (``memobase``).

Nothing here touches docker, the network or a model:

* unit tests of the template, the ChatBlob rendering and the backend
  with a recording fake client and a fake metering proxy;
* server-lifecycle tests with a recording docker runner and a fake
  proxy class (argv, env files, secrets, teardown);
* an SDK test that drives the real ``memobase`` client against an
  ``httpx.MockTransport`` (skipped when the ``memobase`` extra is not
  installed);
* runner tests driving the offline recording-mock contour end to end
  through the ``_memobase_server_factory`` seam.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import memobase_backend as mbb  # noqa: E402
from harness import memobase_server as mbs  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_providers import BudgetGuard  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
SHIPPED = ROOT / "configs" / "memobase.json"
SCENARIO = ROOT / "configs" / "scenarios" / "all-memobase.json"


def valid_raw() -> dict:
    return json.loads(SHIPPED.read_text(encoding="utf-8"))


def resolved(**overrides: Any) -> mbb.ResolvedMemobaseConfig:
    import dataclasses

    raw = valid_raw()
    raw["embedding"]["api_key_token_file"] = None
    cfg = mbb.validate_memobase_config(
        raw, run_base_url="http://upstream.test/v1", run_model="run-model"
    )
    return dataclasses.replace(cfg, **overrides)


class FakeClient:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = state if state is not None else {}
        self.state.setdefault("users", [])
        self.calls: list[tuple] = []
        self.insert_errors: list[BaseException | None] = []
        self.context_errors: list[BaseException | None] = []
        self.flush_errors: list[BaseException | None] = []
        self.context_text = "# Memory\n- user likes tea"
        self.on_flush = None
        self.closed = False

    def add_user(self) -> str:
        uid = f"u{len(self.state['users'])}"
        self.state["users"].append(uid)
        self.calls.append(("add_user", uid))
        return uid

    def insert(self, user_id, messages):
        if self.insert_errors:
            err = self.insert_errors.pop(0)
            if err is not None:
                raise err
        self.calls.append(("insert", user_id, [dict(m) for m in messages]))
        return f"blob{len(self.calls)}"

    def flush(self, user_id):
        if self.flush_errors:
            err = self.flush_errors.pop(0)
            if err is not None:
                raise err
        self.calls.append(("flush", user_id))
        if self.on_flush is not None:
            self.on_flush()

    def context(self, user_id, *, max_token_size, chats):
        if self.context_errors:
            err = self.context_errors.pop(0)
            if err is not None:
                raise err
        self.calls.append(("context", user_id, max_token_size, list(chats)))
        return self.context_text

    def close(self):
        self.closed = True


class FakeProxy:
    """Stands in for MeteringProxy (route counters only)."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.counters = {key: 0 for key in mbb._SETTLED_KEYS}
        self.counters["llm_cost_usd"] = 0.0
        self.embedded = bool(kwargs.get("embedded"))
        self.client_api_key = "dummy-client-key"
        self.base_url = "http://host.docker.internal:9999/v1"
        self.host_base_url = "http://127.0.0.1:9999/v1"
        self.started = self.stopped = False
        self.lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.counters)

    def meter(self, calls: int = 1, cost: float = 0.01) -> None:
        with self.lock:
            self.counters["llm_calls"] += calls
            self.counters["llm_prompt_tokens"] += 100 * calls
            self.counters["llm_completion_tokens"] += 10 * calls
            self.counters["llm_cost_usd"] += cost

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class FakeProxyWithEffort(FakeProxy):
    def __init__(self, *, reasoning_effort: str | None = None, **kwargs: Any) -> None:
        super().__init__(reasoning_effort=reasoning_effort, **kwargs)


def record(round_id: str, *messages: dict) -> dict:
    return {"round_id": round_id, "messages": list(messages), "part": None}


def msg(role: str, content: Any, ts: float | None = 1795341660.0, **extra) -> dict:
    out = {"role": role, "content": content, **extra}
    if ts is not None:
        out["timestamp"] = ts
    return out


def make_backend(client: FakeClient | None = None, **kwargs: Any):
    client = client or FakeClient()
    kwargs.setdefault("budget_tokens", 4096)
    backend = mbb.MemobaseBackend(
        kwargs.pop("config", resolved()),
        scenario_id=kwargs.pop("scenario_id", "s1"),
        client=client,
        sleep=lambda _s: None,
        **kwargs,
    )
    return backend, client


# ---------------------------------------------------------------------------
# template
# ---------------------------------------------------------------------------


def test_shipped_config_validates_and_inherits_run_settings():
    cfg = mbb.validate_memobase_config(
        valid_raw(), run_base_url="http://upstream.test/v1/", run_model="m1"
    )
    assert cfg.llm_model == "m1"
    assert cfg.llm_base_url == "http://upstream.test/v1"
    assert cfg.image.ref.startswith("ghcr.io/memodb-io/memobase:0.0.42@sha256:")
    assert cfg.database.tag == "pg17" and cfg.redis.tag == "7.4"
    assert cfg.sdk_version == mbb.MEMOBASE_SDK_PIN
    assert cfg.embedding_dimensions == 2048
    assert cfg.reasoning_effort is None


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.update(extra=1), "unknown top level"),
        (lambda r: r["image"].update(tag="latest"), "pinned version"),
        (lambda r: r["image"].update(digest="sha256:abc"), "sha256 digest"),
        (lambda r: r["sdk"].update(wheel_sha256="nope"), "wheel_sha256"),
        (lambda r: r["llm"].update(api_key_env=None), "api_key_env"),
        (lambda r: r["embedding"].update(model="<model>"), "placeholder"),
        (lambda r: r["limits"].update(insert_max_retries=-1), "non-negative"),
        (lambda r: r.update(schema_version=2), "schema_version"),
    ],
)
def test_config_rejects_bad_templates(mutate, message):
    raw = valid_raw()
    mutate(raw)
    with pytest.raises(sab.SessionActionError, match=message):
        mbb.validate_memobase_config(raw, run_base_url="http://x/v1", run_model="m")


def test_config_needs_a_model_and_base_url():
    with pytest.raises(sab.SessionActionError, match="llm.base_url"):
        mbb.validate_memobase_config(valid_raw(), run_model="m")
    with pytest.raises(sab.SessionActionError, match="llm.model"):
        mbb.validate_memobase_config(valid_raw(), run_base_url="http://x/v1")


def test_redacted_dict_holds_references_never_values(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "super-secret-value")
    text = json.dumps(resolved(reasoning_effort="minimal").redacted_dict())
    assert "super-secret-value" not in text
    assert "MODEL_API_KEY" in text
    assert '"reasoning_effort": "minimal"' in text


def test_resolve_secret_env_then_file(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("from-file\n", encoding="utf-8")
    monkeypatch.delenv("MB_TEST_KEY", raising=False)
    assert mbb.resolve_secret("MB_TEST_KEY", str(token), "llm") == "from-file"
    monkeypatch.setenv("MB_TEST_KEY", "from-env")
    assert mbb.resolve_secret("MB_TEST_KEY", str(token), "llm") == "from-env"
    monkeypatch.delenv("MB_TEST_KEY")
    with pytest.raises(sab.SessionActionError, match="not available"):
        mbb.resolve_secret("MB_TEST_KEY", None, "llm")


# ---------------------------------------------------------------------------
# ChatBlob rendering
# ---------------------------------------------------------------------------


def test_chat_blob_keeps_user_and_assistant_text_with_real_times():
    messages, counts = mbb.chat_blob_messages(
        [
            msg("system", "you are codex"),
            msg("user", "please fix the build"),
            msg(
                "assistant",
                "",
                tool_calls=[{"id": "c1", "function": {"name": "shell"}}],
            ),
            msg("tool", "exit 0", tool_call_id="c1"),
            msg("assistant", [{"type": "text", "text": "Fixed it."}], ts=None),
        ]
    )
    assert messages == [
        {
            "role": "user",
            "content": "please fix the build",
            "created_at": mbb.iso_ts(1795341660.0),
        },
        {"role": "assistant", "content": "Fixed it."},
    ]
    assert counts.system_dropped == 1
    assert counts.tool_calls_dropped == 1
    assert counts.tool_results_dropped == 1
    assert counts.empty_dropped == 1
    assert counts.timestamps_passed == 1 and counts.timestamps_missing == 1


def test_expected_inserts_skips_records_without_text():
    segments = [
        record("r1", msg("user", "a")),
        record("r2", msg("tool", "only a tool result")),
        record("r3", msg("assistant", "b")),
    ]
    assert mbb.expected_inserts(segments) == 2


def test_fit_context_keeps_whole_leading_lines():
    text = "\n".join(f"- fact number {i} " + "word " * 20 for i in range(200))
    clipped, tokens, was_clipped, dropped = mbb.fit_context(text, 300)
    assert was_clipped and dropped > 0
    assert tokens <= 300
    assert text.startswith(clipped)
    same, _t, was, gone = mbb.fit_context("short", 300)
    assert (same, was, gone) == ("short", False, 0)


# ---------------------------------------------------------------------------
# backend
# ---------------------------------------------------------------------------


def test_ingest_inserts_each_record_in_order_then_flushes_once():
    guard = BudgetGuard(max_calls=100, budget_cap_usd=0.0)
    backend, client = make_backend(guard=guard)
    backend.ingest_rounds(
        [
            record("r1", msg("user", "first"), msg("assistant", "ok")),
            record("r2", msg("tool", "x")),
            record("r3", msg("user", "second")),
        ]
    )
    kinds = [call[0] for call in client.calls]
    assert kinds == ["add_user", "insert", "insert", "flush"]
    assert [m["content"] for m in client.calls[1][2]] == ["first", "ok"]
    assert client.calls[2][2][0]["content"] == "second"
    stats = backend.stats()
    assert stats["inserts"] == 2 and stats["flush_calls"] == 1
    assert stats["empty_records"] == 1 and stats["tool_results_dropped"] == 1
    assert guard.calls == 2


def test_recall_asks_context_with_the_shared_budget_and_no_chats():
    # Default user path (README u.context(...) and the OpenAI patch):
    # no chats, so the probe goal is not sent.
    backend, client = make_backend(budget_tokens=4096)
    memory = backend.recall("Update the deploy script")
    call = client.calls[-1]
    assert call[0] == "context"
    assert call[2] == 4096
    assert call[3] == []
    assert memory.text == client.context_text
    assert memory.item_count == 1 and memory.tokens == sab.token_count(memory.text)
    assert memory.diagnostics["clipped_to_budget"] is False


def test_recall_clips_an_over_budget_prompt_and_counts_it():
    client = FakeClient()
    client.context_text = "\n".join("- " + "fact " * 30 for _ in range(100))
    backend, _ = make_backend(client, budget_tokens=200)
    memory = backend.recall("q")
    assert memory.tokens <= 200
    assert memory.diagnostics["clipped_to_budget"] is True
    assert backend.stats()["context_clipped"] == 1


def test_empty_context_injects_nothing():
    client = FakeClient()
    client.context_text = ""
    backend, _ = make_backend(client)
    memory = backend.recall("q")
    assert memory.text == "" and memory.tokens == 0 and memory.item_count == 0


def test_transient_insert_errors_retry_then_permanent_errors_raise():
    client = FakeClient()
    client.insert_errors = [RuntimeError("503 Service Unavailable"), None]
    backend, _ = make_backend(client)
    backend.ingest_rounds([record("r1", msg("user", "a"))])
    assert backend.stats()["retried_inserts"] == 1
    client.insert_errors = [ValueError("schema mismatch")]
    with pytest.raises(MemoryBackendError, match="insert of record r2"):
        backend.ingest_rounds([record("r2", msg("user", "b"))])
    assert "schema mismatch" in backend.stats()["error"]


def test_flush_failure_raises_and_still_settles():
    proxy = FakeProxy()
    client = FakeClient()
    client.flush_errors = [RuntimeError("extraction failed")]
    client.on_flush = lambda: proxy.meter(2)
    guard = BudgetGuard(max_calls=100, budget_cap_usd=0.0)
    backend, _ = make_backend(client, guard=guard, proxy_snapshot=proxy.snapshot)
    proxy.meter(1, cost=0.5)  # spend metered during the inserts
    with pytest.raises(MemoryBackendError, match="flush"):
        backend.ingest_rounds([record("r1", msg("user", "a"))])
    assert backend.stats()["extraction_calls"] == 1
    assert guard.spent_usd == pytest.approx(0.5)


def test_settle_books_route_spend_into_the_guard_telescopically():
    proxy = FakeProxy()
    counter: dict[str, Any] = {}
    lock = threading.Lock()
    guard = BudgetGuard(max_calls=100, budget_cap_usd=0.0)
    a, client_a = make_backend(
        scenario_id="a",
        guard=guard,
        proxy_snapshot=proxy.snapshot,
        run_counter=counter,
        run_lock=lock,
    )
    b, client_b = make_backend(
        scenario_id="b",
        guard=guard,
        proxy_snapshot=proxy.snapshot,
        run_counter=counter,
        run_lock=lock,
    )
    client_a.on_flush = lambda: proxy.meter(3, cost=0.03)
    client_b.on_flush = lambda: proxy.meter(2, cost=0.02)
    a.ingest_rounds([record("r1", msg("user", "a"))])
    b.ingest_rounds([record("r1", msg("user", "b"))])
    assert a.stats()["extraction_calls"] == 3
    assert b.stats()["extraction_calls"] == 2
    assert counter["settled_llm_calls"] == 5
    assert guard.spent_usd == pytest.approx(0.05)
    assert a.stats()["metering_complete"] is True


def test_metering_incomplete_when_the_route_never_sees_a_call():
    proxy = FakeProxy()
    backend, _ = make_backend(proxy_snapshot=proxy.snapshot)
    backend.ingest_rounds([record("r1", msg("user", "a"))])
    assert backend.stats()["metering_complete"] is False


def test_family_and_run_caps():
    backend, _ = make_backend(config=resolved(max_rounds_per_family=1))
    with pytest.raises(MemoryBackendError, match="max_rounds_per_family"):
        backend.ingest_rounds(
            [record("r1", msg("user", "a")), record("r2", msg("user", "b"))]
        )
    assert backend.stats()["cap_exceeded"] is True
    counter = {"rounds": 0}
    one, _ = make_backend(config=resolved(max_rounds_per_run=1), run_counter=counter)
    two, _ = make_backend(config=resolved(max_rounds_per_run=1), run_counter=counter)
    one.ingest_rounds([record("r1", msg("user", "a"))])
    with pytest.raises(MemoryBackendError, match="max_rounds_per_run"):
        two.ingest_rounds([record("r1", msg("user", "b"))])


def test_stats_delta_and_close():
    backend, client = make_backend()
    backend.ingest_rounds([record("r1", msg("user", "a"))])
    before = backend.stats()
    backend.ingest_rounds([record("r2", msg("user", "b"), msg("assistant", "c"))])
    delta = backend.stats_delta(before)
    assert delta["inserts"] == 1 and delta["assistant_messages_fed"] == 1
    assert delta["flush_calls"] == 1
    backend.close()
    assert client.closed is True


# ---------------------------------------------------------------------------
# server lifecycle
# ---------------------------------------------------------------------------


class RecordingDocker:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.env_snapshots: dict[str, str] = {}

    def __call__(self, argv):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        if "--env-file" in argv:
            path = argv[argv.index("--env-file") + 1]
            self.env_snapshots[path] = Path(path).read_text(encoding="utf-8")
            self.env_snapshots[path + ":mode"] = oct(os.stat(path).st_mode & 0o777)
        if argv[:2] == ["docker", "exec"] and "redis-cli" in argv:
            return 0, "PONG\n", ""
        if argv[:2] == ["docker", "exec"] and any(
            "redis.conf" in a and "ping" in a for a in argv
        ):
            return 0, "PONG\n", ""
        return 0, "", ""


def make_server(tmp_path, monkeypatch, proxy_cls=FakeProxy, **kwargs):
    monkeypatch.setenv("MODEL_API_KEY", "real-upstream-key")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "real-embed-key")
    docker = RecordingDocker()
    server = mbs.MemobaseServer(
        resolved(**kwargs),
        workdir=tmp_path / "work",
        run_token="t0k3n",
        docker_runner=docker,
        sleep_fn=lambda _s: None,
        proxy_cls=proxy_cls,
    )
    monkeypatch.setattr(server, "health", lambda: True)
    monkeypatch.setattr(server, "version", lambda: mbb.MEMOBASE_SERVER_VERSION)

    class Reply:
        def __init__(self, dims):
            self.body = json.dumps({"data": [{"embedding": [0.0] * dims}]}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.body

    seen: list[dict] = []

    def fake_urlopen(request, timeout=None):
        seen.append(json.loads(request.data))
        return Reply(2048)

    monkeypatch.setattr(mbs.urllib.request, "urlopen", fake_urlopen)
    return server, docker, seen


def test_server_starts_the_upstream_stack_locally_and_cleans_up(tmp_path, monkeypatch):
    server, docker, preflight = make_server(tmp_path, monkeypatch)
    server.start()
    runs = [c for c in docker.calls if c[:2] == ["docker", "run"]]
    images = [
        c[-1] if "redis-server" not in c else c[c.index("redis-server") - 1]
        for c in runs
    ]
    assert images[0].startswith("pgvector/pgvector:pg17@sha256:")
    assert images[1].startswith("redis:7.4@sha256:")
    assert images[2].startswith("ghcr.io/memodb-io/memobase:0.0.42@sha256:")
    for argv in runs:
        assert argv[argv.index("--network") + 1] == "memroi-mb-net-t0k3n"
    api = runs[2]
    assert any(a.startswith("127.0.0.1:") for a in api)  # loopback only
    # redis password never in any docker argv (long-lived server or exec
    # health check): it rides only in the read-only mounted redis.conf.
    assert not any(server._redis_password in a for c in docker.calls for a in c)
    redis_run = runs[1]
    assert any(a.endswith(":/run/memroi/redis.conf:ro") for a in redis_run)
    assert redis_run[redis_run.index("redis-server") + 1] == "/run/memroi/redis.conf"
    assert server.project_url.startswith("http://127.0.0.1:")
    assert preflight[0]["dimensions"] == 2048
    assert preflight[0]["encoding_format"] == "float"
    # env files: 0600, proxy URL and dummy key only, no upstream secrets
    api_env = next(
        v
        for k, v in docker.env_snapshots.items()
        if k.endswith(".env") and "mb-api" in k
    )
    assert "MEMOBASE_LLM_BASE_URL=http://host.docker.internal:9999/v1" in api_env
    assert "MEMOBASE_LLM_API_KEY=dummy-client-key" in api_env
    assert "MEMOBASE_BEST_LLM_MODEL=run-model" in api_env
    assert "MEMOBASE_EMBEDDING_DIM=2048" in api_env
    assert "ACCESS_TOKEN=" in api_env and "PROJECT_ID=memobase_dev" in api_env
    assert "real-upstream-key" not in api_env and "real-embed-key" not in api_env
    assert "memobase.dev" not in api_env  # never the cloud
    keys = {line.split("=", 1)[0] for line in api_env.splitlines() if line}
    assert {k for k in keys if k.startswith("MEMOBASE_")} == {
        "MEMOBASE_LLM_STYLE",
        "MEMOBASE_LLM_BASE_URL",
        "MEMOBASE_LLM_API_KEY",
        "MEMOBASE_BEST_LLM_MODEL",
        "MEMOBASE_THINKING_LLM_MODEL",
        "MEMOBASE_EMBEDDING_PROVIDER",
        "MEMOBASE_EMBEDDING_BASE_URL",
        "MEMOBASE_EMBEDDING_API_KEY",
        "MEMOBASE_EMBEDDING_MODEL",
        "MEMOBASE_EMBEDDING_DIM",
    }
    assert all(
        v == "0o600" for k, v in docker.env_snapshots.items() if k.endswith(":mode")
    )
    proxy = server.proxy
    assert proxy.kwargs["llm_api_key"] == "real-upstream-key"
    assert proxy.kwargs["upstream_llm_base_url"] == "http://upstream.test/v1"
    assert proxy.started is True
    server.close()
    removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
    assert removed == [
        "memroi-mb-api-t0k3n",
        "memroi-mb-redis-t0k3n",
        "memroi-mb-db-t0k3n",
    ]
    assert ["docker", "network", "rm", "memroi-mb-net-t0k3n"] in docker.calls
    assert not list((tmp_path / "work").glob("*.env"))
    assert not list((tmp_path / "work").glob("*.conf"))
    assert proxy.stopped is True


def test_secret_file_write_is_atomic_0600_and_refuses_overwrite(tmp_path, monkeypatch):
    server, _docker, _ = make_server(tmp_path, monkeypatch)
    path = server._write_secret_file("mb-x-t0k3n.conf", "requirepass abc\n")
    assert path.read_text(encoding="utf-8") == "requirepass abc\n"
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    with pytest.raises(sab.SessionActionError, match="cannot write secret file"):
        server._write_secret_file("mb-x-t0k3n.conf", "requirepass other\n")
    assert path.read_text(encoding="utf-8") == "requirepass abc\n"
    server.close()


def test_server_passes_reasoning_effort_to_the_proxy(tmp_path, monkeypatch):
    server, _docker, _ = make_server(tmp_path, monkeypatch, reasoning_effort="minimal")
    server.start()
    assert server.proxy.kwargs["reasoning_effort"] == "minimal"
    assert server.reasoning_effort_applied is True
    server.close()
    server, _docker, _ = make_server(
        tmp_path,
        monkeypatch,
        proxy_cls=FakeProxyWithEffort,
        reasoning_effort="minimal",
    )
    server.start()
    assert server.proxy.kwargs["reasoning_effort"] == "minimal"
    assert server.reasoning_effort_applied is True
    server.close()


def test_server_refuses_a_version_mismatch_and_tears_down(tmp_path, monkeypatch):
    server, docker, _ = make_server(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "version", lambda: "0.0.41")
    with pytest.raises(sab.SessionActionError, match="does not match"):
        server.start()
    assert ["docker", "network", "rm", "memroi-mb-net-t0k3n"] in docker.calls
    assert server.closed is True


def test_server_refuses_wrong_embedding_dims(tmp_path, monkeypatch):
    server, _docker, _ = make_server(tmp_path, monkeypatch, embedding_dimensions=1024)
    with pytest.raises(sab.SessionActionError, match="dims"):
        server.start()


# ---------------------------------------------------------------------------
# official SDK against a mock transport
# ---------------------------------------------------------------------------


def test_sdk_client_speaks_the_documented_endpoints(monkeypatch):
    pytest.importorskip("memobase")
    monkeypatch.setattr(
        mbb, "memobase_sdk_installed_version", lambda: mbb.MEMOBASE_SDK_PIN
    )
    httpx = pytest.importorskip("httpx")
    requests: list[Any] = []

    def handler(request):
        requests.append(request)
        path = request.url.path
        if path.endswith("/users"):
            data = {"id": "00000000-0000-4000-8000-000000000001"}
        elif "/blobs/insert/" in path:
            data = {"id": "b1", "chat_results": []}
        elif "/users/context/" in path:
            data = {"context": "<memory>ctx</memory>"}
        else:
            data = None
        return httpx.Response(200, json={"data": data, "errno": 0, "errmsg": ""})

    client = mbb.SdkMemobaseClient("http://127.0.0.1:1", "root-token", 900)
    client._client._client = httpx.Client(
        base_url=client._client.base_url,
        headers={"Authorization": "Bearer root-token"},
        transport=httpx.MockTransport(handler),
    )
    uid = client.add_user()
    client.insert(
        uid, [{"role": "user", "content": "hi", "created_at": "2026-11-20T08:01:00Z"}]
    )
    client.flush(uid)
    text = client.context(
        uid, max_token_size=4096, chats=[{"role": "user", "content": "fix #12 & ship?"}]
    )
    assert text == "<memory>ctx</memory>"
    insert, flush, context = requests[1], requests[2], requests[3]
    assert insert.url.params["wait_process"] in ("True", "true")
    body = json.loads(insert.content)
    assert body["blob_type"] == "chat"
    assert body["blob_data"]["messages"][0]["created_at"] == "2026-11-20T08:01:00Z"
    assert flush.url.path.endswith(f"/users/buffer/{uid}/chat")
    assert flush.url.params["wait_process"] in ("True", "true")
    assert context.url.params["max_token_size"] == "4096"
    assert json.loads(context.url.params["chats_str"]) == [
        {"role": "user", "content": "fix #12 & ship?"}
    ]
    assert set(context.url.params) == {"max_token_size", "chats_str"}
    client.context(uid, max_token_size=4096, chats=[])
    assert set(requests[4].url.params) == {"max_token_size"}
    assert all(r.headers["authorization"] == "Bearer root-token" for r in requests)


def test_sdk_client_refuses_a_missing_or_wrong_install(monkeypatch):
    monkeypatch.setattr(mbb, "memobase_sdk_installed_version", lambda: "0.0.20")
    with pytest.raises(sab.SessionActionError, match="0.0.27 is required"):
        mbb.SdkMemobaseClient("http://127.0.0.1:1", "t", 1)
    monkeypatch.setattr(mbb, "memobase_sdk_installed_version", lambda: "")
    with pytest.raises(sab.SessionActionError, match="installed: none"):
        mbb.SdkMemobaseClient("http://127.0.0.1:1", "t", 1)


# ---------------------------------------------------------------------------
# runner (offline recording mock + fake server)
# ---------------------------------------------------------------------------


class FakeServer:
    def __init__(self, cfg, *, workdir, run_token, limiter=None, gateway=None):
        self.config = cfg
        self.proxy = FakeProxy()
        self.proxy_baseline0: dict[str, Any] = {}
        self.api_version = mbb.MEMOBASE_SERVER_VERSION
        self.container_starts_ms = [1.0]
        self.reasoning_effort_applied = False
        self.state: dict[str, Any] = {}
        self.clients: list[FakeClient] = []
        self.flush_errors: list[BaseException | None] = []
        self.started = self.closed = False

    def start(self):
        self.started = True
        self.proxy_baseline0 = self.proxy.snapshot()

    def make_client(self):
        client = FakeClient(self.state)
        client.on_flush = lambda: self.proxy.meter(2, cost=0.001)
        if self.flush_errors:
            client.flush_errors = list(self.flush_errors)
        self.clients.append(client)
        return client

    def close(self):
        self.closed = True


def _memobase_runner_config(tmp_path: Path, servers: list) -> dict:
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
    config["arms"] = ["memobase"]
    config["_memobase_config"] = resolved()
    config["memobase_file_sha256"] = "0" * 64
    config["memobase_config_digest"] = sab.digest_json(resolved().redacted_dict())
    config["memobase_version"] = mbb.MEMOBASE_SERVER_VERSION
    config["memobase"] = {"render_deviation": mbb.MEMOBASE_RENDER_DEVIATION}

    def factory(cfg, **kwargs):
        server = FakeServer(cfg, **kwargs)
        servers.append(server)
        return server

    config["_memobase_server_factory"] = factory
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


def test_runner_offline_requires_the_server_seam(tmp_path):
    config = _memobase_runner_config(tmp_path, [])
    factory = config.pop("_memobase_server_factory")
    with pytest.raises(sab.SessionActionError, match="_memobase_server_factory"):
        runner.validate_config(config)
    config["_memobase_server_factory"] = factory
    config.pop("_memobase_config")
    with pytest.raises(sab.SessionActionError, match="memobase_file"):
        runner.validate_config(config)


def test_runner_family_path_ingests_once_and_probes_only_read(tmp_path):
    servers: list[FakeServer] = []
    config = _memobase_runner_config(tmp_path, servers)
    result = runner.run(config)
    assert "memobase" in str(result)
    bundle = _read_bundle(tmp_path, config["name"], "memobase")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    jobs, _hashes, _derived = runner.build_jobs(config)
    families = runner._scenario_families(jobs, part2_full_round=False)
    (server,) = servers
    assert server.started and server.closed
    assert len(server.state["users"]) == len(families)
    calls = [c for client in server.clients for c in client.calls]
    expected = runner._memobase_expected_inserts(families)
    assert sum(1 for c in calls if c[0] == "insert") == expected
    assert sum(1 for c in calls if c[0] == "flush") == len(jobs)
    contexts = [c for c in calls if c[0] == "context"]
    assert len(contexts) == len(jobs)
    assert all(c[2] == mbb.MEMOBASE_CONTEXT_MAX_TOKEN_SIZE for c in contexts)
    # every inserted message carries the real message time
    inserted = [m for c in calls if c[0] == "insert" for m in c[2]]
    assert inserted and all("created_at" in m for m in inserted)
    extraction = bundle["metrics"]["memory_extraction"]
    assert extraction["inserts"] == expected
    assert extraction["status"] == "metered_proxy"
    assert extraction["metering_complete"] is True
    assert extraction["extraction_calls"] == 2 * len(jobs)
    costs = bundle["metrics"]["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == pytest.approx(0.001 * len(jobs))
    manifest = bundle["manifest"]
    assert manifest["memobase_file_sha256"] == "0" * 64
    assert manifest["memobase_version"] == "0.0.42"
    continuous = manifest["memobase"]["continuous"]
    assert continuous["expected_inserts"] == expected
    assert manifest["memobase"]["timestamps_passed"] is True
    assert manifest["memobase"]["timestamp_counts"]["missing"] == 0
    assert manifest["memobase"]["timestamp_counts"]["passed"] > 0
    assert manifest["memobase"]["server"]["api_version"] == "0.0.42"
    for probe in bundle["probes"]:
        assert probe["status"] != "memory_error"


def test_runner_ingest_failure_poisons_only_later_stages(tmp_path):
    servers: list[FakeServer] = []
    config = _memobase_runner_config(tmp_path, servers)
    original = config["_memobase_server_factory"]

    def factory(cfg, **kwargs):
        server = original(cfg, **kwargs)
        server.flush_errors = [None, RuntimeError("extraction exploded")]
        return server

    config["_memobase_server_factory"] = factory
    jobs, hashes, derived = runner.build_jobs(config)
    guard = runner.BudgetGuard(max_calls=10**6, budget_cap_usd=0.0)
    runner.run_arm(config, "memobase", jobs, hashes, derived, guard)
    bundle = _read_bundle(tmp_path, config["name"], "memobase")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    statuses = [row["status"] for row in bundle["probes"]]
    assert statuses[0] != "memory_error"
    assert statuses[1:] and all(s == "memory_error" for s in statuses[1:])


def test_scenario_config_loads_the_memobase_template():
    config = runner.load_config(SCENARIO)
    assert config["arms"] == ["memobase"]
    cfg = config["_memobase_config"]
    assert cfg.reasoning_effort == config["memory_reasoning_effort"]
    assert cfg.llm_base_url == config["base_url"].rstrip("/")
    assert cfg.llm_model == config["model"]
    block = config["memobase"]
    assert block["context_params"]["max_token_size"] == mbb.MEMOBASE_CONTEXT_MAX_TOKEN_SIZE == 1000
    # No unconditional timestamp claim at load time: the factual counts
    # are recorded when the family plan is frozen (_update_..._families).
    assert "timestamps_passed" not in block
    assert "recorded message timestamp" in block["timestamp_source"]
    assert block["sdk"]["wheel_sha256_note"].endswith("runtime checks version only")
    assert "not idempotent" in block["render_deviation"]
    assert "never used" in block["deployment"]
    assert len(config["memobase_file_sha256"]) == 64


def test_recall_without_benchmark_cap_asks_memobase_default_and_keeps_text():
    client = FakeClient()
    client.context_text = "\n".join(["# Memory\n"] + ["- fact " + "w " * 300] * 20)
    backend, client = make_backend(client=client, budget_tokens=None)
    memory = backend.recall("anything")
    call = client.calls[-1]
    assert call[0] == "context" and call[2] == mbb.MEMOBASE_CONTEXT_MAX_TOKEN_SIZE
    assert memory.text == client.context_text.strip()
    assert memory.diagnostics["clipped_to_budget"] is False
