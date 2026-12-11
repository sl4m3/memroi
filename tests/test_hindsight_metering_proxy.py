"""Offline tests for the hindsight gateway route (plan phase 1).

The hindsight route is an embedded ``MeteringProxy`` behind the one
``GatewayProxy`` listener, exactly like the ReMe shard surface. The
measured phase-0 G4 gap covered here: the Hindsight server's OpenAI
embeddings client sends ``encoding_format="base64"`` (openai SDK
default) while the local Nemotron upstream only accepts ``"float"``
(422 literal_error) — the proxy normalizes base64 -> float on the
embedding leg only and flags it in the ledger.

Second measured gap (hindsight reflect smoke, 2026-12-11): the
Hindsight server's reflect agent sends tools with
``tool_choice="required"``, but the Meta upstream supports only
``"auto"`` for ``tool_choice`` (400 otherwise) — the proxy normalizes
any non-"auto" choice -> "auto" on the LLM leg only and flags it in
the ledger, on the hindsight route only.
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

from harness.metering_proxy import GatewayProxy, MeteringProxy  # noqa: E402
from harness.session_action_providers import ProviderQuotaLimiter  # noqa: E402

REAL_LLM_KEY = "real-llm-key-for-test-only"
REAL_EMB_KEY = "real-embedding-key-for-test-only"
DUMMY_KEY = "dummy-client-key"


class FakeUpstreamHS(BaseHTTPRequestHandler):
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
        if self.path.endswith("/rerank"):
            documents = body.get("documents") or []
            payload = {
                "results": [
                    {"index": i, "relevance_score": 1.0 / (i + 1)}
                    for i in range(len(documents))
                ]
            }
            status = 200
        elif self.path.endswith("/chat/completions"):
            if "tool_choice" in body and body.get("tool_choice") != "auto":
                # Mirrors the real Meta upstream: only "auto" is
                # supported for tool_choice (400 otherwise).
                payload = {
                    "error": {
                        "message": (
                            'only "auto" is supported for `tool_choice`. '
                            '"none", "required", and named function '
                            "choices are not currently supported"
                        ),
                        "param": "tool_choice",
                    }
                }
                status = 400
            else:
                payload = {
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
                }
                status = 200
        elif body.get("encoding_format") == "base64":
            # Mirrors the real 8766 validation (Literal['float'] only).
            payload = {
                "detail": [
                    {
                        "type": "literal_error",
                        "loc": ["body", "encoding_format"],
                        "msg": "Input should be 'float'",
                        "input": "base64",
                    }
                ]
            }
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
    FakeUpstreamHS.seen_auth = []
    FakeUpstreamHS.seen_paths = []
    FakeUpstreamHS.seen_bodies = []
    FakeUpstreamHS.hang_s = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstreamHS)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    FakeUpstreamHS.hang_s = 0.0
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
    return [
        json.loads(line)
        for line in Path(proxy.ledger_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _gateway(tmp_path, server, **hindsight_kwargs):
    runner = _embedded(tmp_path, server, "runner", accept_upstream_key_as_client=True)
    hindsight = _embedded(tmp_path, server, "hindsight", **hindsight_kwargs)
    gateway = GatewayProxy({"runner": runner, "hindsight": hindsight})
    gateway.start()
    return gateway, runner, hindsight


def test_gateway_hindsight_route_strips_prefix_and_ledger_attribution(
    tmp_path, upstream
):
    gateway, runner, hindsight = _gateway(tmp_path, upstream)
    try:
        payload = {
            "model": "muse-ember-1.1",
            "messages": [{"role": "user", "content": "hi"}],
        }
        assert (
            _post_gateway(gateway, "hindsight", "/chat/completions", payload)[0] == 200
        )
        assert (
            _post_gateway(
                gateway,
                "hindsight",
                "/embeddings",
                {"model": "nemotron-3-embed-1b-bf16", "input": ["hello world"]},
            )[0]
            == 200
        )
        assert _post_gateway(gateway, "runner", "/chat/completions", payload)[0] == 200
        # Prefix stripped: upstream only ever sees clean provider paths.
        assert FakeUpstreamHS.seen_paths == [
            "/v1/chat/completions",
            "/v1/embeddings",
            "/v1/chat/completions",
        ]
        assert [r["route"] for r in _rows(hindsight)] == ["hindsight", "hindsight"]
        assert [r["route"] for r in _rows(runner)] == ["runner"]
        # Per-route snapshots stay isolated.
        assert hindsight.snapshot()["llm_calls"] == 1
        assert hindsight.snapshot()["embedding_calls"] == 1
        assert runner.snapshot()["llm_calls"] == 1
        assert runner.snapshot()["embedding_calls"] == 0
        # Unknown prefix 404, never forwarded.
        assert _post_gateway(gateway, "bogus", "/chat/completions", payload)[0] == 404
        assert len(FakeUpstreamHS.seen_paths) == 3
    finally:
        gateway.stop()


def test_gateway_bucket_global_across_runner_and_hindsight(tmp_path, upstream):
    limiter = ProviderQuotaLimiter(rpm=60)
    for _ in range(60):
        limiter.acquire(1)
    runner = _embedded(
        tmp_path,
        upstream,
        "runner",
        accept_upstream_key_as_client=True,
        limiter=limiter,
    )
    hindsight = _embedded(tmp_path, upstream, "hindsight", limiter=limiter)
    gateway = GatewayProxy({"runner": runner, "hindsight": hindsight})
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
            threading.Thread(target=client, args=("hindsight",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        elapsed = time.monotonic() - start
        assert not any(thread.is_alive() for thread in threads)
        assert sorted(results) == [
            (200, "hindsight"),
            (200, "hindsight"),
            (200, "runner"),
            (200, "runner"),
        ]
        assert elapsed >= 2.8
        assert runner.snapshot()["llm_calls"] == 2
        assert hindsight.snapshot()["llm_calls"] == 2
    finally:
        gateway.stop()


def test_hindsight_embedding_dims_recorded_2048_and_cost_zero(tmp_path, upstream):
    gateway, _runner, hindsight = _gateway(tmp_path, upstream)
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/embeddings",
            {"model": "nemotron-3-embed-1b-bf16", "input": ["hello metering world"]},
        )
        assert status == 200
        rows = _rows(hindsight)
        assert rows[0]["embedding_dims"] == 2048
        assert rows[0]["cost_usd"] == 0.0
        assert hindsight.snapshot()["embedding_cost_usd"] == 0.0
        assert hindsight.snapshot()["embedding_calls"] == 1
    finally:
        gateway.stop()


def test_hindsight_embedding_base64_rewritten_to_float(tmp_path, upstream):
    # The rewrite is opt-in per proxy; only the hindsight route
    # enables it (the other routes forward bodies unchanged).
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, normalize_embedding_encoding_format=True
    )
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/embeddings",
            {
                "model": "nemotron-3-embed-1b-bf16",
                "input": ["hello world"],
                "encoding_format": "base64",
                "dimensions": 2048,
            },
        )
        assert status == 200
        # Upstream received float (the only format 8766 accepts); other
        # fields pass through untouched.
        seen = FakeUpstreamHS.seen_bodies[-1]
        assert seen["encoding_format"] == "float"
        assert seen["dimensions"] == 2048
        assert seen["input"] == ["hello world"]
        rows = _rows(hindsight)
        assert rows[0]["encoding_format_rewritten"] is True
        assert rows[0]["upstream_status"] == 200

        # No encoding_format at all: body unchanged, no flag.
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/embeddings",
            {"model": "nemotron-3-embed-1b-bf16", "input": ["again"]},
        )
        assert status == 200
        assert "encoding_format" not in FakeUpstreamHS.seen_bodies[-1]
        assert "encoding_format_rewritten" not in _rows(hindsight)[-1]
    finally:
        gateway.stop()


def test_embedding_encoding_format_untouched_without_flag(tmp_path, upstream):
    # Without the opt-in flag the proxy forwards the body
    # byte-for-byte: the upstream sees (and rejects) base64, and no
    # rewrite is flagged in the ledger. Holds on every route.
    gateway, runner, hindsight = _gateway(tmp_path, upstream)
    try:
        payload = {
            "model": "nemotron-3-embed-1b-bf16",
            "input": ["hello world"],
            "encoding_format": "base64",
        }
        status, _body = _post_gateway(gateway, "hindsight", "/embeddings", payload)
        assert status == 422
        assert FakeUpstreamHS.seen_bodies[-1]["encoding_format"] == "base64"
        assert "encoding_format_rewritten" not in _rows(hindsight)[-1]

        status, _body = _post_gateway(gateway, "runner", "/embeddings", payload)
        assert status == 422
        assert FakeUpstreamHS.seen_bodies[-1]["encoding_format"] == "base64"
        assert "encoding_format_rewritten" not in _rows(runner)[-1]
    finally:
        gateway.stop()


def test_encoding_format_flag_leaves_llm_leg_untouched(tmp_path, upstream):
    # Even with the flag on, only the embedding leg is normalized;
    # an encoding_format field on a chat-completions body passes
    # through unchanged.
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, normalize_embedding_encoding_format=True
    )
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {
                "model": "muse-ember-1.1",
                "messages": [{"role": "user", "content": "hi"}],
                "encoding_format": "base64",
            },
        )
        assert status == 200
        assert FakeUpstreamHS.seen_bodies[-1]["encoding_format"] == "base64"
        assert "encoding_format_rewritten" not in _rows(hindsight)[-1]
    finally:
        gateway.stop()


def test_hindsight_tool_choice_required_rewritten_to_auto(tmp_path, upstream):
    # (a) With the flag on, "required" (and "none") are rewritten to
    # "auto" before the upstream call — the Meta upstream accepts
    # only "auto" — and the rewrite is flagged in the ledger with the
    # original value. Other body fields pass through untouched.
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, normalize_tool_choice=True
    )
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        for original in ("required", "none"):
            status, _body = _post_gateway(
                gateway,
                "hindsight",
                "/chat/completions",
                {
                    "model": "muse-ember-1.1",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": tools,
                    "tool_choice": original,
                },
            )
            assert status == 200
            seen = FakeUpstreamHS.seen_bodies[-1]
            assert seen["tool_choice"] == "auto"
            assert seen["tools"] == tools
            row = _rows(hindsight)[-1]
            assert row["upstream_status"] == 200
            assert row["tool_choice_rewritten"] is True
            assert row["tool_choice_original"] == original
    finally:
        gateway.stop()


def test_hindsight_tool_choice_named_dict_rewritten_to_auto(tmp_path, upstream):
    # (b) A named function choice (dict form) is likewise rewritten
    # to "auto"; the ledger keeps the original as compact JSON.
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, normalize_tool_choice=True
    )
    try:
        named = {"type": "function", "function": {"name": "get_weather"}}
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {
                "model": "muse-ember-1.1",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": named,
            },
        )
        assert status == 200
        assert FakeUpstreamHS.seen_bodies[-1]["tool_choice"] == "auto"
        row = _rows(hindsight)[-1]
        assert row["tool_choice_rewritten"] is True
        assert row["tool_choice_original"] == json.dumps(
            named, ensure_ascii=False, separators=(",", ":")
        )
        assert json.loads(row["tool_choice_original"]) == named
    finally:
        gateway.stop()


def test_tool_choice_auto_and_absent_unchanged_flag_false(tmp_path, upstream):
    # (c) "auto" needs no rewrite, and an absent tool_choice stays
    # absent; the ledger fields are always present (false/None).
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, normalize_tool_choice=True
    )
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {
                "model": "muse-ember-1.1",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f"}}],
                "tool_choice": "auto",
            },
        )
        assert status == 200
        assert FakeUpstreamHS.seen_bodies[-1]["tool_choice"] == "auto"
        row = _rows(hindsight)[-1]
        assert row["tool_choice_rewritten"] is False
        assert row["tool_choice_original"] is None

        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {
                "model": "muse-ember-1.1",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert status == 200
        assert "tool_choice" not in FakeUpstreamHS.seen_bodies[-1]
        row = _rows(hindsight)[-1]
        assert row["tool_choice_rewritten"] is False
        assert row["tool_choice_original"] is None
    finally:
        gateway.stop()


def test_tool_choice_required_untouched_without_flag(tmp_path, upstream):
    # (d) Without the opt-in flag the proxy forwards the body
    # unchanged: the upstream sees (and rejects) "required" exactly
    # as sent, and no rewrite is flagged. Holds on every route.
    gateway, runner, hindsight = _gateway(tmp_path, upstream)
    try:
        payload = {
            "model": "muse-ember-1.1",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "required",
        }
        status, _body = _post_gateway(
            gateway, "hindsight", "/chat/completions", payload
        )
        assert status == 400
        assert FakeUpstreamHS.seen_bodies[-1]["tool_choice"] == "required"
        row = _rows(hindsight)[-1]
        assert row["tool_choice_rewritten"] is False
        assert row["tool_choice_original"] is None

        status, _body = _post_gateway(gateway, "runner", "/chat/completions", payload)
        assert status == 400
        assert FakeUpstreamHS.seen_bodies[-1]["tool_choice"] == "required"
        row = _rows(runner)[-1]
        assert row["tool_choice_rewritten"] is False
        assert row["tool_choice_original"] is None
    finally:
        gateway.stop()


def test_tool_choice_flag_leaves_embedding_leg_untouched(tmp_path, upstream):
    # Even with the flag on, only the LLM leg is normalized; a
    # tool_choice field on an embeddings body passes through
    # unchanged.
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, normalize_tool_choice=True
    )
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/embeddings",
            {
                "model": "nemotron-3-embed-1b-bf16",
                "input": ["hello world"],
                "tool_choice": "required",
            },
        )
        assert status == 200
        assert FakeUpstreamHS.seen_bodies[-1]["tool_choice"] == "required"
        row = _rows(hindsight)[-1]
        assert row["tool_choice_rewritten"] is False
        assert row["tool_choice_original"] is None
    finally:
        gateway.stop()


def test_hindsight_stream_true_rejected_without_upstream_call(tmp_path, upstream):
    gateway, _runner, hindsight = _gateway(tmp_path, upstream)
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {"model": "muse-ember-1.1", "stream": True},
        )
        assert status == 400
        assert FakeUpstreamHS.seen_paths == []
        assert hindsight.snapshot()["rejected_stream_calls"] == 1
        assert hindsight.snapshot()["llm_calls"] == 0
    finally:
        gateway.stop()


def test_wrong_dummy_key_rejected(tmp_path, upstream):
    gateway, _runner, hindsight = _gateway(tmp_path, upstream)
    try:
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {"model": "muse-ember-1.1"},
            key="wrong-key",
        )
        assert status == 401
        assert FakeUpstreamHS.seen_paths == []
        assert hindsight.snapshot()["rejected_auth_calls"] == 1
    finally:
        gateway.stop()


def test_hanging_upstream_times_out(tmp_path, upstream):
    FakeUpstreamHS.hang_s = 2.0
    gateway, _runner, hindsight = _gateway(tmp_path, upstream, request_timeout_s=0.3)
    try:
        start = time.monotonic()
        status, _body = _post_gateway(
            gateway,
            "hindsight",
            "/chat/completions",
            {
                "model": "muse-ember-1.1",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        elapsed = time.monotonic() - start
        assert status == 502
        assert 0.25 <= elapsed < 1.5
        rows = _rows(hindsight)
        assert rows[0]["upstream_status"] == 0
        assert hindsight.snapshot()["llm_calls"] == 0
    finally:
        gateway.stop()


# ---------------------------------------------------------------------------
# One memory reasoning effort and the host reranker leg
# ---------------------------------------------------------------------------


def _chat(gateway, route, **extra):
    payload = {"model": "muse-ember-1.1", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(extra)
    return _post_gateway(gateway, route, "/chat/completions", payload)


def test_memory_reasoning_effort_replaces_product_value_flat(tmp_path, upstream):
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, reasoning_effort="minimal"
    )
    try:
        status, _ = _chat(gateway, "hindsight", reasoning_effort="high")
        assert status == 200
        seen = FakeUpstreamHS.seen_bodies[-1]
        assert seen["reasoning_effort"] == "minimal"
        assert "reasoning" not in seen
        row = _rows(hindsight)[-1]
        assert row["reasoning_effort"] == "minimal"
        assert row["reasoning_effort_original"] == "high"
        status, _ = _chat(gateway, "hindsight")
        assert FakeUpstreamHS.seen_bodies[-1]["reasoning_effort"] == "minimal"
        assert _rows(hindsight)[-1]["reasoning_effort_original"] is None
    finally:
        gateway.stop()


def test_memory_reasoning_effort_nested_openrouter_style(tmp_path, upstream):
    gateway, _runner, hindsight = _gateway(
        tmp_path,
        upstream,
        reasoning_effort="low",
        reasoning_style="nested_openrouter",
    )
    try:
        status, _ = _chat(gateway, "hindsight", reasoning={"effort": "high"})
        assert status == 200
        seen = FakeUpstreamHS.seen_bodies[-1]
        assert seen["reasoning"] == {"effort": "low"}
        assert "reasoning_effort" not in seen
        assert _rows(hindsight)[-1]["reasoning_effort_original"] == "high"
    finally:
        gateway.stop()


def test_no_reasoning_effort_keeps_body_byte_for_byte(tmp_path, upstream):
    gateway, _runner, hindsight = _gateway(tmp_path, upstream)
    try:
        status, _ = _chat(gateway, "hindsight", reasoning_effort="high")
        assert status == 200
        assert FakeUpstreamHS.seen_bodies[-1]["reasoning_effort"] == "high"
        assert "reasoning_effort_original" not in _rows(hindsight)[-1]
    finally:
        gateway.stop()


def test_reasoning_effort_leaves_embedding_leg_untouched(tmp_path, upstream):
    gateway, _runner, _hindsight = _gateway(
        tmp_path, upstream, reasoning_effort="minimal"
    )
    try:
        status, _ = _post_gateway(
            gateway,
            "hindsight",
            "/embeddings",
            {"model": "nemotron-3-embed-1b-bf16", "input": "x", "encoding_format": "float"},
        )
        assert status == 200
        assert "reasoning_effort" not in FakeUpstreamHS.seen_bodies[-1]
    finally:
        gateway.stop()


def test_unknown_reasoning_style_rejected(tmp_path, upstream):
    with pytest.raises(ValueError):
        _embedded(tmp_path, upstream, "bad", reasoning_style="xml")


def test_rerank_leg_forwards_to_host_reranker_without_auth(tmp_path, upstream):
    rerank_url = f"http://127.0.0.1:{upstream.server_address[1]}/rerank"
    gateway, _runner, hindsight = _gateway(
        tmp_path, upstream, upstream_rerank_url=rerank_url
    )
    try:
        status, body = _post_gateway(
            gateway,
            "hindsight",
            "/rerank",
            {
                "model": "Qwen/Qwen3-Reranker-0.6B",
                "query": "deploy window",
                "documents": ["a", "b", "c"],
                "return_documents": False,
            },
        )
        assert status == 200
        assert [item["index"] for item in body["results"]] == [0, 1, 2]
        assert FakeUpstreamHS.seen_paths[-1] == "/rerank"
        assert FakeUpstreamHS.seen_auth[-1] == ""
        row = _rows(hindsight)[-1]
        assert row["kind"] == "rerank"
        assert row["rerank_documents"] == 3
        assert row["rerank_results"] == 3
        assert hindsight.snapshot()["rerank_calls"] == 1
    finally:
        gateway.stop()


def test_rerank_path_is_404_without_reranker(tmp_path, upstream):
    gateway, _runner, _hindsight = _gateway(tmp_path, upstream)
    try:
        status, _ = _post_gateway(
            gateway, "hindsight", "/rerank", {"query": "q", "documents": ["a"]}
        )
        assert status == 404
        assert "/rerank" not in FakeUpstreamHS.seen_paths
    finally:
        gateway.stop()
