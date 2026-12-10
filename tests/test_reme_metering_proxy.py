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
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from harness.metering_proxy import MeteringProxy  # noqa: E402

REAL_LLM_KEY = "real-llm-key-for-test-only"
REAL_EMB_KEY = "real-embedding-key-for-test-only"
DUMMY_KEY = "dummy-client-key"


class FakeUpstream(BaseHTTPRequestHandler):
    seen_auth: list[str] = []
    embedding_usage: dict | None = None

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        type(self).seen_auth.append(self.headers.get("Authorization") or "")
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if self.path.endswith("/chat/completions"):
            payload = {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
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
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def upstream():
    FakeUpstream.seen_auth = []
    FakeUpstream.embedding_usage = None
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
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
