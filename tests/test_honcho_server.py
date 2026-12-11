"""Offline tests for the local Honcho deployment (fake docker, fake API)."""

from __future__ import annotations

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from harness import honcho_server as hs
from harness.session_action_baselines import SessionActionError
from tests.fake_honcho_api import FakeHonchoApi
from tests.honcho_fakes import resolved_shipped


class FakeDocker:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail_on: str | None = None

    def __call__(self, argv):
        self.calls.append(list(argv))
        if self.fail_on and self.fail_on in argv:
            return 1, "", "boom"
        return 0, "", ""

    def runs(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "run"]]


class FakeEmbeddings:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.bodies: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.bodies.append(body)
                raw = json.dumps(
                    {
                        "object": "list",
                        "model": body.get("model"),
                        "data": [
                            {"object": "embedding", "index": 0, "embedding": [0.1] * outer.dims}
                        ],
                        "usage": {"prompt_tokens": 3, "total_tokens": 3},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def secrets(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "llm-test-key")
    monkeypatch.setenv("LEDGERMIND_INFERENCE_TOKEN", "emb-test-key")


def _server(tmp_path, *, docker=None, embed_url="http://127.0.0.1:9/v1", effort="minimal"):
    resolved = dataclasses.replace(
        resolved_shipped(),
        embedding_upstream_base_url=embed_url,
        limits=dataclasses.replace(resolved_shipped().limits, startup_timeout_s=5),
    )
    return hs.HonchoServer(
        resolved,
        workdir=tmp_path / "srv",
        run_token="tok1",
        docker_runner=docker or FakeDocker(),
        sleep_fn=lambda _s: None,
        http_timeout_s=5.0,
        memory_reasoning_effort=effort,
    )


def test_env_lines_are_local_and_set_effort_on_every_llm_module(tmp_path):
    server = _server(tmp_path)
    lines = server.server_env_lines(
        route_base="http://host.docker.internal:5555/v1", client_key="dummy"
    )
    env = dict(line.split("=", 1) for line in lines)
    assert env["AUTH_USE_AUTH"] == "false"
    assert env["LLM_OPENAI_BASE_URL"] == "http://host.docker.internal:5555/v1"
    assert env["EMBEDDING_VECTOR_DIMENSIONS"] == "1536"
    assert env["DREAM_ENABLED"] == "true"
    for prefix in hs._LLM_MODULE_PREFIXES:
        assert env[f"{prefix}__MODEL"] == "muse-ember-1.1"
        assert env[f"{prefix}__TRANSPORT"] == "openai"
        assert env[f"{prefix}__THINKING_EFFORT"] == "minimal"
    joined = "\n".join(lines)
    # No cloud Honcho, no real upstream key, no telemetry turned on.
    assert "honcho.dev" not in joined
    assert "llm-test-key" not in joined
    assert not any(key.startswith(("SENTRY", "TELEMETRY", "METRICS")) for key in env)


def test_rejects_unknown_reasoning_effort(tmp_path):
    with pytest.raises(SessionActionError, match="thinking_effort"):
        _server(tmp_path, effort="turbo")


def test_start_runs_pinned_containers_and_preflight(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(1536)
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    docker = FakeDocker()
    server = _server(tmp_path, docker=docker, embed_url=embed.base_url)
    try:
        server.start()
        assert server.api_version == "3.8.0"
        assert embed.bodies and embed.bodies[0]["dimensions"] == 1536
        images = [c for run in docker.runs() for c in run if "@sha256:" in c]
        assert server.config.image_ref in images
        assert server.config.database_image_ref in images
        assert server.config.cache_image_ref in images
        # The API is published on loopback only.
        api_run = next(r for r in docker.runs() if server._name("api") in r)
        assert f"127.0.0.1:{api.port}:8000" in api_run
        env_file = api_run[api_run.index("--env-file") + 1]
        assert (tmp_path / "srv").exists()
        text = open(env_file, encoding="utf-8").read()
        assert "llm-test-key" not in text and "emb-test-key" not in text
        assert server.start_family("K1") == "memroi-hon-tok1-K1"
    finally:
        server.close()
        api.stop()
        embed.stop()
    removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
    assert server._name("api") in removed and server._name("db") in removed
    assert ["docker", "network", "rm", server.network_name] in docker.calls


def test_preflight_rejects_wrong_dims(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(2048)
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path, embed_url=embed.base_url)
    try:
        with pytest.raises(SessionActionError, match="dims"):
            server.start()
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_preflight_rejects_version_mismatch(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    original = api.route

    def route(method, path, body):
        if path.startswith("/openapi.json"):
            return 200, {"info": {"version": "3.9.0"}}
        return original(method, path, body)

    api.route = route
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    try:
        with pytest.raises(SessionActionError, match="does not match"):
            server.start()
    finally:
        server.close()
        api.stop()


def test_preflight_failure_tears_down_everything_and_retry_rechecks(
    tmp_path, monkeypatch, secrets
):
    # F1: a preflight refusal (wrong api version) must tear down every
    # container, the network and the proxy listener raised so far, and
    # a retry start() must run the whole preflight again.
    api = FakeHonchoApi().start()
    embed = FakeEmbeddings(1536)
    original = api.route
    version = {"value": "3.9.0"}

    def route(method, path, body):
        if path.startswith("/openapi.json"):
            return 200, {"info": {"version": version["value"]}}
        return original(method, path, body)

    api.route = route
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    proxies = []
    real_proxy = hs.MeteringProxy

    class RecordingProxy(real_proxy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            proxies.append(self)

    monkeypatch.setattr(hs, "MeteringProxy", RecordingProxy)
    docker = FakeDocker()
    server = _server(tmp_path, docker=docker, embed_url=embed.base_url)
    try:
        with pytest.raises(SessionActionError, match="does not match"):
            server.start()
        removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
        for role in ("db", "cache", "api", "deriver"):
            assert server._name(role) in removed, role
        assert ["docker", "network", "rm", server.network_name] in docker.calls
        assert server._started is False
        assert server.proxy is None
        assert proxies and proxies[-1].port is None
        assert proxies[-1]._server is None
        assert not list((tmp_path / "srv").glob("honcho-srv-*.env"))
        runs_after_failure = len(docker.runs())
        assert runs_after_failure == 4
        # Retry after fixing the version re-runs containers + preflight.
        version["value"] = "3.8.0"
        server.start()
        assert server.api_version == "3.8.0"
        assert len(docker.runs()) == 2 * runs_after_failure
    finally:
        server.close()
        api.stop()
        embed.stop()


def test_queue_status_404_is_none_not_empty(tmp_path, monkeypatch, secrets):
    # F2: by barrier time the workspace exists (seed recall created it),
    # so a 404 on queue/status is a broken route, not an empty queue.
    api = FakeHonchoApi().start()
    original = api.route

    def route(method, path, body):
        if "/queue/status" in path:
            return 404, {"detail": "route not found"}
        return original(method, path, body)

    api.route = route
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    server._api_port = api.port
    try:
        assert server.queue_status("memroi-hon-tok1-K1") is None
    finally:
        server._api_port = None
        api.stop()


def test_container_failure_tears_down(tmp_path, monkeypatch, secrets):
    docker = FakeDocker()
    server = _server(tmp_path, docker=docker)
    docker.fail_on = server._name("deriver")
    with pytest.raises(SessionActionError, match="deriver"):
        server.start()
    removed = [c[-1] for c in docker.calls if c[:3] == ["docker", "rm", "-f"]]
    assert server._name("api") in removed
    server.close()


def test_observational_calls_against_fake_api(tmp_path, monkeypatch, secrets):
    api = FakeHonchoApi().start()
    monkeypatch.setattr(hs, "_free_port", lambda: api.port)
    server = _server(tmp_path)
    server._api_port = api.port
    try:
        # Unknown workspace: nothing queued.
        assert server.queue_status("memroi-hon-tok1-K1")["pending_work_units"] == 0
        api.queue["memroi-hon-tok1-K1"] = {"pending": 2, "in_progress": 1}
        assert server.queue_status("memroi-hon-tok1-K1")["pending_work_units"] == 2
        api.conclusions[("memroi-hon-tok1-K1", "user")] = 57
        assert server.explicit_conclusion_count("memroi-hon-tok1-K1", "user", "user") == 57
        assert server.schedule_dream("memroi-hon-tok1-K1", "user", "user", "memroi-k1")
        assert api.dreams[-1]["dream_type"] == "omni"
    finally:
        server._api_port = None
        api.stop()
