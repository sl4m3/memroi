"""Offline tests for the letta arm (Letta Code + dream).

No docker, no Letta Code install and no network: the model front is
driven against a local fake upstream, MemFS repositories are built
with plain git in tmp dirs, and the runner is driven with a fake
server seam that "dreams" by committing memory files.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import letta_backend as lb
from harness import letta_server as ls
from harness import session_action_baselines as sab
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import SessionActionError
from harness.session_action_providers import BudgetGuard
from tools import run_session_baselines as runner

LETTA_JSON = ROOT / "configs" / "letta.json"
RUN_URL = "https://api.meta.ai/v1"
RUN_MODEL = "muse-ember-1.1"


def _raw() -> dict:
    return json.loads(LETTA_JSON.read_text(encoding="utf-8"))


def _resolved() -> lb.ResolvedLettaConfig:
    return lb.validate_letta_config(_raw(), run_base_url=RUN_URL, run_model=RUN_MODEL)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_shipped_config_resolves_and_inherits_run_model() -> None:
    cfg = _resolved()
    assert cfg.llm_model == RUN_MODEL
    assert cfg.llm_base_url == RUN_URL
    assert cfg.model_handle == f"openai-compatible/{RUN_MODEL}"
    assert cfg.image_ref.startswith("letta/letta@sha256:")
    assert cfg.version == cfg.image_tag == "0.34.98"
    assert cfg.llm_api_key_env == "MODEL_API_KEY"
    # The pinned prompt file is the vendored bundle prompt.
    assert lb.load_dream_prompt(cfg).count("{{corpus}}") >= 1
    redacted = cfg.redacted_dict()
    assert "api_key" not in json.dumps(redacted).replace("api_key_env", "").replace(
        "api_key_token_file", ""
    )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda raw: raw.update(extra=1), "unknown keys"),
        (lambda raw: raw["image"].update(digest="sha256:abc"), "image.digest"),
        (lambda raw: raw["letta_code"].update(version="0.34.97"), "image.tag"),
        (lambda raw: raw["limits"].update(dream_timeout_s=0), "dream_timeout_s"),
        (lambda raw: raw["llm"].update(api_key_env=None, api_key_token_file=None), "credential"),
        (lambda raw: raw["letta_code"].update(dream_prompt_file="../../etc/passwd"), "escapes"),
    ],
)
def test_config_rejects_bad_templates(mutate, message) -> None:
    raw = _raw()
    mutate(raw)
    with pytest.raises(SessionActionError, match=message):
        lb.validate_letta_config(raw, run_base_url=RUN_URL, run_model=RUN_MODEL)


def test_config_requires_run_model_when_null() -> None:
    with pytest.raises(SessionActionError, match="llm.model"):
        lb.validate_letta_config(_raw(), run_base_url=RUN_URL, run_model=None)


def test_prompt_sha_mismatch_is_refused(tmp_path: Path) -> None:
    (tmp_path / "harness" / "vendor").mkdir(parents=True)
    raw = _raw()
    target = tmp_path / raw["letta_code"]["dream_prompt_file"]
    target.write_text("tampered {{corpus}}", encoding="utf-8")
    cfg = lb.validate_letta_config(raw, run_base_url=RUN_URL, run_model=RUN_MODEL, root=tmp_path)
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        lb.load_dream_prompt(cfg)


def test_dream_argv_is_bundled_expansion_without_memfs() -> None:
    argv = lb.build_dream_argv("read {{corpus}} now", model_handle="openai-compatible/m")
    assert argv[:3] == ["letta", "-p", "read /corpus now"]
    assert "--memfs" not in argv
    assert argv[3:7] == ["--new-agent", "--base-tools", "none", "--yolo"]
    assert argv[argv.index("--backend") + 1] == "local"
    assert argv[argv.index("--model") + 1] == "openai-compatible/m"
    assert argv[-2:] == ["--output-format", "json"]


def test_parse_dream_result() -> None:
    out = 'warning line\n{"type":"result","is_error":false,"agent_id":"agent-local-1"}'
    assert lb.parse_dream_result(out)["agent_id"] == "agent-local-1"
    with pytest.raises(ValueError):
        lb.parse_dream_result("no json")


# ---------------------------------------------------------------------------
# frontmatter + core memory projection
# ---------------------------------------------------------------------------


def test_parse_frontmatter_variants() -> None:
    fm, body = lb.parse_frontmatter("﻿---\r\nname: a\r\ndescription: Hi there \r\n---\r\n\r\nBody\r\n")
    assert fm == {"name": "a", "description": "Hi there"}
    assert body == "Body"
    fm, body = lb.parse_frontmatter("---\ndescription: |\n  line one\n  line two\nname: x\n---\nb")
    assert fm["description"] == "line one\nline two\n"
    assert fm["name"] == "x"
    fm, _ = lb.parse_frontmatter("---\ntags:\n  - a\n  - b\n---\n")
    assert fm["tags"] == ["a", "b"]
    fm, body = lb.parse_frontmatter("no frontmatter\n")
    assert fm == {} and body == "no frontmatter\n"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _memfs(tmp_path: Path, files: dict[str, str], *, uncommitted: dict[str, str] | None = None) -> Path:
    repo = tmp_path / "memory"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    for rel, text in (uncommitted or {}).items():
        (repo / rel).write_text(text, encoding="utf-8")
    return repo


def test_core_memory_v2_matches_product_layout(tmp_path: Path) -> None:
    repo = _memfs(
        tmp_path,
        {
            "MEMORY.md": "# Memory\nIndex text.\n",
            "persona.md": "---\nname: persona\ndescription: Who I am\n---\nI help.\n",
            "human.md": "---\nname: human\ndescription: The user\n---\nPrefers pytest -q.\n",
            "projects/MEMORY.md": "# Projects\n",
            "projects/memroi.md": "---\nname: memroi\ndescription: x\n---\nDeferred body.\n",
            "skills/MEMORY.md": "# skills\n",
            "orphan/notes.md": "---\nname: n\ndescription: d\n---\nhidden\n",
        },
        uncommitted={"human.md": "---\nname: human\ndescription: The user\n---\nUNCOMMITTED\n"},
    )
    core = lb.render_core_memory(repo)
    assert core.fmt == "memfs-v2"
    assert core.text == (
        "<human>\n<description>The user</description>\nPrefers pytest -q.\n</human>\n\n"
        "<persona>\n<description>Who I am</description>\nI help.\n</persona>\n\n"
        "<memory>\n# Memory\nIndex text.\n<deferred-memory>\n"
        '<directory path="projects/" index="projects/MEMORY.md" />\n'
        "</deferred-memory>\n</memory>"
    )
    assert "Deferred body" not in core.text and "UNCOMMITTED" not in core.text


def test_core_memory_without_repo_or_commit_is_empty(tmp_path: Path) -> None:
    assert lb.render_core_memory(tmp_path / "missing").blocks == []
    repo = tmp_path / "empty"
    repo.mkdir()
    _git(repo, "init", "-q")
    assert lb.render_core_memory(repo).blocks == []


def test_core_memory_v1_layout(tmp_path: Path) -> None:
    repo = _memfs(
        tmp_path,
        {
            "system/persona.md": "---\ndescription: me\n---\nI am.\n",
            "system/human/prefs.md": "---\ndescription: prefs\n---\nLikes tea.\n",
            "notes/a.md": "x\n",
        },
    )
    core = lb.render_core_memory(repo)
    assert core.fmt == "memfs-v1"
    text = core.text
    assert "<self>\n<projection>$MEMORY_DIR/system/persona.md</projection>\nI am.\n</self>" in text
    assert "<projection>$MEMORY_DIR/system/human/prefs.md</projection>" in text
    assert "Likes tea." in text
    assert "<external_projection>\n$MEMORY_DIR/\n└── notes/\n    └── a.md\n</external_projection>" in text


# ---------------------------------------------------------------------------
# model front
# ---------------------------------------------------------------------------


class _Upstream:
    def __init__(self, status: int = 200, message: dict | None = None) -> None:
        self.requests: list[dict] = []
        self.status = status
        self.message = message or {"role": "assistant", "content": "hi"}
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                upstream.requests.append({"auth": self.headers.get("Authorization"), "body": body})
                payload = (
                    {
                        "id": "c1",
                        "model": "m",
                        "choices": [{"index": 0, "message": upstream.message, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 100,
                            "prompt_tokens_details": {"cached_tokens": 400},
                        },
                    }
                    if upstream.status == 200
                    else {"error": {"message": "nope"}}
                )
                data = json.dumps(payload).encode()
                self.send_response(upstream.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


RATES = {"input": 0.07, "cached_input": 0.002, "output": 0.35}


@pytest.fixture()
def front_env():
    upstream = _Upstream()
    front = ls.LettaModelFront(
        model="m",
        upstream_base_url=upstream.url,
        upstream_key="proxy-client-key",
        rates=RATES,
        reasoning_effort="minimal",
        bind_host="127.0.0.1",
    )
    front.start()
    yield front, upstream
    front.stop()
    upstream.close()


def _call(url: str, key: str, body: dict | None = None) -> tuple[int, bytes, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET")
    req.add_header("Authorization", f"Bearer {key}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "")


def test_front_lists_only_the_run_model_and_checks_keys(front_env) -> None:
    front, _ = front_env
    key = front.register_family("fam-a")
    other = front.register_family("fam-b")
    status, body, _ = _call(front.host_base_url("fam-a") + "/models", key)
    assert status == 200
    assert json.loads(body)["data"] == [{"id": "m", "object": "model"}]
    assert _call(front.host_base_url("fam-a") + "/models", "wrong")[0] == 401
    # A family key only opens its own path.
    assert _call(front.host_base_url("fam-a") + "/models", other)[0] == 401
    assert _call(front.host_base_url("fam-a") + "/embeddings", key, {"input": "x"})[0] == 404


def test_front_relays_unstreamed_and_reemits_sse(front_env) -> None:
    front, upstream = front_env
    upstream.message = {
        "role": "assistant",
        "content": "thinking done",
        "reasoning_content": "why",
        "tool_calls": [
            {"id": "call_9", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}
        ],
    }
    guard = BudgetGuard(max_calls=10, budget_cap_usd=1.0)
    key = front.register_family("fam", guard=guard)
    status, body, ctype = _call(
        front.host_base_url("fam") + "/chat/completions",
        key,
        {"model": "m", "messages": [], "stream": True, "stream_options": {"include_usage": True}},
    )
    assert status == 200 and ctype.startswith("text/event-stream")
    sent = upstream.requests[-1]
    assert sent["auth"] == "Bearer proxy-client-key"
    assert "stream" not in sent["body"] and "stream_options" not in sent["body"]
    assert sent["body"]["reasoning_effort"] == "minimal"
    events = [line[6:] for line in body.decode().split("\n\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(item) for item in events[:-1]]
    delta = chunks[0]["choices"][0]["delta"]
    assert delta["content"] == "thinking done"
    assert delta["reasoning_content"] == "why"
    assert delta["tool_calls"][0]["function"]["name"] == "Bash"
    assert delta["tool_calls"][0]["index"] == 0
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[2]["usage"]["prompt_tokens"] == 1000
    usage = front.family_usage("fam")
    expected_cost = (600 * 0.07 + 400 * 0.002 + 100 * 0.35) / 1_000_000
    assert usage["llm_calls"] == 1
    assert usage["llm_cached_tokens"] == 400
    assert usage["llm_cost_usd"] == pytest.approx(expected_cost)
    assert guard.as_dict()["calls"] == 1
    assert guard.as_dict()["spent_usd"] == pytest.approx(expected_cost)


def test_front_keeps_explicit_reasoning_effort_and_plain_json(front_env) -> None:
    front, upstream = front_env
    key = front.register_family("fam")
    status, body, ctype = _call(
        front.host_base_url("fam") + "/chat/completions",
        key,
        {"model": "m", "messages": [], "reasoning_effort": "high"},
    )
    assert status == 200 and ctype.startswith("application/json")
    assert upstream.requests[-1]["body"]["reasoning_effort"] == "high"
    assert json.loads(body)["choices"][0]["message"]["content"] == "hi"


def test_server_proxy_overrides_explicit_reasoning_effort(tmp_path: Path, monkeypatch) -> None:
    """Through the real server wiring the metering route is the final
    arbiter: an explicit product ``reasoning_effort`` never reaches the
    upstream, and the ledger records both the applied and original
    values (same invariant as the other memory routes on main)."""
    monkeypatch.setenv("MODEL_API_KEY", "upstream-secret")
    upstream = _Upstream()
    resolved = lb.validate_letta_config(_raw(), run_base_url=upstream.url, run_model="m")

    def docker(argv, timeout):
        if argv[:3] == ["docker", "image", "inspect"]:
            return 0, "[]", ""
        if argv[-2:] == ["letta", "--version"]:
            return 0, "0.34.98 (Letta Code)\n", ""
        return 0, '{"type":"result","agent_id":"agent-local-x"}', ""

    server = ls.LettaServer(
        resolved, workdir=tmp_path, run_token="t1", reasoning_effort="minimal",
        docker_runner=docker, uid_gid=(1000, 1000),
    )
    server.start()
    try:
        assert server.front is not None
        assert server.proxy is not None
        key = server.front.register_family("fam")
        status, _body, _ctype = _call(
            server.front.host_base_url("fam") + "/chat/completions",
            key,
            {"model": "m", "messages": [], "reasoning_effort": "high"},
        )
        assert status == 200
        assert upstream.requests[-1]["body"]["reasoning_effort"] == "minimal"
        rows = [
            json.loads(line)
            for line in Path(server.proxy.ledger_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        row = [item for item in rows if item.get("kind") == "llm"][-1]
        assert row["reasoning_effort"] == "minimal"
        assert row["reasoning_effort_original"] == "high"
    finally:
        server.close()
        upstream.close()


def test_front_budget_stop_and_upstream_errors_are_not_counted(front_env) -> None:
    front, upstream = front_env
    guard = BudgetGuard(max_calls=1, budget_cap_usd=0.0)
    key = front.register_family("fam", guard=guard)
    url = front.host_base_url("fam") + "/chat/completions"
    assert _call(url, key, {"messages": []})[0] == 200
    assert _call(url, key, {"messages": []})[0] == 429
    assert front.family_cap_hit("fam") is True
    upstream.status = 400
    key2 = front.register_family("fam2")
    assert _call(front.host_base_url("fam2") + "/chat/completions", key2, {"messages": []})[0] == 400
    assert front.family_usage("fam2")["llm_calls"] == 0
    assert front.family_usage("fam2")["rejected_calls"] == 1
    assert front.totals()["llm_calls"] == 1


# ---------------------------------------------------------------------------
# server argv (fake docker)
# ---------------------------------------------------------------------------


def test_server_start_preflight_connect_and_dream_argv(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "upstream-secret")
    calls: list[list[str]] = []

    def docker(argv, timeout):
        calls.append(list(argv))
        if argv[:3] == ["docker", "image", "inspect"]:
            return 0, "[]", ""
        if argv[-2:] == ["letta", "--version"]:
            return 0, "0.34.98 (Letta Code)\n", ""
        return 0, '{"type":"result","agent_id":"agent-local-x"}', ""

    server = ls.LettaServer(
        _resolved(), workdir=tmp_path, run_token="t1", reasoning_effort="minimal",
        docker_runner=docker, uid_gid=(1000, 1000),
    )
    server.start()
    try:
        assert server.letta_version.startswith("0.34.98")
        server.connect_family("fam", state_dir=tmp_path / "state")
        server.connect_family("fam", state_dir=tmp_path / "state")  # once only
        connects = [c for c in calls if "connect" in c]
        assert len(connects) == 1
        argv = connects[0]
        joined = " ".join(argv)
        assert "upstream-secret" not in joined
        assert "--add-host=host.docker.internal:host-gateway" in argv
        assert argv[argv.index("--base-url") + 1].startswith("http://host.docker.internal:")
        assert argv[argv.index("--base-url") + 1].endswith("/f/fam/v1")
        assert "LETTA_CODE_TELEM=0" in argv
        assert any(item.endswith(":/root/.letta") for item in argv)
        assert "chown -R 1000:1000 /root/.letta" in joined
        out = server.run_letta(
            "fam", ["letta", "-p", "x"], state_dir=tmp_path / "state",
            corpus_dir=tmp_path / "corpus", env={"LETTA_WORKFLOW_ALLOWED_MODELS": ""},
            timeout_s=10, name_suffix="d001",
        )
        assert out["exit_code"] == 0
        dream = calls[-1]
        assert any(item.endswith(":/corpus:ro") for item in dream)
        assert server.reconcile()["complete"] is True
    finally:
        server.close()


# ---------------------------------------------------------------------------
# backend with a fake runtime that "dreams" by committing memory
# ---------------------------------------------------------------------------


class FakeLettaServer:
    """Stands in for LettaServer: each dream commits a memory file."""

    def __init__(self, resolved=None, **kwargs) -> None:
        self.kwargs = kwargs
        self.image_digest = "sha256:" + "e" * 64
        self.letta_version = "0.34.98"
        self.connected: list[str] = []
        self.dreams: list[dict] = []
        self.usage: dict[str, dict] = {}
        self.fail_on: set[int] = set()
        self.ghost = False
        self.closed = False
        self._n = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def connect_family(self, slug, *, state_dir, guard=None) -> None:
        self.connected.append(slug)
        self.usage.setdefault(slug, {"llm_calls": 0, "llm_prompt_tokens": 0, "llm_completion_tokens": 0, "llm_cached_tokens": 0, "llm_cost_usd": 0.0})

    def family_usage(self, slug):
        return dict(self.usage[slug])

    def family_cap_hit(self, slug):
        return False

    def reconcile(self):
        return {"complete": True}

    def run_letta(self, slug, argv, *, state_dir, corpus_dir, env, timeout_s, name_suffix):
        with self._lock:
            self._n += 1
            n = self._n
        rollout = next(Path(corpus_dir).glob("*.jsonl")).read_text(encoding="utf-8")
        self.dreams.append({"slug": slug, "argv": list(argv), "env": dict(env), "rollout": rollout})
        usage = self.usage[slug]
        usage["llm_calls"] += 3
        usage["llm_prompt_tokens"] += 300
        usage["llm_completion_tokens"] += 30
        usage["llm_cost_usd"] += 0.001
        if n in self.fail_on:
            return {"exit_code": 1, "stdout": "", "stderr": "boom"}
        agent = f"agent-local-{n}"
        if self.ghost:
            # Dream reports a valid agent_id but no MemFS repository was
            # ever created under the state dir (the ghost-agent case).
            return {
                "exit_code": 0,
                "stdout": json.dumps(
                    {"type": "result", "is_error": False, "agent_id": agent, "num_turns": 2}
                ),
                "stderr": "",
            }
        repo = Path(state_dir) / "lc-local-backend" / "memfs" / agent / "memory"
        repo.mkdir(parents=True)
        _git(repo, "init", "-q")
        users = [
            json.loads(line)["payload"]["content"][0]["text"]
            for line in rollout.splitlines()
            if json.loads(line).get("type") == "response_item"
            and json.loads(line)["payload"].get("role") == "user"
        ]
        (repo / "MEMORY.md").write_text("# Memory\n", encoding="utf-8")
        (repo / "human.md").write_text(
            "---\nname: human\ndescription: user\n---\n" + "\n".join(users) + "\n", encoding="utf-8"
        )
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "dream")
        return {"exit_code": 0, "stdout": json.dumps({"type": "result", "is_error": False, "agent_id": agent, "num_turns": 2}), "stderr": ""}


def _segment(text: str, ts: float) -> dict:
    return {
        "messages": [
            {"role": "user", "content": text, "timestamp": ts},
            {"role": "assistant", "content": f"ok: {text}", "timestamp": ts + 5},
        ]
    }


def test_backend_dreams_cumulative_history_per_checkpoint(tmp_path: Path) -> None:
    server = FakeLettaServer()
    backend = lb.LettaBackend(
        _resolved(), scenario_id="scn/1", workdir=tmp_path, budget_tokens=4096,
        server=server, run_token="tok", reasoning_effort="minimal",
    )
    before = backend.stats()
    backend.ingest_rounds([_segment("first ask", 1764000000.0)])
    memory = backend.recall("q", probe_id="p1")
    assert "first ask" in memory.text
    assert memory.diagnostics["query_used"] is False
    assert memory.diagnostics["memfs_format"] == "memfs-v2"
    row = backend.stats_delta(before)
    assert row["extraction_calls"] == 3 and row["captures"] == 1 and row["dream_runs"] == 1

    before = backend.stats()
    backend.ingest_rounds([_segment("second ask", 1764000600.0)])
    memory = backend.recall("q", probe_id="p2")
    assert "first ask" in memory.text and "second ask" in memory.text
    row = backend.stats_delta(before)
    assert row["extraction_calls"] == 3 and row["captures"] == 1

    second = server.dreams[-1]
    lines = [json.loads(line) for line in second["rollout"].splitlines()]
    assert [r["type"] for r in lines].count("session_meta") == 1
    assert lines[0]["timestamp"].startswith("2025-11-24")
    turn_ids = {r["payload"].get("turn_id") for r in lines if r["type"] == "event_msg"}
    assert turn_ids == {"scn/1-r1", "scn/1-r2"}
    assert second["env"] == {"LETTA_WORKFLOW_ALLOWED_MODELS": "", "LETTA_DREAM_REASONING_EFFORT": "minimal"}
    assert "--memfs" not in second["argv"] and "/corpus" in second["argv"][2]
    assert server.connected == [lb.letta_family_slug("tok", "scn/1")]
    # Checkpoint corpora are immutable and separate.
    assert len(list(backend.family_dir.glob("corpus-*"))) == 2


def test_backend_packs_whole_blocks_into_budget(tmp_path: Path) -> None:
    server = FakeLettaServer()
    backend = lb.LettaBackend(
        _resolved(), scenario_id="s", workdir=tmp_path, budget_tokens=12,
        server=server, run_token="tok",
    )
    backend.ingest_rounds([_segment("word " * 200, 1764000000.0)])
    memory = backend.recall("q")
    assert memory.omitted_count == 1
    assert memory.text.startswith("<memory>") and "word" not in memory.text
    assert memory.tokens <= 12


def test_backend_failed_dream_raises_and_recall_needs_a_dream(tmp_path: Path) -> None:
    server = FakeLettaServer()
    server.fail_on = {1}
    backend = lb.LettaBackend(
        _resolved(), scenario_id="s", workdir=tmp_path, budget_tokens=4096,
        server=server, run_token="tok",
    )
    with pytest.raises(MemoryBackendError, match="dream failed"):
        backend.ingest_rounds([_segment("a", 1764000000.0)])
    stats = backend.stats()
    assert stats["dream_failures"] == 1 and stats["fork_errors"]
    assert stats["extraction_calls"] == 3  # spent calls stay booked
    with pytest.raises(MemoryBackendError, match="no dreamed agent"):
        backend.recall("q")


def test_backend_ghost_agent_recall_fails_closed(tmp_path: Path) -> None:
    """A dream that returns a valid agent_id but leaves no committed
    MemFS repository must not recall as silently-empty memory."""
    server = FakeLettaServer()
    server.ghost = True
    backend = lb.LettaBackend(
        _resolved(),
        scenario_id="s",
        workdir=tmp_path,
        budget_tokens=4096,
        server=server,
        run_token="tok",
    )
    backend.ingest_rounds([_segment("a", 1764000000.0)])
    with pytest.raises(MemoryBackendError, match="no committed MemFS revision"):
        backend.recall("q", probe_id="p1")


# ---------------------------------------------------------------------------
# runner wiring
# ---------------------------------------------------------------------------

SCENARIO = ROOT / "configs" / "scenarios" / "all-letta.json"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


def test_shipped_scenario_loads_letta_block() -> None:
    config = runner.load_config(SCENARIO)
    assert config["arms"] == ["letta"]
    assert "letta" in runner.VALID_ARMS
    assert config["letta_file_sha256"]
    block = config["letta"]
    assert block["probe_read_path"] == lb.LETTA_PROBE_READ_PATH
    assert block["deviations"][0] == lb.LETTA_DREAM_DEVIATION
    assert any("Letta Cloud is never used" in item for item in block["deviations"])
    jobs = runner.build_jobs(config)[0]
    assert runner._letta_checkpoint_count(jobs) == len(jobs)


def _offline_letta_config(tmp_path: Path, server: FakeLettaServer) -> dict:
    config = runner.load_config(MINI_CONFIG)
    config.update(
        mode="offline", provider="recording_mock", allow_live=False, workers=1,
        budget_cap_usd=0.0, judge_enabled=False, out_dir=str(tmp_path), arms=["letta"],
    )
    for arm in ("mem0", "ledgermind", "reme", "hindsight", "cognee"):
        config.pop(f"_{arm}_config", None)
        config[f"{arm}_file"] = None
        config[f"{arm}_file_sha256"] = ""
        config[f"{arm}"] = {}
    config["ledgermind_shards"] = None
    config["reme_shards"] = None
    shipped = runner.load_config(SCENARIO)
    for key in ("_letta_config", "letta", "letta_file", "letta_file_sha256", "letta_config_digest", "letta_image_digest"):
        config[key] = shipped[key]
    config["letta"] = dict(shipped["letta"])
    config["_letta_server_factory"] = lambda resolved, **kw: (server.kwargs.update(kw), server)[1]
    config["max_calls"] = None
    return config


def test_runner_offline_full_run_with_fake_letta_server(tmp_path: Path) -> None:
    server = FakeLettaServer()
    config = _offline_letta_config(tmp_path, server)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "letta"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["letta_file_sha256"] == config["letta_file_sha256"]
    assert manifest["letta"]["server"]["letta_version"] == "0.34.98"
    assert manifest["letta"]["server"]["reconcile"] == {"complete": True}
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    probes = [json.loads(line) for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert extraction["status"] == "metered_proxy"
    assert extraction["dream_runs"] == len(probes) == len(server.dreams)
    assert extraction["extraction_calls"] == 3 * len(probes)
    assert extraction["metering_complete"] is True
    assert all(row["status"] != "memory_error" for row in probes)
    assert server.closed is True
    assert server.kwargs["reasoning_effort"] == config.get("memory_reasoning_effort")


def test_runner_failed_dream_poisons_rest_of_family(tmp_path: Path) -> None:
    server = FakeLettaServer()
    server.fail_on = {1}
    config = _offline_letta_config(tmp_path, server)
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "letta"
    probes = [json.loads(line) for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = [row for row in probes if row["status"] == "memory_error"]
    assert errors, probes
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["letta"]["server"]["family_errors"]


def test_offline_letta_without_seam_is_refused(tmp_path: Path) -> None:
    server = FakeLettaServer()
    config = _offline_letta_config(tmp_path, server)
    config.pop("_letta_server_factory")
    with pytest.raises(SessionActionError, match="letta arm requires live mode"):
        runner.validate_config(config)


def test_harness_never_cuts_a_model_call_before_letta_code_would(
    tmp_path: Path, monkeypatch
) -> None:
    """Letta Code 0.34.98 waits up to the OpenAI SDK default 600 s per
    model call; neither the model front nor the /letta/ metering route
    may give up earlier."""
    assert ls.LETTA_PROXY_REQUEST_TIMEOUT_S == 600.0
    monkeypatch.setenv("MODEL_API_KEY", "upstream-secret")
    upstream = _Upstream()
    resolved = lb.validate_letta_config(_raw(), run_base_url=upstream.url, run_model="m")

    def docker(argv, timeout):
        if argv[:3] == ["docker", "image", "inspect"]:
            return 0, "[]", ""
        if argv[-2:] == ["letta", "--version"]:
            return 0, "0.34.98 (Letta Code)\n", ""
        return 0, '{"type":"result","agent_id":"agent-local-x"}', ""

    server = ls.LettaServer(
        resolved, workdir=tmp_path, run_token="t1", reasoning_effort="minimal",
        docker_runner=docker, uid_gid=(1000, 1000),
    )
    server.start()
    try:
        assert server.proxy is not None and server.front is not None
        assert server.proxy._request_timeout_s >= 600.0
        assert server.front._timeout >= 600.0
    finally:
        server.close()
        upstream.close()


def test_letta_dream_cost_is_memory_cost_not_agent_cost() -> None:
    # The model front settles every Letta call on the arm guard and the
    # backend books it as extraction_cost_usd; the split must move it out
    # of cost_agent_usd (the ROI figure).
    trace = {
        "probe_id": "P1",
        "evaluation": {
            "success": True,
            "correct_field_count": 1,
            "field_statuses": {"f": "correct"},
            "manual_review_fields": [],
            "incorrect_fields": [],
            "forbidden_current_fields": [],
            "judge": {"calls": 1, "fields": {}, "errors": {}, "cost_usd": 0.1},
        },
        "action_count": 1,
        "invalid_action_count": 0,
        "repeat_count": 0,
        "termination_reason": "model_finish",
        "steps": [{"payload_sha256": "x"}],
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "context_overflow_count": 0,
    }
    metrics = sab.aggregate_metrics(
        arm="letta",
        traces=[trace],
        mode="live",
        calls=[],
        cost_usd=1.0,
        memory_stats={"extraction_cost_usd": 0.7},
    )
    costs = metrics["costs"]
    assert costs["memory_cost_usd"] == 0.7
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["cost_agent_usd"] == pytest.approx(0.2)
    assert costs["cost_judge_usd"] == 0.1
    assert costs["cost_scope"] == "agent_and_judge_and_metered_memory"
