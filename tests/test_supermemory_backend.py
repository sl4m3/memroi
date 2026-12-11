"""Offline tests for the supermemory arm (no node, no server, no network).

A fake plugin directory carries stand-in entrypoint files whose sha256
pins are patched into the resolved config; a fake hook runner plays
the three plugin hooks against an in-memory store keyed by the
``projectContainerTag`` the backend writes into each home, a fake
status fetcher plays the v5 document status endpoint, and a fake
Supermemory Local server exposes base_url, its printed key and a
metering proxy whose counters move when the plugin saves (the local
server's memory LLM calls).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import session_action_baselines as sab  # noqa: E402
from harness import supermemory_backend as smb  # noqa: E402
from harness import supermemory_server as sms  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
TEMPLATE = ROOT / "configs" / "supermemory.json"


def _raw_template() -> dict[str, Any]:
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def _fake_plugin(tmp_path: Path) -> Path:
    root = tmp_path / "plugin"
    hooks = root / "dist" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("session-start.js", "recall.js", "flush.js"):
        (hooks / name).write_text(f"// fake {name}\n", encoding="utf-8")
    (root / "package.json").write_text(
        '{"name": "codex-supermemory"}\n', encoding="utf-8"
    )
    (root / "codex-supermemory-1.2.1.tgz").write_bytes(b"fake tarball")
    return root


def _resolved(tmp_path: Path, **overrides: Any) -> smb.ResolvedSupermemoryConfig:
    root = _fake_plugin(tmp_path)
    raw = _raw_template()
    raw["plugin"]["root"] = str(root)
    raw["plugin"]["node"] = sys.executable
    resolved = smb.validate_supermemory_config(
        raw, run_model="muse-ember-1.1", run_base_url="https://api.meta.ai/v1"
    )
    shas = {
        key: smb.sha256_file(root / rel) for key, rel in resolved.entrypoints.items()
    }
    limits = dataclasses.replace(
        resolved.limits, settle_s=0.0, poll_interval_s=0.01, barrier_timeout_s=5.0
    )
    return dataclasses.replace(
        resolved,
        entrypoint_sha256=shas,
        package_json_sha256=smb.sha256_file(root / "package.json"),
        tarball_sha256=smb.sha256_file(root / "codex-supermemory-1.2.1.tgz"),
        limits=limits,
        **overrides,
    )


_PROXY_KEYS = (
    "llm_calls",
    "llm_prompt_tokens",
    "llm_completion_tokens",
    "llm_cached_tokens",
    "llm_cost_usd",
    "embedding_calls",
    "embedding_tokens",
)


class FakeProxy:
    def __init__(self) -> None:
        self.counters = {key: 0 for key in _PROXY_KEYS}
        self.counters["llm_cost_usd"] = 0.0
        self.broken = False

    def bump(self, calls: int = 1) -> None:
        self.counters["llm_calls"] += calls
        self.counters["llm_prompt_tokens"] += 100 * calls
        self.counters["llm_completion_tokens"] += 20 * calls
        self.counters["llm_cost_usd"] += 0.001 * calls

    def snapshot(self) -> dict[str, Any]:
        return {} if self.broken else dict(self.counters)


class FakeServer:
    base_url = "http://127.0.0.1:6767"
    api_key = "sm-local-key"

    def __init__(self) -> None:
        self.proxy = FakeProxy()
        self.proxy_baseline0 = self.proxy.snapshot()
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def manifest(self) -> dict[str, Any]:
        return {"binary_version": "0.0.9", "binary_sha256": "f" * 64}

    def close(self) -> None:
        self.closed = True


class FakePlugin:
    """In-memory stand-in for the three plugin hooks + document status."""

    def __init__(self, server: FakeServer | None = None) -> None:
        self.server = server or FakeServer()
        self.store: dict[str, list[str]] = {}
        self.cursors: dict[str, int] = {}
        self.calls: list[dict[str, Any]] = []
        self.stop_failures = 0
        self.status_script: list[tuple[str, str]] = []
        self.status_calls: list[dict[str, Any]] = []
        self.profile_unavailable = False
        self.not_active = False
        self.fail_session_start = False

    def _container(self, env: dict[str, str]) -> str:
        config = json.loads(
            (Path(env["HOME"]) / ".codex" / "supermemory.json").read_text(
                encoding="utf-8"
            )
        )
        return str(config["projectContainerTag"])

    def hook_runner(self, argv, payload_text, *, timeout, cwd, env):
        payload = json.loads(payload_text)
        entry = Path(argv[-1]).name
        self.calls.append({"entry": entry, "payload": payload, "env": dict(env)})
        container = self._container(env)
        facts = self.store.setdefault(container, [])
        if entry == "flush.js":
            if self.stop_failures > 0:
                self.stop_failures -= 1
                return 0, "", ""
            path = Path(payload["transcript_path"])
            lines = path.read_text(encoding="utf-8").splitlines()
            start = self.cursors.get(container, 0)
            for line in lines[start:]:
                row = json.loads(line)
                item = row.get("payload") or {}
                if row.get("type") == "response_item" and item.get("role") == "user":
                    text = " ".join(
                        part.get("text", "") for part in item.get("content", [])
                    )
                    facts.append(f"user said: {text}")
            self.cursors[container] = len(lines)
            # The local server's memory LLM runs on the saved document.
            self.server.proxy.bump()
            return (
                0,
                json.dumps({"systemMessage": "◪ supermemory · saved this turn"}),
                "",
            )
        if self.not_active:
            return (
                0,
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "additionalContext": "[SUPERMEMORY] Memory is installed but NOT active"
                        }
                    }
                ),
                "",
            )
        if entry == "session-start.js":
            if self.fail_session_start:
                return 1, "", "boom"
            if self.profile_unavailable:
                return (
                    0,
                    json.dumps(
                        {
                            "systemMessage": "◪ supermemory · profile unavailable; continuing"
                        }
                    ),
                    "",
                )
            if not facts:
                return 0, json.dumps({"systemMessage": "no memories saved yet"}), ""
            lines = "\n".join(f"{i + 1}. ◪ {fact}" for i, fact in enumerate(facts[:5]))
            block = f"<supermemory-context>\n[Memory Profile]\n{lines}\n</supermemory-context>"
            return (
                0,
                json.dumps({"hookSpecificOutput": {"additionalContext": block}}),
                "",
            )
        if entry == "recall.js":
            if self.profile_unavailable:
                return (
                    0,
                    json.dumps(
                        {
                            "systemMessage": "◪ supermemory · recall unavailable; continuing"
                        }
                    ),
                    "",
                )
            fresh = facts[5:10]
            if not fresh:
                return 0, "", ""
            lines = "\n".join(f"- ◪ {fact}" for fact in fresh)
            block = f"<supermemory-recall>\n{lines}\n</supermemory-recall>"
            return (
                0,
                json.dumps({"hookSpecificOutput": {"additionalContext": block}}),
                "",
            )
        raise AssertionError(f"unexpected entry {entry}")

    def status_fetcher(self, url, *, headers, timeout):
        self.status_calls.append({"url": url, "headers": dict(headers)})
        if self.status_script:
            status, dreaming = self.status_script.pop(0)
        else:
            status, dreaming = "done", "done"
        if status == "404":
            return 404, {}
        if status == "500":
            return 500, {}
        return 200, {
            "id": "x",
            "system": {"status": status, "dreamingStatus": dreaming},
        }


def _segments(count: int = 7) -> list[dict[str, Any]]:
    segments = []
    for index in range(count):
        base = 1_700_000_000 + index * 100
        segments.append(
            {
                "round_id": f"S-r{index + 1}",
                "messages": [
                    {
                        "role": "user",
                        "content": f"fact number {index}",
                        "timestamp": base,
                    },
                    {
                        "role": "assistant",
                        "content": f"noted {index}",
                        "timestamp": base + 5,
                    },
                ],
            }
        )
    return segments


def _backend(
    tmp_path: Path, plugin: FakePlugin, **kwargs: Any
) -> smb.SupermemoryBackend:
    resolved = kwargs.pop("resolved", None) or _resolved(tmp_path)
    return smb.SupermemoryBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=4096,
        top_k=8,
        hook_runner=plugin.hook_runner,
        status_fetcher=plugin.status_fetcher,
        run_token="tok12345",
        server=kwargs.pop("server", None) or plugin.server,
        sleep_fn=lambda _s: None,
        **kwargs,
    )


# -- config -------------------------------------------------------------------


def test_shipped_template_validates_with_installer_defaults() -> None:
    resolved = smb.validate_supermemory_config(
        _raw_template(),
        run_model="muse-ember-1.1",
        run_base_url="https://api.meta.ai/v1",
    )
    assert resolved.plugin_package == "codex-supermemory"
    assert resolved.plugin_version == "1.2.1"
    assert resolved.server_version == "0.0.9"
    assert set(resolved.server_binary_sha256) == {
        "linux-x64",
        "linux-arm64",
        "darwin-x64",
        "darwin-arm64",
    }
    assert resolved.server_binary.endswith("supermemory-server")
    assert resolved.api_version == "v5"
    assert resolved.llm_model == "muse-ember-1.1"
    assert resolved.llm_base_url == "https://api.meta.ai/v1"
    assert resolved.llm_api_key_env == "MODEL_API_KEY"
    assert resolved.plugin_config == {"recallMode": "direct", "captureEveryNTurns": 0}
    redacted = json.dumps(resolved.redacted_dict())
    assert "api.supermemory.ai" not in redacted


def test_template_has_no_cloud_service() -> None:
    raw = _raw_template()
    assert "service" not in raw
    assert "supermemory.ai" not in json.dumps(raw)


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("plugin_config", "recallMode", "advisory", "recallMode"),
        ("plugin_config", "captureEveryNTurns", 3, "captureEveryNTurns"),
        ("server", "version", "0.0.8", "0.0.9 or newer"),
        ("server", "version", "latest", "release version"),
        ("limits", "stop_attempts", 0, "stop_attempts"),
    ],
)
def test_template_rejects_non_product_settings(section, key, value, match) -> None:
    raw = _raw_template()
    raw[section][key] = value
    with pytest.raises(SessionActionError, match=match):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_template_rejects_unknown_keys() -> None:
    raw = _raw_template()
    raw["plugin_config"]["maxMemories"] = 50
    with pytest.raises(SessionActionError, match="unknown keys"):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_template_rejects_hosted_service_section() -> None:
    raw = _raw_template()
    raw["service"] = {"base_url": "https://api.supermemory.ai"}
    with pytest.raises(SessionActionError, match="unknown keys"):
        smb.validate_supermemory_config(raw, run_model="m", run_base_url="https://x/v1")


def test_llm_inherits_run_model_or_fails() -> None:
    with pytest.raises(SessionActionError, match="no run model"):
        smb.validate_supermemory_config(_raw_template(), run_base_url="https://x/v1")


# -- prepare ----------------------------------------------------------------------


def test_prepare_rejects_pin_mismatch(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    bad = dataclasses.replace(
        resolved, entrypoint_sha256={**resolved.entrypoint_sha256, "stop": "0" * 64}
    )
    backend = _backend(tmp_path, FakePlugin(), resolved=bad)
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend.prepare()


def test_backend_requires_server(tmp_path: Path) -> None:
    with pytest.raises(SessionActionError, match="Supermemory Local server"):
        smb.SupermemoryBackend(
            _resolved(tmp_path),
            scenario_id="S1",
            workdir=tmp_path / "work",
            budget_tokens=4096,
            top_k=8,
            run_token="tok12345",
        )


def test_prepare_requires_the_server_key(tmp_path: Path) -> None:
    server = FakeServer()
    server.api_key = ""
    plugin = FakePlugin(server)
    backend = _backend(tmp_path, plugin)
    with pytest.raises(SessionActionError, match="gave no API key"):
        backend.prepare()


def test_home_holds_installer_config_and_family_container(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.prepare()
    home = backend.family_dir / "home_seed"
    config = json.loads(
        (home / ".codex" / "supermemory.json").read_text(encoding="utf-8")
    )
    assert config == {
        "recallMode": "direct",
        "captureEveryNTurns": 0,
        "projectContainerTag": "memroi_sm_tok12345_S1",
        "baseUrl": "http://127.0.0.1:6767",
        "apiVersion": "v5",
    }
    hooks = json.loads((home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    assert set(hooks["hooks"]) == {"SessionStart", "UserPromptSubmit", "Stop"}
    assert hooks["hooks"]["Stop"][0]["hooks"][0]["async"] is True
    assert hooks["hooks"]["UserPromptSubmit"][0]["hooks"][0]["timeout"] == 60
    first = plugin.calls[0]
    assert first["entry"] == "session-start.js"
    env = first["env"]
    assert env["HOME"] == str(home)
    assert env["SUPERMEMORY_USER_TAG"] == env["USER"]
    assert "tok12345" in env["USER"]
    assert env["TZ"] == "UTC"
    assert env["SUPERMEMORY_API_URL"] == "http://127.0.0.1:6767"
    assert env["SUPERMEMORY_API_VERSION"] == "v5"
    assert env["SUPERMEMORY_CODEX_API_KEY"] == "sm-local-key"
    assert "127.0.0.1" in env["NO_PROXY"].split(",")


def test_seed_session_start_failure_fails_prepare_and_stays_unprepared(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    plugin.fail_session_start = True
    backend = _backend(tmp_path, plugin)
    with pytest.raises(SessionActionError, match="seed SessionStart hook failed"):
        backend.prepare()
    assert backend._prepared is False
    assert backend.stats()["hook_failures"] >= 1


def test_hook_env_ceils_git_discovery_at_workdir(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(1))
    assert plugin.calls
    assert all(
        call["env"]["GIT_CEILING_DIRECTORIES"] == str(backend.workdir)
        for call in plugin.calls
    )


# -- ingest / barrier -------------------------------------------------------------


def test_ingest_fires_stop_per_answered_segment_and_waits_for_dreaming(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    plugin.status_script = [
        ("404", ""),
        ("queued", ""),
        ("done", "dreaming"),
        ("done", "done"),
        ("done", "done"),
    ]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(3))
    stops = [call for call in plugin.calls if call["entry"] == "flush.js"]
    assert len(stops) == 3
    assert all(
        call["payload"]["session_id"] == "memroi-sm-S1-tok12345-seed" for call in stops
    )
    assert stats["captures"] == 3
    assert stats["barrier_waits"] == 1
    assert stats["barrier_polls"] == 5
    assert plugin.status_calls[-1]["url"] == (
        "http://127.0.0.1:6767/ns/memroi_sm_tok12345_S1/document/"
        "memroi-sm-S1-tok12345-seed"
    )
    assert plugin.status_calls[-1]["headers"]["Authorization"] == "Bearer sm-local-key"
    # No seed UserPromptSubmit: recall only reads, its output is discarded.
    assert not [call for call in plugin.calls if call["entry"] == "recall.js"]
    rows = [
        json.loads(line)
        for line in backend._transcript_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["type"] == "session_meta"
    assert sum(1 for row in rows if row["type"] == "session_meta") == 1
    user_rows = [
        row
        for row in rows
        if row["type"] == "response_item" and row["payload"].get("role") == "user"
    ]
    assert [row["payload"]["content"][0]["text"] for row in user_rows] == [
        "fact number 0",
        "fact number 1",
        "fact number 2",
    ]
    assert user_rows[0]["timestamp"].startswith("2023-11-14T22:13:20")


def test_segment_without_answer_rides_on_next_stop(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    segments = [
        {
            "round_id": "S-r1-part1",
            "messages": [{"role": "user", "content": "first half"}],
        },
        {
            "round_id": "S-r1-part2",
            "messages": [{"role": "assistant", "content": "answer"}],
        },
    ]
    stats = backend.ingest_rounds(segments)
    assert stats["segments_incomplete"] == 1
    assert stats["captures"] == 1
    assert plugin.store["memroi_sm_tok12345_S1"] == ["user said: first half"]


def test_stop_retry_resends_unsaved_delta(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_failures = 1
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(1))
    assert stats["stop_retries"] == 1
    assert stats["captures"] == 1
    assert stats["capture_missing"] == 0


def test_no_saved_stop_fails_the_family(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.stop_failures = 99
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="no capture saved"):
        backend.ingest_rounds(_segments(2))
    assert backend.stats()["error"]


def test_partial_capture_fails_the_stage_loud(tmp_path: Path) -> None:
    plugin = FakePlugin()
    # Both Stop attempts (stop_attempts=2) for the first segment fail;
    # the second segment saves, leaving captures>0 with capture_missing>0.
    plugin.stop_failures = 2
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="partial capture"):
        backend.ingest_rounds(_segments(2))
    stats = backend.stats()
    assert stats["captures"] == 1
    assert stats["capture_missing"] == 1
    assert stats["error"] and "partial capture" in stats["error"]


def test_failed_document_status_fails_the_family(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("failed", "")]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="processing failed"):
        backend.ingest_rounds(_segments(1))


def test_dreaming_failed_fails_barrier_without_timeout(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("done", "failed")]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="dreaming failed"):
        backend.ingest_rounds(_segments(1))
    # First poll already fails: no polling until the barrier timeout.
    assert backend.stats()["barrier_polls"] == 1
    assert backend.stats()["error"] and "dreaming failed" in backend.stats()["error"]


def test_barrier_done_streak_resets_on_failed_poll(tmp_path: Path) -> None:
    plugin = FakePlugin()
    # done, then a 5xx poll (fetcher returns None state), then done/done:
    # the error poll breaks the streak, so arming takes four polls.
    plugin.status_script = [
        ("done", "done"),
        ("500", ""),
        ("done", "done"),
        ("done", "done"),
    ]
    backend = _backend(tmp_path, plugin)
    stats = backend.ingest_rounds(_segments(1))
    assert stats["captures"] == 1
    assert stats["barrier_polls"] == 4


def test_barrier_times_out_when_dreaming_never_finishes(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("done", "dreaming")] * 10_000
    ticks = iter(float(i) for i in range(100_000))
    backend = _backend(tmp_path, plugin, clock=lambda: next(ticks))
    with pytest.raises(MemoryBackendError, match="barrier timeout"):
        backend.ingest_rounds(_segments(1))


def test_round_cap_per_run(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    capped = dataclasses.replace(
        resolved, limits=dataclasses.replace(resolved.limits, max_rounds_per_run=2)
    )
    backend = _backend(tmp_path, FakePlugin(), resolved=capped)
    with pytest.raises(MemoryBackendError, match="round cap per run"):
        backend.ingest_rounds(_segments(3))
    assert backend.stats()["cap_exceeded"] is True


# -- recall ---------------------------------------------------------------------


def test_recall_returns_profile_and_recall_blocks_verbatim(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(7))
    memory = backend.recall("what is fact number 6", probe_id="P1")
    assert len(memory.chunks) == 2
    assert memory.chunks[0].startswith("<supermemory-context>")
    assert memory.chunks[1].startswith("<supermemory-recall>")
    assert memory.item_count == 7
    diag = memory.diagnostics
    assert diag["backend"] == "supermemory"
    assert diag["profile_items"] == 5
    assert diag["recall_items"] == 2
    assert diag["container_tag"] == "memroi_sm_tok12345_S1"
    assert diag["document_status"] == "done"
    assert diag["dreaming_status"] == "done"
    fork_calls = [
        call
        for call in plugin.calls
        if call["payload"].get("session_id") == "P1-tok12345-fork"
    ]
    assert [call["entry"] for call in fork_calls] == ["session-start.js", "recall.js"]
    assert all(call["env"]["HOME"].endswith("home_fork") for call in fork_calls)
    assert fork_calls[1]["payload"]["prompt"] == "what is fact number 6"
    # A probe never writes memory.
    assert not [c for c in fork_calls if c["entry"] == "flush.js"]


def test_recall_budget_drops_whole_blocks(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.budget_tokens = 40
    backend.ingest_rounds(_segments(7))
    memory = backend.recall("query long enough", probe_id="P1")
    assert memory.omitted_count >= 1
    assert memory.tokens <= 40


def test_returned_count_counts_items_left_after_the_budget_cut(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(7))
    full = backend.recall("what is fact number 6", probe_id="P1")
    assert full.diagnostics["selected_indices"] == [0, 1]
    assert len(full.chunks) == 2
    # A budget that cannot hold both blocks whole: single items go,
    # the blocks themselves do not vanish whole.
    recall_tokens = sab.token_count(full.chunks[1])
    assert sab.token_count(full.chunks[0]) > recall_tokens
    backend.budget_tokens = recall_tokens
    memory = backend.recall("what is fact number 6", probe_id="P2")
    diag = memory.diagnostics
    # profile_items / recall_items stay pre-packing diagnostics, as emitted.
    assert diag["profile_items"] == 5
    assert diag["recall_items"] == 2
    assert memory.tokens <= recall_tokens
    assert memory.omitted_count >= 1
    delivered = sum(smb.count_memory_items(chunk) for chunk in memory.chunks)
    assert diag["returned_count"] == delivered == memory.item_count
    assert 0 < delivered < 7


def test_recall_empty_memory_is_not_an_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    memory = backend.recall("nothing stored yet", probe_id="P0")
    assert memory.text == ""
    assert memory.item_count == 0


def test_recall_unavailable_with_nothing_injected_is_memory_error(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(1))
    plugin.profile_unavailable = True
    with pytest.raises(MemoryBackendError, match="unavailable"):
        backend.recall("query long enough", probe_id="P1")
    assert backend.stats()["fork_errors"]


def test_recall_not_active_is_memory_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    plugin.not_active = True
    with pytest.raises(MemoryBackendError, match="not active"):
        backend.recall("query long enough", probe_id="P1")


def test_stats_delta_and_close_drop_key(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    before = backend.stats()
    backend.ingest_rounds(_segments(2))
    row = backend.stats_delta(before)
    assert row["captures"] == 2
    assert row["extraction_calls"] == 2
    assert row["extraction_cost_usd"] == pytest.approx(0.002)
    assert row["metering_complete"] is True
    backend.close()
    assert backend._api_key is None


# -- runner -----------------------------------------------------------------------


def _offline_config(tmp_path: Path, plugin: FakePlugin) -> dict[str, Any]:
    config = runner.load_config(MINI_CONFIG)
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    for prefix in ("mem0", "ledgermind", "reme"):
        config.pop(f"_{prefix}_config", None)
        config[f"{prefix}_file"] = None
        config[f"{prefix}_file_sha256"] = ""
        config[f"{prefix}_config_digest"] = ""
        config[prefix] = {}
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = ["supermemory"]
    resolved = _resolved(tmp_path)
    config["_supermemory_config"] = resolved

    def factory(resolved_config, **kwargs):
        return smb.SupermemoryBackend(
            resolved_config,
            hook_runner=plugin.hook_runner,
            status_fetcher=plugin.status_fetcher,
            sleep_fn=lambda _s: None,
            **kwargs,
        )

    def server_factory(resolved_config, **kwargs):
        plugin.server_kwargs = dict(kwargs)
        return plugin.server

    config["_supermemory_backend_factory"] = factory
    config["_supermemory_server_factory"] = server_factory
    shipped = runner.load_config(
        ROOT / "configs" / "scenarios" / "all-supermemory.json"
    )
    config["supermemory_file_sha256"] = shipped["supermemory_file_sha256"]
    config["supermemory_config_digest"] = shipped["supermemory_config_digest"]
    config["supermemory_plugin_sha256"] = shipped["supermemory_plugin_sha256"]
    config["supermemory"] = dict(shipped["supermemory"])
    runner.validate_config(config)
    return config


def test_offline_validation_requires_backend_seam(tmp_path: Path) -> None:
    plugin = FakePlugin()
    config = _offline_config(tmp_path, plugin)
    config.pop("_supermemory_backend_factory")
    with pytest.raises(SessionActionError, match="supermemory arm requires live mode"):
        runner.validate_config(config)


def test_shipped_scenario_loads_supermemory_block() -> None:
    shipped = runner.load_config(
        ROOT / "configs" / "scenarios" / "all-supermemory.json"
    )
    assert shipped["arms"] == ["supermemory"]
    block = shipped["supermemory"]
    assert block["plugin"]["package"] == "codex-supermemory"
    assert block["plugin"]["version"] == "1.2.1"
    assert block["part2_format"] == "clean_split"
    assert block["metering"]["status"] == "metered_proxy"
    assert block["topology"] == "local_server"
    assert block["server"]["version"] == "0.0.9"
    assert block["metering"]["memory_reasoning_effort"] == "minimal"
    assert any("dreaming" in item for item in block["deviations"])
    assert len(shipped["supermemory_file_sha256"]) == 64


def test_runner_offline_full_run_with_real_backend_and_fake_plugin(
    tmp_path: Path,
) -> None:
    plugin = FakePlugin()
    config = _offline_config(tmp_path, plugin)
    families = runner._supermemory_families(runner.build_jobs(config)[0])
    expected = runner._supermemory_expected_captures(config, families)
    assert expected > 0

    runner.run(config)
    bundle_dir = Path(config["out_dir"]) / config["name"] / "supermemory"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["supermemory"]
    assert block["render_deviation"] == smb.SUPERMEMORY_RENDER_DEVIATION
    assert block["continuous"]["expected_captures"] == expected
    assert block["continuous"]["part2_format"] == "clean_split"
    for family in block["continuous"]["families"]:
        assert family["container_tag"].startswith("memroi_sm_")
    assert "sm-local-key" not in json.dumps(manifest)
    assert block["server"]["started"]["binary_version"] == "0.0.9"
    assert plugin.server.started and plugin.server.closed
    assert plugin.server_kwargs["memory_reasoning_effort"] == "minimal"

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["captures"] == expected
    assert extraction["extraction_calls"] == expected
    assert extraction["metering_complete"] is True
    assert extraction["family_errors"] == []
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == pytest.approx(0.001 * expected)
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] != "memory_error" for row in probes)
    # Each probe read through its own fresh session, never through Stop.
    fork_sessions = {
        call["payload"]["session_id"]
        for call in plugin.calls
        if call["entry"] == "recall.js"
    }
    assert len(fork_sessions) == len(probes)


def test_capture_without_any_metered_call_is_metered_zero(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.server.proxy.bump = lambda calls=1: None  # memory LLM bypassed the proxy
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds(_segments(2))
    assert backend.stats()["metering_complete"] is False


def test_broken_proxy_snapshot_fails_loud(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    plugin.server.proxy.broken = True
    with pytest.raises(MemoryBackendError, match="snapshot unavailable"):
        backend.ingest_rounds(_segments(1))


def test_recall_books_search_time_llm_calls(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.ingest_rounds(_segments(2))
    before = backend.stats()
    plugin.server.proxy.bump(3)  # e.g. late dreaming / search-time calls
    backend.recall("query long enough", probe_id="P1")
    assert backend.stats_delta(before)["extraction_calls"] == 3


# -- local server -------------------------------------------------------------------


class FakeProcess:
    def __init__(self, lines: list[str], exit_code: int | None = None) -> None:
        import io

        self.stdout = io.StringIO("".join(line + "\n" for line in lines))
        self._exit_code = exit_code
        self.terminated = False

    def poll(self) -> int | None:
        return self._exit_code if not self.terminated else 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


_BANNER = [
    "",
    "\x1b[1m╭────────────────────────────────────────────╮\x1b[0m",
    "│  → supermemory ready                        │",
    "│                                             │",
    "│  url       http://localhost:41234           │",
    "│  database  encrypted local storage (/x)     │",
    "│  api key   sm_abcDEF123_xyz                 │",
    "╰────────────────────────────────────────────╯",
    "  every request needs this key: Authorization: Bearer <api key>",
]


def test_banner_parsing_boxed_and_plain() -> None:
    assert sms.parse_ready_banner(_BANNER) == "sm_abcDEF123_xyz"
    plain = [
        "  → supermemory ready",
        "    url      http://localhost:1",
        "    api key  sm_k1",
    ]
    assert sms.parse_ready_banner(plain) == "sm_k1"
    assert sms.parse_ready_banner(["    api key  sm_k1"]) is None


def _server_config(tmp_path: Path) -> tuple[smb.ResolvedSupermemoryConfig, Path]:
    binary = tmp_path / "bin" / "supermemory-server"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake server binary")
    (binary.parent / "supermemory-server.version").write_text(
        "0.0.9\n", encoding="utf-8"
    )
    resolved = dataclasses.replace(
        _resolved(tmp_path),
        server_binary=str(binary),
        server_binary_sha256={"linux-x64": smb.sha256_file(binary)},
        server_model_cache_dir=str(tmp_path / "models"),
        llm_base_url="https://upstream.invalid/v1",
    )
    return resolved, binary


def test_local_server_starts_with_metered_llm_slot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    resolved, binary = _server_config(tmp_path)
    launched: dict[str, Any] = {}

    def factory(argv, *, env, cwd):
        launched.update(argv=list(argv), env=dict(env), cwd=cwd)
        return FakeProcess(_BANNER)

    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        memory_reasoning_effort="minimal",
        process_factory=factory,
        port_probe=lambda _port: True,
        platform_label="linux-x64",
        sleep_fn=lambda _s: None,
    )
    try:
        server.start()
        assert server.api_key == "sm_abcDEF123_xyz"
        assert server.base_url == f"http://127.0.0.1:{server.port}"
        env = launched["env"]
        assert launched["argv"] == [str(binary)]
        assert env["OPENAI_BASE_URL"] == server.proxy.host_base_url
        assert env["OPENAI_API_KEY"] == server.proxy.client_api_key
        assert env["OPENAI_MODEL"] == "muse-ember-1.1"
        assert env["SUPERMEMORY_HOST"] == "127.0.0.1"
        assert env["SUPERMEMORY_DATA_DIR"] == str(server.data_dir)
        assert env["SUPERMEMORY_DISABLE_TELEMETRY"] == "1"
        assert env["SUPERMEMORY_NO_UPDATE_CHECK"] == "1"
        assert "provider-secret" not in json.dumps(env)
        assert "ANTHROPIC_API_KEY" not in env
        assert (server.data_dir / "models").is_symlink()
        manifest = server.manifest()
        assert manifest["binary_version"] == "0.0.9"
        assert manifest["memory_reasoning_effort"] == "minimal"
        assert server.proxy_baseline0["llm_calls"] == 0
    finally:
        server.close()
    log = server.log_path.read_text(encoding="utf-8")
    assert "sm_abcDEF123_xyz" not in log
    assert server.api_key is None


def test_local_server_rejects_binary_mismatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    resolved, binary = _server_config(tmp_path)
    binary.write_bytes(b"another build")
    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        process_factory=lambda *a, **k: pytest.fail("must not start"),
        platform_label="linux-x64",
    )
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        server.start()


def test_local_server_rejects_other_installed_version(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    resolved, binary = _server_config(tmp_path)
    (binary.parent / "supermemory-server.version").write_text(
        "0.0.8\n", encoding="utf-8"
    )
    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        platform_label="linux-x64",
    )
    with pytest.raises(SessionActionError, match="not the pinned 0.0.9"):
        server.start()


def test_local_server_exit_before_ready_fails(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "provider-secret")
    resolved, _binary = _server_config(tmp_path)
    server = sms.SupermemoryLocalServer(
        resolved,
        workdir=tmp_path / "work",
        run_token="tok12345",
        process_factory=lambda argv, *, env, cwd: FakeProcess(["boom"], exit_code=1),
        port_probe=lambda _port: True,
        platform_label="linux-x64",
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(SessionActionError, match="exited with code 1"):
        server.start()
    assert server.closed


def test_over_budget_blocks_lose_items_not_whole_blocks() -> None:
    from harness.supermemory_backend import fit_blocks_by_item
    from harness.session_action_baselines import token_count

    profile = "<supermemory-context>\nRecalled memory.\n\n[Memory Profile]\n" + "\n".join(
        f"{i}. ◪ profile fact number {i} " + "x" * 40 for i in range(1, 6)
    ) + "\n</supermemory-context>"
    recall = "<supermemory-recall>\n◪ Recalled:\n" + "\n".join(
        f"- ◪ recalled memory {i} " + "y" * 40 for i in range(1, 6)
    ) + "\n</supermemory-recall>"
    whole, dropped = fit_blocks_by_item([profile, recall], 10_000)
    assert whole == [profile, recall] and dropped == 0
    budget = token_count(profile + "\n\n" + recall) - 20
    fitted, dropped = fit_blocks_by_item([profile, recall], budget)
    assert dropped >= 1
    assert len(fitted) == 2
    assert token_count("\n\n".join(fitted)) <= budget
    assert "recalled memory 1 " in fitted[1]
    assert "recalled memory 5 " not in fitted[1]
    assert fitted[0] == profile
    assert fitted[1].startswith("<supermemory-recall>") and fitted[1].endswith("</supermemory-recall>")
