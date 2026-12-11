"""Offline tests for the supermemory arm (no node, no network).

A fake plugin directory carries stand-in entrypoint files whose sha256
pins are patched into the resolved config; a fake hook runner plays
the three plugin hooks against an in-memory store keyed by the
``projectContainerTag`` the backend writes into each home, and a fake
status fetcher plays the v5 document status endpoint.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import session_action_baselines as sab  # noqa: E402
from harness import supermemory_backend as smb  # noqa: E402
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
    (root / "package.json").write_text('{"name": "codex-supermemory"}\n', encoding="utf-8")
    (root / "codex-supermemory-1.2.1.tgz").write_bytes(b"fake tarball")
    return root


def _resolved(tmp_path: Path, **overrides: Any) -> smb.ResolvedSupermemoryConfig:
    root = _fake_plugin(tmp_path)
    raw = _raw_template()
    raw["plugin"]["root"] = str(root)
    raw["plugin"]["node"] = sys.executable
    raw["service"]["api_key_token_file"] = None
    resolved = smb.validate_supermemory_config(raw)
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


class FakePlugin:
    """In-memory stand-in for the three plugin hooks + document status."""

    def __init__(self) -> None:
        self.store: dict[str, list[str]] = {}
        self.cursors: dict[str, int] = {}
        self.calls: list[dict[str, Any]] = []
        self.stop_failures = 0
        self.status_script: list[tuple[str, str]] = []
        self.status_calls: list[dict[str, Any]] = []
        self.profile_unavailable = False
        self.not_active = False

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
                    text = " ".join(part.get("text", "") for part in item.get("content", []))
                    facts.append(f"user said: {text}")
            self.cursors[container] = len(lines)
            return 0, json.dumps({"systemMessage": "◪ supermemory · saved this turn"}), ""
        if self.not_active:
            return 0, json.dumps(
                {
                    "hookSpecificOutput": {
                        "additionalContext": "[SUPERMEMORY] Memory is installed but NOT active"
                    }
                }
            ), ""
        if entry == "session-start.js":
            if self.profile_unavailable:
                return 0, json.dumps(
                    {"systemMessage": "◪ supermemory · profile unavailable; continuing"}
                ), ""
            if not facts:
                return 0, json.dumps({"systemMessage": "no memories saved yet"}), ""
            lines = "\n".join(f"{i + 1}. ◪ {fact}" for i, fact in enumerate(facts[:5]))
            block = f"<supermemory-context>\n[Memory Profile]\n{lines}\n</supermemory-context>"
            return 0, json.dumps({"hookSpecificOutput": {"additionalContext": block}}), ""
        if entry == "recall.js":
            if self.profile_unavailable:
                return 0, json.dumps(
                    {"systemMessage": "◪ supermemory · recall unavailable; continuing"}
                ), ""
            fresh = facts[5:10]
            if not fresh:
                return 0, "", ""
            lines = "\n".join(f"- ◪ {fact}" for fact in fresh)
            block = f"<supermemory-recall>\n{lines}\n</supermemory-recall>"
            return 0, json.dumps({"hookSpecificOutput": {"additionalContext": block}}), ""
        raise AssertionError(f"unexpected entry {entry}")

    def status_fetcher(self, url, *, headers, timeout):
        self.status_calls.append({"url": url, "headers": dict(headers)})
        if self.status_script:
            status, dreaming = self.status_script.pop(0)
        else:
            status, dreaming = "done", "done"
        if status == "404":
            return 404, {}
        return 200, {"id": "x", "system": {"status": status, "dreamingStatus": dreaming}}


def _segments(count: int = 7) -> list[dict[str, Any]]:
    segments = []
    for index in range(count):
        base = 1_700_000_000 + index * 100
        segments.append(
            {
                "round_id": f"S-r{index + 1}",
                "messages": [
                    {"role": "user", "content": f"fact number {index}", "timestamp": base},
                    {"role": "assistant", "content": f"noted {index}", "timestamp": base + 5},
                ],
            }
        )
    return segments


def _backend(tmp_path: Path, plugin: FakePlugin, **kwargs: Any) -> smb.SupermemoryBackend:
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
        api_key="sm-test-key",
        sleep_fn=lambda _s: None,
        **kwargs,
    )


# -- config -------------------------------------------------------------------


def test_shipped_template_validates_with_installer_defaults() -> None:
    resolved = smb.validate_supermemory_config(_raw_template())
    assert resolved.plugin_package == "codex-supermemory"
    assert resolved.plugin_version == "1.2.1"
    assert resolved.base_url == "https://api.supermemory.ai"
    assert resolved.hosted is True
    assert resolved.api_version == "v5"
    assert resolved.plugin_config == {"recallMode": "direct", "captureEveryNTurns": 0}
    assert resolved.api_key_env == "SUPERMEMORY_CODEX_API_KEY"
    assert "sm-" not in json.dumps(resolved.redacted_dict())


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("plugin_config", "recallMode", "advisory", "recallMode"),
        ("plugin_config", "captureEveryNTurns", 3, "captureEveryNTurns"),
        ("service", "api_version", "legacy", "api_version"),
        ("service", "base_url", "http://example.com", "https"),
        ("limits", "stop_attempts", 0, "stop_attempts"),
    ],
)
def test_template_rejects_non_product_settings(section, key, value, match) -> None:
    raw = _raw_template()
    raw[section][key] = value
    with pytest.raises(SessionActionError, match=match):
        smb.validate_supermemory_config(raw)


def test_template_rejects_unknown_keys() -> None:
    raw = _raw_template()
    raw["plugin_config"]["maxMemories"] = 50
    with pytest.raises(SessionActionError, match="unknown keys"):
        smb.validate_supermemory_config(raw)


def test_local_server_is_allowed_over_http() -> None:
    raw = _raw_template()
    raw["service"]["base_url"] = "http://localhost:6767"
    resolved = smb.validate_supermemory_config(raw)
    assert resolved.hosted is False


# -- prepare ----------------------------------------------------------------------


def test_prepare_rejects_pin_mismatch(tmp_path: Path) -> None:
    resolved = _resolved(tmp_path)
    bad = dataclasses.replace(
        resolved, entrypoint_sha256={**resolved.entrypoint_sha256, "stop": "0" * 64}
    )
    backend = _backend(tmp_path, FakePlugin(), resolved=bad)
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend.prepare()


def test_prepare_requires_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SUPERMEMORY_CODEX_API_KEY", raising=False)
    resolved = _resolved(tmp_path)
    backend = smb.SupermemoryBackend(
        resolved,
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=4096,
        top_k=8,
        hook_runner=FakePlugin().hook_runner,
        run_token="tok12345",
    )
    with pytest.raises(SessionActionError, match="Supermemory API key"):
        backend.prepare()


def test_prepare_reads_key_from_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUPERMEMORY_CODEX_API_KEY", "sm-from-env")
    plugin = FakePlugin()
    backend = smb.SupermemoryBackend(
        _resolved(tmp_path),
        scenario_id="S1",
        workdir=tmp_path / "work",
        budget_tokens=4096,
        top_k=8,
        hook_runner=plugin.hook_runner,
        run_token="tok12345",
    )
    backend.prepare()
    assert plugin.calls[0]["env"]["SUPERMEMORY_CODEX_API_KEY"] == "sm-from-env"


def test_home_holds_installer_config_and_family_container(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    backend.prepare()
    home = backend.family_dir / "home_seed"
    config = json.loads((home / ".codex" / "supermemory.json").read_text(encoding="utf-8"))
    assert config == {
        "recallMode": "direct",
        "captureEveryNTurns": 0,
        "projectContainerTag": "memroi_sm_tok12345_S1",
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
    assert "SUPERMEMORY_API_URL" not in env  # hosted = plugin default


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
        "https://api.supermemory.ai/ns/memroi_sm_tok12345_S1/document/"
        "memroi-sm-S1-tok12345-seed"
    )
    assert plugin.status_calls[-1]["headers"]["Authorization"] == "Bearer sm-test-key"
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
        {"round_id": "S-r1-part1", "messages": [{"role": "user", "content": "first half"}]},
        {"round_id": "S-r1-part2", "messages": [{"role": "assistant", "content": "answer"}]},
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


def test_failed_document_status_fails_the_family(tmp_path: Path) -> None:
    plugin = FakePlugin()
    plugin.status_script = [("failed", "")]
    backend = _backend(tmp_path, plugin)
    with pytest.raises(MemoryBackendError, match="processing failed"):
        backend.ingest_rounds(_segments(1))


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
        call for call in plugin.calls if call["payload"].get("session_id") == "P1-tok12345-fork"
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


def test_recall_empty_memory_is_not_an_error(tmp_path: Path) -> None:
    plugin = FakePlugin()
    backend = _backend(tmp_path, plugin)
    memory = backend.recall("nothing stored yet", probe_id="P0")
    assert memory.text == ""
    assert memory.item_count == 0


def test_recall_unavailable_with_nothing_injected_is_memory_error(tmp_path: Path) -> None:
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
    assert row["metering_complete"] is False
    assert row["extraction_cost_usd"] == 0.0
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
            api_key="sm-test-key",
            sleep_fn=lambda _s: None,
            **kwargs,
        )

    config["_supermemory_backend_factory"] = factory
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-supermemory.json")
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
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-supermemory.json")
    assert shipped["arms"] == ["supermemory"]
    block = shipped["supermemory"]
    assert block["plugin"]["package"] == "codex-supermemory"
    assert block["plugin"]["version"] == "1.2.1"
    assert block["part2_format"] == "clean_split"
    assert block["metering"]["status"] == "vendor_billed_unmetered"
    assert any("dreaming" in item for item in block["deviations"])
    assert len(shipped["supermemory_file_sha256"]) == 64


def test_runner_offline_full_run_with_real_backend_and_fake_plugin(tmp_path: Path) -> None:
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
    assert "sm-test-key" not in json.dumps(manifest)

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "vendor_billed_unmetered"
    assert extraction["captures"] == expected
    assert extraction["metering_complete"] is False
    assert extraction["family_errors"] == []
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "vendor_billed_unmetered"
    assert costs["memory_cost_usd"] is None
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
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
