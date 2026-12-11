"""``${VAR}`` placeholders in run configs, and portability of shipped configs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config_env import ConfigEnvError, expand_config_env  # noqa: E402
from harness.mem0_oss_backend import validate_mem0_config  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

CONFIGS = ROOT / "configs"


def test_placeholders_expand_from_env_and_defaults():
    env = {"ROOT_DIR": "/srv/deps", "EMPTY": ""}
    value = {
        "a": "${ROOT_DIR}/bin",
        "b": ["${MISSING:-http://127.0.0.1:1}/v1", 3, None],
        "c": "${EMPTY:-fallback}",
        "d": "no placeholder $HOME",
    }
    assert expand_config_env(value, env) == {
        "a": "/srv/deps/bin",
        "b": ["http://127.0.0.1:1/v1", 3, None],
        "c": "fallback",
        "d": "no placeholder $HOME",
    }


def test_tilde_default_becomes_absolute():
    expanded = expand_config_env("${UNSET_DIR:-~/x}/y", {})
    assert expanded == os.path.expanduser("~/x/y")
    assert Path(expanded).is_absolute()


def test_unset_placeholder_without_default_names_the_variable():
    with pytest.raises(ConfigEnvError, match="MEMROI_NOT_SET"):
        expand_config_env({"x": "${MEMROI_NOT_SET}/a"}, {})


def test_validator_expands_placeholders(monkeypatch):
    raw = json.loads((CONFIGS / "mem0_oss.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("MEMROI_SECRETS_DIR", "/srv/secrets")
    monkeypatch.setenv("MEMROI_INFERENCE_URL", "http://inference.local/v1")
    resolved = validate_mem0_config(
        raw, run_base_url="https://api.example/v1"
    ).redacted_dict()
    text = json.dumps(resolved)
    assert "${" not in text
    assert "/srv/secrets/inference.token" in text
    assert "http://inference.local/v1" in text


def test_validator_reports_missing_variable():
    raw = json.loads((CONFIGS / "mem0_oss.json").read_text(encoding="utf-8"))
    raw["embedder"]["api_key_token_file"] = "${MEMROI_NOT_SET}/inference.token"
    with pytest.raises(SessionActionError, match="mem0 config: .*MEMROI_NOT_SET"):
        validate_mem0_config(raw, run_base_url="https://api.example/v1")


def test_runner_expands_provider_and_scenario(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMROI_SECRETS_DIR", "/srv/secrets")
    monkeypatch.setenv("MEMROI_TEST_OUT", str(tmp_path / "out"))
    scenario = json.loads((CONFIGS / "offline-mini.json").read_text("utf-8"))
    scenario["provider_file"] = str(CONFIGS / "provider.json")
    scenario["out_dir"] = "${MEMROI_TEST_OUT}"
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    config = runner.load_config(path)
    assert config["provider_token_file"] == "/srv/secrets/meta_token"
    assert config["out_dir"] == str(tmp_path / "out")


def test_shipped_configs_hold_no_machine_paths_or_tokens():
    for path in sorted(CONFIGS.rglob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text, path
        assert "/Users/" not in text, path
        for key, value in _strings(json.loads(text)):
            lowered = key.lower()
            if lowered.endswith(("api_key", "token", "secret", "password")):
                assert value in (None, "") or value.startswith("loopback"), (
                    f"{path}: {key} holds a literal value"
                )


def _strings(value, key=""):
    if isinstance(value, dict):
        for name, item in value.items():
            yield from _strings(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item, key)
    elif isinstance(value, str):
        yield key, value


def test_offline_mini_config_runs_without_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    monkeypatch.chdir(ROOT)
    config = runner.load_config(CONFIGS / "offline-mini.json")
    config["out_dir"] = str(tmp_path)
    summary = runner.run(config)
    assert [arm["arm"] for arm in summary["arms"]] == [
        "no_memory",
        "raw_history",
        "sqlite_fts5",
    ]
