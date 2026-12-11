"""Deterministic literal matching first; the judge is disclosed and gated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_session_baselines as runner  # noqa: E402

from harness import session_action_baselines as sab  # noqa: E402
from harness.session_action_judge import (  # noqa: E402
    judge_manifest_block,
    judge_uses_agent_model,
)

PX = {"type": "quantity", "value": 50, "unit": "px"}
MS = {"type": "quantity", "value": 250, "unit": "ms"}
SECONDS = {"type": "quantity", "value": 3, "unit": "s"}
TAG = {"type": "closed_literal", "accepted": ["audiople:latest"]}
FILES = {"type": "csv_set", "accepted": ["a.py, b.py"]}


@pytest.mark.parametrize(
    "rule, observed",
    [
        (PX, "50"),
        (PX, "50px"),
        (PX, "50 px"),
        (PX, "50 pixels"),
        (PX, "50 Pixel."),
        (PX, "`50px`"),
        (PX, "５０px"),  # full-width digits (NFKC)
        (MS, "250 milliseconds"),
        (MS, "250msec"),
        (SECONDS, "3 secs"),
        (SECONDS, "3 second"),
        (TAG, "`audiople:latest`."),
        (TAG, "“audiople:latest”"),
        (TAG, "'audiople:latest'"),
        (TAG, "AUDIOPLE:LATEST"),
        (FILES, "b.py, a.py."),
    ],
)
def test_presentation_variants_are_matched_by_code(rule, observed):
    assert sab.classify_v3(rule, observed) == "correct"


@pytest.mark.parametrize(
    "rule, observed",
    [
        (PX, "10 px"),
        (PX, "50 ms"),
        (PX, "50 percent"),
        (PX, "about 50px"),
        (MS, "250 s"),
        (SECONDS, "3 ms"),
        (TAG, "audiople:stable"),
        (TAG, "audiople"),
        (TAG, "audiople:latest-rc"),
        (FILES, "a.py"),
    ],
)
def test_different_values_stay_incorrect(rule, observed):
    assert sab.classify_v3(rule, observed) == "incorrect"


@pytest.mark.parametrize("observed", ["unknown", "`unknown`", "Unknown.", "  "])
def test_canonical_refusal_stays_unknown(observed):
    assert sab.classify_v3(TAG, observed) == "unknown"


def test_canonicalizer_keeps_inner_punctuation():
    assert sab.canonical_literal_v3("src/app.v2.py") == "src/app.v2.py"
    assert sab.canonical_literal_v3("`fix: tests`;") == "fix: tests"


def _live_scenario(tmp_path: Path, **extra) -> Path:
    scenario = {
        "schema_version": 1,
        "name": "judge-policy-test",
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
        "arms": ["no_memory"],
        "workers": 1,
        "generation_concurrency": 50,
    }
    scenario.update(extra)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    return path


def test_same_model_judge_must_be_declared(tmp_path):
    with pytest.raises(sab.SessionActionError, match="judge_allow_same_model"):
        runner.load_config(_live_scenario(tmp_path))


def test_same_model_judge_accepted_when_declared_and_disclosed(tmp_path):
    config = runner.load_config(
        _live_scenario(tmp_path, judge_allow_same_model=True)
    )
    block = judge_manifest_block(config)
    assert block["same_model_as_agent"] is True
    assert block["agent_model"] == "muse-ember-1.1"
    assert block["literal_canonicalizer"] == sab.LITERAL_CANONICALIZER
    assert block["literal_score_preserved"] is True


def test_separate_judge_model_needs_no_declaration(tmp_path):
    config = runner.load_config(
        _live_scenario(tmp_path, judge_model="other-family-judge")
    )
    assert judge_uses_agent_model(config) is False
    assert judge_manifest_block(config)["same_model_as_agent"] is False


def test_allow_same_model_must_be_boolean(tmp_path):
    with pytest.raises(sab.SessionActionError, match="boolean"):
        runner.load_config(
            _live_scenario(tmp_path, judge_allow_same_model="yes")
        )


def test_shipped_live_configs_declare_the_same_model_judge():
    for path in sorted((ROOT / "configs" / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        if scenario.get("judge_enabled") and not scenario.get("judge_model"):
            assert scenario.get("judge_allow_same_model") is True, path.name
