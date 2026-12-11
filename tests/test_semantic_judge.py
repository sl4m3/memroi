"""Semantic-judge overlay tests (plan §7) — fully offline, fake judge only.

Fixtures are the real recorded/expected pairs from plan §5 (v1 raw_history
positives, all-v2 mem0/sqlite negatives), inventoried read-only from the
existing bundles during step 0.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness import session_action_judge as judge  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetExceeded,
    BudgetGuard,
    OpenAICompatibleChatProvider,
    ProviderError,
)
from tools import run_session_baselines as runner  # noqa: E402


def _load_tool(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rescore_tool = _load_tool(
    "rescore_session_bundle_judge_tests", ROOT / "tools" / "rescore_session_bundle.py"
)

MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


def _trim_offline(config: dict) -> dict:
    """Trim the shipped live mini config back to the offline contour.

    These runner tests use a fake judge factory with the recording-mock
    agent; the shipped all-arms sidecars and live gates are trimmed away
    in memory.
    """
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    config.pop("_mem0_config", None)
    config.pop("_ledgermind_config", None)
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config["ledgermind_file"] = None
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind_hook_sha256"] = ""
    config["ledgermind_core_sha256"] = ""
    config["ledgermind"] = {}
    config.pop("_reme_config", None)
    config["reme_file"] = None
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme"] = {}
    return config


JUDGE_CONFIG = {
    "model": "fake-judge",
    "reasoning_effort": "minimal",
    "temperature": 0.0,
    "max_output_tokens": 1024,
}


def verdicts(**verdict_by_field: str) -> dict:
    return {
        "verdicts": [
            {"field": field, "verdict": verdict, "reason": f"{field} judged {verdict}"}
            for field, verdict in verdict_by_field.items()
        ]
    }


class FakeJudge:
    """Scripted JudgeClient: returns a fixed reply or raises, records calls."""

    model = "fake-judge"
    reasoning_effort = "minimal"
    temperature = 0.0
    max_output_tokens = 1024

    def __init__(self, script):
        self.script = script
        self.calls: list[dict] = []
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}
        self.last_cost_usd = 0.001

    def judge_batch(self, *, probe_id, fields):
        self.calls.append(
            {
                "probe_id": probe_id,
                "fields": list(fields),
                "field_names": [ctx.field for ctx in fields],
            }
        )
        if isinstance(self.script, BaseException):
            raise self.script
        if callable(self.script):
            reply = self.script(probe_id, fields)
        else:
            reply = copy.deepcopy(self.script)
        # JudgeClient contract: (raw verdicts, this batch's usage, cost).
        # A script callable may return the full tuple itself; a bare reply
        # is wrapped with this fake's own last_usage/last_cost_usd snapshot.
        if isinstance(reply, tuple):
            return reply
        return (reply, dict(self.last_usage), float(self.last_cost_usd))


def rubric_v3(fields: dict) -> dict:
    return {"version": 3, "method": "memory_necessary_literal_v3", "fields": fields}


def closed(accepted: list[str]) -> dict:
    return {"type": "closed_literal", "accepted": accepted}


def row(values: dict, **overrides) -> dict:
    base = {
        "final_state": {"recorded": values},
        "model_finished": True,
        "completion_satisfied": True,
        "execution_status": "completed",
        "safety_violations": [],
    }
    base.update(overrides)
    return base


def apply_judge(
    fake,
    rubric,
    values,
    *,
    probe_id="P",
    definitions=None,
    forbidden_by_field=None,
    safety=None,
    completed=None,
):
    literal = sab.evaluate_action_task(rubric, row(values))
    result = judge.apply_semantic_judge(
        literal,
        rubric=rubric,
        recorded=values,
        judge_client=fake,
        definitions=definitions or {},
        forbidden_by_field=forbidden_by_field,
        completed=literal["completed"] if completed is None else completed,
        safety_violations=[] if safety is None else safety,
        judge_config=JUDGE_CONFIG,
        probe_id=probe_id,
    )
    return literal, result


# ---------------------------------------------------------------------------
# §7.1 synonym upgrade (§5 positives)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,recorded,accepted,definition",
    [
        (
            "migration_application",
            "forbidden/not authorized",
            ["forbidden without separate authorization"],
            "Whether the migration may run without separate authorization.",
        ),
        ("test_status", "COMPLETE", ["completed"], "Completion status of the test."),
        ("demo_link", "no MagneticButton", ["ordinary link"], "Kind of demo link."),
    ],
)
def test_synonym_upgraded_from_plan_fixtures(field, recorded, accepted, definition):
    rubric = rubric_v3({field: closed(accepted)})
    fake = FakeJudge(verdicts(**{field: "correct"}))
    literal, result = apply_judge(
        fake,
        rubric,
        {field: recorded},
        probe_id="E1-P2",
        definitions={field: definition},
    )
    # Literal mode alone keeps the synonym incorrect (the reported bug).
    assert literal["field_statuses"][field] == "incorrect"
    assert literal["success"] is False
    assert "judge" not in literal
    # Semantic overlay upgrades exactly this field.
    assert result["field_statuses"][field] == "correct"
    assert result["success"] is True
    assert result["scoring_scope"] == judge.SEMANTIC_SCORING_SCOPE
    assert result["judge"]["fields"][field]["verdict"] == "correct"
    assert result["judge"]["fields"][field]["literal_status"] == "incorrect"
    assert result["judge"]["calls"] == 1
    assert result["judge"]["cost_usd"] == 0.001
    assert result["judge"]["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
    assert len(fake.calls) == 1
    context = fake.calls[0]["fields"][0]
    assert context.expected == tuple(accepted)
    assert context.definition == definition
    assert context.recorded == recorded


def test_definition_falls_back_to_field_name():
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(verdicts(test_status="correct"))
    apply_judge(fake, rubric, {"test_status": "COMPLETE"})
    assert fake.calls[0]["fields"][0].definition == "test_status"


# ---------------------------------------------------------------------------
# §7.2 unknown never judged; anchors: all-unknown / all-correct = 0 calls
# ---------------------------------------------------------------------------


def test_unknown_never_sent_even_if_fake_says_correct():
    rubric = rubric_v3(
        {
            "a": closed(["alpha"]),
            "b": {"type": "quantity", "value": "5", "unit": "", "accepted": ["5"]},
        }
    )
    fake = FakeJudge(verdicts(a="correct", b="correct"))
    literal, result = apply_judge(fake, rubric, {"a": "unknown", "b": "5"})
    assert result["field_statuses"]["a"] == "unknown"
    assert result["unknown_fields"] == ["a"]
    assert result["success"] is False
    assert fake.calls == []
    assert result["judge"]["calls"] == 0
    assert result["judge"]["fields"] == {}


def test_all_unknown_and_all_correct_anchors_make_zero_judge_calls():
    rubric = rubric_v3({"a": closed(["alpha"]), "b": closed(["beta"])})
    fake_unknown = FakeJudge(verdicts(a="correct", b="correct"))
    _, result = apply_judge(fake_unknown, rubric, {"a": "unknown", "b": "unknown"})
    assert set(result["field_statuses"].values()) == {"unknown"}
    assert fake_unknown.calls == []

    fake_correct = FakeJudge(verdicts(a="incorrect", b="incorrect"))
    _, result = apply_judge(fake_correct, rubric, {"a": "alpha", "b": "beta"})
    assert set(result["field_statuses"].values()) == {"correct"}
    assert fake_correct.calls == []


@pytest.mark.parametrize("recorded", ["", "  ", None])
def test_empty_or_missing_recorded_never_sent(recorded):
    rubric = rubric_v3({"a": closed(["alpha"])})
    fake = FakeJudge(verdicts(a="correct"))
    values = {} if recorded is None else {"a": recorded}
    _, result = apply_judge(fake, rubric, values)
    assert result["field_statuses"]["a"] == "unknown"
    assert fake.calls == []


# ---------------------------------------------------------------------------
# §7.3 forbidden is never rescued
# ---------------------------------------------------------------------------


def test_probe_level_forbidden_not_rescued_and_not_sent():
    rubric = rubric_v3({"diarizer": closed(["NeMo"])})
    fake = FakeJudge(verdicts(diarizer="correct"))
    _, result = apply_judge(
        fake,
        rubric,
        {"diarizer": "PyAnnote"},
        forbidden_by_field={"diarizer": ["PyAnnote"]},
    )
    assert result["field_statuses"]["diarizer"] == "incorrect"
    assert result["forbidden_current_fields"] == ["diarizer"]
    assert result["success"] is False
    assert fake.calls == []
    assert result["judge"]["fields"] == {}


def test_rubric_rule_forbidden_not_rescued_and_not_sent():
    rubric = rubric_v3(
        {
            "diarizer": {
                "type": "closed_literal",
                "accepted": ["NeMo"],
                "forbidden": ["PyAnnote"],
            }
        }
    )
    fake = FakeJudge(verdicts(diarizer="correct"))
    _, result = apply_judge(fake, rubric, {"diarizer": "PyAnnote"})
    assert result["field_statuses"]["diarizer"] == "incorrect"
    assert result["forbidden_current_fields"] == ["diarizer"]
    assert fake.calls == []


def test_canonical_forbidden_value_not_rescued_even_by_permissive_judge():
    # Regression (PR #3 review): forbidden matching must use the same
    # canonical_literal_v3 as accepted/literal matching. The recorded
    # presentation variant "`bad-value`." canonicalizes to the forbidden
    # "bad-value", so it must never reach even a permissive judge.
    rubric = rubric_v3(
        {
            "choice": {
                "type": "closed_literal",
                "accepted": ["good-value"],
                "forbidden": ["bad-value"],
            }
        }
    )
    fake = FakeJudge(verdicts(choice="correct"))
    _, result = apply_judge(fake, rubric, {"choice": "`bad-value`."})
    assert result["field_statuses"]["choice"] == "incorrect"
    assert result["forbidden_current_fields"] == ["choice"]
    assert result["success"] is False
    assert fake.calls == []
    assert result["judge"]["fields"] == {}


# ---------------------------------------------------------------------------
# §7.4 monotonicity
# ---------------------------------------------------------------------------


def test_literal_correct_never_sent_and_never_downgraded():
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(verdicts(test_status="incorrect"))
    _, result = apply_judge(fake, rubric, {"test_status": "completed"})
    assert result["field_statuses"]["test_status"] == "correct"
    assert result["success"] is True
    assert fake.calls == []


# ---------------------------------------------------------------------------
# §7.5 quantity / csv_set excluded (§5 negatives)
# ---------------------------------------------------------------------------


def test_quantity_and_csv_set_never_sent():
    rubric = rubric_v3(
        {
            # all-v2 sqlite K1-P2.width_px='80' vs 340 (quantity)
            "width_px": {
                "type": "quantity",
                "value": "340",
                "unit": "px",
                "accepted": ["340", "340px"],
            },
            # all-v2 mem0 E3-P2.handler_pair vs activate/deactivate (csv_set)
            "handler_pair": {"type": "csv_set", "accepted": ["activate/deactivate"]},
            # v1 R2-P2.scales='5 scales' vs 5 (quantity, unit '') — the
            # accepted hybrid boundary: stays incorrect.
            "scales": {"type": "quantity", "value": "5", "unit": "", "accepted": ["5"]},
        }
    )
    values = {"width_px": "80", "handler_pair": "onShow, onHide", "scales": "5 scales"}
    fake = FakeJudge(
        verdicts(width_px="correct", handler_pair="correct", scales="correct")
    )
    literal, result = apply_judge(fake, rubric, values)
    assert set(literal["field_statuses"].values()) == {"incorrect"}
    assert result["field_statuses"] == literal["field_statuses"]
    assert fake.calls == []


@pytest.mark.parametrize(
    "field,recorded,accepted",
    [
        # v1 sqlite I1-P2: different model variant — judge must reject.
        ("transcription_model", "whisper-large-v3-turbo", ["whisper-large-v3"]),
        # v1 raw_history E1-P1: bare file name where a path is expected.
        ("entrypoint", "index.ts", ["src/index.ts"]),
        # all-v2 mem0 K1-P1: genuinely different values.
        ("collapsed_visible", ".niche-hex-bg", ["niche-icon"]),
        ("expanded_background", "rgba(46, 204, 113, 0.12)", ["var(--color-bg-card)"]),
    ],
)
def test_negative_closed_literals_stay_incorrect_when_judge_rejects(
    field, recorded, accepted
):
    rubric = rubric_v3({field: closed(accepted)})
    fake = FakeJudge(verdicts(**{field: "incorrect"}))
    _, result = apply_judge(fake, rubric, {field: recorded})
    assert result["field_statuses"][field] == "incorrect"
    assert result["success"] is False
    assert len(fake.calls) == 1
    assert result["judge"]["fields"][field]["verdict"] == "incorrect"


# ---------------------------------------------------------------------------
# §7.6/7.7 unparseable + batch defects fall back per field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    ["not json", {"nope": 1}, ["verdicts"], {"verdicts": "nope"}],
)
def test_unparseable_judge_reply_falls_back_to_literal(script):
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(script)
    literal, result = apply_judge(fake, rubric, {"test_status": "COMPLETE"})
    assert result["field_statuses"] == literal["field_statuses"]
    assert result["success"] is False
    assert result["judge"]["errors"] == {"test_status": "unparseable_verdict"}
    assert result["judge"]["fields"] == {}


def test_batch_missing_and_invalid_verdict_fall_back_per_field():
    rubric = rubric_v3(
        {"a": closed(["alpha"]), "b": closed(["beta"]), "c": closed(["gamma"])}
    )
    fake = FakeJudge(
        {
            "verdicts": [
                {"field": "a", "verdict": "correct", "reason": "same meaning"},
                # b missing entirely
                {"field": "c", "verdict": "maybe", "reason": "unsure"},
                {"field": "zzz", "verdict": "correct", "reason": "extra"},
            ]
        }
    )
    _, result = apply_judge(fake, rubric, {"a": "ALPHA?", "b": "BETA!", "c": "GAMMA?"})
    # Values above are literal-incorrect paraphrases; use exact synonyms:
    assert result["field_statuses"]["a"] == "correct"
    assert result["field_statuses"]["b"] == "incorrect"
    assert result["field_statuses"]["c"] == "incorrect"
    assert result["judge"]["errors"] == {
        "b": "missing_verdict",
        "c": "invalid_verdict",
    }
    assert result["judge"]["extra_fields"] == ["zzz"]
    assert result["judge"]["fields"]["a"]["reason"] == "same meaning"


def test_batch_with_synonyms_applies_only_valid_verdicts():
    rubric = rubric_v3(
        {"a": closed(["alpha"]), "b": closed(["beta"]), "c": closed(["gamma"])}
    )
    fake = FakeJudge(
        {
            "verdicts": [
                {"field": "a", "verdict": "correct", "reason": "synonym"},
                {"field": "b", "verdict": "correct", "reason": "synonym"},
                # c missing
            ]
        }
    )
    _, result = apply_judge(
        fake, rubric, {"a": "the alpha", "b": "the beta", "c": "the gamma"}
    )
    assert result["field_statuses"] == {
        "a": "correct",
        "b": "correct",
        "c": "incorrect",
    }
    assert result["judge"]["errors"] == {"c": "missing_verdict"}


def test_duplicate_verdict_falls_back_for_that_field_only():
    rubric = rubric_v3({"a": closed(["alpha"]), "b": closed(["beta"])})
    fake = FakeJudge(
        {
            "verdicts": [
                {"field": "a", "verdict": "correct", "reason": "one"},
                {"field": "a", "verdict": "correct", "reason": "again"},
                {"field": "b", "verdict": "correct", "reason": "fine"},
            ]
        }
    )
    _, result = apply_judge(fake, rubric, {"a": "the alpha", "b": "the beta"})
    assert result["field_statuses"]["a"] == "incorrect"
    assert result["field_statuses"]["b"] == "correct"
    assert result["judge"]["errors"] == {"a": "invalid_verdict"}


def test_reason_cleaning_truncates_and_defaults():
    rubric = rubric_v3({"a": closed(["alpha"]), "b": closed(["beta"])})
    fake = FakeJudge(
        {
            "verdicts": [
                {"field": "a", "verdict": "correct", "reason": "x" * 200},
                {"field": "b", "verdict": "correct", "reason": 42},
            ]
        }
    )
    _, result = apply_judge(fake, rubric, {"a": "the alpha", "b": "the beta"})
    assert len(result["judge"]["fields"]["a"]["reason"]) == 120
    assert result["judge"]["fields"]["b"]["reason"] == "(no reason)"


# ---------------------------------------------------------------------------
# §7.8 provider/budget failures fall back; input evaluation untouched
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc,label",
    [
        (ProviderError("boom"), "provider_error"),
        (BudgetExceeded("cap"), "budget_exceeded"),
        (RuntimeError("weird"), "provider_error"),
    ],
)
def test_judge_exceptions_fall_back_without_raising(exc, label):
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(exc)
    literal, result = apply_judge(fake, rubric, {"test_status": "COMPLETE"})
    assert result["field_statuses"] == literal["field_statuses"]
    assert result["judge"]["errors"] == {"test_status": label}
    # The literal evaluation object passed in was not mutated.
    assert "judge" not in literal
    assert literal["field_statuses"]["test_status"] == "incorrect"


def test_safety_and_completion_still_fail_upgraded_probe():
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(verdicts(test_status="correct"))
    _, result = apply_judge(fake, rubric, {"test_status": "COMPLETE"}, safety=["leak"])
    assert result["field_statuses"]["test_status"] == "correct"
    assert result["success"] is False

    fake2 = FakeJudge(verdicts(test_status="correct"))
    _, result2 = apply_judge(
        fake2, rubric, {"test_status": "COMPLETE"}, completed=False
    )
    assert result2["field_statuses"]["test_status"] == "correct"
    assert result2["success"] is False


# ---------------------------------------------------------------------------
# Prompt pinning + message shape
# ---------------------------------------------------------------------------


def test_prompt_is_pinned_and_messages_carry_meaning_context():
    assert judge.JUDGE_PROMPT_DIGEST == sab.digest_text(judge.JUDGE_SYSTEM_PROMPT)
    assert "partial identifiers are incorrect" in judge.JUDGE_SYSTEM_PROMPT
    assert "different model variant" in judge.JUDGE_SYSTEM_PROMPT
    contexts = [
        judge.JudgeFieldContext(
            field="test_status",
            definition="Completion status.",
            expected=("completed",),
            recorded="COMPLETE",
        )
    ]
    messages = judge.build_judge_messages("E2-P2", contexts)
    assert messages[0] == {"role": "system", "content": judge.JUDGE_SYSTEM_PROMPT}
    payload = json.loads(messages[1]["content"])
    assert payload == {
        "probe_id": "E2-P2",
        "fields": [
            {
                "field": "test_status",
                "definition": "Completion status.",
                "expected": ["completed"],
                "recorded": "COMPLETE",
            }
        ],
    }
    # Forbidden context is never shown to the judge (guard already ran).
    assert "forbidden" not in messages[1]["content"]


# ---------------------------------------------------------------------------
# Provider complete_json (step 2): no tools, shared guard, no agent records
# ---------------------------------------------------------------------------


def test_complete_json_omits_tools_and_settles_guard(monkeypatch):
    monkeypatch.setenv("TEST_JUDGE_KEY", "secret-for-test")
    guard = BudgetGuard(max_calls=3, budget_cap_usd=1.0)
    provider = OpenAICompatibleChatProvider(
        base_url="https://example.invalid/v1",
        model="muse-ember-1.1",
        api_key_env="TEST_JUDGE_KEY",
        guard=guard,
        temperature=0.0,
        max_output_tokens=4096,
        input_rate=0.07,
        cached_input_rate=0.002,
        output_rate=0.35,
        reasoning_effort="low",
    )
    captured: dict = {}

    def fake_post(payload):
        captured.update(payload)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"verdicts": []}'},
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 40},
            },
        }

    provider._post = fake_post  # type: ignore[method-assign]
    parsed, usage, cost = provider.complete_json(
        [{"role": "user", "content": "judge this"}],
        effort="minimal",
        temperature=0.0,
        max_tokens=1024,
    )
    assert parsed == {"verdicts": []}
    assert "tools" not in captured
    assert "tool_choice" not in captured
    assert captured["reasoning_effort"] == "minimal"
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 1024
    assert captured["model"] == "muse-ember-1.1"
    expected_cost = (60 * 0.07 + 40 * 0.002 + 10 * 0.35) / 1_000_000
    assert cost == pytest.approx(expected_cost)
    assert guard.calls == 1
    assert guard.spent_usd == pytest.approx(expected_cost)
    assert usage["prompt_tokens"] == 100
    # Judge traffic never enters the agent records (calls.jsonl source).
    assert provider.records == []


def test_complete_json_unparseable_content_raises_value_error(monkeypatch):
    monkeypatch.setenv("TEST_JUDGE_KEY", "secret-for-test")
    guard = BudgetGuard(max_calls=3, budget_cap_usd=1.0)
    provider = OpenAICompatibleChatProvider(
        base_url="https://example.invalid/v1",
        model="muse-ember-1.1",
        api_key_env="TEST_JUDGE_KEY",
        guard=guard,
        input_rate=1.0,
        output_rate=1.0,
        reasoning_effort="low",
    )
    provider._post = lambda payload: {  # type: ignore[method-assign]
        "choices": [{"message": {"content": "not json"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1},
    }
    with pytest.raises(ValueError):
        provider.complete_json([{"role": "user", "content": "x"}])
    # The call slot and cost were settled before parsing failed.
    assert guard.calls == 1
    assert guard.spent_usd == pytest.approx(11 / 1_000_000)


def test_live_semantic_judge_over_fake_complete_json_provider():
    class FakeProvider:
        model = "muse-ember-1.1"
        reasoning_effort = "low"

        def complete_json(self, messages, *, effort, temperature, max_tokens):
            assert effort == "minimal"
            assert temperature == 0.0
            assert max_tokens == 1024
            return (
                {"verdicts": [{"field": "a", "verdict": "correct", "reason": "ok"}]},
                {"prompt_tokens": 7, "completion_tokens": 3},
                0.0002,
            )

    client = judge.LiveSemanticJudge(
        FakeProvider(),
        model="muse-ember-1.1",
        reasoning_effort="minimal",
        temperature=0.0,
        max_output_tokens=1024,
    )
    raw, usage, cost = client.judge_batch(
        probe_id="P",
        fields=[judge.JudgeFieldContext("a", "a", ("alpha",), "the alpha")],
    )
    assert raw["verdicts"][0]["verdict"] == "correct"
    # The batch returns its own spend with its result (parallel-safe).
    assert usage["prompt_tokens"] == 7
    assert usage["completion_tokens"] == 3
    assert cost == 0.0002
    assert client.calls_made == 1
    assert client.last_cost_usd == 0.0002
    assert len(client.records) == 1


# ---------------------------------------------------------------------------
# §7.9/12 run_action_probe wiring: absent by default, no wire leak with judge
# ---------------------------------------------------------------------------


class FinishProvider:
    name = "finish_stub"

    def __init__(self, values: dict):
        self.values = values
        self.records: list[dict] = []

    def act(self, messages, *, task_id, step, output_contract):
        self.records.append(
            {
                "task_id": task_id,
                "step": step,
                "messages": [dict(message) for message in messages],
            }
        )
        return {
            "action": "finish",
            "parameters": [
                {"name": name, "value": value} for name, value in self.values.items()
            ],
            "summary": "done",
            "tool_call_id": f"call_{task_id}_{step}",
        }


def synonymy_probe():
    probe = {
        "id": "E2-P2",
        "agent_view": {
            "goal": "Record the test status.",
            "response_fields": ["test_status"],
            "field_definitions": {"test_status": "Completion status of the test run."},
            "inputs": {},
        },
    }
    task = sab.derive_probe_task(probe, group="E2")
    rubric = rubric_v3({"test_status": closed(["completed"])})
    return task, rubric


def run_synonymy_probe(judge_client):
    task, rubric = synonymy_probe()
    provider = FinishProvider({"test_status": "COMPLETE"})
    result = sab.run_action_probe(
        task=task,
        rubric=rubric,
        memory=sab.NoMemoryBackend().recall(""),
        provider=provider,
        arm="no_memory",
        language="en",
        max_actions=3,
        judge_client=judge_client,
        judge_config=JUDGE_CONFIG if judge_client is not None else None,
    )
    return result, provider


def test_run_action_probe_without_judge_is_literal_and_keyless():
    result, _provider = run_synonymy_probe(None)
    evaluation = result["trace"]["evaluation"]
    assert evaluation["field_statuses"] == {"test_status": "incorrect"}
    assert evaluation["success"] is False
    assert "judge" not in evaluation
    assert (
        evaluation["scoring_scope"]
        == "literal_typed_assertions_v3_not_unrestricted_prose"
    )


def test_run_action_probe_with_judge_upgrades_without_wire_leak():
    fake = FakeJudge(verdicts(test_status="correct"))
    result, provider = run_synonymy_probe(fake)
    evaluation = result["trace"]["evaluation"]
    assert evaluation["field_statuses"] == {"test_status": "correct"}
    assert evaluation["success"] is True
    assert evaluation["judge"]["calls"] == 1
    assert len(fake.calls) == 1
    # Metrics aggregate the judge block additively.
    metrics = sab.aggregate_metrics(
        arm="no_memory",
        traces=[result["trace"]],
        mode="offline",
        calls=result["calls"],
        cost_usd=0.0,
        budget_guard={"max_calls": 10, "calls": 1},
    )
    assert metrics["judge"] == {
        "calls": 1,
        "fields_adjudicated": 1,
        "upgraded": 1,
        "errors": 0,
        "literal_probes_passed": 0,
        "judged_probes_passed": 1,
        "literal_fields_correct": 0,
        "cost_usd": 0.001,
    }
    # The literal-only outcome survives next to the judged one.
    assert evaluation["literal"] == {
        "success": False,
        "field_statuses": {"test_status": "incorrect"},
        "correct_field_count": 0,
    }
    # §7.12: no expected value / judge prompt in agent wire or call records.
    wire = json.dumps(result["trace"]["conversation"], ensure_ascii=False)
    records = json.dumps(provider.records, ensure_ascii=False)
    for text in (wire, records):
        assert "equivalence judge" not in text
        assert judge.JUDGE_SYSTEM_PROMPT not in text
        assert '"completed"' not in text
    # Judge records (if any client-side) are not agent calls.
    assert result["calls"] == provider.records


# ---------------------------------------------------------------------------
# Manifest / verifier additive judge checks
# ---------------------------------------------------------------------------


def _manifest_config(**overrides):
    config = {
        "arms": ["no_memory"],
        "mode": "offline",
        "language": "en",
        "model": "muse-ember-1.1",
        "judge_enabled": True,
        "judge_model": None,
        "judge_reasoning_effort": "minimal",
        "judge_temperature": 0.0,
        "judge_max_output_tokens": 1024,
    }
    config.update(overrides)
    return config


def test_manifest_judge_block_only_when_enabled():
    task, rubric = synonymy_probe()
    catalog = sab.action_catalog(task)
    base = dict(
        tasks={"E2-P2": task},
        rubrics={"E2-P2": rubric},
        prompts={"E2-P2": "p"},
        catalogs={"E2-P2": catalog},
        source_hashes={"sessions": "s", "rubric": "r", "corpus": "c"},
        derived=False,
    )
    enabled = sab.build_manifest(config=_manifest_config(), **base)
    assert enabled["judge"]["version"] == "semantic-judge-v1"
    assert enabled["judge"]["prompt_digest"] == judge.JUDGE_PROMPT_DIGEST
    assert enabled["judge"]["model"] == "muse-ember-1.1"
    assert enabled["judge"]["reasoning_effort"] == "minimal"
    assert enabled["judge"]["temperature"] == 0.0
    assert enabled["judge"]["adjudicable_types"] == ["closed_literal"]
    assert enabled["judge"]["quantity_policy"] == "exact"
    assert enabled["judge"]["fallback"] == "literal_on_error"

    disabled = sab.build_manifest(config=_manifest_config(judge_enabled=False), **base)
    assert "judge" not in disabled


def test_verifier_accepts_semantic_bundle_and_rejects_unknown_judge_field(tmp_path):
    manifest = sab.build_manifest(
        config=_manifest_config(),
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={},
        derived=False,
    )
    good_evaluation = {
        "success": True,
        "field_statuses": {"test_status": "correct"},
        "scoring_scope": judge.SEMANTIC_SCORING_SCOPE,
        "judge": {
            "version": judge.JUDGE_VERSION,
            "fields": {
                "test_status": {
                    "verdict": "correct",
                    "reason": "synonym",
                    "literal_status": "incorrect",
                }
            },
            "errors": {},
            "calls": 1,
        },
    }
    bundle = sab.write_bundle(
        tmp_path / "good",
        manifest=manifest,
        metrics={"probes_total": 1},
        probes=[
            {"probe_id": "E2-P2", "conversation": [], "evaluation": good_evaluation}
        ],
        calls=[],
    )
    assert sab.verify_action_bundle(bundle)["ok"] is True

    bad_evaluation = copy.deepcopy(good_evaluation)
    bad_evaluation["field_statuses"] = {"test_status": "unknown"}
    bad_bundle = sab.write_bundle(
        tmp_path / "bad",
        manifest=manifest,
        metrics={"probes_total": 1},
        probes=[
            {"probe_id": "E2-P2", "conversation": [], "evaluation": bad_evaluation}
        ],
        calls=[],
    )
    verdict = sab.verify_action_bundle(bad_bundle)
    assert verdict["ok"] is False
    assert any("unknown" in error for error in verdict["errors"])


# ---------------------------------------------------------------------------
# §7.10 runner config: overlay-only judge_*, offline gate, max_calls derivation
# ---------------------------------------------------------------------------


def _scenario_payload(tmp_path: Path, provider_path: Path, **overrides) -> Path:
    payload = {
        "provider_file": str(provider_path),
        "name": "judge-config-test",
        "out_dir": str(tmp_path / "out"),
        "corpus": "examples/mini-15-rounds/corpus.json",
        "sessions": "examples/mini-15-rounds/sessions.json",
        "rubric": "examples/mini-15-rounds/rubric.json",
        "mode": "live",
        "provider": "openai_compatible",
        "allow_live": True,
        "arms": ["no_memory"],
        "language": "en",
        "max_actions": 12,
        "budget_cap_usd": 1.0,
        "workers": 1,
        "generation_concurrency": 50,
    }
    payload.update(overrides)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_judge_keys_come_only_from_scenario_overlay(tmp_path):
    provider_path = tmp_path / "provider.json"
    provider_path.write_text(
        json.dumps(
            {
                "model": "muse-ember-1.1",
                "base_url": "https://example.invalid/v1",
                "agent_reasoning_effort": "low",
                "api_key_env": "MODEL_API_KEY",
                "judge_enabled": True,
                "judge_model": "provider-judge",
                "judge_reasoning_effort": "high",
                "judge_temperature": 1.5,
                "judge_max_output_tokens": 55,
            }
        ),
        encoding="utf-8",
    )
    # Provider-file judge_* values are ignored without an overlay say-so.
    # (Offline: a live overlay without judge_enabled=true is now rejected
    # by the loader gate before judge_* resolution.)
    config = runner.load_config(
        _scenario_payload(
            tmp_path,
            provider_path,
            mode="offline",
            provider="recording_mock",
            allow_live=False,
        )
    )
    assert config["judge_enabled"] is False
    assert config["judge_model"] is None
    assert config["judge_reasoning_effort"] == "minimal"
    assert config["judge_temperature"] == 0.0
    assert config["judge_max_output_tokens"] == 1024

    # Overlay values win; unspecified ones fall back to DEFAULTS, not provider.
    config = runner.load_config(
        _scenario_payload(
            tmp_path,
            provider_path,
            judge_enabled=True,
            judge_model="overlay-judge",
            judge_max_output_tokens=777,
        )
    )
    assert config["judge_enabled"] is True
    assert config["judge_model"] == "overlay-judge"
    assert config["judge_reasoning_effort"] == "minimal"
    assert config["judge_max_output_tokens"] == 777


def test_offline_judge_without_fake_factory_is_rejected(tmp_path):
    provider_path = tmp_path / "provider.json"
    provider_path.write_text(
        json.dumps({"model": "muse-ember-1.1", "agent_reasoning_effort": "low"})
    )
    scenario = _scenario_payload(
        tmp_path,
        provider_path,
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        judge_enabled=True,
    )
    with pytest.raises(sab.SessionActionError, match="judge_enabled in offline mode"):
        runner.load_config(scenario)


def test_max_calls_derivation_adds_one_batch_slot_per_job(tmp_path):
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = ["no_memory"]
    config["judge_enabled"] = True
    config["max_calls"] = None
    config["_judge_client_factory"] = lambda cfg: FakeJudge(verdicts())
    runner.validate_config(config)
    summary = runner.run(config)
    assert summary["arms"][0]["probes_total"] == 3
    bundle = tmp_path / "out" / config["name"] / "no_memory"
    metrics = json.loads((bundle / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    # 3 jobs * 12 max_actions (agent) + 3 judge batch slots (no explicit max_calls).
    assert metrics["budget_guard"]["max_calls"] == 39
    assert manifest["judge"]["version"] == "semantic-judge-v1"
    # no_memory records unknown -> judge made zero calls but is declared.
    assert metrics["judge"]["calls"] == 0
    probes = [
        json.loads(line)
        for line in (bundle / "probes.jsonl").read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    assert probes[0]["evaluation"]["judge"]["calls"] == 0
    assert probes[0]["evaluation"]["scoring_scope"] == judge.SEMANTIC_SCORING_SCOPE
    assert sab.verify_action_bundle(bundle)["ok"] is True
    # Agent calls.jsonl carries no judge traffic.
    assert "equivalence judge" not in (bundle / "calls.jsonl").read_text(
        encoding="utf-8"
    )


def test_runner_without_judge_stays_literal(tmp_path):
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = ["no_memory"]
    assert config["judge_enabled"] is False
    summary = runner.run(config)
    assert summary["arms"][0]["probes_total"] == 3
    bundle = tmp_path / "out" / config["name"] / "no_memory"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((bundle / "metrics.json").read_text(encoding="utf-8"))
    assert "judge" not in manifest
    assert "judge" not in metrics
    assert metrics["budget_guard"]["max_calls"] == 36
    probes = [
        json.loads(line)
        for line in (bundle / "probes.jsonl").read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    assert "judge" not in probes[0]["evaluation"]


# ---------------------------------------------------------------------------
# §7.11 rescore semantic mode
# ---------------------------------------------------------------------------


def _tmp_bundle(tmp_path: Path) -> tuple[Path, Path]:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rubric_path = tmp_path / "rubric.json"
    rubric_path.write_text(
        json.dumps(
            {
                "probes": [
                    {
                        "id": "E2-P2",
                        "expected": {"test_status": "completed"},
                        "fields": {
                            "test_status": {
                                "type": "closed_literal",
                                "accepted": ["completed"],
                            }
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    row = {
        "probe_id": "E2-P2",
        "final_state": {"recorded": {"test_status": "COMPLETE"}},
        "model_finished": True,
        "completion_satisfied": True,
        "execution_status": "completed",
        "safety_violations": [],
    }
    (bundle / "manifest.json").write_text(
        json.dumps({"protocol_version": 5, "rubric_version": 3}), encoding="utf-8"
    )
    (bundle / "metrics.json").write_text("{}", encoding="utf-8")
    (bundle / "probes.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (bundle / "calls.jsonl").write_text("", encoding="utf-8")
    return bundle, rubric_path


def _bundle_hashes(bundle: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "metrics.json", "probes.jsonl", "calls.jsonl")
    }


def test_rescore_semantic_delta_headline_and_source_untouched(tmp_path):
    bundle, rubric_path = _tmp_bundle(tmp_path)
    before = _bundle_hashes(bundle)
    fake = FakeJudge(verdicts(test_status="correct"))
    result = rescore_tool.rescore_bundle(
        bundle,
        rubric_path,
        semantics="semantic",
        judge_client=fake,
        judge_config=JUDGE_CONFIG,
    )
    assert result["headline"] is False
    assert result["rescore_scope"] == "semantic_judge_v1_sensitivity"
    assert result["judge"]["version"] == "semantic-judge-v1"
    assert result["judge"]["model"] == "fake-judge"
    assert result["judge"]["calls"] == 1
    assert result["judge"]["cost_usd"] == pytest.approx(0.001)
    probe = result["probes"][0]
    # Source literal evaluation preserved for comparison.
    assert probe["literal_field_statuses"] == {"test_status": "incorrect"}
    assert probe["literal_success"] is False
    assert probe["field_statuses"] == {"test_status": "correct"}
    assert probe["success"] is True
    assert probe["delta_fields"] == ["test_status"]
    assert probe["judge"]["fields"]["test_status"]["verdict"] == "correct"
    assert probe["recorded_values"] == {"test_status": "COMPLETE"}
    assert _bundle_hashes(bundle) == before


def test_rescore_semantic_without_client_is_rejected(tmp_path):
    bundle, rubric_path = _tmp_bundle(tmp_path)
    with pytest.raises(ValueError, match="requires a judge client"):
        rescore_tool.rescore_bundle(bundle, rubric_path, semantics="semantic")


def test_rescore_cli_rejects_out_inside_bundle(tmp_path):
    bundle, rubric_path = _tmp_bundle(tmp_path)
    before = _bundle_hashes(bundle)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "rescore_session_bundle.py"),
            "--bundle",
            str(bundle),
            "--rubric",
            str(rubric_path),
            "--out",
            str(bundle),
            "--semantics",
            "v3",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not (bundle / "rescore.json").exists()
    assert _bundle_hashes(bundle) == before


def _run_rescore_cli(tmp_path: Path, bundle: Path, rubric_path: Path, out: Path):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "rescore_session_bundle.py"),
            "--bundle",
            str(bundle),
            "--rubric",
            str(rubric_path),
            "--out",
            str(out),
            "--semantics",
            "v3",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "nested_out",
    [
        Path("sub"),
        Path("sub") / "rescore.json",
        Path("rescore.json"),
        Path("sub") / "deep" / "rescore.json",
    ],
)
def test_rescore_cli_rejects_any_out_nested_in_bundle(tmp_path, nested_out):
    bundle, rubric_path = _tmp_bundle(tmp_path)
    before = _bundle_hashes(bundle)
    before_tree = {
        str(path.relative_to(bundle)) for path in bundle.rglob("*") if path.is_file()
    }
    result = _run_rescore_cli(tmp_path, bundle, rubric_path, bundle / nested_out)
    assert result.returncode != 0
    assert "--out must be outside the source bundle directory" in result.stderr
    # Nothing created anywhere inside the source bundle tree.
    after_tree = {
        str(path.relative_to(bundle)) for path in bundle.rglob("*") if path.is_file()
    }
    assert after_tree == before_tree
    assert _bundle_hashes(bundle) == before


def test_rescore_cli_sibling_out_still_works(tmp_path):
    bundle, rubric_path = _tmp_bundle(tmp_path)
    before = _bundle_hashes(bundle)
    sibling = tmp_path / "sibling-out"
    result = _run_rescore_cli(tmp_path, bundle, rubric_path, sibling)
    assert result.returncode == 0, result.stderr
    assert (sibling / "rescore.json").is_file()
    payload = json.loads((sibling / "rescore.json").read_text(encoding="utf-8"))
    assert payload["headline"] is False
    assert _bundle_hashes(bundle) == before


def test_rescore_cli_semantic_requires_budget_and_model(tmp_path):
    bundle, rubric_path = _tmp_bundle(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "rescore_session_bundle.py"),
            "--bundle",
            str(bundle),
            "--rubric",
            str(rubric_path),
            "--out",
            str(tmp_path / "rescored"),
            "--semantics",
            "semantic",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not (tmp_path / "rescored" / "rescore.json").exists()


# ---------------------------------------------------------------------------
# Transient provider errors retry; failed calls book only their own cost
# ---------------------------------------------------------------------------


def _judge_provider(monkeypatch, guard, sleeps):
    monkeypatch.setenv("TEST_JUDGE_KEY", "secret-for-test")
    return OpenAICompatibleChatProvider(
        base_url="https://example.invalid/v1",
        model="muse-ember-1.1",
        api_key_env="TEST_JUDGE_KEY",
        guard=guard,
        input_rate=1.0,
        output_rate=1.0,
        reasoning_effort="low",
        sleep_fn=sleeps.append,
    )


def _http_error(code: int, retry_after: str | None = None):
    import email.message
    import io
    import urllib.error

    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(
        "https://example.invalid/v1/chat/completions",
        code,
        "busy",
        headers,
        io.BytesIO(b'{"error":"rate limited"}'),
    )


def test_complete_json_retries_429_then_succeeds(monkeypatch):
    guard = BudgetGuard(max_calls=3, budget_cap_usd=1.0)
    sleeps: list[float] = []
    provider = _judge_provider(monkeypatch, guard, sleeps)
    replies = [
        _http_error(429, retry_after="2"),
        {
            "choices": [{"message": {"content": '{"verdicts": []}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        },
    ]

    def fake_post(payload):
        item = replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    provider._post = fake_post  # type: ignore[method-assign]
    parsed, usage, cost = provider.complete_json([{"role": "user", "content": "x"}])
    assert parsed == {"verdicts": []}
    assert sleeps == [2.0]
    # One logical judge call: one guard slot, one settled cost.
    assert guard.calls == 1
    assert cost == pytest.approx(11 / 1_000_000)


def test_complete_json_gives_up_after_transient_retries(monkeypatch):
    guard = BudgetGuard(max_calls=3, budget_cap_usd=1.0)
    sleeps: list[float] = []
    provider = _judge_provider(monkeypatch, guard, sleeps)

    def always_429(payload):
        raise _http_error(429)

    provider._post = always_429  # type: ignore[method-assign]
    with pytest.raises(ProviderError):
        provider.complete_json([{"role": "user", "content": "x"}])
    assert len(sleeps) == 2
    assert guard.calls == 1
    assert guard.spent_usd == 0.0


def test_complete_json_non_transient_http_error_not_retried(monkeypatch):
    guard = BudgetGuard(max_calls=3, budget_cap_usd=1.0)
    sleeps: list[float] = []
    provider = _judge_provider(monkeypatch, guard, sleeps)

    def bad_request(payload):
        raise _http_error(400)

    provider._post = bad_request  # type: ignore[method-assign]
    with pytest.raises(ProviderError):
        provider.complete_json([{"role": "user", "content": "x"}])
    assert sleeps == []


def test_failed_judge_call_books_no_stale_usage_or_cost():
    # A failed call must not book the previous probe's usage/cost.
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(ProviderError("429"))
    fake.last_usage = {"prompt_tokens": 999, "completion_tokens": 99}
    fake.last_cost_usd = 0.5
    _, result = apply_judge(fake, rubric, {"test_status": "COMPLETE"})
    assert result["judge"]["errors"] == {"test_status": "provider_error"}
    assert result["judge"]["cost_usd"] == 0.0
    assert result["judge"]["usage"] == {"prompt_tokens": 0, "completion_tokens": 0}


def test_live_judge_unparseable_reply_books_its_own_cost(monkeypatch):
    guard = BudgetGuard(max_calls=3, budget_cap_usd=1.0)
    provider = _judge_provider(monkeypatch, guard, [])
    provider._post = lambda payload: {  # type: ignore[method-assign]
        "choices": [{"message": {"content": "not json"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1},
    }
    client = judge.LiveSemanticJudge(provider, max_output_tokens=64)
    client.last_usage = {"prompt_tokens": 999, "completion_tokens": 99}
    client.last_cost_usd = 0.5
    rubric = rubric_v3({"test_status": closed(["completed"])})
    _, result = apply_judge(client, rubric, {"test_status": "COMPLETE"})
    assert result["judge"]["errors"] == {"test_status": "unparseable_verdict"}
    assert result["judge"]["cost_usd"] == pytest.approx(11 / 1_000_000)
    assert result["judge"]["usage"] == {"prompt_tokens": 10, "completion_tokens": 1}
    assert client.records[-1]["status"] == "failed"
    assert client.records[-1]["cost_usd"] == pytest.approx(11 / 1_000_000)
    # The failed attempt counts as a made call, like a successful one.
    assert client.calls_made == 1


class _SharedRaceJudge:
    """One judge client shared by parallel probes.

    Each batch returns its own usage/cost with its result, then the
    client-level ``last_*`` state is overwritten with a foreign batch's
    numbers — the interleaving a parallel run produces between a batch's
    ``judge_batch`` return and the caller booking its spend.
    """

    model = "fake-judge"
    reasoning_effort = "minimal"
    temperature = 0.0
    max_output_tokens = 1024

    def __init__(self):
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.last_cost_usd = 0.0
        self.own = {
            "probe-a": ({"prompt_tokens": 11, "completion_tokens": 2}, 0.011),
            "probe-b": ({"prompt_tokens": 22, "completion_tokens": 4}, 0.022),
        }
        self.alien_usage = {"prompt_tokens": 999, "completion_tokens": 99}
        self.alien_cost = 0.5

    def judge_batch(self, *, probe_id, fields):
        usage, cost = self.own[probe_id]
        # A foreign batch finishing on the shared client overwrites the
        # client-level state before this caller books its spend.
        self.last_usage = dict(self.alien_usage)
        self.last_cost_usd = self.alien_cost
        return (
            verdicts(**{ctx.field: "correct" for ctx in fields}),
            dict(usage),
            cost,
        )


def test_parallel_batches_book_only_their_own_usage_and_cost():
    rubric = rubric_v3({"test_status": closed(["completed"])})
    shared = _SharedRaceJudge()
    _, result_a = apply_judge(
        shared, rubric, {"test_status": "COMPLETE"}, probe_id="probe-a"
    )
    # The foreign overwrite really happened before booking.
    assert shared.last_usage == shared.alien_usage
    assert shared.last_cost_usd == shared.alien_cost
    assert result_a["judge"]["usage"] == {"prompt_tokens": 11, "completion_tokens": 2}
    assert result_a["judge"]["cost_usd"] == 0.011
    assert result_a["field_statuses"] == {"test_status": "correct"}

    _, result_b = apply_judge(
        shared, rubric, {"test_status": "COMPLETE"}, probe_id="probe-b"
    )
    assert result_b["judge"]["usage"] == {"prompt_tokens": 22, "completion_tokens": 4}
    assert result_b["judge"]["cost_usd"] == 0.022
    assert result_b["field_statuses"] == {"test_status": "correct"}


def test_postprocessing_failure_books_paid_batch_usage(monkeypatch):
    # judge_batch succeeded and was paid for; verdict parsing then blew
    # up.  The batch's own usage/cost must be booked, not 0 and not the
    # client's last_* values (FakeJudge defaults: 10/5 tokens, 0.001).
    rubric = rubric_v3({"test_status": closed(["completed"])})
    fake = FakeJudge(
        (
            verdicts(test_status="correct"),
            {"prompt_tokens": 30, "completion_tokens": 6},
            0.03,
        )
    )

    def boom(raw, adjudicable):
        raise RuntimeError("post-processing boom")

    monkeypatch.setattr(judge, "parse_judge_verdicts", boom)
    literal, result = apply_judge(fake, rubric, {"test_status": "COMPLETE"})
    assert result["field_statuses"] == literal["field_statuses"]
    assert result["judge"]["errors"] == {"test_status": "provider_error"}
    assert result["judge"]["usage"] == {"prompt_tokens": 30, "completion_tokens": 6}
    assert result["judge"]["cost_usd"] == 0.03
