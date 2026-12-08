"""CLI for offline-first action-task session baselines.

Usage: python tools/run_session_baselines.py --config examples/session-baselines/mini.json

The default mode is offline: no network client is constructed and no paid call
can be made. Live mode requires every explicit gate described in the config.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import (  # noqa: E402
    ContextOverflow,
    action_catalog,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_ACTIONS,
    DEFAULT_TOP_K,
    DEFAULT_CONTEXT_BUDGET_TOKENS,
    FTS5Backend,
    MEMORY_INJECTION_TOKEN_BUDGET,
    NoMemoryBackend,
    RawHistoryBackend,
    SessionActionError,
    aggregate_metrics,
    build_agent_system_prompt,
    build_manifest,
    checkpoint_message_count,
    digest_file,
    frozen_assertion_rubric,
    frozen_task,
    iter_corpus_probes,
    load_json,
    prefix_events,
    probe_messages,
    retrieval_query,
    run_action_probe,
    session_scenario,
    verify_action_bundle,
    write_bundle,
)
from harness.session_action_providers import (  # noqa: E402
    BudgetGuard,
    ProviderError,
    create_chat_provider,
)

VALID_ARMS = ("no_memory", "raw_history", "sqlite_fts5")
PRESET_MAPPING: dict[str, str] = {
    "model": "model",
    "base_url": "base_url",
    "route": "route",
    "allow_fallbacks": "allow_fallbacks",
    "agent_max_tokens": "max_output_tokens",
    "max_actions": "max_actions",
    "budget_cap_usd": "budget_cap_usd",
    "openrouter_token_file": "openrouter_token_file",
    "agent_reasoning_effort": "reasoning_effort",
    "temperature": "temperature",
    "timeout_s": "timeout_s",
    "sessions": "sessions",
    "corpus": "corpus",
    "rubric": "rubric",
    "top_k": "top_k",
    "injection_budget_tokens": "memory_injection_budget_tokens",
    "context_budget_tokens": "context_budget_tokens",
    "input_rate_usd_per_million": "input_rate_usd_per_million",
    "output_rate_usd_per_million": "output_rate_usd_per_million",
}
DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    "name": "session-baselines",
    "arms": list(VALID_ARMS),
    "preset": None,
    "model": None,
    "language": DEFAULT_LANGUAGE,
    "top_k": DEFAULT_TOP_K,
    "context_budget_tokens": DEFAULT_CONTEXT_BUDGET_TOKENS,
    "memory_injection_budget_tokens": MEMORY_INJECTION_TOKEN_BUDGET,
    "max_actions": DEFAULT_MAX_ACTIONS,
    "max_output_tokens": 4096,
    "reasoning_effort": None,
    "route": None,
    "allow_fallbacks": False,
    "temperature": 0.0,
    "timeout_s": 120.0,
    "input_rate_usd_per_million": 0.0,
    "output_rate_usd_per_million": 0.0,
    "mode": "offline",
    "budget_cap_usd": "0.00",
    "max_calls": None,
    "allow_live": False,
    "mock_reject_probe_ids": [],
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
    "openrouter_token_file": None,
}


def resolve_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path: str | Path) -> dict[str, Any]:
    """Merge a preset (base) with the explicit config overlay (override)."""

    overlay = load_json(path)
    preset: dict[str, Any] = {}
    preset_path = overlay.get("preset")
    if preset_path:
        preset = load_json(resolve_config_path(str(preset_path)))
    config = dict(DEFAULTS)
    for preset_key, target_key in PRESET_MAPPING.items():
        if preset_key in preset:
            config[target_key] = preset[preset_key]
    if "provider" in preset:
        config["provider"] = preset["provider"]
    config.update(overlay)
    config["mode"] = str(config["mode"])
    if "provider" not in overlay and "provider" not in preset:
        config["provider"] = (
            "openai_compatible" if config["mode"] == "live" else "recording_mock"
        )
    config["provider"] = str(config["provider"])
    for key in ("sessions", "corpus", "rubric", "out_dir"):
        if not config.get(key):
            raise SessionActionError(f"config is missing {key}")
    config["name"] = str(config["name"])
    config["arms"] = [arm for arm in config["arms"] if arm in VALID_ARMS]
    if not config["arms"]:
        raise SessionActionError("no valid arms in config")
    config["language"] = str(config["language"])
    config["max_actions"] = int(config["max_actions"])
    config["max_output_tokens"] = int(config["max_output_tokens"])
    config["top_k"] = int(config["top_k"])
    config["context_budget_tokens"] = int(config["context_budget_tokens"])
    config["memory_injection_budget_tokens"] = int(
        config["memory_injection_budget_tokens"]
    )
    config["max_calls"] = (
        None if config["max_calls"] is None else int(config["max_calls"])
    )
    config["timeout_s"] = float(config["timeout_s"])
    config["temperature"] = float(config["temperature"])
    config["budget_cap_usd"] = float(config["budget_cap_usd"])
    config["input_rate_usd_per_million"] = float(config["input_rate_usd_per_million"])
    config["output_rate_usd_per_million"] = float(config["output_rate_usd_per_million"])
    config["mock_reject_probe_ids"] = sorted(set(config["mock_reject_probe_ids"] or []))
    validate_config(config)
    return config


def ensure_api_key(config: Mapping[str, Any]) -> None:
    """Resolve the live key from the environment or the preset's token file."""

    if config["mode"] != "live":
        return
    env_name = str(config.get("api_key_env") or "OPENROUTER_API_KEY")
    if os.environ.get(env_name):
        return
    token_file = config.get("openrouter_token_file")
    if not token_file:
        raise SessionActionError(
            f"{env_name} is not set and openrouter_token_file is missing"
        )
    path = resolve_config_path(str(token_file))
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise SessionActionError(f"openrouter token file is empty: {path}")
    os.environ[env_name] = token


def validate_config(config: Mapping[str, Any]) -> None:
    unknown = [arm for arm in config["arms"] if arm not in VALID_ARMS]
    if unknown:
        raise SessionActionError(f"unknown arms: {unknown}")
    if config["max_actions"] <= 0 or config["top_k"] <= 0:
        raise SessionActionError("max_actions and top_k must be positive")
    if (
        config["context_budget_tokens"] <= 0
        or config["memory_injection_budget_tokens"] <= 0
    ):
        raise SessionActionError("token budgets must be positive")
    if config["mode"] == "offline":
        if config["provider"] != "recording_mock":
            raise SessionActionError("offline mode supports only recording_mock")
        return
    if config["mode"] != "live":
        raise SessionActionError(f"unknown mode: {config['mode']}")
    if config["provider"] != "openai_compatible":
        raise SessionActionError("live mode requires provider openai_compatible")
    if config["allow_live"] is not True:
        raise SessionActionError("live mode requires allow_live: true")
    if not config["model"]:
        raise SessionActionError("live mode requires a model")
    if config["budget_cap_usd"] <= 0:
        raise SessionActionError("live mode requires budget_cap_usd > 0")
    if config.get("max_calls") is not None and config["max_calls"] <= 0:
        raise SessionActionError("max_calls must be positive when set")
    if not config["api_key_env"]:
        raise SessionActionError("live mode requires api_key_env")
    if not config.get("reasoning_effort"):
        raise SessionActionError("live mode requires an explicit reasoning_effort")


def scenario_events(corpus: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Accumulate each scenario's corpus events in first-appearance order.

    Stages without probes still contribute events, and a checkpoint may cover
    events from a later stage. Deduplication keeps the first occurrence so a
    probe in the same stage never adds its stage twice.
    """

    result: dict[str, list[dict[str, Any]]] = {}
    for scenario in corpus.get("scenarios") or ():
        scenario_id = str(scenario.get("id") or "")
        events: list[dict[str, Any]] = []
        seen: set[str] = set()
        for stage in scenario.get("stages") or ():
            for event in stage.get("events") or ():
                key = str(event.get("source_key"))
                if key in seen:
                    continue
                seen.add(key)
                events.append(dict(event))
        result[scenario_id] = events
    return result


def build_jobs(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str], bool]:
    corpus = load_json(config["corpus"])
    sessions = load_json(config["sessions"])
    rubric = load_json(config["rubric"])
    hashes = {
        "corpus": digest_file(config["corpus"]),
        "sessions": digest_file(config["sessions"]),
        "rubric": digest_file(config["rubric"]),
    }
    rubric_index = {str(row["id"]): row for row in rubric.get("probes") or []}
    session_index = {str(row["id"]): row for row in sessions.get("scenarios") or []}
    events_by_scenario = scenario_events(corpus)
    jobs: list[dict[str, Any]] = []
    derived = False
    for entry in iter_corpus_probes(corpus):
        probe = entry["probe"]
        probe_id = str(probe["id"])
        scenario_id = entry["scenario_id"]
        if scenario_id not in session_index:
            raise SessionActionError(f"sessions.json: no scenario {scenario_id}")
        scenario = session_index[scenario_id]
        session_probe = next(
            (
                row
                for row in scenario.get("probes") or []
                if str(row.get("id")) == probe_id
            ),
            None,
        )
        if session_probe is None:
            raise SessionActionError(f"{scenario_id}: no session probe {probe_id}")
        checkpoint_message_count(scenario, probe_id)
        rubric_ref = str(session_probe.get("rubric_ref") or probe_id)
        rubric_probe = rubric_index.get(rubric_ref) or rubric_index.get(probe_id)
        if rubric_probe is None:
            raise SessionActionError(f"rubric.json: no entry for {probe_id}")
        task = frozen_task(probe, group=entry["group"])
        assertion_rubric = frozen_assertion_rubric(probe, rubric_probe)
        is_derived = not isinstance(probe.get("action_task"), Mapping) or (
            probe.get("assertion_rubric") is None
        )
        derived = derived or is_derived
        jobs.append(
            {
                "probe_id": probe_id,
                "scenario_id": scenario_id,
                "stage_id": entry["stage_id"],
                "group": entry["group"],
                "is_derived": is_derived,
                "task": task,
                "rubric": assertion_rubric,
                "events": prefix_events(
                    scenario, probe_id, events_by_scenario.get(scenario_id, [])
                ),
                "messages": probe_messages(scenario, probe_id),
            }
        )
    return jobs, hashes, derived


def _empty_overflow_trace(
    job: Mapping[str, Any], arm: str, exc: ContextOverflow
) -> dict[str, Any]:
    return {
        "probe_id": job["probe_id"],
        "arm": arm,
        "status": "context_overflow",
        "task_id": str(job["task"].get("id") or job["probe_id"]),
        "conversation": [],
        "agent_prompts": [],
        "steps": [],
        "final_state": {},
        "model_finished": False,
        "completion_satisfied": False,
        "execution_status": "context_overflow",
        "termination_reason": "context_overflow",
        "action_count": 0,
        "invalid_action_count": 0,
        "repeat_count": 0,
        "safety_violations": [],
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "context_overflow_count": 1,
        "error": str(exc),
        "evaluation": {
            "success": False,
            "completed": False,
            "completion_satisfied": False,
            "field_statuses": {},
            "correct_field_count": 0,
            "field_count": len(job["rubric"].get("fields") or {}),
            "incorrect_fields": [],
            "manual_review_fields": [],
            "forbidden_current_fields": [],
            "recorded_values": {},
            "rubric_version": 2,
        },
    }


def _provider_error_trace(
    job: Mapping[str, Any], arm: str, exc: ProviderError
) -> dict[str, Any]:
    """A provider failure is one probe's result, not the end of the run."""

    trace = _empty_overflow_trace(job, arm, exc)
    trace["status"] = "provider_error"
    trace["execution_status"] = "provider_error"
    trace["termination_reason"] = "provider_error"
    trace["context_overflow_count"] = 0
    return trace


def run_arm(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
) -> dict[str, Any]:
    provider = create_chat_provider(
        dict(config),
        guard=guard,
        mock_reject_probe_ids=set(config["mock_reject_probe_ids"]),
    )
    traces: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    try:
        for job in jobs:
            query = retrieval_query(job["task"])
            try:
                if arm == "no_memory":
                    memory = NoMemoryBackend().recall(query)
                elif arm == "raw_history":
                    memory = RawHistoryBackend(
                        job["events"],
                        context_budget_tokens=config["context_budget_tokens"],
                    ).recall(query)
                else:
                    backend = FTS5Backend(
                        job["messages"],
                        top_k=config["top_k"],
                        budget=config["memory_injection_budget_tokens"],
                    )
                    try:
                        memory = backend.recall(query)
                    finally:
                        backend.close()
            except ContextOverflow as exc:
                traces.append(_empty_overflow_trace(job, arm, exc))
                continue
            calls_start = len(provider.records)
            try:
                result = run_action_probe(
                    task=job["task"],
                    rubric=job["rubric"],
                    memory=memory,
                    provider=provider,
                    arm=arm,
                    language=config["language"],
                    max_actions=config["max_actions"],
                )
            except ProviderError as exc:
                traces.append(_provider_error_trace(job, arm, exc))
                calls.extend(provider.records[calls_start:])
                continue
            traces.append(result["trace"])
            calls.extend(result["calls"])
            if result["trace"]["status"] == "budget_exceeded":
                break
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    prompts = {
        job["probe_id"]: build_agent_system_prompt(
            job["task"], language=config["language"]
        )
        for job in jobs
    }
    manifest = build_manifest(
        config=config,
        tasks={job["probe_id"]: job["task"] for job in jobs},
        rubrics={job["probe_id"]: job["rubric"] for job in jobs},
        prompts=prompts,
        catalogs={job["probe_id"]: action_catalog(job["task"]) for job in jobs},
        source_hashes=hashes,
        derived=derived,
    )
    metrics = aggregate_metrics(arm=arm, traces=traces, mode=config["mode"])
    agent_tokens = 0
    for call in calls:
        usage = call.get("usage") or {}
        if isinstance(usage, Mapping):
            agent_tokens += int(usage.get("prompt_tokens") or 0) + int(
                usage.get("completion_tokens") or 0
            )
    reasoning_values: list[int] = []
    for call in calls:
        usage = call.get("usage") or {}
        if isinstance(usage, Mapping):
            reasoning_values.append(int(usage.get("reasoning_tokens") or 0))
    metrics["tokens"] = {
        "agent": agent_tokens,
        "reasoning": {
            "total": sum(reasoning_values),
            "median_per_probe": (
                float(statistics.median(reasoning_values)) if reasoning_values else 0.0
            ),
            "max": max(reasoning_values) if reasoning_values else 0,
        },
        "memory_llm": None,
    }
    metrics["costs"] = {
        "cost_usd": round(guard.spent_usd, 8),
        "cost_scope": "agent_only",
        "memory_cost_status": "not_applicable",
    }
    metrics["budget_guard"] = guard.as_dict()
    metrics["provider_calls"] = len(calls)
    bundle = write_bundle(
        Path(config["out_dir"]) / config["name"] / arm,
        manifest=manifest,
        metrics=metrics,
        probes=traces,
        calls=calls,
    )
    return {
        "arm": arm,
        "bundle": str(bundle),
        "verification": verify_action_bundle(bundle),
        "probes_passed": metrics["probes_passed"],
        "probes_total": metrics["probes_total"],
    }


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    jobs, hashes, derived = build_jobs(config)
    config = dict(config)
    if config.get("max_calls") is None:
        config["max_calls"] = len(jobs) * int(config["max_actions"])
    validate_config(config)
    ensure_api_key(config)
    Path(config["out_dir"]).mkdir(parents=True, exist_ok=True)
    results = []
    for arm in config["arms"]:
        guard = BudgetGuard(
            max_calls=config["max_calls"], budget_cap_usd=config["budget_cap_usd"]
        )
        results.append(run_arm(config, arm, jobs, hashes, derived, guard))
    return {
        "name": config["name"],
        "protocol": "action_task",
        "mode": config["mode"],
        "provider": config["provider"],
        "self_test": config["mode"] == "offline",
        "probes_total": len(jobs),
        "arms": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the JSON run config")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    summary = run(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
