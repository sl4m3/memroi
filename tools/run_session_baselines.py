"""CLI for offline-first action-task session baselines.

Usage: python tools/run_session_baselines.py --config configs/scenarios/mini.json

The default mode is offline: no network client is constructed and no paid call
can be made. Live mode requires every explicit gate described in the config.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import sys
import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    digest_json,
    digest_text,
    frozen_assertion_rubric,
    frozen_task,
    iter_corpus_probes,
    load_json,
    probe_messages,
    retrieval_query,
    run_action_probe,
    verify_action_bundle,
    write_bundle,
)
from harness.hooks import HookDispatcher, load_hook_registry  # noqa: E402

# The adapter module is import-light (mem0ai itself is imported lazily only
# inside its production factory), so offline runs without the mem0 extra
# still load this runner fine.
from harness.mem0_oss_backend import (  # noqa: E402
    MEM0_RENDER_DEVIATION,
    Mem0OssBackend,
    MemoryBackendError,
    mem0ai_installed_version,
    segment_messages,
    split_rounds,
    validate_mem0_config,
)
from harness.ledgermind_backend import (  # noqa: E402
    LEDGERMIND_INGEST_FORMAT,
    LEDGERMIND_RENDER_DEVIATION,
    LedgerMindBackend,
    validate_ledgermind_config,
)
from harness.ledgermind_server import LedgerMindLocalServer  # noqa: E402
from harness.reme_backend import (  # noqa: E402
    REME_INGEST_FORMAT,
    REME_RENDER_DEVIATION,
    RemeBackend,
    build_codex_transcript,
    validate_reme_config,
)
from harness.reme_server import RemeShardServer  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetGuard,
    GenerationGate,
    ProviderError,
    create_chat_provider,
    make_generation_gate,
    make_provider_quota_limiter,
)
from harness.session_action_judge import (  # noqa: E402
    judge_config_from_config,
    make_live_semantic_judge,
)

VALID_ARMS = (
    "no_memory",
    "raw_history",
    "sqlite_fts5",
    "mem0_oss",
    "ledgermind",
    "reme",
)
LEGACY_ARMS = ("no_memory", "raw_history", "sqlite_fts5")


def canonicalize_token_file_key(config: dict[str, Any]) -> dict[str, Any]:
    """Fold the legacy ``openrouter_token_file`` key into ``provider_token_file``."""

    if "openrouter_token_file" in config:
        legacy_value = config.pop("openrouter_token_file")
        config.setdefault("provider_token_file", legacy_value)
    return config


DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    "name": "session-baselines",
    "arms": list(LEGACY_ARMS),
    "model": None,
    "language": DEFAULT_LANGUAGE,
    "top_k": DEFAULT_TOP_K,
    "context_budget_tokens": DEFAULT_CONTEXT_BUDGET_TOKENS,
    "memory_injection_budget_tokens": MEMORY_INJECTION_TOKEN_BUDGET,
    "max_actions": DEFAULT_MAX_ACTIONS,
    "workers": 1,
    "generation_concurrency": None,
    "max_output_tokens": 4096,
    "reasoning_effort": None,
    "agent_reasoning_effort": None,
    "memory_reasoning_effort": None,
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
    "base_url": "https://api.meta.ai/v1",
    "api_key_env": "MODEL_API_KEY",
    "provider_rpm": None,
    "provider_tpm": None,
    "provider_token_file": None,
    "prompt_cache_key": False,
    "scenarios": None,
    "provider_file_sha256": "",
    "hooks_file": None,
    "hooks_file_sha256": "",
    "hooks": [],
    "judge_enabled": False,
    "judge_model": None,
    "judge_reasoning_effort": "minimal",
    "judge_temperature": 0.0,
    "judge_max_output_tokens": 1024,
    "mem0_file": None,
    "mem0_file_sha256": "",
    "mem0_config_digest": "",
    "mem0ai_version": "",
    "mem0": {},
    "ledgermind_file": None,
    "ledgermind_file_sha256": "",
    "ledgermind_config_digest": "",
    "ledgermind_hook_sha256": "",
    "ledgermind_core_sha256": "",
    "ledgermind": {},
    "ledgermind_shards": None,
    "_ledgermind_config": None,
    "reme_file": None,
    "reme_file_sha256": "",
    "reme_config_digest": "",
    "reme_hook_sha256": "",
    "reme_image_digest": "",
    "reme": {},
    "reme_shards": None,
    "_reme_config": None,
}


def resolve_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _resolve_sidecar_file(ref: str, config_path: str | Path, label: str) -> Path:
    ref_path = Path(ref).expanduser()
    if ref_path.is_absolute():
        candidates = [ref_path]
    else:
        candidates = [
            (Path(config_path).expanduser().resolve().parent / ref_path),
            ROOT / ref_path,
            Path.cwd() / ref_path,
        ]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise SessionActionError(f"{label} not found: {ref}")
    return found


def _resolve_provider_file(ref: str, config_path: str | Path) -> Path:
    return _resolve_sidecar_file(ref, config_path, "provider_file")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a run config, merging its optional ``provider_file`` underneath.

    Scenario keys win over provider keys. The provider file holds model
    and connection constants (model, base URL, rates, reasoning, token
    file, quota); the scenario config holds data, arms, mode, and budgets.
    """

    overlay = load_json(path)
    config = dict(DEFAULTS)
    provider_ref = overlay.get("provider_file")
    if provider_ref is not None:
        if not isinstance(provider_ref, str) or not provider_ref.strip():
            raise SessionActionError("provider_file must be a non-empty string")
        provider_path = _resolve_provider_file(provider_ref, path)
        config.update(load_json(provider_path))
        config["provider_file_sha256"] = digest_file(provider_path)
    config.update(overlay)
    canonicalize_token_file_key(config)
    # Live runs must declare non-null workers/generation_concurrency/budget_cap_usd in the scenario file itself (missing or null is rejected) — no silent DEFAULTS for cost/throughput choices.
    if str(config.get("mode")) == "live":
        for key in ("workers", "generation_concurrency", "budget_cap_usd"):
            if overlay.get(key) is None:
                raise SessionActionError(
                    f"live config must explicitly set {key} in the scenario file"
                )
        if (
            "ledgermind" in (config.get("arms") or [])
            and overlay.get("ledgermind_shards") is None
        ):
            raise SessionActionError(
                "live config with ledgermind arm must explicitly set "
                "ledgermind_shards in the scenario file"
            )
        if "reme" in (config.get("arms") or []) and overlay.get("reme_shards") is None:
            raise SessionActionError(
                "live config with reme arm must explicitly set "
                "reme_shards in the scenario file"
            )
        if overlay.get("judge_enabled") is not True:
            raise SessionActionError(
                "live scoring must be semantic judge (judge_enabled=true in the "
                "scenario file); literal scoring is not a benchmark result"
            )
    # Hooks are part of the measured run configuration, not provider
    # constants: hooks_file is read only from the scenario overlay.
    config["hooks_file"] = overlay.get("hooks_file")
    config["hooks_file_sha256"] = ""
    config["hooks"] = []
    config.pop("_hooks_registry", None)
    if config["hooks_file"] is not None:
        hooks_ref = config["hooks_file"]
        if not isinstance(hooks_ref, str) or not hooks_ref.strip():
            raise SessionActionError("hooks_file must be a non-empty string")
        hooks_path = _resolve_sidecar_file(hooks_ref, path, "hooks_file")
        registry = load_hook_registry(hooks_path)
        config["hooks_file"] = hooks_ref
        config["hooks_file_sha256"] = registry.hooks_file_sha256
        config["hooks"] = registry.manifest_hooks()
        config["_hooks_registry"] = registry
    # The mem0 memory template is part of the measured run configuration,
    # not provider constants: mem0_file is read only from the scenario
    # overlay (same pattern as hooks_file). Secrets are resolved later, in
    # memory only, by the adapter's production factory.
    config["mem0_file"] = overlay.get("mem0_file")
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config.pop("_mem0_config", None)
    if config["mem0_file"] is not None:
        mem0_ref = config["mem0_file"]
        if not isinstance(mem0_ref, str) or not mem0_ref.strip():
            raise SessionActionError("mem0_file must be a non-empty string")
        mem0_path = _resolve_sidecar_file(mem0_ref, path, "mem0_file")
        resolved_mem0 = validate_mem0_config(
            load_json(mem0_path),
            run_base_url=str(config.get("base_url") or "") or None,
        )
        config["mem0_file"] = mem0_ref
        config["_mem0_config"] = resolved_mem0
        config["mem0_file_sha256"] = digest_file(mem0_path)
        config["mem0_config_digest"] = digest_json(resolved_mem0.redacted_dict())
        config["mem0ai_version"] = mem0ai_installed_version()
        config["mem0"] = {
            "reranker_mode": resolved_mem0.reranker_mode,
            "render_deviation": MEM0_RENDER_DEVIATION,
            "ingest": {
                "rounds_per_add": resolved_mem0.rounds_per_add,
                "max_messages_per_add": resolved_mem0.max_messages_per_add,
                "max_rendered_benchmark_tokens_per_add": (
                    resolved_mem0.max_rendered_benchmark_tokens_per_add
                ),
            },
            "scope_deviation": None,
            "timeout_s": resolved_mem0.timeout_s,
        }
    # The LedgerMind template is measured run configuration, read only from
    # the scenario overlay (same pattern as mem0_file). Secret values are
    # never stored here — only env names/token-file references.
    config["ledgermind_file"] = overlay.get("ledgermind_file")
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind_hook_sha256"] = ""
    config["ledgermind_core_sha256"] = ""
    config["ledgermind"] = {}
    config.pop("_ledgermind_config", None)
    if config["ledgermind_file"] is not None:
        ledgermind_ref = config["ledgermind_file"]
        if not isinstance(ledgermind_ref, str) or not ledgermind_ref.strip():
            raise SessionActionError("ledgermind_file must be a non-empty string")
        ledgermind_path = _resolve_sidecar_file(ledgermind_ref, path, "ledgermind_file")
        resolved_ledgermind = validate_ledgermind_config(
            load_json(ledgermind_path),
            run_base_url=str(config.get("base_url") or "") or None,
            run_model=str(config.get("model") or "") or None,
            run_route=(
                str(config["route"]) if isinstance(config.get("route"), str) else None
            ),
            run_reasoning_effort=(
                str(config.get("agent_reasoning_effort"))
                if config.get("agent_reasoning_effort") is not None
                else (
                    str(config["reasoning_effort"])
                    if config.get("reasoning_effort") is not None
                    else None
                )
            ),
            run_language=str(config.get("language") or "") or None,
        )
        config["ledgermind_file"] = ledgermind_ref
        config["_ledgermind_config"] = resolved_ledgermind
        config["ledgermind_file_sha256"] = digest_file(ledgermind_path)
        config["ledgermind_config_digest"] = digest_json(
            resolved_ledgermind.redacted_dict()
        )
        hook_path = resolved_ledgermind.resolved_hook_binary_path()
        hook_sha = ""
        try:
            if hook_path.is_file():
                hook_sha = digest_file(hook_path)
        except OSError:
            hook_sha = ""
        config["ledgermind_hook_sha256"] = hook_sha
        config["ledgermind"] = {
            "render_deviation": LEDGERMIND_RENDER_DEVIATION,
            "ingest_format": LEDGERMIND_INGEST_FORMAT,
            "hook_binary_sha256": hook_sha,
            "core_binary_sha256": "",
            "core_source": "",
            "profile": resolved_ledgermind.generation_profile,
            "context_limit": int(config.get("top_k") or 8),
            "generation_concurrency": resolved_ledgermind.generation_concurrency,
            "secret_refs": {
                "generation": "generation-api",
                "embedding": "embedding-api",
                "reranker": "reranker-api"
                if resolved_ledgermind.reranker_endpoint
                else None,
                "resolution_decision": "resolution-decision-api"
                if resolved_ledgermind.resolution_decision == "jev"
                else None,
            },
            "extraction_accounting": (
                "extraction runs inside LedgerMind Core beyond the memroi "
                "GenerationGate; rounds counted via BudgetGuard reserve, "
                "tokens/cost from provider telemetry when available, else "
                "rounds_counted_tokens_unmetered; Core-side "
                "generation_concurrency throttles extraction (RPM risk "
                "noted in metrics)"
            ),
        }
    # The ReMe template is measured run configuration, read only from
    # the scenario overlay (same pattern as ledgermind_file). Secret
    # values are never stored here — only env names/token-file refs;
    # the metering proxy resolves them in memory at shard start.
    config["reme_file"] = overlay.get("reme_file")
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme_hook_sha256"] = ""
    config["reme_image_digest"] = ""
    config["reme"] = {}
    config.pop("_reme_config", None)
    if config["reme_file"] is not None:
        reme_ref = config["reme_file"]
        if not isinstance(reme_ref, str) or not reme_ref.strip():
            raise SessionActionError("reme_file must be a non-empty string")
        reme_path = _resolve_sidecar_file(reme_ref, path, "reme_file")
        resolved_reme = validate_reme_config(
            load_json(reme_path),
            run_base_url=str(config.get("base_url") or "") or None,
            run_model=str(config.get("model") or "") or None,
            run_route=(
                str(config["route"]) if isinstance(config.get("route"), str) else None
            ),
            run_reasoning_effort=(
                str(config.get("agent_reasoning_effort"))
                if config.get("agent_reasoning_effort") is not None
                else (
                    str(config["reasoning_effort"])
                    if config.get("reasoning_effort") is not None
                    else None
                )
            ),
            run_language=str(config.get("language") or "") or None,
        )
        config["reme_file"] = reme_ref
        config["_reme_config"] = resolved_reme
        config["reme_file_sha256"] = digest_file(reme_path)
        config["reme_config_digest"] = digest_json(resolved_reme.redacted_dict())
        config["reme_image_digest"] = resolved_reme.image_digest
        hook_path = resolved_reme.resolved_hook_script_path()
        hook_sha = ""
        try:
            if hook_path.is_file():
                hook_sha = digest_file(hook_path)
        except OSError:
            hook_sha = ""
        config["reme_hook_sha256"] = hook_sha
        config["reme"] = {
            "render_deviation": REME_RENDER_DEVIATION,
            "ingest_format": REME_INGEST_FORMAT,
            "image": resolved_reme.image_ref,
            "plugin_tag": f"v{resolved_reme.image_tag}",
            "hook_script_sha256": resolved_reme.hook_script_sha256,
            "hooks_json_sha256": resolved_reme.hooks_json_sha256,
            "probe_read_path": "hook_fork_recall_only",
            "part2_format": "full_round",
            "part2_asymmetry": (
                "reme part2 = full boundary round (hook contract needs "
                "opening user prompt) vs mem0 clean split; source "
                "messages identical"
            ),
            "metering": {
                "status": "metered_proxy",
                "llm_model": resolved_reme.llm_model,
                "embedding_model": resolved_reme.embedding_model,
                "rates_usd_per_million": {
                    "input": float(config.get("input_rate_usd_per_million") or 0.0),
                    "cached_input": float(
                        config.get("cached_input_rate_usd_per_million") or 0.0
                    ),
                    "output": float(config.get("output_rate_usd_per_million") or 0.0),
                },
                "embedding_cost_usd_per_million": 0.0,
            },
            "deviations": [
                "searchLimit=8 (plugin default 5), parity with top_k=8",
                "autoMemoryInterval=5 (product default from config.example.json @v0.4.2.3); stage barrier force-flushes via native SessionStart and waits for queue receipts",
                "timezone=UTC in plugin config and service TZ (plugin default Asia/Shanghai)",
                "UserPromptSubmit fired during seeding replay; additionalContext discarded",
                "probe-fork uses recall-only plugin config (autoMemoryEnabled=false, autoRecall=true) and no Stop",
                "host transcript is Codex JSONL: first user text verbatim, intermediate assistant texts as phase=commentary (excluded by the product's own filter), final assistant text as phase=final_answer; system and tool content are never rendered",
                "final text rule: the host declares the last assistant text final (phase=final_answer, verbatim, regardless of tool calls in that message or tool results after it in the segment — no fabricated text); a mid-turn checkpoint interrupts the turn manually (Stop with the last assistant message as-is, verbatim) and the session continues, and part2 re-seals the full boundary turn verbatim; intermediate assistant texts render as phase=commentary and are excluded by the product",
                "extraction runs inside the ReMe service beyond memroi GenerationGate; counted via metering proxy, BudgetGuard.reserve per capture + record_cost settle",
                "embedding: hybrid 2048d Nemotron via metering proxy (phase-0 G1 verified: proxy base_url accepted, vector+keyword scores in recall)",
                "one fresh /data workspace per family via container recreation; service calls from harness are observational only (health_check/status/app_config)",
                "barrier settle_s is sustained queue-empty + health-chunk-stable + proxy-quiet (phase-0 G2: index watcher debounce/poll ~5s each; job_status does not list auto_memory executions)",
                "embedding token counts are estimated from request inputs when the upstream returns no usage object (Nemotron endpoint returns none; USD stays 0)",
                "async Stop delivery is detached exactly as the host's async hook (no per-segment wait; tracked processes reaped at the stage barrier, whose SessionStart flush also covers deliveries that skipped on the script writer lock or held below the batch interval)",
                "as_llm stream=false + parameters.max_tokens=16384 + temperature=0.0 (service defaults stream=true, max_tokens=65536): transport/accounting knobs so the metering proxy can count usage deterministically (phase-0 G3); same paid model/endpoint and tool-calling loop, no feature removed",
                "no reranker stage: the v0.4.2.3 tag schema has no rerank component or search rerank parameters (reme/config/default.yaml search_step: vector_weight/candidate_multiplier/expand_links/max_links_per_direction only); hybrid vector+BM25 RRF is the product's full retrieval",
            ],
        }
    # Semantic-judge settings are measured run configuration, read only
    # from the scenario overlay (same pattern as hooks_file/mem0_file):
    # judge_* keys in the provider file are deliberately ignored, so
    # provider_file_sha256 — and therefore LEGACY_GOLDEN — never moves.
    judge_enabled = overlay.get("judge_enabled", False)
    if not isinstance(judge_enabled, bool):
        raise SessionActionError("judge_enabled must be a boolean")
    config["judge_enabled"] = judge_enabled
    judge_model = overlay.get("judge_model")
    if judge_model is not None and (
        not isinstance(judge_model, str) or not judge_model.strip()
    ):
        raise SessionActionError("judge_model must be a non-empty string or null")
    config["judge_model"] = judge_model.strip() if judge_model is not None else None
    judge_effort = overlay.get("judge_reasoning_effort", "minimal")
    if not isinstance(judge_effort, str) or not judge_effort.strip():
        raise SessionActionError("judge_reasoning_effort must be a non-empty string")
    config["judge_reasoning_effort"] = judge_effort.strip()
    judge_temperature = overlay.get("judge_temperature", 0.0)
    if isinstance(judge_temperature, bool) or not isinstance(
        judge_temperature, (int, float)
    ):
        raise SessionActionError("judge_temperature must be a number")
    config["judge_temperature"] = float(judge_temperature)
    judge_max_output = overlay.get("judge_max_output_tokens", 1024)
    if isinstance(judge_max_output, bool) or not isinstance(
        judge_max_output, (int, float)
    ):
        raise SessionActionError("judge_max_output_tokens must be a positive integer")
    if int(judge_max_output) != judge_max_output or int(judge_max_output) <= 0:
        raise SessionActionError("judge_max_output_tokens must be a positive integer")
    config["judge_max_output_tokens"] = int(judge_max_output)
    # Memory backends in this contour are local and make no model calls:
    # reasoning effort belongs to the agent alone. Accept the explicit
    # agent_* name from provider/scenario configs.
    if config.get("agent_reasoning_effort") is not None:
        config["reasoning_effort"] = config["agent_reasoning_effort"]
    config["mode"] = str(config["mode"])
    if "provider" not in overlay:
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
    if config.get("scenarios") is not None:
        raw_scenarios = config["scenarios"]
        if (
            not isinstance(raw_scenarios, (list, tuple))
            or isinstance(raw_scenarios, (str, bytes))
            or not raw_scenarios
            or any(
                not isinstance(item, str) or not item.strip() for item in raw_scenarios
            )
        ):
            raise SessionActionError(
                "scenarios must be a non-empty list of scenario ids"
            )
        config["scenarios"] = [item.strip() for item in raw_scenarios]
    config["language"] = str(config["language"])
    config["max_actions"] = int(config["max_actions"])
    config["workers"] = _workers_of(config)
    config["generation_concurrency"] = _generation_concurrency_of(config)
    config["ledgermind_shards"] = _ledgermind_shards_of(config)
    config["reme_shards"] = _reme_shards_of(config)
    config["max_output_tokens"] = int(config["max_output_tokens"])
    config["top_k"] = int(config["top_k"])
    config["context_budget_tokens"] = int(config["context_budget_tokens"])
    config["memory_injection_budget_tokens"] = int(
        config["memory_injection_budget_tokens"]
    )
    config["max_calls"] = (
        None if config["max_calls"] is None else int(config["max_calls"])
    )
    for key in ("provider_rpm", "provider_tpm"):
        config[key] = None if config.get(key) is None else int(config[key])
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
    env_name = str(config.get("api_key_env") or "MODEL_API_KEY")
    if os.environ.get(env_name):
        return
    token_file = config.get("provider_token_file") or config.get(
        "openrouter_token_file"
    )
    if not token_file:
        raise SessionActionError(
            f"{env_name} is not set and provider_token_file is missing"
        )
    path = resolve_config_path(str(token_file))
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise SessionActionError(
            f"provider token file is not readable: {path}"
        ) from exc
    if not token:
        raise SessionActionError(f"provider token file is empty: {path}")
    os.environ[env_name] = token


def _workers_of(config: Mapping[str, Any]) -> int:
    value = config.get("workers", 1)
    if value is None:
        return 1
    return int(value)


def _generation_concurrency_of(config: Mapping[str, Any]) -> int | None:
    value = config.get("generation_concurrency")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SessionActionError("generation_concurrency must be a positive integer")
    return int(value)


def _ledgermind_shards_of(config: Mapping[str, Any]) -> int | None:
    value = config.get("ledgermind_shards")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SessionActionError("ledgermind_shards must be a positive integer")
    return int(value)


def _reme_shards_of(config: Mapping[str, Any]) -> int | None:
    value = config.get("reme_shards")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SessionActionError("reme_shards must be a positive integer")
    return int(value)


def validate_config(config: Mapping[str, Any]) -> None:
    unknown = [arm for arm in config["arms"] if arm not in VALID_ARMS]
    if unknown:
        raise SessionActionError(f"unknown arms: {unknown}")
    if "mem0_oss" in config["arms"]:
        if not config.get("_mem0_config"):
            raise SessionActionError(
                "mem0_oss arm requires mem0_file with a resolvable mem0 config"
            )
        if config["mode"] == "offline" and not config.get("_mem0_memory_factory"):
            raise SessionActionError(
                "mem0_oss arm requires live mode (extraction and local "
                "embedding services); offline is allowed only with a test "
                "_mem0_memory_factory"
            )
    if "ledgermind" in config["arms"]:
        if config.get("ledgermind_shards") is not None:
            # Strict type (bool/str/0 rejected) — same rule as
            # generation_concurrency below.
            _ledgermind_shards_of(config)
        if not config.get("_ledgermind_config"):
            raise SessionActionError(
                "ledgermind arm requires ledgermind_file with a resolvable "
                "ledgermind config"
            )
        if config["mode"] == "offline" and not (
            config.get("_ledgermind_server_factory")
            or config.get("_ledgermind_backend_factory")
            or config.get("_ledgermind_hook_factory")
        ):
            raise SessionActionError(
                "ledgermind arm requires live mode (LedgerMind Local/Core, "
                "hook binary and inference services); offline is allowed "
                "only with a test _ledgermind_server_factory or "
                "_ledgermind_backend_factory/_ledgermind_hook_factory seam"
            )
    if "reme" in config["arms"]:
        if config.get("reme_shards") is not None:
            _reme_shards_of(config)
        if not config.get("_reme_config"):
            raise SessionActionError(
                "reme arm requires reme_file with a resolvable reme config"
            )
        if config["mode"] == "offline" and not (
            config.get("_reme_server_factory") or config.get("_reme_backend_factory")
        ):
            raise SessionActionError(
                "reme arm requires live mode (ReMe container, hook script "
                "and inference services); offline is allowed only with a "
                "test _reme_server_factory or _reme_backend_factory seam"
            )
    if config["max_actions"] <= 0 or config["top_k"] <= 0:
        raise SessionActionError("max_actions and top_k must be positive")
    if _workers_of(config) < 1:
        raise SessionActionError("workers must be >= 1")
    if (
        _generation_concurrency_of(config) is not None
        and _generation_concurrency_of(config) < 1
    ):
        raise SessionActionError("generation_concurrency must be >= 1")
    if (
        config["context_budget_tokens"] <= 0
        or config["memory_injection_budget_tokens"] <= 0
    ):
        raise SessionActionError("token budgets must be positive")
    if config.get("judge_enabled"):
        judge_effort = config.get("judge_reasoning_effort", "minimal")
        if not isinstance(judge_effort, str) or not judge_effort.strip():
            raise SessionActionError(
                "judge_reasoning_effort must be a non-empty string"
            )
        judge_temperature = config.get("judge_temperature", 0.0)
        if isinstance(judge_temperature, bool) or not isinstance(
            judge_temperature, (int, float)
        ):
            raise SessionActionError("judge_temperature must be a number")
        if float(judge_temperature) < 0:
            raise SessionActionError("judge_temperature must not be negative")
        judge_max_output = config.get("judge_max_output_tokens", 1024)
        if (
            isinstance(judge_max_output, bool)
            or not isinstance(judge_max_output, int)
            or judge_max_output <= 0
        ):
            raise SessionActionError(
                "judge_max_output_tokens must be a positive integer"
            )
        judge_model = config.get("judge_model")
        if judge_model is not None and (
            not isinstance(judge_model, str) or not judge_model.strip()
        ):
            raise SessionActionError("judge_model must be a non-empty string or null")
        if config["mode"] == "offline" and not config.get("_judge_client_factory"):
            raise SessionActionError(
                "judge_enabled in offline mode requires a test "
                "_judge_client_factory (the live judge never runs offline)"
            )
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
    if config.get("judge_enabled") and not (
        config.get("judge_model") or config.get("model")
    ):
        raise SessionActionError("judge requires a model (judge_model or model)")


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
    wanted = config.get("scenarios")
    wanted_set: set[str] | None = None
    if wanted is not None:
        unknown = [item for item in wanted if item not in events_by_scenario]
        if unknown:
            raise SessionActionError(f"unknown scenarios in config: {unknown}")
        wanted_set = set(wanted)
    jobs: list[dict[str, Any]] = []
    derived = False
    for entry in iter_corpus_probes(corpus):
        if wanted_set is not None and entry["scenario_id"] not in wanted_set:
            continue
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
        messages = probe_messages(scenario, probe_id)
        jobs.append(
            {
                "probe_id": probe_id,
                "scenario_id": scenario_id,
                "stage_id": entry["stage_id"],
                "group": entry["group"],
                "is_derived": is_derived,
                "task": task,
                "rubric": assertion_rubric,
                # Probe-level forbidden values (corpus side, evaluation
                # only): the semantic judge guard reads them; the agent
                # wire never sees them.
                "forbidden": probe.get("forbidden")
                if isinstance(probe.get("forbidden"), Mapping)
                else {},
                # Raw history is the session prefix verbatim (including
                # tool_calls), exactly as a real agent would have seen it.
                "events": messages,
                "messages": messages,
            }
        )
    if not jobs:
        raise SessionActionError("no probes matched the scenario filter")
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
            "unknown_fields": [],
            "forbidden_current_fields": [],
            "recorded_values": {},
            "rubric_version": int(job["rubric"].get("version", 2)),
            "scoring_scope": (
                "literal_typed_assertions_v3_not_unrestricted_prose"
                if job["rubric"].get("version") == 3
                else "closed_typed_assertions_not_unrestricted_prose"
            ),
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


def _memory_error_trace(
    job: Mapping[str, Any], arm: str, exc: MemoryBackendError
) -> dict[str, Any]:
    """A mem0 ingest/search failure is one probe's result, not a crash."""

    trace = _empty_overflow_trace(job, arm, exc)
    trace["status"] = "memory_error"
    trace["execution_status"] = "memory_error"
    trace["termination_reason"] = "memory_error"
    trace["context_overflow_count"] = 0
    return trace


def mem0_work_root(config: Mapping[str, Any], arm: str) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "mem0_oss_work"


def _make_mem0_backend(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    run_counter: dict[str, int],
    run_token: str,
    run_lock: threading.Lock | None = None,
    generation_gate: GenerationGate | None = None,
) -> Mem0OssBackend:
    return Mem0OssBackend.from_config(
        config["_mem0_config"],
        scenario_id=str(scenario_id),
        workdir=mem0_work_root(config, "mem0_oss"),
        budget_tokens=config["memory_injection_budget_tokens"],
        top_k=config["top_k"],
        memory_factory=config.get("_mem0_memory_factory"),
        run_token=run_token,
        run_counter=run_counter,
        run_lock=run_lock,
        generation_gate=generation_gate,
    )


# Reserve of gated generations per mem0 ``add`` for the derived guard
# ``max_calls``. mem0ai 2.2.1 facts (step-0 source read): the sync
# ``Memory.add`` v1.1 path (``_add_to_vector_store``) calls
# ``llm.generate_response`` exactly once per add (extraction; there is
# no separate update-decision generation in the phased batch pipeline),
# and the backend never uses the procedural-memory path. K=1 is taken
# from that proof, and the E2 smoke re-measures the live ratio before
# the full run.
_MEM0_CALLS_PER_ADD_RESERVE = 1


def _mem0_expected_adds(
    config: Mapping[str, Any], families: list[dict[str, Any]]
) -> int:
    """Offline expected add count for the continuous mem0 plan.

    Deterministic and computed before any model call: every planner
    segment record is rendered/segmented under the template ingest
    caps (``segment_messages``); empty-render records contribute 0.
    """

    resolved = config.get("_mem0_config")
    if resolved is None:
        return 0
    total = 0
    for family in families:
        for entry in family["entries"]:
            for record in entry["segments"]:
                segments, _rounds, _count = segment_messages(
                    record["messages"],
                    rounds_per_add=resolved.rounds_per_add,
                    max_messages_per_add=resolved.max_messages_per_add,
                    max_rendered_tokens_per_add=(
                        resolved.max_rendered_benchmark_tokens_per_add
                    ),
                )
                total += len(segments)
    return total


def _update_mem0_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_adds: int,
) -> None:
    """Record the continuous family plan in ``config["mem0"]["continuous"]``.

    ``probe_read_path``/``part2_format`` state the asymmetry against
    ledgermind explicitly: mem0 probes read via plain ``search`` and
    its boundary part 2 is a clean-split continuation (deltas exactly
    once), while ledgermind probes read via a hook fork and re-carry
    the full boundary round in part 2. Source messages are identical;
    only each arm's internal submission contract differs.
    """

    block = config.get("mem0") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "memroi:{scenario_id}",
        "probe_read_path": "search_only",
        "part2_format": "clean_split",
        "part2_asymmetry": (
            "mem0 part2 = continuation only (clean split, each delta "
            "submitted once) vs ledgermind part2 = full boundary round "
            "(its hook contract needs the opening user prompt); source "
            "messages identical, submission contracts differ"
        ),
        "expected_add_calls": int(expected_adds),
        "calls_per_add_reserve": _MEM0_CALLS_PER_ADD_RESERVE,
        "families": [
            {
                "scenario_id": str(family["scenario_id"]),
                "rounds_planned": int(family["rounds_planned"]),
                "probes": [
                    {
                        "probe_id": str(entry["job"]["probe_id"]),
                        "segments": len(entry["segments"]),
                    }
                    for entry in family["entries"]
                ],
            }
            for family in families
        ],
    }


def ledgermind_work_root(
    config: Mapping[str, Any], arm: str, shard_index: int | None = None
) -> Path:
    root = Path(config["out_dir"]) / str(config["name"]) / "ledgermind_work"
    if shard_index is None:
        return root
    return root / f"shard-{shard_index}"


def _ledgermind_shard_resolved(base: Any, shards_eff: int) -> Any:
    """Per-shard resolved config with split Core generation concurrency.

    The template ``generation_concurrency`` (50) is divided across the
    simultaneously-live shard servers (ceil; 50/4 -> 13) so the
    aggregate stays what it is today. With a single shard the base
    object is returned unchanged (digest/manifest do not move). The
    runner-side generation gate is NOT split — it stays one per arm.
    """

    if base is None or shards_eff <= 1:
        return base
    per_shard = -(-int(base.generation_concurrency) // int(shards_eff))
    return dataclasses.replace(base, generation_concurrency=per_shard)


# Q1 part-2 format (plan continuous-session-probe-fork, step A3): the
# preferred format is a clean message split — part 1 is the boundary
# round prefix up to the checkpoint, part 2 is only the continuation
# messages (no overlap, no full re-ingest). The backend carries the
# boundary round's opening user text as the part-2 hook prompt hint so
# the continuation is not skipped as ``skipped_no_user``.
#
# SMOKE RESULT (2026-12-09, probe-fork-smoke-e2, clean split): rounds
# ingested cleanly (4 submitted/terminal, 0 skipped) but E2-P2 fields
# collapsed to 0/5 correct (all "unknown") vs baseline 4/5, and E2-P1
# dropped failing_expr. Per the plan's Q1 gate the format was flipped
# to the fallback below and re-smoked: part 2 carries the full
# boundary round under its ``-part2`` round_id (the old
# boundary-repeat content, but with a stable distinct id and the
# probe still between part 1 and part 2).
_LEDGERMIND_PART2_FULL_ROUND = True


def _segment_record(
    scenario_id: str,
    ordinal: int,
    messages: list[dict[str, Any]],
    *,
    part: str = "full",
    prompt: str | None = None,
) -> dict[str, Any]:
    round_id = f"{scenario_id}-r{ordinal}"
    if part != "full":
        round_id = f"{round_id}-part{part}"
    record: dict[str, Any] = {
        "round_id": round_id,
        "messages": list(messages),
        "part": str(part),
        "ordinal": int(ordinal),
    }
    if prompt:
        record["prompt"] = prompt
    return record


def _first_user_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in messages:
        if str(message.get("role") or "") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


def _ledgermind_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ledgermind family plan (thin wrapper over ``_scenario_families``).

    Ledgermind uses the full-round part-2 format
    (``_LEDGERMIND_PART2_FULL_ROUND``): its hook contract needs the
    boundary round's opening user prompt on every submission, so the
    part-2 record re-carries the full boundary round under its own
    ``-part2`` round_id. Behavior is unchanged from the pre-generalization
    planner.
    """

    return _scenario_families(jobs, part2_full_round=_LEDGERMIND_PART2_FULL_ROUND)


# ReMe part-2 format: full boundary round, symmetric with
# ``_LEDGERMIND_PART2_FULL_ROUND`` — the hook contract needs the
# opening user prompt of the completed turn on every capture.
_REME_PART2_FULL_ROUND = True


def _reme_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """ReMe family plan (thin wrapper over ``_scenario_families``)."""

    return _scenario_families(jobs, part2_full_round=_REME_PART2_FULL_ROUND)


def _assign_reme_families(
    families: list[dict[str, Any]], shards: int
) -> list[list[dict[str, Any]]]:
    """LPT assignment delegating to the shared ledgermind assigner."""

    return _assign_ledgermind_families(families, shards)


def _reme_expected_captures(
    config: Mapping[str, Any], families: list[dict[str, Any]]
) -> int:
    """Offline expected capture count for the reme family plan.

    Deterministic before any model call: a segment captures iff
    its Codex rendering is complete (user + final pair, final =
    last assistant text verbatim). Part1 fragments seal like full
    segments (host manually interrupts the turn at the checkpoint);
    only segments without a user+assistant pair do not capture.
    """

    if config.get("_reme_config") is None:
        return 0
    total = 0
    for family in families:
        for entry in family["entries"]:
            for record in entry["segments"]:
                _records, _user, _final, complete, _dropped = build_codex_transcript(
                    record["messages"],
                    turn_id=str(record["round_id"]),
                    session_id="",
                    base_ts=0.0,
                )
                if complete:
                    total += 1
    return total


def _update_reme_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_captures: int,
) -> None:
    """Record the continuous family plan in ``config["reme"]["continuous"]``."""

    block = config.get("reme") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "reme-workspace:{scenario_id}",
        "probe_read_path": "hook_fork_recall_only",
        "part2_format": "full_round",
        "part2_asymmetry": (
            "reme part2 = full boundary round (hook contract needs "
            "opening user prompt) vs mem0 clean split; source "
            "messages identical"
        ),
        "expected_captures": int(expected_captures),
        "calls_per_capture_reserve": 1,
        "families": [
            {
                "scenario_id": str(family["scenario_id"]),
                "rounds_planned": int(family["rounds_planned"]),
                "probes": [
                    {
                        "probe_id": str(entry["job"]["probe_id"]),
                        "segments": len(entry["segments"]),
                    }
                    for entry in family["entries"]
                ],
            }
            for family in families
        ],
    }


def reme_work_root(
    config: Mapping[str, Any], arm: str, shard_index: int | None = None
) -> Path:
    root = Path(config["out_dir"]) / str(config["name"]) / "reme_work"
    if shard_index is None:
        return root
    return root / f"shard-{shard_index}"


def _reme_rates(config: Mapping[str, Any]) -> dict[str, float]:
    return {
        "input": float(config.get("input_rate_usd_per_million") or 0.0),
        "cached_input": float(config.get("cached_input_rate_usd_per_million") or 0.0),
        "output": float(config.get("output_rate_usd_per_million") or 0.0),
    }


def _scenario_families(
    jobs: list[dict[str, Any]], *, part2_full_round: bool
) -> list[dict[str, Any]]:
    """Group jobs into scenario families with per-probe ingest segments.

    Shared planner for the continuous family paths (ledgermind and
    mem0). A family is one ``scenario_id`` whose probes (in checkpoint
    order: ``(len(messages), original index)``) form a single
    cumulative conversation, submitted as one continuous session:
    stage segment -> terminal barrier -> probe (read-only) -> next
    stage segment. The plan is computed fully *before* any probe runs
    (fail-fast on non-prefix continuations and duplicate round_ids),
    so a mid-round split is already applied when part 1 is submitted.

    Each entry carries ``segments``: the ingest records for that probe
    since the previous checkpoint. Every record has a stable memroi
    ``round_id`` (``{scenario}-r{ordinal}`` for whole rounds,
    ``{scenario}-r{ordinal}-part{1|2|...}`` for boundary fragments),
    the messages to submit and ``part`` (``"full"`` or the fragment
    number). Continuity is validated fail-fast: probe messages must be
    a message-prefix continuation of the previous probe.

    Mid-round checkpoints (probe k-1 ends inside a round that probe k
    continues; family E2 on the real corpus) split the boundary round
    at the checkpoint message boundary: the fragment already submitted
    with probe k-1 becomes ``-part1`` and the continuation is submitted
    as the head of probe k's segment (``-part2``, or the next fragment
    number if the same round is split again). ``part2_full_round``
    selects the part-2 format:

    - ``True`` (ledgermind): part 2 carries the *full* boundary round.
      The ledgermind hook contract needs the opening user prompt on
      every submission (clean split was smoke-tested on E2 and scored
      0/5 on E2-P2 — see ``_LEDGERMIND_PART2_FULL_ROUND``).
    - ``False`` (mem0, clean split): part 2 carries only the
      continuation messages — deltas submitted exactly once, no
      overlap, no doubled extraction cost. mem0 renders fragments as
      they are and has no hook-prompt requirement (it ignores the
      ``prompt`` hint this planner still attaches). Source messages are
      identical either way (part1+part2 == the full boundary round,
      modulo the ledgermind full-round re-carry); only each arm's
      internal submission contract differs. This asymmetry is stated
      in the run manifest (``probe_read_path`` / ``part2_format``).
    """

    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    order: list[str] = []
    for index, job in enumerate(jobs):
        scenario_id = str(job["scenario_id"])
        if scenario_id not in grouped:
            grouped[scenario_id] = []
            order.append(scenario_id)
        grouped[scenario_id].append((index, job))
    families: list[dict[str, Any]] = []
    for scenario_id in order:
        entries_sorted = sorted(
            grouped[scenario_id], key=lambda pair: (len(pair[1]["messages"]), pair[0])
        )
        entries: list[dict[str, Any]] = []
        prev_messages: list[Any] | None = None
        prev_rounds: list[list[dict[str, Any]]] | None = None
        prev_probe_id = ""
        rounds_planned = 0
        total_rounds = 0
        for index, job in entries_sorted:
            probe_id = str(job["probe_id"])
            messages = job["messages"]
            rounds = split_rounds(messages)
            segments: list[dict[str, Any]] = []
            if prev_messages is None:
                segments = [
                    _segment_record(scenario_id, ordinal, round_messages)
                    for ordinal, round_messages in enumerate(rounds, start=1)
                ]
            else:
                assert prev_rounds is not None
                if list(messages[: len(prev_messages)]) != list(prev_messages):
                    raise SessionActionError(
                        f"family {scenario_id}: probe {probe_id} "
                        f"messages are not a continuation of probe "
                        f"{prev_probe_id}"
                    )
                if prev_rounds == rounds[: len(prev_rounds)]:
                    segments = [
                        _segment_record(scenario_id, ordinal, rounds[ordinal - 1])
                        for ordinal in range(len(prev_rounds) + 1, len(rounds) + 1)
                    ]
                elif (
                    prev_rounds
                    and len(prev_rounds) <= len(rounds)
                    and prev_rounds[:-1] == rounds[: len(prev_rounds) - 1]
                    and rounds[len(prev_rounds) - 1][: len(prev_rounds[-1])]
                    == prev_rounds[-1]
                    and len(rounds[len(prev_rounds) - 1]) > len(prev_rounds[-1])
                ):
                    # Mid-round checkpoint: probe k-1 stopped inside the
                    # boundary round (its last segment record) and probe
                    # k continues it. Rename that record to its -partN
                    # fragment id and submit the continuation as the
                    # head of this segment.
                    boundary_ordinal = len(prev_rounds)  # 1-based
                    full_boundary = rounds[boundary_ordinal - 1]
                    prev_entry = entries[-1]
                    if not prev_entry["segments"]:
                        raise SessionActionError(
                            f"family {scenario_id}: probe {probe_id} "
                            f"mid-round continuation has no boundary segment "
                            f"from probe {prev_probe_id}"
                        )
                    prev_record = prev_entry["segments"][-1]
                    if int(prev_record.get("ordinal") or 0) != boundary_ordinal:
                        raise SessionActionError(
                            f"family {scenario_id}: probe {probe_id} "
                            f"boundary segment ordinal mismatch for probe "
                            f"{prev_probe_id}"
                        )
                    if str(prev_record.get("part")) == "full":
                        prev_record["part"] = "1"
                        prev_record["round_id"] = (
                            f"{scenario_id}-r{boundary_ordinal}-part1"
                        )
                        part_no = 2
                    else:
                        part_no = int(str(prev_record["part"])) + 1
                        prev_record["round_id"] = (
                            f"{scenario_id}-r{boundary_ordinal}"
                            f"-part{prev_record['part']}"
                        )
                    if len(prev_rounds[-1]) >= len(full_boundary):
                        raise SessionActionError(
                            f"family {scenario_id}: probe {probe_id} "
                            f"boundary part1 is not shorter than the full round"
                        )
                    continuation = list(full_boundary[len(prev_rounds[-1]) :])
                    if part2_full_round:
                        head_messages = list(full_boundary)
                        head_prompt = None
                    else:
                        head_messages = continuation
                        head_prompt = _first_user_prompt(full_boundary) or None
                    segments.append(
                        _segment_record(
                            scenario_id,
                            boundary_ordinal,
                            head_messages,
                            part=str(part_no),
                            prompt=head_prompt,
                        )
                    )
                    segments.extend(
                        _segment_record(scenario_id, ordinal, rounds[ordinal - 1])
                        for ordinal in range(boundary_ordinal + 1, len(rounds) + 1)
                    )
                else:
                    raise SessionActionError(
                        f"family {scenario_id}: probe {probe_id} "
                        f"rounds are not a continuation of probe {prev_probe_id}"
                    )
            rounds_planned += len(segments)
            total_rounds = len(rounds)
            entries.append(
                {
                    "job_index": index,
                    "job": job,
                    "segments": segments,
                }
            )
            prev_messages = list(messages)
            prev_rounds = rounds
            prev_probe_id = probe_id
        # Stable ids are unique within a family (fail-fast).
        seen_ids: list[str] = []
        for entry in entries:
            for record in entry["segments"]:
                seen_ids.append(str(record["round_id"]))
        if len(seen_ids) != len(set(seen_ids)):
            raise SessionActionError(
                f"family {scenario_id}: duplicate segment round_id"
            )
        families.append(
            {
                "scenario_id": scenario_id,
                "space_id": f"memroi-{scenario_id}",
                "entries": entries,
                # Semantic rounds of the family's last probe (unique
                # rounds); rounds_planned counts actual submissions
                # (== total_rounds + one extra fragment per mid-round
                # checkpoint).
                "total_rounds": total_rounds,
                "rounds_planned": rounds_planned,
            }
        )
    return families


def _assign_ledgermind_families(
    families: list[dict[str, Any]], shards: int
) -> list[list[dict[str, Any]]]:
    """LPT-assign families to shards by ``total_rounds`` load.

    Families are taken in descending load (tie-break ``scenario_id``
    ascending); each goes to the least-loaded shard (tie-break smaller
    shard index). The effective shard count is
    ``min(shards, len(families))`` — empty shards never start. The
    result is a pure, deterministic function of the families.
    """

    if isinstance(shards, bool) or not isinstance(shards, int) or shards < 1:
        raise SessionActionError("ledgermind_shards must be a positive integer")
    if not families:
        return []
    shards_eff = min(shards, len(families))
    assignment: list[list[dict[str, Any]]] = [[] for _ in range(shards_eff)]
    loads = [0] * shards_eff
    for family in sorted(
        families, key=lambda fam: (-int(fam["total_rounds"]), str(fam["scenario_id"]))
    ):
        target = min(range(shards_eff), key=lambda i: (loads[i], i))
        assignment[target].append(family)
        loads[target] += int(family["total_rounds"])
    return assignment


def _make_ledgermind_server(
    config: Mapping[str, Any],
    jobs: list[dict[str, Any]],
    *,
    run_token: str,
    space_ids: list[str] | None = None,
    workdir: str | Path | None = None,
    resolved_config: Any = None,
) -> Any:
    factory = config.get("_ledgermind_server_factory")
    if space_ids is None:
        space_ids = [str(family["space_id"]) for family in _ledgermind_families(jobs)]
    if workdir is None:
        workdir = ledgermind_work_root(config, "ledgermind")
    if resolved_config is None:
        resolved_config = config["_ledgermind_config"]
    if factory is not None:
        try:
            parameters = [
                p
                for p in inspect.signature(factory).parameters.values()
                if p.kind
                in (
                    p.POSITIONAL_ONLY,
                    p.POSITIONAL_OR_KEYWORD,
                    p.KEYWORD_ONLY,
                    p.VAR_POSITIONAL,
                    p.VAR_KEYWORD,
                )
            ]
        except (TypeError, ValueError):
            parameters = []
        names = {p.name for p in parameters}
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in parameters)
        kwargs: dict[str, Any] = {}
        if has_var_kw or "space_ids" in names:
            kwargs["space_ids"] = space_ids
        if has_var_kw or "workdir" in names:
            kwargs["workdir"] = workdir
        if has_var_kw or "run_token" in names:
            kwargs["run_token"] = run_token
        if has_var_kw or "resolved_config" in names or len(parameters) >= 1:
            return factory(resolved_config, **kwargs)
        return factory(**kwargs)
    return LedgerMindLocalServer(
        resolved_config,
        space_ids=space_ids,
        workdir=workdir,
        run_token=run_token,
    )


def _make_ledgermind_backend(
    config: Mapping[str, Any],
    job: Mapping[str, Any],
    *,
    server: Any,
    run_counter: dict[str, int],
    run_lock: threading.Lock,
    run_token: str,
    guard: BudgetGuard,
    workdir: str | Path | None = None,
    memory_space_id: str | None = None,
    prior_rounds_submitted: int = 0,
) -> Any:
    factory = config.get("_ledgermind_backend_factory") or config.get(
        "_ledgermind_hook_factory"
    )
    kwargs: dict[str, Any] = {
        "probe_id": str(job["probe_id"]),
        "workdir": workdir
        if workdir is not None
        else ledgermind_work_root(config, "ledgermind"),
        "budget_tokens": config["memory_injection_budget_tokens"],
        "top_k": config["top_k"],
        "server": server,
        "run_token": run_token,
        "run_counter": run_counter,
        "run_lock": run_lock,
        "guard": guard,
    }
    if factory is not None:
        try:
            parameters = list(inspect.signature(factory).parameters.values())
        except (TypeError, ValueError):
            parameters = []
        names = {p.name for p in parameters}
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in parameters)
        # Family-facade arguments are forwarded only to factories that
        # declare them (or accept **kwargs); strict legacy fakes keep
        # working unchanged.
        if has_var_kw or "memory_space_id" in names:
            kwargs["memory_space_id"] = memory_space_id
        if has_var_kw or "prior_rounds_submitted" in names:
            kwargs["prior_rounds_submitted"] = prior_rounds_submitted
        positional = [
            p
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if has_var_kw or "resolved_config" in names or len(positional) >= 1:
            return factory(config["_ledgermind_config"], **kwargs)
        return factory(**kwargs)
    kwargs["memory_space_id"] = memory_space_id
    kwargs["prior_rounds_submitted"] = prior_rounds_submitted
    return LedgerMindBackend(
        config["_ledgermind_config"],
        **kwargs,
    )


def _make_reme_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    shard_index: int,
    workdir: str | Path | None = None,
) -> Any:
    factory = config.get("_reme_server_factory")
    if workdir is None:
        workdir = reme_work_root(config, "reme", shard_index)
    resolved = config["_reme_config"]
    if factory is not None:
        kwargs: dict[str, Any] = {
            "shard_index": shard_index,
            "workdir": workdir,
            "run_token": run_token,
        }
        try:
            parameters = list(inspect.signature(factory).parameters.values())
        except (TypeError, ValueError):
            parameters = []
        names = {p.name for p in parameters}
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in parameters)
        accepted = {
            key: value for key, value in kwargs.items() if has_var_kw or key in names
        }
        positional = [
            p
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if has_var_kw or "resolved_config" in names or len(positional) >= 1:
            return factory(resolved, **accepted)
        return factory(**accepted)
    return RemeShardServer(
        resolved,
        shard_index=shard_index,
        workdir=workdir,
        run_token=run_token,
        rates=_reme_rates(config),
    )


def _make_reme_backend(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    server: Any,
    run_counter: dict[str, Any],
    run_lock: threading.Lock,
    run_token: str,
    guard: BudgetGuard,
    workdir: str | Path | None = None,
) -> Any:
    factory = config.get("_reme_backend_factory")
    kwargs: dict[str, Any] = {
        "scenario_id": str(scenario_id),
        "workdir": workdir if workdir is not None else reme_work_root(config, "reme"),
        "budget_tokens": config["memory_injection_budget_tokens"],
        "top_k": config["top_k"],
        "server": server,
        "run_token": run_token,
        "run_counter": run_counter,
        "run_lock": run_lock,
        "guard": guard,
    }
    if factory is not None:
        try:
            parameters = list(inspect.signature(factory).parameters.values())
        except (TypeError, ValueError):
            parameters = []
        names = {p.name for p in parameters}
        has_var_kw = any(p.kind == p.VAR_KEYWORD for p in parameters)
        accepted = {
            key: value for key, value in kwargs.items() if has_var_kw or key in names
        }
        positional = [
            p
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if has_var_kw or "resolved_config" in names or len(positional) >= 1:
            return factory(config["_reme_config"], **accepted)
        return factory(**accepted)
    return RemeBackend(
        config["_reme_config"],
        **kwargs,
    )


def _update_ledgermind_manifest_core(config: Any, server: Any) -> None:
    block = config.get("ledgermind") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    core_sha = getattr(server, "core_sha256", "") or ""
    core_source = getattr(server, "core_source", "") or ""
    if core_sha:
        block["core_binary_sha256"] = core_sha
        config["ledgermind_core_sha256"] = core_sha
    if core_source:
        block["core_source"] = core_source


def _update_ledgermind_manifest_shards(
    config: Any, shard_infos: list[dict[str, Any]]
) -> None:
    """Record the shard topology in ``config["ledgermind"]["shards"]``.

    All shard servers run the same Core binary from the same template;
    a sha/source mismatch between shards is a topology error, not a
    manifest detail. Template-level top keys (including the template
    ``generation_concurrency``) are preserved for bundle compatibility;
    the effective per-shard concurrency lives in each shard entry.
    """

    block = config.get("ledgermind") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    identities = {
        (
            str(info.get("core_binary_sha256") or ""),
            str(info.get("core_source") or ""),
        )
        for info in shard_infos
    }
    if len(identities) > 1:
        raise SessionActionError(
            "ledgermind shard servers disagree on Core binary "
            f"(sha256/source): {sorted(identities)!r}"
        )
    if identities:
        ((core_sha, core_source),) = identities
        if core_sha:
            block["core_binary_sha256"] = core_sha
            config["ledgermind_core_sha256"] = core_sha
        if core_source:
            block["core_source"] = core_source
    block["probe_read_path"] = "hook_fork"
    block["shards"] = [
        {
            "index": int(info["index"]),
            "probe_read_path": "hook_fork",
            "generation_concurrency": int(info["generation_concurrency"]),
            "core_binary_sha256": str(info.get("core_binary_sha256") or ""),
            "core_source": str(info.get("core_source") or ""),
            "workdir": str(info["workdir"]),
            "memory_space_ids": list(info["memory_space_ids"]),
            "families": list(info["families"]),
            "rounds_planned": int(info["rounds_planned"]),
        }
        for info in shard_infos
    ]


def _aggregate_ledgermind_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_ledgermind_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    telemetry_complete = all(
        bool(row.get("telemetry_complete")) for row in arm_memory_stats
    )
    return {
        "rounds_submitted": total("rounds_submitted"),
        "rounds_terminal": total("rounds_terminal"),
        "rounds_missing": total("rounds_missing"),
        "rounds_hook_failed": total("rounds_hook_failed"),
        "skipped_no_user": total("skipped_no_user"),
        "skipped_orphan_tool_results": total("skipped_orphan_tool_results"),
        "rounds_fabricated_final": total("rounds_fabricated_final"),
        "rounds_delivered": total("rounds_delivered"),
        "drain_delivered_explicit": total("drain_delivered_explicit"),
        "drain_failed": total("drain_failed"),
        "live_rounds_submitted": total("live_rounds_submitted"),
        "live_skipped_budget": total("live_skipped_budget"),
        "hook_calls": total("hook_calls"),
        "hook_failures": total("hook_failures"),
        "recall_calls": total("recall_calls"),
        "search_calls": total("search_calls"),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cost_usd": total_cost("extraction_cost_usd"),
        "caps": {
            "max_rounds_per_probe": resolved.limits.max_rounds_per_probe,
            "max_rounds_per_run": resolved.limits.max_rounds_per_run,
        },
        "cap_exceeded_probes": [
            str(row["probe_id"]) for row in arm_memory_stats if row.get("cap_exceeded")
        ],
        "telemetry_complete": telemetry_complete,
        # Never claim metered for this arm (review MEDIUM-2): the shared
        # telemetry cursor makes extraction totals/cost exact-once across
        # parallel probes, but live-phase extraction events are written
        # after the last per-probe read, so whole-run completeness cannot
        # be proven from probe stats alone.
        "status": "rounds_counted_tokens_unmetered",
    }


def _update_reme_manifest_shards(
    config: Any, shard_infos: list[dict[str, Any]]
) -> None:
    """Record shard topology; image digest must agree across shards."""

    block = config.get("reme") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    identities = {str(info.get("image_digest") or "") for info in shard_infos}
    if len(identities) > 1:
        raise SessionActionError(
            f"reme shard servers disagree on image digest: {sorted(identities)!r}"
        )
    block["probe_read_path"] = "hook_fork_recall_only"
    block["shards"] = [
        {
            "index": int(info["index"]),
            "probe_read_path": "hook_fork_recall_only",
            "image_digest": str(info.get("image_digest") or ""),
            "workdir": str(info["workdir"]),
            "families": list(info["families"]),
            "rounds_planned": int(info["rounds_planned"]),
            "container_starts_ms": [
                float(value) for value in info.get("container_starts_ms") or []
            ],
        }
        for info in shard_infos
    ]


def _aggregate_reme_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_reme_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    metering_complete = all(
        bool(row.get("metering_complete")) for row in arm_memory_stats
    )
    return {
        "captures": total("captures"),
        "capture_missing": total("capture_missing"),
        "segments_incomplete": total("segments_incomplete"),
        "seed_recall_calls": total("seed_recall_calls"),
        "hook_calls": total("hook_calls"),
        "hook_failures": total("hook_failures"),
        "recall_calls": total("recall_calls"),
        "search_calls": total("search_calls"),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": total_cost("extraction_cost_usd"),
        "embedding_calls": total("embedding_calls"),
        "embedding_tokens": total("embedding_tokens"),
        "embedding_cost_usd": 0.0,
        "metering_complete": metering_complete,
        "caps": {
            "max_rounds_per_probe": resolved.limits.max_rounds_per_probe,
            "max_rounds_per_run": resolved.limits.max_rounds_per_run,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "status": "metered_proxy",
    }


def _aggregate_memory_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
    *,
    generation_gate: GenerationGate | None = None,
    arm: str | None = None,
) -> dict[str, Any] | None:
    if not arm_memory_stats:
        return None
    if arm == "ledgermind" or (
        arm is None
        and "ledgermind" in (config.get("arms") or ())
        and config.get("_ledgermind_config") is not None
        and any("rounds_submitted" in row for row in arm_memory_stats)
    ):
        return _aggregate_ledgermind_stats(config, arm_memory_stats)
    if arm == "reme":
        return _aggregate_reme_stats(config, arm_memory_stats)
    resolved_mem0 = config["_mem0_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    aggregated: dict[str, Any] = {
        "add_calls": total("add_calls"),
        "search_calls": total("search_calls"),
        "retried_search_calls": total("retried_search_calls"),
        "retried_add_calls": total("retried_add_calls"),
        "rendered_benchmark_tokens": total("rendered_benchmark_tokens"),
        "planner_segments_submitted": total("planner_segments_submitted"),
        "empty_segments": total("empty_segments"),
        "caps": {
            "max_add_calls_per_family": resolved_mem0.max_add_calls_per_family,
            "max_add_calls_per_run": resolved_mem0.max_add_calls_per_run,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "status": "calls_counted_tokens_unmetered",
    }
    if generation_gate is not None or config.get("generation_concurrency") is not None:
        aggregated["extraction_calls"] = total("extraction_calls")
        aggregated["extraction_prompt_tokens"] = total("extraction_prompt_tokens")
        aggregated["extraction_completion_tokens"] = total(
            "extraction_completion_tokens"
        )
        aggregated["extraction_cost_usd"] = total_cost("extraction_cost_usd")
        aggregated["status"] = "metered_generation_gate"
    return aggregated


def _attach_hook_events(trace: dict[str, Any], dispatcher: Any) -> dict[str, Any]:
    if dispatcher is not None and getattr(dispatcher, "records", None):
        trace["hook_events"] = list(dispatcher.records)
    return trace


def _call_judge_factory(
    factory: Any, config: Mapping[str, Any], guard: Any, generation_gate: Any
) -> Any:
    """Test seam mirroring ``_mem0_memory_factory`` arity flexibility."""

    try:
        parameters = [
            p
            for p in inspect.signature(factory).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]
    except (TypeError, ValueError):
        parameters = []
    if any(p.kind == p.VAR_POSITIONAL for p in parameters) or len(parameters) >= 3:
        return factory(config, guard, generation_gate)
    if len(parameters) == 2:
        return factory(config, guard)
    if len(parameters) == 1:
        return factory(config)
    return factory()


def _make_judge_client(
    config: Mapping[str, Any],
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
) -> Any | None:
    """One judge client per arm sharing the arm guard/gate (plan §4.5)."""

    if not config.get("judge_enabled"):
        return None
    factory = config.get("_judge_client_factory")
    if factory is not None:
        return _call_judge_factory(factory, config, guard, generation_gate)
    if config.get("mode") == "offline":
        raise SessionActionError(
            "judge_enabled in offline mode requires a test "
            "_judge_client_factory (the live judge never runs offline)"
        )
    return make_live_semantic_judge(config, guard, generation_gate)


def run_arm(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
) -> dict[str, Any]:
    if arm == "ledgermind":
        # Ledgermind always runs the family path (one continuous
        # session/space per scenario), regardless of workers/shards:
        # workers=1 is the same path on a single pool thread and
        # ledgermind_shards=None means one shard. The legacy
        # per-probe re-seed path is gone.
        return _run_ledgermind_family_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate
        )
    if arm == "mem0_oss":
        # Mem0 always runs the continuous family path (one memory per
        # scenario; probes only read), regardless of workers: workers=1
        # is the same path on a single pool thread. The legacy per-probe
        # full-prefix re-ingest path is gone.
        return _run_mem0_family_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate
        )
    if arm == "reme":
        return _run_reme_family_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate
        )
    if _workers_of(config) > 1:
        return _run_arm_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate=generation_gate
        )
    if generation_gate is not None:
        provider = create_chat_provider(
            dict(config),
            guard=guard,
            mock_reject_probe_ids=set(config["mock_reject_probe_ids"]),
            quota_limiter=generation_gate.limiter,
            generation_semaphore=generation_gate.semaphore,
        )
    else:
        provider = create_chat_provider(
            dict(config),
            guard=guard,
            mock_reject_probe_ids=set(config["mock_reject_probe_ids"]),
        )
    judge_client = _make_judge_client(config, guard, generation_gate)
    traces: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    hooks_registry = config.get("_hooks_registry")
    arm_memory_stats: list[dict[str, Any]] = []
    try:
        for job in jobs:
            query = retrieval_query(job["task"])
            dispatcher = None
            if hooks_registry is not None and hooks_registry.entries:
                dispatcher = HookDispatcher(
                    hooks_registry,
                    probe_id=str(job["probe_id"]),
                    task_id=str(job["task"].get("id") or job["probe_id"]),
                    arm=arm,
                    scenario_id=str(job["scenario_id"]),
                )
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
            except MemoryBackendError as exc:
                traces.append(
                    _attach_hook_events(_memory_error_trace(job, arm, exc), dispatcher)
                )
                continue
            except ContextOverflow as exc:
                traces.append(
                    _attach_hook_events(
                        _empty_overflow_trace(job, arm, exc), dispatcher
                    )
                )
                continue
            if dispatcher is not None:
                dispatcher.emit(
                    "memory_recalled",
                    step=None,
                    fields={
                        "backend": str(memory.diagnostics.get("backend") or arm),
                        "tokens": memory.tokens,
                        "item_count": memory.item_count,
                        "omitted_count": memory.omitted_count,
                        "diagnostics_digest": digest_json(memory.diagnostics),
                        "memory_text_digest": digest_text(memory.text),
                        "query_digest": digest_text(query),
                    },
                )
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
                    hooks=dispatcher,
                    judge_client=judge_client,
                    forbidden_by_field=job.get("forbidden"),
                    judge_config=judge_config_from_config(config)
                    if judge_client is not None
                    else None,
                    live_capture=None,
                )
            except ProviderError as exc:
                traces.append(
                    _attach_hook_events(
                        _provider_error_trace(job, arm, exc), dispatcher
                    )
                )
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
    memory_stats_agg = _aggregate_memory_stats(
        config, arm_memory_stats, generation_gate=generation_gate, arm=arm
    )
    metrics = aggregate_metrics(
        arm=arm,
        traces=traces,
        mode=config["mode"],
        calls=calls,
        cost_usd=guard.spent_usd,
        budget_guard=guard.as_dict(),
        memory_stats=memory_stats_agg,
    )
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


def _run_arm_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
) -> dict[str, Any]:
    """Parallel twin of the sequential ``run_arm`` body (workers > 1).

    One thread pool over jobs inside the arm. Providers are per-thread
    (thread-local) but share the arm's single ``BudgetGuard`` (created by
    ``run``) and a single ``ProviderQuotaLimiter`` instance. Per-probe
    artifacts never depend on scheduling order: traces are reassembled in
    job order, calls are concatenated in (job index, provider-record)
    order, and hooks dispatchers stay per-probe. A ``budget_exceeded``
    trace does not abort already-submitted probes; the shared guard keeps
    rejecting their calls, so evaluation is unaffected by ordering.
    """

    workers = _workers_of(config)
    if arm == "ledgermind":
        return _run_ledgermind_family_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate
        )
    if arm == "mem0_oss":
        return _run_mem0_family_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate
        )
    if arm == "reme":
        return _run_reme_family_parallel(
            config, arm, jobs, hashes, derived, guard, generation_gate
        )
    limiter = (
        generation_gate.limiter
        if generation_gate is not None
        else make_provider_quota_limiter(dict(config))
    )
    thread_state = threading.local()
    created_providers: list[Any] = []
    providers_lock = threading.Lock()
    mock_reject = set(config["mock_reject_probe_ids"])

    def thread_provider() -> Any:
        provider = getattr(thread_state, "provider", None)
        if provider is None:
            provider = create_chat_provider(
                dict(config),
                guard=guard,
                mock_reject_probe_ids=mock_reject,
                quota_limiter=limiter,
                generation_semaphore=(
                    generation_gate.semaphore if generation_gate is not None else None
                ),
            )
            thread_state.provider = provider
            with providers_lock:
                created_providers.append(provider)
        return provider

    hooks_registry = config.get("_hooks_registry")
    # One judge client shared by every worker thread (guard/gate are
    # thread-safe; LiveSemanticJudge records are lock-guarded).
    judge_client = _make_judge_client(config, guard, generation_gate)

    def process_one(index_job: tuple[int, dict[str, Any]]):
        index, job = index_job
        query = retrieval_query(job["task"])
        dispatcher = None
        if hooks_registry is not None and hooks_registry.entries:
            dispatcher = HookDispatcher(
                hooks_registry,
                probe_id=str(job["probe_id"]),
                task_id=str(job["task"].get("id") or job["probe_id"]),
                arm=arm,
                scenario_id=str(job["scenario_id"]),
            )
        # Generic per-probe memory stats slot (mem0 rows).
        mem0_stats: dict[str, Any] | None = None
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
        except MemoryBackendError as exc:
            return (
                index,
                _attach_hook_events(_memory_error_trace(job, arm, exc), dispatcher),
                [],
                mem0_stats,
            )
        except ContextOverflow as exc:
            return (
                index,
                _attach_hook_events(_empty_overflow_trace(job, arm, exc), dispatcher),
                [],
                mem0_stats,
            )
        if dispatcher is not None:
            dispatcher.emit(
                "memory_recalled",
                step=None,
                fields={
                    "backend": str(memory.diagnostics.get("backend") or arm),
                    "tokens": memory.tokens,
                    "item_count": memory.item_count,
                    "omitted_count": memory.omitted_count,
                    "diagnostics_digest": digest_json(memory.diagnostics),
                    "memory_text_digest": digest_text(memory.text),
                    "query_digest": digest_text(query),
                },
            )
        provider = thread_provider()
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
                hooks=dispatcher,
                judge_client=judge_client,
                forbidden_by_field=job.get("forbidden"),
                judge_config=judge_config_from_config(config)
                if judge_client is not None
                else None,
                live_capture=None,
            )
        except ProviderError as exc:
            return (
                index,
                _attach_hook_events(_provider_error_trace(job, arm, exc), dispatcher),
                list(provider.records[calls_start:]),
                mem0_stats,
            )
        return (index, result["trace"], list(result["calls"]), mem0_stats)

    results: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(process_one, (index, job)): index
                for index, job in enumerate(jobs)
            }
            for future in as_completed(futures):
                index, trace, probe_calls, mem0_stats = future.result()
                results[index] = (trace, probe_calls, mem0_stats)
    finally:
        for provider in created_providers:
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
    return _assemble_and_write_arm_bundle(
        config,
        arm,
        jobs,
        hashes,
        derived,
        guard,
        generation_gate,
        results,
    )


def _assemble_and_write_arm_bundle(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None,
    results: Mapping[int, tuple[dict[str, Any], list[dict[str, Any]], Any]],
) -> dict[str, Any]:
    """Assemble per-job results into the arm bundle (job order).

    Shared tail of the legacy parallel path and the ledgermind family
    path: traces/calls are re-ordered by job index regardless of
    execution scheduling, memory stats are aggregated over the
    per-probe rows that carry them.
    """

    traces = [results[index][0] for index in range(len(jobs))]
    calls: list[dict[str, Any]] = []
    for index in range(len(jobs)):
        calls.extend(results[index][1])
    arm_memory_stats = [
        results[index][2]
        for index in range(len(jobs))
        if isinstance(results[index][2], dict)
    ]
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
    metrics = aggregate_metrics(
        arm=arm,
        traces=traces,
        mode=config["mode"],
        calls=calls,
        cost_usd=guard.spent_usd,
        budget_guard=guard.as_dict(),
        memory_stats=_aggregate_memory_stats(
            config, arm_memory_stats, generation_gate=generation_gate, arm=arm
        ),
    )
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


def _run_ledgermind_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
) -> dict[str, Any]:
    """Family-parallel ledgermind execution (shard pool, schema A).

    Families (one ``scenario_id`` = one cumulative ``memory_space``)
    are LPT-assigned to a pool of shard servers that run concurrently;
    within a shard, families execute sequentially under a per-shard
    lock (v1: the whole family stays on its shard). Each probe facade
    ingests only its segment records into the family space, waits for
    the cumulative terminal (the stage barrier), then recalls through
    a temporary hook fork; the probe writes nothing into the family
    space for any probe (no live capture, no Stop seal). One
    ``BudgetGuard``/``GenerationGate``/judge client and
    one round counter are shared by the whole arm; results are
    reassembled in job order by ``_assemble_and_write_arm_bundle``.
    """

    workers = _workers_of(config)
    families = _ledgermind_families(jobs)
    # Always the family path: ledgermind_shards=None (offline/test
    # configs) means a single shard; workers only bounds the pool.
    declared_shards = _ledgermind_shards_of(config) or 1
    assignment = _assign_ledgermind_families(families, declared_shards)
    shards_eff = len(assignment)
    shard_resolved = _ledgermind_shard_resolved(
        config.get("_ledgermind_config"), shards_eff
    )
    arm_token = uuid.uuid4().hex[:8]

    limiter = (
        generation_gate.limiter
        if generation_gate is not None
        else make_provider_quota_limiter(dict(config))
    )
    thread_state = threading.local()
    created_providers: list[Any] = []
    providers_lock = threading.Lock()
    mock_reject = set(config["mock_reject_probe_ids"])

    def thread_provider() -> Any:
        provider = getattr(thread_state, "provider", None)
        if provider is None:
            provider = create_chat_provider(
                dict(config),
                guard=guard,
                mock_reject_probe_ids=mock_reject,
                quota_limiter=limiter,
                generation_semaphore=(
                    generation_gate.semaphore if generation_gate is not None else None
                ),
            )
            thread_state.provider = provider
            with providers_lock:
                created_providers.append(provider)
        return provider

    hooks_registry = config.get("_hooks_registry")
    judge_client = _make_judge_client(config, guard, generation_gate)
    ledgermind_run_counter: dict[str, int] = {"rounds": 0}
    ledgermind_run_lock = threading.Lock()
    shard_locks = [threading.Lock() for _ in range(shards_eff)]
    shard_servers: list[Any] = []
    shard_tokens: list[str] = []
    shard_workdirs: list[Path] = []
    prepared: dict[tuple[int, str], Any] = {}

    def process_family(
        shard_index: int, family: dict[str, Any]
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        server = shard_servers[shard_index]
        run_token = shard_tokens[shard_index]
        workdir = shard_workdirs[shard_index]
        with shard_locks[shard_index]:
            prior = 0
            poison_kind: str | None = None
            poison_exc: BaseException | None = None
            entries = family["entries"]
            for position, entry in enumerate(entries):
                job = entry["job"]
                index = entry["job_index"]
                query = retrieval_query(job["task"])
                dispatcher = None
                if hooks_registry is not None and hooks_registry.entries:
                    dispatcher = HookDispatcher(
                        hooks_registry,
                        probe_id=str(job["probe_id"]),
                        task_id=str(job["task"].get("id") or job["probe_id"]),
                        arm=arm,
                        scenario_id=str(job["scenario_id"]),
                    )
                if poison_exc is not None:
                    # An earlier probe of this family failed its
                    # ingest/recall: the cumulative seeded state is
                    # unusable, so later probes are not executed.
                    if poison_kind == "overflow":
                        assert isinstance(poison_exc, ContextOverflow)
                        trace = _empty_overflow_trace(job, arm, poison_exc)
                    else:
                        assert isinstance(poison_exc, MemoryBackendError)
                        trace = _memory_error_trace(job, arm, poison_exc)
                    out[index] = (_attach_hook_events(trace, dispatcher), [], None)
                    continue
                prepared_key = (shard_index, str(family["scenario_id"]))
                if position == 0 and prepared_key in prepared:
                    backend = prepared.pop(prepared_key)
                else:
                    backend = _make_ledgermind_backend(
                        config,
                        job,
                        server=server,
                        run_counter=ledgermind_run_counter,
                        run_lock=ledgermind_run_lock,
                        run_token=run_token,
                        guard=guard,
                        workdir=workdir,
                        memory_space_id=str(family["space_id"]),
                        prior_rounds_submitted=prior,
                    )
                try:
                    ingest_rounds = getattr(backend, "ingest_rounds", None)
                    if not callable(ingest_rounds):
                        raise SessionActionError(
                            "ledgermind family facade must implement "
                            "ingest_rounds(segments)"
                        )
                    ingest_rounds(entry["segments"])
                    memory = backend.recall(query)
                except MemoryBackendError as exc:
                    try:
                        stats: Any = backend.stats()
                    except Exception:
                        stats = None
                    backend.close()
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
                        ),
                        [],
                        stats,
                    )
                    poison_kind = "memory"
                    poison_exc = exc
                    continue
                except ContextOverflow as exc:
                    try:
                        stats = backend.stats()
                    except Exception:
                        stats = None
                    backend.close()
                    out[index] = (
                        _attach_hook_events(
                            _empty_overflow_trace(job, arm, exc), dispatcher
                        ),
                        [],
                        stats,
                    )
                    poison_kind = "overflow"
                    poison_exc = exc
                    continue
                if dispatcher is not None:
                    dispatcher.emit(
                        "memory_recalled",
                        step=None,
                        fields={
                            "backend": str(memory.diagnostics.get("backend") or arm),
                            "tokens": memory.tokens,
                            "item_count": memory.item_count,
                            "omitted_count": memory.omitted_count,
                            "diagnostics_digest": digest_json(memory.diagnostics),
                            "memory_text_digest": digest_text(memory.text),
                            "query_digest": digest_text(query),
                        },
                    )
                provider = thread_provider()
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
                        hooks=dispatcher,
                        judge_client=judge_client,
                        forbidden_by_field=job.get("forbidden"),
                        judge_config=judge_config_from_config(config)
                        if judge_client is not None
                        else None,
                        live_capture=None,
                    )
                except ProviderError as exc:
                    stats = backend.stats()
                    backend.close()
                    prior += int(stats.get("rounds_submitted") or 0)
                    out[index] = (
                        _attach_hook_events(
                            _provider_error_trace(job, arm, exc), dispatcher
                        ),
                        list(provider.records[calls_start:]),
                        stats,
                    )
                    continue
                stats = backend.stats()
                backend.close()
                prior += int(stats.get("rounds_submitted") or 0)
                out[index] = (result["trace"], list(result["calls"]), stats)
        return out

    results: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
    try:
        # Start shard servers sequentially (each start blocks until
        # READY, so starts stagger naturally); any failure closes the
        # shards already up and aborts before probes run.
        for shard_index, fam_list in enumerate(assignment):
            token = f"{arm_token}-s{shard_index}"
            workdir = ledgermind_work_root(config, arm, shard_index)
            shard_jobs = [
                entry["job"] for family in fam_list for entry in family["entries"]
            ]
            server = _make_ledgermind_server(
                config,
                shard_jobs,
                run_token=token,
                space_ids=[str(family["space_id"]) for family in fam_list],
                workdir=workdir,
                resolved_config=shard_resolved,
            )
            shard_servers.append(server)
            shard_tokens.append(token)
            shard_workdirs.append(workdir)
            server.start()
        shard_infos = [
            {
                "index": shard_index,
                "generation_concurrency": int(
                    getattr(shard_resolved, "generation_concurrency", 0) or 0
                ),
                "core_binary_sha256": getattr(server, "core_sha256", "") or "",
                "core_source": getattr(server, "core_source", "") or "",
                "workdir": f"shard-{shard_index}",
                "memory_space_ids": [str(family["space_id"]) for family in fam_list],
                "families": [str(family["scenario_id"]) for family in fam_list],
                "rounds_planned": sum(
                    int(family["rounds_planned"]) for family in fam_list
                ),
                "probe_read_path": "hook_fork",
            }
            for shard_index, (server, fam_list) in enumerate(
                zip(shard_servers, assignment)
            )
        ]
        _update_ledgermind_manifest_shards(config, shard_infos)
        # Fail-fast prepare: construct + prepare the first probe facade
        # of each shard's first family before the probe loop.
        for shard_index, fam_list in enumerate(assignment):
            first_family = fam_list[0]
            first_job = first_family["entries"][0]["job"]
            backend = _make_ledgermind_backend(
                config,
                first_job,
                server=shard_servers[shard_index],
                run_counter=ledgermind_run_counter,
                run_lock=ledgermind_run_lock,
                run_token=shard_tokens[shard_index],
                guard=guard,
                workdir=shard_workdirs[shard_index],
                memory_space_id=str(first_family["space_id"]),
                prior_rounds_submitted=0,
            )
            backend.prepare()
            prepared[(shard_index, str(first_family["scenario_id"]))] = backend
        with ThreadPoolExecutor(max_workers=min(workers, shards_eff)) as pool:
            futures = []
            max_depth = max((len(fam_list) for fam_list in assignment), default=0)
            for depth in range(max_depth):
                for shard_index, fam_list in enumerate(assignment):
                    if depth < len(fam_list):
                        futures.append(
                            pool.submit(process_family, shard_index, fam_list[depth])
                        )
            for future in as_completed(futures):
                results.update(future.result())
    finally:
        for backend in prepared.values():
            try:
                backend.close()
            except Exception:
                pass
        prepared.clear()
        for server in shard_servers:
            try:
                server.close()
            except Exception:
                pass
        for provider in created_providers:
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
    return _assemble_and_write_arm_bundle(
        config, arm, jobs, hashes, derived, guard, generation_gate, results
    )


def _run_mem0_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
) -> dict[str, Any]:
    """Continuous family mem0 execution (one backend per scenario).

    Each family (one ``scenario_id``) owns one ``Mem0OssBackend`` for
    the whole arm run: stage segments are submitted exactly once via
    ``ingest_rounds`` (clean-split part 2 — see ``_scenario_families``),
    the method's return is the terminal barrier, and the probe only
    reads via ``recall`` (search-only read path; nothing about the
    probe is written to the store). Families run in parallel across
    workers; within a family entries are strictly sequential in
    checkpoint order. ``workers=1`` is the same path on one thread.

    Failure semantics (owner decision, differs from ledgermind):
    an *ingest* failure on a stage poisons the rest of the family
    (cumulative state after a broken submission is unusable; later
    probes of that family become ``memory_error`` without executing).
    A *recall/search/rerank* failure on one probe does NOT poison the
    family: the probe is recorded as ``memory_error``, but search is
    read-only, the store state is untouched, and the next stage
    proceeds normally. ``ProviderError`` from the agent (after a
    successful recall) likewise never poisons. Other families are
    never affected. Probe stats rows are stage deltas (snapshot diff
    around ingest+recall), so their sums equal the family's
    cumulative backend totals.
    """

    workers = _workers_of(config)
    families = _scenario_families(jobs, part2_full_round=False)
    expected_adds = _mem0_expected_adds(config, families)
    run_counter: dict[str, int] = {"add_calls": 0}
    run_lock = threading.Lock()
    run_token = uuid.uuid4().hex[:8]

    limiter = (
        generation_gate.limiter
        if generation_gate is not None
        else make_provider_quota_limiter(dict(config))
    )
    thread_state = threading.local()
    created_providers: list[Any] = []
    providers_lock = threading.Lock()
    mock_reject = set(config["mock_reject_probe_ids"])

    def thread_provider() -> Any:
        provider = getattr(thread_state, "provider", None)
        if provider is None:
            provider = create_chat_provider(
                dict(config),
                guard=guard,
                mock_reject_probe_ids=mock_reject,
                quota_limiter=limiter,
                generation_semaphore=(
                    generation_gate.semaphore if generation_gate is not None else None
                ),
            )
            thread_state.provider = provider
            with providers_lock:
                created_providers.append(provider)
        return provider

    hooks_registry = config.get("_hooks_registry")
    judge_client = _make_judge_client(config, guard, generation_gate)

    def stage_row(
        backend: Mem0OssBackend,
        before: dict[str, Any],
        job: Mapping[str, Any],
    ) -> dict[str, Any]:
        row = backend.stats_delta(before)
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        family: dict[str, Any], backend: Mem0OssBackend
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        scenario_id = str(family["scenario_id"])
        poison_kind: str | None = None
        poison_exc: BaseException | None = None
        try:
            for entry in family["entries"]:
                job = entry["job"]
                index = entry["job_index"]
                query = retrieval_query(job["task"])
                dispatcher = None
                if hooks_registry is not None and hooks_registry.entries:
                    dispatcher = HookDispatcher(
                        hooks_registry,
                        probe_id=str(job["probe_id"]),
                        task_id=str(job["task"].get("id") or job["probe_id"]),
                        arm=arm,
                        scenario_id=scenario_id,
                    )
                if poison_exc is not None:
                    # An earlier stage of this family failed its ingest:
                    # the cumulative store state is unusable, so later
                    # probes are not executed.
                    if poison_kind == "overflow":
                        assert isinstance(poison_exc, ContextOverflow)
                        trace = _empty_overflow_trace(job, arm, poison_exc)
                    else:
                        assert isinstance(poison_exc, MemoryBackendError)
                        trace = _memory_error_trace(job, arm, poison_exc)
                    out[index] = (_attach_hook_events(trace, dispatcher), [], None)
                    continue
                before = backend.stats()
                try:
                    backend.ingest_rounds(entry["segments"])
                except MemoryBackendError as exc:
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
                        ),
                        [],
                        stage_row(backend, before, job),
                    )
                    poison_kind = "memory"
                    poison_exc = exc
                    continue
                except ContextOverflow as exc:
                    out[index] = (
                        _attach_hook_events(
                            _empty_overflow_trace(job, arm, exc), dispatcher
                        ),
                        [],
                        stage_row(backend, before, job),
                    )
                    poison_kind = "overflow"
                    poison_exc = exc
                    continue
                try:
                    memory = backend.recall(query)
                except MemoryBackendError as exc:
                    # Owner decision: a search/rerank failure marks only
                    # this probe. Search is read-only and the family's
                    # cumulative state is unchanged, so the next stage
                    # proceeds normally (no poisoning).
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
                        ),
                        [],
                        stage_row(backend, before, job),
                    )
                    continue
                except ContextOverflow as exc:
                    out[index] = (
                        _attach_hook_events(
                            _empty_overflow_trace(job, arm, exc), dispatcher
                        ),
                        [],
                        stage_row(backend, before, job),
                    )
                    continue
                row = stage_row(backend, before, job)
                if dispatcher is not None:
                    dispatcher.emit(
                        "memory_recalled",
                        step=None,
                        fields={
                            "backend": str(memory.diagnostics.get("backend") or arm),
                            "tokens": memory.tokens,
                            "item_count": memory.item_count,
                            "omitted_count": memory.omitted_count,
                            "diagnostics_digest": digest_json(memory.diagnostics),
                            "memory_text_digest": digest_text(memory.text),
                            "query_digest": digest_text(query),
                        },
                    )
                provider = thread_provider()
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
                        hooks=dispatcher,
                        judge_client=judge_client,
                        forbidden_by_field=job.get("forbidden"),
                        judge_config=judge_config_from_config(config)
                        if judge_client is not None
                        else None,
                        live_capture=None,
                    )
                except ProviderError as exc:
                    # Agent failure after a successful recall: memory did
                    # not change and nothing was written, so the family
                    # is not poisoned.
                    out[index] = (
                        _attach_hook_events(
                            _provider_error_trace(job, arm, exc), dispatcher
                        ),
                        list(provider.records[calls_start:]),
                        row,
                    )
                    continue
                out[index] = (result["trace"], list(result["calls"]), row)
        finally:
            backend.close()
        return out

    results: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
    prepared: dict[str, Mem0OssBackend] = {}
    try:
        # Fail-fast prepare: construct + prepare every family's backend
        # before the pool starts, so config/package failures abort the
        # run instead of producing per-probe memory_error traces.
        for family in families:
            backend = _make_mem0_backend(
                config,
                str(family["scenario_id"]),
                run_counter=run_counter,
                run_token=run_token,
                run_lock=run_lock,
                generation_gate=generation_gate,
            )
            backend.prepare()
            prepared[str(family["scenario_id"])] = backend
        _update_mem0_manifest_families(config, families, expected_adds=expected_adds)
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [
                pool.submit(
                    process_family,
                    family,
                    prepared.pop(str(family["scenario_id"])),
                )
                for family in families
            ]
            for future in as_completed(futures):
                results.update(future.result())
    finally:
        for backend in prepared.values():
            try:
                backend.close()
            except Exception:
                pass
        prepared.clear()
        for provider in created_providers:
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
    return _assemble_and_write_arm_bundle(
        config, arm, jobs, hashes, derived, guard, generation_gate, results
    )


def _reme_recall(backend: Any, query: str, probe_id: str) -> Any:
    """Recall with explicit probe_id when the backend accepts it."""

    recall = backend.recall
    try:
        parameters = list(inspect.signature(recall).parameters.values())
    except (TypeError, ValueError):
        parameters = []
    names = {p.name for p in parameters}
    has_var_kw = any(p.kind == p.VAR_KEYWORD for p in parameters)
    if has_var_kw or "probe_id" in names:
        return recall(query, probe_id=probe_id)
    return recall(query)


def _run_reme_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
) -> dict[str, Any]:
    """Family-parallel reme execution (shard pool, container per family).

    Families are LPT-assigned to shard servers; within a shard they
    run sequentially under a per-shard lock, and the shard container
    is recreated with a fresh workspace for every family. One backend
    per family seeds cumulatively (stage barrier inside
    ``ingest_rounds``); probes read through the recall-only hook
    fork. Failure semantics follow mem0 (owner decision): ingest /
    barrier / metering failures poison the rest of the family, a
    recall failure marks only that probe ``memory_error`` (the fork
    is read-only), and agent ``ProviderError`` never poisons.
    """

    workers = _workers_of(config)
    families = _reme_families(jobs)
    expected_captures = _reme_expected_captures(config, families)
    declared_shards = _reme_shards_of(config) or 1
    assignment = _assign_reme_families(families, declared_shards)
    shards_eff = len(assignment)
    arm_token = uuid.uuid4().hex[:8]

    limiter = (
        generation_gate.limiter
        if generation_gate is not None
        else make_provider_quota_limiter(dict(config))
    )
    thread_state = threading.local()
    created_providers: list[Any] = []
    providers_lock = threading.Lock()
    mock_reject = set(config["mock_reject_probe_ids"])

    def thread_provider() -> Any:
        provider = getattr(thread_state, "provider", None)
        if provider is None:
            provider = create_chat_provider(
                dict(config),
                guard=guard,
                mock_reject_probe_ids=mock_reject,
                quota_limiter=limiter,
                generation_semaphore=(
                    generation_gate.semaphore if generation_gate is not None else None
                ),
            )
            thread_state.provider = provider
            with providers_lock:
                created_providers.append(provider)
        return provider

    hooks_registry = config.get("_hooks_registry")
    judge_client = _make_judge_client(config, guard, generation_gate)
    reme_run_counter: dict[str, Any] = {
        "rounds": 0,
        "reme_memory_settled_usd": 0.0,
    }
    reme_run_lock = threading.Lock()
    shard_locks = [threading.Lock() for _ in range(shards_eff)]
    shard_servers: list[Any] = []
    shard_tokens: list[str] = []
    shard_workdirs: list[Path] = []
    prepared: dict[tuple[int, str], Any] = {}

    def stage_row(
        backend: Any, before: Mapping[str, Any], job: Mapping[str, Any]
    ) -> dict[str, Any]:
        stats_delta = getattr(backend, "stats_delta", None)
        if callable(stats_delta):
            row = dict(stats_delta(before))
        else:
            row = dict(backend.stats())
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        shard_index: int, family: dict[str, Any]
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        server = shard_servers[shard_index]
        run_token = shard_tokens[shard_index]
        workdir = shard_workdirs[shard_index]
        scenario_id = str(family["scenario_id"])
        with shard_locks[shard_index]:
            # Fresh /data workspace per family (idempotent reuse for
            # the shard's preflight-started first family).
            start_family = getattr(server, "start_family", None)
            if callable(start_family):
                start_family(scenario_id)
            prepared_key = (shard_index, scenario_id)
            if prepared_key in prepared:
                backend = prepared.pop(prepared_key)
            else:
                backend = _make_reme_backend(
                    config,
                    scenario_id,
                    server=server,
                    run_counter=reme_run_counter,
                    run_lock=reme_run_lock,
                    run_token=run_token,
                    guard=guard,
                    workdir=workdir,
                )
            poison_kind: str | None = None
            poison_exc: BaseException | None = None
            try:
                prepare = getattr(backend, "prepare", None)
                if callable(prepare):
                    prepare()
                for entry in family["entries"]:
                    job = entry["job"]
                    index = entry["job_index"]
                    query = retrieval_query(job["task"])
                    dispatcher = None
                    if hooks_registry is not None and hooks_registry.entries:
                        dispatcher = HookDispatcher(
                            hooks_registry,
                            probe_id=str(job["probe_id"]),
                            task_id=str(job["task"].get("id") or job["probe_id"]),
                            arm=arm,
                            scenario_id=scenario_id,
                        )
                    if poison_exc is not None:
                        if poison_kind == "overflow":
                            assert isinstance(poison_exc, ContextOverflow)
                            trace = _empty_overflow_trace(job, arm, poison_exc)
                        else:
                            assert isinstance(poison_exc, MemoryBackendError)
                            trace = _memory_error_trace(job, arm, poison_exc)
                        out[index] = (_attach_hook_events(trace, dispatcher), [], None)
                        continue
                    before = backend.stats()
                    try:
                        backend.ingest_rounds(entry["segments"])
                    except MemoryBackendError as exc:
                        out[index] = (
                            _attach_hook_events(
                                _memory_error_trace(job, arm, exc), dispatcher
                            ),
                            [],
                            stage_row(backend, before, job),
                        )
                        poison_kind = "memory"
                        poison_exc = exc
                        continue
                    except ContextOverflow as exc:
                        out[index] = (
                            _attach_hook_events(
                                _empty_overflow_trace(job, arm, exc), dispatcher
                            ),
                            [],
                            stage_row(backend, before, job),
                        )
                        poison_kind = "overflow"
                        poison_exc = exc
                        continue
                    try:
                        memory = _reme_recall(backend, query, str(job["probe_id"]))
                    except MemoryBackendError as exc:
                        # Owner decision (mem0 semantics): recall is a
                        # read-only fork; only this probe is marked.
                        out[index] = (
                            _attach_hook_events(
                                _memory_error_trace(job, arm, exc), dispatcher
                            ),
                            [],
                            stage_row(backend, before, job),
                        )
                        continue
                    except ContextOverflow as exc:
                        out[index] = (
                            _attach_hook_events(
                                _empty_overflow_trace(job, arm, exc), dispatcher
                            ),
                            [],
                            stage_row(backend, before, job),
                        )
                        continue
                    row = stage_row(backend, before, job)
                    if dispatcher is not None:
                        dispatcher.emit(
                            "memory_recalled",
                            step=None,
                            fields={
                                "backend": str(
                                    memory.diagnostics.get("backend") or arm
                                ),
                                "tokens": memory.tokens,
                                "item_count": memory.item_count,
                                "omitted_count": memory.omitted_count,
                                "diagnostics_digest": digest_json(memory.diagnostics),
                                "memory_text_digest": digest_text(memory.text),
                                "query_digest": digest_text(query),
                            },
                        )
                    provider = thread_provider()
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
                            hooks=dispatcher,
                            judge_client=judge_client,
                            forbidden_by_field=job.get("forbidden"),
                            judge_config=judge_config_from_config(config)
                            if judge_client is not None
                            else None,
                            live_capture=None,
                        )
                    except ProviderError as exc:
                        out[index] = (
                            _attach_hook_events(
                                _provider_error_trace(job, arm, exc), dispatcher
                            ),
                            list(provider.records[calls_start:]),
                            row,
                        )
                        continue
                    out[index] = (result["trace"], list(result["calls"]), row)
            finally:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
        return out

    results: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
    try:
        for shard_index, fam_list in enumerate(assignment):
            token = f"{arm_token}-s{shard_index}"
            workdir = reme_work_root(config, arm, shard_index)
            server = _make_reme_server(
                config,
                run_token=token,
                shard_index=shard_index,
                workdir=workdir,
            )
            shard_servers.append(server)
            shard_tokens.append(token)
            shard_workdirs.append(workdir)
            server.start()
            if fam_list:
                start_family = getattr(server, "start_family", None)
                if callable(start_family):
                    start_family(str(fam_list[0]["scenario_id"]))
        resolved_image_digest = str(
            getattr(config.get("_reme_config"), "image_digest", "") or ""
        )
        shard_infos = [
            {
                "index": shard_index,
                "image_digest": str(
                    getattr(server, "image_digest", "") or resolved_image_digest
                ),
                "workdir": f"shard-{shard_index}",
                "families": [str(family["scenario_id"]) for family in fam_list],
                "rounds_planned": sum(
                    int(family["rounds_planned"]) for family in fam_list
                ),
                "container_starts_ms": list(
                    getattr(server, "container_starts_ms", []) or []
                ),
            }
            for shard_index, (server, fam_list) in enumerate(
                zip(shard_servers, assignment)
            )
        ]
        _update_reme_manifest_shards(config, shard_infos)
        _update_reme_manifest_families(
            config, families, expected_captures=expected_captures
        )
        # Fail-fast prepare of each shard's first family backend
        # (pin checks + hook SessionStart) before the pool starts.
        for shard_index, fam_list in enumerate(assignment):
            if not fam_list:
                continue
            first_family = fam_list[0]
            backend = _make_reme_backend(
                config,
                str(first_family["scenario_id"]),
                server=shard_servers[shard_index],
                run_counter=reme_run_counter,
                run_lock=reme_run_lock,
                run_token=shard_tokens[shard_index],
                guard=guard,
                workdir=shard_workdirs[shard_index],
            )
            prepare = getattr(backend, "prepare", None)
            if callable(prepare):
                prepare()
            prepared[(shard_index, str(first_family["scenario_id"]))] = backend
        pool_workers = max(1, min(workers, shards_eff or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = []
            max_depth = max((len(fam_list) for fam_list in assignment), default=0)
            for depth in range(max_depth):
                for shard_index, fam_list in enumerate(assignment):
                    if depth < len(fam_list):
                        futures.append(
                            pool.submit(process_family, shard_index, fam_list[depth])
                        )
            for future in as_completed(futures):
                results.update(future.result())
    finally:
        for backend in prepared.values():
            try:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        prepared.clear()
        for server in shard_servers:
            try:
                server.close()
            except Exception:
                pass
        for provider in created_providers:
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
    return _assemble_and_write_arm_bundle(
        config, arm, jobs, hashes, derived, guard, generation_gate, results
    )


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    jobs, hashes, derived = build_jobs(config)
    config = dict(config)
    if config.get("max_calls") is None:
        derived_calls = len(jobs) * int(config["max_actions"])
        # With the generation gate on, extraction generations draw on the
        # same guard. The continuous family plan submits each segment
        # once, so the reserve is the offline expected add count of the
        # plan times the proven generations-per-add bound (K=1, see
        # _MEM0_CALLS_PER_ADD_RESERVE) — not the template's per-run cap.
        # Only mem0 arms add this.
        if (
            _generation_concurrency_of(config) is not None
            and "mem0_oss" in config["arms"]
            and config.get("_mem0_config") is not None
        ):
            mem0_families = _scenario_families(jobs, part2_full_round=False)
            derived_calls += (
                _mem0_expected_adds(config, mem0_families) * _MEM0_CALLS_PER_ADD_RESERVE
            )
        # LedgerMind rounds reserve one guard call each at ingest.
        # Ledgermind always runs the family path: each family's
        # segments are submitted once and probes reserve nothing (the
        # hook fork seals nothing into the family space), so there is
        # no per-family live-Stop reserve. With an explicit max_calls
        # in the scenario, guard exhaustion surfaces as per-probe
        # memory_error traces instead of a crash.
        if (
            "ledgermind" in config["arms"]
            and config.get("_ledgermind_config") is not None
        ):
            family_rows = _ledgermind_families(jobs)
            derived_calls += sum(int(row["rounds_planned"]) for row in family_rows)
        # ReMe captures reserve one guard call per planned segment.
        if "reme" in config["arms"] and config.get("_reme_config") is not None:
            reme_family_rows = _reme_families(jobs)
            derived_calls += sum(int(row["rounds_planned"]) for row in reme_family_rows)
        # Semantic judge: at most one per-probe batch call per job.
        if config.get("judge_enabled"):
            derived_calls += len(jobs)
        config["max_calls"] = derived_calls
    validate_config(config)
    ensure_api_key(config)
    Path(config["out_dir"]).mkdir(parents=True, exist_ok=True)
    results = []
    for arm in config["arms"]:
        guard = BudgetGuard(
            max_calls=config["max_calls"], budget_cap_usd=config["budget_cap_usd"]
        )
        gate = make_generation_gate(config, guard)
        results.append(
            run_arm(config, arm, jobs, hashes, derived, guard, generation_gate=gate)
        )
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
