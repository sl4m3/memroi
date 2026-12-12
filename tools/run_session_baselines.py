"""CLI for offline-first action-task session baselines.

Usage: python tools/run_session_baselines.py --config configs/scenarios/mini.json

The default mode is offline: no network client is constructed and no paid call
can be made. Live mode requires every explicit gate described in the config.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import re
import json
import re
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
    reasoning_style,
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
    attach_source_timestamps,
    retrieval_query,
    run_action_probe,
    verify_action_bundle,
    write_bundle,
)
from harness.config_env import ConfigEnvError, expand_config_env  # noqa: E402
from harness.hooks import HookDispatcher, load_hook_registry  # noqa: E402

# The adapter module is import-light (mem0ai itself is imported lazily only
# inside its production factory), so offline runs without the mem0 extra
# still load this runner fine.
from harness.mem0_oss_backend import (  # noqa: E402
    MEM0_PLUGIN_CHECKPOINT_EXCHANGES,
    MEM0_PLUGIN_CHECKPOINT_MESSAGES,
    MEM0_PLUGIN_CHECKPOINT_SOURCE_CHARS,
    MEM0_PLUGIN_MAX_EXTRACTION_INPUT_TOKENS,
    MEM0_PLUGIN_PROFILE_DEVIATION,
    MEM0_RENDER_DEVIATION,
    Mem0OssBackend,
    MemoryBackendError,
    mem0ai_installed_version,
    segment_messages,
    split_rounds,
    validate_mem0_config,
)
from harness.ledgermind_backend import (  # noqa: E402
    LEDGERMIND_CONTEXT_LIMIT,
    LEDGERMIND_INGEST_FORMAT,
    LEDGERMIND_RENDER_DEVIATION,
    LEDGERMIND_SETTINGS_DEVIATIONS,
    LedgerMindBackend,
    validate_ledgermind_config,
)
from harness.ledgermind_server import LedgerMindLocalServer  # noqa: E402
from harness.metering_proxy import GatewayProxy, MeteringProxy  # noqa: E402
from harness.reme_backend import (  # noqa: E402
    REME_DREAM_DEVIATION,
    REME_INGEST_FORMAT,
    REME_RENDER_DEVIATION,
    RemeBackend,
    build_codex_transcript,
    resolve_secret,
    validate_reme_config,
)
from harness.hindsight_backend import (  # noqa: E402
    HINDSIGHT_INGEST_FORMAT,
    HINDSIGHT_RENDER_DEVIATION,
    HindsightBackend,
    validate_hindsight_config,
)
from harness.hindsight_server import HindsightServer  # noqa: E402
from harness.cognee_backend import (  # noqa: E402
    COGNEE_INGEST_FORMAT,
    COGNEE_RENDER_DEVIATION,
    CogneeBackend,
    validate_cognee_config,
)
from harness.cognee_server import CogneeServer  # noqa: E402
from harness.claude_mem_backend import (  # noqa: E402
    CLAUDE_MEM_INGEST_FORMAT,
    CLAUDE_MEM_RENDER_DEVIATION,
    CLAUDE_MEM_VERSION,
    ClaudeMemBackend,
    prefetch_chroma,
    resolve_claude_mem_secret,
    validate_claude_mem_config,
)

# Import-light: the memobase SDK is imported lazily inside the
# production client only.
from harness.memobase_backend import (  # noqa: E402
    MEMOBASE_CONTEXT_DEFAULTS,
    MEMOBASE_CONTEXT_MAX_TOKEN_SIZE,
    MEMOBASE_RENDER_DEVIATION,
    MEMOBASE_SERVER_VERSION,
    MemobaseBackend,
    SdkMemobaseClient,
    chat_blob_messages as memobase_chat_blob_messages,
    expected_inserts as memobase_expected_inserts,
    memobase_sdk_installed_version,
    validate_memobase_config,
)
from harness.memobase_server import MemobaseServer  # noqa: E402
from harness.honcho_backend import (  # noqa: E402
    HONCHO_DEVIATIONS,
    HONCHO_INGEST_FORMAT,
    HONCHO_RENDER_DEVIATION,
    HonchoBackend,
    validate_honcho_config,
)
from harness.honcho_server import HonchoServer  # noqa: E402
from harness.letta_backend import (  # noqa: E402
    LETTA_DREAM_DEVIATION,
    LETTA_PROBE_READ_PATH,
    LettaBackend,
    validate_letta_config,
)
from harness.letta_server import LettaServer  # noqa: E402

# Import-light: langmem/langgraph/langchain-openai are imported lazily
# only inside the adapter's production engine factory.
from harness.langmem_backend import (  # noqa: E402
    LANGMEM_CALLS_PER_INVOKE_RESERVE,
    LANGMEM_MANAGER_DEFAULTS,
    LANGMEM_RENDER_DEVIATION,
    LANGMEM_SEARCH_LIMIT,
    LangMemBackend,
    dependency_versions as langmem_dependency_versions,
    expected_manager_calls as langmem_expected_manager_calls,
    langmem_installed_version,
    resolve_secret as resolve_langmem_secret,
    validate_langmem_config,
)
from harness.graphiti_backend import (  # noqa: E402
    GRAPHITI_CORE_VERSION,
    GRAPHITI_INGEST_FORMAT,
    GRAPHITI_MCP_VERSION,
    GRAPHITI_RENDER_DEVIATION,
    GraphitiBackend,
    make_live_client_factory,
    resolve_graphiti_secrets,
    validate_graphiti_config,
)
from harness.supermemory_server import SupermemoryLocalServer  # noqa: E402
from harness.supermemory_backend import (  # noqa: E402
    SUPERMEMORY_INGEST_FORMAT,
    SUPERMEMORY_RENDER_DEVIATION,
    SupermemoryBackend,
    supermemory_container_tag,
    validate_supermemory_config,
)
from harness.codex_transcript import render_codex_rollout  # noqa: E402
from harness.reme_server import RemeShardServer  # noqa: E402
from harness.session_action_providers import (  # noqa: E402
    BudgetGuard,
    GenerationGate,
    ProviderError,
    ProviderQuotaLimiter,
    create_chat_provider,
    make_generation_gate,
    make_provider_quota_limiter,
)
from harness.session_action_judge import (  # noqa: E402
    judge_config_from_config,
    judge_uses_agent_model,
    make_live_semantic_judge,
)

VALID_ARMS = (
    "no_memory",
    "raw_history",
    "sqlite_fts5",
    "mem0_oss",
    "ledgermind",
    "reme",
    "hindsight",
    "cognee",
    "claude_mem",
    "memobase",
    "honcho",
    "letta",
    "supermemory",
    "graphiti",
    "langmem",
)
LEGACY_ARMS = ("no_memory", "raw_history", "sqlite_fts5")


def canonicalize_token_file_key(config: dict[str, Any]) -> dict[str, Any]:
    """Fold the legacy ``openrouter_token_file`` key into ``provider_token_file``."""

    if "openrouter_token_file" in config:
        legacy_value = config.pop("openrouter_token_file")
        config.setdefault("provider_token_file", legacy_value)
    return config


# Memory arms get no benchmark injection cap: each memory injects what it
# delivers under its own developer limits, and a memory without one has
# none (owner rule, 2026-12-11). ``memory_injection_budget_tokens`` is the
# sqlite_fts5 baseline's cap only; raw_history injects the whole history
# (bounded by ``context_budget_tokens``) and no_memory injects nothing.
MEMORY_ARM_INJECTION_BUDGET: int | None = None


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
    "prompt_cache_run_id": None,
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
    "judge_allow_same_model": False,
    "repeats": 1,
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
    # None = derive effective shards from workers (see *_shards_of);
    # an explicit value in a config is accepted as an override.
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
    "hindsight_file": None,
    "hindsight_file_sha256": "",
    "hindsight_config_digest": "",
    "hindsight_plugin_sha256": "",
    "hindsight_image_digest": "",
    "hindsight_database_digest": "",
    "hindsight": {},
    "_hindsight_config": None,
    "cognee_file": None,
    "cognee_file_sha256": "",
    "cognee_config_digest": "",
    "cognee_plugin_sha256": "",
    "cognee_image_digest": "",
    "cognee": {},
    "_cognee_config": None,
    "claude_mem_file": None,
    "claude_mem_file_sha256": "",
    "claude_mem_config_digest": "",
    "claude_mem": {},
    "_claude_mem_config": None,
    "memobase_file": None,
    "memobase_file_sha256": "",
    "memobase_config_digest": "",
    "memobase_version": "",
    "memobase": {},
    "_memobase_config": None,
    "honcho_file": None,
    "honcho_file_sha256": "",
    "honcho_config_digest": "",
    "honcho_plugin_sha256": "",
    "honcho_image_digest": "",
    "honcho": {},
    "_honcho_config": None,
    "letta_file": None,
    "letta_file_sha256": "",
    "letta_config_digest": "",
    "letta_image_digest": "",
    "letta": {},
    "_letta_config": None,
    "langmem_file": None,
    "langmem_file_sha256": "",
    "langmem_config_digest": "",
    "langmem_version": "",
    "langmem": {},
    "_langmem_config": None,
    "supermemory_file": None,
    "supermemory_file_sha256": "",
    "supermemory_config_digest": "",
    "supermemory_plugin_sha256": "",
    "supermemory": {},
    "_supermemory_config": None,
    "graphiti_file": None,
    "graphiti_file_sha256": "",
    "graphiti_config_digest": "",
    "graphiti": {},
    "_graphiti_config": None,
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


def _load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a scenario or provider file, expanding ``${VAR}`` placeholders."""

    try:
        return expand_config_env(load_json(path))
    except ConfigEnvError as exc:
        raise SessionActionError(f"{path}: {exc}") from exc


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a run config, merging its optional ``provider_file`` underneath.

    Scenario keys win over provider keys. The provider file holds model
    and connection constants (model, base URL, rates, reasoning, token
    file, quota); the scenario config holds data, arms, mode, and budgets.
    """

    overlay = _load_config_file(path)
    config = dict(DEFAULTS)
    provider_ref = overlay.get("provider_file")
    if provider_ref is not None:
        if not isinstance(provider_ref, str) or not provider_ref.strip():
            raise SessionActionError("provider_file must be a non-empty string")
        provider_path = _resolve_provider_file(provider_ref, path)
        config.update(_load_config_file(provider_path))
        config["provider_file_sha256"] = digest_file(provider_path)
    config.update(overlay)
    canonicalize_token_file_key(config)
    # Legacy scenario knob, retired: generation_concurrency is ignored
    # wherever it still appears (never validated, never wired into a
    # limit). Workers are the sole parallelism knob now.
    config.pop("generation_concurrency", None)
    # Live runs must declare non-null workers/budget_cap_usd in the scenario file itself (missing or null is rejected) — no silent DEFAULTS for cost/throughput choices.
    if str(config.get("mode")) == "live":
        for key in ("workers", "budget_cap_usd"):
            if overlay.get(key) is None:
                raise SessionActionError(
                    f"live config must explicitly set {key} in the scenario file"
                )
        # No *_shards declaration gate: effective shard counts derive
        # from workers (see _ledgermind_shards_of/_reme_shards_of).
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
            "plugin_profile": resolved_mem0.plugin_profile,
            "plugin_profile_deviation": (
                MEM0_PLUGIN_PROFILE_DEVIATION
                if resolved_mem0.plugin_profile == "codex_plugin"
                else None
            ),
            "ingest": (
                {
                    "checkpoint_exchanges": MEM0_PLUGIN_CHECKPOINT_EXCHANGES,
                    "checkpoint_messages": MEM0_PLUGIN_CHECKPOINT_MESSAGES,
                    "checkpoint_source_chars": (MEM0_PLUGIN_CHECKPOINT_SOURCE_CHARS),
                    "max_extraction_input_tokens_estimated": (
                        MEM0_PLUGIN_MAX_EXTRACTION_INPUT_TOKENS
                    ),
                    "rounds_per_add": None,
                    "max_messages_per_add": None,
                    "max_rendered_benchmark_tokens_per_add": None,
                    "legacy_fields_note": (
                        "rounds_per_add/max_messages_per_add/"
                        "max_rendered_benchmark_tokens_per_add are "
                        "ignored under the codex_plugin profile; the "
                        "plugin checkpoint cadence above governs adds"
                    ),
                }
                if resolved_mem0.plugin_profile == "codex_plugin"
                else {
                    "rounds_per_add": resolved_mem0.rounds_per_add,
                    "max_messages_per_add": resolved_mem0.max_messages_per_add,
                    "max_rendered_benchmark_tokens_per_add": (
                        resolved_mem0.max_rendered_benchmark_tokens_per_add
                    ),
                }
            ),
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
            # Memory-side LLM calls of every arm use the one
            # provider.json ``memory_reasoning_effort``.
            run_reasoning_effort=(
                str(config.get("memory_reasoning_effort"))
                if config.get("memory_reasoning_effort") is not None
                else None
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
            "settings_deviations": list(LEDGERMIND_SETTINGS_DEVIATIONS),
            "ingest_format": LEDGERMIND_INGEST_FORMAT,
            "hook_binary_sha256": hook_sha,
            "core_binary_sha256": "",
            "core_source": "",
            "profile": resolved_ledgermind.generation_profile,
            "context_limit": LEDGERMIND_CONTEXT_LIMIT,
            # Public release the binaries come from (configs/ledgermind.json
            # "release"; unpacked by tools/fetch_ledgermind_release.py).
            "release": resolved_ledgermind.redacted_dict().get("release"),
            "product_defaults": (
                "context_limit=5 memories per prompt, reranker soft_budget=4096 "
                "with selection_policy=adaptive_k and the jev resolution "
                "decision are the shipped defaults (model-defaults.json, "
                "integrations lifecycle config), used as shipped"
            ),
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
                "GenerationGate; rounds counted via BudgetGuard reserve; "
                "money sources disjoint by transport: muse generation "
                "settled telescopically from the ledgermind-core gateway "
                "route ledger (baseline0 pinned before the first shard "
                "start so driver probes are included; arm-end "
                "reconciliation settled == final_snapshot - baseline0), "
                "jev resolution-decision egress pinned in the product "
                "(endpoint typesafe/jev-1.14 via openrouter_decisions) "
                "bypasses the gateway/RPM bucket by design and is booked "
                "from provider-telemetry reported_cost only, final "
                "telemetry drain in backend close(); extraction_cost_usd "
                "= muse settled + jev; embeddings local $0 with "
                "usage_unknown tokens not invented; status "
                "metered_gateway_jev_telemetry only when the telescope "
                "reconciles, else rounds_counted_tokens_unmetered; "
                "Core-side generation_concurrency throttles extraction "
                "(RPM risk noted in metrics)"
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
                "searchLimit=5 and autoMemoryInterval=5: the plugin defaults (reme_config.DEFAULTS); the stage barrier force-flushes the rest via native SessionStart and waits for queue receipts",
                REME_DREAM_DEVIATION,
                "timezone=UTC in plugin config and service TZ (plugin default Asia/Shanghai)",
                "UserPromptSubmit fired during seeding replay; additionalContext discarded",
                "probe-fork uses recall-only plugin config (autoMemoryEnabled=false, autoRecall=true) and no Stop",
                "host transcript is Codex JSONL: first user text verbatim, intermediate assistant texts as phase=commentary (excluded by the pinned product capture), final assistant text as phase=final_answer; tool calls/results are rendered as native rollout twins (FunctionCall/FunctionCallOutput + function_call/function_call_output) but ignored by the pinned ReMe capture product-side; system messages are never rendered",
                "final text rule: the host declares the last assistant text final (phase=final_answer, verbatim, regardless of tool calls in that message or tool results after it in the segment — no fabricated text); a mid-turn checkpoint interrupts the turn manually (Stop with the last assistant message as-is, verbatim) and the session continues, and part2 re-seals the full boundary turn verbatim; intermediate assistant texts render as phase=commentary and are excluded by the product",
                "extraction runs inside the ReMe service beyond memroi GenerationGate; counted via metering proxy, BudgetGuard.reserve per capture + record_cost settle",
                "embedding: hybrid 2048d Nemotron via metering proxy (phase-0 G1 verified: proxy base_url accepted, vector+keyword scores in recall)",
                "one fresh /data workspace per family via container recreation; service calls from harness are observational only (health_check/status/app_config)",
                "barrier settle_s is sustained queue-empty + health-chunk-stable + proxy-quiet (phase-0 G2: index watcher debounce/poll ~5s each; job_status does not list auto_memory executions)",
                "embedding token counts are estimated from request inputs when the upstream returns no usage object (Nemotron endpoint returns none; USD stays 0)",
                "async Stop delivery is detached exactly as the host's async hook (submission does not wait for processing; tracked processes reaped at the stage barrier, whose SessionStart flush also covers deliveries that skipped on the script writer lock)",
                "as_llm stream=false + temperature=0.0 (service default stream=true): transport/accounting knobs so the metering proxy can count usage deterministically (phase-0 G3); parameters.max_tokens is the shipped 65536 and the per-shard proxy upstream timeout is 900 s so a full-length reply is never cut by the harness; a finish_reason=length cut below the shipped cap fails the barrier; same paid model/endpoint and tool-calling loop, no feature removed",
                "no reranker stage: the v0.4.2.3 tag schema has no rerank component or search rerank parameters (reme/config/default.yaml search_step: vector_weight/candidate_multiplier/expand_links/max_links_per_direction only); hybrid vector+BM25 RRF is the product's full retrieval",
            ],
        }
    # The Hindsight template is measured run configuration, read only
    # from the scenario overlay (same pattern as reme_file). Secret
    # values are never stored here — only env names/token-file refs;
    # the metering proxy resolves them in memory at server start.
    config["hindsight_file"] = overlay.get("hindsight_file")
    config["hindsight_file_sha256"] = ""
    config["hindsight_config_digest"] = ""
    config["hindsight_plugin_sha256"] = ""
    config["hindsight_image_digest"] = ""
    config["hindsight_database_digest"] = ""
    config["hindsight"] = {}
    config.pop("_hindsight_config", None)
    if config["hindsight_file"] is not None:
        hindsight_ref = config["hindsight_file"]
        if not isinstance(hindsight_ref, str) or not hindsight_ref.strip():
            raise SessionActionError("hindsight_file must be a non-empty string")
        hindsight_path = _resolve_sidecar_file(hindsight_ref, path, "hindsight_file")
        resolved_hindsight = validate_hindsight_config(
            load_json(hindsight_path),
            run_base_url=str(config.get("base_url") or "") or None,
            run_model=str(config.get("model") or "") or None,
        )
        config["hindsight_file"] = hindsight_ref
        config["_hindsight_config"] = resolved_hindsight
        config["hindsight_file_sha256"] = digest_file(hindsight_path)
        config["hindsight_config_digest"] = digest_json(
            resolved_hindsight.redacted_dict()
        )
        config["hindsight_image_digest"] = resolved_hindsight.image_digest
        config["hindsight_database_digest"] = resolved_hindsight.database_digest
        plugin_pins = {
            "package": resolved_hindsight.plugin_package,
            "version": resolved_hindsight.plugin_version,
            "tarball_sha256": resolved_hindsight.tarball_sha256,
            "plugin_json_sha256": resolved_hindsight.plugin_json_sha256,
            "hooks_json_sha256": resolved_hindsight.hooks_json_sha256,
            "entrypoint_sha256": dict(resolved_hindsight.entrypoint_sha256),
            "node": resolved_hindsight.node,
        }
        config["hindsight_plugin_sha256"] = digest_json(plugin_pins)
        config["hindsight"] = {
            "render_deviation": HINDSIGHT_RENDER_DEVIATION,
            "ingest_format": HINDSIGHT_INGEST_FORMAT,
            "image": resolved_hindsight.image_ref,
            "database": resolved_hindsight.database_ref,
            "vector_extension": resolved_hindsight.vector_extension,
            "plugin": {
                "package": resolved_hindsight.plugin_package,
                "version": resolved_hindsight.plugin_version,
                "tarball_sha256": resolved_hindsight.tarball_sha256,
                "plugin_json_sha256": resolved_hindsight.plugin_json_sha256,
                "hooks_json_sha256": resolved_hindsight.hooks_json_sha256,
                "entrypoint_sha256": dict(resolved_hindsight.entrypoint_sha256),
                "entrypoints": dict(resolved_hindsight.entrypoints),
                "node": resolved_hindsight.node,
                "root": resolved_hindsight.plugin_root,
            },
            "probe_read_path": "plugin_hook_fork_recall_only",
            "part2_format": "full_round",
            "part2_asymmetry": (
                "hindsight part2 = full boundary round; the plugin's "
                "append-only session write-back then stores the "
                "opening user turn twice in the retained document "
                "(measured in phase 0) vs mem0 clean split; source "
                "messages identical"
            ),
            "topology": "one_server",
            "metering": {
                "status": "metered_proxy",
                "llm_model": resolved_hindsight.llm_model,
                "embedding_model": resolved_hindsight.embedding_model,
                "embedding_dimensions": resolved_hindsight.embedding_dimensions,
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
                "native Codex transcript ingest: user texts, intermediate commentary, tool calls, tool results and the final assistant text are written to the rollout file as a real Codex session; what is retained is decided by the pinned plugin's own transcript reader (see render_deviation)",
                "seed UserPromptSubmit fires with autoInject=none (the plugin default reflect would spend an LLM call per round on an injection the replay discards)",
                "probe-fork uses autoInject=reflect (the pinned plugin 0.9.1 product default: server-side synthesis over the bank, exactly as on the owner's machine with the plugin installed; retry4's recall probe was a non-default ablation, superseded); recallOptions are left at the plugin defaults (no harness override of types/budget/max_tokens); the reflect answer is injected whole as the plugin delivers it (no benchmark injection cap); when reflect fails the plugin's recall fallback items are injected whole, bounded only by the plugin's own recall max_tokens=2000, with no harness top_k cap; fork-only latency accommodation: product default reflectTimeoutMs=15s is sized for a fast cloud, but the muse upstream here takes 2-10s per call times agent iterations, so synthesis over full banks timed out into the observations fallback in retry5 (superseded) — the fork sets reflectTimeoutMs=240000 (240s) and the harness raises only the fork UserPromptSubmit hook timeout to 300s; reflect mode unchanged, seeding timeouts unchanged",
                "probe-fork never spawns Stop: writeTools=true (pinned-plugin product default), manageBankConfig=false; seed manageBankConfig=true configures the bank at SessionStart and seed writeTools=true too; seeding keeps autoInject=none (replay without a live agent) with autoSeed/git/survey off (no pre-existing git history/past sessions in the fork to import, past-session import would double-retain the transcript rounds, a survey spawn would bypass the gateway and make money unaccountable — on the owner's real machine seeding works for real, in the benchmark the bank starts empty for every arm alike)",
                "pageTriggerType=manual: no cron page refreshes mutate the bank during a run",
                "background seeding disabled verbatim in every synthesized plugin config (autoSeed=false, gitIngest=none, codebaseSurvey=false, surveyRefreshCommits=0) and --import-conversations is never used: the bank learns only from the scenario transcripts (negative marker tests + positive git control in phase 0)",
                "autoUpdate=false and the pinned plugin runtime copy is used offline; no live npx install in the run",
                "server mode self-hosted against the pinned local slim image only; cloud and daemon plugin modes are never used and no MCP server is registered in the harness (hook entrypoints only, no MCP tool calls)",
                "reranker=cohere-compatible API pointed at the operator's running reranker (Qwen/Qwen3-Reranker-0.6B on 127.0.0.1:8768) through the /hindsight/ metering route's rerank leg: Hindsight ships a reranker on by default (product default provider=local loads its own model); the container cannot reach host loopback, so the proxy forwards /rerank to the host service and counts rerank_calls; the reranker itself is the product's own stage, only the model host differs",
                "memory reasoning effort: the /hindsight/ route sets the run's single memory_reasoning_effort (configs/provider.json) on every LLM call in the provider's own request style; the original value is kept per-row in the ledger as reasoning_effort_original",
                "embeddings go through the metering route to the local 127.0.0.1:8766 Nemotron (2048d); the proxy normalizes embedding encoding_format base64->float on that leg only (measured phase-0 G4 incompatibility, flagged per-row in the ledger as encoding_format_rewritten)",
                'gateway on the hindsight route only normalizes tool_choice (required/none/named function choice -> auto) on the LLM leg: the Meta upstream supports only "auto" for tool_choice and answers 400 otherwise (measured: the pinned server\'s reflect agent sends tools with tool_choice="required"; the server retried the 400s and the plugin\'s reflect timeout degraded the probe to the recall fallback); the rewrite is flagged per-row in the ledger as tool_choice_rewritten/tool_choice_original (original value as a string or compact JSON) and every other route forwards bodies byte-for-byte; this extends the same route-scoped proxy normalization as encoding_format above',
                "database is external pinned PostgreSQL with pgvectorscale/DiskANN (plain pgvector HNSW caps at 2000 dims < 2048 — measured phase-0 G5)",
                "barrier = plugin cursor receipts (per-id status) + retain/batch_retain/consolidation completed (per-bank pending listing, non-terminal client filter) + health + per-bank signature stable for settle_s — no global proxy-quiet condition, because the shared route stays busy with sibling families legitimately — with at most one idempotent Stop flush per incomplete signature and only when cursor receipts are missing/incomplete; never canary-search",
                "one server for the run with one bank per family (memroi-hs-{run_token}-{scenario_id}); extraction/consolidation run inside the Hindsight server beyond memroi GenerationGate, counted via the /hindsight/ metering route (BudgetGuard.reserve per capture + record_cost settle)",
                "startup LLM connection-check skipped (HINDSIGHT_API_SKIP_LLM_VERIFICATION=true): the product's metered verification call outside any family stage would break ledger==extraction reconciliation (measured in phase-5 smoke); server preflight (health/version/embedding probe) still gates the run",
                "timezone=UTC in plugin configs and server TZ",
            ],
        }
    # The Cognee template is measured run configuration, read only
    # from the scenario overlay (same pattern as hindsight_file).
    # Secret values are never stored here — only env names/token-file
    # refs; the metering proxy resolves them in memory at server
    # start, and the per-run server auth password is generated by the
    # server module (never persisted in config/manifest).
    config["cognee_file"] = overlay.get("cognee_file")
    config["cognee_file_sha256"] = ""
    config["cognee_config_digest"] = ""
    config["cognee_plugin_sha256"] = ""
    config["cognee_image_digest"] = ""
    config["cognee"] = {}
    config.pop("_cognee_config", None)
    if config["cognee_file"] is not None:
        cognee_ref = config["cognee_file"]
        if not isinstance(cognee_ref, str) or not cognee_ref.strip():
            raise SessionActionError("cognee_file must be a non-empty string")
        cognee_path = _resolve_sidecar_file(cognee_ref, path, "cognee_file")
        resolved_cognee = validate_cognee_config(
            load_json(cognee_path),
            run_base_url=str(config.get("base_url") or "") or None,
            run_model=str(config.get("model") or "") or None,
        )
        config["cognee_file"] = cognee_ref
        config["_cognee_config"] = resolved_cognee
        config["cognee_file_sha256"] = digest_file(cognee_path)
        config["cognee_config_digest"] = digest_json(resolved_cognee.redacted_dict())
        config["cognee_image_digest"] = resolved_cognee.image_digest
        cognee_plugin_pins = {
            "package": resolved_cognee.plugin_package,
            "version": resolved_cognee.plugin_version,
            "commit": resolved_cognee.plugin_commit,
            "tarball_sha256": resolved_cognee.tarball_sha256,
            "plugin_json_sha256": resolved_cognee.plugin_json_sha256,
            "hooks_json_sha256": resolved_cognee.hooks_json_sha256,
            "entrypoint_sha256": dict(resolved_cognee.entrypoint_sha256),
            "runtime": resolved_cognee.runtime,
        }
        config["cognee_plugin_sha256"] = digest_json(cognee_plugin_pins)
        config["cognee"] = {
            "render_deviation": COGNEE_RENDER_DEVIATION,
            "ingest_format": COGNEE_INGEST_FORMAT,
            "image": resolved_cognee.image_ref,
            "plugin": {
                "package": resolved_cognee.plugin_package,
                "version": resolved_cognee.plugin_version,
                "commit": resolved_cognee.plugin_commit,
                "tarball_sha256": resolved_cognee.tarball_sha256,
                "plugin_json_sha256": resolved_cognee.plugin_json_sha256,
                "hooks_json_sha256": resolved_cognee.hooks_json_sha256,
                "entrypoint_sha256": dict(resolved_cognee.entrypoint_sha256),
                "entrypoints": dict(resolved_cognee.entrypoints),
                "runtime": resolved_cognee.runtime,
                "root": resolved_cognee.plugin_root,
            },
            "probe_read_path": "plugin_hook_fork_recall_only",
            "part2_format": "full_round",
            "part2_asymmetry": (
                "cognee part2 = full boundary round; the plugin stores "
                "the paired QA entry per Stop and a trace entry per "
                "completed tool pair via PostToolUse, so the opening "
                "user turn and its completed tool traces are stored "
                "twice in the session (part1 fragment pair + "
                "full-round pair; server improve watermark dedups "
                "persist by content hash) vs mem0 clean split; "
                "source messages identical"
            ),
            "topology": "one_server",
            "metering": {
                "status": "metered_proxy",
                "llm_model": resolved_cognee.llm_model,
                "embedding_model": resolved_cognee.embedding_model,
                "embedding_dimensions": resolved_cognee.embedding_dimensions,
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
                "native Codex hook ingest (the former dialogue-only benchmark contract is lifted for this arm by owner decision): per round the harness fires UserPromptSubmit lookup+store, then a detached PostToolUse for every completed tool call/result pair in source order (plugin capture policy, sanitize and caps apply inside the plugin as in real Codex life), then a detached Stop with the final assistant text; intermediate commentary and system/developer texts are not fed because no native hook carries them (Stop sees only last_assistant_message, PostToolUse only completed tool pairs), and orphan tool results / calls without a result in the segment are not emitted (counted as dropped)",
                "case C delayed cognify: per-round Stop writes the session cache only; the permanent graph learns each stage through the plugin manual session sync (sync-session-to-graph improve submit) issued by the stage barrier; the server improve is watermark-incremental per session",
                "seed UserPromptSubmit lookup fires and its injection is discarded (the pinned plugin has no off switch for the lookup hook; the spend is embedding-only)",
                "probe-fork is recall-only: SessionStart + UserPromptSubmit lookup with COGNEE_PLUGIN_RECALL_MODE=pinned, no prompt store and no Stop ever spawned; the fork uses its own host session id so it cannot read the seed session cache",
                "recall shaping: the plugin lookup returns only_context HYBRID_COMPLETION text; the harness strips the status/header/credit preamble, splits [dataset <name>]-marked passages into items and injects every item whole, with no harness item cap and no benchmark injection cap (the plugin's own top_k=5 on the server search and its recall trim are the only limits; the Relevant entities / Related facts blocks ride on the last passage item and are always kept)",
                "plugin top_k is hardcoded to 5 in the pinned lookup hook (measured phase 0): the arm uses that product value (recall.top_k in configs/cognee.json records it), the harness adds no item cap of its own",
                "plugin recall trim stays at product defaults as in real Codex life (passage 2000 chars / context 12000 chars / top_k 5): the harness sets no COGNEE_RECALL_PASSAGE_CHARS / COGNEE_RECALL_CONTEXT_CHARS overrides and does not reconfigure the plugin trim",
                "plugin-native capture caps counted per segment (prompt_truncated >4000 chars, assistant_truncated >8000 bytes; corpus-wide measured in phase 0: 1 user segment over the prompt cap, 0 assistant over the byte cap); tool params are capped per-field at 4000 bytes and tool returns at 8000 bytes natively inside the plugin (tool_fed counts fed PostToolUse events; tool_stored/tool_buffered/tool_dropped_by_policy are harvested from the plugin hook.log)",
                "embeddings via the /cognee/ metering route to the local 127.0.0.1:8766 Nemotron (openai_compatible, 2048d); the pinned engine sends encoding_format=float itself, so no proxy-side normalization on this route (phase-0 G2 ledger proof)",
                "server auth ON locally (ENABLE_BACKEND_ACCESS_CONTROL=true with a per-run generated default-user password): phase-0 G3 measured that dataset isolation does not hold with access control off on the pinned server; loopback only, password never persisted outside the server env file",
                "reranker mode none_on_pin: the pinned server has no reranker provider (no local reranker model is loaded; the vLLM reranker on 8768 is untouched)",
                "HF_HUB_OFFLINE=1 in the server env: the pinned tokenizer resolver otherwise attempts a huggingface.co lookup for the embedding tokenizer at startup",
                "one server for the run with one dataset per family (memroi-cog-{run_token}-{scenario_id}); DATASET_QUEUE_MAX_CONCURRENT bounds concurrent dataset pipelines (no WORKER_POOLS knob exists on the pin); extraction/improve run inside the Cognee server beyond memroi GenerationGate, counted via the /cognee/ metering route (BudgetGuard.reserve per capture + record_cost settle)",
                "barrier = this dataset's improve receipt (pipeline-runs operation succeeded after the sync submit) + dataset status COMPLETED stable for settle_s + health + no live writers of this family — no global proxy-quiet condition and no canary search; a re-sync flush only when the receipt is missing (never while processing), at most once per signature — except a transient sync failure (hook_failed / drain_error diag / incomplete_drain) which repeats the sync with backoff (at most once per 60s) until the barrier budget is exhausted, while a successful sync is not retried; fork recall retries the lookup up to 2 times (5s/15s backoff) only on a recall_error diag, never on a legitimate empty recall",
                "pinned runtime copy used offline: the plugin is pinned by git commit + entrypoint sha256 (no semver tag exists for the codex plugin; the marketplace tracks main per-commit) and is never installed or updated at run time; no MCP server is registered in the harness (hook entrypoints only, no MCP tool calls, no direct remember/recall calls)",
                "server mode self-hosted against the pinned local image only (cognee/cognee:1.6.10 by digest); Cognee Cloud is never used",
                "timezone=UTC in hook env and server TZ",
                "metering proxy upstream timeout 6000s = the product's own per-call limit (the pinned server calls litellm.acompletion with no timeout, so litellm's default request_timeout 6000s applies); the proxy is never stricter than Cognee",
                "detached plugin watchers (exit/idle) are terminated at backend close so no post-run improve fires after the server closes",
            ],
        }
    _load_claude_mem_overlay(config, overlay, path)
    # The Honcho template is measured run configuration, read only from
    # the scenario overlay (same pattern as cognee_file). Secret values
    # are never stored here, only env names/token-file refs.
    config["honcho_file"] = overlay.get("honcho_file")
    config["honcho_file_sha256"] = ""
    config["honcho_config_digest"] = ""
    config["honcho_plugin_sha256"] = ""
    config["honcho_image_digest"] = ""
    config["honcho"] = {}
    config.pop("_honcho_config", None)
    if config["honcho_file"] is not None:
        honcho_ref = config["honcho_file"]
        if not isinstance(honcho_ref, str) or not honcho_ref.strip():
            raise SessionActionError("honcho_file must be a non-empty string")
        honcho_path = _resolve_sidecar_file(honcho_ref, path, "honcho_file")
        resolved_honcho = validate_honcho_config(
            load_json(honcho_path),
            run_base_url=str(config.get("base_url") or "") or None,
            run_model=str(config.get("model") or "") or None,
        )
        config["honcho_file"] = honcho_ref
        config["_honcho_config"] = resolved_honcho
        config["honcho_file_sha256"] = digest_file(honcho_path)
        config["honcho_config_digest"] = digest_json(resolved_honcho.redacted_dict())
        config["honcho_image_digest"] = resolved_honcho.image_digest
        config["honcho_plugin_sha256"] = digest_json(resolved_honcho.plugin_pins())
        config["honcho"] = {
            "render_deviation": HONCHO_RENDER_DEVIATION,
            "ingest_format": HONCHO_INGEST_FORMAT,
            "image": resolved_honcho.image_ref,
            "image_commit": resolved_honcho.image_commit,
            "database_image": resolved_honcho.database_image_ref,
            "cache_image": resolved_honcho.cache_image_ref,
            "plugin": {
                **resolved_honcho.plugin_pins(),
                "root": resolved_honcho.plugin_root,
            },
            "probe_read_path": "plugin_hook_fork_recall_only",
            "part2_format": "full_round",
            "part2_asymmetry": HONCHO_PART2_ASYMMETRY,
            "topology": "one_server",
            "dream": {
                "mode": resolved_honcho.dream_mode,
                "document_threshold": resolved_honcho.dream_document_threshold,
                "min_hours_between_dreams": resolved_honcho.dream_min_hours_between_dreams,
            },
            "metering": {
                "status": "metered_proxy",
                "llm_model": resolved_honcho.llm_model,
                "memory_reasoning_effort": config.get("memory_reasoning_effort"),
                "embedding_model": resolved_honcho.embedding_model,
                "embedding_dimensions": resolved_honcho.embedding_dimensions,
                "rates_usd_per_million": {
                    "input": float(config.get("input_rate_usd_per_million") or 0.0),
                    "cached_input": float(
                        config.get("cached_input_rate_usd_per_million") or 0.0
                    ),
                    "output": float(config.get("output_rate_usd_per_million") or 0.0),
                },
                "embedding_cost_usd_per_million": 0.0,
            },
            "deviations": list(HONCHO_DEVIATIONS),
        }

    _load_graphiti_overlay(config, overlay, path)
    # The Supermemory template is measured run configuration, read only
    # from the scenario overlay (same pattern as hindsight_file). Only
    # Supermemory Local is used: the local server prints its own API key
    # at start (held in memory only), and the memory LLM key is referenced
    # by env name/token file and resolved by the server module.
    config["supermemory_file"] = overlay.get("supermemory_file")
    config["supermemory_file_sha256"] = ""
    config["supermemory_config_digest"] = ""
    config["supermemory_plugin_sha256"] = ""
    config["supermemory"] = {}
    config.pop("_supermemory_config", None)
    if config["supermemory_file"] is not None:
        supermemory_ref = config["supermemory_file"]
        if not isinstance(supermemory_ref, str) or not supermemory_ref.strip():
            raise SessionActionError("supermemory_file must be a non-empty string")
        supermemory_path = _resolve_sidecar_file(
            supermemory_ref, path, "supermemory_file"
        )
        resolved_supermemory = validate_supermemory_config(
            load_json(supermemory_path),
            run_model=str(config.get("model") or "") or None,
            run_base_url=str(config.get("base_url") or "") or None,
        )
        config["supermemory_file"] = supermemory_ref
        config["_supermemory_config"] = resolved_supermemory
        config["supermemory_file_sha256"] = digest_file(supermemory_path)
        config["supermemory_config_digest"] = digest_json(
            resolved_supermemory.redacted_dict()
        )
        supermemory_plugin_pins = {
            "package": resolved_supermemory.plugin_package,
            "version": resolved_supermemory.plugin_version,
            "tarball_sha256": resolved_supermemory.tarball_sha256,
            "package_json_sha256": resolved_supermemory.package_json_sha256,
            "entrypoint_sha256": dict(resolved_supermemory.entrypoint_sha256),
            "node": resolved_supermemory.node,
            "server_version": resolved_supermemory.server_version,
            "server_binary_sha256": dict(resolved_supermemory.server_binary_sha256),
        }
        config["supermemory_plugin_sha256"] = digest_json(supermemory_plugin_pins)
        config["supermemory"] = {
            "render_deviation": SUPERMEMORY_RENDER_DEVIATION,
            "ingest_format": SUPERMEMORY_INGEST_FORMAT,
            "server": {
                "binary": resolved_supermemory.server_binary,
                "version": resolved_supermemory.server_version,
                "binary_sha256": dict(resolved_supermemory.server_binary_sha256),
                "host": "127.0.0.1",
                "api_version": resolved_supermemory.api_version,
            },
            "plugin": {
                "package": resolved_supermemory.plugin_package,
                "version": resolved_supermemory.plugin_version,
                "tarball_sha256": resolved_supermemory.tarball_sha256,
                "package_json_sha256": resolved_supermemory.package_json_sha256,
                "entrypoint_sha256": dict(resolved_supermemory.entrypoint_sha256),
                "entrypoints": dict(resolved_supermemory.entrypoints),
                "node": resolved_supermemory.node,
                "root": resolved_supermemory.plugin_root,
            },
            "plugin_config": dict(resolved_supermemory.plugin_config),
            "probe_read_path": "plugin_hook_fork_recall_only",
            "part2_format": "clean_split",
            "topology": "local_server",
            "metering": {
                "status": "metered_proxy",
                "llm_model": resolved_supermemory.llm_model,
                "memory_reasoning_effort": config.get("memory_reasoning_effort"),
                "embedding_model": "server built-in local model (developer default)",
                "rates_usd_per_million": {
                    "input": float(config.get("input_rate_usd_per_million") or 0.0),
                    "cached_input": float(
                        config.get("cached_input_rate_usd_per_million") or 0.0
                    ),
                    "output": float(config.get("output_rate_usd_per_million") or 0.0),
                },
            },
            "deviations": [
                "Supermemory Local only (pinned supermemory-server by version + sha256, one process on 127.0.0.1 for the run, fresh data dir per run); the hosted API is never used",
                "the server's OpenAI-compatible memory LLM slot (OPENAI_BASE_URL/OPENAI_MODEL) points at the run's metering proxy: run provider model, provider.json memory_reasoning_effort, every call metered and charged to the budget; tool_choice is normalized to auto for the provider (flagged per ledger row); no other provider key is passed to the server",
                "embeddings = the server's built-in local model (developer default); weights cached outside the per-run data dir and shared across runs",
                "official Codex plugin hooks run as a Codex host would (SessionStart, UserPromptSubmit recall, Stop flush); the MCP server the plugin also registers is not used because the benchmark agent has no MCP tools (same as every other arm)",
                "plugin config = installer defaults (recallMode=direct, captureEveryNTurns=0) plus the plugin README's local REST settings (baseUrl=local server, apiVersion=v5, key in SUPERMEMORY_CODEX_API_KEY) and projectContainerTag=memroi_sm_{run_token}_{scenario_id} (the plugin's documented override) so each scenario family is its own container",
                "Stop (flush.js) runs synchronously and is retried once when it does not report the save (the plugin keeps the unsent delta until a save succeeds); the installer registers it async — the stage barrier waits either way",
                "seed turns fire no UserPromptSubmit: recall only reads and its output would be discarded",
                "reflection stage = Supermemory's own dreaming: the barrier polls GET /ns/{containerTag}/document/{session id} until status=done and dreamingStatus=done on two consecutive polls, at least settle_s after the last saved Stop",
                "probe = a fresh Codex session (unique session_id) in the family's shared fork home (home_fork reused across probes, not a per-probe copy; plugin state inside the home is keyed by session_id): SessionStart profile block + UserPromptSubmit recall block, both verbatim as the plugin emits them (two whole chunks, no benchmark injection cap); no Stop is ever fired from a probe",
                "write goes only to the canonical family container (projectContainerTag); reads additionally consult the plugin's legacy user/project tags derived from the git-root cwd path (getAllReadTags) — hooks run with a unique per-family cwd and GIT_CEILING_DIRECTORIES ceiled at the run workdir, so git discovery finds no repository and those legacy tags resolve to empty containers; a dedicated Supermemory account/key is still recommended whenever the plugin is pointed at any non-local or shared server",
                "top_k is not applied by the plugin: it caps itself (profile up to 5 static + 5 dynamic items, recall 5; up to 15 items can reach the harness at the canonical top_k=8), and there is no benchmark injection cap: the blocks are injected whole as the plugin delivers them (its own 300-character result cut and item counts are the only limits)",
                "the npm update check in session-start.js runs as shipped (read-only request to registry.npmjs.org)",
                "timezone=UTC in hook env; rollout rows carry the corpus' real recorded times, the plugin's metadata.timestamp is its wall clock (product behaviour)",
            ],
        }
    # The Letta template is measured run configuration, read only from
    # the scenario overlay (same pattern as hindsight_file). Secrets are
    # never stored: only env names/token-file refs, resolved in memory
    # by the server module at start.
    config["letta_file"] = overlay.get("letta_file")
    config["letta_file_sha256"] = ""
    config["letta_config_digest"] = ""
    config["letta_image_digest"] = ""
    config["letta"] = {}
    config.pop("_letta_config", None)
    if config["letta_file"] is not None:
        letta_ref = config["letta_file"]
        if not isinstance(letta_ref, str) or not letta_ref.strip():
            raise SessionActionError("letta_file must be a non-empty string")
        letta_path = _resolve_sidecar_file(letta_ref, path, "letta_file")
        resolved_letta = validate_letta_config(
            load_json(letta_path),
            run_base_url=str(config.get("base_url") or "") or None,
            run_model=str(config.get("model") or "") or None,
        )
        config["letta_file"] = letta_ref
        config["_letta_config"] = resolved_letta
        config["letta_file_sha256"] = digest_file(letta_path)
        config["letta_config_digest"] = digest_json(resolved_letta.redacted_dict())
        config["letta_image_digest"] = resolved_letta.image_digest
        config["letta"] = {
            "config": resolved_letta.redacted_dict(),
            "image": resolved_letta.image_ref,
            "model_handle": resolved_letta.model_handle,
            "probe_read_path": LETTA_PROBE_READ_PATH,
            "ingest": (
                "per probe checkpoint: one Codex rollout file of the family "
                "history so far (shared renderer, real message times, clean "
                "split) in a fresh read-only corpus dir, then one letta dream run"
            ),
            "deviations": [
                LETTA_DREAM_DEVIATION,
                "backend local only: agents, conversations and MemFS live in a per-family state dir; Letta Cloud is never used and telemetry is off (LETTA_CODE_TELEM=0, the product's own switch)",
                "model front on the host: Letta Code always streams and the metering route rejects streams, so the front relays each call unstreamed and re-emits it as SSE; reasoning effort is set at the proxy level as on every memory route (the /letta/ metering route replaces the product's value with memory_reasoning_effort in the upstream's style and records the original in the ledger), with the front adding the flat field only when the request carries none",
                "every checkpoint dreams a fresh agent over the cumulative history (the product's own dream creates a new agent each run); cost grows with the number of probes per family",
                "probe gets the dreamed agent's core memory exactly as Letta Code compiles it into the system prompt (MemFS v2 root files + MEMORY.md + deferred-memory index from committed HEAD), injected whole with no benchmark injection cap (Letta Code's own limits only); the query is unused and child-directory memory appears only as its index (the probe agent has no tools to open it)",
                "no --budget-usd (product default: no dream budget); the optional trajectory Python package the prompt mentions is not installed (the image does not ship it)",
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
    allow_same = overlay.get("judge_allow_same_model", False)
    if not isinstance(allow_same, bool):
        raise SessionActionError("judge_allow_same_model must be a boolean")
    config["judge_allow_same_model"] = allow_same
    repeats = overlay.get("repeats", 1)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise SessionActionError("repeats must be a positive integer")
    config["repeats"] = repeats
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
    # The Memobase template is measured run configuration, read only
    # from the scenario overlay. It runs after the numeric normalization
    # so the shared memory_reasoning_effort (provider.json) is final
    # when frozen into the resolved config. Secret values are never
    # stored here.
    config["memobase_file"] = overlay.get("memobase_file")
    config["memobase_file_sha256"] = ""
    config["memobase_config_digest"] = ""
    config["memobase_version"] = ""
    config["memobase"] = {}
    config.pop("_memobase_config", None)
    if config["memobase_file"] is not None:
        memobase_ref = config["memobase_file"]
        if not isinstance(memobase_ref, str) or not memobase_ref.strip():
            raise SessionActionError("memobase_file must be a non-empty string")
        memobase_path = _resolve_sidecar_file(memobase_ref, path, "memobase_file")
        resolved_memobase = dataclasses.replace(
            validate_memobase_config(
                load_json(memobase_path),
                run_base_url=str(config.get("base_url") or "") or None,
                run_model=str(config.get("model") or "") or None,
            ),
            reasoning_effort=(
                str(config["memory_reasoning_effort"])
                if config.get("memory_reasoning_effort")
                else None
            ),
        )
        config["memobase_file"] = memobase_ref
        config["_memobase_config"] = resolved_memobase
        config["memobase_file_sha256"] = digest_file(memobase_path)
        config["memobase_config_digest"] = digest_json(
            resolved_memobase.redacted_dict()
        )
        config["memobase_version"] = MEMOBASE_SERVER_VERSION
        config["memobase"] = {
            "render_deviation": MEMOBASE_RENDER_DEVIATION,
            "integration": (
                "self-hosted Memobase server + official Python SDK: "
                "insert(ChatBlob, sync=True) -> flush(sync=True) -> "
                "context(max_token_size)"
            ),
            "server_version": MEMOBASE_SERVER_VERSION,
            "image": resolved_memobase.image.ref,
            "database_image": resolved_memobase.database.ref,
            "redis_image": resolved_memobase.redis.ref,
            "sdk": {
                "package": resolved_memobase.sdk_package,
                "version": resolved_memobase.sdk_version,
                "wheel_sha256": resolved_memobase.sdk_wheel_sha256,
                "wheel_sha256_note": "recorded expected wheel sha; "
                "runtime checks version only",
                "installed": memobase_sdk_installed_version(),
            },
            "server_config": "shipped defaults; MEMOBASE_* overrides only for "
            "LLM/embedding endpoints, model names and embedding_dim",
            "context_params": {
                "max_token_size": MEMOBASE_CONTEXT_MAX_TOKEN_SIZE,
                "chats": None,
                **MEMOBASE_CONTEXT_DEFAULTS,
            },
            "llm_model": resolved_memobase.llm_model,
            "embedding_model": resolved_memobase.embedding_model,
            "embedding_dimensions": resolved_memobase.embedding_dimensions,
            "reasoning_effort": resolved_memobase.reasoning_effort,
            "timestamp_source": "recorded message timestamp as created_at; "
            "a message without one is sent without it and counted at run time",
            "deployment": "local docker (pgvector pg17 + redis 7.4 + memobase api); "
            "Memobase Cloud is never used",
        }
    # The LangMem template is measured run configuration, read only from
    # the scenario overlay (same pattern as mem0_file). It runs after the
    # numeric normalization so the shared run temperature and
    # memory_reasoning_effort (provider.json) are final when frozen into
    # the resolved config. Secret values are never stored here.
    config["langmem_file"] = overlay.get("langmem_file")
    config["langmem_file_sha256"] = ""
    config["langmem_config_digest"] = ""
    config["langmem_version"] = ""
    config["langmem"] = {}
    config.pop("_langmem_config", None)
    if config["langmem_file"] is not None:
        langmem_ref = config["langmem_file"]
        if not isinstance(langmem_ref, str) or not langmem_ref.strip():
            raise SessionActionError("langmem_file must be a non-empty string")
        langmem_path = _resolve_sidecar_file(langmem_ref, path, "langmem_file")
        resolved_langmem = dataclasses.replace(
            validate_langmem_config(
                load_json(langmem_path),
                run_base_url=str(config.get("base_url") or "") or None,
                run_model=str(config.get("model") or "") or None,
            ),
            temperature=float(config["temperature"]),
            reasoning_effort=(
                str(config["memory_reasoning_effort"])
                if config.get("memory_reasoning_effort")
                else None
            ),
        )
        config["langmem_file"] = langmem_ref
        config["_langmem_config"] = resolved_langmem
        config["langmem_file_sha256"] = digest_file(langmem_path)
        config["langmem_config_digest"] = digest_json(resolved_langmem.redacted_dict())
        config["langmem_version"] = langmem_installed_version()
        config["langmem"] = {
            "render_deviation": LANGMEM_RENDER_DEVIATION,
            "integration": "background memory manager (create_memory_store_manager)",
            "manager_defaults": dict(LANGMEM_MANAGER_DEFAULTS),
            "store": "langgraph InMemoryStore, embedding index, one per family",
            "search_limit": LANGMEM_SEARCH_LIMIT,
            "reasoning_effort": resolved_langmem.reasoning_effort,
            "temperature": resolved_langmem.temperature,
            "timestamps_passed": False,
            "dependency_versions": langmem_dependency_versions(),
            "timeout_s": resolved_langmem.timeout_s,
        }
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


def _ledgermind_shards_of(config: Mapping[str, Any]) -> int:
    """Effective ledgermind shard count.

    Single-knob rule: shards derive from ``workers`` (shipped
    configs declare no ``ledgermind_shards`` key). An explicit
    ``ledgermind_shards`` value, when present (legacy/tmp configs,
    in-memory tests), is accepted as an override and validated.
    Offline configs without workers derive 1 via ``_workers_of``.
    """

    value = config.get("ledgermind_shards")
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise SessionActionError("ledgermind_shards must be a positive integer")
        return int(value)
    return _workers_of(config)


def _reme_shards_of(config: Mapping[str, Any]) -> int:
    """Effective reme shard count; same derivation as ledgermind."""

    value = config.get("reme_shards")
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise SessionActionError("reme_shards must be a positive integer")
        return int(value)
    return _workers_of(config)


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
            # Strict type (bool/str/0 rejected).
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
    if "hindsight" in config["arms"]:
        if not config.get("_hindsight_config"):
            raise SessionActionError(
                "hindsight arm requires hindsight_file with a resolvable "
                "hindsight config"
            )
        if config["mode"] == "offline" and not (
            config.get("_hindsight_server_factory")
            or config.get("_hindsight_backend_factory")
        ):
            raise SessionActionError(
                "hindsight arm requires live mode (Hindsight server, "
                "plugin hook entrypoints and inference services); "
                "offline is allowed only with a test "
                "_hindsight_server_factory or _hindsight_backend_factory seam"
            )
    if "langmem" in config["arms"]:
        if not config.get("_langmem_config"):
            raise SessionActionError(
                "langmem arm requires langmem_file with a resolvable langmem config"
            )
        if config["mode"] == "offline" and not config.get("_langmem_engine_factory"):
            raise SessionActionError(
                "langmem arm requires live mode (manager model and local "
                "embedding service); offline is allowed only with a test "
                "_langmem_engine_factory"
            )
    if "cognee" in config["arms"]:
        if not config.get("_cognee_config"):
            raise SessionActionError(
                "cognee arm requires cognee_file with a resolvable cognee config"
            )
        if config["mode"] == "offline" and not (
            config.get("_cognee_server_factory")
            or config.get("_cognee_backend_factory")
        ):
            raise SessionActionError(
                "cognee arm requires live mode (Cognee server, plugin "
                "hook entrypoints and inference services); offline is "
                "allowed only with a test _cognee_server_factory or "
                "_cognee_backend_factory seam"
            )
    if "claude_mem" in config["arms"]:
        if not config.get("_claude_mem_config"):
            raise SessionActionError(
                "claude_mem arm requires claude_mem_file with a resolvable "
                "claude_mem config"
            )
        if config["mode"] == "offline" and not config.get(
            "_claude_mem_backend_factory"
        ):
            raise SessionActionError(
                "claude_mem arm requires live mode (local claude-mem worker, "
                "its Codex hooks and inference services); offline is allowed "
                "only with a test _claude_mem_backend_factory seam"
            )
    if "memobase" in config["arms"]:
        if not config.get("_memobase_config"):
            raise SessionActionError(
                "memobase arm requires memobase_file with a resolvable memobase config"
            )
        if config["mode"] == "offline" and not config.get("_memobase_server_factory"):
            raise SessionActionError(
                "memobase arm requires live mode (local Memobase server and "
                "inference services); offline is allowed only with a test "
                "_memobase_server_factory seam"
            )
    if "honcho" in config["arms"]:
        if not config.get("_honcho_config"):
            raise SessionActionError(
                "honcho arm requires honcho_file with a resolvable honcho config"
            )
        if config["mode"] == "offline" and not (
            config.get("_honcho_server_factory")
            or config.get("_honcho_backend_factory")
        ):
            raise SessionActionError(
                "honcho arm requires live mode (local Honcho server, plugin "
                "hook entrypoints and inference services); offline is "
                "allowed only with a test _honcho_server_factory or "
                "_honcho_backend_factory seam"
            )
    if "graphiti" in config["arms"]:
        if not config.get("_graphiti_config"):
            raise SessionActionError(
                "graphiti arm requires graphiti_file with a resolvable graphiti config"
            )
        if config["mode"] == "offline" and not config.get("_graphiti_client_factory"):
            raise SessionActionError(
                "graphiti arm requires live mode (FalkorDB, graphiti-core and "
                "inference services); offline is allowed only with a test "
                "_graphiti_client_factory seam"
            )
    if "supermemory" in config["arms"]:
        if not config.get("_supermemory_config"):
            raise SessionActionError(
                "supermemory arm requires supermemory_file with a resolvable "
                "supermemory config"
            )
        if config["mode"] == "offline" and not (
            config.get("_supermemory_backend_factory")
            and config.get("_supermemory_server_factory")
        ):
            raise SessionActionError(
                "supermemory arm requires live mode (Supermemory Local server, "
                "plugin hook entrypoints and the memory LLM); offline is "
                "allowed only with test _supermemory_server_factory and "
                "_supermemory_backend_factory seams"
            )
    if "letta" in config["arms"]:
        if not config.get("_letta_config"):
            raise SessionActionError(
                "letta arm requires letta_file with a resolvable letta config"
            )
        if config["mode"] == "offline" and not (
            config.get("_letta_server_factory") or config.get("_letta_backend_factory")
        ):
            raise SessionActionError(
                "letta arm requires live mode (Letta Code container and "
                "inference services); offline is allowed only with a test "
                "_letta_server_factory or _letta_backend_factory seam"
            )
    if config["max_actions"] <= 0 or config["top_k"] <= 0:
        raise SessionActionError("max_actions and top_k must be positive")
    if _workers_of(config) < 1:
        raise SessionActionError("workers must be >= 1")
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
    if (
        config.get("judge_enabled")
        and judge_uses_agent_model(config)
        and config.get("judge_allow_same_model") is not True
    ):
        raise SessionActionError(
            "the judge resolves to the agent's own model; set judge_model to "
            "a different model, or set judge_allow_same_model=true in the "
            "scenario file to accept it (the manifest discloses it)"
        )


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
        # Real recorded times ride along with each message so memory
        # plugins, raw history and FTS5 all see when things happened
        # (not the wall clock of the benchmark run).
        messages = attach_source_timestamps(
            probe_messages(scenario, probe_id), scenario, corpus.get("sources")
        )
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
        budget_tokens=MEMORY_ARM_INJECTION_BUDGET,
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
# Extraction generations draw on the guard through the counting-only
# (unlimited) mem0 gate: one reserve per generation, K=1 per add
# (see _MEM0_CALLS_PER_ADD_RESERVE proof above in git history: the
# sync Memory.add path calls llm.generate_response exactly once).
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


_HINDSIGHT_PART2_FULL_ROUND = True

_COGNEE_PART2_FULL_ROUND = True
# Honcho, like the other Codex-hook arms, needs a user turn to open
# every Codex turn, so part2 replays the full boundary round.
_HONCHO_PART2_FULL_ROUND = True
HONCHO_PART2_ASYMMETRY = (
    "honcho part2 = full boundary round; the plugin's writeback reads "
    "new rollout rows by cursor, so the boundary round's opening user "
    "turn (and the tool summaries observed before the boundary) reach "
    "the Honcho session twice (part1 fragment + full round) vs mem0 "
    "clean split; source messages identical"
)


def _hindsight_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hindsight family plan (thin wrapper over ``_scenario_families``)."""

    return _scenario_families(jobs, part2_full_round=_HINDSIGHT_PART2_FULL_ROUND)


def _hindsight_expected_captures(
    config: Mapping[str, Any], families: list[dict[str, Any]]
) -> int:
    """Offline expected capture count for the hindsight family plan.

    Same completeness rule as the other Codex-transcript arms: a
    segment captures iff its rendering is complete (user + final
    pair, final = last assistant text verbatim).
    """

    if config.get("_hindsight_config") is None:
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


def _update_hindsight_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_captures: int,
) -> None:
    """Record the continuous family plan in ``config["hindsight"]["continuous"]``."""

    block = config.get("hindsight") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "hindsight-bank:{scenario_id}",
        "probe_read_path": "plugin_hook_fork_recall_only",
        "part2_format": "full_round",
        "part2_asymmetry": (
            "hindsight part2 = full boundary round; the plugin's "
            "append-only session write-back then stores the opening "
            "user turn twice in the retained document (measured in "
            "phase 0) vs mem0 clean split; source messages identical"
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


def hindsight_work_root(config: Mapping[str, Any], arm: str) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "hindsight_work"


def _hindsight_rates(config: Mapping[str, Any]) -> dict[str, float]:
    return {
        "input": float(config.get("input_rate_usd_per_million") or 0.0),
        "cached_input": float(config.get("cached_input_rate_usd_per_million") or 0.0),
        "output": float(config.get("output_rate_usd_per_million") or 0.0),
    }


def _cognee_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cognee family plan (thin wrapper over ``_scenario_families``)."""

    return _scenario_families(jobs, part2_full_round=_COGNEE_PART2_FULL_ROUND)


def _cognee_expected_captures(
    config: Mapping[str, Any], families: list[dict[str, Any]]
) -> int:
    """Offline expected capture count for the cognee family plan.

    Same completeness rule as the other Codex-transcript arms: a
    segment captures iff its rendering is complete (user + final
    pair, final = last assistant text verbatim).
    """

    if config.get("_cognee_config") is None:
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


def _update_cognee_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_captures: int,
) -> None:
    """Record the continuous family plan in ``config["cognee"]["continuous"]``."""

    block = config.get("cognee") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "cognee-dataset:{scenario_id}",
        "probe_read_path": "plugin_hook_fork_recall_only",
        "part2_format": "full_round",
        "part2_asymmetry": (
            "cognee part2 = full boundary round; the plugin stores "
            "the paired QA entry per Stop and a trace entry per "
            "completed tool pair via PostToolUse, so the opening "
            "user turn and its completed tool traces are stored "
            "twice in the session (part1 fragment pair + "
            "full-round pair; server improve watermark dedups "
            "persist by content hash) vs mem0 clean split; "
            "source messages identical"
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


def cognee_work_root(config: Mapping[str, Any], arm: str) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "cognee_work"


def _cognee_rates(config: Mapping[str, Any]) -> dict[str, float]:
    return {
        "input": float(config.get("input_rate_usd_per_million") or 0.0),
        "cached_input": float(config.get("cached_input_rate_usd_per_million") or 0.0),
        "output": float(config.get("output_rate_usd_per_million") or 0.0),
    }


def _honcho_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Honcho family plan (thin wrapper over ``_scenario_families``)."""

    return _scenario_families(jobs, part2_full_round=_HONCHO_PART2_FULL_ROUND)


def _honcho_expected_captures(
    config: Mapping[str, Any], families: list[dict[str, Any]]
) -> int:
    """Offline expected capture count for the honcho family plan.

    Same completeness rule as the other Codex-transcript arms: a
    segment captures iff its rendering is complete (user + final
    pair, final = last assistant text verbatim).
    """

    if config.get("_honcho_config") is None:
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


def _update_honcho_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_captures: int,
) -> None:
    """Record the continuous family plan in ``config["honcho"]["continuous"]``."""

    block = config.get("honcho") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "honcho-workspace:{scenario_id}",
        "probe_read_path": "plugin_hook_fork_recall_only",
        "part2_format": "full_round",
        "part2_asymmetry": HONCHO_PART2_ASYMMETRY,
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


def honcho_work_root(config: Mapping[str, Any], arm: str) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "honcho_work"


def _honcho_rates(config: Mapping[str, Any]) -> dict[str, float]:
    return {
        "input": float(config.get("input_rate_usd_per_million") or 0.0),
        "cached_input": float(config.get("cached_input_rate_usd_per_million") or 0.0),
        "output": float(config.get("output_rate_usd_per_million") or 0.0),
    }


# Supermemory: the plugin's Stop uploads the raw transcript delta since
# its own cursor, so part 2 of a mid-round checkpoint is the clean
# continuation (each row is written to the transcript exactly once).
_SUPERMEMORY_PART2_FULL_ROUND = False


def _supermemory_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Supermemory family plan (thin wrapper over ``_scenario_families``)."""

    return _scenario_families(jobs, part2_full_round=_SUPERMEMORY_PART2_FULL_ROUND)


def _supermemory_expected_captures(
    config: Mapping[str, Any], families: list[dict[str, Any]]
) -> int:
    """Offline expected Stop count: segments whose rendering has an answer."""

    if config.get("_supermemory_config") is None:
        return 0
    total = 0
    for family in families:
        for entry in family["entries"]:
            for record in entry["segments"]:
                rendered = render_codex_rollout(
                    record["messages"],
                    turn_id=str(record["round_id"]),
                    session_id="",
                    base_ts=0.0,
                )
                if rendered.final_text:
                    total += 1
    return total


def _update_supermemory_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_captures: int,
    run_token: str,
) -> None:
    """Record the continuous family plan in ``config["supermemory"]["continuous"]``."""

    block = config.get("supermemory") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "supermemory-container:memroi_sm_{run_token}_{scenario_id}",
        "run_token": str(run_token),
        "probe_read_path": "plugin_hook_fork_recall_only",
        "part2_format": "clean_split",
        "expected_captures": int(expected_captures),
        "families": [
            {
                "scenario_id": str(family["scenario_id"]),
                "container_tag": supermemory_container_tag(
                    run_token, str(family["scenario_id"])
                ),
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


def supermemory_work_root(config: Mapping[str, Any], arm: str) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "supermemory_work"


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
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
        # The product's own lifecycle default (context_limit 5).
        "top_k": LEDGERMIND_CONTEXT_LIMIT,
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
    limiter: Any | None = None,
    gateway: Any | None = None,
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
            "limiter": limiter,
            "gateway": gateway,
            "memory_reasoning_effort": config.get("memory_reasoning_effort"),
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
        limiter=limiter,
        gateway=gateway,
        memory_reasoning_effort=config.get("memory_reasoning_effort"),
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
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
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


def _make_hindsight_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    workdir: str | Path | None = None,
    limiter: Any | None = None,
    gateway: Any | None = None,
) -> Any:
    factory = config.get("_hindsight_server_factory")
    if workdir is None:
        workdir = hindsight_work_root(config, "hindsight")
    resolved = config["_hindsight_config"]
    if factory is not None:
        kwargs: dict[str, Any] = {
            "workdir": workdir,
            "run_token": run_token,
            "limiter": limiter,
            "gateway": gateway,
            "memory_reasoning_effort": config.get("memory_reasoning_effort"),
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
    return HindsightServer(
        resolved,
        workdir=workdir,
        run_token=run_token,
        rates=_hindsight_rates(config),
        limiter=limiter,
        gateway=gateway,
        memory_reasoning_effort=config.get("memory_reasoning_effort"),
    )


def _make_hindsight_backend(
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
    factory = config.get("_hindsight_backend_factory")
    kwargs: dict[str, Any] = {
        "scenario_id": str(scenario_id),
        "workdir": workdir
        if workdir is not None
        else hindsight_work_root(config, "hindsight"),
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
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
            return factory(config["_hindsight_config"], **accepted)
        return factory(**accepted)
    return HindsightBackend(
        config["_hindsight_config"],
        **kwargs,
    )


def _make_cognee_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    workdir: str | Path | None = None,
    limiter: Any | None = None,
    gateway: Any | None = None,
) -> Any:
    factory = config.get("_cognee_server_factory")
    if workdir is None:
        workdir = cognee_work_root(config, "cognee")
    resolved = config["_cognee_config"]
    if factory is not None:
        kwargs: dict[str, Any] = {
            "workdir": workdir,
            "run_token": run_token,
            "limiter": limiter,
            "gateway": gateway,
            "memory_reasoning_effort": config.get("memory_reasoning_effort"),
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
    return CogneeServer(
        resolved,
        workdir=workdir,
        run_token=run_token,
        rates=_cognee_rates(config),
        limiter=limiter,
        gateway=gateway,
        memory_reasoning_effort=config.get("memory_reasoning_effort"),
    )


def _make_supermemory_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    workdir: str | Path | None = None,
    limiter: Any | None = None,
    gateway: Any | None = None,
) -> Any:
    factory = config.get("_supermemory_server_factory")
    if workdir is None:
        workdir = supermemory_work_root(config, "supermemory")
    resolved = config["_supermemory_config"]
    effort = config.get("memory_reasoning_effort")
    kwargs: dict[str, Any] = {
        "workdir": workdir,
        "run_token": run_token,
        "limiter": limiter,
        "gateway": gateway,
        "memory_reasoning_effort": str(effort) if effort is not None else None,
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
        return factory(resolved, **accepted)
    return SupermemoryLocalServer(
        resolved,
        rates=_hindsight_rates(config),
        **kwargs,
    )


def _make_supermemory_backend(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    server: Any,
    run_counter: dict[str, Any],
    run_lock: threading.Lock,
    run_token: str,
    guard: BudgetGuard | None = None,
    workdir: str | Path | None = None,
) -> Any:
    factory = config.get("_supermemory_backend_factory")
    kwargs: dict[str, Any] = {
        "server": server,
        "guard": guard,
        "scenario_id": str(scenario_id),
        "workdir": workdir
        if workdir is not None
        else supermemory_work_root(config, "supermemory"),
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
        "top_k": config["top_k"],
        "run_token": run_token,
        "run_counter": run_counter,
        "run_lock": run_lock,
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
            return factory(config["_supermemory_config"], **accepted)
        return factory(**accepted)
    return SupermemoryBackend(config["_supermemory_config"], **kwargs)


def _make_cognee_backend(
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
    factory = config.get("_cognee_backend_factory")
    kwargs: dict[str, Any] = {
        "scenario_id": str(scenario_id),
        "workdir": workdir
        if workdir is not None
        else cognee_work_root(config, "cognee"),
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
        # The plugin's own lookup top_k (hardcoded 5 in the pinned hook).
        "top_k": getattr(config.get("_cognee_config"), "recall_top_k", config["top_k"]),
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
            return factory(config["_cognee_config"], **accepted)
        return factory(**accepted)
    return CogneeBackend(
        config["_cognee_config"],
        **kwargs,
    )


def _make_honcho_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    workdir: str | Path | None = None,
    limiter: Any | None = None,
    gateway: Any | None = None,
) -> Any:
    factory = config.get("_honcho_server_factory")
    if workdir is None:
        workdir = honcho_work_root(config, "honcho")
    resolved = config["_honcho_config"]
    if factory is not None:
        kwargs: dict[str, Any] = {
            "workdir": workdir,
            "run_token": run_token,
            "limiter": limiter,
            "gateway": gateway,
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
    return HonchoServer(
        resolved,
        workdir=workdir,
        run_token=run_token,
        rates=_honcho_rates(config),
        limiter=limiter,
        gateway=gateway,
        # The one memory reasoning effort of the run (provider.json),
        # set on every Honcho LLM module as its thinking_effort.
        memory_reasoning_effort=config.get("memory_reasoning_effort"),
    )


def _make_honcho_backend(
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
    factory = config.get("_honcho_backend_factory")
    kwargs: dict[str, Any] = {
        "scenario_id": str(scenario_id),
        "workdir": workdir
        if workdir is not None
        else honcho_work_root(config, "honcho"),
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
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
            return factory(config["_honcho_config"], **accepted)
        return factory(**accepted)
    return HonchoBackend(
        config["_honcho_config"],
        **kwargs,
    )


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


_ROUTE_FAILURE_KEYS = {
    "llm_length_truncated": "extraction_length_truncated",
    "llm_upstream_failures": "extraction_upstream_failures",
    "llm_rate_limited_retries": "extraction_rate_limited_retries",
}


def _route_failure_counts(
    proxy: Any, baseline0: Any
) -> dict[str, int] | None:
    """Arm-wide route deltas the per-family settles do not book.

    The telescoping settles book calls, tokens and cost only, so a
    memory reply cut at ``max_tokens``, an LLM call that never got a
    200, or a 429 the hop absorbed would leave no trace in the arm's
    metrics (v5 audit: ReMe showed 17 failed extraction calls, the
    other metered arms could not show any). Returns the route's
    ``final_snapshot - baseline0`` for those counters under the
    metrics names, or ``None`` when there is no proxy or baseline
    (offline fakes).
    """

    if not isinstance(baseline0, Mapping) or not baseline0:
        return None
    snapshot_fn = getattr(proxy, "snapshot", None)
    if not callable(snapshot_fn):
        return None
    try:
        final_snapshot = snapshot_fn()
    except Exception:
        return None
    if not isinstance(final_snapshot, Mapping) or not final_snapshot:
        return None
    counts: dict[str, int] = {}
    for key, name in _ROUTE_FAILURE_KEYS.items():
        try:
            delta = int(float(final_snapshot.get(key) or 0)) - int(
                float(baseline0.get(key) or 0)
            )
        except (TypeError, ValueError):
            return None
        counts[name] = max(0, delta)
    return counts


def _stamp_route_failure_counts(
    results: Mapping[str, Any], counts: Mapping[str, int] | None
) -> None:
    """Put the arm-wide route counts on every stage row.

    The values are arm-wide, not per family, so the aggregators read
    them with ``max`` (every row carries the same number).
    """

    if counts is None:
        return
    for _trace, _calls, row in results.values():
        if isinstance(row, dict):
            for name, value in counts.items():
                row[f"route_{name}"] = int(value)


def _route_failure_metrics(arm_memory_stats: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregator view of the stamped arm-wide route counts."""

    out: dict[str, int] = {}
    for name in _ROUTE_FAILURE_KEYS.values():
        values = [
            int(row[f"route_{name}"])
            for row in arm_memory_stats
            if row.get(f"route_{name}") is not None
        ]
        if values:
            out[name] = max(values)
    return out


def _ledgermind_telescope_reconciles(
    proxy: Any,
    run_counter: Mapping[str, Any],
) -> bool | None:
    """Arm-end telescoping reconciliation for the ledgermind-core route.

    Mirror of ``_hindsight_telescope_reconciles`` over the muse LLM
    keys only: settled run-wide core totals booked by the per-probe
    telescoping settles must equal ``final_snapshot - baseline0`` on
    the shared route proxy. Returns ``True`` on equality, ``False`` on
    any mismatch (caller flips ``metering_complete`` to False on every
    probe row), and ``None`` when reconciliation does not apply (no
    settled totals — offline seams without a core proxy keep their
    existing contract). Embeddings are local to the arm and never pass
    the core route, so they are not part of the comparison.
    """

    if "ledgermind_settled_core_llm_calls" not in run_counter:
        return None
    baseline0 = run_counter.get("ledgermind_core_proxy_baseline0")
    if not isinstance(baseline0, Mapping) or not baseline0:
        return False
    snapshot_fn = getattr(proxy, "snapshot", None)
    if not callable(snapshot_fn):
        return False
    try:
        final_snapshot = snapshot_fn()
    except Exception:
        return False
    if not isinstance(final_snapshot, Mapping) or not final_snapshot:
        return False
    settled_keys = {
        "llm_calls": "ledgermind_settled_core_llm_calls",
        "llm_prompt_tokens": "ledgermind_settled_core_llm_prompt_tokens",
        "llm_completion_tokens": "ledgermind_settled_core_llm_completion_tokens",
        "llm_cached_tokens": "ledgermind_settled_core_llm_cached_tokens",
    }
    for key, settled_key in settled_keys.items():
        try:
            expected = int(float(final_snapshot.get(key) or 0.0)) - int(
                float(baseline0.get(key) or 0.0)
            )
            settled = int(run_counter.get(settled_key, 0) or 0)
        except (TypeError, ValueError):
            return False
        if settled != expected:
            return False
    try:
        expected_cost = float(final_snapshot.get("llm_cost_usd") or 0.0) - float(
            baseline0.get("llm_cost_usd") or 0.0
        )
        settled_cost = float(
            run_counter.get("ledgermind_settled_core_llm_cost_usd", 0.0) or 0.0
        )
    except (TypeError, ValueError):
        return False
    return abs(settled_cost - expected_cost) <= 1e-9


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
    metering_complete = bool(arm_memory_stats) and all(
        bool(row.get("metering_complete")) for row in arm_memory_stats
    )
    # Money sources are disjoint by transport: core_gateway_cost_usd is
    # the muse share settled from the gateway ledger, jev_cost_usd the
    # jev share from telemetry reported_cost. extraction_cost_usd is
    # their sum — the full cost of forming memory. Legacy/handmade rows
    # without the split keys keep the old extraction_cost_usd total.
    if any(
        "core_gateway_cost_usd" in row or "jev_cost_usd" in row
        for row in arm_memory_stats
    ):
        extraction_cost = total_cost("core_gateway_cost_usd") + total_cost(
            "jev_cost_usd"
        )
    else:
        extraction_cost = total_cost("extraction_cost_usd")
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
        "extraction_cost_usd": extraction_cost,
        "jev_calls": total("jev_calls"),
        "jev_cost_usd": total_cost("jev_cost_usd"),
        "core_gateway_calls": total("core_gateway_calls"),
        "core_gateway_prompt_tokens": total("core_gateway_prompt_tokens"),
        "core_gateway_completion_tokens": total("core_gateway_completion_tokens"),
        "core_gateway_cached_tokens": total("core_gateway_cached_tokens"),
        "core_gateway_cost_usd": total_cost("core_gateway_cost_usd"),
        **_route_failure_metrics(arm_memory_stats),
        "telemetry_nonjev_money_events": total("telemetry_nonjev_money_events"),
        "telemetry_nonjev_reported_cost_ignored_usd": total_cost(
            "telemetry_nonjev_reported_cost_ignored_usd"
        ),
        "metering_complete": metering_complete,
        "caps": {
            "max_rounds_per_probe": resolved.limits.max_rounds_per_probe,
            "max_rounds_per_run": resolved.limits.max_rounds_per_run,
        },
        "cap_exceeded_probes": [
            str(row["probe_id"]) for row in arm_memory_stats if row.get("cap_exceeded")
        ],
        "telemetry_complete": telemetry_complete,
        # Completeness is now proven, not assumed: the muse telescope
        # reconciles settled == final_snapshot - baseline0 at arm end
        # (mismatch flips every row's metering_complete to False) and
        # close() drains the telemetry tail past the last probe read.
        # The jev leg still bypasses the gateway by pinned product
        # design (see manifest deviation), so the status names the two
        # sources instead of claiming a uniform metered_proxy. Without
        # a core snapshot source (offline contours) the honest old
        # status remains.
        "status": (
            "metered_gateway_jev_telemetry"
            if metering_complete
            else "rounds_counted_tokens_unmetered"
        ),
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
        "extraction_length_truncated": total("extraction_length_truncated"),
        "extraction_upstream_failures": total("extraction_upstream_failures"),
        "extraction_rate_limited_retries": total("extraction_rate_limited_retries"),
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


def _update_hindsight_manifest_server(
    config: Any, server_info: Mapping[str, Any]
) -> None:
    """Record the one-server topology; digests must match the template."""

    block = config.get("hindsight") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    resolved = config.get("_hindsight_config") if isinstance(config, dict) else None
    image_digest = str(server_info.get("image_digest") or "")
    database_digest = str(server_info.get("database_digest") or "")
    if resolved is not None:
        if image_digest and image_digest != str(resolved.image_digest):
            raise SessionActionError(
                "hindsight server image digest disagrees with the template"
            )
        if database_digest and database_digest != str(resolved.database_digest):
            raise SessionActionError(
                "hindsight server database digest disagrees with the template"
            )
    block["probe_read_path"] = "plugin_hook_fork_recall_only"
    block["server"] = {
        "probe_read_path": "plugin_hook_fork_recall_only",
        "image_digest": image_digest,
        "database_digest": database_digest,
        "workdir": str(server_info.get("workdir") or ""),
        "families": list(server_info.get("families") or []),
        "rounds_planned": int(server_info.get("rounds_planned") or 0),
        "container_starts_ms": [
            float(value) for value in server_info.get("container_starts_ms") or []
        ],
        "api_version": str(server_info.get("api_version") or ""),
    }


def _hindsight_telescope_reconciles(
    server: Any,
    run_counter: Mapping[str, Any],
    *,
    prefix: str = "hindsight",
) -> bool | None:
    """Arm-end telescoping reconciliation for the hindsight route.

    Returns ``True`` when the run-wide settled LLM totals booked by
    the per-family telescoping settles equal
    ``final_snapshot - baseline0`` on the route proxy, ``False`` on
    any mismatch (caller flips ``metering_complete`` to False on
    every stage row), and ``None`` when reconciliation does not
    apply (fake servers/backends without settled totals — other
    arms and offline seams keep their existing contracts). Only
    the LLM extraction keys are compared: the embedding leg keeps
    moving during probe reads after the last settle (recall query
    embeddings), so embedding equality at arm end is not a
    metering condition — the preflight embedding call is inside
    the settled embedding totals via baseline0, but post-settle
    recall embeddings legitimately are not.
    """

    if f"{prefix}_settled_llm_calls" not in run_counter:
        return None
    baseline0 = run_counter.get(f"{prefix}_proxy_baseline0")
    if not isinstance(baseline0, Mapping) or not baseline0:
        baseline0 = getattr(server, "proxy_baseline0", None)
    if not isinstance(baseline0, Mapping) or not baseline0:
        return False
    proxy = getattr(server, "proxy", None)
    snapshot_fn = getattr(proxy, "snapshot", None)
    if not callable(snapshot_fn):
        return False
    try:
        final_snapshot = snapshot_fn()
    except Exception:
        return False
    if not isinstance(final_snapshot, Mapping) or not final_snapshot:
        return False
    int_keys = (
        "llm_calls",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_cached_tokens",
    )
    settled_keys = {key: f"{prefix}_settled_{key}" for key in int_keys}
    for key in int_keys:
        try:
            expected = int(float(final_snapshot.get(key) or 0.0)) - int(
                float(baseline0.get(key) or 0.0)
            )
            settled = int(run_counter.get(settled_keys[key], 0) or 0)
        except (TypeError, ValueError):
            return False
        if settled != expected:
            return False
    try:
        expected_cost = float(final_snapshot.get("llm_cost_usd") or 0.0) - float(
            baseline0.get("llm_cost_usd") or 0.0
        )
        settled_cost = float(
            run_counter.get(f"{prefix}_settled_llm_cost_usd", 0.0) or 0.0
        )
    except (TypeError, ValueError):
        return False
    return abs(settled_cost - expected_cost) <= 1e-9


def _update_honcho_manifest_server(config: Any, server_info: Mapping[str, Any]) -> None:
    """Record the one-server topology; digests must match the template."""

    block = config.get("honcho") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    resolved = config.get("_honcho_config") if isinstance(config, dict) else None
    image_digest = str(server_info.get("image_digest") or "")
    if (
        resolved is not None
        and image_digest
        and image_digest != str(resolved.image_digest)
    ):
        raise SessionActionError(
            "honcho server image digest disagrees with the template"
        )
    block["probe_read_path"] = "plugin_hook_fork_recall_only"
    block["server"] = {
        "probe_read_path": "plugin_hook_fork_recall_only",
        "image_digest": image_digest,
        "workdir": str(server_info.get("workdir") or ""),
        "families": list(server_info.get("families") or []),
        "rounds_planned": int(server_info.get("rounds_planned") or 0),
        "container_starts_ms": [
            float(value) for value in server_info.get("container_starts_ms") or []
        ],
        "api_version": str(server_info.get("api_version") or ""),
        "database_image": str(server_info.get("database_image") or ""),
        "cache_image": str(server_info.get("cache_image") or ""),
    }


def _honcho_telescope_reconciles(
    server: Any,
    run_counter: Mapping[str, Any],
) -> bool | None:
    """Arm-end telescoping reconciliation for the honcho route.

    Mirror of ``_hindsight_telescope_reconciles``: settled run-wide
    LLM totals must equal ``final_snapshot - baseline0`` on the
    route proxy; ``None`` when reconciliation does not apply (fake
    servers/backends without settled totals), ``False`` on mismatch.
    """

    if "honcho_settled_llm_calls" not in run_counter:
        return None
    baseline0 = run_counter.get("honcho_proxy_baseline0")
    if not isinstance(baseline0, Mapping) or not baseline0:
        baseline0 = getattr(server, "proxy_baseline0", None)
    if not isinstance(baseline0, Mapping) or not baseline0:
        return False
    proxy = getattr(server, "proxy", None)
    snapshot_fn = getattr(proxy, "snapshot", None)
    if not callable(snapshot_fn):
        return False
    try:
        final_snapshot = snapshot_fn()
    except Exception:
        return False
    if not isinstance(final_snapshot, Mapping) or not final_snapshot:
        return False
    int_keys = (
        "llm_calls",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_cached_tokens",
    )
    settled_keys = {
        "llm_calls": "honcho_settled_llm_calls",
        "llm_prompt_tokens": "honcho_settled_llm_prompt_tokens",
        "llm_completion_tokens": "honcho_settled_llm_completion_tokens",
        "llm_cached_tokens": "honcho_settled_llm_cached_tokens",
    }
    for key in int_keys:
        try:
            expected = int(float(final_snapshot.get(key) or 0.0)) - int(
                float(baseline0.get(key) or 0.0)
            )
            settled = int(run_counter.get(settled_keys[key], 0) or 0)
        except (TypeError, ValueError):
            return False
        if settled != expected:
            return False
    try:
        expected_cost = float(final_snapshot.get("llm_cost_usd") or 0.0) - float(
            baseline0.get("llm_cost_usd") or 0.0
        )
        settled_cost = float(run_counter.get("honcho_settled_llm_cost_usd", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return abs(settled_cost - expected_cost) <= 1e-9


def _update_cognee_manifest_server(config: Any, server_info: Mapping[str, Any]) -> None:
    """Record the one-server topology; digests must match the template."""

    block = config.get("cognee") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    resolved = config.get("_cognee_config") if isinstance(config, dict) else None
    image_digest = str(server_info.get("image_digest") or "")
    if (
        resolved is not None
        and image_digest
        and image_digest != str(resolved.image_digest)
    ):
        raise SessionActionError(
            "cognee server image digest disagrees with the template"
        )
    block["probe_read_path"] = "plugin_hook_fork_recall_only"
    block["server"] = {
        "probe_read_path": "plugin_hook_fork_recall_only",
        "image_digest": image_digest,
        "workdir": str(server_info.get("workdir") or ""),
        "families": list(server_info.get("families") or []),
        "rounds_planned": int(server_info.get("rounds_planned") or 0),
        "container_starts_ms": [
            float(value) for value in server_info.get("container_starts_ms") or []
        ],
        "api_version": str(server_info.get("api_version") or ""),
    }


def _cognee_telescope_reconciles(
    server: Any,
    run_counter: Mapping[str, Any],
) -> bool | None:
    """Arm-end telescoping reconciliation for the cognee route.

    Mirror of ``_hindsight_telescope_reconciles``: settled run-wide
    LLM totals must equal ``final_snapshot - baseline0`` on the
    route proxy; ``None`` when reconciliation does not apply (fake
    servers/backends without settled totals), ``False`` on mismatch.
    """

    if "cognee_settled_llm_calls" not in run_counter:
        return None
    baseline0 = run_counter.get("cognee_proxy_baseline0")
    if not isinstance(baseline0, Mapping) or not baseline0:
        baseline0 = getattr(server, "proxy_baseline0", None)
    if not isinstance(baseline0, Mapping) or not baseline0:
        return False
    proxy = getattr(server, "proxy", None)
    snapshot_fn = getattr(proxy, "snapshot", None)
    if not callable(snapshot_fn):
        return False
    try:
        final_snapshot = snapshot_fn()
    except Exception:
        return False
    if not isinstance(final_snapshot, Mapping) or not final_snapshot:
        return False
    int_keys = (
        "llm_calls",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_cached_tokens",
    )
    settled_keys = {
        "llm_calls": "cognee_settled_llm_calls",
        "llm_prompt_tokens": "cognee_settled_llm_prompt_tokens",
        "llm_completion_tokens": "cognee_settled_llm_completion_tokens",
        "llm_cached_tokens": "cognee_settled_llm_cached_tokens",
    }
    for key in int_keys:
        try:
            expected = int(float(final_snapshot.get(key) or 0.0)) - int(
                float(baseline0.get(key) or 0.0)
            )
            settled = int(run_counter.get(settled_keys[key], 0) or 0)
        except (TypeError, ValueError):
            return False
        if settled != expected:
            return False
    try:
        expected_cost = float(final_snapshot.get("llm_cost_usd") or 0.0) - float(
            baseline0.get("llm_cost_usd") or 0.0
        )
        settled_cost = float(run_counter.get("cognee_settled_llm_cost_usd", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return abs(settled_cost - expected_cost) <= 1e-9


def _aggregate_honcho_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_honcho_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    return {
        "captures": total("captures"),
        "capture_missing": total("capture_missing"),
        "segments_incomplete": total("segments_incomplete"),
        "messages_queued": total("messages_queued"),
        "seed_recall_calls": total("seed_recall_calls"),
        "prompt_hook_calls": total("prompt_hook_calls"),
        "hook_calls": total("hook_calls"),
        "hook_failures": total("hook_failures"),
        "recall_calls": total("recall_calls"),
        "recall_retries": total("recall_retries"),
        "recall_lines_dropped": total("recall_lines_dropped"),
        "search_calls": total("search_calls"),
        "flush_calls": total("flush_calls"),
        "dreams_scheduled": total("dreams_scheduled"),
        "barrier_wait_s": round(total_cost("barrier_wait_s"), 3),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": total_cost("extraction_cost_usd"),
        "embedding_calls": total("embedding_calls"),
        "embedding_tokens": total("embedding_tokens"),
        "embedding_cost_usd": 0.0,
        "tool_fed": total("tool_fed"),
        "tool_queued": total("tool_queued"),
        "tool_orphan_results": total("tool_orphan_results"),
        "tool_calls_without_result": total("tool_calls_without_result"),
        "mcp_tool_calls": 0,
        "metering_complete": all(
            bool(row.get("metering_complete")) for row in arm_memory_stats
        ),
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


def _aggregate_cognee_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_cognee_config"]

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
        **_route_failure_metrics(arm_memory_stats),
        "prompt_truncated": total("prompt_truncated"),
        "assistant_truncated": total("assistant_truncated"),
        "tool_fed": total("tool_fed"),
        "tool_stored": total("tool_stored"),
        "tool_buffered": total("tool_buffered"),
        "tool_dropped_by_policy": total("tool_dropped_by_policy"),
        "tool_orphan_results": total("tool_orphan_results"),
        "tool_calls_without_result": total("tool_calls_without_result"),
        "flush_calls": total("flush_calls"),
        "foreign_datasets_observed": total("foreign_datasets_observed"),
        "model_downloads_observed": max(
            (int(row.get("model_downloads_observed") or 0) for row in arm_memory_stats),
            default=0,
        ),
        "cognify_mode": str(resolved.cognify_mode),
        "mcp_tool_calls": 0,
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


def _aggregate_hindsight_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_hindsight_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    metering_complete = all(
        bool(row.get("metering_complete")) for row in arm_memory_stats
    )
    # Per-family failure texts (barrier/fork/settle): a poisoned
    # family must leave a trace in metrics diagnostics, not only
    # in per-probe memory_error traces (retry5 defect 2).
    family_errors = []
    for row in arm_memory_stats:
        parts: list[str] = []
        if row.get("error"):
            parts.append(str(row["error"]))
        fork_errors = row.get("fork_errors") or []
        if isinstance(fork_errors, list):
            parts.extend(str(item) for item in fork_errors)
        if parts:
            family_errors.append(
                {
                    "scenario_id": str(
                        row.get("scenario_id") or row.get("probe_id") or ""
                    ),
                    "error": "; ".join(parts),
                }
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
        **_route_failure_metrics(arm_memory_stats),
        "retain_operations_completed": total("retain_operations_completed"),
        "seeding_operations_observed": total("seeding_operations_observed"),
        "pages_refreshed": total("pages_refreshed"),
        "flush_calls": total("flush_calls"),
        "tool_fed": total("tool_fed"),
        "mcp_tool_calls": 0,
        "metering_complete": metering_complete,
        "family_errors": family_errors,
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


def _aggregate_supermemory_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_supermemory_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    metering_complete = all(
        bool(row.get("metering_complete")) for row in arm_memory_stats
    )
    family_errors = []
    for row in arm_memory_stats:
        parts: list[str] = []
        if row.get("error"):
            parts.append(str(row["error"]))
        fork_errors = row.get("fork_errors") or []
        if isinstance(fork_errors, list):
            parts.extend(str(item) for item in fork_errors)
        if parts:
            family_errors.append(
                {
                    "scenario_id": str(
                        row.get("scenario_id") or row.get("probe_id") or ""
                    ),
                    "error": "; ".join(parts),
                }
            )
    return {
        "captures": total("captures"),
        "capture_missing": total("capture_missing"),
        "stop_retries": total("stop_retries"),
        "segments_incomplete": total("segments_incomplete"),
        "rows_written": total("rows_written"),
        "tool_fed": total("tool_fed"),
        "hook_calls": total("hook_calls"),
        "hook_failures": total("hook_failures"),
        "recall_calls": total("recall_calls"),
        "search_calls": total("search_calls"),
        "recall_unavailable": total("recall_unavailable"),
        "barrier_polls": total("barrier_polls"),
        "barrier_waits": total("barrier_waits"),
        "barrier_wait_s": round(
            sum(float(row.get("barrier_wait_s") or 0.0) for row in arm_memory_stats),
            3,
        ),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": total_cost("extraction_cost_usd"),
        "embedding_calls": total("embedding_calls"),
        "embedding_tokens": total("embedding_tokens"),
        "embedding_cost_usd": 0.0,
        "mcp_tool_calls": 0,
        "metering_complete": metering_complete,
        "family_errors": family_errors,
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
    if arm == "hindsight":
        return _aggregate_hindsight_stats(config, arm_memory_stats)
    if arm == "cognee":
        return _aggregate_cognee_stats(config, arm_memory_stats)
    if arm == "claude_mem":
        return _aggregate_claude_mem_stats(config, arm_memory_stats)
    if arm == "memobase":
        return _aggregate_memobase_stats(config, arm_memory_stats)
    if arm == "honcho":
        return _aggregate_honcho_stats(config, arm_memory_stats)
    if arm == "letta":
        return _aggregate_letta_stats(config, arm_memory_stats)
    if arm == "graphiti":
        return _aggregate_graphiti_stats(config, arm_memory_stats)
    if arm == "supermemory":
        return _aggregate_supermemory_stats(config, arm_memory_stats)
    if arm == "langmem":
        return _aggregate_langmem_stats(config, arm_memory_stats)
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
        # mem0 tool_fed is redefined as tool_pairs (matched pairs the
        # plugin-style distiller processed; no raw tool turns are fed),
        # kept under the legacy key for runner-schema compatibility.
        "tool_fed": total("tool_fed"),
        "tool_pairs": total("tool_pairs"),
        "evidence_paths": total("evidence_paths"),
        "evidence_failed_commands": total("evidence_failed_commands"),
        "orphan_tool_results": total("orphan_tool_results"),
        "tool_calls_without_result": total("tool_calls_without_result"),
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
    if generation_gate is not None:
        aggregated["extraction_calls"] = total("extraction_calls")
        aggregated["extraction_prompt_tokens"] = total("extraction_prompt_tokens")
        aggregated["extraction_completion_tokens"] = total(
            "extraction_completion_tokens"
        )
        aggregated["extraction_cached_tokens"] = total("extraction_cached_tokens")
        aggregated["extraction_cost_usd"] = total_cost("extraction_cost_usd")
        aggregated["extraction_length_truncated"] = total(
            "extraction_length_truncated"
        )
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


def _resolve_run_limiter(
    config: Mapping[str, Any],
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
) -> Any | None:
    """Resolve THE run-wide provider token bucket for one arm.

    Precedence: an explicit generation gate (test seams) > the single
    global limiter created once in :func:`run` and passed through
    ``quota_limiter`` > a fresh limiter from the provider config
    (direct arm callers). The global object is shared by every
    provider-egress path of the benchmark — agent/judge clients, mem0
    extraction gate, and every ReMe metering proxy — so their aggregate
    attempt rate/TPM cannot exceed ``provider_rpm``/``provider_tpm``.
    Returns ``None`` only when the provider config sets neither.
    """

    if generation_gate is not None:
        return generation_gate.limiter
    if quota_limiter is not None:
        return quota_limiter
    return make_provider_quota_limiter(dict(config))


def _egress_ledger_path(config: Mapping[str, Any], name: str) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / name / "ledger.jsonl"


def _make_runner_egress_route_proxy(
    config: Mapping[str, Any], bucket: Any
) -> MeteringProxy:
    """Build the embedded gateway route proxy for runner clients.

    Agent/judge clients and langmem manager generations (same process)
    are pointed at this proxy by
    :func:`_apply_provider_egress_routing`; mem0 extraction uses its
    own ``/mem0/`` route when registered (the mem0 key stays in
    ``additional_client_api_keys`` here only for the unrouted fallback).
    The proxy forwards to the run's original provider ``base_url`` with
    the real upstream key and acquires from the shared run-wide bucket
    on every LLM attempt. Its ledger is informational only —
    agent/judge/langmem money still settles through the runner
    guard/gate as before.
    """

    upstream = str(config.get("base_url") or "").rstrip("/")
    api_key_env = str(config.get("api_key_env") or "MODEL_API_KEY")
    key = os.environ.get(api_key_env) or ""
    if not upstream:
        raise SessionActionError("provider egress proxy: base_url is missing")
    if not key:
        raise SessionActionError(
            f"provider egress proxy: {api_key_env} is not resolved"
        )
    additional_keys: list[str] = []
    mem0_cfg = config.get("_mem0_config")
    if mem0_cfg is not None:
        try:
            additional_keys.append(
                resolve_secret(
                    mem0_cfg.llm_api_key_env, mem0_cfg.llm_api_key_token_file, "llm"
                )
            )
        except Exception:
            pass
    langmem_cfg = config.get("_langmem_config")
    if langmem_cfg is not None:
        try:
            additional_keys.append(
                resolve_langmem_secret(
                    langmem_cfg.llm_api_key_env,
                    langmem_cfg.llm_api_key_token_file,
                    "llm",
                )
            )
        except Exception:
            pass
    proxy = MeteringProxy(
        upstream_llm_base_url=upstream,
        upstream_embedding_base_url="",
        llm_api_key=key,
        embedding_api_key="",
        rates=_reme_rates(config),
        ledger_path=_egress_ledger_path(config, "provider_proxy"),
        limiter=bucket,
        accept_upstream_key_as_client=True,
        additional_client_api_keys=additional_keys,
        embedded=True,
    )
    return proxy


def _make_ledgermind_core_route_proxy(
    config: Mapping[str, Any], bucket: Any
) -> MeteringProxy:
    """Build the embedded gateway route proxy for LedgerMind core calls.

    The core subprocess resolves its own generation credential from
    the resolved template's refs; the host resolves the same refs so
    the proxy can authenticate core requests and forward with the
    real upstream key. Money metering for the core stays in
    ``model_tasks`` (the proxy ledger is informational only).
    """

    resolved = config["_ledgermind_config"]
    try:
        key = resolve_secret(
            resolved.generation_api_key_env,
            resolved.generation_api_key_token_file,
            "ledgermind generation",
        )
    except Exception as exc:
        raise SessionActionError(
            "provider egress proxy: cannot resolve LedgerMind generation "
            f"key for the core proxy: {exc}"
        ) from exc
    proxy = MeteringProxy(
        upstream_llm_base_url=str(resolved.generation_base_url).rstrip("/"),
        upstream_embedding_base_url="",
        llm_api_key=key,
        embedding_api_key="",
        rates=_reme_rates(config),
        ledger_path=_egress_ledger_path(config, "ledgermind_core_proxy"),
        client_api_key=key,
        limiter=bucket,
        accept_upstream_key_as_client=True,
        embedded=True,
        reasoning_effort=config.get("memory_reasoning_effort"),
        reasoning_style=reasoning_style(str(resolved.generation_base_url)),
        # Shared-quota 429s are the benchmark's, not the product's.
        retry_rate_limited=True,
    )
    return proxy


def _make_mem0_route_proxy(config: Mapping[str, Any], bucket: Any) -> MeteringProxy:
    """Build the embedded gateway route proxy for mem0 extraction calls.

    mem0 gets its own route (instead of sharing the agent/judge runner
    route) so the one provider.json ``memory_reasoning_effort`` can be
    applied to its LLM calls exactly as on every other memory arm.
    Money still settles through the runner guard/gate as before.
    """

    mem0_cfg = config["_mem0_config"]
    try:
        key = resolve_secret(
            mem0_cfg.llm_api_key_env, mem0_cfg.llm_api_key_token_file, "llm"
        )
    except Exception as exc:
        raise SessionActionError(
            f"provider egress proxy: cannot resolve the mem0 llm key: {exc}"
        ) from exc
    upstream = str(mem0_cfg.llm_base_url).rstrip("/")
    return MeteringProxy(
        upstream_llm_base_url=upstream,
        upstream_embedding_base_url="",
        llm_api_key=key,
        embedding_api_key="",
        rates=_reme_rates(config),
        ledger_path=_egress_ledger_path(config, "mem0_proxy"),
        client_api_key=key,
        limiter=bucket,
        accept_upstream_key_as_client=True,
        embedded=True,
        reasoning_effort=config.get("memory_reasoning_effort"),
        reasoning_style=reasoning_style(upstream),
        # Shared-quota 429s are the benchmark's, not the product's.
        retry_rate_limited=True,
    )


def _apply_provider_egress_routing(
    config: dict[str, Any],
    gateway: GatewayProxy,
    core_routed: bool,
) -> None:
    """Point in-process provider clients at the single gateway.

    Mutates the per-run ``config`` copy: the runner ``base_url`` (agent
    + judge clients) goes to the gateway ``/runner/`` route; the frozen
    resolved mem0 ``llm_base_url`` goes to its own ``/mem0/`` route when
    registered (otherwise ``/runner/``), so ``memory_reasoning_effort``
    applies to mem0 extraction; the frozen resolved langmem
    ``llm_base_url`` goes to ``/runner/`` (the runner route proxy accepts
    the langmem key via ``additional_client_api_keys``); the frozen
    resolved LedgerMind ``generation_base_url`` goes to
    ``/ledgermind-core/`` when routed. Embedding endpoints (mem0
    embedder, LedgerMind embedding/reranker) are untouched, and the ReMe
    resolved config keeps the original provider upstream (ReMe services
    talk to their per-shard gateway routes with host.docker.internal
    URLs).
    """

    runner_url = gateway.host_route_url("runner")
    if config.get("base_url"):
        config["base_url"] = runner_url
    mem0_cfg = config.get("_mem0_config")
    if mem0_cfg is not None:
        routes = getattr(gateway, "routes", None) or {}
        mem0_url = gateway.host_route_url("mem0") if "mem0" in routes else runner_url
        config["_mem0_config"] = dataclasses.replace(mem0_cfg, llm_base_url=mem0_url)
    langmem_cfg = config.get("_langmem_config")
    if langmem_cfg is not None:
        config["_langmem_config"] = dataclasses.replace(
            langmem_cfg, llm_base_url=runner_url
        )
    if core_routed:
        lm_cfg = config.get("_ledgermind_config")
        if lm_cfg is not None:
            config["_ledgermind_config"] = dataclasses.replace(
                lm_cfg, generation_base_url=gateway.host_route_url("ledgermind-core")
            )


def _make_judge_client(
    config: Mapping[str, Any],
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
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
    return make_live_semantic_judge(
        config, guard, generation_gate, quota_limiter=quota_limiter
    )


def run_arm(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    if arm == "ledgermind":
        # Ledgermind always runs the family path (one continuous
        # session/space per scenario), regardless of workers/shards:
        # workers=1 is the same path on a single pool thread and
        # effective shards derive from workers (1 when workers=1).
        # The legacy per-probe re-seed path is gone.
        return _run_ledgermind_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "mem0_oss":
        # Mem0 always runs the continuous family path (one memory per
        # scenario; probes only read), regardless of workers: workers=1
        # is the same path on a single pool thread. The legacy per-probe
        # full-prefix re-ingest path is gone.
        return _run_mem0_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
        )
    if arm == "reme":
        return _run_reme_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "hindsight":
        return _run_hindsight_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "letta":
        return _run_letta_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "cognee":
        return _run_cognee_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "claude_mem":
        return _run_claude_mem_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "memobase":
        # One local Memobase server; one Memobase user per family.
        return _run_memobase_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "honcho":
        return _run_honcho_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "graphiti":
        return _run_graphiti_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "supermemory":
        return _run_supermemory_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "langmem":
        # One continuous LangMem store per scenario family; probes only read.
        return _run_langmem_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
        )
    if _workers_of(config) > 1:
        return _run_arm_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate=generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
    provider = create_chat_provider(
        dict(config),
        guard=guard,
        mock_reject_probe_ids=set(config["mock_reject_probe_ids"]),
        quota_limiter=limiter,
        generation_semaphore=(
            generation_gate.semaphore if generation_gate is not None else None
        ),
    )
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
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
        arm=arm,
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
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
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
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "mem0_oss":
        return _run_mem0_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
        )
    if arm == "reme":
        return _run_reme_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "hindsight":
        return _run_hindsight_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "letta":
        return _run_letta_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "cognee":
        return _run_cognee_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "claude_mem":
        return _run_claude_mem_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "memobase":
        # One local Memobase server; one Memobase user per family.
        return _run_memobase_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "honcho":
        return _run_honcho_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "graphiti":
        return _run_graphiti_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "supermemory":
        return _run_supermemory_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
            gateway=gateway,
        )
    if arm == "langmem":
        # One continuous LangMem store per scenario family; probes only read.
        return _run_langmem_family_parallel(
            config,
            arm,
            jobs,
            hashes,
            derived,
            guard,
            generation_gate,
            quota_limiter=quota_limiter,
            proxy_limiter=proxy_limiter,
        )
    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )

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
        arm=arm,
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
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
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
    # Always the family path: effective shards derive from workers
    # (explicit ledgermind_shards in a config overrides).
    declared_shards = _ledgermind_shards_of(config) or 1
    assignment = _assign_ledgermind_families(families, declared_shards)
    shards_eff = len(assignment)
    shard_resolved = _ledgermind_shard_resolved(
        config.get("_ledgermind_config"), shards_eff
    )
    arm_token = uuid.uuid4().hex[:8]

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    ledgermind_run_counter: dict[str, Any] = {"rounds": 0}
    ledgermind_run_lock = threading.Lock()
    # Muse money telescope: every shard Core generation call egresses
    # through the ONE gateway ledgermind-core route proxy. Pin baseline0
    # BEFORE the first shard server starts — the driver capability
    # probes inside start() already spend through that route, and the
    # settled total must include them (Hindsight proxy_baseline0
    # pattern). Offline contours have no gateway: backends then settle
    # against a server-attached fake proxy or not at all.
    core_proxy: Any = None
    core_baseline0: dict[str, Any] = {}
    if gateway is not None:
        routes_obj = getattr(gateway, "routes", None)
        route_map = routes_obj() if callable(routes_obj) else routes_obj
        if isinstance(route_map, Mapping):
            core_proxy = route_map.get("ledgermind-core")
    if core_proxy is not None:
        snapshot_fn = getattr(core_proxy, "snapshot", None)
        if callable(snapshot_fn):
            try:
                core_baseline0 = dict(snapshot_fn() or {})
            except Exception:
                core_baseline0 = {}
        if core_baseline0:
            ledgermind_run_counter["ledgermind_core_proxy_baseline0"] = dict(
                core_baseline0
            )
            ledgermind_run_counter["ledgermind_core_proxy_baseline"] = dict(
                core_baseline0
            )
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
                    # Stats after close(): close() drains the telemetry
                    # tail (jev) into the backend totals first.
                    backend.close()
                    try:
                        stats: Any = backend.stats()
                    except Exception:
                        stats = None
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
                    backend.close()
                    try:
                        stats = backend.stats()
                    except Exception:
                        stats = None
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
                    backend.close()
                    stats = backend.stats()
                    prior += int(stats.get("rounds_submitted") or 0)
                    out[index] = (
                        _attach_hook_events(
                            _provider_error_trace(job, arm, exc), dispatcher
                        ),
                        list(provider.records[calls_start:]),
                        stats,
                    )
                    continue
                backend.close()
                stats = backend.stats()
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
            if core_proxy is not None:
                # One shared core route proxy object on every shard
                # server; backends telescope snapshot deltas against it
                # (the run_counter baseline partitions the total).
                try:
                    server.proxy = core_proxy
                    server.proxy_baseline0 = dict(core_baseline0)
                except (AttributeError, TypeError):
                    pass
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
        # Arm-end telescoping reconciliation: settled run-wide core
        # LLM totals must equal final route snapshot minus baseline0.
        # On mismatch, every probe row flips metering_complete to
        # False (aggregate then downgrades the money status loudly).
        # Offline contours may carry the proxy on a shard server (test
        # fakes) instead of the gateway.
        reconcile_proxy = core_proxy
        if reconcile_proxy is None:
            for shard_server in shard_servers:
                reconcile_proxy = getattr(shard_server, "proxy", None) or getattr(
                    shard_server, "core_proxy", None
                )
                if reconcile_proxy is not None:
                    break
        _stamp_route_failure_counts(
            results,
            _route_failure_counts(
                reconcile_proxy,
                ledgermind_run_counter.get("ledgermind_core_proxy_baseline0"),
            ),
        )
        if (
            _ledgermind_telescope_reconciles(reconcile_proxy, ledgermind_run_counter)
            is False
        ):
            for _trace, _calls, row in results.values():
                if isinstance(row, dict):
                    row["metering_complete"] = False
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
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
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

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
    # Counting-only extraction gate: meters mem0 extraction calls/
    # tokens/USD (guard reserve + settle, usage sink) without any
    # concurrency cap — workers remain the sole parallelism limiter.
    # Its limiter is the resolved run limiter (the shared global bucket
    # in-process, or the disabled no-op when live egress is routed
    # through the network proxies — mem0 LLM base_url then points at
    # the runner proxy and the proxy bucket enforces RPM/TPM while
    # this gate keeps metering/settle exactly as before).
    extraction_gate = (
        generation_gate
        if generation_gate is not None
        else make_generation_gate(config, guard, unlimited=True, limiter=limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )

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
                generation_gate=extraction_gate,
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
        config, arm, jobs, hashes, derived, guard, extraction_gate, results
    )


def _make_langmem_backend(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    run_counter: dict[str, int],
    run_lock: threading.Lock | None = None,
    generation_gate: GenerationGate | None = None,
) -> LangMemBackend:
    return LangMemBackend(
        config["_langmem_config"],
        scenario_id=str(scenario_id),
        budget_tokens=MEMORY_ARM_INJECTION_BUDGET,
        engine_factory=config.get("_langmem_engine_factory"),
        run_counter=run_counter,
        run_lock=run_lock,
        generation_gate=generation_gate,
    )


def _langmem_expected_calls(families: list[dict[str, Any]]) -> int:
    """Offline count of manager invokes for the continuous LangMem plan."""

    return sum(
        langmem_expected_manager_calls(entry["segments"])
        for family in families
        for entry in family["entries"]
    )


def _update_langmem_manifest_families(
    config: Any, families: list[dict[str, Any]], *, expected_calls: int
) -> None:
    """Record the continuous family plan in ``config["langmem"]["continuous"]``."""

    block = config.get("langmem") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    block["continuous"] = {
        "mode": "family",
        "scope": "one InMemoryStore per scenario_id, namespace ('memories',)",
        "probe_read_path": "store_search_only",
        "part2_format": "clean_split",
        "turn_unit": "one manager invoke per planner record",
        "expected_manager_calls": int(expected_calls),
        "calls_per_invoke_reserve": LANGMEM_CALLS_PER_INVOKE_RESERVE,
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


def _aggregate_langmem_stats(
    config: Mapping[str, Any], arm_memory_stats: list[dict[str, Any]]
) -> dict[str, Any]:
    resolved = config["_langmem_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    # Complete only when every family's metering is complete (same
    # fail-closed shape as the cognee/hindsight aggregates); a family
    # row without the flag counts as incomplete.
    metering_complete = bool(arm_memory_stats) and all(
        bool(row.get("metering_complete")) for row in arm_memory_stats
    )
    return {
        "manager_calls": total("manager_calls"),
        "retried_manager_calls": total("retried_manager_calls"),
        "search_calls": total("search_calls"),
        "retried_search_calls": total("retried_search_calls"),
        "records_submitted": total("records_submitted"),
        "empty_records": total("empty_records"),
        "messages_fed": total("messages_fed"),
        "tool_calls_fed": total("tool_calls_fed"),
        "tool_results_fed": total("tool_results_fed"),
        "system_dropped": total("system_dropped"),
        "tool_results_without_id": total("tool_results_without_id"),
        "fed_benchmark_tokens": total("fed_benchmark_tokens"),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": sum(
            float(row.get("extraction_cost_usd") or 0.0) for row in arm_memory_stats
        ),
        "failed_generations": total("failed_generations"),
        "unparsed_generations": total("unparsed_generations"),
        "metering_complete": metering_complete,
        "caps": {
            "max_manager_calls_per_family": resolved.max_manager_calls_per_family,
            "max_manager_calls_per_run": resolved.max_manager_calls_per_run,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "status": "metered_generation_gate",
    }


def _run_langmem_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
) -> dict[str, Any]:
    """Continuous family LangMem execution (one store + manager per scenario).

    Same family contract as mem0: stage records are submitted once
    (clean-split part 2) through ``ingest_rounds``, whose return is the
    barrier (every manager invoke and its store writes finished), and
    the probe only reads via ``recall`` (``store.search``). An ingest
    failure poisons the rest of the family; a search failure marks only
    that probe. Manager generations are metered through a counting-only
    gate on the arm guard, exactly like mem0 extraction.
    """

    workers = _workers_of(config)
    families = _scenario_families(jobs, part2_full_round=False)
    expected_calls = _langmem_expected_calls(families)
    run_counter: dict[str, int] = {"manager_calls": 0}
    run_lock = threading.Lock()

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
    manager_gate = (
        generation_gate
        if generation_gate is not None
        else make_generation_gate(config, guard, unlimited=True, limiter=limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )

    def stage_row(
        backend: LangMemBackend, before: dict[str, Any], job: Mapping[str, Any]
    ) -> dict[str, Any]:
        row = backend.stats_delta(before)
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        family: dict[str, Any], backend: LangMemBackend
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
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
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
    prepared: dict[str, LangMemBackend] = {}
    try:
        # Fail-fast prepare: config/package/embedder-dimension failures
        # abort the run instead of producing per-probe memory_error rows.
        for family in families:
            backend = _make_langmem_backend(
                config,
                str(family["scenario_id"]),
                run_counter=run_counter,
                run_lock=run_lock,
                generation_gate=manager_gate,
            )
            backend.prepare()
            prepared[str(family["scenario_id"])] = backend
        _update_langmem_manifest_families(
            config, families, expected_calls=expected_calls
        )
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
        config, arm, jobs, hashes, derived, guard, manager_gate, results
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
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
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

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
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
                limiter=proxy_limiter if proxy_limiter is not None else limiter,
                gateway=gateway,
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


def _cognee_recall(backend: Any, query: str, probe_id: str) -> Any:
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


# ---------------------------------------------------------------------------
# Graphiti arm (graphiti-core + its MCP server's own setup; see
# harness/graphiti_backend.py for what is the developer's and why)
# ---------------------------------------------------------------------------


def _load_graphiti_overlay(
    config: dict[str, Any], overlay: Mapping[str, Any], path: str | Path
) -> None:
    """Resolve ``graphiti_file`` from the scenario overlay (sidecar pattern).

    Secret values are never stored: only env names / token-file refs.
    ``llm.model``/``llm.base_url`` null resolve to the run's provider
    model and endpoint as loaded here, before live egress routing
    rewrites ``base_url`` to the runner route.
    """

    config["graphiti_file"] = overlay.get("graphiti_file")
    config["graphiti_file_sha256"] = ""
    config["graphiti_config_digest"] = ""
    config["graphiti"] = {}
    config.pop("_graphiti_config", None)
    ref = config["graphiti_file"]
    if ref is None:
        return
    if not isinstance(ref, str) or not ref.strip():
        raise SessionActionError("graphiti_file must be a non-empty string")
    graphiti_path = _resolve_sidecar_file(ref, path, "graphiti_file")
    resolved = validate_graphiti_config(
        load_json(graphiti_path),
        run_base_url=str(config.get("base_url") or "") or None,
        run_model=str(config.get("model") or "") or None,
    )
    config["_graphiti_config"] = resolved
    config["graphiti_file_sha256"] = digest_file(graphiti_path)
    config["graphiti_config_digest"] = digest_json(resolved.redacted_dict())
    config["graphiti"] = {
        "render_deviation": GRAPHITI_RENDER_DEVIATION,
        "ingest_format": GRAPHITI_INGEST_FORMAT,
        "graphiti_core": GRAPHITI_CORE_VERSION,
        "mcp_server": {
            "version": GRAPHITI_MCP_VERSION,
            "commit": resolved.mcp_commit,
            "file_sha256": dict(sorted(resolved.mcp_file_sha256.items())),
        },
        "database": {"provider": "falkordb", "image": resolved.image_ref},
        "probe_read_path": "search_memory_facts+search_nodes (mcp tool defaults)",
        "part2_format": "clean_split",
        "topology": "one_graph_per_family",
        "metering": {
            "status": "metered_proxy",
            "llm_model": resolved.llm_model,
            "embedding_model": resolved.embedding_model,
            "embedding_dimensions": resolved.embedding_dimensions,
            "rates_usd_per_million": _cognee_rates(config),
            "embedding_cost_usd_per_million": 0.0,
        },
        "deviations": [
            "no MCP transport and no agent-chosen add_memory calls: the harness "
            "replays every recorded round as one add_memory-equivalent episode "
            "(source=message, 'user: ...'/'assistant: ...' lines, real round "
            "time as reference_time), sequential per group like the server queue",
            "tool calls and tool results are not fed (not conversation messages; "
            "no Graphiti integration feeds raw tool output)",
            "entity types = the ten shipped in the server's config/config.yaml, "
            "built by the server's build_entity_types; no edge types (none shipped)",
            "LLM/embedder/cross-encoder clients built by the server's own "
            "factories; an OpenAI-compatible non-OpenAI endpoint selects "
            "OpenAIGenericClient (structured_output_mode json_schema), as in the server",
            "cross-encoder: CrossEncoderFactory with provider=openai returns "
            "OpenAIRerankerClient (base_url = the family metering proxy; core "
            "default model gpt-4.1-mini, pinned here to the run model); it is "
            "never called on the RRF paths used (add_episode candidate search, "
            "search/search_nodes), so no reranker calls are made and no BGE "
            "weights are downloaded; startup asserts this client type",
            "probe read = search_memory_facts (EDGE_HYBRID_SEARCH_RRF, max_facts 10) "
            "then search_nodes (NODE_HYBRID_SEARCH_RRF, max_nodes 10, no "
            "node-label/type filter set), rendered per item in graphiti-core's "
            "key layout (FACT fact/valid_at/invalid_at lines, then ENTITY "
            "entity_name/summary lines; FACTS/ENTITIES preamble only — no "
            "EPISODES/COMMUNITIES sections, no core section headers), injected "
            "whole in rank order with no benchmark injection cap (the "
            "canonical runner passes budget_tokens=None, so "
            "pack_complete_context keeps every returned item; the MCP "
            "defaults max_facts=10/max_nodes=10 are the only limits)",
            "communities: not built (MCP add_memory default update_communities=false; "
            "the server's search tools never read communities)",
            "embeddings via the family metering route to the local Nemotron "
            "(openai_compatible, 2048d); proxy normalizes encoding_format to float",
            "one FalkorDB graph per family (Graphiti FalkorDB group_id = graph)",
        ],
    }


def _graphiti_planned_episodes(jobs: list[dict[str, Any]]) -> int:
    families = _scenario_families(jobs, part2_full_round=False)
    return sum(
        len(entry["segments"]) for family in families for entry in family["entries"]
    )


def _graphiti_route_name(scenario_id: str) -> str:
    return "graphiti-" + re.sub(r"[^A-Za-z0-9_-]+", "_", str(scenario_id))


def _make_graphiti_family_meter(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    llm_key: str,
    embedding_key: str,
    limiter: Any | None,
    gateway: Any | None,
) -> MeteringProxy:
    """One metering proxy per family (exact per-family accounting)."""

    resolved = config["_graphiti_config"]
    route = _graphiti_route_name(scenario_id)
    kwargs: dict[str, Any] = {
        "upstream_llm_base_url": resolved.llm_base_url,
        "upstream_embedding_base_url": resolved.embedding_base_url,
        "llm_api_key": llm_key,
        "embedding_api_key": embedding_key,
        "rates": _cognee_rates(config),
        "ledger_path": _egress_ledger_path(config, route),
        "limiter": limiter,
        "embedded": gateway is not None,
        # graphiti-core's OpenAIEmbedder uses the OpenAI SDK default
        # (base64); the local Nemotron endpoint accepts float only.
        "normalize_embedding_encoding_format": True,
        "reasoning_effort": config.get("memory_reasoning_effort"),
        "reasoning_style": reasoning_style(resolved.llm_base_url),
        # Shared-quota 429s are the benchmark's, not the product's.
        "retry_rate_limited": True,
    }
    proxy = MeteringProxy(**kwargs)
    if gateway is not None:
        gateway.register_route(route, proxy)
    else:
        proxy.start()
    return proxy


def _aggregate_graphiti_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_graphiti_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    family_errors = [
        {
            "scenario_id": str(row.get("scenario_id") or row.get("probe_id") or ""),
            "error": str(row["error"]),
        }
        for row in arm_memory_stats
        if row.get("error")
    ]
    return {
        "episodes": total("episodes"),
        "empty_records": total("empty_records"),
        "rounds": total("rounds"),
        "messages": total("messages"),
        "dialogue_turns": total("dialogue_turns"),
        "tool_messages_skipped": total("tool_messages_skipped"),
        "logical_reference_times": total("logical_reference_times"),
        "nodes_written": total("nodes_written"),
        "edges_written": total("edges_written"),
        "community_builds": total("community_builds"),
        "search_calls": total("search_calls"),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": total_cost("extraction_cost_usd"),
        "embedding_calls": total("embedding_calls"),
        "embedding_tokens": total("embedding_tokens"),
        "embedding_cost_usd": 0.0,
        "mcp_tool_calls": 0,
        "metering_complete": all(
            bool(row.get("metering_complete")) for row in arm_memory_stats
        ),
        "family_errors": family_errors,
        "caps": {
            "max_episodes_per_family": resolved.max_episodes_per_family,
            "max_episodes_per_run": resolved.max_episodes_per_run,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "status": "metered_proxy",
    }


def _run_graphiti_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Continuous family Graphiti execution (one graph per scenario).

    Same shape and failure semantics as the mem0 family path: stage
    segments are written once through ``ingest_rounds`` (its return is
    the stage barrier), the probe only reads through ``recall``; an
    ingest failure poisons the rest of the family, a search failure
    marks only that probe ``memory_error``, agent ``ProviderError``
    never poisons. Each family owns one metering proxy (gateway route
    ``graphiti-<scenario>`` in live mode, sharing the run's egress
    bucket) so its LLM/embedding spend settles exactly into the guard.
    """

    resolved = config["_graphiti_config"]
    workers = _workers_of(config)
    families = _scenario_families(jobs, part2_full_round=False)
    run_counter: dict[str, int] = {"episodes": 0}
    run_lock = threading.Lock()
    run_token = uuid.uuid4().hex[:8]
    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
    meter_limiter = proxy_limiter if proxy_limiter is not None else limiter
    test_factory = config.get("_graphiti_client_factory")
    test_meter_factory = config.get("_graphiti_meter_factory")
    secrets: tuple[str, str] | None = None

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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )

    def make_backend(scenario_id: str) -> tuple[GraphitiBackend, Any]:
        nonlocal secrets
        meter: Any = None
        if test_meter_factory is not None:
            meter = test_meter_factory(scenario_id)
        if test_factory is not None:
            factory = test_factory
        else:
            if secrets is None:
                secrets = resolve_graphiti_secrets(resolved)
            llm_key, embedding_key = secrets
            meter = _make_graphiti_family_meter(
                config,
                scenario_id,
                llm_key=llm_key,
                embedding_key=embedding_key,
                limiter=meter_limiter,
                gateway=gateway,
            )
            base_url = str(meter.host_base_url)
            factory = make_live_client_factory(
                llm_base_url=base_url,
                embedding_base_url=base_url,
                api_key=str(meter.client_api_key),
            )
        backend = GraphitiBackend(
            resolved,
            scenario_id=scenario_id,
            budget_tokens=MEMORY_ARM_INJECTION_BUDGET,
            run_token=run_token,
            run_counter=run_counter,
            run_lock=run_lock,
            guard=guard,
            meter=meter,
            client_factory=factory,
        )
        return backend, meter

    def stage_row(
        backend: GraphitiBackend, before: dict[str, Any], job: Mapping[str, Any]
    ) -> dict[str, Any]:
        row = backend.stats_delta(before)
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        family: dict[str, Any], backend: GraphitiBackend
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        scenario_id = str(family["scenario_id"])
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
                    if isinstance(poison_exc, ContextOverflow):
                        trace = _empty_overflow_trace(job, arm, poison_exc)
                    else:
                        assert isinstance(poison_exc, MemoryBackendError)
                        trace = _memory_error_trace(job, arm, poison_exc)
                    out[index] = (_attach_hook_events(trace, dispatcher), [], None)
                    continue
                before = backend.stats()
                try:
                    backend.ingest_rounds(entry["segments"])
                except (MemoryBackendError, ContextOverflow) as exc:
                    trace = (
                        _empty_overflow_trace(job, arm, exc)
                        if isinstance(exc, ContextOverflow)
                        else _memory_error_trace(job, arm, exc)
                    )
                    out[index] = (
                        _attach_hook_events(trace, dispatcher),
                        [],
                        stage_row(backend, before, job),
                    )
                    poison_exc = exc
                    continue
                try:
                    memory = backend.recall(query)
                except (MemoryBackendError, ContextOverflow) as exc:
                    trace = (
                        _empty_overflow_trace(job, arm, exc)
                        if isinstance(exc, ContextOverflow)
                        else _memory_error_trace(job, arm, exc)
                    )
                    out[index] = (
                        _attach_hook_events(trace, dispatcher),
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
    prepared: dict[str, GraphitiBackend] = {}
    meters: list[Any] = []
    try:
        # Fail-fast prepare: every family's client (pinned MCP checkout
        # check, graphiti-core version, FalkorDB indices) starts before
        # the pool, so setup failures abort the run.
        for family in families:
            scenario_id = str(family["scenario_id"])
            backend, meter = make_backend(scenario_id)
            if meter is not None:
                meters.append(meter)
            backend.prepare()
            prepared[scenario_id] = backend
        if isinstance(config.get("graphiti"), dict):
            config["graphiti"]["continuous"] = {  # type: ignore[index]
                "families": [str(family["scenario_id"]) for family in families],
                "episodes_planned": _graphiti_planned_episodes(jobs),
                "run_token": run_token,
            }
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [
                pool.submit(
                    process_family, family, prepared.pop(str(family["scenario_id"]))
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
        for meter in meters:
            stop = getattr(meter, "stop", None)
            if callable(stop) and gateway is None:
                try:
                    stop()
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


# ---------------------------------------------------------------------------
# claude-mem arm (thedotmack/claude-mem, its own Codex hooks and local
# worker; see harness/claude_mem_backend.py for what is the developer's)
# ---------------------------------------------------------------------------


def _load_claude_mem_overlay(
    config: dict[str, Any], overlay: Mapping[str, Any], path: str | Path
) -> None:
    """Resolve ``claude_mem_file`` from the scenario overlay (sidecar pattern).

    Secret values are never stored: only env names / token-file refs.
    ``llm.model``/``llm.base_url`` null resolve to the run's provider
    model and endpoint as loaded here, before live egress routing
    rewrites ``base_url`` to the runner route.
    """

    config["claude_mem_file"] = overlay.get("claude_mem_file")
    config["claude_mem_file_sha256"] = ""
    config["claude_mem_config_digest"] = ""
    config["claude_mem"] = {}
    config.pop("_claude_mem_config", None)
    ref = config["claude_mem_file"]
    if ref is None:
        return
    if not isinstance(ref, str) or not ref.strip():
        raise SessionActionError("claude_mem_file must be a non-empty string")
    cm_path = _resolve_sidecar_file(ref, path, "claude_mem_file")
    resolved = validate_claude_mem_config(
        load_json(cm_path),
        run_base_url=str(config.get("base_url") or "") or None,
        run_model=str(config.get("model") or "") or None,
    )
    config["_claude_mem_config"] = resolved
    config["claude_mem_file_sha256"] = digest_file(cm_path)
    config["claude_mem_config_digest"] = digest_json(resolved.redacted_dict())
    config["claude_mem"] = {
        "render_deviation": CLAUDE_MEM_RENDER_DEVIATION,
        "ingest_format": CLAUDE_MEM_INGEST_FORMAT,
        "package": {
            "name": "claude-mem",
            "version": CLAUDE_MEM_VERSION,
            "source": "npm",
            "license": resolved.license,
            "tarball_sha256": resolved.tarball_sha256,
            "file_sha256": dict(sorted(resolved.file_sha256.items())),
        },
        "integration": "codex hooks (plugin/hooks/codex-hooks.json)",
        "probe_read_path": "SessionStart additionalContext of a fresh Codex session",
        "agent_tools": None,
        "chroma_enabled": resolved.chroma_enabled,
        "part2_format": "clean_split",
        "topology": "one_worker_and_data_dir_per_family",
        "settings": dict(sorted(resolved.settings.items())),
        "metering": {
            "status": "metered_proxy",
            "llm_model": resolved.llm_model,
            "rates_usd_per_million": _cognee_rates(config),
        },
        "deviations": [
            "replay of the recorded session through the shipped Codex hooks: "
            "SessionStart(startup) once per family session, UserPromptSubmit per "
            "user message, PostToolUse per recorded tool call paired with its "
            "recorded result (Hermes tool names verbatim), Stop with the "
            "assistant's final text at each turn end; PreToolUse (file-context) "
            "is not fired (it only injects file history into a live agent)",
            "hooks accept no timestamps: claude-mem stamps events with its own "
            "clock, so dates in its context index are run-time dates",
            "hook command = the final line of the registered command (node "
            "scripts/bun-runner.js scripts/worker-service.cjs hook codex <event>); "
            "the registered /bin/sh wrapper only locates the plugin under ~/.claude",
            "probe read = SessionStart additionalContext of a fresh Codex session "
            "in the same project (read-only; checked by row counts), split into "
            "lines and injected whole as claude-mem returns it, with no "
            "benchmark injection cap (the harness keeps the newest lines "
            "only when a budget is given; the canonical runner passes "
            "budget_tokens=None, so claude-mem's own SessionStart "
            "trimming to 10,000 characters is the only limit); no "
            "UserPromptSubmit for the probe (it would store the probe question)",
            "active memory only: the plugin's MCP server (plugin/.mcp.json, "
            "scripts/mcp-server.cjs) is not offered to the probe agent; like every "
            "other arm, the agent sees only what claude-mem injects on its own",
            "Chroma on (claude-mem default; CLAUDE_MEM_CHROMA_ENABLED=true): "
            "chroma-mcp runs locally through uvx with the worker's own pins and "
            "Chroma's default local ONNX embedding model; the stage barrier also "
            "waits until Chroma has indexed every row; the uvx environment and the "
            "model are downloaded once per run into a shared cache before families "
            "start. The injected context does not read Chroma: semantic injection "
            "is off by default (CLAUDE_MEM_SEMANTIC_INJECT=false)",
            "telemetry off (DO_NOT_TRACK=1, CLAUDE_MEM_TELEMETRY=0)",
            "observer LLM = openai-compatible provider pointed at the family "
            "metering route (run model and endpoint); the route sets the run's "
            "memory_reasoning_effort; claude-mem's streaming request is refused "
            "by the meter and its own non-streaming fallback is used",
            "one local claude-mem install (HOME, data dir, worker port) per family",
        ],
    }


def _claude_mem_planned_stages(jobs: list[dict[str, Any]]) -> int:
    families = _scenario_families(jobs, part2_full_round=False)
    return sum(len(family["entries"]) for family in families)


def claude_mem_work_root(config: Mapping[str, Any]) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "claude_mem_work"


def _claude_mem_route_name(scenario_id: str) -> str:
    return "claude-mem-" + re.sub(r"[^A-Za-z0-9_-]+", "_", str(scenario_id))


def _make_claude_mem_family_meter(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    llm_key: str,
    limiter: Any | None,
    gateway: Any | None,
) -> MeteringProxy:
    """One metering proxy per family (exact per-family accounting).

    The worker only ever sees this proxy's per-start client key; the
    real upstream key stays in the proxy.
    """

    resolved = config["_claude_mem_config"]
    route = _claude_mem_route_name(scenario_id)
    proxy = MeteringProxy(
        upstream_llm_base_url=resolved.llm_base_url,
        upstream_embedding_base_url="",
        llm_api_key=llm_key,
        embedding_api_key="",
        rates=_cognee_rates(config),
        ledger_path=_egress_ledger_path(config, route),
        limiter=limiter,
        embedded=gateway is not None,
        reasoning_effort=config.get("memory_reasoning_effort"),
        reasoning_style=reasoning_style(resolved.llm_base_url),
        # Shared-quota 429s are the benchmark's, not the product's.
        retry_rate_limited=True,
    )
    if gateway is not None:
        gateway.register_route(route, proxy)
    else:
        proxy.start()
    return proxy


def _aggregate_claude_mem_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_claude_mem_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def last_per_family(key: str) -> int:
        latest: dict[str, int] = {}
        for row in arm_memory_stats:
            sid = str(row.get("scenario_id") or "")
            latest[sid] = max(latest.get(sid, 0), int(row.get(key) or 0))
        return sum(latest.values())

    family_errors = [
        {
            "scenario_id": str(row.get("scenario_id") or row.get("probe_id") or ""),
            "error": str(row["error"]),
        }
        for row in arm_memory_stats
        if row.get("error")
    ]
    return {
        "stages": total("stages"),
        "rounds": total("rounds"),
        "messages": total("messages"),
        "session_starts": total("session_starts"),
        "user_prompts": total("user_prompts"),
        "tool_uses": total("tool_uses"),
        "stops": total("stops"),
        "orphan_tool_results": total("orphan_tool_results"),
        "unanswered_tool_calls": total("unanswered_tool_calls"),
        "skipped_messages": total("skipped_messages"),
        "hook_calls": total("hook_calls"),
        "hook_failures": total("hook_failures"),
        "probe_reads": total("probe_reads"),
        "barrier_waits": total("barrier_waits"),
        "observations": last_per_family("observations"),
        "summaries": last_per_family("summaries"),
        "extraction_calls": total("observer_calls"),
        "extraction_prompt_tokens": total("observer_prompt_tokens"),
        "extraction_completion_tokens": total("observer_completion_tokens"),
        "extraction_cached_tokens": total("observer_cached_tokens"),
        "extraction_cost_usd": sum(
            float(row.get("observer_cost_usd") or 0.0) for row in arm_memory_stats
        ),
        "rejected_stream_calls": total("rejected_stream_calls"),
        "chroma_enabled": resolved.chroma_enabled,
        "chroma_waits": total("chroma_waits"),
        # Worker-side observer loss during the stages (growth is a
        # stage failure at the barrier; recorded here when zero).
        "discarded_observer_inputs": total("discarded_observer_inputs"),
        "expired_observer_inputs": total("expired_observer_inputs"),
        "abandoned_stall_sessions": total("abandoned_stall_sessions"),
        "metering_complete": all(
            bool(row.get("metering_complete")) for row in arm_memory_stats
        ),
        "family_errors": family_errors,
        "caps": {
            "max_hook_events_per_family": resolved.max_hook_events_per_family,
            "max_hook_events_per_run": resolved.max_hook_events_per_run,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "status": "metered_proxy",
    }


def _run_claude_mem_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Continuous family claude-mem execution (one install per scenario).

    Same shape and failure semantics as the other family paths: stage
    segments are replayed once through ``ingest_rounds`` (its return is
    the stage barrier), the probe only reads through ``recall``; an
    ingest failure poisons the rest of the family, a recall failure
    marks only that probe ``memory_error``, agent ``ProviderError``
    never poisons. Each family owns one metering proxy (gateway route
    ``claude-mem-<scenario>`` in live mode, sharing the run's egress
    bucket) so the observer LLM's spend settles exactly into the guard.
    """

    resolved = config["_claude_mem_config"]
    workers = _workers_of(config)
    families = _scenario_families(jobs, part2_full_round=False)
    run_counter: dict[str, int] = {"events": 0}
    run_lock = threading.Lock()
    run_token = uuid.uuid4().hex[:8]
    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
    meter_limiter = proxy_limiter if proxy_limiter is not None else limiter
    test_factory = config.get("_claude_mem_backend_factory")
    work_root = claude_mem_work_root(config) / run_token
    secret: str | None = None
    if test_factory is None:
        # Chroma's uvx environment and embedding model, once, before the
        # families start in parallel (no-op with Chroma off or cached).
        prefetch_chroma(resolved)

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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )

    def make_backend(scenario_id: str) -> tuple[Any, Any]:
        nonlocal secret
        common: dict[str, Any] = {
            "scenario_id": scenario_id,
            "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
            "run_token": run_token,
            "work_root": work_root,
            "memory_reasoning_effort": config.get("memory_reasoning_effort"),
            "run_counter": run_counter,
            "run_lock": run_lock,
            "guard": guard,
        }
        if test_factory is not None:
            backend = test_factory(resolved, **common)
            return backend, getattr(backend, "meter", None)
        if secret is None:
            secret = resolve_claude_mem_secret(resolved)
        meter = _make_claude_mem_family_meter(
            config,
            scenario_id,
            llm_key=secret,
            limiter=meter_limiter,
            gateway=gateway,
        )
        backend = ClaudeMemBackend(
            resolved,
            llm_base_url=str(meter.host_base_url),
            llm_api_key=str(meter.client_api_key),
            meter=meter,
            **common,
        )
        return backend, meter

    def stage_row(
        backend: Any, before: dict[str, Any], job: Mapping[str, Any]
    ) -> dict[str, Any]:
        row = backend.stats_delta(before)
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        family: dict[str, Any], backend: Any
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        scenario_id = str(family["scenario_id"])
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
                    if isinstance(poison_exc, ContextOverflow):
                        trace = _empty_overflow_trace(job, arm, poison_exc)
                    else:
                        assert isinstance(poison_exc, MemoryBackendError)
                        trace = _memory_error_trace(job, arm, poison_exc)
                    out[index] = (_attach_hook_events(trace, dispatcher), [], None)
                    continue
                before = backend.stats()
                try:
                    backend.ingest_rounds(entry["segments"])
                except (MemoryBackendError, ContextOverflow) as exc:
                    trace = (
                        _empty_overflow_trace(job, arm, exc)
                        if isinstance(exc, ContextOverflow)
                        else _memory_error_trace(job, arm, exc)
                    )
                    out[index] = (
                        _attach_hook_events(trace, dispatcher),
                        [],
                        stage_row(backend, before, job),
                    )
                    poison_exc = exc
                    continue
                try:
                    memory = backend.recall(query)
                except (MemoryBackendError, ContextOverflow) as exc:
                    trace = (
                        _empty_overflow_trace(job, arm, exc)
                        if isinstance(exc, ContextOverflow)
                        else _memory_error_trace(job, arm, exc)
                    )
                    out[index] = (
                        _attach_hook_events(trace, dispatcher),
                        [],
                        stage_row(backend, before, job),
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
                        stage_row(backend, before, job),
                    )
                    continue
                except MemoryBackendError as exc:
                    # A search tool's transport failed mid-probe: that
                    # probe is a memory_error, the family goes on.
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
                        ),
                        list(provider.records[calls_start:]),
                        stage_row(backend, before, job),
                    )
                    continue
                # Stage row after the probe so its search-tool calls land
                # in this probe's row.
                out[index] = (
                    result["trace"],
                    list(result["calls"]),
                    stage_row(backend, before, job),
                )
        finally:
            backend.close()
        return out

    results: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
    prepared: dict[str, Any] = {}
    meters: list[Any] = []
    try:
        # Fail-fast prepare: every family's install (pinned plugin files,
        # worker start and health, version check) comes up before the
        # pool, so setup failures abort the run before any spend.
        for family in families:
            scenario_id = str(family["scenario_id"])
            backend, meter = make_backend(scenario_id)
            if meter is not None and test_factory is None:
                meters.append(meter)
            prepared[scenario_id] = backend
            backend.prepare()
        if isinstance(config.get("claude_mem"), dict):
            config["claude_mem"]["continuous"] = {  # type: ignore[index]
                "families": [str(family["scenario_id"]) for family in families],
                "stages_planned": _claude_mem_planned_stages(jobs),
                "run_token": run_token,
            }
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [
                pool.submit(
                    process_family, family, prepared.pop(str(family["scenario_id"]))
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
        for meter in meters:
            stop = getattr(meter, "stop", None)
            if callable(stop) and gateway is None:
                try:
                    stop()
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
        config,
        arm,
        jobs,
        hashes,
        derived,
        guard,
        generation_gate,
        results,
    )


def _run_cognee_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Family-parallel cognee execution (one server, dataset per family).

    One local Cognee server (registered on the gateway as route
    ``cognee`` by the server module) serves every family
    concurrently under the single ``workers`` knob; isolation is the
    per-family dataset resolved by the plugin from the synthesized
    per-family hook env. One backend per family seeds cumulatively
    (stage barrier inside ``ingest_rounds``); probes read through
    the recall-only hook fork. Failure semantics mirror the ReMe
    arm: ingest/barrier/metering failures poison the rest of the
    family, a recall failure marks only that probe
    ``memory_error``, and agent ``ProviderError`` never poisons.
    """

    workers = _workers_of(config)
    families = _cognee_families(jobs)
    expected_captures = _cognee_expected_captures(config, families)
    run_token = uuid.uuid4().hex[:8]

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    cognee_run_counter: dict[str, Any] = {
        "rounds": 0,
        "cognee_memory_settled_usd": 0.0,
    }
    cognee_run_lock = threading.Lock()
    workdir = cognee_work_root(config, arm)
    prepared: dict[str, Any] = {}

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

    server_holder: list[Any] = []

    def process_family(
        family: dict[str, Any],
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        server = server_holder[0]
        scenario_id = str(family["scenario_id"])
        start_family = getattr(server, "start_family", None)
        if callable(start_family):
            start_family(scenario_id)
        if scenario_id in prepared:
            backend = prepared.pop(scenario_id)
        else:
            backend = _make_cognee_backend(
                config,
                scenario_id,
                server=server,
                run_counter=cognee_run_counter,
                run_lock=cognee_run_lock,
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
                    memory = _cognee_recall(backend, query, str(job["probe_id"]))
                except MemoryBackendError as exc:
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
        server = _make_cognee_server(
            config,
            run_token=run_token,
            workdir=workdir,
            limiter=proxy_limiter if proxy_limiter is not None else limiter,
            gateway=gateway,
        )
        server_holder.append(server)
        server.start()
        resolved_image_digest = str(
            getattr(config.get("_cognee_config"), "image_digest", "") or ""
        )
        _update_cognee_manifest_server(
            config,
            {
                "image_digest": str(
                    getattr(server, "image_digest", "") or resolved_image_digest
                ),
                "workdir": "cognee_work",
                "families": [str(family["scenario_id"]) for family in families],
                "rounds_planned": sum(
                    int(family["rounds_planned"]) for family in families
                ),
                "container_starts_ms": list(
                    getattr(server, "container_starts_ms", []) or []
                ),
                "api_version": str(getattr(server, "api_version", "") or ""),
            },
        )
        _update_cognee_manifest_families(
            config, families, expected_captures=expected_captures
        )
        if families:
            first_family = families[0]
            first_id = str(first_family["scenario_id"])
            start_family = getattr(server, "start_family", None)
            if callable(start_family):
                start_family(first_id)
            backend = _make_cognee_backend(
                config,
                first_id,
                server=server,
                run_counter=cognee_run_counter,
                run_lock=cognee_run_lock,
                run_token=run_token,
                guard=guard,
                workdir=workdir,
            )
            prepare = getattr(backend, "prepare", None)
            if callable(prepare):
                prepare()
            prepared[first_id] = backend
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [pool.submit(process_family, family) for family in families]
            for future in as_completed(futures):
                results.update(future.result())
        # Arm-end telescoping reconciliation: settled run-wide LLM
        # totals must equal final route snapshot minus baseline0.
        # On mismatch, every stage row flips metering_complete to
        # False (aggregate then reports metering incomplete).
        _stamp_route_failure_counts(
            results,
            _route_failure_counts(
                getattr(server, "proxy", None),
                cognee_run_counter.get("cognee_proxy_baseline0")
                or getattr(server, "proxy_baseline0", None),
            ),
        )
        if _cognee_telescope_reconciles(server, cognee_run_counter) is False:
            for _trace, _calls, row in results.values():
                if isinstance(row, dict):
                    row["metering_complete"] = False
    finally:
        for backend in prepared.values():
            try:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        prepared.clear()
        for server in server_holder:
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


def memobase_work_root(config: Mapping[str, Any]) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "memobase_work"


def _make_memobase_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    workdir: str | Path,
    limiter: Any | None = None,
    gateway: Any | None = None,
) -> Any:
    resolved = config["_memobase_config"]
    factory = config.get("_memobase_server_factory")
    if factory is not None:
        return factory(
            resolved,
            workdir=workdir,
            run_token=run_token,
            limiter=limiter,
            gateway=gateway,
        )
    return MemobaseServer(
        resolved,
        workdir=workdir,
        run_token=run_token,
        rates=_cognee_rates(config),
        limiter=limiter,
        gateway=gateway,
    )


def _make_memobase_client(config: Mapping[str, Any], server: Any) -> Any:
    """One SDK client per family (the official ``MemoBaseClient``)."""

    make_client = getattr(server, "make_client", None)
    if callable(make_client):  # test seam: fake servers hand out fakes
        return make_client()
    resolved = config["_memobase_config"]
    return SdkMemobaseClient(
        server.project_url,
        server.access_token,
        resolved.request_timeout_s,
        expected_version=resolved.sdk_version,
    )


def _memobase_expected_inserts(families: list[dict[str, Any]]) -> int:
    """Offline count of ChatBlob inserts for the continuous family plan."""

    return sum(
        memobase_expected_inserts(entry["segments"])
        for family in families
        for entry in family["entries"]
    )


def _update_memobase_manifest_families(
    config: Any,
    families: list[dict[str, Any]],
    *,
    expected_inserts: int,
    server_info: Mapping[str, Any],
) -> None:
    """Record the family plan in ``config["memobase"]["continuous"]``."""

    block = config.get("memobase") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return
    # Factual timestamp accounting over the exact segments that will be
    # fed: a message counts as passed only when it carries a numeric
    # timestamp (the same rule chat_blob_messages applies at ingest).
    passed = missing = 0
    for family in families:
        for entry in family["entries"]:
            for segment in entry["segments"]:
                _messages, counts = memobase_chat_blob_messages(
                    segment.get("messages") or ()
                )
                passed += counts.timestamps_passed
                missing += counts.timestamps_missing
    block["timestamps_passed"] = missing == 0
    block["timestamp_counts"] = {"passed": passed, "missing": missing}
    block["server"] = dict(server_info)
    block["continuous"] = {
        "mode": "family",
        "scope": "one Memobase user per scenario_id on one local server",
        "probe_read_path": "context_only",
        "part2_format": "clean_split",
        "turn_unit": "one ChatBlob insert per planner record, then one flush per stage",
        "expected_inserts": int(expected_inserts),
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


def _memobase_metering_reconciles(
    server: Any, run_counter: Mapping[str, Any]
) -> bool | None:
    """Arm-end check: every metered LLM call was settled into the guard."""

    proxy = getattr(server, "proxy", None)
    snapshot = getattr(proxy, "snapshot", None)
    if not callable(snapshot):
        return None
    final = dict(snapshot() or {})
    baseline0 = dict(getattr(server, "proxy_baseline0", {}) or {})
    metered = int(final.get("llm_calls") or 0) - int(baseline0.get("llm_calls") or 0)
    return metered == int(run_counter.get("settled_llm_calls", 0))


def _aggregate_memobase_stats(
    config: Mapping[str, Any], arm_memory_stats: list[dict[str, Any]]
) -> dict[str, Any]:
    resolved = config["_memobase_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    return {
        "inserts": total("inserts"),
        "retried_inserts": total("retried_inserts"),
        "flush_calls": total("flush_calls"),
        "context_calls": total("context_calls"),
        "retried_context_calls": total("retried_context_calls"),
        "context_clipped": total("context_clipped"),
        "records_submitted": total("records_submitted"),
        "empty_records": total("empty_records"),
        "user_messages_fed": total("user_messages_fed"),
        "assistant_messages_fed": total("assistant_messages_fed"),
        "tool_calls_dropped": total("tool_calls_dropped"),
        "tool_results_dropped": total("tool_results_dropped"),
        "system_dropped": total("system_dropped"),
        "timestamps_passed": total("timestamps_passed"),
        "timestamps_missing": total("timestamps_missing"),
        "fed_benchmark_tokens": total("fed_benchmark_tokens"),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": sum(
            float(row.get("extraction_cost_usd") or 0.0) for row in arm_memory_stats
        ),
        "embedding_calls": total("embedding_calls"),
        "embedding_tokens": total("embedding_tokens"),
        "caps": {
            "max_rounds_per_family": resolved.max_rounds_per_family,
            "max_rounds_per_run": resolved.max_rounds_per_run,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "metering_complete": all(
            row.get("metering_complete", True) is not False for row in arm_memory_stats
        ),
        "status": "metered_proxy",
    }


def _run_memobase_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Family-parallel Memobase execution (one local server, user per family).

    Same family contract as the other continuous arms: each stage's
    records go in once (clean-split part 2) through ``ingest_rounds``,
    whose return is the barrier (every insert, the buffer processing it
    triggered and the final ``flush(sync=True)`` finished, spend
    settled); the probe only reads via ``recall`` (``user.context``).
    An ingest failure poisons the rest of the family; a context failure
    marks only that probe; agent ``ProviderError`` never poisons.
    """

    workers = _workers_of(config)
    families = _scenario_families(jobs, part2_full_round=False)
    expected_inserts = _memobase_expected_inserts(families)
    run_token = uuid.uuid4().hex[:8]

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    run_counter: dict[str, Any] = {"rounds": 0}
    run_lock = threading.Lock()
    workdir = memobase_work_root(config)
    server_holder: list[Any] = []

    def stage_row(
        backend: MemobaseBackend, before: dict[str, Any], job: Mapping[str, Any]
    ) -> dict[str, Any]:
        row = backend.stats_delta(before)
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        family: dict[str, Any], backend: MemobaseBackend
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
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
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
    prepared: dict[str, MemobaseBackend] = {}
    try:
        server = _make_memobase_server(
            config,
            run_token=run_token,
            workdir=workdir,
            limiter=proxy_limiter if proxy_limiter is not None else limiter,
            gateway=gateway,
        )
        server_holder.append(server)
        server.start()
        run_counter["proxy_baseline"] = dict(
            getattr(server, "proxy_baseline0", {}) or {}
        )
        proxy = getattr(server, "proxy", None)
        proxy_snapshot = getattr(proxy, "snapshot", None)
        # Fail-fast prepare: one Memobase user per family, created before
        # any family starts, so a server/auth failure aborts the run.
        for family in families:
            scenario_id = str(family["scenario_id"])
            backend = MemobaseBackend(
                config["_memobase_config"],
                scenario_id=scenario_id,
                budget_tokens=MEMORY_ARM_INJECTION_BUDGET,
                client=_make_memobase_client(config, server),
                guard=guard,
                proxy_snapshot=proxy_snapshot if callable(proxy_snapshot) else None,
                run_counter=run_counter,
                run_lock=run_lock,
            )
            prepared[scenario_id] = backend
            backend.prepare()
        _update_memobase_manifest_families(
            config,
            families,
            expected_inserts=expected_inserts,
            server_info={
                "api_version": str(getattr(server, "api_version", "") or ""),
                "container_starts_ms": list(
                    getattr(server, "container_starts_ms", []) or []
                ),
                "reasoning_effort_applied": bool(
                    getattr(server, "reasoning_effort_applied", False)
                ),
                "workdir": "memobase_work",
            },
        )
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
        if _memobase_metering_reconciles(server, run_counter) is False:
            for _trace, _calls, row in results.values():
                if isinstance(row, dict):
                    row["metering_complete"] = False
    finally:
        for backend in prepared.values():
            try:
                backend.close()
            except Exception:
                pass
        prepared.clear()
        for server in server_holder:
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


def _honcho_recall(backend: Any, query: str, probe_id: str) -> Any:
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


def _run_honcho_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Family-parallel honcho execution (one server, workspace per family).

    One local Honcho deployment (registered on the gateway as route
    ``honcho`` by the server module) serves every family
    concurrently under the single ``workers`` knob; isolation is the
    per-family workspace written into each family's plugin config. One backend per family seeds cumulatively
    (stage barrier inside ``ingest_rounds``); probes read through
    the recall-only hook fork. Failure semantics mirror the ReMe
    arm: ingest/barrier/metering failures poison the rest of the
    family, a recall failure marks only that probe
    ``memory_error``, and agent ``ProviderError`` never poisons.
    """

    workers = _workers_of(config)
    families = _honcho_families(jobs)
    expected_captures = _honcho_expected_captures(config, families)
    run_token = uuid.uuid4().hex[:8]

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    honcho_run_counter: dict[str, Any] = {
        "rounds": 0,
        "honcho_memory_settled_usd": 0.0,
    }
    honcho_run_lock = threading.Lock()
    workdir = honcho_work_root(config, arm)
    prepared: dict[str, Any] = {}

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

    server_holder: list[Any] = []

    def process_family(
        family: dict[str, Any],
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        server = server_holder[0]
        scenario_id = str(family["scenario_id"])
        start_family = getattr(server, "start_family", None)
        if callable(start_family):
            start_family(scenario_id)
        if scenario_id in prepared:
            backend = prepared.pop(scenario_id)
        else:
            backend = _make_honcho_backend(
                config,
                scenario_id,
                server=server,
                run_counter=honcho_run_counter,
                run_lock=honcho_run_lock,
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
                    memory = _honcho_recall(backend, query, str(job["probe_id"]))
                except MemoryBackendError as exc:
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
        server = _make_honcho_server(
            config,
            run_token=run_token,
            workdir=workdir,
            limiter=proxy_limiter if proxy_limiter is not None else limiter,
            gateway=gateway,
        )
        server_holder.append(server)
        server.start()
        resolved_image_digest = str(
            getattr(config.get("_honcho_config"), "image_digest", "") or ""
        )
        _update_honcho_manifest_server(
            config,
            {
                "image_digest": str(
                    getattr(server, "image_digest", "") or resolved_image_digest
                ),
                "workdir": "honcho_work",
                "database_image": str(
                    getattr(config.get("_honcho_config"), "database_image_ref", "")
                    or ""
                ),
                "cache_image": str(
                    getattr(config.get("_honcho_config"), "cache_image_ref", "") or ""
                ),
                "families": [str(family["scenario_id"]) for family in families],
                "rounds_planned": sum(
                    int(family["rounds_planned"]) for family in families
                ),
                "container_starts_ms": list(
                    getattr(server, "container_starts_ms", []) or []
                ),
                "api_version": str(getattr(server, "api_version", "") or ""),
            },
        )
        _update_honcho_manifest_families(
            config, families, expected_captures=expected_captures
        )
        if families:
            first_family = families[0]
            first_id = str(first_family["scenario_id"])
            start_family = getattr(server, "start_family", None)
            if callable(start_family):
                start_family(first_id)
            backend = _make_honcho_backend(
                config,
                first_id,
                server=server,
                run_counter=honcho_run_counter,
                run_lock=honcho_run_lock,
                run_token=run_token,
                guard=guard,
                workdir=workdir,
            )
            prepare = getattr(backend, "prepare", None)
            if callable(prepare):
                prepare()
            prepared[first_id] = backend
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [pool.submit(process_family, family) for family in families]
            for future in as_completed(futures):
                results.update(future.result())
        # Arm-end telescoping reconciliation: settled run-wide LLM
        # totals must equal final route snapshot minus baseline0.
        # On mismatch, every stage row flips metering_complete to
        # False (aggregate then reports metering incomplete).
        if _honcho_telescope_reconciles(server, honcho_run_counter) is False:
            for _trace, _calls, row in results.values():
                if isinstance(row, dict):
                    row["metering_complete"] = False
    finally:
        for backend in prepared.values():
            try:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        prepared.clear()
        for server in server_holder:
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


def _hindsight_recall(backend: Any, query: str, probe_id: str) -> Any:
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


def _run_hindsight_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Family-parallel hindsight execution (one server, bank per family).

    One local Hindsight server (registered on the gateway as route
    ``hindsight`` by the server module) serves every family
    concurrently under the single ``workers`` knob; isolation is the
    per-family bank resolved by the plugin from the synthesized
    per-family config. One backend per family seeds cumulatively
    (stage barrier inside ``ingest_rounds``); probes read through
    the recall-only hook fork. Failure semantics mirror the ReMe
    arm: ingest/barrier/metering failures poison the rest of the
    family, a recall failure marks only that probe
    ``memory_error``, and agent ``ProviderError`` never poisons.
    """

    workers = _workers_of(config)
    families = _hindsight_families(jobs)
    expected_captures = _hindsight_expected_captures(config, families)
    run_token = uuid.uuid4().hex[:8]

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    hindsight_run_counter: dict[str, Any] = {
        "rounds": 0,
        "hindsight_memory_settled_usd": 0.0,
    }
    hindsight_run_lock = threading.Lock()
    workdir = hindsight_work_root(config, arm)
    prepared: dict[str, Any] = {}
    # Kept for the arm-end final settle + residual attribution and
    # manifest diagnostics after the pool drains (retry5 defects
    # 2/3): backends are closed per family, objects stay reachable.
    family_backends: dict[str, Any] = {}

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

    server_holder: list[Any] = []

    def process_family(
        family: dict[str, Any],
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        server = server_holder[0]
        scenario_id = str(family["scenario_id"])
        start_family = getattr(server, "start_family", None)
        if callable(start_family):
            start_family(scenario_id)
        if scenario_id in prepared:
            backend = prepared.pop(scenario_id)
        else:
            backend = _make_hindsight_backend(
                config,
                scenario_id,
                server=server,
                run_counter=hindsight_run_counter,
                run_lock=hindsight_run_lock,
                run_token=run_token,
                guard=guard,
                workdir=workdir,
            )
        family_backends[scenario_id] = backend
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
                    memory = _hindsight_recall(backend, query, str(job["probe_id"]))
                except MemoryBackendError as exc:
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
        server = _make_hindsight_server(
            config,
            run_token=run_token,
            workdir=workdir,
            limiter=proxy_limiter if proxy_limiter is not None else limiter,
            gateway=gateway,
        )
        server_holder.append(server)
        server.start()
        resolved_image_digest = str(
            getattr(config.get("_hindsight_config"), "image_digest", "") or ""
        )
        resolved_database_digest = str(
            getattr(config.get("_hindsight_config"), "database_digest", "") or ""
        )
        _update_hindsight_manifest_server(
            config,
            {
                "image_digest": str(
                    getattr(server, "image_digest", "") or resolved_image_digest
                ),
                "database_digest": str(
                    getattr(server, "database_digest", "") or resolved_database_digest
                ),
                "workdir": "hindsight_work",
                "families": [str(family["scenario_id"]) for family in families],
                "rounds_planned": sum(
                    int(family["rounds_planned"]) for family in families
                ),
                "container_starts_ms": list(
                    getattr(server, "container_starts_ms", []) or []
                ),
                "api_version": str(getattr(server, "api_version", "") or ""),
            },
        )
        _update_hindsight_manifest_families(
            config, families, expected_captures=expected_captures
        )
        if families:
            first_family = families[0]
            first_id = str(first_family["scenario_id"])
            start_family = getattr(server, "start_family", None)
            if callable(start_family):
                start_family(first_id)
            backend = _make_hindsight_backend(
                config,
                first_id,
                server=server,
                run_counter=hindsight_run_counter,
                run_lock=hindsight_run_lock,
                run_token=run_token,
                guard=guard,
                workdir=workdir,
            )
            prepare = getattr(backend, "prepare", None)
            if callable(prepare):
                prepare()
            prepared[first_id] = backend
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [pool.submit(process_family, family) for family in families]
            for future in as_completed(futures):
                results.update(future.result())
        # Arm-end final settle (retry5 defect 3): book any ledger
        # tail that landed after each family's last per-probe
        # settle (e.g. server-side reflect work completing after
        # the fork hook returned), attributing the residual to
        # the family's last stage row so aggregate extraction
        # sums stay exact. Settle failures are recorded, not
        # raised past completed probes; reconciliation below then
        # flips metering_complete honestly if totals still differ.
        arm_end_errors: dict[str, str] = {}
        for family_id, fam_backend in family_backends.items():
            settle_after = getattr(fam_backend, "settle_after_probes", None)
            if not callable(settle_after):
                continue
            try:
                settle_after()
            except MemoryBackendError as exc:
                arm_end_errors[family_id] = f"{type(exc).__name__}: {exc}"
                continue
            stats_fn = getattr(fam_backend, "stats", None)
            if not callable(stats_fn):
                continue
            after_stats = stats_fn()
            fam_rows = [
                row
                for _trace, _calls, row in results.values()
                if isinstance(row, dict)
                and str(row.get("scenario_id") or "") == family_id
            ]
            if not fam_rows:
                continue
            for key in (
                "extraction_calls",
                "extraction_prompt_tokens",
                "extraction_completion_tokens",
                "extraction_cached_tokens",
                "embedding_calls",
                "embedding_tokens",
            ):
                residual = int(after_stats.get(key) or 0) - sum(
                    int(row.get(key) or 0) for row in fam_rows
                )
                if residual:
                    fam_rows[-1][key] = int(fam_rows[-1].get(key) or 0) + residual
            residual_cost = float(after_stats.get("extraction_cost_usd") or 0.0) - sum(
                float(row.get("extraction_cost_usd") or 0.0) for row in fam_rows
            )
            if residual_cost:
                fam_rows[-1]["extraction_cost_usd"] = (
                    float(fam_rows[-1].get("extraction_cost_usd") or 0.0)
                    + residual_cost
                )
            fam_rows[-1]["metering_complete"] = bool(
                after_stats.get("metering_complete")
            )
        # Manifest diagnostics (retry5 defect 2): per-family
        # failure texts from backend stats / arm-end settles land
        # in the continuous families block, not only in traces.
        manifest_errors: dict[str, str] = dict(arm_end_errors)
        for family_id, fam_backend in family_backends.items():
            stats_fn = getattr(fam_backend, "stats", None)
            if not callable(stats_fn):
                continue
            fam_stats = stats_fn()
            parts: list[str] = []
            if fam_stats.get("error"):
                parts.append(str(fam_stats["error"]))
            for item in fam_stats.get("fork_errors") or []:
                parts.append(str(item))
            if parts:
                manifest_errors[family_id] = "; ".join(
                    [manifest_errors[family_id]] + parts
                    if family_id in manifest_errors
                    else parts
                )
        if manifest_errors:
            continuous = (config.get("hindsight") or {}).get("continuous") or {}
            for entry in continuous.get("families") or []:
                if (
                    isinstance(entry, dict)
                    and str(entry.get("scenario_id")) in manifest_errors
                ):
                    entry["error"] = manifest_errors[str(entry["scenario_id"])]
            for _trace, _calls, row in results.values():
                if (
                    isinstance(row, dict)
                    and str(row.get("scenario_id") or "") in arm_end_errors
                ):
                    row["metering_complete"] = False
        # Arm-end telescoping reconciliation: settled run-wide LLM
        # totals must equal final route snapshot minus baseline0.
        # On mismatch, every stage row flips metering_complete to
        # False (aggregate then reports metering incomplete).
        _stamp_route_failure_counts(
            results,
            _route_failure_counts(
                getattr(server, "proxy", None),
                hindsight_run_counter.get("hindsight_proxy_baseline0")
                or getattr(server, "proxy_baseline0", None),
            ),
        )
        if _hindsight_telescope_reconciles(server, hindsight_run_counter) is False:
            for _trace, _calls, row in results.values():
                if isinstance(row, dict):
                    row["metering_complete"] = False
    finally:
        for backend in prepared.values():
            try:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        prepared.clear()
        for server in server_holder:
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


# ---------------------------------------------------------------------------
# letta arm (Letta Code + dream; harness/letta_backend.py, letta_server.py)
# ---------------------------------------------------------------------------


def _letta_families(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Letta family plan: clean split (dream reads the rendered history)."""

    return _scenario_families(jobs, part2_full_round=False)


def _letta_checkpoint_count(jobs: list[dict[str, Any]]) -> int:
    return sum(len(family["entries"]) for family in _letta_families(jobs))


def letta_work_root(config: Mapping[str, Any]) -> Path:
    return Path(config["out_dir"]) / str(config["name"]) / "letta_work"


def _call_factory(factory: Any, resolved: Any, kwargs: Mapping[str, Any]) -> Any:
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
        p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if has_var_kw or "resolved_config" in names or len(positional) >= 1:
        return factory(resolved, **accepted)
    return factory(**accepted)


def _make_letta_server(
    config: Mapping[str, Any],
    *,
    run_token: str,
    workdir: str | Path,
    limiter: Any | None = None,
    gateway: Any | None = None,
) -> Any:
    resolved = config["_letta_config"]
    kwargs: dict[str, Any] = {
        "workdir": workdir,
        "run_token": run_token,
        "reasoning_effort": config.get("memory_reasoning_effort"),
        "rates": _hindsight_rates(config),
        "limiter": limiter,
        "gateway": gateway,
    }
    factory = config.get("_letta_server_factory")
    if factory is not None:
        return _call_factory(factory, resolved, kwargs)
    return LettaServer(resolved, **kwargs)


def _make_letta_backend(
    config: Mapping[str, Any],
    scenario_id: str,
    *,
    server: Any,
    run_token: str,
    guard: BudgetGuard,
    workdir: str | Path,
) -> Any:
    kwargs: dict[str, Any] = {
        "scenario_id": str(scenario_id),
        "workdir": workdir,
        "budget_tokens": MEMORY_ARM_INJECTION_BUDGET,
        "top_k": config["top_k"],
        "server": server,
        "run_token": run_token,
        "guard": guard,
        "reasoning_effort": config.get("memory_reasoning_effort"),
    }
    factory = config.get("_letta_backend_factory")
    if factory is not None:
        return _call_factory(factory, config["_letta_config"], kwargs)
    return LettaBackend(config["_letta_config"], **kwargs)


def _aggregate_letta_stats(
    config: Mapping[str, Any],
    arm_memory_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved = config["_letta_config"]

    def total(key: str) -> int:
        return sum(int(row.get(key) or 0) for row in arm_memory_stats)

    def total_cost(key: str) -> float:
        return sum(float(row.get(key) or 0.0) for row in arm_memory_stats)

    family_errors = []
    for row in arm_memory_stats:
        parts: list[str] = []
        if row.get("error"):
            parts.append(str(row["error"]))
        parts.extend(str(item) for item in row.get("fork_errors") or [])
        if parts:
            family_errors.append(
                {
                    "scenario_id": str(
                        row.get("scenario_id") or row.get("probe_id") or ""
                    ),
                    "error": "; ".join(parts),
                }
            )
    return {
        "captures": total("captures"),
        "capture_missing": total("capture_missing"),
        "segments_incomplete": total("segments_incomplete"),
        "dream_runs": total("dream_runs"),
        "dream_failures": total("dream_failures"),
        "recall_calls": total("recall_calls"),
        "search_calls": total("search_calls"),
        "extraction_calls": total("extraction_calls"),
        "extraction_prompt_tokens": total("extraction_prompt_tokens"),
        "extraction_completion_tokens": total("extraction_completion_tokens"),
        "extraction_cached_tokens": total("extraction_cached_tokens"),
        "extraction_cost_usd": total_cost("extraction_cost_usd"),
        "embedding_calls": 0,
        "embedding_tokens": 0,
        "embedding_cost_usd": 0.0,
        "mcp_tool_calls": 0,
        "metering_complete": all(
            bool(row.get("metering_complete")) for row in arm_memory_stats
        ),
        "family_errors": family_errors,
        "caps": {
            "max_rounds_per_probe": resolved.limits.max_rounds_per_probe,
            "calls_per_dream_reserve": resolved.limits.calls_per_dream_reserve,
        },
        "cap_exceeded_probes": [
            str(row.get("probe_id") or row.get("scenario_id"))
            for row in arm_memory_stats
            if row.get("cap_exceeded")
        ],
        "status": "metered_proxy",
    }


def _run_letta_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Family-parallel letta execution (one runtime, state dir per family).

    Each family dreams once per probe checkpoint over its history so far
    and the probe reads the dreamed agent's core memory. Failure
    semantics mirror the other family arms: a failed dream (or budget
    stop) poisons the rest of the family, a failed core-memory read marks
    only that probe ``memory_error``, and agent ``ProviderError`` never
    poisons.
    """

    workers = _workers_of(config)
    families = _letta_families(jobs)
    run_token = uuid.uuid4().hex[:8]
    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    workdir = letta_work_root(config)
    family_backends: dict[str, Any] = {}
    server_holder: list[Any] = []

    def stage_row(
        backend: Any, before: Mapping[str, Any], job: Mapping[str, Any]
    ) -> dict[str, Any]:
        stats_delta = getattr(backend, "stats_delta", None)
        row = (
            dict(stats_delta(before))
            if callable(stats_delta)
            else dict(backend.stats())
        )
        row["probe_id"] = str(job["probe_id"])
        return row

    def process_family(
        family: dict[str, Any],
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        server = server_holder[0]
        scenario_id = str(family["scenario_id"])
        backend = _make_letta_backend(
            config,
            scenario_id,
            server=server,
            run_token=run_token,
            guard=guard,
            workdir=workdir,
        )
        family_backends[scenario_id] = backend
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
                    if isinstance(poison_exc, ContextOverflow):
                        trace = _empty_overflow_trace(job, arm, poison_exc)
                    else:
                        trace = _memory_error_trace(job, arm, poison_exc)
                    out[index] = (_attach_hook_events(trace, dispatcher), [], None)
                    continue
                before = backend.stats()
                try:
                    backend.ingest_rounds(entry["segments"])
                except (MemoryBackendError, ContextOverflow) as exc:
                    trace = (
                        _empty_overflow_trace(job, arm, exc)
                        if isinstance(exc, ContextOverflow)
                        else _memory_error_trace(job, arm, exc)
                    )
                    out[index] = (
                        _attach_hook_events(trace, dispatcher),
                        [],
                        stage_row(backend, before, job),
                    )
                    poison_exc = exc
                    continue
                try:
                    memory = _hindsight_recall(backend, query, str(job["probe_id"]))
                except MemoryBackendError as exc:
                    out[index] = (
                        _attach_hook_events(
                            _memory_error_trace(job, arm, exc), dispatcher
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
        server = _make_letta_server(
            config,
            run_token=run_token,
            workdir=workdir,
            limiter=proxy_limiter if proxy_limiter is not None else limiter,
            gateway=gateway,
        )
        server_holder.append(server)
        server.start()
        block = config.get("letta") if isinstance(config, dict) else None
        if isinstance(block, dict):
            block["server"] = {
                "letta_version": str(getattr(server, "letta_version", "") or ""),
                "image_digest": str(getattr(server, "image_digest", "") or ""),
                "workdir": "letta_work",
                "families": [str(family["scenario_id"]) for family in families],
                "checkpoints_planned": sum(
                    len(family["entries"]) for family in families
                ),
            }
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [pool.submit(process_family, family) for family in families]
            for future in as_completed(futures):
                results.update(future.result())
        if isinstance(block, dict):
            errors = {}
            for family_id, fam_backend in family_backends.items():
                fam_stats = fam_backend.stats()
                parts = [str(fam_stats["error"])] if fam_stats.get("error") else []
                parts.extend(str(item) for item in fam_stats.get("fork_errors") or [])
                if parts:
                    errors[family_id] = "; ".join(parts)
            block.setdefault("server", {})["family_errors"] = errors
        # Arm-end reconciliation: per-family front counters must sum to
        # the /letta/ route ledger since server start.
        reconcile = getattr(server, "reconcile", None)
        if callable(reconcile):
            verdict = reconcile()
            if isinstance(block, dict):
                block.setdefault("server", {})["reconcile"] = verdict
            if not verdict.get("complete"):
                for _trace, _calls, row in results.values():
                    if isinstance(row, dict):
                        row["metering_complete"] = False
    finally:
        for server in server_holder:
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


def _run_supermemory_family_parallel(
    config: Mapping[str, Any],
    arm: str,
    jobs: list[dict[str, Any]],
    hashes: Mapping[str, str],
    derived: bool,
    guard: BudgetGuard,
    generation_gate: GenerationGate | None = None,
    quota_limiter: Any | None = None,
    proxy_limiter: Any | None = None,
    gateway: Any | None = None,
) -> dict[str, Any]:
    """Family-parallel Supermemory execution (one container per family).

    One Supermemory Local server (``SupermemoryLocalServer``; its memory
    LLM registered on the gateway as route ``supermemory``) serves every
    family; the official plugin hooks talk to it over loopback REST v5.
    One backend per family seeds cumulatively (Stop per
    answered segment, stage barrier on the session document's
    processing + dreaming inside ``ingest_rounds``); probes read through
    a fresh hook session that never fires Stop. Failure semantics
    mirror the other hook arms: ingest/barrier failures poison the rest
    of the family, a recall failure marks only that probe
    ``memory_error``, and agent ``ProviderError`` never poisons.
    """

    workers = _workers_of(config)
    families = _supermemory_families(jobs)
    expected_captures = _supermemory_expected_captures(config, families)
    run_token = uuid.uuid4().hex[:8]

    limiter = _resolve_run_limiter(config, generation_gate, quota_limiter)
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
    judge_client = _make_judge_client(
        config, guard, generation_gate, quota_limiter=limiter
    )
    run_counter: dict[str, Any] = {"rounds": 0}
    run_lock = threading.Lock()
    workdir = supermemory_work_root(config, arm)
    prepared: dict[str, Any] = {}
    family_backends: dict[str, Any] = {}
    server_holder: list[Any] = []

    def new_backend(scenario_id: str) -> Any:
        return _make_supermemory_backend(
            config,
            scenario_id,
            server=server_holder[0],
            run_counter=run_counter,
            run_lock=run_lock,
            run_token=run_token,
            guard=guard,
            workdir=workdir,
        )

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
        family: dict[str, Any],
    ) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]]:
        out: dict[int, tuple[dict[str, Any], list[dict[str, Any]], Any]] = {}
        scenario_id = str(family["scenario_id"])
        if scenario_id in prepared:
            backend = prepared.pop(scenario_id)
        else:
            backend = new_backend(scenario_id)
        family_backends[scenario_id] = backend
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
                    if isinstance(poison_exc, ContextOverflow):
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
                    poison_exc = exc
                    continue
                try:
                    # Generic probe_id-aware recall call (shared helper).
                    memory = _hindsight_recall(backend, query, str(job["probe_id"]))
                except MemoryBackendError as exc:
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
        _update_supermemory_manifest_families(
            config, families, expected_captures=expected_captures, run_token=run_token
        )
        server = _make_supermemory_server(
            config,
            run_token=run_token,
            workdir=workdir,
            limiter=proxy_limiter if proxy_limiter is not None else limiter,
            gateway=gateway,
        )
        server_holder.append(server)
        server.start()
        block = config.get("supermemory") if isinstance(config, dict) else None
        manifest_fn = getattr(server, "manifest", None)
        if isinstance(block, dict) and callable(manifest_fn):
            block.setdefault("server", {})["started"] = dict(manifest_fn())
        if families:
            # Fail fast on pins, interpreter and server key before any probe.
            first_id = str(families[0]["scenario_id"])
            backend = new_backend(first_id)
            prepare = getattr(backend, "prepare", None)
            if callable(prepare):
                prepare()
            prepared[first_id] = backend
        pool_workers = max(1, min(workers, len(families) or 1))
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futures = [pool.submit(process_family, family) for family in families]
            for future in as_completed(futures):
                results.update(future.result())
        # Arm-end final settle (same scheme as hindsight): book any
        # memory LLM tail that landed after a family's last per-probe
        # settle (late dreaming) into that family's last stage row.
        arm_end_errors: dict[str, str] = {}
        for family_id, fam_backend in family_backends.items():
            settle_after = getattr(fam_backend, "settle_after_probes", None)
            if not callable(settle_after):
                continue
            try:
                settle_after()
            except MemoryBackendError as exc:
                arm_end_errors[family_id] = f"{type(exc).__name__}: {exc}"
                continue
            after_stats = fam_backend.stats()
            fam_rows = [
                row
                for _trace, _calls, row in results.values()
                if isinstance(row, dict)
                and str(row.get("scenario_id") or "") == family_id
            ]
            if not fam_rows:
                continue
            for key in (
                "extraction_calls",
                "extraction_prompt_tokens",
                "extraction_completion_tokens",
                "extraction_cached_tokens",
                "embedding_calls",
                "embedding_tokens",
            ):
                residual = int(after_stats.get(key) or 0) - sum(
                    int(row.get(key) or 0) for row in fam_rows
                )
                if residual:
                    fam_rows[-1][key] = int(fam_rows[-1].get(key) or 0) + residual
            residual_cost = float(after_stats.get("extraction_cost_usd") or 0.0) - sum(
                float(row.get("extraction_cost_usd") or 0.0) for row in fam_rows
            )
            if residual_cost:
                fam_rows[-1]["extraction_cost_usd"] = (
                    float(fam_rows[-1].get("extraction_cost_usd") or 0.0)
                    + residual_cost
                )
            fam_rows[-1]["metering_complete"] = bool(
                after_stats.get("metering_complete")
            )
        manifest_errors: dict[str, str] = dict(arm_end_errors)
        for family_id, fam_backend in family_backends.items():
            stats_fn = getattr(fam_backend, "stats", None)
            if not callable(stats_fn):
                continue
            fam_stats = stats_fn()
            parts: list[str] = []
            if fam_stats.get("error"):
                parts.append(str(fam_stats["error"]))
            for item in fam_stats.get("fork_errors") or []:
                parts.append(str(item))
            if parts:
                manifest_errors[family_id] = "; ".join(
                    [manifest_errors[family_id]] + parts
                    if family_id in manifest_errors
                    else parts
                )
        if manifest_errors:
            continuous = (config.get("supermemory") or {}).get("continuous") or {}
            for entry in continuous.get("families") or []:
                if (
                    isinstance(entry, dict)
                    and str(entry.get("scenario_id")) in manifest_errors
                ):
                    entry["error"] = manifest_errors[str(entry["scenario_id"])]
            for _trace, _calls, row in results.values():
                if (
                    isinstance(row, dict)
                    and str(row.get("scenario_id") or "") in arm_end_errors
                ):
                    row["metering_complete"] = False
        # Arm-end reconciliation: settled run-wide LLM totals must equal
        # the route's final snapshot minus baseline0.
        if (
            _hindsight_telescope_reconciles(
                server_holder[0], run_counter, prefix="supermemory"
            )
            is False
        ):
            for _trace, _calls, row in results.values():
                if isinstance(row, dict):
                    row["metering_complete"] = False
    finally:
        for backend in prepared.values():
            try:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass
        prepared.clear()
        for server in server_holder:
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
    # One prompt-cache run id per runner launch (``run`` is the launch
    # unit: ``main`` -> ``run_repeated`` -> one ``run`` per repeat, so
    # repeats stay cold-start independent). Threaded through the config
    # into every provider this run builds; the key itself is composed
    # per task in the provider.
    if not config.get("prompt_cache_run_id"):
        config["prompt_cache_run_id"] = uuid.uuid4().hex[:12]
    # Legacy scenario knob, retired: ignore wherever present.
    config.pop("generation_concurrency", None)
    if config.get("max_calls") is None:
        derived_calls = len(jobs) * int(config["max_actions"])
        # Mem0 extraction generations draw on the guard through the
        # counting-only (unlimited) extraction gate created in the
        # mem0 family path: reserve = expected adds * K (see
        # _MEM0_CALLS_PER_ADD_RESERVE). No config knob involved.
        if "mem0_oss" in config["arms"] and config.get("_mem0_config") is not None:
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
        # Hindsight captures reserve one guard call per planned segment.
        # The /hindsight/ gateway route itself is registered by the
        # hindsight server module at arm start (same pattern as the
        # ReMe shard routes), sharing this run's one egress bucket.
        if (
            "hindsight" in config["arms"]
            and config.get("_hindsight_config") is not None
        ):
            hindsight_family_rows = _hindsight_families(jobs)
            derived_calls += sum(
                int(row["rounds_planned"]) for row in hindsight_family_rows
            )
        # Cognee captures reserve one guard call per planned segment.
        # The /cognee/ gateway route itself is registered by the
        # cognee server module at arm start (same pattern as the
        # hindsight route), sharing this run's one egress bucket.
        if "cognee" in config["arms"] and config.get("_cognee_config") is not None:
            cognee_family_rows = _cognee_families(jobs)
            derived_calls += sum(
                int(row["rounds_planned"]) for row in cognee_family_rows
            )
        # claude-mem reserves one guard call per replayed stage.
        if (
            "claude_mem" in config["arms"]
            and config.get("_claude_mem_config") is not None
        ):
            derived_calls += _claude_mem_planned_stages(jobs)
        # Memobase inserts reserve one guard call per ChatBlob insert;
        # the server's extraction spend is settled through the
        # /memobase/ gateway route (registered by the server module).
        if "memobase" in config["arms"] and config.get("_memobase_config") is not None:
            derived_calls += _memobase_expected_inserts(
                _scenario_families(jobs, part2_full_round=False)
            )
        # Honcho captures reserve one guard call per planned segment
        # (route /honcho/, registered by the honcho server module).
        if "honcho" in config["arms"] and config.get("_honcho_config") is not None:
            honcho_family_rows = _honcho_families(jobs)
            derived_calls += sum(
                int(row["rounds_planned"]) for row in honcho_family_rows
            )
        # Letta: every probe checkpoint runs one dream whose LLM calls
        # each reserve one guard call at the model front.
        if "letta" in config["arms"] and config.get("_letta_config") is not None:
            derived_calls += _letta_checkpoint_count(jobs) * int(
                config["_letta_config"].limits.calls_per_dream_reserve
            )
        # LangMem manager generations draw on the guard through the
        # counting-only manager gate: reserve = expected manager invokes
        # * K (LANGMEM_CALLS_PER_INVOKE_RESERVE, trustcall attempts).
        if "langmem" in config["arms"] and config.get("_langmem_config") is not None:
            langmem_families = _scenario_families(jobs, part2_full_round=False)
            derived_calls += (
                _langmem_expected_calls(langmem_families)
                * LANGMEM_CALLS_PER_INVOKE_RESERVE
            )
        # Supermemory captures reserve one guard call per planned
        # segment; the /supermemory/ gateway route is registered by the
        # server module at arm start (same pattern as hindsight).
        if (
            "supermemory" in config["arms"]
            and config.get("_supermemory_config") is not None
        ):
            supermemory_family_rows = _supermemory_families(jobs)
            derived_calls += sum(
                int(row["rounds_planned"]) for row in supermemory_family_rows
            )
        # Graphiti reserves one guard call per planned episode (one per
        # segment record; dialogue-free records reserve nothing).
        if "graphiti" in config["arms"] and config.get("_graphiti_config") is not None:
            derived_calls += _graphiti_planned_episodes(jobs)
        # Semantic judge: at most one per-probe batch call per job.
        if config.get("judge_enabled"):
            derived_calls += len(jobs)
        config["max_calls"] = derived_calls
    validate_config(config)
    ensure_api_key(config)
    Path(config["out_dir"]).mkdir(parents=True, exist_ok=True)
    # One run-wide provider token bucket behind ONE gateway listener.
    # In live mode every provider egress path is routed through the
    # single GatewayProxy (runner route for agent/judge/mem0, core
    # route for LedgerMind generation, per-shard reme-s<i> routes for
    # ReMe containers), sharing this single bucket; in-process client
    # limiters are disabled when a bucket exists — the gateway bucket
    # is the only limiter. Routing at live is preserved even without
    # provider limits (bucket None = unlimited, metering kept);
    # offline behavior is unchanged (no gateway, shared in-process
    # bucket / none).
    # Small burst for the live egress bucket: worst-case attempts in
    # any 60s window ~= burst_cap + rpm (15 + 150 = 165 at the shipped
    # provider_rpm=150) instead of 2*rpm with a full-bucket start; the
    # sustained rate stays rpm/min.
    _egress_rpm = config.get("provider_rpm")
    _egress_burst_cap = max(1, int(_egress_rpm) // 10) if _egress_rpm else None
    egress_bucket = make_provider_quota_limiter(
        dict(config), burst_cap=_egress_burst_cap
    )
    proxy_routed = str(config.get("mode")) == "live"
    client_limiter: Any | None = egress_bucket
    proxy_limiter: Any | None = egress_bucket
    gateway: GatewayProxy | None = None
    if proxy_routed:
        routes: dict[str, MeteringProxy] = {
            "runner": _make_runner_egress_route_proxy(config, egress_bucket)
        }
        core_routed = bool(
            "ledgermind" in config["arms"] and config.get("_ledgermind_config")
        )
        if core_routed:
            routes["ledgermind-core"] = _make_ledgermind_core_route_proxy(
                config, egress_bucket
            )
        if "mem0_oss" in config["arms"] and config.get("_mem0_config") is not None:
            routes["mem0"] = _make_mem0_route_proxy(config, egress_bucket)
        gateway = GatewayProxy(routes)
        gateway.start()
        _apply_provider_egress_routing(config, gateway, core_routed)
        if egress_bucket is not None:
            client_limiter = ProviderQuotaLimiter()  # disabled (no-op acquire)
    results = []
    try:
        for arm in config["arms"]:
            guard = BudgetGuard(
                max_calls=config["max_calls"], budget_cap_usd=config["budget_cap_usd"]
            )
            # No config-built GenerationGate is passed to agent/judge
            # paths: workers are their sole parallelism limiter (one
            # worker thread runs at most one active agent call at a
            # time). Provider RPM/TPM enforcement lives in the egress
            # proxies above (or the shared in-process bucket when not
            # routed). Mem0 extraction gets its own counting-only
            # unlimited gate inside the mem0 family path (metering
            # only, no concurrency cap).
            gate = None
            results.append(
                run_arm(
                    config,
                    arm,
                    jobs,
                    hashes,
                    derived,
                    guard,
                    generation_gate=gate,
                    quota_limiter=client_limiter,
                    proxy_limiter=proxy_limiter,
                    gateway=gateway,
                )
            )
    finally:
        if gateway is not None:
            gateway.stop()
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


def run_repeated(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run the same configuration ``repeats`` times and report pass^k.

    Each repeat is a complete, independent run (memory is rebuilt, the
    budget cap applies per repeat) written as ``<name>-rep<i>`` under
    ``out_dir``. The reliability report lands in
    ``<out_dir>/<name>-repeats.json``. ``repeats == 1`` is a plain run.
    """

    repeats = int(config.get("repeats") or 1)
    if repeats == 1:
        return run(config)
    from harness.repeat_metrics import repeat_report

    names = [f"{config['name']}-rep{index}" for index in range(1, repeats + 1)]
    summaries = []
    for name in names:
        summaries.append(run({**config, "name": name}))
    report = repeat_report(Path(config["out_dir"]), names, list(config["arms"]))
    report["name"] = config["name"]
    report["mode"] = config["mode"]
    report_path = Path(config["out_dir"]) / f"{config['name']}-repeats.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "name": config["name"],
        "repeats": repeats,
        "repeat_report": str(report_path),
        "runs": summaries,
        "reliability": {arm: entry["judged"] for arm, entry in report["arms"].items()},
    }


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    summary = run_repeated(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
