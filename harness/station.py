"""Scientific station runner for MemROI experiments.

Drives declarative ``ExperimentSpec`` runs with round-granularity ingestion,
multi-step ``action_loop`` (or ``single_shot``) agent evaluation, optional
service-side ``ServiceMeteringProxy`` + Identity Firewall, three-layer cost
accounting, latency percentiles, and structured 5-file scientific bundles.
Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from adapters import get_adapter

from .agent import ActionLoopAgent, AgentProbeResult, run_single_shot_probe
from .billing import (
    capture_key_usage,
    combine_key_usage_segments,
    openrouter_keys,
    reconcile_key_usage,
)
from .config import Config
from .cost import Usage
from .evaluator import evaluate_answer
from .guards import AttemptGuard, BudgetGuard, JsonlLedger
from .judge import SemanticJudge
from .providers import MockProvider, OpenAICompatibleProvider
from .proxy import ServiceMeteringProxy, UpstreamConfig
from .runner import normalize_provider_answer
from .schema import lifecycle_rounds, load_corpus, public_replay
from .spec import ArmSpec, ExperimentSpec


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.00000001")))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(
        len(ordered) - 1,
        max(0, int(round((pct / 100.0) * (len(ordered) - 1)))),
    )
    return round(ordered[idx], 2)


def _variance_stats(values: list[float], *, decimals: int = 8) -> dict[str, float]:
    """Compute sample mean, standard deviation, min, and max across repeat runs."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    n = len(values)
    mean_v = sum(values) / n
    std_v = (
        math.sqrt(sum((v - mean_v) ** 2 for v in values) / (n - 1))
        if n >= 2
        else 0.0
    )
    return {
        "mean": round(mean_v, decimals),
        "std": round(std_v, decimals),
        "min": round(min(values), decimals),
        "max": round(max(values), decimals),
    }


def _sum_usage_dicts(items: list[dict[str, Any]]) -> dict[str, int]:
    keys = (
        "input_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "successful_calls",
        "failed_billed_calls",
        "total_tokens",
    )
    return {k: sum(int(item.get(k) or 0) for item in items) for k in keys}


def _usage_from_dict(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    return Usage(
        input_tokens=int(raw.get("input_tokens") or 0),
        cached_input_tokens=int(raw.get("cached_input_tokens") or 0),
        uncached_input_tokens=int(raw.get("uncached_input_tokens") or 0),
        output_tokens=int(raw.get("output_tokens") or 0),
        reasoning_tokens=int(raw.get("reasoning_tokens") or 0),
        successful_calls=int(raw.get("successful_calls") or 0),
        failed_calls=int(
            raw.get("failed_billed_calls")
            if raw.get("failed_billed_calls") is not None
            else (raw.get("failed_calls") or 0)
        ),
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp_path, path)


def _load_jsonl_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _aggregate_repeat_bundles(
    arm_dir: Path,
    repeat_dirs: list[Path],
    repeat_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate ``rep-1``..``rep-N`` bundles into one verified arm bundle + variance stats."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    rep_manifests = [
        json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        for d in repeat_dirs
    ]
    rep_billings = [
        json.loads((d / "billing.json").read_text(encoding="utf-8"))
        for d in repeat_dirs
    ]

    pooled_probes: list[dict[str, Any]] = []
    pooled_calls: list[dict[str, Any]] = []
    for rep_idx, rep_dir in enumerate(repeat_dirs, start=1):
        for rec in _load_jsonl_list(rep_dir / "probes.jsonl"):
            rec_copy = dict(rec)
            rec_copy["repeat"] = rep_idx
            pooled_probes.append(rec_copy)
        for rec in _load_jsonl_list(rep_dir / "calls.jsonl"):
            rec_copy = dict(rec)
            rec_copy["repeat"] = rep_idx
            pooled_calls.append(rec_copy)

    first = repeat_metrics[0]
    adapter_label = str(first["adapter"])
    probes_passed = sum(int(m["probes_passed"]) for m in repeat_metrics)
    probes_total = sum(int(m["probes_total"]) for m in repeat_metrics)
    fields_correct = sum(int(m["fields_correct"]) for m in repeat_metrics)
    fields_total = sum(int(m["fields_total"]) for m in repeat_metrics)

    by_family: dict[str, dict[str, int]] = {}
    by_checkpoint: dict[str, dict[str, int]] = {}
    for m in repeat_metrics:
        for dst, src in (
            (by_family, m.get("by_family") or {}),
            (by_checkpoint, m.get("by_checkpoint") or {}),
        ):
            for key, bucket in src.items():
                cur = dst.setdefault(key, {"passed": 0, "total": 0})
                cur["passed"] += int(bucket.get("passed") or 0)
                cur["total"] += int(bucket.get("total") or 0)

    err_keys = (
        "stale_forbidden_fields",
        "incorrect_fields",
        "invalid_answers",
        "protocol_repairs",
    )
    error_taxonomy = {
        k: sum(int((m.get("error_taxonomy") or {}).get(k) or 0) for m in repeat_metrics)
        for k in err_keys
    }

    agent_usage = _sum_usage_dicts(
        [(m.get("tokens") or {}).get("agent") or {} for m in repeat_metrics]
    )
    mem_llm_raw = [(m.get("tokens") or {}).get("memory_llm") for m in repeat_metrics]
    mem_llm_dicts = [x for x in mem_llm_raw if isinstance(x, dict)]
    mem_llm_out: Any = (
        _sum_usage_dicts(mem_llm_dicts) if mem_llm_dicts else mem_llm_raw[0]
    )
    emb_raw = [(m.get("tokens") or {}).get("embedding") for m in repeat_metrics]
    emb_dicts = [x for x in emb_raw if isinstance(x, dict)]
    emb_out: Any = _sum_usage_dicts(emb_dicts) if emb_dicts else emb_raw[0]

    sum_cost_block = lambda block_name, key: round(
        sum(float(((m.get("costs") or {}).get(block_name) or {}).get(key) or 0.0) for m in repeat_metrics),
        8,
    )
    model_total_sum = sum_cost_block("model_priced_usd", "total")
    actual_vals = [
        (m.get("costs") or {}).get("actual_provider_usd") for m in repeat_metrics
    ]
    actual_total_sum = (
        round(sum(float(v or 0.0) for v in actual_vals), 10)
        if any(v is not None for v in actual_vals)
        else None
    )
    baseline_tokens_sum = sum(
        int((m.get("costs") or {}).get("baseline_input_tokens") or 0)
        for m in repeat_metrics
    )

    n_reps = len(repeat_metrics)
    lat_avg = lambda key: round(
        sum(float((m.get("latency_ms") or {}).get(key) or 0.0) for m in repeat_metrics) / n_reps,
        2,
    )

    per_rep_acc = [
        100.0 * int(m["probes_passed"]) / int(m["probes_total"])
        if int(m["probes_total"])
        else 0.0
        for m in repeat_metrics
    ]
    per_rep_field_acc = [
        100.0 * int(m["fields_correct"]) / int(m["fields_total"])
        if int(m["fields_total"])
        else 0.0
        for m in repeat_metrics
    ]
    per_rep_model_usd = [
        float(((m.get("costs") or {}).get("model_priced_usd") or {}).get("total") or 0.0)
        for m in repeat_metrics
    ]
    per_rep_ret_p50 = [
        float((m.get("latency_ms") or {}).get("retrieve_p50") or 0.0)
        for m in repeat_metrics
    ]
    variance: dict[str, Any] = {
        "repeats": n_reps,
        "repeat_dirs": [d.name for d in repeat_dirs],
        "accuracy_pct": _variance_stats(per_rep_acc, decimals=2),
        "field_accuracy_pct": _variance_stats(per_rep_field_acc, decimals=2),
        "model_total_usd": _variance_stats(per_rep_model_usd, decimals=8),
        "retrieve_p50_ms": _variance_stats(per_rep_ret_p50, decimals=2),
    }
    if all(v is not None for v in actual_vals):
        variance["actual_provider_usd"] = _variance_stats(
            [float(v) for v in actual_vals], decimals=8
        )

    manifest = dict(rep_manifests[0])
    manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    arm_meta = dict(manifest.get("arm") or {})
    arm_meta["repeats"] = n_reps
    manifest["arm"] = arm_meta

    first_costs = first.get("costs") or {}
    metrics = {
        "adapter": adapter_label,
        "probes_passed": probes_passed,
        "probes_total": probes_total,
        "fields_correct": fields_correct,
        "fields_total": fields_total,
        "by_family": by_family,
        "by_checkpoint": by_checkpoint,
        "error_taxonomy": error_taxonomy,
        "ingest_health": {
            "rounds_total": sum(
                int((m.get("ingest_health") or {}).get("rounds_total") or 0)
                for m in repeat_metrics
            ),
            "rounds_succeeded": sum(
                int((m.get("ingest_health") or {}).get("rounds_succeeded") or 0)
                for m in repeat_metrics
            ),
            "dropped_rounds_count": sum(
                int((m.get("ingest_health") or {}).get("dropped_rounds_count") or 0)
                for m in repeat_metrics
            ),
            "dropped_rounds": [
                dict(item, repeat=idx)
                for idx, m in enumerate(repeat_metrics, start=1)
                for item in ((m.get("ingest_health") or {}).get("dropped_rounds") or [])
            ],
        },
        "variance": variance,
        "tokens": {
            "agent": agent_usage,
            "memory_llm": mem_llm_out,
            "embedding": emb_out,
            "cache_hit_rate": (
                round(agent_usage["cached_input_tokens"] / agent_usage["input_tokens"], 6)
                if agent_usage["input_tokens"]
                else 0.0
            ),
        },
        "costs": {
            "cost_scope": first_costs.get("cost_scope"),
            "memory_cost_status": first_costs.get("memory_cost_status"),
            "actual_provider_usd": actual_total_sum,
            "model_priced_usd": {
                "agent": sum_cost_block("model_priced_usd", "agent"),
                "memory_llm": sum_cost_block("model_priced_usd", "memory_llm"),
                "embedding": sum_cost_block("model_priced_usd", "embedding"),
                "total": model_total_sum,
            },
            "reference_usd": {
                "agent": sum_cost_block("reference_usd", "agent"),
                "memory_llm": sum_cost_block("reference_usd", "memory_llm"),
                "embedding": sum_cost_block("reference_usd", "embedding"),
                "total": sum_cost_block("reference_usd", "total"),
            },
            "cost_per_correct_probe": (
                round(model_total_sum / probes_passed, 8) if probes_passed else None
            ),
            "cost_per_correct_field": (
                round(model_total_sum / fields_correct, 8) if fields_correct else None
            ),
            "baseline_input_tokens": baseline_tokens_sum,
            "token_amplification_vs_raw_history": (
                round(agent_usage["input_tokens"] / baseline_tokens_sum, 6)
                if baseline_tokens_sum
                else 0.0
            ),
        },
        "latency_ms": {
            "ingest_total": round(
                sum(float((m.get("latency_ms") or {}).get("ingest_total") or 0.0) for m in repeat_metrics),
                2,
            ),
            "ingest_p50": lat_avg("ingest_p50"),
            "ingest_p95": lat_avg("ingest_p95"),
            "retrieve_p50": lat_avg("retrieve_p50"),
            "retrieve_p95": lat_avg("retrieve_p95"),
            "answer_p50": lat_avg("answer_p50"),
            "answer_p95": lat_avg("answer_p95"),
        },
    }

    billing_combined = combine_key_usage_segments(rep_billings)
    (arm_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (arm_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (arm_dir / "probes.jsonl").write_text(
        "".join(
            json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
            for rec in pooled_probes
        ),
        encoding="utf-8",
    )
    if pooled_calls:
        (arm_dir / "calls.jsonl").write_text(
            "".join(
                json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
                for rec in pooled_calls
            ),
            encoding="utf-8",
        )
    (arm_dir / "billing.json").write_text(
        json.dumps(billing_combined, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def _checkpoint_label(probe_id: str) -> str:
    if "-" in probe_id:
        suffix = probe_id.rsplit("-", 1)[-1]
        if suffix.startswith("P") and suffix[1:].isdigit():
            return suffix
    return "P1"


def _build_agent_provider(
    spec: ExperimentSpec, answer_key: dict[str, dict[str, str]]
) -> Any:
    profile = spec.agent_llm
    if profile.provider == "mock":
        return MockProvider(answer_key)
    api_key = os.environ.get(profile.api_key_env) if profile.api_key_env else None
    return OpenAICompatibleProvider(
        base_url=str(profile.base_url),
        model=str(profile.model),
        api_key=api_key,
        timeout_s=profile.timeout_s,
        use_response_format=profile.structured_output_mode != "prompt_only",
        reasoning_effort=profile.reasoning_effort,
        temperature=profile.temperature,
        route=profile.route,
        allow_fallbacks=profile.allow_fallbacks,
        service_tier=profile.service_tier,
        max_retries=6,
    )


def _build_proxy_for_arm(
    spec: ExperimentSpec, arm: ArmSpec, calls_ledger: Path
) -> ServiceMeteringProxy | None:
    if not arm.use_proxy:
        return None
    mem_llm = spec.memory_llm
    if mem_llm.provider == "mock" or not mem_llm.base_url:
        return None
    chat_key = os.environ.get(mem_llm.api_key_env) if mem_llm.api_key_env else None
    chat_upstream = UpstreamConfig(
        base_url=mem_llm.base_url,
        api_key=chat_key,
        model=mem_llm.model,
        provider_route=mem_llm.route,
        reasoning_effort=mem_llm.reasoning_effort,
        temperature=mem_llm.temperature if mem_llm.temperature != 0.0 else None,
        service_tier=mem_llm.service_tier,
        timeout_s=mem_llm.timeout_s,
    )
    emb = spec.embedding
    embedding_upstream: UpstreamConfig | None = None
    if emb.base_url:
        emb_key = os.environ.get(emb.api_key_env) if emb.api_key_env else chat_key
        embedding_upstream = UpstreamConfig(
            base_url=emb.base_url,
            api_key=emb_key,
            model=emb.model,
            dimensions=emb.dimensions,
            model_aliases=emb.model_aliases,
        )
    return ServiceMeteringProxy(
        chat_upstream=chat_upstream,
        embedding_upstream=embedding_upstream,
        port=arm.proxy_port,
        ledger_path=calls_ledger,
        operation_prefix=f"{_safe_env_prefix(arm.adapter).lower()}_memory",
    )


def _safe_env_prefix(adapter_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", adapter_name).upper().strip("_") or "CUSTOM"


def _safe_arm_dirname(adapter_name: str) -> str:
    if ":" in adapter_name:
        mod_part, _, cls_part = adapter_name.rpartition(":")
        stem = Path(mod_part).stem if mod_part.endswith(".py") else mod_part.split(".")[-1]
        raw = f"{stem}_{cls_part}"
    else:
        raw = adapter_name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "arm"


def _arm_env_overrides(arm: ArmSpec) -> dict[str, str]:
    upper = _safe_env_prefix(arm.adapter)
    overrides: dict[str, str] = {}
    if arm.mode:
        overrides[f"MEMROI_{upper}_MODE"] = arm.mode
        if arm.adapter == "mem0" and arm.mode in {"mock", "fallback"}:
            overrides["MEMROI_MEM0_MOCK"] = "1"
    if arm.base_url:
        overrides[f"MEMROI_{upper}_BASE_URL"] = arm.base_url
    if arm.api_key_env and os.environ.get(arm.api_key_env):
        overrides[f"MEMROI_{upper}_API_KEY"] = os.environ[arm.api_key_env]
    return overrides


def _drain_adapter_usage(adapter: Any, total: Usage) -> tuple[Usage, bool]:
    drain = getattr(adapter, "drain_usage", None)
    if not callable(drain):
        return total, False
    chunk = drain()
    if chunk is None:
        return total, False
    if not isinstance(chunk, Usage):
        raise TypeError("drain_usage() must return Usage or None")
    return total.add(chunk), True


def _drain_proxy_usage(proxy: ServiceMeteringProxy | None, total: Usage) -> tuple[Usage, bool]:
    if proxy is None:
        return total, False
    chunk = proxy.drain_usage()
    if chunk is None:
        return total, False
    return total.add(chunk), True


def _run_single_arm(
    spec: ExperimentSpec,
    arm: ArmSpec,
    corpus: dict[str, Any],
    rubric_by_id: dict[str, dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    answer_key: dict[str, dict[str, str]],
    arm_dir: Path,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = arm_dir / "checkpoint.json"
    manifest_path = arm_dir / "manifest.json"
    metrics_path = arm_dir / "metrics.json"
    expected_spec_sha = spec.sha256()

    if resume and manifest_path.is_file() and metrics_path.is_file() and not checkpoint_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("spec_sha256") != expected_spec_sha:
            raise ValueError(
                f"cannot resume completed bundle in {arm_dir}: spec_sha256 mismatch"
            )
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    if resume and checkpoint_path.is_file():
        pre_ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if pre_ckpt.get("spec_sha256") != expected_spec_sha:
            raise ValueError(
                f"cannot resume checkpoint in {arm_dir}: spec_sha256 mismatch"
            )

    calls_path = arm_dir / "calls.jsonl"
    saved_env = dict(os.environ)
    os.environ.update(_arm_env_overrides(arm))
    proxy: ServiceMeteringProxy | None = None
    provider = _build_agent_provider(spec, answer_key)
    def _build_judge() -> tuple[Any, SemanticJudge | None]:
        if spec.execution.scoring_mode == "semantic" and spec.agent_llm.provider != "mock":
            judge_api_key = (
                os.environ.get(spec.agent_llm.api_key_env)
                if spec.agent_llm.api_key_env
                else None
            )
            j_provider = OpenAICompatibleProvider(
                base_url=str(spec.agent_llm.base_url),
                model=str(spec.agent_llm.model),
                api_key=judge_api_key,
                timeout_s=spec.agent_llm.timeout_s,
                use_response_format=spec.agent_llm.structured_output_mode != "prompt_only",
                reasoning_effort=spec.agent_llm.reasoning_effort,
                temperature=spec.agent_llm.temperature,
                route=spec.agent_llm.route,
                allow_fallbacks=spec.agent_llm.allow_fallbacks,
                service_tier=spec.agent_llm.service_tier,
                max_retries=6,
            )
            return j_provider, SemanticJudge(
                j_provider, model_label=str(spec.agent_llm.model or "")
            )
        return None, None

    cfg = Config.from_env()
    adapter_opts = dict(arm.adapter_options)
    if arm.base_url and "base_url" not in adapter_opts:
        adapter_opts["base_url"] = arm.base_url
    if arm.mode and "mode" not in adapter_opts:
        adapter_opts["mode"] = arm.mode
    if arm.api_key_env and os.environ.get(arm.api_key_env) and "api_key" not in adapter_opts:
        adapter_opts["api_key"] = os.environ[arm.api_key_env]

    def _build_worker_adapter() -> Any:
        return get_adapter(arm.adapter, cfg, options=adapter_opts)

    judge_provider, judge = _build_judge()
    adapter = _build_worker_adapter()
    adapter_label = (
        str(getattr(adapter, "name", "") or arm.adapter)
        if ":" in arm.adapter
        else arm.adapter
    )
    ledger = JsonlLedger(None)
    attempts = AttemptGuard(spec.execution.max_attempts, ledger)
    budget = BudgetGuard(spec.execution.budget_cap_usd, ledger)

    key_profiles: list[tuple[str, str, str]] = []
    for role, profile in (("agent", spec.agent_llm), ("memory", spec.memory_llm)):
        if profile.api_key_env and os.environ.get(profile.api_key_env):
            if profile.provider == "openrouter" or (
                profile.base_url and "openrouter.ai" in profile.base_url
            ):
                key_profiles.append((role, "openrouter", os.environ[profile.api_key_env]))
    keys = openrouter_keys(*key_profiles)
    billing_before = capture_key_usage(keys) if keys else None

    completed_scenarios: list[str] = []
    completed_scenario_set: set[str] = set()
    probe_records: list[dict[str, Any]] = []
    ingest_latencies: list[float] = []
    retrieve_latencies: list[float] = []
    answer_latencies: list[float] = []
    rounds_total = 0
    dropped_rounds: list[dict[str, Any]] = []

    agent_usage = Usage()
    adapter_memory_usage = Usage()
    adapter_reported = False
    proxy_reported = False
    prior_proxy_chat_usage = Usage()
    prior_proxy_embedding_usage = Usage()
    prior_proxy_provider_cost: float | None = None
    actual_agent_cost: float | None = None
    baseline_tokens = 0
    prior_billing_segments: list[dict[str, Any]] = []

    if resume and checkpoint_path.is_file():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if ckpt.get("adapter") != adapter_label:
            adapter.close()
            provider.close()
            os.environ.clear()
            os.environ.update(saved_env)
            raise ValueError(
                f"cannot resume checkpoint in {arm_dir}: adapter mismatch ({ckpt.get('adapter')} != {adapter_label})"
            )
        completed_scenarios = list(ckpt.get("completed_scenarios") or [])
        completed_scenario_set = set(completed_scenarios)
        probe_records = list(ckpt.get("probe_records") or [])
        ingest_latencies = [float(x) for x in (ckpt.get("ingest_latencies") or [])]
        retrieve_latencies = [float(x) for x in (ckpt.get("retrieve_latencies") or [])]
        answer_latencies = [float(x) for x in (ckpt.get("answer_latencies") or [])]
        rounds_total = int(ckpt.get("rounds_total") or 0)
        dropped_rounds = list(ckpt.get("dropped_rounds") or [])
        agent_usage = _usage_from_dict(ckpt.get("agent_usage"))
        adapter_memory_usage = _usage_from_dict(ckpt.get("adapter_memory_usage"))
        adapter_reported = bool(ckpt.get("adapter_reported", False))
        proxy_reported = bool(ckpt.get("proxy_reported", False))
        prior_proxy_chat_usage = _usage_from_dict(ckpt.get("proxy_chat_usage"))
        prior_proxy_embedding_usage = _usage_from_dict(ckpt.get("proxy_embedding_usage"))
        if ckpt.get("proxy_provider_cost") is not None:
            prior_proxy_provider_cost = float(ckpt["proxy_provider_cost"])
        if ckpt.get("actual_agent_cost") is not None:
            actual_agent_cost = float(ckpt["actual_agent_cost"])
        baseline_tokens = int(ckpt.get("baseline_tokens") or 0)
        prior_billing_segments = list(ckpt.get("billing_segments") or [])
        if not calls_path.is_file():
            calls_path.write_text("", encoding="utf-8")
    else:
        calls_path.write_text("", encoding="utf-8")
        if checkpoint_path.exists():
            checkpoint_path.unlink()

    scenario_filter = set(spec.scenario_filter)
    probe_filter = set(spec.probe_filter)

    effective_token_cap = (
        None if arm.adapter == "raw_history" else spec.execution.injection_token_cap
    )
    action_agent = ActionLoopAgent(
        injection_token_cap=effective_token_cap,
        max_action_steps=spec.execution.max_action_steps,
        max_protocol_repairs=spec.execution.max_protocol_repairs,
        max_tokens=spec.agent_llm.max_tokens,
        cli_simulator=(spec.execution.agent_mode == "cli_simulator"),
    )

    completed_cleanly = False

    def _build_checkpoint_payload(
        *,
        p_chat: Usage,
        p_emb: Usage,
        p_cost: float | None,
        billing_segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        combined_proxy_cost: float | None = None
        if prior_proxy_provider_cost is not None or p_cost is not None:
            combined_proxy_cost = round(
                (prior_proxy_provider_cost or 0.0) + (p_cost or 0.0), 10
            )
        return {
            "schema_version": 1,
            "spec_sha256": expected_spec_sha,
            "adapter": adapter_label,
            "completed_scenarios": list(completed_scenarios),
            "probe_records": list(probe_records),
            "ingest_latencies": list(ingest_latencies),
            "retrieve_latencies": list(retrieve_latencies),
            "answer_latencies": list(answer_latencies),
            "rounds_total": rounds_total,
            "dropped_rounds": list(dropped_rounds),
            "agent_usage": agent_usage.as_dict(),
            "adapter_memory_usage": adapter_memory_usage.as_dict(),
            "adapter_reported": adapter_reported,
            "proxy_reported": proxy_reported,
            "proxy_chat_usage": prior_proxy_chat_usage.add(p_chat).as_dict(),
            "proxy_embedding_usage": prior_proxy_embedding_usage.add(p_emb).as_dict(),
            "proxy_provider_cost": combined_proxy_cost,
            "actual_agent_cost": actual_agent_cost,
            "baseline_tokens": baseline_tokens,
            "billing_segments": list(billing_segments),
        }

    last_committed_checkpoint = _build_checkpoint_payload(
        p_chat=Usage(),
        p_emb=Usage(),
        p_cost=None,
        billing_segments=prior_billing_segments,
    )

    state_lock = threading.Lock()
    live_agent_usage = agent_usage

    def _execute_case(
        case: dict[str, Any],
        plan: list[dict[str, Any]],
        worker_adapter: Any,
        worker_provider: Any,
    ) -> dict[str, Any]:
        worker_adapter.reset()
        history_contents: list[str] = []
        scenario_calls: list[dict[str, Any]] = []
        local_probes: list[dict[str, Any]] = []
        local_ingest_lat: list[float] = []
        local_retrieve_lat: list[float] = []
        local_answer_lat: list[float] = []
        local_dropped: list[dict[str, Any]] = []
        local_agent_usage = Usage()
        local_adapter_mem_usage = Usage()
        local_adapter_reported = False
        local_proxy_reported = False
        local_actual_agent_cost: float | None = None
        local_baseline_tokens = 0
        local_rounds_total = 0
        round_ordinal = 0

        for step in plan:
            if step["kind"] == "ingest":
                batches = (
                    lifecycle_rounds(step["events"])
                    if spec.execution.ingest_granularity == "round"
                    else [[event] for event in step["events"]]
                )
                for batch in batches:
                    round_ordinal += 1
                    local_rounds_total += 1
                    t0 = time.monotonic()
                    try:
                        worker_adapter.ingest(batch)
                    except Exception as exc:  # noqa: BLE001
                        local_ingest_lat.append((time.monotonic() - t0) * 1000.0)
                        local_dropped.append(
                            {
                                "scenario_id": case["id"],
                                "round_id": f"{case['id']}-R{round_ordinal}",
                                "events": len(batch),
                                "chars": sum(
                                    len(str(ev.get("content", ""))) for ev in batch
                                ),
                                "error": f"{type(exc).__name__}: {exc}"[:300],
                            }
                        )
                        local_adapter_mem_usage, rep = _drain_adapter_usage(
                            worker_adapter, local_adapter_mem_usage
                        )
                        local_adapter_reported = local_adapter_reported or rep
                        _, prep = _drain_proxy_usage(proxy, Usage())
                        local_proxy_reported = local_proxy_reported or prep
                        continue
                    local_ingest_lat.append((time.monotonic() - t0) * 1000.0)
                    local_adapter_mem_usage, rep = _drain_adapter_usage(
                        worker_adapter, local_adapter_mem_usage
                    )
                    local_adapter_reported = local_adapter_reported or rep
                    _, prep = _drain_proxy_usage(proxy, Usage())
                    local_proxy_reported = local_proxy_reported or prep
                for event in step["events"]:
                    history_contents.append(str(event.get("content", "")))
                continue

            pid = step["probe_id"]
            if probe_filter and pid not in probe_filter:
                continue
            with state_lock:
                attempts.start(pid)
            view = step["agent_view"]
            goal = str(view["goal"])
            fields = step["fields"]
            local_baseline_tokens += (
                len(goal) // 4
                + sum(len(content) for content in history_contents) // 4
            )

            t0 = time.monotonic()
            context = worker_adapter.retrieve(goal, top_k=spec.execution.top_k)
            local_retrieve_lat.append((time.monotonic() - t0) * 1000.0)
            local_adapter_mem_usage, rep = _drain_adapter_usage(
                worker_adapter, local_adapter_mem_usage
            )
            local_adapter_reported = local_adapter_reported or rep
            _, prep = _drain_proxy_usage(proxy, Usage())
            local_proxy_reported = local_proxy_reported or prep

            if spec.execution.agent_mode in {"action_loop", "cli_simulator"}:
                probe_res: AgentProbeResult = action_agent.run_probe(
                    provider=worker_provider,
                    probe_id=pid,
                    goal=goal,
                    context=context,
                    fields=fields,
                    agent_view=view,
                )
            else:
                probe_res = run_single_shot_probe(
                    provider=worker_provider,
                    probe_id=pid,
                    goal=goal,
                    context=context,
                    fields=fields,
                    agent_view=view,
                    injection_token_cap=effective_token_cap,
                )

            local_answer_lat.append(probe_res.latency_ms)
            local_agent_usage = local_agent_usage.add(probe_res.usage)
            if probe_res.provider_cost_usd is not None:
                local_actual_agent_cost = (
                    (local_actual_agent_cost or 0.0) + probe_res.provider_cost_usd
                )
            scenario_calls.extend(probe_res.calls)

            normalized = normalize_provider_answer(probe_res.answer, fields, view)
            verdict = evaluate_answer(
                gold_by_id[pid], normalized, rubric_probe=rubric_by_id[pid]
            )

            with state_lock:
                nonlocal live_agent_usage
                live_agent_usage = live_agent_usage.add(probe_res.usage)
                agent_usd_so_far = spec.agent_llm.pricing.cost_usd(live_agent_usage)
                mem_llm_so_far = (
                    spec.memory_llm.pricing.cost_usd(
                        prior_proxy_chat_usage.add(proxy.chat_usage)
                    )
                    if proxy is not None
                    else spec.memory_llm.pricing.cost_usd(prior_proxy_chat_usage)
                )
                emb_so_far = (
                    spec.embedding.pricing.cost_usd(
                        prior_proxy_embedding_usage.add(proxy.embedding_usage),
                        is_embedding=True,
                    )
                    if proxy is not None
                    else spec.embedding.pricing.cost_usd(
                        prior_proxy_embedding_usage, is_embedding=True
                    )
                )
                projected = agent_usd_so_far + mem_llm_so_far + emb_so_far
                budget.check(projected)

            local_probes.append(
                {
                    "probe_id": pid,
                    "scenario_id": case["id"],
                    "group": case["group"],
                    "checkpoint": _checkpoint_label(pid),
                    "context_items": probe_res.context_items,
                    "injection_tokens": probe_res.injection_tokens,
                    "rendered_prompt_sha256": probe_res.rendered_prompt_sha256,
                    "steps": probe_res.steps,
                    "protocol_repairs": probe_res.protocol_repairs,
                    "answer": normalized,
                    "verdict": verdict,
                    "usage": probe_res.usage.as_dict(),
                    "latency_ms": probe_res.latency_ms,
                }
            )

        return {
            "case_id": case["id"],
            "probes": local_probes,
            "ingest_latencies": local_ingest_lat,
            "retrieve_latencies": local_retrieve_lat,
            "answer_latencies": local_answer_lat,
            "dropped_rounds": local_dropped,
            "agent_usage": local_agent_usage,
            "adapter_memory_usage": local_adapter_mem_usage,
            "adapter_reported": local_adapter_reported,
            "proxy_reported": local_proxy_reported,
            "actual_agent_cost": local_actual_agent_cost,
            "baseline_tokens": local_baseline_tokens,
            "rounds_total": local_rounds_total,
            "calls": scenario_calls,
        }

    def _commit_case_result(result: dict[str, Any]) -> None:
        nonlocal rounds_total, agent_usage, adapter_memory_usage, adapter_reported, proxy_reported, actual_agent_cost, baseline_tokens, last_committed_checkpoint
        with state_lock:
            probe_records.extend(result["probes"])
            ingest_latencies.extend(result["ingest_latencies"])
            retrieve_latencies.extend(result["retrieve_latencies"])
            answer_latencies.extend(result["answer_latencies"])
            rounds_total += result["rounds_total"]
            dropped_rounds.extend(result["dropped_rounds"])
            agent_usage = agent_usage.add(result["agent_usage"])
            adapter_memory_usage = adapter_memory_usage.add(result["adapter_memory_usage"])
            adapter_reported = adapter_reported or result["adapter_reported"]
            proxy_reported = proxy_reported or result["proxy_reported"]
            if result["actual_agent_cost"] is not None:
                actual_agent_cost = (
                    (actual_agent_cost or 0.0) + result["actual_agent_cost"]
                )
            baseline_tokens += result["baseline_tokens"]

            if result["calls"]:
                with calls_path.open("a", encoding="utf-8") as handle:
                    for item in result["calls"]:
                        handle.write(
                            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
                        )
            completed_scenarios.append(result["case_id"])
            completed_scenario_set.add(result["case_id"])
            last_committed_checkpoint = _build_checkpoint_payload(
                p_chat=proxy.chat_usage if proxy is not None else Usage(),
                p_emb=proxy.embedding_usage if proxy is not None else Usage(),
                p_cost=proxy.provider_cost_usd if proxy is not None else None,
                billing_segments=prior_billing_segments,
            )
            _write_json_atomic(checkpoint_path, last_committed_checkpoint)

    def _run_parallel_case(case: dict[str, Any], plan: list[dict[str, Any]]) -> dict[str, Any]:
        w_adapter = _build_worker_adapter()
        w_provider = _build_agent_provider(spec, answer_key)
        try:
            res = _execute_case(case, plan, w_adapter, w_provider)
        finally:
            w_adapter.close()
            w_provider.close()
        _commit_case_result(res)
        return res

    try:
        proxy = _build_proxy_for_arm(spec, arm, calls_path)
        if proxy is not None:
            proxy_url = proxy.start()
            os.environ["MEMROI_ACTIVE_PROXY_URL"] = proxy_url

        pending_cases: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for case in corpus["scenarios"]:
            if scenario_filter and case["id"] not in scenario_filter:
                continue
            if case["id"] in completed_scenario_set:
                continue
            plan = public_replay({"stages": case["stages"]})
            if probe_filter:
                matching = [
                    step["probe_id"]
                    for step in plan
                    if step["kind"] != "ingest" and step["probe_id"] in probe_filter
                ]
                if not matching:
                    continue
            pending_cases.append((case, plan))

        concurrency = max(1, int(spec.execution.scenario_concurrency))
        if concurrency == 1 or len(pending_cases) <= 1:
            for case, plan in pending_cases:
                res = _execute_case(case, plan, adapter, provider)
                _commit_case_result(res)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [
                    executor.submit(_run_parallel_case, case, plan)
                    for case, plan in pending_cases
                ]
                for fut in as_completed(futures):
                    fut.result()
        completed_cleanly = True
    finally:
        seg_proxy_chat = proxy.chat_usage if proxy is not None else Usage()
        seg_proxy_embedding = proxy.embedding_usage if proxy is not None else Usage()
        seg_proxy_cost = proxy.provider_cost_usd if proxy is not None else None
        if proxy is not None:
            proxy.stop()
        adapter.close()
        provider.close()
        os.environ.clear()
        os.environ.update(saved_env)

        current_segment_billing: dict[str, Any]
        if billing_before is not None and keys:
            billing_after = capture_key_usage(keys)
            current_segment_billing = reconcile_key_usage(billing_before, billing_after)
        else:
            current_segment_billing = {"status": "not_applicable"}

        try:
            if completed_cleanly and judge is not None:
                for rec in probe_records:
                    pid = rec["probe_id"]
                    goal = str(gold_by_id[pid]["agent_view"]["goal"])
                    rec["verdict"] = judge.evaluate_probe(
                        gold_by_id[pid],
                        rec["answer"],
                        rubric_probe=rubric_by_id[pid],
                        goal=goal,
                    )
        finally:
            if judge_provider is not None:
                judge_provider.close()

        if not completed_cleanly and (
            completed_scenarios or (billing_before is not None and keys)
        ):
            updated_segments = list(prior_billing_segments)
            if billing_before is not None and keys:
                updated_segments.append(current_segment_billing)
            crash_ckpt = dict(last_committed_checkpoint)
            crash_ckpt["billing_segments"] = updated_segments
            crash_ckpt["proxy_reported"] = proxy_reported
            crash_ckpt["proxy_chat_usage"] = prior_proxy_chat_usage.add(
                seg_proxy_chat
            ).as_dict()
            crash_ckpt["proxy_embedding_usage"] = prior_proxy_embedding_usage.add(
                seg_proxy_embedding
            ).as_dict()
            if prior_proxy_provider_cost is not None or seg_proxy_cost is not None:
                crash_ckpt["proxy_provider_cost"] = round(
                    (prior_proxy_provider_cost or 0.0) + (seg_proxy_cost or 0.0), 10
                )
            _write_json_atomic(checkpoint_path, crash_ckpt)

    proxy_chat_usage = prior_proxy_chat_usage.add(seg_proxy_chat)
    proxy_embedding_usage = prior_proxy_embedding_usage.add(seg_proxy_embedding)
    proxy_provider_cost: float | None = None
    if prior_proxy_provider_cost is not None or seg_proxy_cost is not None:
        proxy_provider_cost = round(
            (prior_proxy_provider_cost or 0.0) + (seg_proxy_cost or 0.0), 10
        )

    billing_summary: dict[str, Any]
    if prior_billing_segments:
        segments = list(prior_billing_segments)
        if billing_before is not None and keys:
            segments.append(current_segment_billing)
        billing_summary = (
            combine_key_usage_segments(segments)
            if segments
            else {"status": "not_applicable"}
        )
    else:
        billing_summary = current_segment_billing

    # Deterministic corpus order for probes and dropped rounds
    gold_order = {pid: idx for idx, pid in enumerate(gold_by_id)}
    probe_records.sort(key=lambda rec: gold_order.get(rec["probe_id"], len(gold_order)))
    scenario_order = {sc["id"]: idx for idx, sc in enumerate(corpus["scenarios"])}
    dropped_rounds.sort(
        key=lambda row: (scenario_order.get(row["scenario_id"], len(scenario_order)), row["round_id"])
    )

    # Combine metrics across probes
    probes_passed = sum(1 for r in probe_records if r["verdict"]["success"])
    probes_total = len(probe_records)
    fields_total = 0
    fields_correct = 0
    stale_forbidden = 0
    incorrect_fields = 0
    invalid_answers = 0
    total_repairs = 0

    by_family: dict[str, dict[str, int]] = {}
    by_checkpoint: dict[str, dict[str, int]] = {}

    for rec in probe_records:
        pid = rec["probe_id"]
        n_fields = len(gold_by_id[pid]["expected"])
        fields_total += n_fields
        verdict = rec["verdict"]
        total_repairs += rec["protocol_repairs"]

        if verdict.get("status") != "completed":
            invalid_answers += 1
            n_correct = 0
        else:
            bad_set = set(verdict.get("incorrect_fields", [])) | set(
                verdict.get("forbidden_current_fields", [])
            )
            n_correct = max(0, n_fields - len(bad_set))
            incorrect_fields += len(verdict.get("incorrect_fields", []))
            stale_forbidden += len(verdict.get("forbidden_current_fields", []))
        fields_correct += n_correct

        for bucket_map, key in (
            (by_family, rec["group"]),
            (by_checkpoint, rec["checkpoint"]),
        ):
            bucket = bucket_map.setdefault(
                key,
                {"passed": 0, "total": 0, "fields_correct": 0, "fields_total": 0},
            )
            bucket["total"] += 1
            if verdict["success"]:
                bucket["passed"] += 1
            bucket["fields_correct"] += n_correct
            bucket["fields_total"] += n_fields

    is_baseline = arm.adapter in {"raw_history", "no_memory", "sqlite_fts5"}
    if is_baseline:
        cost_scope = "agent_only"
        memory_cost_status = "not_applicable"
        mem_llm_usage_out: dict[str, int] | None = None
        emb_usage_out: dict[str, int] | None = None
        mem_llm_for_cost = Usage()
        emb_for_cost = Usage()
    elif proxy_reported:
        cost_scope = "agent+memory"
        memory_cost_status = "proxy_metered"
        mem_llm_usage_out = proxy_chat_usage.as_dict()
        emb_usage_out = proxy_embedding_usage.as_dict()
        mem_llm_for_cost = proxy_chat_usage
        emb_for_cost = proxy_embedding_usage
    elif adapter_reported:
        cost_scope = "agent+memory"
        memory_cost_status = "adapter_reported"
        mem_llm_usage_out = adapter_memory_usage.as_dict()
        emb_usage_out = None
        mem_llm_for_cost = adapter_memory_usage
        emb_for_cost = Usage()
    else:
        cost_scope = "agent_only"
        memory_cost_status = "unmetered"
        mem_llm_usage_out = None
        emb_usage_out = None
        mem_llm_for_cost = Usage()
        emb_for_cost = Usage()

    # Three-layer cost accounting
    model_agent_usd = spec.agent_llm.pricing.cost_usd(agent_usage)
    model_mem_usd = (
        spec.memory_llm.pricing.cost_usd(mem_llm_for_cost)
        if not is_baseline and (proxy_reported or adapter_reported)
        else Decimal(0)
    )
    model_emb_usd = (
        spec.embedding.pricing.cost_usd(emb_for_cost, is_embedding=True)
        if not is_baseline and proxy_reported
        else Decimal(0)
    )
    model_total_usd = model_agent_usd + model_mem_usd + model_emb_usd

    ref_agent_usd = spec.reference_pricing.cost_usd(agent_usage)
    ref_mem_usd = (
        spec.reference_pricing.cost_usd(mem_llm_for_cost)
        if not is_baseline and (proxy_reported or adapter_reported)
        else Decimal(0)
    )
    ref_emb_usd = (
        spec.reference_pricing.cost_usd(emb_for_cost, is_embedding=True)
        if not is_baseline and proxy_reported
        else Decimal(0)
    )
    ref_total_usd = ref_agent_usd + ref_mem_usd + ref_emb_usd

    actual_total: float | None = None
    if actual_agent_cost is not None or proxy_provider_cost is not None:
        actual_total = round(
            (actual_agent_cost or 0.0) + (proxy_provider_cost or 0.0), 10
        )

    adapter_mode = getattr(adapter, "mode", "live")
    adapter_version = arm.version or getattr(adapter, "version", None)
    deviations = list(getattr(adapter, "deviations", None) or [])
    limits = dict(getattr(adapter, "limits", None) or {})
    parity_status = (
        "non-parity" if adapter_mode in {"fallback", "mock"} or deviations else "parity"
    )
    metering_point = (
        "provider_boundary+service_proxy" if proxy_reported else "provider_boundary"
    )

    manifest = {
        "schema_version": 3,
        "protocol": "memroi-0.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "self_test": spec.agent_llm.provider == "mock",
        "spec": spec.to_dict(),
        "spec_sha256": spec.sha256(),
        "corpus_sha256": hashlib.sha256(
            spec.corpus_path.read_bytes()
        ).hexdigest(),
        "rubric_sha256": hashlib.sha256(
            spec.rubric_path.read_bytes()
        ).hexdigest(),
        "arm": {
            "adapter": adapter_label,
            "adapter_version": adapter_version,
            "adapter_mode": adapter_mode,
            "deviations": deviations,
            "limits": limits,
            "parity_status": parity_status,
            "metering_point": metering_point,
            "notes": arm.notes,
        },
    }

    metrics = {
        "adapter": adapter_label,
        "probes_passed": probes_passed,
        "probes_total": probes_total,
        "fields_correct": fields_correct,
        "fields_total": fields_total,
        "by_family": by_family,
        "by_checkpoint": by_checkpoint,
        "error_taxonomy": {
            "stale_forbidden_fields": stale_forbidden,
            "incorrect_fields": incorrect_fields,
            "invalid_answers": invalid_answers,
            "protocol_repairs": total_repairs,
        },
        "ingest_health": {
            "rounds_total": rounds_total,
            "rounds_succeeded": rounds_total - len(dropped_rounds),
            "dropped_rounds_count": len(dropped_rounds),
            "dropped_rounds": dropped_rounds,
        },
        "tokens": {
            "agent": agent_usage.as_dict(),
            "memory_llm": mem_llm_usage_out,
            "embedding": emb_usage_out,
            "cache_hit_rate": (
                round(agent_usage.cached_input_tokens / agent_usage.input_tokens, 6)
                if agent_usage.input_tokens
                else 0.0
            ),
        },
        "costs": {
            "cost_scope": cost_scope,
            "memory_cost_status": memory_cost_status,
            "actual_provider_usd": actual_total,
            "model_priced_usd": {
                "agent": _money(model_agent_usd),
                "memory_llm": _money(model_mem_usd),
                "embedding": _money(model_emb_usd),
                "total": _money(model_total_usd),
            },
            "reference_usd": {
                "agent": _money(ref_agent_usd),
                "memory_llm": _money(ref_mem_usd),
                "embedding": _money(ref_emb_usd),
                "total": _money(ref_total_usd),
            },
            "cost_per_correct_probe": (
                _money(model_total_usd / Decimal(probes_passed))
                if probes_passed
                else None
            ),
            "cost_per_correct_field": (
                _money(model_total_usd / Decimal(fields_correct))
                if fields_correct
                else None
            ),
            "baseline_input_tokens": baseline_tokens,
            "token_amplification_vs_raw_history": (
                round(agent_usage.input_tokens / baseline_tokens, 6)
                if baseline_tokens
                else 0.0
            ),
        },
        "latency_ms": {
            "ingest_total": round(sum(ingest_latencies), 2),
            "ingest_p50": _percentile(ingest_latencies, 50.0),
            "ingest_p95": _percentile(ingest_latencies, 95.0),
            "retrieve_p50": _percentile(retrieve_latencies, 50.0),
            "retrieve_p95": _percentile(retrieve_latencies, 95.0),
            "answer_p50": _percentile(answer_latencies, 50.0),
            "answer_p95": _percentile(answer_latencies, 95.0),
        },
    }

    (arm_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (arm_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (arm_dir / "probes.jsonl").write_text(
        "".join(
            json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
            for rec in probe_records
        ),
        encoding="utf-8",
    )
    (arm_dir / "billing.json").write_text(
        json.dumps(billing_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return metrics


def run_experiment(
    spec: ExperimentSpec, output_dir: Path, *, resume: bool = False
) -> dict[str, Any]:
    """Execute every arm in ``spec`` and write scientific bundles to ``output_dir``."""
    corpus = load_corpus(spec.corpus_path)
    rubric = json.loads(spec.rubric_path.read_text(encoding="utf-8"))
    rubric_by_id = {probe["id"]: probe for probe in rubric["probes"]}
    gold_by_id: dict[str, dict[str, Any]] = {}
    for case in corpus["scenarios"]:
        for stage in case["stages"]:
            for probe in stage.get("probes", []):
                gold_by_id[probe["id"]] = probe
    if set(gold_by_id) != set(rubric_by_id):
        raise ValueError("rubric probe ids differ from corpus probe ids")
    answer_key = {pid: dict(probe["expected"]) for pid, probe in rubric_by_id.items()}

    exp_dir = output_dir / spec.name
    arm_metrics: list[dict[str, Any]] = []
    repeats = max(1, int(spec.execution.repeats))
    for arm in spec.arms:
        arm_dir = exp_dir / _safe_arm_dirname(arm.adapter)
        if repeats == 1:
            metrics = _run_single_arm(
                spec,
                arm,
                corpus,
                rubric_by_id,
                gold_by_id,
                answer_key,
                arm_dir,
                resume=resume,
            )
        else:
            repeat_dirs: list[Path] = []
            per_repeat: list[dict[str, Any]] = []
            for rep_idx in range(1, repeats + 1):
                rep_dir = arm_dir / f"rep-{rep_idx}"
                rep_metrics = _run_single_arm(
                    spec,
                    arm,
                    corpus,
                    rubric_by_id,
                    gold_by_id,
                    answer_key,
                    rep_dir,
                    resume=resume,
                )
                repeat_dirs.append(rep_dir)
                per_repeat.append(rep_metrics)
            metrics = _aggregate_repeat_bundles(arm_dir, repeat_dirs, per_repeat)
        arm_metrics.append(metrics)

    return {"experiment": spec.name, "output_dir": str(exp_dir), "arms": arm_metrics}
