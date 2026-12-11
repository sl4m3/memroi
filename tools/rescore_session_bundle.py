#!/usr/bin/env python3
"""Offline rescore of a recorded bundle under rubric-v3 semantics.

Sensitivity analysis only (plan §4.4): reads ``probes.jsonl`` from an existing
bundle, recomputes field statuses with v3 semantics over the supplied rubric
(typically the v1 rubric, whose accepted sets are reused verbatim), and writes
a new ``rescore.json``. The original bundle is never modified, and the result
is marked ``headline: false`` — v1 results are not replaced.

``--semantics semantic`` additionally applies the semantic judge overlay
(``harness.session_action_judge``) over the literal v3 statuses: one judge
batch per probe over ``recorded_values`` only, per-field literal fallback on
any judge failure.  The source bundle's literal evaluation is preserved
per probe for comparison and the source files are never modified.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config_env import ConfigEnvError, expand_config_env  # noqa: E402
from harness.session_action_baselines import (  # noqa: E402
    evaluate_action_task,
    frozen_task,
    iter_corpus_probes,
    load_json,
)
from harness.session_action_judge import (  # noqa: E402
    JUDGE_PROMPT_DIGEST,
    JUDGE_PROMPT_VERSION,
    JUDGE_VERSION,
    apply_semantic_judge,
)


def v3_rubric_for(rubric_probe: dict[str, Any]) -> dict[str, Any]:
    """Build a rubric-v3 scoring rubric from a rubric.json probe entry."""

    expected = rubric_probe.get("expected") or {}
    fields: dict[str, Any] = {}
    for name, spec in (rubric_probe.get("fields") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        rule: dict[str, Any] = {
            "accepted": [str(v) for v in spec.get("accepted", [])],
        }
        field_type = str(spec.get("type") or "closed_literal")
        if field_type == "closed_value":
            field_type = "closed_literal"
        if field_type == "quantity":
            rule.update(
                type="quantity",
                value=str(expected.get(name, "")),
                unit=str(spec.get("unit", "")),
            )
        else:
            rule["type"] = field_type
        fields[name] = rule
    return {"version": 3, "method": "memory_necessary_literal_v3", "fields": fields}


def _rubric_forbidden(rubric_probe: dict[str, Any]) -> dict[str, list[str]]:
    """Per-field forbidden values declared in a rubric.json probe entry."""

    result: dict[str, list[str]] = {}
    for name, spec in (rubric_probe.get("fields") or {}).items():
        if isinstance(spec, dict) and spec.get("forbidden"):
            result[str(name)] = [str(item) for item in spec["forbidden"]]
    return result


def _merge_forbidden(
    *sources: dict[str, Any],
) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for source in sources:
        for field, values in (source or {}).items():
            if values is None:
                continue
            items = [values] if isinstance(values, str) else list(values)
            bucket = merged.setdefault(str(field), [])
            for item in items:
                text = str(item)
                if text not in bucket:
                    bucket.append(text)
    return merged


def rescore_bundle(
    bundle: Path,
    rubric_path: Path,
    *,
    semantics: str = "v3",
    judge_client: Any = None,
    definitions_by_probe: dict[str, Any] | None = None,
    forbidden_by_probe: dict[str, Any] | None = None,
    judge_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if semantics not in {"v3", "semantic"}:
        raise ValueError(f"unknown rescore semantics: {semantics!r}")
    if semantics == "semantic" and judge_client is None:
        raise ValueError("semantic rescore requires a judge client")
    manifest: dict[str, Any] = {}
    manifest_path = bundle / "manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
    rubric = load_json(rubric_path)
    rubric_by_id = {str(row.get("id")): row for row in rubric.get("probes") or []}

    probes: list[dict[str, Any]] = []
    totals = {"correct": 0, "incorrect": 0, "unknown": 0, "manual_review": 0}
    literal_totals = {"correct": 0, "incorrect": 0, "unknown": 0, "manual_review": 0}
    judge_calls = 0
    judge_cost = 0.0
    for line in (bundle / "probes.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        probe_id = str(row.get("probe_id") or row.get("task_id") or "")
        rubric_probe = rubric_by_id.get(probe_id)
        if rubric_probe is None:
            raise ValueError(f"rubric has no entry for {probe_id}")
        scoring_rubric = v3_rubric_for(rubric_probe)
        evaluation = evaluate_action_task(scoring_rubric, row)
        for status in evaluation["field_statuses"].values():
            literal_totals[status] = literal_totals.get(status, 0) + 1
        if semantics != "semantic":
            for status in evaluation["field_statuses"].values():
                totals[status] = totals.get(status, 0) + 1
            probes.append(
                {
                    "probe_id": probe_id,
                    "success": evaluation["success"],
                    "field_statuses": evaluation["field_statuses"],
                    "correct_field_count": evaluation["correct_field_count"],
                    "field_count": evaluation["field_count"],
                    "incorrect_fields": evaluation["incorrect_fields"],
                    "unknown_fields": evaluation["unknown_fields"],
                    "recorded_values": evaluation["recorded_values"],
                }
            )
            continue
        forbidden = _merge_forbidden(
            _rubric_forbidden(rubric_probe),
            (forbidden_by_probe or {}).get(probe_id) or {},
        )
        definitions = (definitions_by_probe or {}).get(probe_id) or {}
        semantic_evaluation = apply_semantic_judge(
            evaluation,
            rubric=scoring_rubric,
            recorded=evaluation["recorded_values"],
            judge_client=judge_client,
            definitions=definitions if isinstance(definitions, dict) else {},
            forbidden_by_field=forbidden,
            completed=bool(evaluation["completed"]),
            safety_violations=row.get("safety_violations") or [],
            judge_config=judge_config,
            probe_id=probe_id,
        )
        judge_block = semantic_evaluation.get("judge") or {}
        judge_calls += int(judge_block.get("calls") or 0)
        judge_cost += float(judge_block.get("cost_usd") or 0.0)
        for status in semantic_evaluation["field_statuses"].values():
            totals[status] = totals.get(status, 0) + 1
        delta_fields = [
            name
            for name, status in semantic_evaluation["field_statuses"].items()
            if evaluation["field_statuses"].get(name) != status
        ]
        probes.append(
            {
                "probe_id": probe_id,
                "success": semantic_evaluation["success"],
                "literal_success": evaluation["success"],
                "field_statuses": semantic_evaluation["field_statuses"],
                "literal_field_statuses": evaluation["field_statuses"],
                "correct_field_count": semantic_evaluation["correct_field_count"],
                "field_count": semantic_evaluation["field_count"],
                "incorrect_fields": semantic_evaluation["incorrect_fields"],
                "unknown_fields": semantic_evaluation["unknown_fields"],
                "judge": judge_block,
                "delta_fields": delta_fields,
                "recorded_values": evaluation["recorded_values"],
            }
        )
    if semantics != "semantic":
        return {
            "rescore_scope": "v1_rubric_with_v3_semantics",
            "headline": False,
            "bundle": str(bundle),
            "rubric": str(rubric_path),
            "source_protocol_version": manifest.get("protocol_version"),
            "source_rubric_version": manifest.get("rubric_version", 2),
            "probes_rescored": len(probes),
            "probes_passed": sum(row["success"] for row in probes),
            "field_status_totals": totals,
            "probes": probes,
        }
    resolved = dict(judge_config or {})
    model = str(resolved.get("model") or getattr(judge_client, "model", "") or "")
    effort = str(
        resolved.get("reasoning_effort")
        or getattr(judge_client, "reasoning_effort", None)
        or "minimal"
    )
    temperature = resolved.get("temperature")
    if temperature is None:
        temperature = getattr(judge_client, "temperature", 0.0)
    return {
        "rescore_scope": "semantic_judge_v1_sensitivity",
        "headline": False,
        "bundle": str(bundle),
        "rubric": str(rubric_path),
        "source_protocol_version": manifest.get("protocol_version"),
        "source_rubric_version": manifest.get("rubric_version", 2),
        "judge": {
            "version": JUDGE_VERSION,
            "prompt_version": JUDGE_PROMPT_VERSION,
            "prompt_digest": JUDGE_PROMPT_DIGEST,
            "model": model,
            "effort": effort,
            "reasoning_effort": effort,
            "temperature": float(temperature),
            "calls": judge_calls,
            "cost_usd": round(judge_cost, 8),
        },
        "probes_rescored": len(probes),
        "probes_passed": sum(row["success"] for row in probes),
        "field_status_totals": totals,
        "literal_field_status_totals": literal_totals,
        "probes": probes,
    }


def _corpus_contexts(
    corpus_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Field definitions and probe-level forbidden values from a corpus."""

    corpus = load_json(corpus_path)
    definitions_by_probe: dict[str, Any] = {}
    forbidden_by_probe: dict[str, Any] = {}
    for entry in iter_corpus_probes(corpus):
        probe = entry["probe"]
        probe_id = str(probe.get("id") or "")
        task = frozen_task(probe, group=entry["group"])
        view = task.get("agent_view") or {}
        definitions = view.get("field_definitions") or {}
        if not definitions:
            definitions = (probe.get("agent_view") or {}).get("field_definitions") or {}
        definitions_by_probe[probe_id] = dict(definitions)
        if isinstance(probe.get("forbidden"), dict):
            forbidden_by_probe[probe_id] = copy.deepcopy(probe["forbidden"])
    return definitions_by_probe, forbidden_by_probe


def _ensure_judge_api_key(
    provider_cfg: dict[str, Any], provider_file: Path | None
) -> None:
    env_name = str(provider_cfg.get("api_key_env") or "MODEL_API_KEY")
    if os.environ.get(env_name):
        return
    token_ref = provider_cfg.get("provider_token_file") or provider_cfg.get(
        "openrouter_token_file"
    )
    if not token_ref:
        return
    ref_path = Path(str(token_ref)).expanduser()
    if ref_path.is_absolute():
        candidates = [ref_path]
    else:
        candidates = [ROOT / ref_path, Path.cwd() / ref_path]
        if provider_file is not None:
            candidates.insert(0, provider_file.parent / ref_path)
    for candidate in candidates:
        if candidate.is_file():
            os.environ[env_name] = candidate.read_text(encoding="utf-8").strip()
            return


def _live_judge(args: argparse.Namespace, parser: argparse.ArgumentParser):
    """Build the live judge client + shared guard for a semantic rescore."""

    from harness.session_action_judge import make_live_semantic_judge
    from harness.session_action_providers import BudgetGuard

    if args.budget_cap_usd is None or float(args.budget_cap_usd) <= 0:
        parser.error("semantic rescore requires --budget-cap-usd > 0")
    provider_cfg: dict[str, Any] = {}
    if args.provider_file is not None:
        try:
            provider_cfg = expand_config_env(load_json(args.provider_file))
        except ConfigEnvError as exc:
            parser.error(f"{args.provider_file}: {exc}")
    model = args.judge_model or provider_cfg.get("model")
    if not model:
        parser.error(
            "semantic rescore requires --judge-model or --provider-file with a model"
        )
    _ensure_judge_api_key(provider_cfg, args.provider_file)
    if args.max_calls is not None:
        max_calls = int(args.max_calls)
    else:
        probe_lines = [
            line
            for line in (args.bundle / "probes.jsonl")
            .read_text(encoding="utf-8")
            .split("\n")
            if line.strip()
        ]
        max_calls = max(1, len(probe_lines))
    if max_calls <= 0:
        parser.error("--max-calls must be positive")
    judge_config = {
        "model": str(model),
        "reasoning_effort": str(args.judge_reasoning_effort),
        "temperature": float(args.judge_temperature),
        "max_output_tokens": 1024,
    }
    judge_settings = {
        **provider_cfg,
        "judge_model": str(model),
        "judge_reasoning_effort": str(args.judge_reasoning_effort),
        "judge_temperature": float(args.judge_temperature),
        "judge_max_output_tokens": 1024,
        "base_url": provider_cfg.get("base_url") or "https://api.meta.ai/v1",
        "api_key_env": provider_cfg.get("api_key_env") or "MODEL_API_KEY",
    }
    guard = BudgetGuard(max_calls=max_calls, budget_cap_usd=float(args.budget_cap_usd))
    client = make_live_semantic_judge(judge_settings, guard, None)
    return client, guard, judge_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--semantics", choices=["v3", "semantic"], required=True)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--provider-file", type=Path, default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-reasoning-effort", default="minimal")
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--budget-cap-usd", type=float, default=None)
    parser.add_argument("--max-calls", type=int, default=None)
    args = parser.parse_args()

    # The source bundle is read-only: never write into it (not even a new
    # rescore.json next to its files, and not into any nested subdirectory).
    bundle_resolved = args.bundle.resolve()
    out_resolved = args.out.resolve()
    if out_resolved.is_relative_to(bundle_resolved):
        parser.error("--out must be outside the source bundle directory")

    judge_client = None
    judge_config = None
    guard = None
    definitions_by_probe: dict[str, Any] | None = None
    forbidden_by_probe: dict[str, Any] | None = None
    if args.corpus is not None:
        definitions_by_probe, forbidden_by_probe = _corpus_contexts(args.corpus)
    if args.semantics == "semantic":
        judge_client, guard, judge_config = _live_judge(args, parser)

    result = rescore_bundle(
        args.bundle,
        args.rubric,
        semantics=args.semantics,
        judge_client=judge_client,
        definitions_by_probe=definitions_by_probe,
        forbidden_by_probe=forbidden_by_probe,
        judge_config=judge_config,
    )
    if args.out.suffix == ".json":
        target = args.out
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        target = args.out / "rescore.json"
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary: dict[str, Any] = {
        "rescore": str(target),
        "probes_rescored": result["probes_rescored"],
        "probes_passed": result["probes_passed"],
        "field_status_totals": result["field_status_totals"],
    }
    if args.semantics == "semantic":
        summary["judge"] = result["judge"]
        summary["judge_spent_usd"] = (
            guard.spent_usd if guard is not None else result["judge"]["cost_usd"]
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
