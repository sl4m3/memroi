#!/usr/bin/env python3
"""Run the public replay: reset → ingest → retrieve → answer → evaluate.

Gold is used only by the scorer. Probe steps are read-only and their answers
are never ingested. Agent calls are metered at the provider boundary. Since
v0.2 an adapter may also report memory token usage via ``drain_usage()``
(cost_scope "agent+memory"); without it the run stays "agent_only".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import get_adapter  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.cost import PriceTable, Usage, cost_summary, usage_cost  # noqa: E402
from harness.evaluator import evaluate_answer  # noqa: E402
from harness.guards import AttemptGuard, BudgetGuard, JsonlLedger  # noqa: E402
from harness.providers import MeteringProxy, MockProvider, OpenAICompatibleProvider  # noqa: E402
from harness.schema import load_corpus, public_replay  # noqa: E402


def _build_provider(name: str, config: Config, answer_key: dict[str, dict[str, str]]):
    if name == "mock":
        return MockProvider(answer_key)
    if name == "openai_compatible":
        if not config.agent_base_url or not config.agent_model:
            raise ValueError(
                "openai_compatible needs MEMROI_AGENT_BASE_URL and MEMROI_AGENT_MODEL"
            )
        return OpenAICompatibleProvider(
            base_url=config.agent_base_url,
            model=config.agent_model,
            api_key=config.agent_api_key,
            timeout_s=config.timeout_s,
            reasoning_effort=config.reasoning_effort,
        )
    raise ValueError(f"unknown provider: {name}")


def _usage_delta(before: Usage, after: Usage) -> Usage:
    """Per-probe agent usage; used only by opt-in reporting for bundles."""
    return Usage(
        input_tokens=after.input_tokens - before.input_tokens,
        cached_input_tokens=after.cached_input_tokens - before.cached_input_tokens,
        uncached_input_tokens=after.uncached_input_tokens
        - before.uncached_input_tokens,
        output_tokens=after.output_tokens - before.output_tokens,
        reasoning_tokens=after.reasoning_tokens - before.reasoning_tokens,
        successful_calls=after.successful_calls - before.successful_calls,
        failed_calls=after.failed_calls - before.failed_calls,
    )


def _drain_adapter_usage(adapter: Any, accumulated: Usage) -> tuple[Usage, bool]:
    """Drain optional memory usage; return ``(accumulated, reported)``.

    Adapters without ``drain_usage()`` (all v0.1 adapters) are simply skipped.
    A drain that yields ``None`` means no usage was reported; a zero ``Usage``
    is still a report. Adapters report tokens only — USD is priced here.
    """
    drain = getattr(adapter, "drain_usage", None)
    if not callable(drain):
        return accumulated, False
    chunk = drain()
    if chunk is None:
        return accumulated, False
    if not isinstance(chunk, Usage):
        raise TypeError("drain_usage() must return Usage or None")
    return accumulated.add(chunk), True


def normalize_provider_answer(
    raw: dict[str, Any], fields: list[str], agent_view: dict[str, Any] | None
) -> dict[str, Any]:
    """Map a provider answer onto the public field shape.

    Field-shaped answers pass through unchanged (scalar values become strings).
    For action tasks the provider may answer with action names; each action's
    ``value`` parameter (or its raw payload) is mapped back to the field name.
    A key is accepted only if it is a declared field or a declared action; an
    unknown key, or two keys mapping to one field, leaves the answer unchanged
    so the evaluator marks it invalid rather than silently overwriting a value.
    """
    if not isinstance(raw, dict):
        return raw
    if set(raw) == set(fields):
        return {
            key: (str(value) if isinstance(value, (str, int, float, bool)) else value)
            for key, value in raw.items()
        }
    actions = (agent_view or {}).get("actions") or {}
    if not actions:
        return raw
    field_set = set(fields)
    mapped: dict[str, Any] = {}
    for name, value in raw.items():
        if name in field_set:
            field = name
        elif name in actions:
            # Only a declared action may be folded into a field name.
            field = name[7:] if name.startswith("record_") else name
        else:
            return raw
        if isinstance(value, dict) and "value" in value:
            value = value["value"]
        if field in mapped:
            return raw
        mapped[field] = value
    if set(mapped) != field_set:
        return raw
    return {
        key: (str(item) if isinstance(item, (str, int, float, bool)) else item)
        for key, item in mapped.items()
    }


def run(
    corpus_path: Path,
    rubric_path: Path,
    adapter_name: str,
    output: Path,
    *,
    config: Config | None = None,
    provider_name: str | None = None,
    record_usage: bool = False,
    memory_proxy: Any | None = None,
) -> dict[str, Any]:
    config = config or Config.from_env()
    corpus = load_corpus(corpus_path)
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))

    rubric_by_id = {probe["id"]: probe for probe in rubric["probes"]}
    gold_by_id: dict[str, dict[str, Any]] = {}
    for case in corpus["scenarios"]:
        for stage in case["stages"]:
            for probe in stage.get("probes", []):
                gold_by_id[probe["id"]] = probe

    corpus_probe_ids = set(gold_by_id)
    rubric_probe_ids = set(rubric_by_id)
    if corpus_probe_ids != rubric_probe_ids:
        raise ValueError("rubric probe ids differ from corpus probe ids")

    # The public rubric is the only answer key the offline fixture may read.
    answer_key = {pid: dict(probe["expected"]) for pid, probe in rubric_by_id.items()}
    provider = _build_provider(provider_name or config.provider, config, answer_key)
    prompt_hash = getattr(provider, "prompt_hash", None)
    metering = MeteringProxy(provider)
    adapter = get_adapter(adapter_name, config)
    adapter_mode = getattr(adapter, "mode", "live")
    adapter_version = getattr(adapter, "version", None)
    deviations = list(getattr(adapter, "deviations", None) or [])
    limits = dict(getattr(adapter, "limits", None) or {})

    ledger = JsonlLedger(config.ledger_path)
    attempts = AttemptGuard(config.max_attempts, ledger)
    budget = BudgetGuard(config.budget_usd, ledger)
    prices = PriceTable()
    records: list[dict[str, Any]] = []
    baseline_tokens = 0
    memory_usage = Usage()
    memory_usage_reported = False
    proxy_usage_reported = False

    try:
        for case in corpus["scenarios"]:
            adapter.reset()
            # Raw history available to this probe: full content, no headers.
            history_contents: list[str] = []
            plan = public_replay({"stages": case["stages"]})
            for step in plan:
                if step["kind"] == "ingest":
                    adapter.ingest(step["events"])
                    memory_usage, reported = _drain_adapter_usage(adapter, memory_usage)
                    memory_usage_reported = memory_usage_reported or reported
                    if memory_proxy is not None:
                        memory_usage, proxy_reported = _drain_adapter_usage(
                            memory_proxy, memory_usage
                        )
                        proxy_usage_reported = proxy_usage_reported or proxy_reported
                    for event in step["events"]:
                        history_contents.append(str(event.get("content", "")))
                    continue

                pid = step["probe_id"]
                attempts.start(pid)
                view = step["agent_view"]
                goal = str(view["goal"])
                # Public normal-view field names; never taken from gold.
                fields = step["fields"]
                baseline_tokens += (
                    len(goal) // 4
                    + sum(len(content) for content in history_contents) // 4
                )
                context = adapter.retrieve(goal, top_k=config.top_k)
                memory_usage, reported = _drain_adapter_usage(adapter, memory_usage)
                memory_usage_reported = memory_usage_reported or reported
                if memory_proxy is not None:
                    memory_usage, proxy_reported = _drain_adapter_usage(
                        memory_proxy, memory_usage
                    )
                    proxy_usage_reported = proxy_usage_reported or proxy_reported

                usage_before = metering.usage
                before_cost = usage_cost(metering.usage, prices)
                raw_answer = metering.answer(
                    probe_id=pid,
                    goal=goal,
                    context=context,
                    response_fields=fields,
                    agent_view=view,
                )
                answer = normalize_provider_answer(raw_answer, fields, view)
                after_cost = usage_cost(metering.usage, prices)
                verdict = evaluate_answer(
                    gold_by_id[pid], answer, rubric_probe=rubric_by_id[pid]
                )
                budget.check(after_cost)
                budget.record(after_cost - before_cost)

                record: dict[str, Any] = {
                    "probe_id": pid,
                    "scenario_id": case["id"],
                    "answer": answer,
                    "verdict": verdict,
                    "context_items": len(context),
                }
                if record_usage:
                    record["usage"] = _usage_delta(
                        usage_before, metering.usage
                    ).as_dict()
                records.append(record)
    finally:
        adapter.close()
        metering.close()
        ledger.write({"kind": "run_end", "calls": metering.calls})

    passed = sum(1 for record in records if record["verdict"]["success"])
    failed = len(records) - passed
    is_baseline = adapter_name in {"raw_history", "no_memory", "sqlite_fts5"}
    if is_baseline:
        memory_kwargs: dict[str, Any] = {
            "cost_scope": "agent_only",
            "memory_cost_status": "not_applicable",
            "memory_cost_usd": 0.0,
        }
    elif proxy_usage_reported:
        memory_kwargs = {
            "memory_usage": memory_usage,
            "cost_scope": "agent+memory",
            "memory_cost_status": "proxy_metered",
        }
    elif memory_usage_reported:
        memory_kwargs = {"memory_usage": memory_usage}
    else:
        memory_kwargs = {"cost_scope": "agent_only", "memory_cost_status": "unmetered"}
    parity_status = (
        "non-parity" if adapter_mode in {"fallback", "mock"} or deviations else "parity"
    )
    metering_point = (
        "provider_boundary+service_proxy"
        if proxy_usage_reported
        else config.parity()["metering_point"]
    )
    manifest = {
        "protocol": "memroi-0.1",
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "rubric_sha256": hashlib.sha256(rubric_path.read_bytes()).hexdigest(),
        "agent_model": config.agent_model,
        "adapter_mode": adapter_mode,
        "adapter_version": adapter_version,
        "prompt_hash": prompt_hash,
        "prompt_hash_kind": "template" if prompt_hash else "none",
        "parity_status": parity_status,
        "deviations": deviations,
        "limits": limits,
        "metering_point": metering_point,
    }
    report = {
        "schema_version": 1,
        "protocol": "memroi-0.1",
        "corpus": str(corpus_path),
        "rubric": str(rubric_path),
        "adapter": adapter_name,
        "adapter_mode": adapter_mode,
        "provider": metering.as_dict(),
        "parity": config.parity(),
        "manifest": manifest,
        "self_test": metering.name == "mock",
        "records": records,
        "summary": {"passed": passed, "failed": failed},
        "cost": cost_summary(
            [metering.usage],
            passed=passed,
            failed=failed,
            baseline_tokens=baseline_tokens,
            prices=prices,
            **memory_kwargs,
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--adapter", default="raw_history")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(
        args.corpus, args.rubric, args.adapter, args.output, provider_name=args.provider
    )
    print(
        f"{args.adapter}: {report['summary']['passed']}/{len(report['records'])} "
        f"passed, total_usd={report['cost']['total_usd']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
