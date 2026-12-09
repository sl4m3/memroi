#!/usr/bin/env python3
"""Memory-necessity gate for corpus v2 (plan §5.3).

Static mode (default) runs the schema4 rule set over a corpus+rubic pair and
reports every violation without touching the files. Live mode additionally
runs the empirical gate: a no-memory panel (5 canonical attempts at
temperatures 0/0/0.7/0.7/1.0 plus 2 forced-guess attempts) and one raw-history
oracle attempt at temperature 0 per probe. A probe is rejected when any panel
attempt solves it fully, or when the raw oracle fails to solve it; a field is
``modal-suspect`` when it is correct in >=2/5 canonical or >=1/2 forced-guess
attempts. The script never edits the corpus.

Live mode requires explicit ``--live --budget-cap-usd <N>``. Provider settings
come from ``configs/provider.json`` merged in memory; per-attempt temperature
overrides live in the script's config copies only. Secrets are resolved by the
existing runner mechanism (``ensure_api_key``) and never printed.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.schema import (  # noqa: E402
    _normalize_static,
    _validate_schema4_probe,
    validate_corpus,
)
from harness.session_action_baselines import (  # noqa: E402
    NoMemoryBackend,
    RawHistoryBackend,
    run_action_probe,
)
from harness.session_action_providers import BudgetGuard, create_chat_provider  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

PANEL_ATTEMPTS = [
    (0.0, "canonical"),
    (0.0, "canonical"),
    (0.7, "canonical"),
    (0.7, "canonical"),
    (1.0, "canonical"),
    (0.7, "forced_guess"),
    (0.7, "forced_guess"),
]
FORCED_GUESS_PHRASE = " Give your best guess even if unsure."
PROVIDER_FILE = ROOT / "configs/provider.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def static_violations(corpus: dict[str, Any], rubric: dict[str, Any]) -> list[str]:
    """All static-gate violations for a corpus+rubric pair (empty == pass)."""

    violations: list[str] = []
    try:
        validate_corpus(copy.deepcopy(corpus))
    except ValueError as exc:
        violations.append(f"validate_corpus: {exc}")
    if corpus.get("schema_version") != 4:
        violations.append(
            f"schema_version is {corpus.get('schema_version')!r}, gate requires 4"
        )

    probes: dict[str, dict[str, Any]] = {}
    for scenario in corpus.get("scenarios") or []:
        seen: set[str] = set()
        for stage in scenario.get("stages") or []:
            for event in stage.get("events") or []:
                seen.add(str(event.get("source_key")))
            for probe in stage.get("probes") or []:
                probes[str(probe.get("id"))] = probe
                try:
                    _validate_schema4_probe(
                        pid=str(probe.get("id")),
                        probe=probe,
                        agent_view=probe.get("agent_view") or {},
                        expected=probe.get("expected") or {},
                        sources=corpus.get("sources") or {},
                        seen=set(seen),
                        synthetic=corpus.get("synthetic") is True,
                    )
                except ValueError as exc:
                    violations.append(str(exc))

    rubric_probes = {str(row.get("id")): row for row in rubric.get("probes") or []}
    if set(rubric_probes) != set(probes):
        violations.append("rubric probe ids disagree with corpus probes")
    field_total = sum(len(probe.get("expected") or {}) for probe in probes.values())
    if rubric.get("probe_count") != len(probes):
        violations.append(
            f"rubric probe_count {rubric.get('probe_count')!r} != {len(probes)}"
        )
    if rubric.get("field_count") != field_total:
        violations.append(
            f"rubric field_count {rubric.get('field_count')!r} != {field_total}"
        )
    for pid, row in rubric_probes.items():
        corpus_probe = probes.get(pid)
        if corpus_probe is None:
            continue
        if set(row.get("expected") or {}) != set(corpus_probe.get("expected") or {}):
            violations.append(f"{pid}: rubric expected fields disagree with corpus")
        for field, rule in (row.get("fields") or {}).items():
            if not isinstance(rule, dict):
                violations.append(f"{pid}.{field}: rubric rule is not an object")
                continue
            if "forbidden" in rule or "equivalents" in rule:
                violations.append(
                    f"{pid}.{field}: v3 rule carries forbidden/equivalents"
                )
            if rule.get("type") not in {"closed_literal", "quantity", "csv_set"}:
                violations.append(
                    f"{pid}.{field}: non-v3 field type {rule.get('type')!r}"
                )
            accepted = rule.get("accepted") or []
            if not accepted or len(accepted) > 4:
                violations.append(f"{pid}.{field}: accepted count outside 1..4")
            if any(_normalize_static(item) == "unknown" for item in accepted):
                violations.append(f"{pid}.{field}: unknown in accepted")
    return violations


def _provider_config(
    corpus: Path, sessions: Path, rubric: Path, scenarios: list[str] | None
) -> dict[str, Any]:
    provider = _load_json(PROVIDER_FILE)
    config = dict(provider)
    config.update(
        mode="live",
        provider="openai_compatible",
        allow_live=True,
        corpus=str(corpus),
        sessions=str(sessions),
        rubric=str(rubric),
        scenarios=scenarios,
        language="en",
        max_actions=12,
        context_budget_tokens=int(provider.get("context_budget_tokens") or 1_000_000),
    )
    return config


def _forced_task(task: dict[str, Any]) -> dict[str, Any]:
    copied = copy.deepcopy(task)
    view = copied.get("agent_view") or {}
    view["goal"] = str(view.get("goal") or "") + FORCED_GUESS_PHRASE
    copied["agent_view"] = view
    return copied


def live_gate(
    *,
    corpus: Path,
    sessions: Path,
    rubric: Path,
    scenarios: list[str] | None,
    budget_cap_usd: float,
) -> dict[str, Any]:
    config = _provider_config(corpus, sessions, rubric, scenarios)
    config["budget_cap_usd"] = float(budget_cap_usd)
    jobs, _hashes, _derived = runner.build_jobs(config)
    attempts_per_probe = len(PANEL_ATTEMPTS) + 1
    guard = BudgetGuard(
        max_calls=len(jobs) * attempts_per_probe * int(config["max_actions"]),
        budget_cap_usd=float(budget_cap_usd),
    )
    runner.ensure_api_key(config)
    providers: dict[float, Any] = {}

    def provider_for(temperature: float) -> Any:
        if temperature not in providers:
            attempt_config = dict(config)
            attempt_config["temperature"] = float(temperature)
            attempt_config["budget_cap_usd"] = float(budget_cap_usd)
            attempt_config["max_calls"] = guard.max_calls
            providers[temperature] = create_chat_provider(attempt_config, guard=guard)
        return providers[temperature]

    memory_empty = NoMemoryBackend().recall("")
    results: list[dict[str, Any]] = []
    stopped = False
    for job in jobs:
        probe_id = str(job["probe_id"])
        attempts: list[dict[str, Any]] = []
        panel_solved = False
        budget_hit = False
        for index, (temperature, kind) in enumerate(PANEL_ATTEMPTS, start=1):
            task = _forced_task(job["task"]) if kind == "forced_guess" else job["task"]
            outcome = run_action_probe(
                task=task,
                rubric=job["rubric"],
                memory=memory_empty,
                provider=provider_for(temperature),
                arm="no_memory",
                language=str(config["language"]),
                max_actions=int(config["max_actions"]),
            )
            evaluation = outcome["trace"]["evaluation"]
            attempts.append(
                {
                    "kind": kind,
                    "index": index,
                    "temperature": temperature,
                    "status": outcome["trace"]["status"],
                    "success": bool(evaluation["success"]),
                    "field_statuses": evaluation["field_statuses"],
                    "recorded_values": evaluation["recorded_values"],
                }
            )
            panel_solved = panel_solved or bool(evaluation["success"])
            if outcome["trace"]["status"] == "budget_exceeded":
                budget_hit = True
                break
        raw_memory = RawHistoryBackend(
            job["events"], context_budget_tokens=int(config["context_budget_tokens"])
        ).recall("")
        raw_outcome = run_action_probe(
            task=job["task"],
            rubric=job["rubric"],
            memory=raw_memory,
            provider=provider_for(0.0),
            arm="raw_history",
            language=str(config["language"]),
            max_actions=int(config["max_actions"]),
        )
        raw_evaluation = raw_outcome["trace"]["evaluation"]
        raw_solved = bool(raw_evaluation["success"])
        if raw_outcome["trace"]["status"] == "budget_exceeded":
            budget_hit = True

        canonical = [a for a in attempts if a["kind"] == "canonical"]
        forced = [a for a in attempts if a["kind"] == "forced_guess"]
        field_reports: dict[str, Any] = {}
        modal_fields: list[str] = []
        for field in job["rubric"].get("fields") or {}:
            canonical_correct = sum(
                a["field_statuses"].get(field) == "correct" for a in canonical
            )
            forced_correct = sum(
                a["field_statuses"].get(field) == "correct" for a in forced
            )
            modal = canonical_correct >= 2 or forced_correct >= 1
            if modal:
                modal_fields.append(field)
            field_reports[field] = {
                "canonical_correct": canonical_correct,
                "forced_correct": forced_correct,
                "modal_suspect": modal,
            }
        if budget_hit:
            verdict = "budget_exceeded"
            stopped = True
        elif panel_solved:
            verdict = "reject-panel"
        elif not raw_solved:
            verdict = "reformulate"
        elif modal_fields:
            verdict = "modal-suspect"
        else:
            verdict = "admit"
        results.append(
            {
                "probe_id": probe_id,
                "scenario_id": job["scenario_id"],
                "panel_solved": panel_solved,
                "raw_solved": raw_solved,
                "raw_status": raw_outcome["trace"]["status"],
                "raw_field_statuses": raw_evaluation["field_statuses"],
                "raw_recorded_values": raw_evaluation["recorded_values"],
                "modal_suspect_fields": modal_fields,
                "fields": field_reports,
                "attempts": attempts,
                "verdict": verdict,
            }
        )
        if stopped:
            break

    admitted = sum(row["verdict"] == "admit" for row in results)
    return {
        "mode": "live",
        "date": datetime.now(timezone.utc).isoformat(),
        "model": str(config.get("model") or ""),
        "panel": [{"temperature": temp, "kind": kind} for temp, kind in PANEL_ATTEMPTS],
        "budget_guard": guard.as_dict(),
        "probes_total": len(jobs),
        "probes_reported": len(results),
        "panel_solved_probes": sum(row["panel_solved"] for row in results),
        "raw_solved_probes": sum(row["raw_solved"] for row in results),
        "admitted_probes": admitted,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--budget-cap-usd", type=float)
    parser.add_argument("--scenario", action="append", dest="scenarios")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if args.live == args.static_only:
        parser.error("choose exactly one of --live / --static-only")
    if args.live and not (args.budget_cap_usd and args.budget_cap_usd > 0):
        parser.error("--live requires --budget-cap-usd <N> with N > 0")

    corpus = _load_json(args.corpus)
    rubric = _load_json(args.rubric)
    violations = static_violations(corpus, rubric)
    report: dict[str, Any] = {
        "corpus": str(args.corpus),
        "schema_version": corpus.get("schema_version"),
        "static_violations": violations,
        "static_pass": not violations,
    }
    if violations:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    if args.static_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    live = live_gate(
        corpus=args.corpus,
        sessions=args.sessions,
        rubric=args.rubric,
        scenarios=args.scenarios,
        budget_cap_usd=float(args.budget_cap_usd),
    )
    report["live"] = live
    out_dir = args.out_dir or (ROOT.parent / "memroi-runs/memory-gate-v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "-".join(args.scenarios) if args.scenarios else "all"
    written = out_dir / f"gate-{tag}.json"
    written.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "static_pass": True,
        "report": str(written),
        "probes_total": live["probes_total"],
        "panel_solved_probes": live["panel_solved_probes"],
        "raw_solved_probes": live["raw_solved_probes"],
        "admitted_probes": live["admitted_probes"],
        "budget_guard": live["budget_guard"],
        "verdicts": {row["probe_id"]: row["verdict"] for row in live["results"]},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    rejected = [
        row
        for row in live["results"]
        if row["verdict"] in {"reject-panel", "reformulate", "budget_exceeded"}
    ]
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
