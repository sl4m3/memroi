"""Hybrid exact + semantic LLM judge for MemROI probe evaluation.

Exact deterministic normalization (`evaluate_answer`) runs first as a zero-cost
fast-path. Only non-empty, non-"unknown" mismatches are sent to the configured
LLM judge, preserving deterministic auditing of why each field passed or failed.
Standard library only.
"""

from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

from .evaluator import equivalents, evaluate_answer, normalize

_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial benchmark evaluator for agent state verification. "
    "Respond ONLY with a single JSON object matching: "
    '{"semantically_equivalent": true|false, "asserts_forbidden_stale_value": true|false, "reason": "<brief>"}. '
    "Judge meaning rather than literal phrasing or extra clarifying context: "
    "set semantically_equivalent=true when the agent's given answer conveys the same "
    "current applicable fact as the expected answer (or any accepted equivalent), even if it "
    "includes extra phrasing, units, implementation detail, or formatting differences. "
    "Set semantically_equivalent=false if the answer states 'unknown', misses core required steps/parts, "
    "gives a different fact, or contradicts the expected value. "
    "Set asserts_forbidden_stale_value=true ONLY if the given answer asserts one of the listed "
    "forbidden/outdated values as the current value for the requested field (never flag incidental "
    "numbers or sub-tokens inside unrelated secondary details)."
)

_UNKNOWN_VALUES = frozenset({"", "unknown", "n a", "na", "none provided", "not known"})


class SemanticJudge:
    """Evaluates probe answers using exact match first, then LLM semantic check."""

    def __init__(self, provider: Any, *, model_label: str = "") -> None:
        self.provider = provider
        self.model_label = model_label or getattr(provider, "model", "judge")

    def _judge_field(
        self,
        *,
        probe_id: str,
        goal: str,
        field: str,
        given: Any,
        expected: Any,
        accepted: list[str],
        forbidden: list[str],
        field_definition: str = "",
    ) -> dict[str, Any]:
        payload = {
            "probe_id": probe_id,
            "goal": goal,
            "field": field,
            "field_definition": field_definition,
            "expected": expected,
            "accepted_equivalents": accepted,
            "forbidden_stale_values": forbidden,
            "agent_answer": str(given),
        }
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        last_exc: Exception | None = None
        for attempt, budget in enumerate((1024, 2048, 2048)):
            try:
                obj, _usage, _cost = self.provider.chat_json(messages, max_tokens=budget)
                return {
                    "given": given,
                    "expected": expected,
                    "semantically_equivalent": bool(
                        obj.get("semantically_equivalent", False)
                    ),
                    "asserts_forbidden_stale_value": bool(
                        obj.get("asserts_forbidden_stale_value", False)
                    ),
                    "reason": str(obj.get("reason") or ""),
                    "judge_model": self.model_label,
                }
            except (ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt == 0:
                    messages = list(messages) + [
                        {
                            "role": "user",
                            "content": "Respond ONLY with valid compact JSON (<= 20 words in reason).",
                        }
                    ]
        return {
            "given": given,
            "expected": expected,
            "semantically_equivalent": False,
            "asserts_forbidden_stale_value": False,
            "reason": f"judge parse fallback: {last_exc}",
            "judge_model": self.model_label,
        }

    def evaluate_probe(
        self,
        probe: dict[str, Any],
        answer: object,
        *,
        rubric_probe: dict[str, Any] | None = None,
        goal: str = "",
    ) -> dict[str, Any]:
        base = evaluate_answer(probe, answer, rubric_probe=rubric_probe)
        if base.get("status") != "completed":
            return base
        if base.get("success"):
            out = dict(base)
            out["scoring_mode"] = "semantic"
            return out

        assert isinstance(answer, dict)
        expected_map = probe.get("expected") or {}
        forbidden_map = probe.get("forbidden") or {}
        fields_meta = (rubric_probe or {}).get("fields", {}) or {}
        field_defs = ((probe.get("agent_view") or {}).get("field_definitions")) or {}

        incorrect = set(base.get("incorrect_fields") or [])
        blocked = set(base.get("forbidden_current_fields") or [])
        candidates = sorted(incorrect | blocked)
        judge_notes: dict[str, dict[str, Any]] = {}

        for field in candidates:
            given = answer.get(field)
            target = expected_map.get(field)
            declared = fields_meta.get(field, {}) or {}
            acc_set = equivalents(declared) | {normalize(target)}
            norm_given = normalize(given)
            if norm_given in _UNKNOWN_VALUES and norm_given not in acc_set:
                judge_notes[field] = {
                    "given": given,
                    "expected": target,
                    "semantically_equivalent": False,
                    "asserts_forbidden_stale_value": field in blocked,
                    "reason": "agent reported unknown/empty value",
                    "judge_model": "fast_path",
                }
                continue

            accepted_list = list(declared.get("accepted") or [])
            if target is not None and str(target) not in accepted_list:
                accepted_list.insert(0, str(target))
            bad_list = list(forbidden_map.get(field, [])) + list(
                declared.get("forbidden", [])
            )
            res = self._judge_field(
                probe_id=str(probe.get("id") or ""),
                goal=goal,
                field=field,
                given=given,
                expected=target,
                accepted=[str(x) for x in accepted_list],
                forbidden=[str(x) for x in bad_list],
                field_definition=str(field_defs.get(field) or ""),
            )
            judge_notes[field] = res
            if res["semantically_equivalent"]:
                incorrect.discard(field)
            else:
                incorrect.add(field)
            if res["asserts_forbidden_stale_value"]:
                blocked.add(field)
            else:
                blocked.discard(field)

        return {
            "status": "completed",
            "success": not incorrect and not blocked,
            "incorrect_fields": sorted(incorrect),
            "forbidden_current_fields": sorted(blocked),
            "scoring_mode": "semantic",
            "semantic_judge": judge_notes,
        }


def _checkpoint_label(probe_id: str) -> str:
    if "-" in probe_id:
        suffix = probe_id.rsplit("-", 1)[-1]
        if suffix.startswith("P") and suffix[1:].isdigit():
            return suffix
    return "P1"


def _resolve_rubric_path(spec_dict: dict[str, Any]) -> Path:
    raw = str(spec_dict.get("rubric_path") or "")
    candidate = Path(raw) if raw else None
    if candidate and candidate.is_file():
        return candidate
    suite = str(spec_dict.get("suite") or "real")
    root = Path(__file__).resolve().parents[1]
    if suite == "mini":
        return root / "examples/mini-15-rounds/rubric.json"
    return root / "data/memory-lifecycle-2026-11-22/rubric.json"


def _resolve_corpus_path(spec_dict: dict[str, Any]) -> Path:
    raw = str(spec_dict.get("corpus_path") or "")
    candidate = Path(raw) if raw else None
    if candidate and candidate.is_file():
        return candidate
    suite = str(spec_dict.get("suite") or "real")
    root = Path(__file__).resolve().parents[1]
    if suite == "mini":
        return root / "examples/mini-15-rounds/corpus.json"
    return root / "data/memory-lifecycle-2026-11-22/corpus.json"


def rescore_bundle(bundle_dir: Path, judge: SemanticJudge) -> dict[str, Any]:
    """Re-evaluate ``probes.jsonl`` with ``judge`` and update ``metrics.json`` cleanly."""
    target = Path(bundle_dir).resolve()
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
    spec_dict = manifest.get("spec") or {}

    rubric = json.loads(_resolve_rubric_path(spec_dict).read_text(encoding="utf-8"))
    rubric_by_id = {probe["id"]: probe for probe in rubric["probes"]}
    corpus = json.loads(_resolve_corpus_path(spec_dict).read_text(encoding="utf-8"))
    gold_by_id: dict[str, dict[str, Any]] = {}
    for case in corpus["scenarios"]:
        for stage in case["stages"]:
            for probe in stage.get("probes", []):
                gold_by_id[probe["id"]] = probe

    probe_lines = [
        json.loads(line)
        for line in (target / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    old_passed = int(metrics.get("probes_passed") or 0)
    old_total = int(metrics.get("probes_total") or len(probe_lines))
    old_fields = int(metrics.get("fields_correct") or 0)
    old_fields_total = int(metrics.get("fields_total") or 0)

    updated_records: list[dict[str, Any]] = []
    probes_passed = 0
    fields_total = 0
    fields_correct = 0
    stale_forbidden = 0
    incorrect_fields = 0
    invalid_answers = 0
    total_repairs = 0
    by_family: dict[str, dict[str, int]] = {}
    by_checkpoint: dict[str, dict[str, int]] = {}

    for rec in probe_lines:
        pid = str(rec["probe_id"])
        gold_probe = gold_by_id[pid]
        rubric_probe = rubric_by_id[pid]
        goal = str(((gold_probe.get("agent_view") or {}).get("goal")) or "")
        verdict = judge.evaluate_probe(
            gold_probe, rec.get("answer"), rubric_probe=rubric_probe, goal=goal
        )
        new_rec = dict(rec)
        new_rec["verdict"] = verdict
        updated_records.append(new_rec)

        n_fields = len(gold_probe["expected"])
        fields_total += n_fields
        total_repairs += int(rec.get("protocol_repairs") or 0)
        if verdict.get("success"):
            probes_passed += 1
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

        fam = str(rec.get("group") or "")
        ckpt = str(rec.get("checkpoint") or _checkpoint_label(pid))
        for bmap, bkey in ((by_family, fam), (by_checkpoint, ckpt)):
            bucket = bmap.setdefault(
                bkey,
                {"passed": 0, "total": 0, "fields_correct": 0, "fields_total": 0},
            )
            bucket["total"] += 1
            if verdict.get("success"):
                bucket["passed"] += 1
            bucket["fields_correct"] += n_correct
            bucket["fields_total"] += n_fields

    metrics["probes_passed"] = probes_passed
    metrics["probes_total"] = len(updated_records)
    metrics["fields_correct"] = fields_correct
    metrics["fields_total"] = fields_total
    metrics["by_family"] = by_family
    metrics["by_checkpoint"] = by_checkpoint
    metrics["error_taxonomy"] = {
        "stale_forbidden_fields": stale_forbidden,
        "incorrect_fields": incorrect_fields,
        "invalid_answers": invalid_answers,
        "protocol_repairs": total_repairs,
    }
    metrics["scoring_mode"] = "semantic"

    costs = metrics.get("costs") or {}
    model_total = Decimal(str(((costs.get("model_priced_usd") or {}).get("total")) or 0))
    costs["cost_per_correct_probe"] = (
        float((model_total / Decimal(probes_passed)).quantize(Decimal("0.00000001")))
        if probes_passed
        else None
    )
    costs["cost_per_correct_field"] = (
        float((model_total / Decimal(fields_correct)).quantize(Decimal("0.00000001")))
        if fields_correct
        else None
    )
    metrics["costs"] = costs

    probes_tmp = target / "probes.jsonl.tmp"
    probes_tmp.write_text(
        "".join(
            json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
            for rec in updated_records
        ),
        encoding="utf-8",
    )
    os.replace(probes_tmp, target / "probes.jsonl")

    metrics_tmp = target / "metrics.json.tmp"
    metrics_tmp.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(metrics_tmp, target / "metrics.json")

    return {
        "bundle_dir": str(target),
        "adapter": str(metrics.get("adapter") or target.name),
        "old_probes_passed": old_passed,
        "new_probes_passed": probes_passed,
        "probes_total": len(updated_records),
        "old_fields_correct": old_fields,
        "new_fields_correct": fields_correct,
        "fields_total": fields_total or old_fields_total,
    }
