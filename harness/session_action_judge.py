"""Semantic equivalence judge overlay for action-task evaluation.

The judge is an LLM-verifier applied *after* the deterministic literal
evaluation (``evaluate_action_task`` in ``harness.session_action_baselines``,
which is never modified by this module).  It only ever upgrades a field from
``incorrect`` to ``correct``, and only for ``closed_literal`` fields whose
recorded value is a real (non-``unknown``, non-forbidden) value.  Every guard
from plan §3 is enforced in code here, never delegated to the prompt:

* canonical ``unknown`` / empty / missing recorded values are never sent to
  the judge and stay ``unknown``;
* forbidden values (rubric rule or probe-level ``forbidden_by_field``) are
  never sent and stay ``incorrect`` with ``forbidden_current_fields``;
* literally ``correct`` fields are never sent and can never be downgraded;
* ``quantity`` and ``csv_set`` fields are never sent (exact comparison only);
* any judge failure (unparseable reply, missing/invalid verdict, provider or
  budget error) falls back per-field to the previous literal status — the
  v3 status enum gains no ``manual_review``.

Protocol stays v5 and rubric stays v3: the judge is a declared
configuration identified by ``SEMANTIC_SCORING_SCOPE`` plus the judge block
recorded in each evaluation / the bundle manifest.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .session_action_baselines import (
    SessionActionError,
    canonical_literal_v3,
    compact_json,
    digest_text,
)

JUDGE_VERSION = "semantic-judge-v1"
JUDGE_PROMPT_VERSION = "semantic-judge-v1"
SEMANTIC_SCORING_SCOPE = "semantic_judge_closed_literal_v3_not_unrestricted_prose"
ADJUDICABLE_TYPES = frozenset({"closed_literal"})
JUDGE_GRANULARITY = "per_probe_batch"

# Pinned judge system prompt (plan §4.4).  Changing this text is a new
# prompt version: the digest is recorded in the manifest and per-probe.
JUDGE_SYSTEM_PROMPT = "\n".join(
    [
        "You are an equivalence judge for recorded benchmark field values.",
        "For each field you receive: the field name, its definition, the expected",
        "value(s), and the value the agent recorded.",
        'Return verdict "correct" only if the recorded value denotes the same',
        "entity, value or meaning as an expected value. Synonyms, paraphrases,",
        "rewording, different casing and harmless formatting differences are correct.",
        'Return "incorrect" if the recorded value:',
        "- denotes a different entity, component, class, file or value;",
        "- is a different variant of the expected one (extra or missing suffix",
        "  that changes which thing is denoted, e.g. a different model variant);",
        "- is only a part of the expected identifier or path when the field",
        "  definition asks for the full form (e.g. a bare file name where the",
        "  expected value is a path) — partial identifiers are incorrect;",
        "- flips or drops a negation, or names a related but different concept.",
        'An empty value or "unknown" is always incorrect.',
        "Judge each field independently. Reply with JSON only, no prose outside it:",
        '{"verdicts": [{"field": "<name>", "verdict": "correct"|"incorrect",',
        '"reason": "<one line, at most 120 characters>"}]}',
        "Include exactly one verdict per listed field, using the exact field names.",
    ]
)
JUDGE_PROMPT_DIGEST = digest_text(JUDGE_SYSTEM_PROMPT)


@dataclass(frozen=True)
class JudgeFieldContext:
    field: str
    definition: str
    expected: tuple[str, ...]
    recorded: str


@runtime_checkable
class JudgeClient(Protocol):
    model: str
    reasoning_effort: str
    temperature: float
    max_output_tokens: int

    def judge_batch(
        self, *, probe_id: str, fields: list[JudgeFieldContext]
    ) -> tuple[Any, Mapping[str, Any], float]:
        """Return ``(raw verdict object, this batch's usage, this batch's cost)``.

        Usage and cost travel with the batch result, never through
        client-level ``last_*`` state: when one client judges probes in
        parallel, each caller books exactly its own batch's spend.
        Transport/provider failures are raised as provider exceptions; a
        semantically unparseable reply may be raised as ``ValueError`` or
        returned as a non-object — both become a per-field literal fallback.
        """
        ...


def _forbidden_values_for(
    field: str,
    rule: Mapping[str, Any] | None,
    forbidden_by_field: Mapping[str, Any] | None,
) -> set[str]:
    values: set[str] = set()
    sources: list[Any] = []
    if isinstance(rule, Mapping):
        sources.append(rule.get("forbidden"))
    if isinstance(forbidden_by_field, Mapping):
        sources.append(forbidden_by_field.get(field))
    for source in sources:
        if source is None:
            continue
        if isinstance(source, str):
            values.add(canonical_literal_v3(source))
        elif isinstance(source, Iterable):
            for item in source:
                values.add(canonical_literal_v3(str(item)))
    values.discard("")
    return values


def forbidden_fields(
    rubric: Mapping[str, Any],
    recorded: Mapping[str, Any],
    forbidden_by_field: Mapping[str, Any] | None = None,
) -> list[str]:
    """Fields whose recorded value is on a forbidden list (rubric or probe)."""

    rules = rubric.get("fields") or {}
    result: list[str] = []
    if not isinstance(rules, Mapping):
        return result
    for name, rule in rules.items():
        field = str(name)
        value = recorded.get(field) if isinstance(recorded, Mapping) else None
        if not isinstance(value, str):
            continue
        forbidden = _forbidden_values_for(
            field, rule if isinstance(rule, Mapping) else None, forbidden_by_field
        )
        if forbidden and canonical_literal_v3(value) in forbidden:
            result.append(field)
    return result


def adjudicable_fields(
    rubric: Mapping[str, Any],
    recorded: Mapping[str, Any],
    literal_statuses: Mapping[str, str],
    forbidden_by_field: Mapping[str, Any] | None = None,
) -> list[str]:
    """Fields the judge may see (plan §3 guards, enforced in code).

    Only literally ``incorrect`` ``closed_literal`` fields with a non-empty,
    non-``unknown``, non-forbidden recorded string are adjudicable.
    """

    rules = rubric.get("fields") or {}
    if not isinstance(rules, Mapping):
        return []
    forbidden = set(forbidden_fields(rubric, recorded, forbidden_by_field))
    result: list[str] = []
    for name, rule in rules.items():
        field = str(name)
        if literal_statuses.get(field) != "incorrect":
            continue
        field_type = (
            str(rule.get("type") or "closed_literal")
            if isinstance(rule, Mapping)
            else "closed_literal"
        )
        if field_type not in ADJUDICABLE_TYPES:
            continue
        if field in forbidden:
            continue
        value = recorded.get(field) if isinstance(recorded, Mapping) else None
        if not isinstance(value, str):
            continue
        normalized = canonical_literal_v3(value)
        if normalized == "" or normalized == "unknown":
            continue
        result.append(field)
    return result


def build_field_contexts(
    rubric: Mapping[str, Any],
    recorded: Mapping[str, Any],
    fields: Sequence[str],
    definitions: Mapping[str, Any] | None = None,
) -> list[JudgeFieldContext]:
    """Judge-side field contexts: expected values judged by *meaning*.

    ``expected`` carries every rubric ``accepted`` value verbatim and
    ``definition`` the corpus field definition (falling back to the field
    name), so the judge compares the recorded meaning against the accepted
    meanings rather than against one literal spelling.
    """

    rules = rubric.get("fields") or {}
    contexts: list[JudgeFieldContext] = []
    for field in fields:
        rule = rules.get(field) if isinstance(rules, Mapping) else None
        rule = rule if isinstance(rule, Mapping) else {}
        expected = tuple(str(item) for item in (rule.get("accepted") or ()))
        definition = (
            definitions.get(field) if isinstance(definitions, Mapping) else None
        )
        if not isinstance(definition, str) or not definition.strip():
            definition = field
        value = recorded.get(field) if isinstance(recorded, Mapping) else ""
        contexts.append(
            JudgeFieldContext(
                field=str(field),
                definition=str(definition),
                expected=expected,
                recorded=value if isinstance(value, str) else str(value or ""),
            )
        )
    return contexts


def build_judge_messages(
    probe_id: str,
    contexts: Sequence[JudgeFieldContext],
    definitions: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    fields_payload: list[dict[str, Any]] = []
    for context in contexts:
        definition = (
            definitions.get(context.field) if isinstance(definitions, Mapping) else None
        )
        if not isinstance(definition, str) or not definition.strip():
            definition = context.definition or context.field
        fields_payload.append(
            {
                "field": context.field,
                "definition": str(definition),
                "expected": list(context.expected),
                "recorded": context.recorded,
            }
        )
    user = {"probe_id": str(probe_id), "fields": fields_payload}
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": compact_json(user)},
    ]


def _clean_reason(reason: Any) -> str:
    if not isinstance(reason, str):
        return "(no reason)"
    cleaned = " ".join(reason.split())[:120]
    return cleaned or "(no reason)"


def parse_judge_verdicts(
    raw: Any, adjudicable: Sequence[str]
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Validate a judge reply by field name (plan §4.4).

    Returns ``(valid_verdicts, errors)``.  Any defect — unparseable reply,
    missing field, duplicate field, verdict outside
    ``{"correct", "incorrect"}`` — becomes a per-field error so the caller
    falls back to that field's literal status; valid verdicts in the same
    batch still apply.
    """

    fields = [str(field) for field in adjudicable]
    unparseable = {field: "unparseable_verdict" for field in fields}
    parsed: Any = raw
    if isinstance(parsed, str):
        from .session_action_providers import parse_json_object_response

        try:
            parsed = parse_json_object_response(parsed)
        except Exception:
            return {}, dict(unparseable)
    if not isinstance(parsed, Mapping):
        return {}, dict(unparseable)
    verdicts = parsed.get("verdicts")
    if not isinstance(verdicts, list):
        return {}, dict(unparseable)
    adjudicable_set = set(fields)
    valid: dict[str, dict[str, str]] = {}
    errors: dict[str, str] = {}
    seen: set[str] = set()
    for entry in verdicts:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("field")
        if not isinstance(name, str) or name not in adjudicable_set:
            continue
        if name in seen:
            valid.pop(name, None)
            errors[name] = "invalid_verdict"
            continue
        seen.add(name)
        verdict = entry.get("verdict")
        if verdict not in {"correct", "incorrect"}:
            errors[name] = "invalid_verdict"
            continue
        valid[name] = {
            "verdict": str(verdict),
            "reason": _clean_reason(entry.get("reason")),
        }
    for field in fields:
        if field not in valid and field not in errors:
            errors[field] = "missing_verdict"
    return valid, errors


def _extra_fields(raw: Any, adjudicable: Sequence[str]) -> list[str]:
    parsed: Any = raw
    if isinstance(parsed, str):
        from .session_action_providers import parse_json_object_response

        try:
            parsed = parse_json_object_response(parsed)
        except Exception:
            return []
    if not isinstance(parsed, Mapping):
        return []
    verdicts = parsed.get("verdicts")
    if not isinstance(verdicts, list):
        return []
    allowed = set(str(field) for field in adjudicable)
    extras: list[str] = []
    for entry in verdicts:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("field")
        if isinstance(name, str) and name not in allowed and name not in extras:
            extras.append(name)
    return extras


def _judge_error_label(exc: BaseException) -> str:
    try:
        from .session_action_providers import BudgetExceeded, ProviderError
    except Exception:  # pragma: no cover - provider module always imports
        BudgetExceeded = ()  # type: ignore[assignment]
        ProviderError = ()  # type: ignore[assignment]
    if type(exc).__name__ == "BudgetExceeded" or (
        BudgetExceeded and isinstance(exc, BudgetExceeded)  # type: ignore[arg-type]
    ):
        return "budget_exceeded"
    if ProviderError and isinstance(exc, ProviderError):  # type: ignore[arg-type]
        return "provider_error"
    if isinstance(exc, ValueError):
        return "unparseable_verdict"
    return "provider_error"


def _resolve_judge_config(
    judge_client: Any, judge_config: Mapping[str, Any] | None
) -> dict[str, Any]:
    config = dict(judge_config or {})
    model = config.get("model") or getattr(judge_client, "model", None) or ""
    effort = (
        config.get("reasoning_effort")
        or getattr(judge_client, "reasoning_effort", None)
        or "minimal"
    )
    temperature = config.get("temperature")
    if temperature is None:
        temperature = getattr(judge_client, "temperature", 0.0)
    return {
        "model": str(model),
        "reasoning_effort": str(effort),
        "temperature": float(0.0 if temperature is None else temperature),
        "max_output_tokens": int(
            config.get("max_output_tokens")
            or getattr(judge_client, "max_output_tokens", 1024)
            or 1024
        ),
    }


def judge_config_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolved judge settings for a runner config (overlay-driven)."""

    return {
        "model": str(config.get("judge_model") or config.get("model") or ""),
        "reasoning_effort": str(config.get("judge_reasoning_effort") or "minimal"),
        "temperature": float(config.get("judge_temperature", 0.0)),
        "max_output_tokens": int(config.get("judge_max_output_tokens", 1024) or 1024),
    }


def judge_uses_agent_model(config: Mapping[str, Any]) -> bool:
    """True when the judge resolves to the same model id as the agent."""

    agent_model = str(config.get("model") or "").strip()
    judge_model = judge_config_from_config(config)["model"].strip()
    return bool(agent_model) and judge_model == agent_model


def judge_manifest_block(config: Mapping[str, Any]) -> dict[str, Any]:
    from .session_action_baselines import LITERAL_CANONICALIZER

    resolved = judge_config_from_config(config)
    return {
        "version": JUDGE_VERSION,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "prompt_digest": JUDGE_PROMPT_DIGEST,
        "model": resolved["model"],
        "reasoning_effort": resolved["reasoning_effort"],
        "temperature": resolved["temperature"],
        "granularity": JUDGE_GRANULARITY,
        "adjudicable_types": sorted(ADJUDICABLE_TYPES),
        "quantity_policy": "exact",
        "fallback": "literal_on_error",
        # Disclosure: a judge that is the agent's own model can share its
        # blind spots. The literal-only score is kept next to the judged
        # one (``evaluation.literal``) so the judge's effect is auditable.
        "agent_model": str(config.get("model") or ""),
        "same_model_as_agent": judge_uses_agent_model(config),
        "literal_canonicalizer": LITERAL_CANONICALIZER,
        "literal_score_preserved": True,
    }


def apply_semantic_judge(
    evaluation: Mapping[str, Any],
    *,
    rubric: Mapping[str, Any],
    recorded: Mapping[str, Any] | None = None,
    judge_client: Any,
    definitions: Mapping[str, Any] | None = None,
    forbidden_by_field: Mapping[str, Any] | None = None,
    completed: bool | None = None,
    safety_violations: Sequence[str] | None = None,
    judge_config: Mapping[str, Any] | None = None,
    probe_id: str = "",
) -> dict[str, Any]:
    """Return a new evaluation with the semantic-judge overlay applied.

    The literal ``evaluation`` is never mutated.  Statuses, counts,
    incorrect/unknown/forbidden lists and ``success`` are recomputed with
    the same formula as ``evaluate_action_task`` (plus the forbidden guard
    of plan §3.3); ``scoring_scope`` becomes ``SEMANTIC_SCORING_SCOPE`` and
    a ``judge`` block records every verdict/error for audit.  This function
    never raises because of the judge: any client failure falls back
    per-field to the literal status with a machine-readable error.
    """

    result = copy.deepcopy(dict(evaluation))
    # The deterministic literal outcome, kept verbatim next to the judged
    # one so every judged score can be reported without the judge too.
    result["literal"] = {
        "success": bool(evaluation.get("success")),
        "field_statuses": dict(evaluation.get("field_statuses") or {}),
        "correct_field_count": int(evaluation.get("correct_field_count") or 0),
    }
    values: Mapping[str, Any] = (
        recorded if recorded is not None else (result.get("recorded_values") or {})
    )
    literal_statuses = dict(result.get("field_statuses") or {})
    statuses = dict(literal_statuses)

    forbidden = forbidden_fields(rubric, values, forbidden_by_field)
    for field in forbidden:
        if field in statuses:
            statuses[field] = "incorrect"
    result["forbidden_current_fields"] = list(forbidden)

    resolved = _resolve_judge_config(judge_client, judge_config)
    judge_block: dict[str, Any] = {
        "version": JUDGE_VERSION,
        "prompt_digest": JUDGE_PROMPT_DIGEST,
        "model": resolved["model"],
        "reasoning_effort": resolved["reasoning_effort"],
        "temperature": resolved["temperature"],
        "granularity": JUDGE_GRANULARITY,
        "fields": {},
        "errors": {},
        "calls": 0,
        "cost_usd": 0.0,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    }

    adjudicable = adjudicable_fields(
        rubric, values, literal_statuses, forbidden_by_field
    )
    # Forbidden fields were forced incorrect above and are excluded from
    # adjudication by adjudicable_fields; recompute against live statuses
    # is unnecessary because forbidden already failed its literal check too
    # whenever it was incorrect, and correct/manual_review are never sent.
    if adjudicable:
        contexts = build_field_contexts(rubric, values, adjudicable, definitions)
        judge_block["calls"] = 1
        # This batch's own spend, captured the moment judge_batch returns
        # it.  Kept outside the try body so a post-processing failure below
        # still books the paid batch instead of 0.
        batch_usage: Any = None
        batch_cost: Any = None
        try:
            raw_result = judge_client.judge_batch(
                probe_id=str(probe_id), fields=contexts
            )
            raw: Any = raw_result
            if isinstance(raw_result, tuple):
                raw = raw_result[0] if raw_result else {}
                if len(raw_result) > 1:
                    batch_usage = raw_result[1]
                if len(raw_result) > 2:
                    batch_cost = raw_result[2]
            valid, errors = parse_judge_verdicts(raw, adjudicable)
            judge_block["errors"] = dict(errors)
            extras = _extra_fields(raw, adjudicable)
            if extras:
                judge_block["extra_fields"] = extras
            for field, verdict_info in valid.items():
                judge_block["fields"][field] = {
                    "verdict": verdict_info["verdict"],
                    "reason": verdict_info["reason"],
                    "literal_status": literal_statuses.get(field, "incorrect"),
                }
                if verdict_info["verdict"] == "correct":
                    statuses[field] = "correct"
            # Book only the numbers this batch returned with its result,
            # never client-level ``last_usage``/``last_cost_usd``: with a
            # shared client judging in parallel those belong to whichever
            # probe finished last.
            if isinstance(batch_usage, Mapping):
                judge_block["usage"] = {
                    "prompt_tokens": int(batch_usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(batch_usage.get("completion_tokens") or 0),
                }
            judge_block["cost_usd"] = float(batch_cost or 0.0)
        except Exception as exc:  # judge must never break the agent run
            label = _judge_error_label(exc)
            judge_block["errors"] = {field: label for field in adjudicable}
            # If judge_batch already returned a paid batch, book that
            # batch (post-processing failed after payment).  Otherwise
            # book only what the failed call itself spent (attached to
            # the error by the client/provider), never the client's
            # previous call: ``last_usage`` belongs to whichever probe
            # finished last.
            if batch_usage is not None or batch_cost is not None:
                usage: Any = batch_usage
                cost: Any = batch_cost
            else:
                usage = getattr(exc, "usage", None)
                cost = getattr(exc, "cost_usd", 0.0)
            if isinstance(usage, Mapping):
                judge_block["usage"] = {
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                }
            judge_block["cost_usd"] = float(cost or 0.0)

    result["field_statuses"] = statuses
    version = rubric.get("version")
    if version is None:
        version = result.get("rubric_version", 2)
    incorrect = [n for n, s in statuses.items() if s == "incorrect"]
    review = (
        [n for n, s in statuses.items() if s == "manual_review"] if version == 2 else []
    )
    unknown = [n for n, s in statuses.items() if s == "unknown"] if version == 3 else []
    result["incorrect_fields"] = incorrect
    result["manual_review_fields"] = review
    result["unknown_fields"] = unknown
    result["correct_field_count"] = sum(s == "correct" for s in statuses.values())
    result["field_count"] = len(statuses)
    completed_value = (
        bool(result.get("completed")) if completed is None else bool(completed)
    )
    result["completed"] = completed_value
    safety = (
        list(result.get("safety_violations") or [])
        if safety_violations is None
        else list(safety_violations)
    )
    result["success"] = bool(
        completed_value
        and not incorrect
        and not review
        and not unknown
        and not forbidden
        and not safety
    )
    result["scoring_scope"] = SEMANTIC_SCORING_SCOPE
    result["judge"] = judge_block
    return result


def _usage_counts(usage: Any) -> dict[str, int]:
    source = usage if isinstance(usage, Mapping) else {}
    return {
        "prompt_tokens": int(source.get("prompt_tokens") or 0),
        "completion_tokens": int(source.get("completion_tokens") or 0),
        "cached_tokens": int(source.get("cached_tokens") or 0),
        "reasoning_tokens": int(source.get("reasoning_tokens") or 0),
    }


class LiveSemanticJudge:
    """``JudgeClient`` over a chat provider's ``complete_json``.

    The wrapped provider shares the arm's ``BudgetGuard`` / quota limiter /
    generation gate, so judge calls draw on the same call and dollar budgets
    (max_calls derivation adds one batch slot per probe).  Judge records are
    kept on this client only — never in the agent ``calls.jsonl``.
    """

    def __init__(
        self,
        provider: Any,
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self.provider = provider
        self.model = str(model or getattr(provider, "model", "") or "")
        self.reasoning_effort = str(
            reasoning_effort or getattr(provider, "reasoning_effort", None) or "minimal"
        )
        self.temperature = 0.0 if temperature is None else float(temperature)
        self.max_output_tokens = int(max_output_tokens or 1024)
        self.records: list[dict[str, Any]] = []
        self.calls_made = 0
        self.last_usage: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        self.last_cost_usd = 0.0
        self.total_cost_usd = 0.0
        self._lock = threading.Lock()

    def judge_batch(
        self, *, probe_id: str, fields: list[JudgeFieldContext]
    ) -> tuple[Any, Mapping[str, Any], float]:
        messages = build_judge_messages(probe_id, fields)
        field_names = [context.field for context in fields]
        try:
            raw, usage, cost = self.provider.complete_json(
                messages,
                effort=self.reasoning_effort,
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
            )
        except Exception as exc:
            # A failed call books only what it itself spent: the usage and
            # cost the provider attached (an answered but unparseable
            # reply), else nothing. ``last_usage``/``last_cost_usd`` are
            # reset so no caller can read the previous probe's numbers.
            failed_usage = _usage_counts(getattr(exc, "usage", None))
            failed_cost = float(getattr(exc, "cost_usd", 0.0) or 0.0)
            try:
                exc.usage = dict(failed_usage)  # type: ignore[attr-defined]
                exc.cost_usd = failed_cost  # type: ignore[attr-defined]
            except AttributeError:  # pragma: no cover - slotted exceptions
                pass
            with self._lock:
                self.calls_made += 1
                self.last_usage = dict(failed_usage)
                self.last_cost_usd = failed_cost
                self.total_cost_usd += failed_cost
                self.records.append(
                    {
                        "probe_id": str(probe_id),
                        "status": "failed",
                        "error": str(exc)[:500],
                        "fields": field_names,
                        "usage": dict(failed_usage),
                        "cost_usd": failed_cost,
                    }
                )
            raise
        usage_dict = dict(usage) if isinstance(usage, Mapping) else {}
        cost_value = float(cost or 0.0)
        batch_usage = {
            "prompt_tokens": int(usage_dict.get("prompt_tokens") or 0),
            "completion_tokens": int(usage_dict.get("completion_tokens") or 0),
            "cached_tokens": int(usage_dict.get("cached_tokens") or 0),
            "reasoning_tokens": int(usage_dict.get("reasoning_tokens") or 0),
        }
        with self._lock:
            self.calls_made += 1
            self.last_usage = dict(batch_usage)
            self.last_cost_usd = cost_value
            self.total_cost_usd += cost_value
            self.records.append(
                {
                    "probe_id": str(probe_id),
                    "status": "ok",
                    "fields": field_names,
                    "usage": dict(batch_usage),
                    "cost_usd": cost_value,
                }
            )
        # This batch's own spend travels with its result so a parallel
        # caller sharing this client cannot book another probe's numbers
        # (``last_usage``/``last_cost_usd`` above are diagnostics only).
        raw_payload = dict(raw) if isinstance(raw, Mapping) else raw
        return raw_payload, dict(batch_usage), cost_value


def make_live_semantic_judge(
    config: Mapping[str, Any],
    guard: Any,
    generation_gate: Any = None,
    quota_limiter: Any | None = None,
) -> LiveSemanticJudge:
    """Build the live judge for one arm, sharing guard/gate/limiter.

    ``quota_limiter`` is the benchmark-global provider token bucket
    (created once in ``run()``); when passed it is reused as-is so
    judge attempts draw on the same bucket as agent/extraction/ReMe
    proxy attempts. Falls back to a fresh config-derived limiter when
    neither a gate nor an explicit limiter is supplied (standalone
    callers such as the rescore tool).
    """

    from .session_action_providers import (
        OpenAICompatibleChatProvider,
        make_provider_quota_limiter,
    )

    resolved = judge_config_from_config(config)
    if not resolved["model"]:
        raise SessionActionError("judge requires a model")
    semaphore = generation_gate.semaphore if generation_gate is not None else None
    limiter = (
        generation_gate.limiter
        if generation_gate is not None
        else quota_limiter
        if quota_limiter is not None
        else make_provider_quota_limiter(dict(config))
    )
    cached_rate = config.get("cached_input_rate_usd_per_million")
    provider = OpenAICompatibleChatProvider(
        base_url=str(config.get("base_url") or "https://api.meta.ai/v1"),
        model=resolved["model"],
        api_key_env=str(config.get("api_key_env") or "MODEL_API_KEY"),
        guard=guard,
        timeout_s=float(config.get("timeout_s") or 120.0),
        temperature=resolved["temperature"],
        max_output_tokens=resolved["max_output_tokens"],
        input_rate=float(config.get("input_rate_usd_per_million") or 0.0),
        cached_input_rate=(float(cached_rate) if cached_rate is not None else None),
        output_rate=float(config.get("output_rate_usd_per_million") or 0.0),
        reasoning_effort=resolved["reasoning_effort"],
        route=config.get("route"),
        allow_fallbacks=bool(config.get("allow_fallbacks", False)),
        quota_limiter=limiter,
        prompt_cache_key=False,
        prompt_cache_run_id=(
            str(config["prompt_cache_run_id"])
            if config.get("prompt_cache_run_id")
            else None
        ),
        generation_semaphore=semaphore,
    )
    return LiveSemanticJudge(
        provider,
        model=resolved["model"],
        reasoning_effort=resolved["reasoning_effort"],
        temperature=resolved["temperature"],
        max_output_tokens=resolved["max_output_tokens"],
    )
