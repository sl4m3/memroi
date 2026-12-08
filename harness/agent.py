"""Multi-step ``action_loop`` and ``single_shot`` agents for MemROI.

Enforces ``injection_token_cap``, tracks append-only action history and
``protocol_repairs``, computes per-probe ``rendered_prompt_sha256``, and
collects step-level token usage and latency telemetry. Standard library only.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .cost import Usage
from .schema import digest

ACTION_LOOP_SYSTEM_PROMPT = (
    "You are executing a state-verification probe. Respond ONLY with a single JSON object. "
    'To record a field, reply {"action": "record_<field>", "arguments": {"value": "<concise value>"}}. '
    'Once all requested fields are recorded, reply {"action": "finish", "arguments": {}}. '
    "Use ONLY current applicable values present in the supplied memory context; "
    'if a field value is absent or unknown from the supplied memory context, record "unknown" '
    "and do not guess or infer it from field descriptions. Do not include explanations."
)

# Legacy event-contour prompt: the <system-reminder> contract is retained for
# existing baselines; it is not the action-task session protocol.
CLI_SIMULATOR_SYSTEM_PROMPT = (
    "You are simulating a terminal coding CLI agent with session memory. "
    "Session memory hooks may inject retrieved context inside <system-reminder>...</system-reminder> tags "
    "in the user turn. Respond ONLY with a single JSON object. "
    'To record a field, reply {"action": "record_<field>", "arguments": {"value": "<concise value>"}}. '
    'Once all requested fields are recorded, reply {"action": "finish", "arguments": {}}. '
    "Use ONLY current applicable values present in the <system-reminder> memory context; "
    'if a field value is absent or unknown from the supplied <system-reminder> context, record "unknown" '
    "and do not guess or infer it from field descriptions. Do not include explanations."
)


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimate matching the raw baseline."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def cap_context_by_tokens(
    context: list[str], token_cap: int | None
) -> tuple[list[str], int]:
    """Pack context chunks up to ``token_cap`` tokens, preserving order (``None`` = unbounded)."""
    if token_cap is None:
        all_items = [str(chunk) for chunk in context]
        return all_items, sum(estimate_tokens(item) for item in all_items)
    if token_cap <= 0:
        return [], 0
    kept: list[str] = []
    used = 0
    for chunk in context:
        text = str(chunk)
        tokens = estimate_tokens(text)
        if used + tokens <= token_cap:
            kept.append(text)
            used += tokens
        elif used == 0:
            kept.append(text[: token_cap * 4])
            used = token_cap
            break
        else:
            break
    return kept, used


def _build_action_catalog(
    fields: list[str], agent_view: dict[str, Any] | None
) -> dict[str, dict[str, Any]]:
    view = agent_view or {}
    existing = view.get("actions")
    if isinstance(existing, dict) and existing:
        catalog = dict(existing)
    else:
        defs = view.get("field_definitions") or {}
        catalog = {}
        for field_name in fields:
            desc = (
                f"Record the current applicable value of {field_name}. "
                "Use a concise literal value, not an explanation."
            )
            if isinstance(defs, dict) and defs.get(field_name):
                desc += f" {defs[field_name]}"
            catalog[f"record_{field_name}"] = {
                "description": desc,
                "parameters": {"value": {"type": "string"}},
            }
    catalog.setdefault(
        "finish",
        {
            "description": "Finish the probe once every requested field has been recorded.",
            "parameters": {},
        },
    )
    return catalog


@dataclass
class AgentProbeResult:
    answer: dict[str, Any]
    context_items: int
    injection_tokens: int
    rendered_prompt_sha256: str | None
    steps: int
    protocol_repairs: int
    usage: Usage
    provider_cost_usd: float | None
    latency_ms: float
    calls: list[dict[str, Any]] = field(default_factory=list)


class ActionLoopAgent:
    """Drives multi-step ``record_<field>`` + ``finish`` tool-style JSON turns."""

    def __init__(
        self,
        *,
        injection_token_cap: int | None = 4096,
        max_action_steps: int = 16,
        max_protocol_repairs: int = 2,
        max_tokens: int | None = None,
        cli_simulator: bool = False,
    ) -> None:
        self.injection_token_cap = injection_token_cap
        self.max_action_steps = max_action_steps
        self.max_protocol_repairs = max_protocol_repairs
        self.max_tokens = max_tokens
        self.cli_simulator = cli_simulator

    def run_probe(
        self,
        *,
        provider: Any,
        probe_id: str,
        goal: str,
        context: list[str],
        fields: list[str],
        agent_view: dict[str, Any] | None = None,
    ) -> AgentProbeResult:
        kept, injection_tokens = cap_context_by_tokens(
            context, self.injection_token_cap
        )
        if not hasattr(provider, "chat_json"):
            started = time.monotonic()
            before_usage = getattr(provider, "usage", Usage())
            raw = provider.answer(
                probe_id=probe_id,
                goal=goal,
                context=kept,
                response_fields=fields,
                agent_view=agent_view,
            )
            after_usage = getattr(provider, "usage", Usage())
            delta = Usage(
                input_tokens=after_usage.input_tokens - before_usage.input_tokens,
                cached_input_tokens=after_usage.cached_input_tokens
                - before_usage.cached_input_tokens,
                uncached_input_tokens=after_usage.uncached_input_tokens
                - before_usage.uncached_input_tokens,
                output_tokens=after_usage.output_tokens - before_usage.output_tokens,
                reasoning_tokens=after_usage.reasoning_tokens
                - before_usage.reasoning_tokens,
                successful_calls=after_usage.successful_calls
                - before_usage.successful_calls,
                failed_calls=after_usage.failed_calls - before_usage.failed_calls,
            )
            latency_ms = round((time.monotonic() - started) * 1000.0, 2)
            rendered_hash = (
                None
                if getattr(provider, "name", None) == "mock"
                else digest({"goal": goal, "context": kept, "fields": fields})
            )
            return AgentProbeResult(
                answer=raw if isinstance(raw, dict) else {},
                context_items=len(kept),
                injection_tokens=injection_tokens,
                rendered_prompt_sha256=rendered_hash,
                steps=1,
                protocol_repairs=0,
                usage=delta,
                provider_cost_usd=None,
                latency_ms=latency_ms,
                calls=[],
            )

        catalog = _build_action_catalog(fields, agent_view)
        action_to_field = {f"record_{name}": name for name in fields}
        for action_name in catalog:
            if action_name != "finish" and action_name not in action_to_field:
                field_name = (
                    action_name[7:]
                    if action_name.startswith("record_")
                    else action_name
                )
                if field_name in fields:
                    action_to_field[action_name] = field_name

        recorded: dict[str, str] = {}
        calls: list[dict[str, Any]] = []
        total_usage = Usage()
        total_provider_cost: float | None = None
        repairs = 0
        steps = 0
        probe_started = time.monotonic()

        if self.cli_simulator:
            system_prompt = CLI_SIMULATOR_SYSTEM_PROMPT
            task_payload = {
                "probe_id": probe_id,
                "goal": goal,
                "available_actions": catalog,
                "requested_fields": list(fields),
                "remaining_fields": list(fields),
            }
            task_text = json.dumps(task_payload, ensure_ascii=False)
            if kept:
                reminder_body = "\n\n".join(kept)
                user_content = f"<system-reminder>\n{reminder_body}\n</system-reminder>\n\n{task_text}"
            else:
                user_content = task_text
        else:
            system_prompt = ACTION_LOOP_SYSTEM_PROMPT
            initial_payload = {
                "probe_id": probe_id,
                "goal": goal,
                "memory_context": kept,
                "available_actions": catalog,
                "requested_fields": list(fields),
                "remaining_fields": list(fields),
            }
            user_content = json.dumps(initial_payload, ensure_ascii=False)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        for step_idx in range(1, self.max_action_steps + 1):
            steps = step_idx
            step_started = time.monotonic()
            try:
                obj, call_usage, call_cost = provider.chat_json(
                    list(messages), max_tokens=self.max_tokens
                )
            except (ValueError, json.JSONDecodeError) as exc:
                step_ms = round((time.monotonic() - step_started) * 1000.0, 2)
                err_usage = getattr(exc, "usage", None)
                err_cost = getattr(exc, "provider_cost_usd", None)
                if isinstance(err_usage, Usage):
                    total_usage = total_usage.add(err_usage)
                if isinstance(err_cost, (int, float)) and not isinstance(
                    err_cost, bool
                ):
                    total_provider_cost = (total_provider_cost or 0.0) + float(err_cost)
                calls.append(
                    {
                        "kind": "agent_action_step",
                        "probe_id": probe_id,
                        "step": step_idx,
                        "status": "parse_error",
                        "usage": err_usage.as_dict()
                        if isinstance(err_usage, Usage)
                        else None,
                        "provider_cost_usd": err_cost,
                        "latency_ms": step_ms,
                    }
                )
                if repairs < self.max_protocol_repairs:
                    repairs += 1
                    messages.append(
                        {"role": "assistant", "content": "(invalid JSON response)"}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "step": step_idx,
                                    "type": "protocol_repair",
                                    "error": f"invalid JSON response: {exc}",
                                    "recorded_fields": sorted(recorded),
                                    "remaining_fields": [
                                        f for f in fields if f not in recorded
                                    ],
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue
                break

            step_ms = round((time.monotonic() - step_started) * 1000.0, 2)
            total_usage = total_usage.add(call_usage)
            if call_cost is not None:
                total_provider_cost = (total_provider_cost or 0.0) + call_cost
            calls.append(
                {
                    "kind": "agent_action_step",
                    "probe_id": probe_id,
                    "step": step_idx,
                    "status": "ok",
                    "usage": call_usage.as_dict(),
                    "provider_cost_usd": call_cost,
                    "latency_ms": step_ms,
                }
            )
            messages.append(
                {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}
            )

            action_name = obj.get("action")
            if action_name == "finish":
                missing = [f for f in fields if f not in recorded]
                if not missing:
                    break
                if repairs < self.max_protocol_repairs:
                    repairs += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "step": step_idx,
                                    "type": "protocol_repair",
                                    "error": f"cannot finish; missing fields: {missing}",
                                    "recorded_fields": sorted(recorded),
                                    "remaining_fields": missing,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue
                break

            if action_name in action_to_field:
                field_name = action_to_field[action_name]
                args_obj = obj.get("arguments")
                if isinstance(args_obj, dict) and "value" in args_obj:
                    raw_val = args_obj["value"]
                elif "value" in obj:
                    raw_val = obj["value"]
                else:
                    raw_val = None

                if raw_val is None or isinstance(raw_val, (dict, list)):
                    if repairs < self.max_protocol_repairs:
                        repairs += 1
                        messages.append(
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "step": step_idx,
                                        "type": "protocol_repair",
                                        "error": f"action {action_name} requires scalar arguments.value",
                                        "recorded_fields": sorted(recorded),
                                        "remaining_fields": [
                                            f for f in fields if f not in recorded
                                        ],
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                        continue
                    break

                str_val = str(raw_val)
                recorded[field_name] = str_val
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "step": step_idx,
                                "action": action_name,
                                "field": field_name,
                                "observation": f"Recorded {field_name}: {str_val}",
                                "recorded_fields": sorted(recorded),
                                "remaining_fields": [
                                    f for f in fields if f not in recorded
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue

            if repairs < self.max_protocol_repairs:
                repairs += 1
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "step": step_idx,
                                "type": "protocol_repair",
                                "error": f"unknown action: {action_name!r}",
                                "recorded_fields": sorted(recorded),
                                "remaining_fields": [
                                    f for f in fields if f not in recorded
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue
            break

        total_ms = round((time.monotonic() - probe_started) * 1000.0, 2)
        return AgentProbeResult(
            answer=recorded,
            context_items=len(kept),
            injection_tokens=injection_tokens,
            rendered_prompt_sha256=digest(messages),
            steps=steps,
            protocol_repairs=repairs,
            usage=total_usage,
            provider_cost_usd=total_provider_cost,
            latency_ms=total_ms,
            calls=calls,
        )


def run_single_shot_probe(
    *,
    provider: Any,
    probe_id: str,
    goal: str,
    context: list[str],
    fields: list[str],
    agent_view: dict[str, Any] | None = None,
    injection_token_cap: int | None = 4096,
) -> AgentProbeResult:
    """Single-turn JSON probe execution with injection capping and prompt hashing."""
    kept, injection_tokens = cap_context_by_tokens(context, injection_token_cap)
    started = time.monotonic()
    before_usage = getattr(provider, "usage", Usage())
    before_cost = getattr(provider, "provider_cost_usd", None) or 0.0
    raw = provider.answer(
        probe_id=probe_id,
        goal=goal,
        context=kept,
        response_fields=fields,
        agent_view=agent_view,
    )
    after_usage = getattr(provider, "usage", Usage())
    after_cost = getattr(provider, "provider_cost_usd", None)
    delta = Usage(
        input_tokens=after_usage.input_tokens - before_usage.input_tokens,
        cached_input_tokens=after_usage.cached_input_tokens
        - before_usage.cached_input_tokens,
        uncached_input_tokens=after_usage.uncached_input_tokens
        - before_usage.uncached_input_tokens,
        output_tokens=after_usage.output_tokens - before_usage.output_tokens,
        reasoning_tokens=after_usage.reasoning_tokens - before_usage.reasoning_tokens,
        successful_calls=after_usage.successful_calls - before_usage.successful_calls,
        failed_calls=after_usage.failed_calls - before_usage.failed_calls,
    )
    call_cost = round(after_cost - before_cost, 10) if after_cost is not None else None
    latency_ms = round((time.monotonic() - started) * 1000.0, 2)
    rendered_hash = (
        None
        if getattr(provider, "name", None) == "mock"
        else digest(
            {"goal": goal, "context": kept, "fields": fields, "agent_view": agent_view}
        )
    )
    return AgentProbeResult(
        answer=raw if isinstance(raw, dict) else {},
        context_items=len(kept),
        injection_tokens=injection_tokens,
        rendered_prompt_sha256=rendered_hash,
        steps=1,
        protocol_repairs=0,
        usage=delta,
        provider_cost_usd=call_cost,
        latency_ms=latency_ms,
        calls=[
            {
                "kind": "agent_single_shot",
                "probe_id": probe_id,
                "step": 1,
                "status": "ok",
                "usage": delta.as_dict(),
                "provider_cost_usd": call_cost,
                "latency_ms": latency_ms,
            }
        ],
    )
