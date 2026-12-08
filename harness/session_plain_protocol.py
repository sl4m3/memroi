"""Canonical plain Chat Completions protocol for session baselines.

The wire is deliberately small: one ``system`` message, an optional memory
injection, and one ``user`` message carrying a deterministically reduced copy
of ``probe.user_message``. Prefix messages are copied verbatim from schema v3
``probe_messages()``; provenance/meta is never exposed.

The reducer removes action-task scaffolding from the public probe prompt at
render time. Frozen data files are never rewritten. ``calls.jsonl`` carries
the exact removed fragments and their digests.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .session_action_baselines import (
    DEFAULT_CONTEXT_BUDGET_TOKENS,
    DEFAULT_TOP_K,
    ContextOverflow,
    FTS5Backend,
    MEMORY_INJECTION_TOKEN_BUDGET,
    canonical_json,
    digest_text,
    token_count,
)
from .session_action_baselines import _language_name as language_name  # noqa: F401

PLAIN_PROTOCOL = "plain"
PLAIN_PROTOCOL_VERSION = 1
SESSION_SCHEMA_VERSION = 3
PROMPT_POLICY = "reduced_v1"
REDUCER_VERSION = "reduced_v1"
INJECTION_ROLE = "developer"

PLAIN_SYSTEM_PROMPT = (
    "You are an engineer recovering project history from the supplied "
    "conversation. Use only facts present in that conversation. Reply with one "
    "literal value per requested field, in the requested order, without "
    "explanations or certainty assessments. Do not call tools and do not "
    "describe your reasoning. If a requested value is not present, write "
    "unknown for that field."
)

_ACTION_SCAFFOLDING_RE = re.compile(
    r"[ \t]*[^.!?\n]*\bthrough its action\b[^.!?\n]*[.!?]?", re.IGNORECASE
)
_OBSERVATION_RE = re.compile(r"(?m)^[ \t]*Initial observation:.*(?:\n|$)")
_AVAILABLE_RE = re.compile(
    r"(?m)^[ \t]*Available actions:[ \t]*\r?\n\{.*?^\}[ \t]*(?:\n|$)",
    re.DOTALL,
)


def plain_system_prompt(language: str = "en") -> str:
    """System message body with the same language prefix as action-task."""

    if not isinstance(language, str) or not language.strip():
        raise ValueError("plain prompt language is not configured")
    return f"Answer in {language_name(language)}. " + PLAIN_SYSTEM_PROMPT


def reduce_probe_message(text: str) -> dict[str, Any]:
    """Remove action-task scaffolding from a public probe prompt.

    The goal question, format hints (``Answer with the date only``,
    ``Digits only``) and the ``Response fields ...`` block are preserved.
    Mini prompts contain none of the removed markers, so the reducer is a
    no-op for them.
    """

    if not isinstance(text, str):
        raise ValueError("probe.user_message must be a string")
    removed: list[dict[str, str]] = []
    reduced = text

    def apply(pattern: re.Pattern[str], kind: str) -> None:
        nonlocal reduced
        for match in list(pattern.finditer(reduced)):
            fragment = match.group(0).strip()
            if not fragment:
                continue
            removed.append(
                {
                    "kind": kind,
                    "digest": digest_text(fragment),
                    "text": fragment,
                }
            )
        reduced = pattern.sub("", reduced).strip()

    apply(_ACTION_SCAFFOLDING_RE, "action_scaffolding_sentence")
    apply(_OBSERVATION_RE, "initial_observation")
    apply(_AVAILABLE_RE, "available_actions_block")
    if removed:
        reduced = re.sub(r"\n{3,}", "\n\n", reduced).strip()
    return {
        "text": reduced,
        "original_digest": digest_text(text),
        "reduced_digest": digest_text(reduced),
        "reducer_version": REDUCER_VERSION,
        "removed": removed,
    }


def _public_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """Copy only Chat Completions keys, dropping every provenance field."""

    role = str(message.get("role") or "")
    clean: dict[str, Any] = {"role": role, "content": str(message.get("content") or "")}
    if role == "tool":
        clean["tool_call_id"] = str(message.get("tool_call_id") or "")
    if role == "assistant" and "tool_calls" in message:
        clean["tool_calls"] = [
            {
                "id": call["id"],
                "type": call["type"],
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                },
            }
            for call in message["tool_calls"]
        ]
    return clean


def fold_developer_into_system(
    conversation: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Provider fallback: merge the single developer injection into system."""

    wire = [_public_message(message) for message in conversation]
    developers = [
        index
        for index, message in enumerate(wire)
        if message.get("role") == "developer"
    ]
    if len(developers) > 1:
        raise ValueError("plain protocol allows at most one developer message")
    if not developers:
        return wire
    index = developers[0]
    injection = str(wire[index].get("content") or "")
    systems = [item for item in wire if item.get("role") == "system"]
    if not systems:
        raise ValueError("plain protocol requires a system message")
    systems[0]["content"] = str(systems[0].get("content") or "") + "\n\n" + injection
    return [message for message in wire if message.get("role") != "developer"]


def build_plain_conversation(
    *,
    messages: Sequence[Mapping[str, Any]],
    probe_message: str,
    arm: str,
    language: str = "en",
    top_k: int = DEFAULT_TOP_K,
    injection_budget_tokens: int = MEMORY_INJECTION_TOKEN_BUDGET,
    context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
) -> dict[str, Any]:
    """Build the exact wire for one probe and one arm."""

    if arm not in {"no_memory", "raw_history", "sqlite_fts5"}:
        raise ValueError(f"unknown plain arm: {arm}")
    if context_budget_tokens <= 0:
        raise ValueError("context budget must be positive")

    clean_messages = [_public_message(message) for message in messages]
    reduction = reduce_probe_message(probe_message)
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": plain_system_prompt(language)}
    ]
    memory: dict[str, Any] = {
        "text": "",
        "tokens": 0,
        "item_count": 0,
        "omitted_count": 0,
        "diagnostics": {},
    }
    injection_role: str | None = None
    injected_item_count = 0

    if arm == "raw_history":
        prefix_tokens = token_count(canonical_json(clean_messages))
        if prefix_tokens > context_budget_tokens:
            raise ContextOverflow(
                f"raw_history needs {prefix_tokens} tokens, "
                f"budget is {context_budget_tokens}"
            )
        conversation.extend(clean_messages)
        injected_item_count = len(clean_messages)
        memory = {
            "text": canonical_json(clean_messages),
            "tokens": prefix_tokens,
            "item_count": injected_item_count,
            "omitted_count": 0,
            "diagnostics": {
                "backend": "raw_history",
                "message_count": injected_item_count,
                "query": probe_message,
            },
        }
    elif arm == "sqlite_fts5":
        backend = FTS5Backend(
            clean_messages, top_k=top_k, budget=injection_budget_tokens
        )
        try:
            context = backend.recall(probe_message)
        finally:
            backend.close()
        diagnostics = dict(context.diagnostics)
        diagnostics["query_digest"] = digest_text(probe_message)
        diagnostics["fallback"] = False
        memory = {
            "text": context.text,
            "tokens": context.tokens,
            "item_count": context.item_count,
            "omitted_count": context.omitted_count,
            "diagnostics": diagnostics,
        }
        injected_item_count = context.item_count
        if context.text:
            injection_role = INJECTION_ROLE
            conversation.append({"role": INJECTION_ROLE, "content": context.text})

    conversation.append({"role": "user", "content": reduction["text"]})
    return {
        "conversation": conversation,
        "prompt": reduction["text"],
        "original_prompt": probe_message,
        "prompt_reduction": reduction,
        "arm": arm,
        "injection_role": injection_role,
        "injected_item_count": injected_item_count,
        "memory": memory,
        "system_prompt_digest": digest_text(conversation[0]["content"]),
    }
