"""Read-only OpenRouter key-usage snapshots for benchmark cost reconciliation.

Provider response usage remains the per-call source of truth. A key-usage
delta also captures possible charges when a transport fails before returning
a generation ID or usage. The delta is attributable to a benchmark only when
the key is not used concurrently elsewhere.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"


def openrouter_keys(*profiles: tuple[str, str, str]) -> dict[str, dict[str, Any]]:
    """Group selected ``(role, provider, secret)`` profiles without saving secrets."""
    keys: dict[str, dict[str, Any]] = {}
    for role, provider, secret in profiles:
        if provider != "openrouter" or not secret:
            continue
        fingerprint = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]
        entry = keys.setdefault(fingerprint, {"roles": [], "secret": secret})
        entry["roles"].append(role)
    return keys


def capture_key_usage(
    keys: Mapping[str, Mapping[str, Any]],
    *,
    key_url: str = OPENROUTER_KEY_URL,
) -> dict[str, dict[str, Any]]:
    """Return cumulative billed usage; never persist tokens or response bodies."""
    captured: dict[str, dict[str, Any]] = {}
    for fingerprint, entry in keys.items():
        record: dict[str, Any] = {"roles": sorted(entry["roles"]), "usage_usd": None}
        try:
            request = Request(
                key_url,
                headers={"Authorization": f"Bearer {entry['secret']}"},
            )
            with urlopen(request, timeout=15) as response:
                data = json.load(response)["data"]
            value = data["usage"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError("invalid key usage")
            record["usage_usd"] = float(value)
        except (
            HTTPError,
            URLError,
            OSError,
            TimeoutError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            record["error_type"] = type(exc).__name__
        captured[fingerprint] = record
    return captured


def reconcile_key_usage(
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    rows = []
    for fingerprint in sorted(set(before) | set(after)):
        start = before.get(fingerprint, {})
        end = after.get(fingerprint, {})
        first = start.get("usage_usd")
        last = end.get("usage_usd")
        delta = (
            round(float(last) - float(first), 9)
            if first is not None and last is not None and last >= first
            else None
        )
        rows.append(
            {
                "key_fingerprint": fingerprint,
                "roles": start.get("roles") or end.get("roles") or [],
                "usage_before_usd": first,
                "usage_after_usd": last,
                "billed_key_delta_usd": delta,
                "before_error_type": start.get("error_type"),
                "after_error_type": end.get("error_type"),
            }
        )
    complete = bool(rows) and all(
        row["billed_key_delta_usd"] is not None for row in rows
    )
    return {
        "source": "openrouter_key_cumulative_usage",
        "status": "known" if complete else "unavailable",
        "billed_key_delta_usd": (
            round(sum(row["billed_key_delta_usd"] for row in rows), 9)
            if complete
            else None
        ),
        "attribution": "key_level_delta_includes_any_concurrent_usage",
        "keys": rows,
    }


def combine_key_usage_segments(segments: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Preserve billed deltas across interrupted/resumed benchmark segments."""
    complete = bool(segments) and all(
        segment.get("status") == "known"
        and segment.get("billed_key_delta_usd") is not None
        for segment in segments
    )
    return {
        "source": "openrouter_key_cumulative_usage",
        "status": "known" if complete else "unavailable",
        "billed_key_delta_usd": (
            round(sum(float(segment["billed_key_delta_usd"]) for segment in segments), 9)
            if complete
            else None
        ),
        "attribution": "key_level_delta_includes_any_concurrent_usage",
        "segments": list(segments),
    }
