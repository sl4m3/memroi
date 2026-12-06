"""Cross-arm bundle comparison, Markdown summary, and self-contained SVG plots.

Reads MemROI scientific station bundles (`manifest.json`, `metrics.json`,
`billing.json`), optionally verifies each bundle via `verify_bundle`, checks
experimental parity across arms, and renders leaderboard Markdown tables plus
self-contained SVG charts. Standard library only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape

from .bundle_verify import verify_bundle


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _extract_arm_summary(
    bundle_dir: Path, *, verify: bool = True
) -> dict[str, Any]:
    target = Path(bundle_dir).resolve()
    manifest = _load_json(target / "manifest.json")
    metrics = _load_json(target / "metrics.json")
    billing = _load_json(target / "billing.json")

    verification = verify_bundle(target) if verify else None
    spec = manifest.get("spec") or {}
    arm_meta = manifest.get("arm") or {}
    agent_llm = spec.get("agent_llm") or {}
    memory_llm = spec.get("memory_llm") or {}
    embedding = spec.get("embedding") or {}
    execution = spec.get("execution") or {}
    costs = metrics.get("costs") or {}
    model_usd = costs.get("model_priced_usd") or {}
    ref_usd = costs.get("reference_usd") or {}
    tokens = metrics.get("tokens") or {}
    err_tax = metrics.get("error_taxonomy") or {}
    latency = metrics.get("latency_ms") or {}

    probes_passed = int(metrics.get("probes_passed") or 0)
    probes_total = int(metrics.get("probes_total") or 0)
    fields_correct = int(metrics.get("fields_correct") or 0)
    fields_total = int(metrics.get("fields_total") or 0)

    return {
        "adapter": str(metrics.get("adapter") or arm_meta.get("adapter") or target.name),
        "bundle_dir": str(target),
        "adapter_version": arm_meta.get("adapter_version"),
        "adapter_mode": arm_meta.get("adapter_mode"),
        "parity_status": arm_meta.get("parity_status"),
        "metering_point": arm_meta.get("metering_point"),
        "self_test": bool(manifest.get("self_test", False)),
        "verified": verification.ok if verification is not None else None,
        "verification": verification.to_dict() if verification is not None else None,
        "suite": spec.get("suite"),
        "corpus_sha256": manifest.get("corpus_sha256"),
        "rubric_sha256": manifest.get("rubric_sha256"),
        "agent_model": agent_llm.get("model"),
        "agent_reasoning_effort": agent_llm.get("reasoning_effort"),
        "memory_model": memory_llm.get("model"),
        "memory_reasoning_effort": memory_llm.get("reasoning_effort"),
        "embedding_model": embedding.get("model"),
        "agent_mode": execution.get("agent_mode"),
        "ingest_granularity": execution.get("ingest_granularity"),
        "probes_passed": probes_passed,
        "probes_total": probes_total,
        "accuracy_pct": (
            round(100.0 * probes_passed / probes_total, 2) if probes_total else 0.0
        ),
        "fields_correct": fields_correct,
        "fields_total": fields_total,
        "field_accuracy_pct": (
            round(100.0 * fields_correct / fields_total, 2) if fields_total else 0.0
        ),
        "cost_scope": costs.get("cost_scope"),
        "memory_cost_status": costs.get("memory_cost_status"),
        "model_agent_usd": float(model_usd.get("agent") or 0.0),
        "model_memory_usd": float(model_usd.get("memory_llm") or 0.0),
        "model_embedding_usd": float(model_usd.get("embedding") or 0.0),
        "model_total_usd": float(model_usd.get("total") or 0.0),
        "reference_total_usd": float(ref_usd.get("total") or 0.0),
        "actual_provider_usd": costs.get("actual_provider_usd"),
        "billed_key_delta_usd": billing.get("billed_key_delta_usd"),
        "billing_status": billing.get("status"),
        "token_amplification_vs_raw_history": costs.get(
            "token_amplification_vs_raw_history"
        ),
        "tokens": tokens,
        "error_taxonomy": err_tax,
        "latency_ms": latency,
    }


def _check_cross_arm_parity(arms: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(arms) <= 1:
        return {"consistent": True, "mismatches": []}
    parity_fields = (
        ("corpus_sha256", "corpus_sha256"),
        ("rubric_sha256", "rubric_sha256"),
        ("agent_model", "agent_llm.model"),
        ("agent_reasoning_effort", "agent_llm.reasoning_effort"),
        ("agent_mode", "execution.agent_mode"),
        ("ingest_granularity", "execution.ingest_granularity"),
    )
    mismatches: list[str] = []
    for key, label in parity_fields:
        vals = {arm.get(key) for arm in arms}
        if len(vals) > 1:
            mismatches.append(f"{label} differs across arms: {sorted(str(v) for v in vals)}")
    return {"consistent": not mismatches, "mismatches": mismatches}


def compare_bundles(
    bundle_dirs: Sequence[Path], *, verify: bool = True
) -> dict[str, Any]:
    """Compare multiple MemROI station bundles on accuracy, cost, tokens, and latency."""
    if not bundle_dirs:
        raise ValueError("at least one bundle directory is required")
    arms = [_extract_arm_summary(path, verify=verify) for path in bundle_dirs]
    arms.sort(
        key=lambda arm: (
            -arm["probes_passed"],
            -arm["fields_correct"],
            arm["model_total_usd"],
            arm["adapter"],
        )
    )
    parity_check = _check_cross_arm_parity(arms)
    return {
        "schema_version": 1,
        "protocol": "memroi-0.3",
        "arm_count": len(arms),
        "parity_check": parity_check,
        "arms": arms,
    }


def _fmt_usd(val: Any) -> str:
    if val is None:
        return "—"
    return f"${float(val):.6f}"


def render_markdown(comparison: dict[str, Any]) -> str:
    """Render a GFM comparison report for multiple MemROI arms."""
    arms = comparison.get("arms", [])
    parity = comparison.get("parity_check") or {}

    lines: list[str] = [
        "# MemROI Experiment Comparison",
        "",
        f"- Arms compared: `{len(arms)}`",
        f"- Cross-arm parity: `{'PASS' if parity.get('consistent') else 'MISMATCH'}`",
    ]
    if parity.get("mismatches"):
        for item in parity["mismatches"]:
            lines.append(f"  - Parity difference: `{item}`")

    lines.extend(
        [
            "",
            "## Summary Leaderboard",
            "",
            "| Adapter | Probes | Fields | Model Total USD | Actual USD | Scope | Parity | Verified |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in arms:
        verified_str = (
            "PASS"
            if arm["verified"] is True
            else ("FAIL" if arm["verified"] is False else "skipped")
        )
        lines.append(
            "| {adapter} ({version}) | {pp}/{pt} ({pct:.1f}%) | {fc}/{ft} | {musd} | {ausd} | {scope} | {parity} | {ver} |".format(
                adapter=arm["adapter"],
                version=arm.get("adapter_version") or "?",
                pp=arm["probes_passed"],
                pt=arm["probes_total"],
                pct=arm["accuracy_pct"],
                fc=arm["fields_correct"],
                ft=arm["fields_total"],
                musd=_fmt_usd(arm["model_total_usd"]),
                ausd=_fmt_usd(arm["actual_provider_usd"]),
                scope=arm.get("cost_scope") or "—",
                parity=arm.get("parity_status") or "—",
                ver=verified_str,
            )
        )

    lines.extend(
        [
            "",
            "## Cost, Token, and Latency Breakdown",
            "",
            "| Adapter | Agent USD | Memory LLM USD | Embed USD | Agent Tokens | Memory LLM Tokens | Ingest Total (ms) | Retrieve p50 (ms) | Repairs |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in arms:
        tokens = arm.get("tokens") or {}
        agent_tok = int((tokens.get("agent") or {}).get("total_tokens") or 0)
        mem_tok = int((tokens.get("memory_llm") or {}).get("total_tokens") or 0)
        lat = arm.get("latency_ms") or {}
        repairs = int((arm.get("error_taxonomy") or {}).get("protocol_repairs") or 0)
        lines.append(
            "| {adapter} | {au} | {mu} | {eu} | {at:,} | {mt:,} | {ing:.1f} | {ret:.1f} | {rep} |".format(
                adapter=arm["adapter"],
                au=_fmt_usd(arm["model_agent_usd"]),
                mu=_fmt_usd(arm["model_memory_usd"]),
                eu=_fmt_usd(arm["model_embedding_usd"]),
                at=agent_tok,
                mt=mem_tok,
                ing=float(lat.get("ingest_total") or 0.0),
                ret=float(lat.get("retrieve_p50") or 0.0),
                rep=repairs,
            )
        )

    return "\n".join(lines) + "\n"


_PALETTE = (
    "#2563eb",
    "#059669",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4b5563",
)


def render_accuracy_vs_cost_svg(comparison: dict[str, Any]) -> str:
    """Render a self-contained SVG scatter chart of Accuracy (%) vs Model Total USD."""
    arms = comparison.get("arms", [])
    width, height = 760, 440
    left, right, top, bottom = 72, 32, 48, 64
    plot_w = width - left - right
    plot_h = height - top - bottom

    max_cost = max([float(arm["model_total_usd"]) for arm in arms] + [0.001])
    x_max = max_cost * 1.18
    if x_max <= 0:
        x_max = 0.01

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        f'<text x="{left}" y="28" font-family="system-ui, sans-serif" font-size="16" font-weight="600" fill="#111827">MemROI: Probe Accuracy (%) vs Total Cost (Model-Priced USD)</text>',
    ]

    # Gridlines Y (0..100%)
    for pct in (0, 25, 50, 75, 100):
        y = top + plot_h * (1.0 - pct / 100.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="11" fill="#6b7280">{pct}%</text>'
        )

    # Gridlines X (5 ticks)
    for i in range(5):
        frac = i / 4.0
        x = left + plot_w * frac
        val = x_max * frac
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#f3f4f6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" fill="#6b7280">${val:.4f}</text>'
        )

    # Axes
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#9ca3af" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" stroke="#9ca3af" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Model-Priced Total Cost (USD)</text>'
    )

    placed: list[tuple[float, float]] = []
    for idx, arm in enumerate(arms):
        color = _PALETTE[idx % len(_PALETTE)]
        cx = left + plot_w * (float(arm["model_total_usd"]) / x_max)
        cy = top + plot_h * (1.0 - float(arm["accuracy_pct"]) / 100.0)

        label_y = cy - 10
        for px, py in placed:
            if abs(px - cx) < 95 and abs(py - label_y) < 18:
                label_y += 18
        if label_y > top + plot_h - 6:
            label_y = cy - 12
        if label_y < top + 14:
            label_y = cy + 16
        placed.append((cx, label_y))

        anchor = "end" if cx > left + plot_w * 0.72 else "start"
        dx = -10 if anchor == "end" else 10
        label = escape(
            f"{arm['adapter']} ({arm['probes_passed']}/{arm['probes_total']}, ${arm['model_total_usd']:.4f})"
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" font-family="system-ui, sans-serif" font-size="12" font-weight="500" fill="#111827">{label}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_cost_breakdown_svg(comparison: dict[str, Any]) -> str:
    """Render a horizontal stacked SVG chart of Agent vs Memory LLM vs Embedding USD."""
    arms = comparison.get("arms", [])
    left, right, top, bottom = 140, 120, 56, 48
    row_h = 44
    width = 760
    height = max(200, top + bottom + row_h * max(1, len(arms)))
    plot_w = width - left - right

    max_cost = max([float(arm["model_total_usd"]) for arm in arms] + [0.001])
    x_max = max_cost * 1.15
    if x_max <= 0:
        x_max = 0.01

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        '<text x="20" y="26" font-family="system-ui, sans-serif" font-size="16" font-weight="600" fill="#111827">MemROI: Cost Attribution (Agent vs Memory LLM vs Embedding)</text>',
        '<rect x="20" y="36" width="10" height="10" fill="#2563eb"/><text x="34" y="45" font-family="system-ui, sans-serif" font-size="11" fill="#374151">Agent</text>',
        '<rect x="86" y="36" width="10" height="10" fill="#059669"/><text x="100" y="45" font-family="system-ui, sans-serif" font-size="11" fill="#374151">Memory LLM</text>',
        '<rect x="186" y="36" width="10" height="10" fill="#d97706"/><text x="200" y="45" font-family="system-ui, sans-serif" font-size="11" fill="#374151">Embedding</text>',
    ]

    for idx, arm in enumerate(arms):
        y = top + idx * row_h + 10
        bar_h = 22
        parts.append(
            f'<text x="{left - 10}" y="{y + 15}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="500" fill="#111827">{escape(arm["adapter"])}</text>'
        )
        x_cursor = float(left)
        for seg_val, seg_color in (
            (float(arm["model_agent_usd"]), "#2563eb"),
            (float(arm["model_memory_usd"]), "#059669"),
            (float(arm["model_embedding_usd"]), "#d97706"),
        ):
            seg_w = plot_w * (seg_val / x_max) if seg_val > 0 else 0.0
            if seg_w > 0:
                parts.append(
                    f'<rect x="{x_cursor:.1f}" y="{y}" width="{max(seg_w, 1.0):.1f}" height="{bar_h}" fill="{seg_color}"/>'
                )
                x_cursor += seg_w
        parts.append(
            f'<text x="{x_cursor + 8:.1f}" y="{y + 15}" font-family="system-ui, sans-serif" font-size="11" fill="#374151">${arm["model_total_usd"]:.6f}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_comparison_report(
    bundle_dirs: Sequence[Path], output_dir: Path, *, verify: bool = True
) -> dict[str, Any]:
    """Write ``comparison.json``, ``comparison.md``, and SVG charts into ``output_dir``."""
    comparison = compare_bundles(bundle_dirs, verify=verify)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "comparison.md").write_text(render_markdown(comparison), encoding="utf-8")
    (out / "accuracy-vs-cost.svg").write_text(
        render_accuracy_vs_cost_svg(comparison), encoding="utf-8"
    )
    (out / "cost-breakdown.svg").write_text(
        render_cost_breakdown_svg(comparison), encoding="utf-8"
    )
    return comparison
