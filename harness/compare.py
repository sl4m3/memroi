"""Cross-arm bundle comparison, Markdown summary, and self-contained SVG plots.

Reads MemROI scientific station bundles (`manifest.json`, `metrics.json`,
`billing.json`), optionally verifies each bundle via `verify_bundle`, checks
experimental parity across arms, and renders leaderboard Markdown tables plus
five self-contained SVG charts. Standard library only.
"""

from __future__ import annotations

import json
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

    variance = metrics.get("variance") if isinstance(metrics.get("variance"), dict) else None
    repeats = max(1, int((variance or {}).get("repeats") or arm_meta.get("repeats") or 1))
    accuracy_pct = (
        float((variance.get("accuracy_pct") or {}).get("mean"))
        if variance and isinstance(variance.get("accuracy_pct"), dict)
        else (round(100.0 * probes_passed / probes_total, 2) if probes_total else 0.0)
    )
    field_accuracy_pct = (
        float((variance.get("field_accuracy_pct") or {}).get("mean"))
        if variance and isinstance(variance.get("field_accuracy_pct"), dict)
        else (round(100.0 * fields_correct / fields_total, 2) if fields_total else 0.0)
    )
    model_total_mean = (
        float((variance.get("model_total_usd") or {}).get("mean"))
        if variance and isinstance(variance.get("model_total_usd"), dict)
        else float(model_usd.get("total") or 0.0)
    )
    actual_mean = (
        float((variance.get("actual_provider_usd") or {}).get("mean"))
        if variance and isinstance(variance.get("actual_provider_usd"), dict)
        else (
            round(float(costs["actual_provider_usd"]) / repeats, 10)
            if costs.get("actual_provider_usd") is not None
            else None
        )
    )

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
        "repeats": repeats,
        "variance": variance,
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
        "accuracy_pct": accuracy_pct,
        "fields_correct": fields_correct,
        "fields_total": fields_total,
        "field_accuracy_pct": field_accuracy_pct,
        "cost_scope": costs.get("cost_scope"),
        "memory_cost_status": costs.get("memory_cost_status"),
        "model_agent_usd": float(model_usd.get("agent") or 0.0) / repeats,
        "model_memory_usd": float(model_usd.get("memory_llm") or 0.0) / repeats,
        "model_embedding_usd": float(model_usd.get("embedding") or 0.0) / repeats,
        "model_total_usd": model_total_mean,
        "reference_total_usd": float(ref_usd.get("total") or 0.0) / repeats,
        "actual_provider_usd": actual_mean,
        "billed_key_delta_usd": billing.get("billed_key_delta_usd"),
        "billing_status": billing.get("status"),
        "token_amplification_vs_raw_history": costs.get(
            "token_amplification_vs_raw_history"
        ),
        "tokens": tokens,
        "error_taxonomy": err_tax,
        "ingest_health": metrics.get("ingest_health") or {},
        "dropped_rounds_count": int(
            (metrics.get("ingest_health") or {}).get("dropped_rounds_count") or 0
        ),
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
        return "-"
    return f"${float(val):.6f}"


def render_markdown(comparison: dict[str, Any]) -> str:
    """Render a GFM scientific comparison report for multiple MemROI arms."""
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
            "| Adapter | Probes | Fields | Model Total USD | Actual USD | Billed Delta | Scope | Parity | Verified |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in arms:
        verified_str = (
            "PASS"
            if arm["verified"] is True
            else ("FAIL" if arm["verified"] is False else "skipped")
        )
        billed_str = (
            _fmt_usd(arm.get("billed_key_delta_usd"))
            if arm.get("billing_status") == "known"
            else str(arm.get("billing_status") or "-")
        )
        var = arm.get("variance") or {}
        repeats = int(arm.get("repeats") or 1)
        acc_std = float((var.get("accuracy_pct") or {}).get("std") or 0.0)
        cost_std = float((var.get("model_total_usd") or {}).get("std") or 0.0)
        probes_cell = (
            f"{arm['probes_passed']}/{arm['probes_total']} ({arm['accuracy_pct']:.1f}% ± {acc_std:.1f}%, n={repeats})"
            if repeats > 1
            else f"{arm['probes_passed']}/{arm['probes_total']} ({arm['accuracy_pct']:.1f}%)"
        )
        musd_cell = (
            f"{_fmt_usd(arm['model_total_usd'])} ± {_fmt_usd(cost_std)}"
            if repeats > 1
            else _fmt_usd(arm["model_total_usd"])
        )
        lines.append(
            "| {adapter} ({version}) | {probes_cell} | {fc}/{ft} | {musd} | {ausd} | {busd} | {scope} | {parity} | {ver} |".format(
                adapter=arm["adapter"],
                version=arm.get("adapter_version") or "?",
                probes_cell=probes_cell,
                fc=arm["fields_correct"],
                ft=arm["fields_total"],
                musd=musd_cell,
                ausd=_fmt_usd(arm["actual_provider_usd"]),
                busd=billed_str,
                scope=arm.get("cost_scope") or "-",
                parity=arm.get("parity_status") or "-",
                ver=verified_str,
            )
        )

    lines.extend(
        [
            "",
            "## Cost, Token, and Latency Breakdown",
            "",
            "| Adapter | Agent USD | Memory LLM USD | Embed USD | Agent Tokens | Memory LLM Tokens | Amp vs Raw | Ingest Total (ms) | Retrieve p50 (ms) | Answer p50 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in arms:
        tokens = arm.get("tokens") or {}
        agent_tok = int((tokens.get("agent") or {}).get("total_tokens") or 0)
        mem_tok = int((tokens.get("memory_llm") or {}).get("total_tokens") or 0)
        lat = arm.get("latency_ms") or {}
        amp = arm.get("token_amplification_vs_raw_history")
        amp_str = f"{float(amp):.2f}x" if amp is not None else "-"
        lines.append(
            "| {adapter} | {au} | {mu} | {eu} | {at:,} | {mt:,} | {amp} | {ing:.1f} | {ret:.1f} | {ans:.1f} |".format(
                adapter=arm["adapter"],
                au=_fmt_usd(arm["model_agent_usd"]),
                mu=_fmt_usd(arm["model_memory_usd"]),
                eu=_fmt_usd(arm["model_embedding_usd"]),
                at=agent_tok,
                mt=mem_tok,
                amp=amp_str,
                ing=float(lat.get("ingest_total") or 0.0),
                ret=float(lat.get("retrieve_p50") or 0.0),
                ans=float(lat.get("answer_p50") or 0.0),
            )
        )

    lines.extend(
        [
            "",
            "## Error Taxonomy",
            "",
            "| Adapter | Passed | Stale Forbidden | Incorrect Fields | Invalid Answers | Protocol Repairs | Dropped Rounds |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in arms:
        err = arm.get("error_taxonomy") or {}
        lines.append(
            "| {adapter} | {pp}/{pt} | {stale} | {inc} | {inv} | {rep} | {drop} |".format(
                adapter=arm["adapter"],
                pp=arm["probes_passed"],
                pt=arm["probes_total"],
                stale=int(err.get("stale_forbidden_fields") or 0),
                inc=int(err.get("incorrect_fields") or 0),
                inv=int(err.get("invalid_answers") or 0),
                rep=int(err.get("protocol_repairs") or 0),
                drop=int(arm.get("dropped_rounds_count") or 0),
            )
        )

    lines.extend(
        [
            "",
            "## Visual Charts",
            "",
            "- ![Accuracy vs Cost](accuracy-vs-cost.svg)",
            "- ![Cost Breakdown](cost-breakdown.svg)",
            "- ![Token Breakdown](token-breakdown.svg)",
            "- ![Latency Profile](latency-profile.svg)",
            "- ![Error Taxonomy](error-taxonomy.svg)",
        ]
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


def _svg_header(width: int, height: int, title: str, legend: Sequence[tuple[str, str]] = ()) -> list[str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        f'<text x="24" y="28" font-family="system-ui, sans-serif" font-size="16" font-weight="600" fill="#111827">{escape(title)}</text>',
    ]
    x_cursor = 24
    for label, color in legend:
        parts.append(f'<rect x="{x_cursor}" y="38" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{x_cursor + 14}" y="47" font-family="system-ui, sans-serif" font-size="11" fill="#374151">{escape(label)}</text>'
        )
        x_cursor += 24 + len(label) * 7
    return parts


def render_accuracy_vs_cost_svg(comparison: dict[str, Any]) -> str:
    """Render SVG scatter plot of Accuracy (%) vs Model Total USD with Pareto frontier."""
    arms = comparison.get("arms", [])
    width, height = 780, 440
    left, right, top, bottom = 72, 36, 56, 64
    plot_w = width - left - right
    plot_h = height - top - bottom

    max_cost = max(
        [
            float(arm["model_total_usd"])
            + float(((arm.get("variance") or {}).get("model_total_usd") or {}).get("std") or 0.0)
            for arm in arms
        ]
        + [0.001]
    )
    x_max = max_cost * 1.18 if max_cost > 0 else 0.01

    parts = _svg_header(
        width,
        height,
        "MemROI: Probe Accuracy (%) vs Total Cost (Pareto Frontier)",
    )

    for pct in (0, 25, 50, 75, 100):
        y = top + plot_h * (1.0 - pct / 100.0)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="11" fill="#6b7280">{pct}%</text>'
        )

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

    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#9ca3af" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" stroke="#9ca3af" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Model-Priced Total Cost (USD)</text>'
    )

    # Pareto frontier: sorted by increasing cost, keep strictly improving accuracy.
    by_cost = sorted(arms, key=lambda a: (float(a["model_total_usd"]), -float(a["accuracy_pct"])))
    pareto_pts: list[tuple[float, float]] = []
    best_acc = -1.0
    for arm in by_cost:
        acc = float(arm["accuracy_pct"])
        if acc > best_acc:
            best_acc = acc
            px = left + plot_w * (float(arm["model_total_usd"]) / x_max)
            py = top + plot_h * (1.0 - acc / 100.0)
            pareto_pts.append((px, py))
    if len(pareto_pts) >= 2:
        pts_attr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pareto_pts)
        parts.append(
            f'<polyline points="{pts_attr}" fill="none" stroke="#93c5fd" stroke-width="2" stroke-dasharray="5,4"/>'
        )

    placed: list[tuple[float, float]] = []
    for idx, arm in enumerate(arms):
        color = _PALETTE[idx % len(_PALETTE)]
        cx = left + plot_w * (float(arm["model_total_usd"]) / x_max)
        cy = top + plot_h * (1.0 - float(arm["accuracy_pct"]) / 100.0)

        label_y = cy - 10
        for px, py in placed:
            if abs(px - cx) < 105 and abs(py - label_y) < 18:
                label_y += 18
        if label_y > top + plot_h - 6:
            label_y = cy - 12
        if label_y < top + 14:
            label_y = cy + 16
        placed.append((cx, label_y))

        anchor = "end" if cx > left + plot_w * 0.72 else "start"
        dx = -10 if anchor == "end" else 10
        var = arm.get("variance") or {}
        cost_std = float((var.get("model_total_usd") or {}).get("std") or 0.0)
        acc_std = float((var.get("accuracy_pct") or {}).get("std") or 0.0)
        repeats = int(arm.get("repeats") or 1)
        if cost_std > 0:
            x_lo = left + plot_w * (max(0.0, float(arm["model_total_usd"]) - cost_std) / x_max)
            x_hi = left + plot_w * ((float(arm["model_total_usd"]) + cost_std) / x_max)
            parts.append(
                f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
            parts.append(
                f'<line x1="{x_lo:.1f}" y1="{cy - 4:.1f}" x2="{x_lo:.1f}" y2="{cy + 4:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
            parts.append(
                f'<line x1="{x_hi:.1f}" y1="{cy - 4:.1f}" x2="{x_hi:.1f}" y2="{cy + 4:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
        if acc_std > 0:
            y_hi = top + plot_h * (1.0 - min(100.0, float(arm["accuracy_pct"]) + acc_std) / 100.0)
            y_lo = top + plot_h * (1.0 - max(0.0, float(arm["accuracy_pct"]) - acc_std) / 100.0)
            parts.append(
                f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
            parts.append(
                f'<line x1="{cx - 4:.1f}" y1="{y_hi:.1f}" x2="{cx + 4:.1f}" y2="{y_hi:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
            parts.append(
                f'<line x1="{cx - 4:.1f}" y1="{y_lo:.1f}" x2="{cx + 4:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.5" opacity="0.75"/>'
            )
        label_str = (
            f"{arm['adapter']} ({arm['accuracy_pct']:.1f}% ± {acc_std:.1f}%, ${arm['model_total_usd']:.4f}, n={repeats})"
            if repeats > 1
            else f"{arm['adapter']} ({arm['probes_passed']}/{arm['probes_total']}, ${arm['model_total_usd']:.4f})"
        )
        label = escape(label_str)
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" font-family="system-ui, sans-serif" font-size="12" font-weight="500" fill="#111827">{label}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _render_stacked_bars_svg(
    *,
    title: str,
    legend: Sequence[tuple[str, str]],
    rows: Sequence[tuple[str, Sequence[tuple[float, str]], str]],
    max_total: float,
    width: int = 780,
    left: int = 150,
    right: int = 180,
) -> str:
    top, bottom, row_h = 62, 36, 44
    height = max(190, top + bottom + row_h * max(1, len(rows)))
    plot_w = width - left - right
    scale_max = max_total * 1.1 if max_total > 0 else 1.0

    parts = _svg_header(width, height, title, legend)
    for idx, (label, segments, annotation) in enumerate(rows):
        y = top + idx * row_h + 8
        bar_h = 22
        parts.append(
            f'<text x="{left - 10}" y="{y + 15}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="500" fill="#111827">{escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{plot_w}" height="{bar_h}" rx="3" fill="#f3f4f6"/>'
        )
        x_cursor = float(left)
        for seg_val, seg_color in segments:
            if seg_val <= 0:
                continue
            seg_w = plot_w * (seg_val / scale_max)
            parts.append(
                f'<rect x="{x_cursor:.1f}" y="{y}" width="{max(seg_w, 1.5):.1f}" height="{bar_h}" fill="{seg_color}"/>'
            )
            x_cursor += max(seg_w, 1.5)
        parts.append(
            f'<text x="{x_cursor + 8:.1f}" y="{y + 15}" font-family="system-ui, sans-serif" font-size="11" fill="#374151">{escape(annotation)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_cost_breakdown_svg(comparison: dict[str, Any]) -> str:
    """Render horizontal stacked SVG of Agent vs Memory LLM vs Embedding USD."""
    arms = comparison.get("arms", [])
    rows: list[tuple[str, list[tuple[float, str]], str]] = []
    max_total = max([float(arm["model_total_usd"]) for arm in arms] + [0.001])
    for arm in arms:
        actual = arm.get("actual_provider_usd")
        ann = f"${arm['model_total_usd']:.6f}"
        if actual is not None:
            ann += f" (actual ${float(actual):.4f})"
        rows.append(
            (
                arm["adapter"],
                [
                    (float(arm["model_agent_usd"]), "#2563eb"),
                    (float(arm["model_memory_usd"]), "#059669"),
                    (float(arm["model_embedding_usd"]), "#d97706"),
                ],
                ann,
            )
        )
    return _render_stacked_bars_svg(
        title="MemROI: Cost Attribution (Agent vs Memory LLM vs Embedding USD)",
        legend=[("Agent", "#2563eb"), ("Memory LLM", "#059669"), ("Embedding", "#d97706")],
        rows=rows,
        max_total=max_total,
    )


def render_token_breakdown_svg(comparison: dict[str, Any]) -> str:
    """Render horizontal stacked SVG of Agent vs Memory LLM vs Embedding tokens."""
    arms = comparison.get("arms", [])
    rows: list[tuple[str, list[tuple[float, str]], str]] = []
    totals: list[float] = []
    for arm in arms:
        tokens = arm.get("tokens") or {}
        ag = tokens.get("agent") or {}
        mem = tokens.get("memory_llm") or {}
        emb = tokens.get("embedding") or {}
        ag_in = float(ag.get("input_tokens") or 0)
        ag_out = float((ag.get("output_tokens") or 0) + (ag.get("reasoning_tokens") or 0))
        mem_tot = float(mem.get("total_tokens") or 0)
        emb_tot = float(emb.get("total_tokens") or 0)
        total = ag_in + ag_out + mem_tot + emb_tot
        totals.append(total)
        amp = arm.get("token_amplification_vs_raw_history")
        ann = f"{int(total):,} tok" + (f" ({float(amp):.2f}x raw)" if amp is not None else "")
        rows.append(
            (
                arm["adapter"],
                [
                    (ag_in, "#2563eb"),
                    (ag_out, "#60a5fa"),
                    (mem_tot, "#059669"),
                    (emb_tot, "#d97706"),
                ],
                ann,
            )
        )
    return _render_stacked_bars_svg(
        title="MemROI: Token Volume Breakdown (Agent vs Memory Pipeline)",
        legend=[
            ("Agent In", "#2563eb"),
            ("Agent Out+Reason", "#60a5fa"),
            ("Memory LLM", "#059669"),
            ("Embedding", "#d97706"),
        ],
        rows=rows,
        max_total=max(totals + [100.0]),
    )


def render_latency_profile_svg(comparison: dict[str, Any]) -> str:
    """Render horizontal latency comparison SVG (Ingest Total vs Answer p50 vs Retrieve p50)."""
    arms = comparison.get("arms", [])
    rows: list[tuple[str, list[tuple[float, str]], str]] = []
    totals: list[float] = []
    for arm in arms:
        lat = arm.get("latency_ms") or {}
        ingest_s = float(lat.get("ingest_total") or 0.0) / 1000.0
        retrieve_s = float(lat.get("retrieve_p50") or 0.0) / 1000.0
        answer_s = float(lat.get("answer_p50") or 0.0) / 1000.0
        totals.append(ingest_s + retrieve_s + answer_s)
        ann = f"ingest {ingest_s:.1f}s | ret {float(lat.get('retrieve_p50') or 0):.0f}ms"
        rows.append(
            (
                arm["adapter"],
                [
                    (ingest_s, "#7c3aed"),
                    (retrieve_s, "#0891b2"),
                    (answer_s, "#2563eb"),
                ],
                ann,
            )
        )
    return _render_stacked_bars_svg(
        title="MemROI: Latency Profile (Ingest Total + Retrieve p50 + Answer p50)",
        legend=[
            ("Ingest Total (s)", "#7c3aed"),
            ("Retrieve p50 (s)", "#0891b2"),
            ("Answer p50 (s)", "#2563eb"),
        ],
        rows=rows,
        max_total=max(totals + [1.0]),
    )


def render_error_taxonomy_svg(comparison: dict[str, Any]) -> str:
    """Render horizontal outcome & error-taxonomy breakdown per arm."""
    arms = comparison.get("arms", [])
    rows: list[tuple[str, list[tuple[float, str]], str]] = []
    totals: list[float] = []
    for arm in arms:
        err = arm.get("error_taxonomy") or {}
        passed = float(arm.get("probes_passed") or 0)
        stale = float(err.get("stale_forbidden_fields") or 0)
        incorrect = float(err.get("incorrect_fields") or 0)
        invalid = float(err.get("invalid_answers") or 0)
        repairs = int(err.get("protocol_repairs") or 0)
        total = max(1.0, passed + stale + incorrect + invalid)
        totals.append(total)
        ann = (
            f"{int(passed)}/{int(arm.get('probes_total') or 0)} pass"
            f" | {int(stale)} stale | {repairs} repairs"
        )
        rows.append(
            (
                arm["adapter"],
                [
                    (passed, "#059669"),
                    (stale, "#d97706"),
                    (incorrect, "#dc2626"),
                    (invalid, "#6b7280"),
                ],
                ann,
            )
        )
    return _render_stacked_bars_svg(
        title="MemROI: Accuracy & Error Taxonomy (Passed vs Stale / Incorrect / Invalid)",
        legend=[
            ("Passed", "#059669"),
            ("Stale Forbidden", "#d97706"),
            ("Incorrect", "#dc2626"),
            ("Invalid", "#6b7280"),
        ],
        rows=rows,
        max_total=max(totals + [1.0]),
    )


def write_comparison_report(
    bundle_dirs: Sequence[Path], output_dir: Path, *, verify: bool = True
) -> dict[str, Any]:
    """Write ``comparison.json``, ``comparison.md``, and 5 SVG charts into ``output_dir``."""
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
    (out / "token-breakdown.svg").write_text(
        render_token_breakdown_svg(comparison), encoding="utf-8"
    )
    (out / "latency-profile.svg").write_text(
        render_latency_profile_svg(comparison), encoding="utf-8"
    )
    (out / "error-taxonomy.svg").write_text(
        render_error_taxonomy_svg(comparison), encoding="utf-8"
    )
    return comparison
