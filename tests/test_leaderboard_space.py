"""Space gates: pinned Space data hashes, static text gates, independent index cross-check."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "spaces" / "leaderboard"
DATA = SPACE / "data"
ASSETS = SPACE / "assets"

EXPECTED_SHA256 = {
    "leaderboard.json": "873986606da5c97831a865a0306c398f9b7957e0e652a3aacddf3434611b2d9f",
    "leaderboard.csv": "7e6e1190e8c87196a52b27178a9afa6f748ae989abcaeab8cb5f08f11cf97423",
    "field-outcomes.json": "f07134a1a37c1566ea5d4c0ca4a9f2f1f403267d94a19f426ba10b30c57e07a8",
    "cost-simulated.json": "a5d27891e35a853d78372d0e6715e29be7164740b07606691e35fe098b499b3d",
}
F = 110


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _validate_files():
    lb = _load("leaderboard.json")
    fo = _load("field-outcomes.json")
    sim = _load("cost-simulated.json")
    return lb, fo, sim


# ---------------------------------------------------------------- static gates


def test_space_data_files_match_pinned_sha256():
    for name, expected in EXPECTED_SHA256.items():
        assert _sha256(DATA / name) == expected, name


def test_space_leaderboard_has_no_unused_provider_cost_fields():
    lb = _load("leaderboard.json")
    json_keys = (
        "cost_usd_mean",
        "cost_usd_min",
        "cost_usd_max",
        "cost_usd_per_repeat",
        "cost_agent_usd_mean",
        "cost_judge_usd_mean",
        "memory_cost_usd_mean",
        "memory_cost_usd_per_repeat",
        "cost_per_correct_field_usd",
    )
    assert len(lb["arms"]) == 17
    for arm in lb["arms"]:
        for key in json_keys:
            assert key not in arm, key
        assert "memory_cost_status" in arm
        assert isinstance(arm["memory_cost_status"], list)

    csv_keys = (
        "cost_usd_mean",
        "cost_usd_min",
        "cost_usd_max",
        "cost_agent_usd_mean",
        "cost_judge_usd_mean",
        "memory_cost_usd_mean",
        "cost_per_correct_field_usd",
    )
    with open(DATA / "leaderboard.csv", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames is not None
    for key in csv_keys:
        assert key not in reader.fieldnames, key
    assert "memory_cost_status" in reader.fieldnames
    assert len(rows) == 17
    assert [row["arm"] for row in rows] == [arm["arm"] for arm in lb["arms"]]


def test_git_diff_check_clean():
    if not shutil.which("git"):
        pytest.skip("git unavailable")
    result = subprocess.run(
        ["git", "diff", "--check"], cwd=str(ROOT), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _space_texts():
    paths = [
        SPACE / "index.html",
        SPACE / "details.html",
        SPACE / "README.md",
        ASSETS / "app.js",
        ASSETS / "details.js",
        ASSETS / "model.js",
        ASSETS / "style.css",
    ]
    return {
        p.relative_to(SPACE).as_posix(): p.read_text(encoding="utf-8") for p in paths
    }


def test_no_banned_review_wording_or_cyrillic_or_booked_numbers():
    texts = _space_texts()
    for name, text in texts.items():
        assert not re.search(
            r"manually|manual verification|manual-review|manual review|manual independent|вручную",
            text,
            re.I,
        ), name
        assert not re.search(r"[А-Яа-яЁё]", text), name
        assert not re.search(r"0\.1236|0\.001124", text), name
        assert not re.search(r'"booked"', text), name


def test_no_upper_bound_or_not_metered_lexicon_in_space_files():
    texts = _space_texts()
    banned = (
        "upper bound",
        "upper-bound",
        "upperbound",
        "build not metered",
        "not metered",
        "not free memory",
    )
    for name, text in texts.items():
        lowered = text.lower()
        for phrase in banned:
            assert phrase not in lowered, f"{name}: {phrase}"


def test_no_old_roi_lexicon_in_space_files_or_readme():
    texts = _space_texts()
    patterns = [
        r"\bROI\b",
        r"\bpayback\b",
        r"\bN\*",
        r"λ\*",
        r"\bCPCF\b",
        r"\bbooked\b",
        r"\bLayer 1\b",
        r"cost stack",
        r"cost per use",
        r"first run",
        r"reuse horizon",
        r"\btriangle\b",
        r"\bsensitivity\b",
        r"economic model",
        r"ROI lens",
        r"\bC_R\(k\)",
        r"\bV\(k\)",
        r"Δ\$",
        r"ROI@",
    ]
    for name, text in texts.items():
        # The legacy storage key is the single permitted historical roi token.
        cleaned = text.replace("memroi-roi-lambda", "")
        for pat in patterns:
            assert not re.search(pat, cleaned, re.I if pat == r"\bROI\b" else 0), (
                f"{name}: old lexicon {pat}"
            )


def test_required_space_texts_and_structure():
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    readme = (SPACE / "README.md").read_text(encoding="utf-8")
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    details_js = (ASSETS / "details.js").read_text(encoding="utf-8")
    model = (ASSETS / "model.js").read_text(encoding="utf-8")
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    combined = "\n".join([index_html, details_html, readme, app, details_js, model])
    required = [
        "cost-simulated.json",
        "MemROI Index",
        "Accuracy",
        "build cost",
        "agent cost",
        "local build",
        "local build (no API charge)",
        "meta/muse-ember-1.1",
        "semantic-judge-v2",
        "755 judged field rows",
        "509 judge upgrades",
        "246 judge refusals",
        "language model",
        "not a human judge audit",
        "tools/cost_snapshot.py",
        "summary v4",
        "derived snapshot",
        "simulated empty-cache prices",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "memroi/memroi-benchmark",
        "2026-12-24",
        "judged_fields_correct_mean",
        "5 repeats",
        # one index with three axes (spec §4, §5)
        "100 = ideal memory",
        "Where to improve — three axes",
        "Turn ×",
        "Agent × no_memory",
        "Build per turn ×",
        "Biggest lever",
        "if build cost were 0",
        "if accuracy were raw_history's",
        "if agent cost were no_memory's",
        "k = agent-model price / memory-model price",
        "R = 323",
        "C_no",
        "agent × = C_agent / C_no",
        "build per turn × = C_build / (R·k·C_no)",
        "turn × = max(agent × + build per turn ×, 1)",
        "MemROI Index = Q &gt; 0 ? 100·Q / √(turn ×)",
        "Q = (F − U − λ·W)/F",
        "geometric mean",
        "t = 1 − 1/λ",
        "λ = 1/(1−t)",
        "not a confidence interval",
        "5-repeat",
        "min–max",
        "whisker",
        "P + W + U = 110",
        "sorted by Q descending (best left)",
        "sorted by agent × ascending (best left)",
        "sorted by build per turn × ascending (best left)",
        "target 100% · raw_history",
        "target 1× · no_memory",
        "target 0 · local build",
        "Memory formation cost",
        "Agent work cost",
        "5-repeat accuracy",
        "$0 · local build (no API charge)",
        # two-page tokens
        "Method & calculations",
        "details.html",
        "index.html",
        "Leaderboard",
    ]
    for token in required:
        assert token.lower() in combined.lower(), token
    # Removed old-index wording, controls and symbols must stay gone (spec §0, §4, UI rules)
    for name, text in _space_texts().items():
        lowered = text.lower()
        for banned in (
            "(a + b + g) / 3",
            "equal weights",
            "a = 100 × p / 110",
            "lowerisbetterscore",
            "lowerisbetterrepeatscore",
            "iperrepeat",
            "verdict — is memory worth it?",
            "memory histogram",
            "column height = i",
            "linear rather than clamped",
            "per-repeat values can fall outside the range of the arm means",
            "mean(i_r) = i",
            "renderverdict",
            "verdict-summary",
            "verdict-table",
            "verdict-body",
            "repeating-linear-gradient",
            "radial-gradient",
            "index-seg-",
            "index-seg-b",
            "index-seg-g",
            "index-track",
            "swatch-b",
            "swatch-g",
            "--index-pat",
            "(stripes)",
            "(dots)",
            "a/3 + b/3 + g/3",
            "bar segments show",
            "index-whisker-inner",
            "i_final",
            "s_build",
            "s_agent",
            "m_build",
            "m_agent",
            "d_build",
            "d_agent",
            "×median",
            "× median",
            "% of raw",
            "median normalisation",
            "median-normalised",
            "memroi-index-w",
            "index-w-",
            "data-w-preset",
            "balanced 50/50",
            "expensive agent",
            "build-heavy",
            "build efficiency",
            "agent efficiency",
            "build index",
            "agent index",
            "controls-scenario",
            "index-ranges",
            "plane-summary",
            "plane-note",
            "index-axis-note",
            "sortplanerows",
        ):
            assert banned not in lowered, f"{name}: {banned}"
        assert not re.search(r"\bstripes\b|\bdots\b", lowered), name
        assert not re.search(r"\biPerRepeat\b|\biRange\b|\bI_final\b|\bS_build\b", text), name
        assert not re.search(r"\bstate\.w\b|\bclampW\b|\bstoredW\b|\bw\s*[:=]\s*0\.|\bw = 0", text), name
        assert ".defs" not in text, name
    assert 'id="verdict"' not in index_html and "#verdict" not in index_html
    assert "#verdict" not in details_html
    # Two pages: three sections on the main page, two on details, new numbering
    assert re.findall(r'<section id="([^"]+)"', index_html) == [
        "memroi-index",
        "axes",
        "accuracy-cost",
    ]
    assert re.findall(r'<section id="([^"]+)"', details_html) == [
        "method",
        "data",
    ]
    for heading in [
        '<span class="sec-no">01</span>MemROI Index',
        '<span class="sec-no">02</span>Where to improve — three axes',
        '<span class="sec-no">03</span>Accuracy &amp; cost',
    ]:
        assert heading in index_html, heading
    for heading in [
        '<span class="sec-no">04</span>Method',
        '<span class="sec-no">05</span>Data &amp; links',
    ]:
        assert heading in details_html, heading
    for gone_heading in [
        "Main ranking",
        "Two independent planes",
        "Build &amp; Agent efficiency",
        "controls-scenario",
        "index-ranges",
        "plane-summary",
        "plane-note",
        "index-axis-note",
    ]:
        assert gone_heading not in index_html, gone_heading
    assert "§03" not in details_html, "details section mentions must use §04/§05"
    # Old layers/ROI sections and controls are gone from both pages
    for doc_name, doc in (("index.html", index_html), ("details.html", details_html)):
        for ident in [
            "why",
            "robustness",
            "layers",
            "horizon-n",
            "agent-price",
            "agent-price-readout",
            "view-csv-btn",
            "method-example",
            "controls-summary-03",
            "count-all",
            "count-builtin",
            "count-external",
            "triangle-body",
            "triangle-table",
            "perf-body",
            "cost-body",
            "cost-stack",
            "roi-bars",
            "roi-curves",
            "lambda-body",
            "nstar-body",
            "spread-body",
            "booked-body",
            "index-w-controls",
            "index-w-readout",
        ]:
            assert f'id="{ident}"' not in doc, f"{doc_name}: {ident}"
        for attr in [
            "data-filter",
            "data-horizon-preset",
            "data-agent-preset",
            "data-sortbtn",
            "data-expand",
            "data-w-preset",
            'data-lambda-preset="1"',
        ]:
            assert attr not in doc, f"{doc_name}: {attr}"
    # Main page is a compact leaderboard: no Method/Data/spec/raw/assumptions/prose
    assert 'data-page="index"' in index_html
    assert 'data-page="details"' in details_html
    assert "details.html" in index_html
    assert "details.html#method" in index_html and "details.html#data" in index_html
    assert '<a href="details.html">Method &amp; data</a>' in index_html
    for forbidden in [
        'id="method"',
        'id="data"',
        'id="index-raw"',
        'id="index-raw-body"',
        'id="index-assumptions"',
        'id="axes-assumptions"',
        'id="index-caption"',
        'id="axes-caption"',
        'id="sp-arms"',
        'id="limitations-title"',
        '<aside class="spec"',
        'class="method-list"',
        'class="limitations"',
        'class="data-grid"',
        "Canonical files live",
        "Q = (F − U − λ·W)/F",
        "D_build = 1 + C_build/M_build",
        "Limitations",
    ]:
        assert forbidden not in index_html, forbidden
    # Visible §01/§02 markup and the first screen carry no dollars; §02 ends before §03
    index_section = index_html[
        index_html.index('<section id="memroi-index"') : index_html.index('<section id="axes"')
    ]
    axes_html = index_html[
        index_html.index('<section id="axes"') : index_html.index('<section id="accuracy-cost"')
    ]
    accuracy_html = index_html[
        index_html.index('<section id="accuracy-cost"') : index_html.index("</main>")
    ]
    controls_html = index_html[
        index_html.index('<div class="controls-wrap"') : index_html.index(
            '<section id="memroi-index"'
        )
    ]
    hero_html = index_html[
        index_html.index('<section class="hero"') : index_html.index(
            "</section>", index_html.index('<section class="hero"')
        )
    ]
    caption_html = index_html[
        index_html.index('id="controls-caption"') : index_html.index(
            "</p>", index_html.index('id="controls-caption"')
        )
    ]
    assert "$" not in index_section, "visible dollar in §01 markup"
    assert "$" not in axes_html, "visible dollar in §02 markup"
    assert "$" not in controls_html, "visible dollar in controls/caption"
    assert "$" not in hero_html, "visible dollar in hero"
    assert "$" not in caption_html, "visible dollar in controls caption"
    assert "details.html#method" in caption_html
    assert "λ/k update §01–§02" in caption_html
    assert "simulated empty-cache prices" in caption_html
    assert "judge excluded" in caption_html
    assert "Index controls — affect §01–§02" in controls_html
    caption_text = re.sub(r"<[^>]+>", "", caption_html)
    assert len(caption_text) <= 200, "controls caption must be one short line"
    # Hero: one-sentence subtitle, short snapshot facts, CTA
    subtitle = re.search(r'<p class="subtitle">(.*?)</p>', hero_html, re.S)
    assert subtitle, "hero subtitle missing"
    subtitle_text = re.sub(r"<[^>]+>", "", subtitle.group(1)).strip()
    assert subtitle_text.count(".") <= 1, "hero subtitle must be one sentence"
    assert len(subtitle_text) <= 160
    for token in (
        "One MemROI Index",
        "100 = ideal memory",
        "15 memory arms",
        "simulated empty-cache costs",
        "5 repeats",
        "judge excluded",
    ):
        assert token in subtitle_text, token
    for cta in (
        ">View ranking<",
        ">Accuracy &amp; cost<",
        ">Method &amp; data<",
        ">Download snapshot CSV<",
    ):
        assert cta in hero_html, cta
    assert "Compare the planes" not in index_html
    assert "View the ranking" not in index_html
    assert "Method &amp; calculations</a>" not in hero_html
    assert (
        "15 memory arms · 755 judged rows · 5 repeats · simulated empty-cache prices"
        in hero_html
    )
    assert (
        "simulated empty-cache prices" in index_html
        and "cold-start prefix-cache simulation" in index_html
        and "judge excluded" in index_html
    )
    assert "Q = (F − U − λ·W)/F" not in caption_html
    assert "D_build" not in caption_html
    # Short section intros and compact legend (no long prose)
    index_intro = re.search(r'id="index-intro">(.*?)</p>', index_html, re.S)
    axes_intro = re.search(r'id="axes-intro">(.*?)</p>', index_html, re.S)
    accuracy_intro = re.search(r'id="accuracy-cost-intro">(.*?)</p>', index_html, re.S)
    for match, name in (
        (index_intro, "index-intro"),
        (axes_intro, "axes-intro"),
        (accuracy_intro, "accuracy-cost-intro"),
    ):
        assert match, name
        text = re.sub(r"<[^>]+>", "", match.group(1))
        assert len(text) <= 240, name + " intro too long"
    assert "Sorted by MemROI Index descending" in index_intro.group(1)
    assert "100 = ideal memory" in index_intro.group(1)
    assert "not a confidence interval" in index_intro.group(1)
    assert "three axes" in axes_intro.group(1) and "best left" in axes_intro.group(1)
    assert "sorted by accuracy descending" in accuracy_intro.group(1)
    legend_start = index_html.index('id="index-legend"')
    legend_seg = index_html[legend_start : index_html.index("</div>", legend_start)]
    for token in (
        "index-swatch-arm",
        "index-swatch-whisker",
        "raw_history",
        "no_memory = 0",
        "MemROI Index (signed scale)",
    ):
        assert token in legend_seg, token
    assert "geometric aggregate" not in legend_seg
    legend_visible = re.sub(r"<[^>]+>", "", legend_seg[legend_seg.index(">") + 1 :])
    assert len(legend_visible.strip()) <= 160
    # §01 chart and §02 three axis charts: containers, sort keys, meta and titles
    for token in (
        'id="index-chart" class="index-chart" role="list"',
        'data-sort-key="index" data-sort-dir="desc"',
        'id="axis-accuracy-chart" class="plane-chart" role="list" data-sort-key="Q" data-sort-dir="desc"',
        'id="axis-agent-chart" class="plane-chart" role="list" data-sort-key="agentX" data-sort-dir="asc"',
        'id="axis-build-chart" class="plane-chart" role="list" data-sort-key="buildX" data-sort-dir="asc"',
        '<span class="caption" id="axis-accuracy-meta">sorted by Q descending (best left)</span>',
        '<span class="caption" id="axis-agent-meta">sorted by agent × ascending (best left)</span>',
        "at k = 10 · sorted by build per turn × ascending (best left)",
    ):
        assert token in index_html, token
    for title in ("Accuracy — Q %", "Agent cost — agent × no_memory", "Build cost — build per turn ×"):
        assert title in axes_html, title
    assert axes_html.count('class="panel plane-panel"') == 3
    assert "plane-grid" in axes_html
    # Main table columns in exact order, 12 columns, sort keys
    table_start = index_html.index('<table id="index-table"')
    table_head = index_html[table_start : index_html.index("</thead>", table_start)]
    columns = [
        "Rank",
        "Arm",
        "MemROI Index",
        "Q %",
        "Agent × no_memory",
        "Build per turn ×",
        "Turn ×",
        "Biggest lever",
        "Accuracy %",
        "Errors %",
        "Stale %",
        "Unknown %",
    ]
    positions = [table_head.index(col) for col in columns]
    assert positions == sorted(positions), "index table column order"
    assert table_head.count("data-index-sortbtn=") == 12
    for key in ("rank", "arm", "index", "Q", "agentX", "buildX", "turnX", "lever", "accuracy", "errors", "stale", "unknown"):
        assert f'data-index-sortbtn="{key}"' in table_head, key
    table_full = index_html[table_start : index_html.index("</table>", table_start)]
    assert table_full.count("<col ") == 12
    # Controls: λ presets 2/5/10/20 (no preset 1), custom input min=1; k input and presets
    for lam in ("2", "5", "10", "20"):
        assert f'data-lambda-preset="{lam}"' in index_html, lam
    assert 'data-lambda-preset="1"' not in index_html
    lambda_input = index_html[
        index_html.index('id="error-penalty-lambda"') : index_html.index(
            ">", index_html.index('id="error-penalty-lambda"')
        )
    ]
    assert 'min="1"' in lambda_input
    k_pos = index_html.index('id="index-k"')
    k_input = index_html[index_html.rindex("<input", 0, k_pos) : index_html.index(">", k_pos)]
    for attr in ('type="number"', 'min="0.1"', 'max="1000"', 'step="any"'):
        assert attr in k_input, attr
    for k in ("1", "10", "40"):
        assert f'data-k-preset="{k}"' in index_html, k
    assert ">1 · measured<" in index_html
    assert 'id="index-k-controls"' in index_html and 'id="index-k-readout"' in index_html
    assert 'Error penalty (<span class="sym">λ</span>)' in index_html
    assert 'Agent/memory price ratio (<span class="sym">k</span>)' in index_html
    assert "t = 1 − 1/λ" in index_html and "90%" in index_html
    assert "data-w-preset" not in index_html and "index-w" not in index_html
    # Controls state and localStorage contract (λ migration kept, k new, w gone)
    assert 'LAMBDA_STORAGE_KEY = "memroi-index-lambda"' in app
    assert 'LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda"' in app
    assert 'K_STORAGE_KEY = "memroi-index-k"' in app
    assert "localStorage.setItem(LAMBDA_STORAGE_KEY" in app
    assert "localStorage.getItem(LAMBDA_STORAGE_KEY)" in app
    assert "localStorage.getItem(LEGACY_LAMBDA_STORAGE_KEY)" in app
    assert "localStorage.setItem(K_STORAGE_KEY" in app
    assert "localStorage.getItem(K_STORAGE_KEY)" in app
    assert "memroi-index-w" not in app and "memroi-index-w" not in details_js
    assert "function clampHorizon" not in app
    assert "function clampLambda(raw)" in app
    assert "function clampK(raw)" in app
    for old in [
        "syncHorizonControls",
        "applyHorizon",
        "syncAgentControls",
        "applyAgentPrice",
        "downloadViewCsv",
        "csvView",
        "view-csv-btn",
        "horizon-n",
        "agent-price",
        "clampAgentPrice",
        "storedHorizon",
        "storedAgentPrice",
        "clampW",
        "storedW",
        "syncWControls",
        "applyW",
    ]:
        assert old not in app, old
    assert (
        "state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated, { lambda: state.lambdaErr, k: state.k });"
        in app
    )
    # Model exports and removal of the old index layer
    assert "function sortAxisRows(rows, axis, dir)" in model
    assert "AXIS_SORT_KEYS" in model and "function indexValue(q, m)" in model
    assert "MODEL.sortAxisRows(idx.ranked, pair[1].sort)" in app
    assert "MODEL.sortPlaneRows" not in app
    for old in [
        "LAYER1",
        "LAMBDA_AXIS",
        "baselineOf",
        "bookedBaselineOf",
        "ceilNStar",
        "perRepeatSpread",
        "perRepeatRoi",
        "deriveArm",
        "deriveArms",
        "bookedComparison",
        "lambdaSensitivity",
        "verdictKind",
        "verdictText",
        "csvCell",
        "csvView",
        "signSafeIndex",
        "combineIndex",
        "INDEX_W_PRESETS",
    ]:
        assert old not in model and old not in app, old
    # §01/§02/§03 rendering functions
    for fn in [
        "function indexColHtml(r, scale)",
        "function indexRowHtml(r)",
        "function indexRefRowHtml(r)",
        "function renderIndex()",
        "function renderIndexTable()",
        "function renderIndexReferences()",
        "function renderAxes(idx)",
        "function axisColHtml(r, axis, scale)",
        "function axisChartHtml(rows, axis)",
        "function indexTip(r, reference)",
        "function indexAria(r, reference)",
        "function leverTip(r)",
        "function axisTip(r, axis)",
        "function axisAria(r, axis)",
        "function accuracySortedRows(rows)",
        "function costSortedRows(rows, key)",
        "function accuracyRangeOf(r)",
        "function accuracyTip(r, range)",
        "function costTip(r, kind, range)",
        "function renderAccuracyCost(idx)",
        "function wireSyncHighlight()",
        "function updateIndexSortHeaders()",
        "function syncKControls(opts)",
        "function applyK(k, opts)",
        "function updateKReadout()",
        "function storedK()",
    ]:
        assert fn in app, fn
    assert "function renderIndexRaw" not in app
    assert "function renderPlanes" not in app and "function planeChartHtml" not in app
    render_dynamic = app[
        app.index("function renderDynamic()") : app.index("/* ---------- controls")
    ]
    assert render_dynamic.index("renderIndex();") < render_dynamic.index(
        "renderAxes(state.index);"
    )
    assert render_dynamic.index("renderAxes(state.index);") < render_dynamic.index(
        "renderAccuracyCost(state.index);"
    )
    # Saved λ/k are reflected in .js-index-* spans on init even if data fails to load
    assert "function syncIndexSpans(lam, k)" in app
    for token in [".js-index-lambda", ".js-index-k", ".js-index-t"]:
        assert token in app, token
    # Static default in details.html matches the page default scenario (k = 10)
    assert '<span class="js-index-k">10</span>' in details_html
    sync_init_pos = app.index("syncIndexSpans(state.lambdaErr, state.k);")
    assert sync_init_pos < app.index("Promise.allSettled([")
    refresh_seg = app[
        app.index("function refreshDerived()") : app.index("function updateStickyMetrics()")
    ]
    assert "syncIndexSpans(state.lambdaErr, state.k);" in refresh_seg
    assert "controls-scenario" not in app
    assert "index-ranges" not in refresh_seg
    assert "plane-summary" not in refresh_seg
    assert "plane-note" not in app and "index-axis-note" not in app
    # Cap, reference lines, whiskers and the target line reuse the existing renderer
    assert "index-cap-break" in app and "index-cap-break" in style
    assert "is-capped" in app and "is-capped" in style
    assert "index-zero-line" in app and "index-zero-line" in style
    assert "index-ref-line" in app and "index-ref-line" in style
    assert "index-whisker" in app and "index-whisker" in style
    assert "plane-bar" in app and "plane-bar" in style
    assert "plane-whisker" in app and "plane-whisker" in style
    assert "axis-target-line" in app and "axis-target-line" in style
    assert "index-whisker-inner" not in app
    assert "index-raw-body" in details_js
    assert "index-raw-body" not in app
    # Visible §01/§02 template functions do not emit dollar amounts (tips/aria only)
    visible_template_segs = [
        app[
            app.index("function indexColHtml(r, scale)") : app.index(
                "function indexChartHtml(idx)"
            )
        ],
        app[
            app.index("function indexChartHtml(idx)") : app.index(
                "function indexSubRange(range)"
            )
        ],
        app[
            app.index("function indexRowHtml(r)") : app.index(
                "function renderIndexTable()"
            )
        ],
        app[
            app.index("function indexRefRowHtml(r)") : app.index(
                "function renderIndexReferences()"
            )
        ],
        app[app.index("function renderIndex()") : app.index("/* §02 axes:")],
        app[app.index("function axisColHtml(r, axis, scale)") : app.index("function renderAxes(idx)")],
    ]
    for seg in visible_template_segs:
        assert "fmtMoney" not in seg
        assert "$" not in seg
    # Raw table lives on details.html / details.js and renders dollars there
    raw_seg = details_js[
        details_js.index("function renderIndexRaw(idx)") : details_js.index(
            "function ensureRawHiddenOnError()"
        )
    ]
    assert "fmtMoney" in raw_seg
    assert "Raw data (simulated costs, 5 repeats)" in details_html
    assert "Raw data (simulated costs, 5 repeats)" not in index_html
    # Tooltip facts for the index and the axes (shared renderers, no formulas or arrays)
    tip_seg = app[
        app.index("function indexRangeText(range)") : app.index("function indexColHtml(r, scale)")
    ]
    for token in [
        "reference anchor, not ranked",
        "MemROI Index ",
        " rank ",
        "5-repeat min–max ",
        "not a confidence interval",
        "Q ",
        "agent × ",
        "build per turn × ",
        "turn × ",
        "biggest lever: ",
        "if build cost were 0",
        "Cap −10",
        "whisker truncated",
        "(k = ",
    ]:
        assert token in tip_seg, token
    for banned in ["$", "Q_r", "M_build", "M_agent", "D_build", "D_agent", "buildMult", "agentMult", "I_final", "S_build", "C_build_r", "C_agent_r", "compactAccuracyFacts"]:
        assert banned not in tip_seg, banned
    axis_seg = app[app.index("const AXES = {") : app.index("function axisColHtml(r, axis, scale)")]
    for token in [
        "not a confidence interval",
        "MemROI rank ",
        "(§01, not this axis)",
        "targetLabel",
        "at k = ",
        "local build (no API charge)",
        "sortAxisRows",
        "Cap −10",
    ]:
        assert token in axis_seg or token in app, token
    assert "$" not in axis_seg
    for target in ("target: 100,", "target: 1,", "target: 0,"):
        assert target in app, target
    for label in ("target 100% · raw_history", "target 1× · no_memory", "target 0 · local build"):
        assert label in app, label
    assert "is off-scale" in app
    # Sorting, §02 lever sort key and synchronous hover/focus highlight
    assert 'indexSortKey: "index"' in app and "indexSortDir: -1" in app
    assert "aria-sort" in app
    assert "state.indexSortKey" in app and "state.indexSortDir" in app
    assert "lever: (r) => (r.lever ? r.lever.index : null)" in app
    assert "is-hot" in style and "is-hot" in app
    assert "#axes [data-arm]" in app and "#accuracy-cost [data-arm]" in app
    assert 'target.closest("#memroi-index, #axes, #accuracy-cost")' in app
    for evt in ("mouseover", "mouseout", "focusin", "focusout"):
        assert evt in app, evt
    # §02 axis wiring: independent sort via sortAxisRows, axis keys and targets
    for token in ['sort: "accuracy"', 'sort: "agent"', 'sort: "build"', 'key: "Q"', 'key: "agentX"', 'key: "buildX"']:
        assert token in app, token
    # Controls moved after Hero and before §01; §01, §02, §03, then footer
    hero_end = index_html.index("</section>", index_html.index('<section class="hero"'))
    controls_pos = index_html.index('id="controls-panel"')
    index_pos = index_html.index('id="memroi-index"')
    axes_pos = index_html.index('id="axes"')
    accuracy_pos = index_html.index('id="accuracy-cost"')
    footer_pos = index_html.index("<footer")
    assert (
        hero_end < controls_pos < index_pos < axes_pos < accuracy_pos < footer_pos
    ), "section order: hero, controls, §01, §02, §03, footer"
    # §01 rows inherit per-arm colours from ARM_META
    assert (
        'if (x.hue == null && x.lightL == null && typeof x.arm === "string") return meta(x.arm);'
        in app
    )
    # Error cleanup clears the new ids and never the removed ones
    empty_error = app[
        app.index("function ensureDynamicEmptyOnError()") : app.index(
            "Promise.allSettled(["
        )
    ]
    for ident in [
        "index-chart",
        "index-references",
        "index-table-body",
        "axis-accuracy-chart",
        "axis-agent-chart",
        "axis-build-chart",
        "accuracy-chart",
        "build-cost-body",
        "agent-cost-body",
    ]:
        assert f'"{ident}"' in empty_error, ident
    for gone in [
        "index-raw-body",
        "index-caption",
        "index-raw",
        "index-assumptions",
        "index-ranges",
        "plane-summary",
        "plane-build-chart",
        "plane-agent-chart",
    ]:
        assert f'"{gone}"' not in empty_error, gone
    assert "state.index = null" in empty_error
    for notice in [
        'id="load-error"',
        'id="field-outcomes-error"',
        'id="cost-simulated-error"',
    ]:
        assert notice in index_html, notice
    for notice in [
        'id="details-load-error"',
        'id="details-outcomes-error"',
        'id="details-cost-simulated-error"',
    ]:
        assert notice in details_html, notice
    assert "state.fieldOutcomes" not in app and "state.rows" not in app
    assert "baselineCheck" in app and "function baselineCheck(lb, outcomes, sim)" in app
    # Storage contract: a present but invalid λ key does not fall back to legacy
    stored_seg = app[
        app.index("function storedLambda()") : app.index("function clampK(raw)")
    ]
    assert "const rawCurrent = localStorage.getItem(LAMBDA_STORAGE_KEY)" in stored_seg
    assert stored_seg.index("const rawCurrent") < stored_seg.index(
        "if (rawCurrent !== null)"
    )
    assert stored_seg.index("if (rawCurrent !== null)") < stored_seg.index(
        "const rawLegacy"
    )
    assert 'localStorage.setItem(LAMBDA_STORAGE_KEY, "10")' in stored_seg
    assert "localStorage.setItem(LAMBDA_STORAGE_KEY, String(legacy))" in stored_seg
    assert "rawCurrent !== null" in stored_seg and "rawLegacy !== null" in stored_seg
    assert "function updateLambdaReadout()" in app and "function updateKReadout()" in app
    # CSS: required classes, scoping, k readout visibility, three-column §02 grid
    for token in [
        ".index-col",
        ".index-bar",
        ".index-whisker",
        ".index-table",
        ".index-chart-wrap",
        ".index-cap-break",
        ".index-ref-line",
        ".index-zero-line",
        ".index-raw-details",
        ".plane-grid",
        ".plane-panel",
        ".plane-col",
        ".plane-bar",
        ".plane-whisker",
        ".axis-target-line",
        ".accuracy-col",
        ".accuracy-seg",
        ".accuracy-seg-p",
        ".accuracy-seg-w",
        ".accuracy-seg-u",
        ".accuracy-chart-wrap",
        ".accuracy-swatch",
        ".cost-grid",
        ".cost-panel",
        ".cost-table",
        ".cost-table-scroll",
        ".cost-row",
        ".index-k-controls",
        ".is-hot",
        ".sym",
        "--plane-label-gutter",
        "repeat(2, minmax(0, 1fr))",
        "overflow-x: auto",
        ".controls-wrap",
        ".segmented",
        ".layer-fixed",
        ".shape-legend",
        ".table-scroll",
        ".sort-arrow",
        ".arm-id",
        ".arm-badge",
        ".tooltip",
        ".method-list",
        ".limitations",
        ".data-grid",
        ".site-footer",
    ]:
        assert token in style, token
    grid_rule = re.search(r"\.plane-grid \{([^}]*)\}", style)
    assert grid_rule, ".plane-grid rule missing"
    assert "grid-template-columns: minmax(0, 1fr)" in grid_rule.group(1), grid_rule.group(1)
    assert "repeat(" not in grid_rule.group(1), grid_rule.group(1)
    assert not re.search(r"@media[^{]*\{\s*\.plane-grid", style), "no media rule may split the axis panels"
    for old_sel in [
        ".reference-strip",
        ".econ-panels",
        ".rank-panels",
        ".arm-fill",
        ".svg-fill",
        ".svg-stroke",
        ".bars",
        ".bar-row",
        ".roi-chart",
        ".rank-table",
        ".board-panel",
        ".expand-btn",
        ".detail-card",
        ".repeat-card",
        ".econ-defs",
        ".sens-table",
        ".triangle-table",
        ".booked-table",
        ".layers",
        ".controls-download",
        ".legend-swatch",
        ".plane-col-label .index-rank",
        ".index-w-controls",
        "#index-w-readout",
    ]:
        assert old_sel not in style, old_sel
    assert ".verdict-table" not in style and ".defs" not in style
    assert ".index-controls > .caption { display: none; }" in style
    assert re.search(
        r"\.index-controls\s*>\s*#lambda-readout[^{]*\{[^}]*display:\s*inline", style
    ), "lambda-readout must be visible"
    assert re.search(
        r"\.index-controls\s*>\s*#index-k-readout[^{]*\{[^}]*display:\s*inline", style
    ), "index-k-readout must be visible"
    assert 'class="index-controls"' in index_html
    assert 'class="index-input"' in index_html
    assert 'class="index-label"' not in index_html or "index-label" in style
    for old_cls in (
        ".horizon-controls",
        ".horizon-input",
        ".horizon-label",
        "horizon-controls",
        "horizon-input",
        "horizon-label",
    ):
        assert old_cls not in index_html, old_cls
        assert old_cls not in details_html, old_cls
        assert old_cls not in style, old_cls
        assert old_cls not in app, old_cls
    assert ".panels" not in style
    assert "HF_DATASET" not in app and "const GH =" not in app
    assert "function setArmVars" not in app
    # Script order on both pages and required source/provenance text
    assert index_html.index('src="assets/model.js"') < index_html.index(
        'src="assets/app.js"'
    )
    assert "assets/details.js" not in index_html
    assert details_html.index('src="assets/model.js"') < details_html.index(
        'src="assets/details.js"'
    )
    assert "assets/app.js" not in details_html
    assert 'href="assets/style.css"' in index_html
    assert 'href="assets/style.css"' in details_html
    assert "source_runs" in combined and "repeat_ids" in combined
    assert "cold-start prefix-cache simulation" in index_html
    assert "λ = 1/(1−t)" in details_html
    assert "editorial" in details_html.lower()
    assert "visual" in details_html.lower() and "cap" in details_html.lower()
    # Method/README: links kept, old economic sources removed
    for link in [
        "docs/EVALUATION_INTEGRITY.md",
        "GOVERNANCE.md",
        "tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "memroi-benchmark",
    ]:
        assert link in details_html, link
    for gone in [
        "Zellinger",
        "DolphinBench",
        "2507.03834",
        "2609.24971",
        "Incremental_cost-effectiveness_ratio",
        "Cost-effectiveness_analysis",
        "Economic model sources",
    ]:
        assert gone not in index_html, gone
        assert gone not in details_html, gone
        assert gone not in readme, gone
    # README structure: two pages, λ/k controls, storage keys, no old index wording
    for heading in [
        "01 MemROI Index",
        "02 Where to improve — three axes",
        "03 Accuracy & cost",
        "04 Method",
        "05 Data & links",
        "Page structure",
        "Local preview and checks",
    ]:
        assert heading in readme, heading
    for gone_heading in (
        "01 Main ranking — MemROI Index",
        "02 Two independent planes — Build and Agent efficiency",
        "03 Method",
        "04 Data & links",
    ):
        assert gone_heading not in readme, gone_heading
    readme_flat = re.sub(r"\s+", " ", readme)
    for token in [
        "sorted by the MemROI Index descending (best left)",
        "tie-break",
        "memroi-index-lambda",
        "memroi-index-k",
        "legacy key `memroi-roi-lambda`",
        "cold-start prefix-cache simulation",
        "judge excluded",
        "not a human judge audit",
        "755 judged field rows",
        "memroi/memroi-benchmark",
        "Apache-2.0",
        "CC BY 4.0",
        "Method & calculations",
        "details.html",
        "index.html",
        "Memory formation cost",
        "Agent work cost",
        "P + W + U = 110",
        "sorted by accuracy descending",
        "5-repeat accuracy",
        "sqlite_fts5",
        "$0 · local build (no API charge)",
        "Build per turn ×",
        "Agent × no_memory",
        "dollar values do not depend on λ or k",
        "Visible text on the hero, controls, §01 and §02 contains no `$`",
        "Limitations are listed in §04",
        "(index methodology, 2026-12-18)",
        "reissued 2026-12-17",
    ]:
        assert token in readme_flat, token
    assert "Limitations are listed in §03" not in readme_flat
    assert "03 Why" not in readme and "04 Robustness" not in readme
    assert "Booked vs simulated" not in readme
    assert "θ" not in readme
    assert "memroi-index-w" not in readme and "w=0.5" not in readme
    snapshot_text = (DATA / "cost-simulated.json").read_text(encoding="utf-8").lower()
    assert "transcribed" not in snapshot_text
    for key in (
        "generated_by",
        "cost_model",
        "derived_from",
        "dataset_revision",
        "schema_version",
    ):
        assert key in snapshot_text, key


def test_tip_aria_parity_and_compact_lengths():
    node = shutil.which("node")
    assert node, "node is required for tip/aria parity checks"
    script = r"""
const fs = require("node:fs");
const app = fs.readFileSync(process.argv[1], "utf8");
const fmtSeg = app.slice(app.indexOf("/* ---------- formatting ---------- */"), app.indexOf("/* ---------- tooltip"));
const armSeg = app.slice(app.indexOf("const ARM_META = {"), app.indexOf("const state = {"));
const scaleSeg = app.slice(app.indexOf("function niceIndexTop(v)"), app.indexOf("function indexRangeText(range)"));
const indexSeg = app.slice(app.indexOf("function indexRangeText(range)"), app.indexOf("function indexColHtml(r, scale)"));
const axisSeg = app.slice(app.indexOf("const AXES = {"), app.indexOf("/* ---------- §03 Accuracy & cost"));
const api = new Function(
  armSeg + "\n" + fmtSeg + "\n" + scaleSeg + "\n" + indexSeg + "\n" + axisSeg +
    "\n;return { indexTip, indexAria, leverTip, axisTip, axisAria, AXES, axisChartHtml };"
)();
const { indexTip, indexAria, leverTip, axisTip, axisAria, AXES, axisChartHtml } = api;
function fail(msg) { throw new Error(msg); }
function check(cond, msg) { if (!cond) fail(msg); }
const base = {
  arm: "supermemory", role: "memory", rank: 13, k: 1, lambda: 10,
  index: -661.143719, indexRange: { min: -770.7158, max: -526.0515 },
  Q: -1.849091, QRange: { min: -2.2, max: -1.2 },
  agentX: 5.527502, agentXRange: { min: 5.4, max: 5.7 },
  buildX: 7.256748, buildXRange: { min: 7.1, max: 7.4 },
  turnX: 12.784249, accuracy: 0.6, errors: 0.2, unknown: 0.2, P: 66, F: 110,
  localBuild: false, lever: { axis: "accuracy", index: 27.968 },
};
const local = { ...base, arm: "sqlite_fts5", localBuild: true, index: 10, indexRange: { min: 8, max: 12 },
  Q: 0.5, QRange: { min: 0.4, max: 0.6 }, agentX: 2, agentXRange: { min: 1.9, max: 2.1 },
  buildX: 0, buildXRange: { min: 0, max: 0 }, turnX: 2, lever: { axis: "build", index: 12 } };
const raw = { ...base, arm: "raw_history", role: "baseline", rank: null, index: 20.512745,
  indexRange: { min: 20.5048, max: 20.5256 }, Q: 1, QRange: { min: 1, max: 1 }, agentX: 23.765799,
  agentXRange: { min: 23.7, max: 23.8 }, buildX: 0, buildXRange: { min: 0, max: 0 }, turnX: 23.765799,
  accuracy: 1, errors: 0, unknown: 0, P: 110, lever: null };
function lineCheck(label, tip, aria, tokens) {
  check(!aria.includes("\n"), label + ": aria must be one line");
  check(aria.length <= 520, label + ": aria too long (" + aria.length + ")");
  check(tip.split("\n").length <= 6, label + ": tip has too many lines");
  check(aria === tip.split("\n").join(" · "), label + ": aria must be the tip facts in one line");
  for (const token of tokens) {
    check(tip.includes(token), label + ": tip missing " + token);
    check(aria.includes(token), label + ": aria missing " + token);
  }
}
const indexCommon = ["not a confidence interval", "5-repeat min–max", "MemROI Index", "Q ", "agent × ", "build per turn × ", "turn × "];
lineCheck("index capped", indexTip(base, false), indexAria(base, false), indexCommon.concat(["rank 13", "biggest lever: if accuracy were raw_history's", "Cap −10", "whisker truncated"]));
lineCheck("index local", indexTip(local, false), indexAria(local, false), indexCommon.concat(["rank 13", "if build cost were 0", "(k = 1)"]));
lineCheck("reference", indexTip(raw, true), indexAria(raw, true), ["reference anchor, not ranked", "MemROI Index", "not a confidence interval", "Q ", "agent × ", "turn × "]);
for (const [name, r] of [["capped", base], ["local", local]]) {
  for (const axisName of ["accuracy", "agent", "build"]) {
    const axis = AXES[axisName];
    const tokens = ["5-repeat min–max", "not a confidence interval", "MemROI rank ", "(§01, not this axis)"];
    if (axisName === "build") tokens.push("at k = 1");
    lineCheck(name + " " + axisName, axisTip(r, axis), axisAria(r, axis), tokens);
  }
}
check(axisTip(base, AXES.accuracy).includes("Cap −10%"), "accuracy cap note missing");
check(!axisTip(local, AXES.accuracy).includes("Cap"), "no cap note above the floor");
check(axisTip(local, AXES.build).includes("local build (no API charge)"), "local build fact missing on build axis");
check(leverTip(base).split("\n")[0] === "if accuracy were raw_history's: 27.97", "lever tip text: " + leverTip(base));
check(leverTip(local).split("\n")[0] === "if build cost were 0: 12.00", "lever tip text: " + leverTip(local));
const accRow = (arm, rank, q, qmin, qmax) => ({
  arm: arm, rank: rank, role: "memory", k: 1, localBuild: false, lever: null,
  Q: q, QRange: { min: qmin, max: qmax }, agentX: 2, agentXRange: { min: 2, max: 2 },
  buildX: 0, buildXRange: { min: 0, max: 0 }, turnX: 2, index: 0, indexRange: { min: 0, max: 0 },
  accuracy: 0.5, errors: 0, unknown: 0, P: 55, W: 0, U: 0, F: 110,
});
const accHtml = axisChartHtml([
  accRow("claude_mem", 1, 0.6, 0.58, 0.62),
  accRow("cognee", 12, -0.238, -0.27, -0.2),
  accRow("supermemory", 13, -1.849091, -2.2, -1.2),
], AXES.accuracy);
check(AXES.accuracy.target === 100, "accuracy axis target must be 100 in percent, not scaled twice");
check(accHtml.includes('<div class="axis-target-line" style="bottom:100.000%">'), "accuracy target line must sit at 100");
check(accHtml.includes("<span>target 100% · raw_history</span>"), "accuracy target label missing");
check(accHtml.includes('<span class="plane-y-label" style="bottom:100.000%">100</span>'), "accuracy scale must top out at 100");
check(!accHtml.includes("10000"), "accuracy scale must not reach 10000");
check((accHtml.match(/is-capped/g) || []).length === 4 && accHtml.includes("plane-cap-break"), "negative Q % must be capped at -10 with break markers");
check(accHtml.includes('<span class="plane-col-val is-capped">−23.8</span>') && accHtml.includes('<span class="plane-col-val is-capped">−184.9</span>'), "exact negative Q % values missing from labels");
check(accHtml.includes('<div class="plane-zero-line is-low"'), "zero label must sit above its line in the lower half");
"""
    result = subprocess.run(
        [node, "-e", script, str(ASSETS / "app.js")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_details_page_content_and_spec():
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    for anchor in [
        'id="method"',
        'id="data"',
        'id="method-title"',
        'id="data-title"',
        'id="limitations-title"',
        'id="index-assumptions"',
        'id="axes-assumptions"',
        'id="index-caption"',
        'id="axes-caption"',
        'id="controls-caption-details"',
        'id="index-raw"',
        'id="index-raw-body"',
        'id="sp-arms"',
        'id="sp-repeats"',
        'id="sp-fields"',
        'id="sp-protocol"',
        'id="sp-rubric"',
        'id="sp-corpus"',
        'id="sp-benchmark"',
        'id="sp-generated"',
        'id="sp-revision"',
        'id="sp-dataset"',
        'id="sp-price-source"',
        'id="details-load-error"',
        'id="details-outcomes-error"',
        'id="details-cost-simulated-error"',
        'id="details-snapshot-line"',
        'id="theme-toggle"',
        'id="theme-toggle-label"',
        'id="masthead-meta"',
    ]:
        assert anchor in details_html, anchor
    for forbidden in [
        'id="index-chart"',
        'id="axis-accuracy-chart"',
        'id="axis-agent-chart"',
        'id="axis-build-chart"',
        'id="accuracy-chart"',
        'id="build-cost-body"',
        'id="agent-cost-body"',
        'id="error-penalty-lambda"',
        'id="index-k"',
        "data-lambda-preset",
        "data-k-preset",
        "data-w-preset",
        'id="controls-panel"',
        'id="index-table-body"',
        'id="tooltip"',
        'id="colorbar"',
    ]:
        assert forbidden not in details_html, forbidden
    for token in [
        "Raw data (simulated costs, 5 repeats)",
        "summary v4",
        "755 judged field rows",
        "509 judge upgrades",
        "246 judge refusals",
        "semantic-judge-v2",
        "meta/muse-ember-1.1",
        "2026-12-24",
        "not a human judge audit",
        "memroi/memroi-benchmark",
        "sqlite_fts5",
        "local build (no API charge)",
        "$0",
        "docs/EVALUATION_INTEGRITY.md",
        "GOVERNANCE.md",
        "tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "Q = (F − U − λ·W)/F",
        "agent × = C_agent / C_no",
        "build per turn × = C_build / (R·k·C_no)",
        "turn × = max(agent × + build per turn ×, 1)",
        "MemROI Index = Q &gt; 0 ? 100·Q / √(turn ×)",
        "100 = ideal memory",
        "t = 1 − 1/λ",
        "R = 323 / 24",
        "k = agent-model price / memory-model price",
        "Limitations",
        "cold-start prefix-cache simulation",
        "simulated empty-cache prices",
        "judge excluded",
        "5 repeats",
        "not a confidence interval",
    ]:
        assert token in details_html, token
    assert "many times the bare agent" in details_html
    assert "about 24×" not in details_html
    assert "R is a protocol constant of this snapshot" not in details_html
    assert "323 source rounds is a constant of the corpus" in details_html
    assert "<code>probes_total</code> is read from <code>leaderboard.json</code>" in details_html
    # Raw block is a closed <details> with the summary and body placeholder
    raw_start = details_html.index('<details id="index-raw"')
    raw_tag = details_html[raw_start : details_html.index(">", raw_start) + 1]
    assert raw_tag.startswith("<details")
    assert " open" not in raw_tag
    assert " hidden" in raw_tag, "raw block must be hidden until JS succeeds"
    assert "<summary>Raw data (simulated costs, 5 repeats)</summary>" in details_html
    assert '<div id="index-raw-body" class="index-raw-body"></div>' in details_html
    # Specification sheet is a static fallback with all sp-* fields
    assert '<aside class="spec" aria-label="Snapshot specification">' in details_html
    assert '<span id="sp-price-source">' not in details_html, (
        "sp-price-source must stay static dd"
    )
    assert 'id="sp-price-source"' in details_html
    assert "1.2.0 (index methodology, 2026-12-18) · data snapshot of benchmark 1.0.1 (2026-12-17)" in details_html
    assert "Benchmark 1.2.0 · V9-Season1" in details_html
    # Data grid has exactly 14 cards and all previous targets
    data_start = details_html.index('<div class="data-grid">')
    data_grid = details_html[data_start : details_html.index("</div>", data_start)]
    assert data_grid.count('class="data-card"') == 14
    for href in [
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1/runs",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1/traces",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/tree/v9-season1/analysis",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/blob/v9-season1/leaderboard/leaderboard.json",
        "https://huggingface.co/datasets/memroi/memroi-benchmark/blob/v9-season1/leaderboard/leaderboard.csv",
        'href="data/leaderboard.json"',
        'href="data/leaderboard.csv"',
        'href="data/field-outcomes.json"',
        'href="data/cost-simulated.json"',
        "https://github.com/sl4m3/memroi/blob/main/tools/cost_snapshot.py",
        "https://github.com/sl4m3/memroi",
        "https://github.com/sl4m3/memroi/blob/main/docs/README.md",
        "https://github.com/sl4m3/memroi/blob/main/CITATION.cff",
    ]:
        assert href in data_grid, href
    # Details navigation order/labels and cross-page links
    nav_match = re.search(
        r'<nav class="masthead-nav"[^>]*>(.*?)</nav>', details_html, re.S
    )
    assert nav_match, "details masthead nav missing"
    nav = nav_match.group(1)
    nav_order = [
        'href="index.html"',
        'href="index.html#memroi-index"',
        'href="index.html#axes"',
        'href="#method"',
        'href="#data"',
    ]
    positions = [nav.index(item) for item in nav_order]
    assert positions == sorted(positions), "details nav order"
    for label in [">Leaderboard<", ">Index<", ">Axes<", ">Method<", ">Data<"]:
        assert label in nav, label
    assert 'href="#memroi-index"' not in details_html
    assert 'href="#axes"' not in details_html
    assert 'href="index.html#top"' in details_html
    assert 'href="index.html"' in details_html
    assert "Back to leaderboard" in details_html
    assert "MemROI Leaderboard · Details" in details_html
    # Main page has no details-only ids or links
    assert 'id="index-raw"' not in index_html
    assert 'id="index-raw-body"' not in index_html


def test_inline_theme_scripts_identical():
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")

    def extract(html):
        match = re.search(
            r"<script>\s*(\(function \(\) \{.*?memroi-theme.*?\}\)\(\);)\s*</script>",
            html,
            re.S,
        )
        assert match, "inline theme script missing"
        return re.sub(r"\s+", " ", match.group(1)).strip()

    a = extract(index_html)
    b = extract(details_html)
    assert a == b, "inline theme scripts must be identical"
    for token in [
        'localStorage.getItem("memroi-theme")',
        '"data-theme"',
        "prefers-color-scheme",
        "document.documentElement.setAttribute",
    ]:
        assert token in a, token


def test_app_js_contracts_and_legacy_redirect():
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    # Early legacy redirect for the moved #method/#data anchors
    legacy_at = app.index('location.hash === "#method" || location.hash === "#data"')
    assert legacy_at < app.index("const state = {")
    assert 'location.replace("details.html" + location.hash)' in app
    assert '"use strict"' in app
    assert 'const BENCHMARK_VERSION = "1.2.0";' in app
    rest = app[app.index("/* MemROI Leaderboard") :]
    assert 'href="#method"' not in rest and 'href="#data"' not in rest
    for token in [
        "sp-",
        "index-raw",
        "index-caption",
        "axes-caption",
        "index-assumptions",
        "axes-assumptions",
        "renderIndexRaw",
    ]:
        assert token not in app, token
    # realignHashTarget whitelist is main-only
    realign = app[
        app.index("function realignHashTarget()") : app.index(
            "function clampLambda(raw)"
        )
    ]
    assert '["memroi-index", "axes", "accuracy-cost"]' in realign
    assert "method" not in realign and "data" not in realign
    assert 'if (location.hash === "#method" || location.hash === "#data")' in app
    # ensureDynamicEmptyOnError: the dynamic containers of §01 to §03
    empty_error = app[
        app.index("function ensureDynamicEmptyOnError()") : app.index(
            "Promise.allSettled(["
        )
    ]
    for ident in [
        "index-chart",
        "index-references",
        "index-table-body",
        "axis-accuracy-chart",
        "axis-agent-chart",
        "axis-build-chart",
        "accuracy-chart",
        "build-cost-body",
        "agent-cost-body",
    ]:
        assert f'"{ident}"' in empty_error, ident
    for gone in ["index-raw-body", "index-caption", "index-raw", "plane-summary"]:
        assert f'"{gone}"' not in empty_error, gone
    assert "state.index = null" in empty_error
    # renderHero uses guards and short snapshot facts; footer carries provenance/disclaimers
    hero = app[
        app.index("function renderHero(d)") : app.index(
            "/* ---------- §01 MemROI Index"
        )
    ]
    assert "sp-" not in hero
    assert 'getElementById("hero-badge")' in hero and "if (badge)" in hero
    assert 'getElementById("masthead-meta")' in hero and "if (mast)" in hero
    assert 'getElementById("hero-snapshot-line")' in hero and "if (snap)" in hero
    assert 'getElementById("footer-meta")' in hero and "if (footer)" in hero
    assert "benchmarkLabel(d)" in hero and "BENCHMARK_VERSION" in app
    assert "historical JSON field" not in app
    assert "$" not in hero
    assert "memory arms" in hero and "judged rows" in hero and "repeats" in hero
    assert "simulated empty-cache prices" in hero
    assert "cold-start prefix-cache simulation" in hero
    assert "judge excluded" in hero
    assert "Snapshot generated" not in hero
    # renderIndex and renderAxes are compact: no removed nodes, no dollar amounts
    render_index = app[
        app.index("function renderIndex()") : app.index("/* §02 axes:")
    ]
    assert "index-raw" not in render_index and "index-caption" not in render_index
    assert "fmtMoney" not in render_index and "$" not in render_index
    assert "controls-scenario" not in app
    render_axes_seg = app[
        app.index("function renderAxes(idx)") : app.index(
            "/* ---------- §03 Accuracy & cost"
        )
    ]
    assert "fmtMoney" not in render_axes_seg and "$" not in render_axes_seg
    assert "plane-summary" not in render_axes_seg
    assert "index-ranges" not in render_axes_seg
    assert "axis-agent-meta" in render_axes_seg and "is off-scale" in render_axes_seg
    # §03 Accuracy & cost: render, sorting, ranges from outcomes, costs, guards
    accuracy_cost_seg = app[
        app.index("/* ---------- §03 Accuracy & cost") : app.index(
            "/* ---------- synchronous hover/focus highlight"
        )
    ]
    for token in [
        "function accuracySortedRows(rows)",
        "function costSortedRows(rows, key)",
        "function accuracyRangeOf(r)",
        "function accuracyTip(r, range)",
        "function accuracyAria(r, range)",
        "function costMultOf(r, kind)",
        "function costTip(r, kind, range)",
        "function renderAccuracyCost(idx)",
        'r.role === "memory"',
        "a.accuracy",
        "a.errors",
        "a.unknown",
        "a[key]",
        "C_build",
        "C_agent",
        "buildRepeat",
        "agentRepeat",
        "buildX",
        "agentX",
        "localBuild",
        "correct_per_repeat",
        "accuracy-seg-p",
        "accuracy-seg-w",
        "accuracy-seg-u",
        "data-arm",
        "data-tip",
        "aria-label",
        "Memory formation cost",
        "Agent work cost",
        "local build (no API charge)",
        "fmtMoney",
        "$0 · local build (no API charge)",
        "5-repeat accuracy min–max",
        "not a confidence interval",
        "mean of 5 repeats",
        "accuracy-chart",
        "build-cost-body",
        "agent-cost-body",
        "if (!idx)",
        "if (!memoryRows.length)",
        "if (chartEl)",
        "if (buildBody)",
        "if (agentBody)",
    ]:
        assert token in accuracy_cost_seg, token
    for banned in (
        "idx.lambda",
        "idx.w",
        "state.w",
        "state.lambdaErr",
        "state.k",
        "I_final",
        "Q = ",
        "D_build",
        "M_build",
        "C_build_r",
        "C_agent_r",
        "buildMult",
        "agentMult",
        "agentRatioRaw",
        "idx.medians",
        " of raw",
        "× median",
    ):
        assert banned not in accuracy_cost_seg, (
            "§03 must not depend on λ/k or the removed formulas: " + banned
        )
    assert 'costSortedRows(memoryRows, "C_build")' in accuracy_cost_seg
    assert 'costSortedRows(memoryRows, "C_agent")' in accuracy_cost_seg
    assert "accuracySortedRows(memoryRows)" in accuracy_cost_seg
    assert "accuracyRangeOf(r)" in accuracy_cost_seg
    assert "renderAccuracyCost(state.index);" in app
    # Theme button guarded
    sync_theme = app[
        app.index("function syncThemeBtn()") : app.index("function initControls()")
    ]
    assert 'getElementById("theme-toggle")' in sync_theme
    assert 'getElementById("theme-toggle-label")' in sync_theme
    assert "if (label)" in sync_theme and "if (btn)" in sync_theme


def test_details_js_contracts():
    details_js = (ASSETS / "details.js").read_text(encoding="utf-8")
    assert '"use strict"' in details_js
    assert 'const BENCHMARK_VERSION = "1.2.0";' in details_js
    assert 'LAMBDA_STORAGE_KEY = "memroi-index-lambda"' in details_js
    assert 'LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda"' in details_js
    assert 'K_STORAGE_KEY = "memroi-index-k"' in details_js
    assert "memroi-index-w" not in details_js
    assert "memroi-theme" in details_js
    assert "function clampLambda(raw)" in details_js
    assert "function clampK(raw)" in details_js
    stored_seg = details_js[
        details_js.index("function storedLambda()") : details_js.index(
            "function clampK(raw)"
        )
    ]
    assert "const rawCurrent = localStorage.getItem(LAMBDA_STORAGE_KEY)" in stored_seg
    assert stored_seg.index("const rawCurrent") < stored_seg.index(
        "if (rawCurrent !== null)"
    )
    assert stored_seg.index("if (rawCurrent !== null)") < stored_seg.index(
        "const rawLegacy"
    )
    assert 'localStorage.setItem(LAMBDA_STORAGE_KEY, "10")' in stored_seg
    assert "localStorage.setItem(LAMBDA_STORAGE_KEY, String(legacy))" in stored_seg
    assert "rawCurrent !== null" in stored_seg and "rawLegacy !== null" in stored_seg
    for fn in [
        "function syncThemeBtn()",
        "function updateMastheadHeight()",
        "function renderDetailsSpec(d)",
        "function renderIndexRaw(idx)",
        "function ensureRawHiddenOnError()",
        "function realignHashTarget()",
        "function fetchJson(url, source)",
        "function baselineCheck(sim)",
    ]:
        assert fn in details_js, fn
    # Theme contract
    assert 'document.documentElement.setAttribute("data-theme"' in details_js
    assert 'localStorage.setItem("memroi-theme"' in details_js
    assert "theme-toggle" in details_js and "theme-toggle-label" in details_js
    assert "aria-pressed" in details_js and "aria-label" in details_js
    assert "--masthead-height" in details_js and "ResizeObserver" in details_js
    # Storage/index span fill
    for token in [".js-index-lambda", ".js-index-k", ".js-index-t"]:
        assert token in details_js, token
    assert "fmtT(lam)" in details_js
    # Spec filling with guards, static price source not overwritten
    spec_seg = details_js[
        details_js.index("function renderDetailsSpec(d)") : details_js.index(
            "/* ---------- raw table"
        )
    ]
    for ident in [
        "sp-arms",
        "sp-repeats",
        "sp-fields",
        "sp-protocol",
        "sp-rubric",
        "sp-corpus",
        "sp-benchmark",
        "sp-generated",
        "sp-revision",
        "sp-dataset",
        "masthead-meta",
        "details-snapshot-line",
    ]:
        assert f'"{ident}"' in spec_seg, ident
    assert "sp-price-source" not in details_js
    for token in [".js-protocol", ".js-rubric", ".js-corpus", "canonicalDataset", "BENCHMARK_VERSION", "METHOD_DATE", "data_snapshot"]:
        if token == "data_snapshot":
            assert "data snapshot of benchmark" in spec_seg, token
        else:
            assert token in spec_seg, token
    # Fetch/validate/compute with saved λ/k and baseline check
    for url in [
        "data/leaderboard.json",
        "data/field-outcomes.json",
        "data/cost-simulated.json",
    ]:
        assert url in details_js, url
    assert "Promise.allSettled([" in details_js
    assert "MODEL.validateOutcomes(d, foRes.value)" in details_js
    assert "MODEL.validateSimulated(d, simRes.value)" in details_js
    assert (
        "MODEL.memroiIndex(d, outcomes, simRes.value, { lambda: storedLambda(), k: storedK() })"
        in details_js
    )
    assert "raw_history.agent_usd_mean" in details_js
    assert "Number(raw.agent_usd_mean) > 0" in details_js
    assert "if (!MODEL)" in details_js
    # Raw table: formatting, 15 columns, local build note, footer values
    raw_seg = details_js[
        details_js.index("function renderIndexRaw(idx)") : details_js.index(
            "function ensureRawHiddenOnError()"
        )
    ]
    assert "fmtMoney" in raw_seg
    assert '"$" + Number(v).toFixed(4)' in details_js
    for col in [
        "Arm",
        "Role / Rank",
        "P",
        "W",
        "U",
        "Q",
        "C_build",
        "C_agent",
        "agent ×",
        "build per turn ×",
        "turn ×",
        "MemROI Index",
        "C_build per repeat (5)",
        "C_agent per repeat (5)",
        "MemROI Index 5-repeat min–max",
    ]:
        assert col in raw_seg, col
    assert 'id="index-raw-body"' not in raw_seg
    assert "index-raw-body" in details_js
    assert "local build, no API charge" in raw_seg
    for token in [
        "R = rounds / probes",
        "C_no",
        "λ",
        "t = 1 − 1/λ",
        "k = ",
        "F = ",
        "5 repeats",
        "cold-start prefix-cache simulation",
        "simulated empty-cache prices",
        "judge excluded",
    ]:
        assert token in raw_seg, token
    for banned in ("M_build", "M_agent", "S_build", "S_agent", "I_final", "buildMult", "agentMult", "C_build_r", "C_agent_r", "I_final_r", "medians"):
        assert banned not in details_js, banned
    # ensureRawHiddenOnError clears and hides raw, resets open
    hide_seg = details_js[
        details_js.index("function ensureRawHiddenOnError()") : details_js.index(
            "/* ---------- notices / hash"
        )
    ]
    assert 'getElementById("index-raw-body")' in hide_seg
    assert 'innerHTML = ""' in hide_seg
    assert 'getElementById("index-raw")' in hide_seg
    assert "raw.open = false" in hide_seg
    assert "raw.hidden = true" in hide_seg
    assert "raw.hidden = false" in details_js
    # Missing model.js hides raw and shows the load error instead of leaving an empty block
    nomodel_seg = details_js[
        details_js.index("if (!MODEL)") : details_js.index("Promise.allSettled([")
    ]
    assert "ensureRawHiddenOnError();" in nomodel_seg
    assert "showLoadError();" in nomodel_seg
    # realignHashTarget whitelist is details-only
    realign = details_js[
        details_js.index("function realignHashTarget()") : details_js.index(
            "/* ---------- fetch / validation / calculation"
        )
    ]
    assert '["method", "data"]' in realign
    assert "memroi-index" not in realign and "axes" not in realign
    # Error notice ids
    for ident in [
        "details-load-error",
        "details-outcomes-error",
        "details-cost-simulated-error",
    ]:
        assert ident in details_js, ident
    # No main-only controls/charts/listeners in details.js
    for token in [
        "error-penalty-lambda",
        '"index-k"',
        "data-lambda-preset",
        "data-k-preset",
        "data-w-preset",
        "controls-panel",
        "index-chart",
        "axis-accuracy-chart",
        "renderAxes",
        "wireSyncHighlight",
        "tooltip",
        "colorbar",
    ]:
        assert token not in details_js, token


def test_css_page_scoping_and_details_styles():
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    # Base section offset uses masthead height only
    base_section = re.search(r"(?m)^\s*section\s*\{[^}]*\}", style)
    assert base_section, "base section rule missing"
    base_rule = base_section.group(0)
    assert "scroll-margin-top: calc(var(--masthead-height, 58px) + 26px)" in base_rule
    assert "--controls-sticky-height" not in base_rule
    # Sticky controls and sticky scroll offset are scoped to index.html
    assert 'body[data-page="index"] .controls-wrap' in style
    assert re.search(
        r'body\[data-page="index"\]\s+section\s*\{[^}]*--controls-sticky-height',
        style,
    ), "controls sticky scroll-margin must be scoped to index"
    assert style.count("--controls-sticky-height") == 1
    for match in re.finditer(r"([^{}]*?)\.controls-wrap\s*\{([^}]*)\}", style):
        if "position: sticky" in match.group(2):
            assert 'body[data-page="index"]' in match.group(1), (
                "sticky controls must be scoped to index"
            )
    # Single-column hero on the main page and details hero styles
    assert 'body[data-page="index"] .hero' in style
    assert re.search(
        r'body\[data-page="index"\]\s+\.hero\s*\{[^}]*grid-template-columns:\s*1fr',
        style,
    )
    assert ".hero.hero-details" in style
    assert ".details-caption" in style and ".details-prose" in style
    assert ".index-raw-hint" in style
    # Existing selectors preserved
    for token in [
        ".index-col",
        ".index-bar",
        ".index-whisker",
        ".index-table",
        ".index-chart-wrap",
        ".index-cap-break",
        ".index-ref-line",
        ".index-zero-line",
        ".index-raw-details",
        ".plane-grid",
        ".plane-panel",
        ".plane-col",
        ".plane-bar",
        ".plane-whisker",
        ".accuracy-col",
        ".accuracy-seg",
        ".accuracy-chart-wrap",
        ".accuracy-swatch",
        ".cost-grid",
        ".cost-panel",
        ".cost-table",
        ".cost-table-scroll",
        ".cost-row",
        ".is-hot",
        ".controls-wrap",
        ".segmented",
        ".shape-legend",
        ".table-scroll",
        ".sort-arrow",
        ".arm-id",
        ".arm-badge",
        ".tooltip",
        ".method-list",
        ".limitations",
        ".data-grid",
        ".site-footer",
    ]:
        assert token in style, token


def test_page_ids_anchors_and_local_assets_resolve():
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    for name, html in (("index.html", index_html), ("details.html", details_html)):
        ids = re.findall(r'id="([^"]+)"', html)
        assert len(ids) == len(set(ids)), f"{name}: duplicate id"
        for frag in re.findall(r'href="#([^"]+)"', html):
            assert frag in ids, f"{name}: unresolved #{frag}"
        for ref in re.findall(r'(?:href|src)="([^"]+)"', html):
            if ref.startswith(("http://", "https://", "data:", "#")):
                continue
            assert not ref.startswith("/"), f"{name}: absolute local path {ref}"
            path = ref.split("#")[0].split("?")[0]
            assert path, f"{name}: empty local path"
            assert (SPACE / path).exists(), f"{name}: missing local target {ref}"
    index_ids = set(re.findall(r'id="([^"]+)"', index_html))
    details_ids = set(re.findall(r'id="([^"]+)"', details_html))
    for frag in re.findall(r'href="details\.html#([^"]+)"', index_html):
        assert frag in details_ids, f"index -> details.html#{frag}"
    for frag in re.findall(r'href="index\.html#([^"]+)"', details_html):
        assert frag in index_ids, f"details -> index.html#{frag}"
    assert "details.html#method" in index_html and "details.html#data" in index_html
    assert 'href="#method"' not in index_html and 'href="#data"' not in index_html
    assert 'href="#accuracy-cost"' in index_html
    assert 'id="accuracy-cost"' in index_html
    assert 'href="#memroi-index"' not in details_html
    assert 'href="#verdict"' not in details_html
    assert 'href="#accuracy-cost"' not in details_html
    assert 'id="index-raw"' in details_html
    assert 'id="index-raw-body"' in details_html
    assert 'id="index-raw"' not in index_html
    assert 'id="index-raw-body"' not in index_html


def test_snapshot_dataset_canonical_and_source_paths_relative():
    snap = _load("cost-simulated.json")
    lb = _load("leaderboard.json")
    fo = _load("field-outcomes.json")
    assert snap["dataset"] == "memroi/memroi-benchmark"
    assert snap["dataset_revision"] == lb["dataset_revision"] == fo["dataset_revision"]
    assert lb["dataset"] == "memroi/memroi-benchmark"
    assert fo["dataset"] == "memroi/memroi-benchmark"
    for entry in snap["arms"]:
        assert entry["repeat_ids"] == [1, 2, 3, 4, 5]
        assert all(
            not Path(p).is_absolute() and not p.startswith("/")
            for p in entry["source_runs"]
        )
        assert len(set(entry["source_runs"])) == 5


# ------------------------------------------------------ independent model (py)

ROUNDS_TOTAL = 323  # spec §1: the corpus has 323 source rounds (agent turns)


def _py_index_value(q, turn):
    if q > 0:
        return 100.0 * q / math.sqrt(turn)
    if q < 0:
        return 100.0 * q * math.sqrt(turn)
    return 0.0


def _py_memroi_index(lb, fo, sim, lam=10, k=1):
    """Independent reference of spec §1 (MemROI 1.2.0): distance to the ideal point."""
    fields = fo["fields_total"]
    probes = lb["probes_total"]
    rounds_per_probe = ROUNDS_TOTAL / probes
    out_by = {a["arm"]: a for a in fo["arms"]}
    sim_by = {a["arm"]: a for a in sim["arms"]}
    c_no = sim_by["no_memory"]["agent_usd_mean"]
    assert c_no > 0
    rows = []
    for arm in lb["arms"]:
        name = arm["arm"]
        o = out_by[name]
        s = sim_by[name]
        role = (
            "baseline"
            if name == "raw_history"
            else "calibration"
            if name == "no_memory"
            else "memory"
        )
        status = arm.get("memory_cost_status") or []
        q = (fields - o["unknown_mean"] - lam * o["incorrect_mean"]) / fields
        agent_x = s["agent_usd_mean"] / c_no
        build_x = s["memory_usd_mean"] / (rounds_per_probe * k * c_no)
        turn_x = max(agent_x + build_x, 1.0)
        index = _py_index_value(q, turn_x)
        q_r, agent_r, build_r, index_r = [], [], [], []
        for j in range(len(o["correct_per_repeat"])):
            qj = (
                fields - o["unknown_per_repeat"][j] - lam * o["incorrect_per_repeat"][j]
            ) / fields
            aj = s["agent_usd_per_repeat"][j] / c_no
            bj = s["memory_usd_per_repeat"][j] / (rounds_per_probe * k * c_no)
            q_r.append(qj)
            agent_r.append(aj)
            build_r.append(bj)
            index_r.append(_py_index_value(qj, max(aj + bj, 1.0)))
        row = {
            "arm": name,
            "role": role,
            "rank": None,
            "F": fields,
            "repeats": len(q_r),
            "P": o["correct_mean"],
            "W": o["incorrect_mean"],
            "U": o["unknown_mean"],
            "accuracy": o["correct_mean"] / fields,
            "errors": o["incorrect_mean"] / fields,
            "unknown": o["unknown_mean"] / fields,
            "C_build": s["memory_usd_mean"],
            "C_agent": s["agent_usd_mean"],
            "localBuild": role == "memory" and "not_applicable" in status,
            "pRepeat": list(o["correct_per_repeat"]),
            "wRepeat": list(o["incorrect_per_repeat"]),
            "uRepeat": list(o["unknown_per_repeat"]),
            "buildRepeat": list(s["memory_usd_per_repeat"]),
            "agentRepeat": list(s["agent_usd_per_repeat"]),
            "Q": q,
            "agentX": agent_x,
            "buildX": build_x,
            "turnX": turn_x,
            "index": index,
            "indexRange": {"min": min(index_r), "max": max(index_r)},
            "QRange": {"min": min(q_r), "max": max(q_r)},
            "agentXRange": {"min": min(agent_r), "max": max(agent_r)},
            "buildXRange": {"min": min(build_r), "max": max(build_r)},
            "ifAccuracy": None,
            "ifBuild": None,
            "ifAgent": None,
            "lever": None,
            "lambda": lam,
            "k": k,
        }
        if role == "memory":
            row["ifAccuracy"] = 100.0 / math.sqrt(turn_x)
            row["ifBuild"] = _py_index_value(q, max(agent_x, 1.0))
            row["ifAgent"] = _py_index_value(q, max(1.0 + build_x, 1.0))
            axes = [
                ("accuracy", row["ifAccuracy"]),
                ("build", row["ifBuild"]),
                ("agent", row["ifAgent"]),
            ]
            best = axes[0]
            for axis in axes[1:]:
                if axis[1] > best[1]:
                    best = axis
            row["lever"] = {"axis": best[0], "index": best[1]}
        rows.append(row)
    memory = [r for r in rows if r["role"] == "memory"]
    ranked = sorted(memory, key=lambda r: (-r["index"], -r["Q"], r["turnX"], r["arm"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    anchors = [r for r in rows if r["role"] != "memory"]
    return {
        "rows": ranked + anchors,
        "by_arm": {r["arm"]: r for r in rows},
        "ranked": ranked,
        "anchors": anchors,
        "lambda": lam,
        "k": k,
        "t": 1.0 - 1.0 / lam,
        "fieldsTotal": fields,
        "roundsTotal": ROUNDS_TOTAL,
        "probesTotal": probes,
        "turnsPerProbe": rounds_per_probe,
        "noMemoryAgentUsd": c_no,
    }


def _close(a, b, tol, label):
    if a is None or b is None:
        assert a is None and b is None, f"{label}: got {a!r}, expected {b!r}"
        return
    assert abs(float(a) - float(b)) <= tol, (
        f"{label}: got {a!r}, expected {b!r} (tol {tol})"
    )


# ---------------------------------------------------- Node model bridge output

NODE_SCRIPT = r"""
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const [modelPath, dataDir] = process.argv.slice(-2);
await import(pathToFileURL(modelPath).href);
const M = globalThis.MemROIModel;
const lb = JSON.parse(fs.readFileSync(path.join(dataDir, "leaderboard.json"), "utf8"));
const fo = JSON.parse(fs.readFileSync(path.join(dataDir, "field-outcomes.json"), "utf8"));
const sim = JSON.parse(fs.readFileSync(path.join(dataDir, "cost-simulated.json"), "utf8"));
const outcomes = M.validateOutcomes(lb, fo);
M.validateSimulated(lb, sim);
function didThrow(mutator) {
  const copy = JSON.parse(JSON.stringify(sim));
  mutator(copy);
  try { M.validateSimulated(lb, copy); return false; } catch (e) { return true; }
}
const validationProbes = {
  missing_arm: didThrow((s) => { s.arms.pop(); }),
  weak_repeats: didThrow((s) => { s.arms[0].agent_usd_per_repeat.pop(); }),
  total_mismatch: didThrow((s) => { s.arms[2].total_usd_mean += 0.01; }),
  transcribed: didThrow((s) => { s.derived_from = "transcribed"; }),
  negative: didThrow((s) => { s.arms[1].memory_usd_per_repeat[0] = -1; }),
  boolean: didThrow((s) => { s.arms[1].agent_usd_per_repeat[0] = true; }),
  abs_path: didThrow((s) => { s.arms[1].source_runs[0] = "/abs/path"; }),
  bad_repeat_ids: didThrow((s) => { s.arms[1].repeat_ids = [1, 1, 2, 3, 4]; }),
  sqlite_build_nonzero: didThrow((s) => {
    const a = s.arms.find((x) => x.arm === "sqlite_fts5");
    a.memory_usd_mean = 0.01; a.memory_usd_per_repeat = [0.01, 0.01, 0.01, 0.01, 0.01];
    a.total_usd_mean = 0.01 + a.agent_usd_mean;
  }),
};
const badFo = JSON.parse(JSON.stringify(fo));
badFo.arms[0].correct_mean += 1;
let outcomesThrow = false;
try { M.validateOutcomes(lb, badFo); } catch (e) { outcomesThrow = true; }
function errorOf(fn) {
  try { fn(); return null; } catch (e) { return String(e.message); }
}
const noMemSim = JSON.parse(JSON.stringify(sim));
noMemSim.arms = noMemSim.arms.filter((a) => a.arm !== "no_memory");
const zeroNoMemSim = JSON.parse(JSON.stringify(sim));
zeroNoMemSim.arms.find((a) => a.arm === "no_memory").agent_usd_mean = 0;
const noMemLb = JSON.parse(JSON.stringify(lb));
noMemLb.arms = noMemLb.arms.filter((a) => a.arm !== "no_memory");
const badProbesLb = JSON.parse(JSON.stringify(lb));
badProbesLb.probes_total = 0;
const memroiErrors = {
  bad_k_zero: errorOf(() => M.memroiIndex(lb, outcomes, sim, { k: 0 })),
  bad_k_string: errorOf(() => M.memroiIndex(lb, outcomes, sim, { k: "1" })),
  missing_no_memory_price: errorOf(() => M.memroiIndex(lb, outcomes, noMemSim)),
  zero_no_memory_price: errorOf(() => M.memroiIndex(lb, outcomes, zeroNoMemSim)),
  leaderboard_without_no_memory: errorOf(() => M.memroiIndex(noMemLb, outcomes, sim)),
  bad_probes_total: errorOf(() => M.memroiIndex(badProbesLb, outcomes, sim)),
};
function indexRowOut(r) {
  return {
    arm: r.arm, role: r.role, rank: r.rank, F: r.F, repeats: r.repeats,
    P: r.P, W: r.W, U: r.U, accuracy: r.accuracy, errors: r.errors, unknown: r.unknown,
    Q: r.Q, C_build: r.C_build, C_agent: r.C_agent, localBuild: r.localBuild,
    pRepeat: r.pRepeat, wRepeat: r.wRepeat, uRepeat: r.uRepeat,
    buildRepeat: r.buildRepeat, agentRepeat: r.agentRepeat,
    agentX: r.agentX, buildX: r.buildX, turnX: r.turnX, index: r.index,
    indexRange: r.indexRange, QRange: r.QRange, agentXRange: r.agentXRange,
    buildXRange: r.buildXRange,
    ifAccuracy: r.ifAccuracy, ifBuild: r.ifBuild, ifAgent: r.ifAgent, lever: r.lever,
    lambda: r.lambda, k: r.k,
  };
}
function indexOut(res) {
  return {
    lambda: res.lambda, t: res.t, k: res.k, fieldsTotal: res.fieldsTotal,
    roundsTotal: res.roundsTotal, probesTotal: res.probesTotal,
    turnsPerProbe: res.turnsPerProbe, noMemoryAgentUsd: res.noMemoryAgentUsd,
    ranked: res.ranked.map((r) => r.arm),
    anchors: res.anchors.map((r) => r.arm),
    rows: Object.fromEntries(res.rows.map((r) => [r.arm, indexRowOut(r)])),
  };
}
const indexGrid = {};
for (const lam of [2, 5, 10, 20]) {
  for (const k of [1, 10, 40]) {
    indexGrid[lam + "-" + k] = indexOut(M.memroiIndex(lb, outcomes, sim, { lambda: lam, k }));
  }
}
const indexLam1 = indexOut(M.memroiIndex(lb, outcomes, sim, { lambda: 1, k: 1 }));
const defaultRes = M.memroiIndex(lb, outcomes, sim);
const removedExports = [
  "INDEX_W_PRESETS", "median", "signSafeIndex", "combineIndex", "sortPlaneRows",
  "LAYER1", "LAMBDA_AXIS", "baselineOf", "bookedBaselineOf", "ceilNStar",
  "perRepeatSpread", "perRepeatRoi", "deriveArm", "deriveArms", "bookedComparison",
  "lambdaSensitivity", "verdictKind", "verdictText", "csvCell", "csvView",
  "lowerIsBetterScore", "lowerIsBetterRepeatScore", "INDEX_RANGE_ZERO_SCORE",
].filter((k) => k in M);
const exportInfo = {
  removedExports,
  missingNewExports: ["INDEX_K_PRESETS", "ROUNDS_TOTAL", "indexValue", "sortAxisRows"].filter(
    (k) => !(k in M)
  ),
  oldResultKeys: ["medians", "w", "ranges", "weights", "reference"].filter((k) => k in defaultRes),
  oldRowFields: [
    "M_build", "M_agent", "D_build", "D_agent", "buildMult", "agentMult", "S_build", "S_agent",
    "I_final", "S_buildRange", "S_agentRange", "I_finalRange", "Q_r", "S_build_r", "S_agent_r",
    "I_final_r", "C_build_r", "C_agent_r", "agentRatioRaw", "t", "w", "A", "B", "G", "I",
    "iPerRepeat", "iRange",
  ].filter((k) => k in defaultRes.rows[0]),
};
const axisRows = defaultRes.ranked;
const axisSort = {};
for (const axis of ["accuracy", "agent", "build"]) {
  for (const dir of ["desc", "asc"]) {
    axisSort[axis + "-" + dir] = M.sortAxisRows(axisRows, axis, dir).map((r) => r.arm);
  }
  axisSort[axis + "-default"] = M.sortAxisRows(axisRows, axis).map((r) => r.arm);
}
const axisInputSnapshot = axisRows.map((r) => r.arm).join(",");
M.sortAxisRows(axisRows, "accuracy", "desc");
axisSort["input-preserved"] = axisRows.map((r) => r.arm).join(",") === axisInputSnapshot;
axisSort["returns-new-array"] = M.sortAxisRows(axisRows, "build") !== axisRows;
const emptyInput = [];
const emptyOut = M.sortAxisRows(emptyInput, "agent");
axisSort["empty"] = Array.isArray(emptyOut) && emptyOut.length === 0 && emptyOut !== emptyInput;
const axisTieRows = [
  { arm: "b", Q: 0.1, agentX: 2, buildX: 1 },
  { arm: "a", Q: 0.1, agentX: 2, buildX: 1 },
  { arm: "c", Q: 0.2, agentX: 1, buildX: 0.5 },
];
axisSort["tie-accuracy-desc"] = M.sortAxisRows(axisTieRows, "accuracy").map((r) => r.arm);
axisSort["tie-build-default"] = M.sortAxisRows(axisTieRows, "build").map((r) => r.arm);
function axisThrows(fn) {
  try { fn(); return false; } catch (e) { return /^sortAxisRows:/.test(String(e.message)); }
}
axisSort["errors"] = {
  non_array: axisThrows(() => M.sortAxisRows(null, "accuracy")),
  bad_axis: axisThrows(() => M.sortAxisRows(axisRows, "index")),
  bad_dir: axisThrows(() => M.sortAxisRows(axisRows, "build", "sideways")),
  nan_value: axisThrows(() => M.sortAxisRows([{ arm: "a", buildX: NaN }], "build")),
  infinity_value: axisThrows(() => M.sortAxisRows([{ arm: "a", buildX: Infinity }], "build")),
  missing_arm: axisThrows(() => M.sortAxisRows([{ buildX: 1 }], "build")),
  non_object: axisThrows(() => M.sortAxisRows([42], "build")),
};
console.log(JSON.stringify({
  constants: {
    INDEX_DEFAULTS: M.INDEX_DEFAULTS,
    INDEX_LAMBDA_PRESETS: M.INDEX_LAMBDA_PRESETS,
    INDEX_K_PRESETS: M.INDEX_K_PRESETS,
    ROUNDS_TOTAL: M.ROUNDS_TOTAL,
  },
  indexGrid, indexLam1, exportInfo, axisSort, validationProbes, outcomesThrow, memroiErrors,
}));
"""


@lru_cache(maxsize=1)
def _node_output():
    node = shutil.which("node")
    assert node, "node is required for the leaderboard model cross-check"
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            NODE_SCRIPT,
            str(ASSETS / "model.js"),
            str(DATA),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout)


def _row_close(got, exp, label, tol=1e-9):
    for key in (
        "P",
        "W",
        "U",
        "accuracy",
        "errors",
        "unknown",
        "Q",
        "C_build",
        "C_agent",
        "agentX",
        "buildX",
        "turnX",
        "index",
        "ifAccuracy",
        "ifBuild",
        "ifAgent",
    ):
        _close(got[key], exp[key], tol, label + " " + key)
    for key in ("QRange", "agentXRange", "buildXRange", "indexRange"):
        for edge in ("min", "max"):
            _close(got[key][edge], exp[key][edge], tol, label + f" {key}.{edge}")
        assert got[key]["min"] <= got[key]["max"], label + " " + key + " ordered"
    if exp["lever"] is None:
        assert got["lever"] is None, label + " lever null"
    else:
        assert got["lever"]["axis"] == exp["lever"]["axis"], label + " lever axis"
        _close(got["lever"]["index"], exp["lever"]["index"], tol, label + " lever index")
    for key in ("lambda", "k"):
        _close(got[key], exp[key], 1e-12, label + " " + key)
    assert got["rank"] == exp["rank"], label + " rank"
    assert got["role"] == exp["role"], label + " role"
    assert got["localBuild"] == exp["localBuild"], label + " localBuild"
    assert got["F"] == exp["F"] and got["repeats"] == exp["repeats"], label + " shape"
    for key in ("pRepeat", "wRepeat", "uRepeat", "buildRepeat", "agentRepeat"):
        assert got[key] == exp[key], label + " " + key
    for old_key in (
        "A", "B", "G", "I", "iPerRepeat", "iRange", "M_build", "M_agent", "D_build",
        "D_agent", "buildMult", "agentMult", "S_build", "S_agent", "I_final",
        "agentRatioRaw", "C_build_r", "C_agent_r", "Q_r", "t", "w",
    ):
        assert old_key not in got, label + " old field " + old_key


def test_axis_sort_matches_independent_python():
    lb, fo, sim = _validate_files()
    axis_sort = _node_output()["axisSort"]
    rows = _py_memroi_index(lb, fo, sim)["ranked"]
    for axis, key, default_dir in (
        ("accuracy", "Q", "desc"),
        ("agent", "agentX", "asc"),
        ("build", "buildX", "asc"),
    ):
        expected_desc = sorted(rows, key=lambda r: (-r[key], r["arm"]))
        expected_asc = sorted(rows, key=lambda r: (r[key], r["arm"]))
        assert axis_sort[f"{axis}-desc"] == [r["arm"] for r in expected_desc], axis + " desc"
        assert axis_sort[f"{axis}-asc"] == [r["arm"] for r in expected_asc], axis + " asc"
        assert axis_sort[f"{axis}-default"] == axis_sort[f"{axis}-{default_dir}"], (
            axis + " default"
        )
    assert axis_sort["accuracy-desc"][0] == "claude_mem"
    assert axis_sort["accuracy-desc"][-1] == "supermemory"
    assert axis_sort["agent-asc"][0] == "hindsight"
    assert axis_sort["agent-asc"][-1] == "supermemory"
    assert axis_sort["build-asc"][0] == "kyb_journal"
    assert axis_sort["build-asc"][-1] == "supermemory"
    assert axis_sort["accuracy-desc"] != [r["arm"] for r in rows], (
        "accuracy order differs from the index order"
    )
    assert axis_sort["input-preserved"] is True
    assert axis_sort["returns-new-array"] is True
    assert axis_sort["empty"] is True
    assert axis_sort["tie-accuracy-desc"] == ["c", "a", "b"]
    assert axis_sort["tie-build-default"] == ["c", "a", "b"]
    for name, did_throw in axis_sort["errors"].items():
        assert did_throw, name


# spec §3 and expected_values.txt: MemROI index (6 dp) for every λ/k block
EXPECTED_INDEX = {
    (10, 1): {
        "ledgermind": 44.179851,
        "langmem": 30.418821,
        "claude_mem": 34.917882,
        "hindsight": 29.524564,
        "honcho": 22.134547,
        "mnemocore": 45.305540,
        "kyb_journal": 37.400938,
        "reme": 7.215174,
        "graphiti": 6.023248,
        "mem0_oss": 2.861914,
        "letta": 6.128859,
        "memobase": -4.499751,
        "sqlite_fts5": -6.132801,
        "cognee": -64.702001,
        "supermemory": -732.653855,
        "raw_history": 19.020909,
        "no_memory": 0.0,
    },
    (10, 10): {
        "langmem": 43.716889,
        "ledgermind": 56.827708,
        "claude_mem": 47.785430,
        "hindsight": 42.003713,
        "honcho": 28.012988,
        "mnemocore": 45.305540,
        "kyb_journal": 37.400938,
        "reme": 9.664946,
        "graphiti": 8.249164,
        "letta": 8.535580,
        "mem0_oss": 2.986861,
        "memobase": -4.071823,
        "sqlite_fts5": -6.132801,
        "cognee": -44.201963,
        "supermemory": -512.402885,
        "raw_history": 19.020909,
        "no_memory": 0.0,
    },
    (10, 40): {
        "langmem": 45.797242,
        "ledgermind": 58.443916,
        "claude_mem": 49.624198,
        "hindsight": 43.919366,
        "honcho": 28.742846,
        "mnemocore": 45.305540,
        "kyb_journal": 37.400938,
        "reme": 10.001644,
        "graphiti": 8.567691,
        "letta": 8.890737,
        "mem0_oss": 2.998027,
        "memobase": -4.034114,
        "sqlite_fts5": -6.132801,
        "cognee": -42.044845,
        "supermemory": -489.596402,
        "raw_history": 19.020909,
        "no_memory": 0.0,
    },
    (5, 1): {
        "ledgermind": 51.741195,
        "langmem": 38.819367,
        "hindsight": 39.650317,
        "claude_mem": 37.941075,
        "honcho": 31.535320,
        "mem0_oss": 26.711199,
        "mnemocore": 49.737604,
        "kyb_journal": 42.076056,
        "sqlite_fts5": 26.002975,
        "reme": 23.654811,
        "graphiti": 17.446650,
        "letta": 15.164997,
        "cognee": 8.572806,
        "memobase": 7.537607,
        "supermemory": -225.581977,
        "raw_history": 19.766827,
        "no_memory": 0.0,
    },
    (2, 1): {
        "ledgermind": 56.278001,
        "hindsight": 45.725769,
        "langmem": 43.859695,
        "sqlite_fts5": 43.467660,
        "mem0_oss": 41.020769,
        "claude_mem": 39.754991,
        "honcho": 37.175783,
        "reme": 33.518593,
        "mnemocore": 52.396842,
        "kyb_journal": 44.881126,
        "graphiti": 24.300691,
        "letta": 20.586679,
        "cognee": 19.811106,
        "memobase": 13.488349,
        "supermemory": 6.152974,
        "raw_history": 20.214378,
        "no_memory": 0.0,
    },
    (20, 1): {
        "claude_mem": 28.871496,
        "langmem": 13.617728,
        "ledgermind": 29.057164,
        "hindsight": 9.273058,
        "honcho": 3.333001,
        "mnemocore": 36.441413,
        "kyb_journal": 28.050704,
        "memobase": -41.997679,
        "letta": -63.948918,
        "mem0_oss": -79.805572,
        "graphiti": -116.029760,
        "reme": -101.709433,
        "sqlite_fts5": -121.122822,
        "cognee": -303.319310,
        "supermemory": -1746.797613,
        "raw_history": 17.529073,
        "no_memory": 0.0,
    },
}


def test_memroi_index_matches_independent_python_grid():
    lb, fo, sim = _validate_files()
    node = _node_output()
    grid = node["indexGrid"]
    count = 0
    for lam in (2, 5, 10, 20):
        for k in (1, 10, 40):
            key = f"{lam}-{k}"
            assert key in grid, key
            got = grid[key]
            ref = _py_memroi_index(lb, fo, sim, lam, k)
            assert got["ranked"] == [r["arm"] for r in ref["ranked"]], key + " ranked"
            assert got["anchors"] == [r["arm"] for r in ref["anchors"]], key + " anchors"
            _close(got["lambda"], lam, 0.0, key + " lambda")
            _close(got["k"], k, 0.0, key + " k")
            _close(got["t"], ref["t"], 1e-12, key + " t")
            assert got["fieldsTotal"] == ref["fieldsTotal"] == 110, key + " fieldsTotal"
            assert got["roundsTotal"] == ref["roundsTotal"] == 323, key + " roundsTotal"
            assert got["probesTotal"] == ref["probesTotal"] == 24, key + " probesTotal"
            _close(got["turnsPerProbe"], ref["turnsPerProbe"], 1e-12, key + " turnsPerProbe")
            _close(got["noMemoryAgentUsd"], ref["noMemoryAgentUsd"], 1e-12, key + " C_no")
            assert set(got["rows"]) == set(ref["by_arm"]), key + " row arms"
            for arm, exp in ref["by_arm"].items():
                _row_close(got["rows"][arm], exp, f"{key} {arm}", 1e-9)
            count += 1
    assert count == 12
    # λ=1 is supported as a custom model setting (t=0)
    lam1 = node["indexLam1"]
    ref1 = _py_memroi_index(lb, fo, sim, 1, 1)
    assert lam1["lambda"] == 1 and lam1["t"] == 0, "λ=1 t=0"
    assert lam1["ranked"] == [r["arm"] for r in ref1["ranked"]], "λ=1 ranked"
    for arm, exp in ref1["by_arm"].items():
        _row_close(lam1["rows"][arm], exp, f"λ=1 {arm}", 1e-9)
    # Model API constants and removed or added exports (spec §2)
    constants = node["constants"]
    assert constants["INDEX_DEFAULTS"] == {"lambda": 10, "k": 1}
    assert constants["INDEX_LAMBDA_PRESETS"] == [2, 5, 10, 20]
    assert constants["INDEX_K_PRESETS"] == [1, 10, 40]
    assert constants["ROUNDS_TOTAL"] == 323
    info = node["exportInfo"]
    assert info["removedExports"] == [], info["removedExports"]
    assert info["missingNewExports"] == [], info["missingNewExports"]
    assert info["oldResultKeys"] == [], info["oldResultKeys"]
    assert info["oldRowFields"] == [], info["oldRowFields"]


def test_memroi_index_control_points_per_repeat_and_lambda_k():
    node = _node_output()
    grid = node["indexGrid"]
    for (lam, k), table in EXPECTED_INDEX.items():
        block = grid[f"{lam}-{k}"]
        by = block["rows"]
        for arm, val in table.items():
            _close(by[arm]["index"], val, 1e-6, f"λ={lam} k={k} {arm} index")
        expected_order = sorted(
            (arm for arm in table if arm not in ("raw_history", "no_memory")),
            key=lambda arm: -table[arm],
        )
        assert block["ranked"] == expected_order, f"λ={lam} k={k} rank order"
        assert block["anchors"] == ["raw_history", "no_memory"], f"λ={lam} k={k} anchors"
    default = grid["10-1"]
    by = default["rows"]
    _close(default["turnsPerProbe"], 323 / 24, 1e-12, "R = 323/24")
    _close(default["noMemoryAgentUsd"], 0.01027248, 1e-12, "C_no")
    _close(default["t"], 0.9, 1e-12, "t at λ=10")
    assert [by[arm]["rank"] for arm in default["ranked"]] == list(range(1, 16))
    assert by["raw_history"]["rank"] is None and by["no_memory"]["rank"] is None
    # per-repeat ranges (4 dp) and biggest levers (3 dp) at λ=10, k=1
    ranges = {
        "ledgermind": (37.4831, 52.6402, "accuracy", 59.411),
        "langmem": (25.6871, 34.7766, "accuracy", 48.635),
        "claude_mem": (32.6872, 37.4743, "build", 50.286),
        "hindsight": (22.8058, 34.4558, "accuracy", 58.623),
        "honcho": (15.9929, 28.1332, "accuracy", 47.004),
        "mnemocore": (39.5571, 49.8028, "agent", 83.636),
        "kyb_journal": (32.9269, 43.2351, "agent", 80.000),
        "reme": (-23.8009, 19.0605, "accuracy", 50.232),
        "graphiti": (-67.2504, 18.1364, "accuracy", 38.078),
        "mem0_oss": (2.5935, 3.5167, "accuracy", 74.955),
        "letta": (-31.5235, 13.5840, "accuracy", 43.216),
        "memobase": (-36.7509, 8.8207, "accuracy", 72.731),
        "sqlite_fts5": (-6.4300, -5.1405, "accuracy", 71.152),
        "cognee": (-182.2256, 16.7132, "accuracy", 39.622),
        "supermemory": (-835.4818, -625.3065, "accuracy", 27.968),
        "raw_history": (18.6407, 20.5256, None, None),
        "no_memory": (0.0, 0.0, None, None),
    }
    for arm, (lo, hi, axis, lever) in ranges.items():
        r = by[arm]
        _close(r["indexRange"]["min"], lo, 1e-4, f"{arm} index range min")
        _close(r["indexRange"]["max"], hi, 1e-4, f"{arm} index range max")
        if axis is None:
            assert r["lever"] is None and r["ifAccuracy"] is None, f"{arm} anchor has no lever"
        else:
            assert r["lever"]["axis"] == axis, f"{arm} lever axis"
            _close(r["lever"]["index"], lever, 1e-3, f"{arm} lever index")
    led = by["ledgermind"]
    _close(led["agentX"], 1.587851, 1e-6, "ledgermind agentX")
    _close(led["buildX"], 1.245319, 1e-6, "ledgermind buildX")
    _close(led["turnX"], 2.833171, 1e-6, "ledgermind turnX")
    assert by["sqlite_fts5"]["localBuild"] is True and by["sqlite_fts5"]["buildX"] == 0.0
    _close(by["no_memory"]["agentX"], 1.0, 1e-12, "no_memory agentX")
    assert by["no_memory"]["index"] == 0.0 and by["no_memory"]["Q"] == 0.0
    # raw_history is the same reference line at every k (buildX = 0)
    for k in (1, 10, 40):
        raw = grid[f"10-{k}"]["rows"]["raw_history"]
        _close(raw["index"], 19.020909, 1e-6, f"raw_history index k={k}")
        _close(raw["indexRange"]["min"], 18.6407, 1e-4, f"raw_history range min k={k}")
        _close(raw["indexRange"]["max"], 20.5256, 1e-4, f"raw_history range max k={k}")


def test_js_validators_throw_on_corruption_and_removal():
    node = _node_output()
    probes = node["validationProbes"]
    assert probes, "turn on node probes"
    for name, did_throw in probes.items():
        assert did_throw, name
    assert node["outcomesThrow"] is True
    errors = node["memroiErrors"]
    assert set(errors) == {
        "bad_k_zero",
        "bad_k_string",
        "missing_no_memory_price",
        "zero_no_memory_price",
        "leaderboard_without_no_memory",
        "bad_probes_total",
    }
    for name, message in errors.items():
        assert isinstance(message, str), name
    assert errors["bad_k_zero"] == "memroiIndex: k must be a finite number > 0, got 0"
    assert errors["bad_k_string"].startswith("memroiIndex: k must be a finite number > 0")
    assert errors["missing_no_memory_price"].startswith(
        "memroiIndex: missing simulated price for no_memory"
    )
    assert errors["zero_no_memory_price"].startswith("memroiIndex: no_memory agent_usd_mean (C_no)")
    assert errors["leaderboard_without_no_memory"].startswith(
        "memroiIndex: leaderboard must list no_memory"
    )
    assert errors["bad_probes_total"].startswith(
        "memroiIndex: probes_total must be a finite number > 0"
    )


def test_accuracy_cost_data_contract():
    lb, fo, sim = _validate_files()
    F = fo["fields_total"]
    assert F == 110
    sim_by = {a["arm"]: a for a in sim["arms"]}
    fo_by = {a["arm"]: a for a in fo["arms"]}
    lb_by = {a["arm"]: a for a in lb["arms"]}
    anchors = {"raw_history", "no_memory"}
    memory = [a["arm"] for a in lb["arms"] if a["arm"] not in anchors]
    assert len(memory) == 15
    rows = {}
    for arm in memory:
        o = fo_by[arm]
        s = sim_by[arm]
        assert (
            abs(o["correct_mean"] + o["incorrect_mean"] + o["unknown_mean"] - F) < 1e-9
        )
        assert len(o["correct_per_repeat"]) == 5
        assert len(s["memory_usd_per_repeat"]) == 5
        assert len(s["agent_usd_per_repeat"]) == 5
        acc = [v / F for v in o["correct_per_repeat"]]
        rows[arm] = {
            "P": o["correct_mean"],
            "W": o["incorrect_mean"],
            "U": o["unknown_mean"],
            "accuracy": o["correct_mean"] / F,
            "errors": o["incorrect_mean"] / F,
            "unknown": o["unknown_mean"] / F,
            "acc_min": min(acc),
            "acc_max": max(acc),
            "C_build": s["memory_usd_mean"],
            "C_agent": s["agent_usd_mean"],
            "build_min": min(s["memory_usd_per_repeat"]),
            "build_max": max(s["memory_usd_per_repeat"]),
            "agent_min": min(s["agent_usd_per_repeat"]),
            "agent_max": max(s["agent_usd_per_repeat"]),
            "local": "not_applicable" in (lb_by[arm].get("memory_cost_status") or []),
        }
    acc_order = sorted(
        memory,
        key=lambda arm: (
            -rows[arm]["accuracy"],
            rows[arm]["errors"],
            rows[arm]["unknown"],
            arm,
        ),
    )
    build_order = sorted(memory, key=lambda arm: (rows[arm]["C_build"], arm))
    agent_order = sorted(memory, key=lambda arm: (rows[arm]["C_agent"], arm))
    assert acc_order == [
        "mnemocore",
        "kyb_journal",
        "ledgermind",
        "claude_mem",
        "langmem",
        "honcho",
        "hindsight",
        "reme",
        "graphiti",
        "sqlite_fts5",
        "mem0_oss",
        "cognee",
        "letta",
        "supermemory",
        "memobase",
    ]
    assert build_order == [
        "kyb_journal",
        "mnemocore",
        "sqlite_fts5",
        "mem0_oss",
        "memobase",
        "ledgermind",
        "hindsight",
        "honcho",
        "reme",
        "langmem",
        "letta",
        "claude_mem",
        "graphiti",
        "cognee",
        "supermemory",
    ]
    assert agent_order == [
        "hindsight",
        "memobase",
        "ledgermind",
        "mem0_oss",
        "langmem",
        "sqlite_fts5",
        "reme",
        "letta",
        "cognee",
        "honcho",
        "claude_mem",
        "graphiti",
        "mnemocore",
        "kyb_journal",
        "supermemory",
    ]
    assert rows["sqlite_fts5"]["local"] is True
    assert rows["sqlite_fts5"]["C_build"] == 0.0
    assert rows["mnemocore"]["local"] is True
    assert rows["mnemocore"]["C_build"] == 0.0
    assert all(
        not rows[arm]["local"]
        for arm in memory
        if arm not in ("sqlite_fts5", "mnemocore", "kyb_journal")
    )
    assert rows["claude_mem"]["acc_min"] == 106 / F
    assert rows["claude_mem"]["acc_max"] == 107 / F
    assert rows["supermemory"]["errors"] == 31.2 / F
    # Cost/accuracy fields and orders do not depend on λ or k
    node = _node_output()
    default = node["indexGrid"]["10-1"]["rows"]
    invariant_keys = ("accuracy", "errors", "unknown", "C_build", "C_agent", "localBuild")
    for lam in (2, 5, 10, 20):
        for k in (1, 10, 40):
            key = f"{lam}-{k}"
            rows_now = node["indexGrid"][key]["rows"]
            for arm in memory:
                for field in invariant_keys:
                    assert rows_now[arm][field] == default[arm][field], (key, arm, field)


def test_stale_split_snapshot_contract():
    stale = _load("stale-split.json")
    lb, fo, _sim = _validate_files()
    assert stale["fields_total"] == 110
    assert stale["repeats_per_arm"] == 5
    assert stale["arms_total"] == 15
    assert stale["dataset_revision"] == lb["dataset_revision"]
    by = {a["arm"]: a for a in stale["arms"]}
    memory = [a["arm"] for a in lb["arms"] if a["arm"] not in ("raw_history", "no_memory")]
    assert set(by) == set(memory) and len(by) == 15
    assert "raw_history" not in by and "no_memory" not in by
    fo_by = {a["arm"]: a for a in fo["arms"]}
    split_keys = ("store_only_old", "both_present", "neither", "ambiguous")
    totals = {k: 0 for k in split_keys}
    for arm in memory:
        e = by[arm]
        assert e["repeats"] == 5
        for key in ("stale_mean",) + tuple(f"{k}_mean" for k in split_keys):
            assert math.isfinite(e[key]) and 0 <= e[key] <= 110, (arm, key)
        split = sum(e[f"{k}_mean"] for k in split_keys)
        assert abs(split - e["stale_mean"]) < 0.02, arm
        # stale is a subset of the wrong fields (P + W + U accounting unchanged)
        assert e["stale_mean"] <= fo_by[arm]["incorrect_mean"] + 1e-9, arm
        assert len(e["stale_per_run"]) == 5
        assert abs(statistics.mean(e["stale_per_run"]) - e["stale_mean"]) < 0.02, arm
        for k in split_keys:
            assert len(e[f"{k}_per_run"]) == 5, (arm, k)
            totals[k] += sum(e[f"{k}_per_run"])
    assert totals == {
        "store_only_old": 110,
        "both_present": 105,
        "neither": 18,
        "ambiguous": 5,
    }
    assert by["supermemory"]["stale_mean"] == 19.4
    assert by["cognee"]["stale_mean"] == 6.8
    assert by["langmem"]["stale_mean"] == 0.0
    assert by["ledgermind"]["stale_mean"] == 0.0
    index_html = (SPACE / "index.html").read_text(encoding="utf-8")
    details_html = (SPACE / "details.html").read_text(encoding="utf-8")
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    assert "Stale %" in index_html
    assert "W stale (subset of W)" in index_html
    assert "accuracy-seg-w-stale" in app and "accuracy-swatch-w-stale" in style
    assert "accuracy-seg-w-stale" in style and "accuracy-swatch-w-stale" in index_html
    assert "Stale split" in details_html and "subset of W (wrong)" in details_html
    assert "data/stale-split.json" in app and "data/stale-split.json" in details_html


def test_removing_cost_simulated_breaks_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cost_snapshot", ROOT / "tools" / "cost_snapshot.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    snapshot = _load("cost-simulated.json")
    lb = _load("leaderboard.json")
    mod.check_snapshot(snapshot, lb)
    bad = json.loads(json.dumps(snapshot))
    bad["arms"] = bad["arms"][:-1]
    with pytest.raises(ValueError):
        mod.check_snapshot(bad, lb)
    corrupted = json.loads(json.dumps(snapshot))
    corrupted["derived_from"] = "transcribed table"
    with pytest.raises(ValueError):
        mod.check_snapshot(corrupted, lb)


def test_benchmark_version_matches_pyproject():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project_version = re.search(r'^version = "([^"]+)"', pyproject, re.M)
    assert project_version, "pyproject.toml has no version line"
    for name in ("app.js", "details.js"):
        text = (ASSETS / name).read_text(encoding="utf-8")
        found = re.search(r'^const BENCHMARK_VERSION = "([^"]+)";', text, re.M)
        assert found, name + " has no BENCHMARK_VERSION constant"
        assert found.group(1) == project_version.group(1), name


def test_axis_panels_fill_row_and_target_labels_fit_gutter():
    style = (ASSETS / "style.css").read_text(encoding="utf-8")
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    grid_rule = re.search(r"\.plane-grid \{([^}]*)\}", style)
    assert grid_rule, ".plane-grid rule missing"
    assert "grid-template-columns: minmax(0, 1fr)" in grid_rule.group(1), grid_rule.group(1)
    widths = [int(v) for v in re.findall(r"\.plane-chart \{ min-width: (\d+)px", style)]
    index_min = int(re.search(r"\.index-chart \{ min-width: (\d+)px", style).group(1))
    assert widths and min(widths) >= index_min, widths
    gutter = int(re.search(r"--plane-label-gutter:\s*(\d+)px", style).group(1))
    assert re.search(r"\.plane-cols \{[^}]*margin-right: var\(--plane-label-gutter", style)
    labels = re.findall(r'targetLabel: "([^"]+)"', app)
    assert len(labels) == 3, labels
    # 9px monospace glyphs advance about 5.4px; the longest target label must fit in the reserved gutter
    assert max(len(t) for t in labels) * 5.4 + 8 <= gutter, (labels, gutter)
    assert re.search(r"\.axis-target-line span \{[^}]*right: 2px", style)
    assert ".plane-zero-line.is-low span" in style and ".axis-target-line.is-low span" in style
    assert ".sym { text-transform: none; }" in style
