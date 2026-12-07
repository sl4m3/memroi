"""Unified single-command CLI for MemROI.

Supports one-command configuration (``memroi init``), single or multi-adapter
runs with inline provider/budget flags or ``.env.memroi`` defaults
(``memroi run``), environment diagnostics (``memroi doctor``), the service
metering proxy (``memroi proxy``), and offline integrity checks
(``memroi verify``). Standard library only.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .bundle_verify import discover_bundles, verify_bundle
from .compare import compare_bundles, write_comparison_report
from .config import Config
from .judge import SemanticJudge, rescore_bundle
from .providers import OpenAICompatibleProvider
from .proxy import ServiceMeteringProxy, UpstreamConfig
from .runner import run as run_benchmark
from .spec import load_experiment_spec
from .station import run_experiment

ROOT = Path(__file__).resolve().parents[1]

SUITES: dict[str, tuple[Path, Path]] = {
    "mini": (
        ROOT / "examples/mini-15-rounds/corpus.json",
        ROOT / "examples/mini-15-rounds/rubric.json",
    ),
    "real": (
        ROOT / "data/memory-lifecycle-2026-11-22/corpus.json",
        ROOT / "data/memory-lifecycle-2026-11-22/rubric.json",
    ),
}

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta/muse-ember",
        "default_key_env": "OPENROUTER_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "default_key_env": "OPENAI_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "llama3.1",
        "default_key_env": "",
    },
}


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a dotenv-style ``KEY=VALUE`` file without mutating ``os.environ``."""
    if not path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        loaded[key] = value
    return loaded


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    reply = input(f"{label}{suffix}: ").strip()
    return reply if reply else default


def _format_env_line(key: str, value: str) -> str:
    safe = value.replace('"', '\\"')
    if any(ch in value for ch in (" ", "#", "'", '"')):
        return f'{key}="{safe}"'
    return f"{key}={value}"


def _cmd_init(args: argparse.Namespace) -> int:
    config_path = Path(args.config_file)
    interactive = not args.non_interactive

    if interactive:
        preset = args.preset or _prompt(
            "Provider preset (openrouter/openai/ollama/custom)", "openrouter"
        ).lower()
        if preset not in (*PROVIDER_PRESETS, "custom"):
            raise ValueError(f"unsupported preset: {preset}")
        preset_cfg = PROVIDER_PRESETS.get(preset, {})
        base_url = args.base_url or _prompt(
            "OpenAI-compatible base URL", preset_cfg.get("base_url", "")
        )
        model = args.model or _prompt(
            "Agent model", preset_cfg.get("default_model", "")
        )
        api_key = args.api_key
        api_key_env = args.api_key_env or ""
        if api_key is None:
            entered = getpass.getpass(
                "API key (leave blank to read from env var at runtime): "
            ).strip()
            if entered:
                api_key = entered
        if not api_key and not api_key_env:
            default_env = preset_cfg.get("default_key_env", "")
            api_key_env = _prompt("API key env var name", default_env)
        budget = args.budget if args.budget is not None else _prompt("Budget cap (USD)", "0.10")
        adapter = args.adapter or _prompt("Default adapter(s)", "raw_history")
    else:
        preset = args.preset or ("custom" if args.base_url else "openrouter")
        preset_cfg = PROVIDER_PRESETS.get(preset, {})
        base_url = args.base_url or preset_cfg.get("base_url", "")
        model = args.model or preset_cfg.get("default_model", "")
        api_key = args.api_key
        api_key_env = args.api_key_env or (
            "" if api_key else preset_cfg.get("default_key_env", "")
        )
        budget = args.budget or ""
        adapter = args.adapter or "raw_history"

    provider = "openai_compatible" if (base_url or model) else "mock"
    lines = [
        "# MemROI local configuration (generated by memroi init; never commit)",
        _format_env_line("MEMROI_PROVIDER", provider),
    ]
    if base_url:
        lines.append(_format_env_line("MEMROI_AGENT_BASE_URL", base_url))
    if model:
        lines.append(_format_env_line("MEMROI_AGENT_MODEL", model))
    if api_key:
        lines.append(_format_env_line("MEMROI_AGENT_API_KEY", api_key))
    elif api_key_env:
        lines.append(_format_env_line("MEMROI_AGENT_API_KEY_ENV", api_key_env))
    if budget:
        lines.append(_format_env_line("MEMROI_BUDGET_USD", str(budget)))
    if adapter:
        lines.append(_format_env_line("MEMROI_DEFAULT_ADAPTER", adapter))

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(config_path, 0o600)
    print(f"Wrote {config_path} (mode 0600)")
    return 0


def _resolve_suite(args: argparse.Namespace) -> tuple[str, Path, Path]:
    if args.corpus or args.rubric:
        if not (args.corpus and args.rubric):
            raise ValueError("--corpus and --rubric must be provided together")
        return "custom", Path(args.corpus), Path(args.rubric)
    corpus_path, rubric_path = SUITES[args.suite]
    return args.suite, corpus_path, rubric_path


def _cmd_run(args: argparse.Namespace) -> int:
    env_file = load_env_file(Path(args.config_file))
    merged_env = {**env_file, **os.environ}
    preset = PROVIDER_PRESETS.get(args.preset, {}) if args.preset else {}

    if args.provider:
        provider = args.provider
    elif args.preset or args.base_url:
        provider = "openai_compatible"
    elif "MEMROI_PROVIDER" in merged_env:
        provider = merged_env["MEMROI_PROVIDER"]
    elif args.model:
        provider = "openai_compatible"
    else:
        provider = "mock"

    base_url = (
        args.base_url
        or os.environ.get("MEMROI_AGENT_BASE_URL")
        or env_file.get("MEMROI_AGENT_BASE_URL")
        or preset.get("base_url")
    )
    model = (
        args.model
        or os.environ.get("MEMROI_AGENT_MODEL")
        or env_file.get("MEMROI_AGENT_MODEL")
        or preset.get("default_model")
    )
    key_env = (
        args.api_key_env
        or os.environ.get("MEMROI_AGENT_API_KEY_ENV")
        or env_file.get("MEMROI_AGENT_API_KEY_ENV")
        or preset.get("default_key_env")
    )
    api_key = (
        args.api_key
        or os.environ.get("MEMROI_AGENT_API_KEY")
        or env_file.get("MEMROI_AGENT_API_KEY")
        or (merged_env.get(key_env) if key_env else None)
    )
    budget_raw = (
        args.budget
        or os.environ.get("MEMROI_BUDGET_USD")
        or env_file.get("MEMROI_BUDGET_USD")
    )
    budget: Decimal | None = None
    if budget_raw:
        try:
            budget = Decimal(str(budget_raw))
        except InvalidOperation as exc:
            raise ValueError("budget must be a decimal number") from exc

    top_k = (
        args.top_k
        if args.top_k is not None
        else int(merged_env.get("MEMROI_TOP_K", 8))
    )
    timeout_s = (
        args.timeout
        if args.timeout is not None
        else float(merged_env.get("MEMROI_TIMEOUT_S", 30.0))
    )
    reasoning_effort = (
        args.reasoning_effort
        or os.environ.get("MEMROI_REASONING_EFFORT")
        or env_file.get("MEMROI_REASONING_EFFORT")
        or None
    )

    suite_label, corpus_path, rubric_path = _resolve_suite(args)
    adapter_raw = args.adapter or merged_env.get("MEMROI_DEFAULT_ADAPTER") or "raw_history"
    adapters = [item.strip() for item in adapter_raw.split(",") if item.strip()]
    if not adapters:
        raise ValueError("at least one adapter is required")

    saved_env = dict(os.environ)
    for key, value in env_file.items():
        os.environ.setdefault(key, value)

    proxy: ServiceMeteringProxy | None = None
    try:
        if args.with_proxy:
            if not base_url:
                raise ValueError("--with-proxy requires an upstream --base-url or --preset")
            proxy = ServiceMeteringProxy(
                chat_upstream=UpstreamConfig(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    timeout_s=max(timeout_s, 120.0),
                )
            )
            proxy_url = proxy.start()
            print(f"ServiceMeteringProxy listening at {proxy_url}")

        base_cfg = Config.from_env()
        cfg = Config(
            top_k=top_k,
            max_attempts=base_cfg.max_attempts,
            timeout_s=timeout_s,
            budget_usd=budget,
            provider=provider,
            mem0_base_url=base_cfg.mem0_base_url,
            mem0_api_key=base_cfg.mem0_api_key,
            mem0_mock=base_cfg.mem0_mock,
            agent_base_url=base_url,
            agent_model=model,
            agent_api_key=api_key,
            reasoning_effort=reasoning_effort,
            ledger_path=base_cfg.ledger_path,
        )

        rows: list[dict[str, Any]] = []
        for adapter_name in adapters:
            if len(adapters) == 1:
                if args.output is not None:
                    out_path = (
                        args.output / f"{suite_label}-{adapter_name}.json"
                        if args.output.is_dir()
                        else args.output
                    )
                else:
                    out_path = ROOT / "out" / f"{suite_label}-{adapter_name}.json"
            else:
                out_dir = args.output or (ROOT / "out")
                out_path = out_dir / f"{suite_label}-{adapter_name}.json"

            report = run_benchmark(
                corpus_path,
                rubric_path,
                adapter_name,
                out_path,
                config=cfg,
                provider_name=provider,
                memory_proxy=proxy,
            )
            cost = report["cost"]
            rows.append(
                {
                    "adapter": adapter_name,
                    "passed": report["summary"]["passed"],
                    "total": len(report["records"]),
                    "agent_usd": cost["total_usd"],
                    "memory_usd": cost["memory_cost_usd"],
                    "scope": cost["cost_scope"],
                    "amp": cost["token_amplification_vs_raw_history"],
                    "output": str(out_path),
                }
            )
    finally:
        if proxy is not None:
            proxy.stop()
        os.environ.clear()
        os.environ.update(saved_env)

    print("")
    print(
        f"{'Adapter':<18} {'Passed':<9} {'Agent USD':<12} {'Memory USD':<12} "
        f"{'Scope':<14} {'Amplification'}"
    )
    print("-" * 80)
    for row in rows:
        mem_str = "n/a" if row["memory_usd"] is None else f"${row['memory_usd']:.6f}"
        print(
            f"{row['adapter']:<18} {row['passed']}/{row['total']:<6} "
            f"${row['agent_usd']:<11.6f} {mem_str:<12} "
            f"{row['scope']:<14} {row['amp']}"
        )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    config_path = Path(args.config_file)
    env_file = load_env_file(config_path)
    merged = {**env_file, **os.environ}
    py_ok = sys.version_info >= (3, 10)
    mini_ok = all(p.is_file() for p in SUITES["mini"])
    real_ok = all(p.is_file() for p in SUITES["real"])

    key_env = merged.get("MEMROI_AGENT_API_KEY_ENV", "")
    has_key = bool(
        merged.get("MEMROI_AGENT_API_KEY")
        or (key_env and merged.get(key_env))
    )

    print(f"python: {sys.version.split()[0]} ({'ok' if py_ok else 'requires >=3.10'})")
    print(f"mini_corpus: {'ok' if mini_ok else 'missing'}")
    print(f"real_corpus: {'ok' if real_ok else 'missing'}")
    print(f"config_file: {config_path} ({'present' if config_path.is_file() else 'absent'})")
    print(f"provider: {merged.get('MEMROI_PROVIDER', 'mock')}")
    print(f"agent_base_url: {merged.get('MEMROI_AGENT_BASE_URL') or 'unset'}")
    print(f"agent_model: {merged.get('MEMROI_AGENT_MODEL') or 'unset'}")
    print(f"agent_api_key: {'set' if has_key else 'unset'}")
    print(f"budget_usd: {merged.get('MEMROI_BUDGET_USD') or 'unset'}")

    return 0 if (py_ok and mini_ok and real_ok) else 1


def _cmd_proxy(rest: list[str]) -> int:
    from .proxy import main as proxy_main

    saved_argv = list(sys.argv)
    try:
        sys.argv = ["memroi-proxy", *rest]
        return proxy_main()
    finally:
        sys.argv = saved_argv


def _cmd_verify() -> int:
    checks = [
        ("redaction", [sys.executable, str(ROOT / "tools/redact_corpus.py"), "--check"]),
        ("preview_bundles", [sys.executable, str(ROOT / "tools/make_preview_bundles.py"), "--check"]),
        ("pilot_archive", [sys.executable, str(ROOT / "results/pilot-2026-11-22/verify.py")]),
    ]
    for name, cmd in checks:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            print(f"verify failed at step: {name}", file=sys.stderr)
            return proc.returncode
    return 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    spec = load_experiment_spec(Path(args.spec))
    result = run_experiment(spec, Path(args.output), resume=bool(args.resume))
    print("")
    print(
        f"{'Adapter':<18} {'Probes':<9} {'Fields':<9} {'Model USD':<12} "
        f"{'Ref USD':<12} {'Scope':<14} {'Repairs'}"
    )
    print("-" * 86)
    for arm in result["arms"]:
        costs = arm["costs"]
        repairs = arm["error_taxonomy"]["protocol_repairs"]
        print(
            f"{arm['adapter']:<18} "
            f"{arm['probes_passed']}/{arm['probes_total']:<6} "
            f"{arm['fields_correct']}/{arm['fields_total']:<6} "
            f"${costs['model_priced_usd']['total']:<11.6f} "
            f"${costs['reference_usd']['total']:<11.6f} "
            f"{costs['cost_scope']:<14} {repairs}"
        )
    return 0


def _cmd_verify_bundle(args: argparse.Namespace) -> int:
    bundles = discover_bundles(args.paths)
    if not bundles:
        print("no MemROI v0.3 bundles found", file=sys.stderr)
        return 1
    results = [
        verify_bundle(path, check_corpus=not args.no_corpus_check)
        for path in bundles
    ]
    all_ok = all(item.ok for item in results)
    if args.json:
        payload = {
            "ok": all_ok,
            "bundles": [item.to_dict() for item in results],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if all_ok else 1

    for item in results:
        status = "PASS" if item.ok else "FAIL"
        print(f"[{status}] {item.adapter} ({item.bundle_dir})")
        for chk in item.checks:
            mark = "ok" if chk.ok else "FAIL"
            print(f"  {mark:<4} {chk.name}: {chk.detail}")
    return 0 if all_ok else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    bundles = discover_bundles(args.paths)
    if not bundles:
        print("no MemROI v0.3 bundles found", file=sys.stderr)
        return 1
    verify = not args.no_verify
    if args.output is not None:
        comparison = write_comparison_report(bundles, args.output, verify=verify)
    else:
        comparison = compare_bundles(bundles, verify=verify)

    if args.json:
        print(json.dumps(comparison, ensure_ascii=False, indent=2))
        return 0

    parity = comparison["parity_check"]
    print(f"Cross-arm parity: {'PASS' if parity['consistent'] else 'MISMATCH'}")
    for mismatch in parity.get("mismatches", []):
        print(f"  ! {mismatch}")
    print("")
    print(
        f"{'Adapter':<18} {'Probes':<10} {'Fields':<10} {'Model USD':<12} "
        f"{'Actual USD':<12} {'Scope':<13} {'Verified'}"
    )
    print("-" * 88)
    for arm in comparison["arms"]:
        actual = (
            f"${arm['actual_provider_usd']:.6f}"
            if arm.get("actual_provider_usd") is not None
            else "-"
        )
        ver = (
            "PASS"
            if arm.get("verified") is True
            else ("FAIL" if arm.get("verified") is False else "skipped")
        )
        print(
            f"{arm['adapter']:<18} "
            f"{arm['probes_passed']}/{arm['probes_total']:<7} "
            f"{arm['fields_correct']}/{arm['fields_total']:<7} "
            f"${arm['model_total_usd']:<11.6f} "
            f"{actual:<12} "
            f"{(arm.get('cost_scope') or '-'):<13} {ver}"
        )
    if args.output is not None:
        print(f"\nReport written to {args.output}")
    return 0


def _scaffold_template(adapter_name: str, class_name: str) -> str:
    return f'''"""Custom MemROI adapter template for {adapter_name}."""

from __future__ import annotations

import uuid
from typing import Any


class {class_name}:
    """Custom memory adapter implementing the MemROI Adapter protocol."""

    name = "{adapter_name}"
    version = "0.1.0"
    license = "Apache-2.0"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        mode: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or "http://127.0.0.1:8000").rstrip("/")
        self.api_key = api_key
        self.mode = "live" if (mode or "fallback") == "live" else "fallback"
        self.timeout_s = float(timeout_s)
        self._store: dict[str, list[str]] = {{}}
        self.namespace = ""
        self.reset()

    @property
    def deviations(self) -> list[str]:
        return ["fallback_retrieval"] if self.mode != "live" else []

    @property
    def limits(self) -> dict[str, Any]:
        return {{"top_k": 8}}

    def reset(self) -> None:
        self.namespace = f"{adapter_name}-{{uuid.uuid4().hex[:12]}}"
        self._store = {{}}

    def ingest(self, events: list[dict[str, Any]]) -> None:
        # TODO: replace fallback branch with HTTP call to your memory ingest endpoint.
        self._store.setdefault(self.namespace, []).extend(
            str(event.get("content", "")) for event in events
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        # TODO: replace fallback branch with HTTP call to your memory retrieve endpoint.
        stored = self._store.get(self.namespace, [])
        terms = {{t for t in query.lower().split() if len(t) > 3}}
        scored = [
            (sum(t in item.lower() for t in terms), idx, item)
            for idx, item in enumerate(stored)
        ]
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [item for _, _, item in scored[: max(0, top_k)]]

    def healthcheck(self) -> bool:
        return True

    def drain_usage(self) -> None:
        return None

    def close(self) -> None:
        self._store.clear()
'''


def _cmd_scaffold_adapter(args: argparse.Namespace) -> int:
    import re

    raw_name = re.sub(r"[^A-Za-z0-9_]+", "_", args.name.strip()).strip("_").lower()
    if not raw_name:
        raise ValueError("adapter name must contain alphanumeric characters")
    class_name = "".join(part.capitalize() for part in raw_name.split("_") if part) + "Adapter"
    dest = Path(args.output) if args.output is not None else Path(f"{raw_name}_adapter.py")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(_scaffold_template(raw_name, class_name), encoding="utf-8")
    print(f"Created custom adapter template: {dest}")
    print(f'Use in ExperimentSpec arms as: "adapter": "{dest.resolve()}:{class_name}"')
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    bundles = discover_bundles(args.paths)
    if not bundles:
        print("no MemROI v0.3 bundles found", file=sys.stderr)
        return 1
    for bundle_dir in bundles:
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        llm = (manifest.get("spec") or {}).get("agent_llm") or {}
        if llm.get("provider") == "mock":
            raise ValueError(f"cannot run LLM rescore on mock bundle: {bundle_dir}")
        api_key_env = llm.get("api_key_env")
        api_key = os.environ.get(api_key_env) if api_key_env else None
        provider = OpenAICompatibleProvider(
            base_url=str(llm.get("base_url") or ""),
            model=str(llm.get("model") or ""),
            api_key=api_key,
            timeout_s=float(llm.get("timeout_s") or 120.0),
            use_response_format=llm.get("structured_output_mode", "auto") != "prompt_only",
            reasoning_effort=(
                "minimal" if llm.get("reasoning_effort") else None
            ),
            temperature=0.0,
            route=llm.get("route"),
            allow_fallbacks=bool(llm.get("allow_fallbacks", False)),
            max_retries=6,
        )
        try:
            judge = SemanticJudge(provider, model_label=str(llm.get("model") or ""))
            summary = rescore_bundle(bundle_dir, judge)
        finally:
            provider.close()
        print(
            f"[RESCORED] {summary['adapter']}: "
            f"probes {summary['old_probes_passed']}/{summary['probes_total']} -> "
            f"{summary['new_probes_passed']}/{summary['probes_total']}, "
            f"fields {summary['old_fields_correct']}/{summary['fields_total']} -> "
            f"{summary['new_fields_correct']}/{summary['fields_total']}"
        )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import time
    import webbrowser
    from .ui import MemROIWebUI

    ui = MemROIWebUI(
        host=args.host,
        port=args.port,
        output_root=args.output,
        extra_dirs=args.results_dir or (),
    )
    url = ui.start()
    print(f"MemROI workstation listening at {url}")
    if args.open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down MemROI workstation.")
    finally:
        ui.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memroi",
        description="MemROI unified benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init", help="Create .env.memroi interactively or via flags")
    init_p.add_argument("--config-file", default=".env.memroi")
    init_p.add_argument(
        "--preset", choices=("openrouter", "openai", "ollama", "custom"), default=None
    )
    init_p.add_argument("--base-url", default=None)
    init_p.add_argument("--model", default=None)
    init_p.add_argument("--api-key", default=None)
    init_p.add_argument("--api-key-env", default=None)
    init_p.add_argument("--budget", default=None)
    init_p.add_argument("--adapter", default=None)
    init_p.add_argument("--non-interactive", action="store_true")

    run_p = sub.add_parser("run", help="Run one or more adapters with one command")
    run_p.add_argument("--config-file", default=".env.memroi")
    run_p.add_argument("--suite", choices=("mini", "real"), default="mini")
    run_p.add_argument("--corpus", type=Path, default=None)
    run_p.add_argument("--rubric", type=Path, default=None)
    run_p.add_argument("--adapter", default=None, help="Adapter or comma-separated list")
    run_p.add_argument("--provider", choices=("mock", "openai_compatible"), default=None)
    run_p.add_argument("--preset", choices=("openrouter", "openai", "ollama"), default=None)
    run_p.add_argument("--base-url", default=None)
    run_p.add_argument("--model", default=None)
    run_p.add_argument("--api-key", default=None)
    run_p.add_argument("--api-key-env", default=None)
    run_p.add_argument("--budget", default=None)
    run_p.add_argument("--top-k", type=int, default=None)
    run_p.add_argument("--timeout", type=float, default=None)
    run_p.add_argument("--reasoning-effort", default=None)
    run_p.add_argument("--output", type=Path, default=None)
    run_p.add_argument("--with-proxy", action="store_true")

    doc_p = sub.add_parser("doctor", help="Check Python, corpora, and active settings")
    doc_p.add_argument("--config-file", default=".env.memroi")

    sub.add_parser("proxy", help="Start the loopback ServiceMeteringProxy")
    sub.add_parser("verify", help="Run offline corpus, bundle, and archive checks")
    exp_p = sub.add_parser("experiment", help="Run a declarative ExperimentSpec JSON")
    exp_p.add_argument("spec", type=Path, help="Path to experiment JSON spec")
    exp_p.add_argument("--output", type=Path, default=ROOT / "out")
    exp_p.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted runs from scenario checkpoints without re-running completed scenarios",
    )

    vb_p = sub.add_parser(
        "verify-bundle",
        help="Independently verify one or more memroi-0.3 result bundles",
    )
    vb_p.add_argument("paths", nargs="+", type=Path, help="Bundle or parent directories")
    vb_p.add_argument("--no-corpus-check", action="store_true")
    vb_p.add_argument("--json", action="store_true")

    cmp_p = sub.add_parser(
        "compare",
        help="Compare memroi-0.3 bundles and render Markdown + SVG reports",
    )
    cmp_p.add_argument("paths", nargs="+", type=Path, help="Bundle or parent directories")
    cmp_p.add_argument("--output", type=Path, default=None)
    cmp_p.add_argument("--no-verify", action="store_true")
    cmp_p.add_argument("--json", action="store_true")

    ui_p = sub.add_parser(
        "ui",
        help="Launch the local browser GUI for building specs, running, and charting",
    )
    ui_p.add_argument("--host", default="127.0.0.1")
    ui_p.add_argument("--port", type=int, default=8787)
    ui_p.add_argument("--output", type=Path, default=ROOT / "out")
    ui_p.add_argument(
        "--results-dir",
        action="append",
        type=Path,
        default=None,
        help="Additional bundle directories to preload in Results & Charts",
    )
    ui_p.add_argument("--open", action="store_true", help="Open browser automatically")

    sc_p = sub.add_parser(
        "scaffold-adapter",
        help="Generate a standalone Python adapter template usable without forking MemROI",
    )
    sc_p.add_argument("name", help="Short identifier for your memory system (e.g. my_memory)")
    sc_p.add_argument("--output", type=Path, default=None, help="Target Python file path")

    rs_p = sub.add_parser(
        "rescore",
        help="Re-evaluate existing memroi-0.3 bundles using the hybrid exact + LLM SemanticJudge",
    )
    rs_p.add_argument("paths", nargs="+", type=Path, help="Bundle or parent directories")
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "proxy":
        return _cmd_proxy(raw[1:])

    parser = build_parser()
    args = parser.parse_args(raw)
    if args.command == "init":
        return _cmd_init(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "verify":
        return _cmd_verify()
    if args.command == "experiment":
        return _cmd_experiment(args)
    if args.command == "verify-bundle":
        return _cmd_verify_bundle(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "ui":
        return _cmd_ui(args)
    if args.command == "scaffold-adapter":
        return _cmd_scaffold_adapter(args)
    if args.command == "rescore":
        return _cmd_rescore(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
