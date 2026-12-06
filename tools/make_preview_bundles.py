#!/usr/bin/env python3
"""Generate or verify deterministic offline preview bundles for all 8 arms.

Every bundle is an offline harness self-test with the mock answer fixture:
no live service, key, Docker or network is used. Answers are deliberately not
published because the mock fixture reads the public answer key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.config import Config  # noqa: E402
from harness.cost import Usage, usage_cost  # noqa: E402
from harness.runner import run  # noqa: E402

CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"
RUBRIC = ROOT / "data/memory-lifecycle-2026-11-22/rubric.json"
BUNDLES = ROOT / "results/preview-v0.2"
NOTES = "offline harness self-test; not an accuracy or live result"
BANNER = "Adapter preview, offline self-test, not a live result, not a leaderboard."

ARMS: list[dict[str, Any]] = [
    {
        "adapter": "raw_history",
        "service_version": None,
        "license": "Apache-2.0 (harness code)",
        "mock_key": None,
        "coi": "None declared.",
    },
    {
        "adapter": "mem0",
        "service_version": "2.2.1",
        "license": "Apache-2.0 (Mem0 OSS service)",
        "mock_key": "MEMROI_MEM0_MOCK",
        "coi": "None declared.",
    },
    {
        "adapter": "reme",
        "service_version": "0.4.2.3",
        "license": "Apache-2.0",
        "mock_key": "MEMROI_REME_MOCK",
        "coi": "None declared.",
    },
    {
        "adapter": "cognee",
        "service_version": "1.6.10",
        "license": "Apache-2.0",
        "mock_key": "MEMROI_COGNEE_MOCK",
        "coi": "None declared.",
    },
    {
        "adapter": "hindsight",
        "service_version": "1.2.3",
        "license": "MIT",
        "mock_key": "MEMROI_HINDSIGHT_MOCK",
        "coi": "None declared.",
    },
    {
        "adapter": "supermemory_local",
        "service_version": "0.0.9",
        "license": (
            "Public repository MIT; server binary proprietary/lite, SPDX "
            "unverified, 10k-document limit"
        ),
        "mock_key": "MEMROI_SUPERMEMORY_MOCK",
        "coi": "None declared.",
    },
    {
        "adapter": "claude_mem",
        "service_version": "16.0.4",
        "license": "Apache-2.0",
        "mock_key": "MEMROI_CLAUDE_MEM_MOCK",
        "coi": "No public COI statement found; unverified.",
    },
    {
        "adapter": "ledgermind",
        "service_version": "5.0.0",
        "license": (
            "BUSL-1.1 (local/); Apache-2.0 (protocol/integrations/cloud); closed Core"
        ),
        "mock_key": "MEMROI_LEDGERMIND_MOCK",
        "coi": (
            "The project owner also maintains LedgerMind; the adapter is one "
            "arm among equals and no live run is included."
        ),
    },
]

CYRILLIC = re.compile(r"[\u0400-\u04FF]")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.00000001")))


def _run(arm: dict[str, Any]) -> dict[str, Any]:
    saved = dict(os.environ)
    try:
        for key in list(os.environ):
            if key.startswith("MEMROI_") or key == "CLAUDE_MEM_WORKER_PORT":
                del os.environ[key]
        if arm["mock_key"]:
            os.environ[arm["mock_key"]] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            return run(
                CORPUS,
                RUBRIC,
                arm["adapter"],
                Path(tmp) / "report.json",
                config=Config.from_env(),
                provider_name="mock",
                record_usage=True,
            )
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _submission(arm: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    manifest = report["manifest"]
    cost = report["cost"]
    deviations = list(manifest["deviations"])
    if "offline_mock_provider" not in deviations:
        deviations.append("offline_mock_provider")
    return {
        "schema_version": 2,
        "protocol": "memroi-0.2",
        "result_status": "self_test",
        "self_test": True,
        "notes": NOTES,
        "adapter": arm["adapter"],
        "adapter_version": manifest["adapter_version"],
        "service_version": arm["service_version"],
        "adapter_mode": manifest["adapter_mode"],
        "parity_status": "non-parity",
        "deviations": deviations,
        "limits": manifest["limits"],
        "corpus_sha256": _sha256(CORPUS),
        "rubric_sha256": _sha256(RUBRIC),
        "provider": "mock",
        "prompt_hash": manifest["prompt_hash"],
        "prompt_hash_kind": manifest["prompt_hash_kind"],
        "top_k": 8,
        "max_attempts": 1,
        "metering_point": "provider_boundary",
        "cost_scope": cost["cost_scope"],
        "memory_cost_status": cost["memory_cost_status"],
        "memory_usage": cost["memory_usage"],
        "memory_cost_usd": cost["memory_cost_usd"],
        "license": arm["license"],
        "coi": arm["coi"],
    }


def _readme(arm: dict[str, Any], submission: dict[str, Any]) -> str:
    adapter = arm["adapter"]
    mock = arm["mock_key"]
    command = (
        f"{mock}=1 python harness/runner.py \\\n"
        "  --corpus data/memory-lifecycle-2026-11-22/corpus.json \\\n"
        "  --rubric data/memory-lifecycle-2026-11-22/rubric.json \\\n"
        f"  --adapter {adapter} --output /tmp/memroi-{adapter}-preview.json"
    )
    if not mock:
        command = (
            "python harness/runner.py \\\n"
            "  --corpus data/memory-lifecycle-2026-11-22/corpus.json \\\n"
            "  --rubric data/memory-lifecycle-2026-11-22/rubric.json \\\n"
            f"  --adapter {adapter} --output /tmp/memroi-{adapter}-preview.json"
        )
    deviations = "\n".join(f"- `{item}`" for item in submission["deviations"])
    return (
        f"# Adapter preview: {adapter}\n\n"
        f"**{BANNER}**\n\n"
        f"- Adapter version: `{submission['adapter_version']}`; service version: "
        f"`{submission['service_version']}`.\n"
        f"- License: {submission['license']}.\n"
        f"- Mode: `{submission['adapter_mode']}`; parity: "
        f"`{submission['parity_status']}`; result status: "
        f"`{submission['result_status']}`.\n"
        f"- Cost: `{submission['cost_scope']}`; memory "
        f"`{submission['memory_cost_status']}`; USD computed by the harness "
        f"from metered usage.\n"
        f"- Conflict of interest: {submission['coi']}\n\n"
        f"Declared deviations:\n\n{deviations}\n\n"
        "Reproduce from the repository root (Python 3.10+, standard library "
        "only):\n\n"
        f"```bash\n{command}\npython tools/make_preview_bundles.py --check\n```\n\n"
        "The 24/24 outcome is an offline harness self-test with a mock answer "
        "fixture. It is **not** adapter accuracy, a live service result, a "
        "submission or a leaderboard entry. Probe answers are not published. "
        "No service image, key, Docker daemon or network was used.\n"
    )


def _generate() -> None:
    BUNDLES.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        report = _run(arm)
        submission = _submission(arm, report)
        directory = BUNDLES / arm["adapter"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "submission.json").write_text(_dump(submission), encoding="utf-8")

        records = report["records"]
        results = [
            {
                "probe_id": record["probe_id"],
                "verdict": record["verdict"],
                "context_items": record["context_items"],
                "usage": record["usage"],
            }
            for record in records
        ]
        (directory / "results.json").write_text(_dump(results), encoding="utf-8")

        ledger_lines = []
        for record in records:
            usage_data = dict(record["usage"])
            usage_data["failed_calls"] = usage_data.pop("failed_billed_calls", 0)
            usage_data.pop("total_tokens", None)
            usage = Usage(
                **{
                    key: value
                    for key, value in usage_data.items()
                    if key in Usage.__dataclass_fields__
                }
            )
            ledger_lines.append(
                json.dumps(
                    {
                        "probe_id": record["probe_id"],
                        "usage": record["usage"],
                        "agent_cost_usd": _money(usage_cost(usage)),
                        "memory_cost_status": submission["memory_cost_status"],
                        "memory_cost_usd": submission["memory_cost_usd"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        (directory / "cost-ledger.jsonl").write_text(
            "\n".join(ledger_lines) + "\n", encoding="utf-8"
        )
        (directory / "README.md").write_text(_readme(arm, submission), encoding="utf-8")

        paths = {
            "data/memory-lifecycle-2026-11-22/corpus.json": CORPUS,
            "data/memory-lifecycle-2026-11-22/rubric.json": RUBRIC,
            f"results/preview-v0.2/{arm['adapter']}/results.json": directory
            / "results.json",
            f"results/preview-v0.2/{arm['adapter']}/submission.json": directory
            / "submission.json",
        }
        (directory / "hashes.sha256").write_text(
            "".join(
                f"{_sha256(path)}  {name}\n" for name, path in sorted(paths.items())
            ),
            encoding="utf-8",
        )
    print(f"generated {len(ARMS)} preview bundles in {BUNDLES.relative_to(ROOT)}")


def _check() -> None:
    for arm in ARMS:
        directory = BUNDLES / arm["adapter"]
        submission = json.loads(
            (directory / "submission.json").read_text(encoding="utf-8")
        )
        expected_mode = "live" if arm["adapter"] == "raw_history" else "fallback"
        assert submission["schema_version"] == 2, arm["adapter"]
        assert submission["protocol"] == "memroi-0.2", arm["adapter"]
        assert submission["result_status"] == "self_test", arm["adapter"]
        assert submission["self_test"] is True, arm["adapter"]
        assert submission["adapter"] == arm["adapter"], arm["adapter"]
        expected_version = (
            "0.1.0"
            if arm["adapter"] in {"raw_history", "mem0"}
            else arm["service_version"]
        )
        assert submission["adapter_version"] == expected_version, arm["adapter"]
        assert submission["service_version"] == arm["service_version"], arm["adapter"]
        assert submission["adapter_mode"] == expected_mode, arm["adapter"]
        assert submission["parity_status"] == "non-parity", arm["adapter"]
        assert submission["notes"] == NOTES, arm["adapter"]
        assert submission["provider"] == "mock", arm["adapter"]
        assert submission["prompt_hash_kind"] == "none", arm["adapter"]
        assert submission["cost_scope"] == "agent_only", arm["adapter"]
        assert submission["memory_cost_status"] == (
            "not_applicable" if arm["adapter"] == "raw_history" else "unmetered"
        ), arm["adapter"]
        assert submission["deviations"], arm["adapter"]
        assert "offline_mock_provider" in submission["deviations"], arm["adapter"]
        assert submission["corpus_sha256"] == _sha256(CORPUS), arm["adapter"]
        assert submission["rubric_sha256"] == _sha256(RUBRIC), arm["adapter"]

        results = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        assert len(results) == 24, arm["adapter"]
        assert all("answer" not in record for record in results), arm["adapter"]
        assert all(
            {"probe_id", "verdict", "context_items", "usage"} <= set(record)
            for record in results
        ), arm["adapter"]

        ledger = [
            json.loads(line)
            for line in (directory / "cost-ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        assert len(ledger) == 24, arm["adapter"]
        assert [line["probe_id"] for line in ledger] == [
            record["probe_id"] for record in results
        ], arm["adapter"]

        readme = (directory / "README.md").read_text(encoding="utf-8")
        assert BANNER in readme, arm["adapter"]
        assert not CYRILLIC.search(readme), arm["adapter"]

        for line in (
            (directory / "hashes.sha256").read_text(encoding="utf-8").splitlines()
        ):
            digest, name = line.split("  ", 1)
            assert digest == _sha256(ROOT / name), (arm["adapter"], name)
    print(f"check: {len(ARMS)} preview bundles OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify labels, shapes and hashes"
    )
    args = parser.parse_args()
    if args.check:
        _check()
    else:
        _generate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
