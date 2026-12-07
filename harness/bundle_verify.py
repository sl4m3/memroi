"""Independent verification of MemROI scientific station experiment bundles.

Checks structural completeness, schema/protocol version, spec and corpus/rubric
SHA-256 digests, recomputed probe counts/error taxonomy/agent token totals from
``probes.jsonl``, metering/billing consistency, and secret redaction. Standard
library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .schema import digest

ROOT = Path(__file__).resolve().parents[1]

BUILTIN_SUITE_FILES: tuple[tuple[str, Path, Path], ...] = (
    (
        "mini",
        ROOT / "examples/mini-15-rounds/corpus.json",
        ROOT / "examples/mini-15-rounds/rubric.json",
    ),
    (
        "real",
        ROOT / "data/memory-lifecycle-2026-11-22/corpus.json",
        ROOT / "data/memory-lifecycle-2026-11-22/rubric.json",
    ),
)

_SECRET_VALUE_RE = re.compile(
    r"(sk-or-v1-[A-Za-z0-9_-]{8,}|sk-proj-[A-Za-z0-9_-]{8,}|sk-ant-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]{16,})"
)
_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*_(?:KEY|TOKEN)$")
_SUSPECT_SECRET_KEYS = frozenset({"api_key", "token", "secret", "password"})


@dataclass(frozen=True)
class CheckResult:
    """Result of one independent bundle verification check."""

    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass(frozen=True)
class BundleVerificationResult:
    """Full verification verdict for one arm bundle directory."""

    bundle_dir: Path
    adapter: str
    checks: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "adapter": self.adapter,
            "ok": self.ok,
            "checks": [c.to_dict() for c in self.checks],
        }


def discover_bundles(paths: Sequence[Path]) -> list[Path]:
    """Discover arm bundle directories (containing ``manifest.json`` & ``metrics.json``)."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            found.append(resolved)

    for raw_path in paths:
        target = Path(raw_path)
        if not target.is_dir():
            continue
        if (target / "manifest.json").is_file() and (target / "metrics.json").is_file():
            _add(target)
            continue
        resolved_target = target.resolve()
        for manifest_path in sorted(target.rglob("manifest.json")):
            parent = manifest_path.parent.resolve()
            if not (parent / "metrics.json").is_file():
                continue
            # Skip nested rep-k bundles when an outer aggregated arm bundle exists.
            anc = parent.parent
            nested_under_bundle = False
            while anc != resolved_target and resolved_target in anc.parents:
                if (anc / "manifest.json").is_file() and (anc / "metrics.json").is_file():
                    nested_under_bundle = True
                    break
                anc = anc.parent
            if not nested_under_bundle:
                _add(parent)
    return found


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _builtin_hash_lookup() -> tuple[dict[str, str], dict[str, str]]:
    corpus_hashes: dict[str, str] = {}
    rubric_hashes: dict[str, str] = {}
    for label, c_path, r_path in BUILTIN_SUITE_FILES:
        if c_path.is_file():
            corpus_hashes[_sha256_file(c_path)] = label
        if r_path.is_file():
            rubric_hashes[_sha256_file(r_path)] = label
    return corpus_hashes, rubric_hashes


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"{path.name}:{idx} is not a JSON object")
        records.append(parsed)
    return records


def _scan_secret_leaks(obj: Any, location: str, findings: list[str]) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            key_lower = str(key).lower()
            child_loc = f"{location}.{key}"
            if (
                key_lower in _SUSPECT_SECRET_KEYS
                and isinstance(val, str)
                and val.strip()
                and not _ENV_VAR_NAME_RE.match(val.strip())
            ):
                findings.append(f"non-env secret field at {child_loc}")
            _scan_secret_leaks(val, child_loc, findings)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_secret_leaks(item, f"{location}[{idx}]", findings)
    elif isinstance(obj, str) and _SECRET_VALUE_RE.search(obj):
        findings.append(f"token pattern at {location}")


def verify_bundle(
    bundle_dir: Path, *, check_corpus: bool = True
) -> BundleVerificationResult:
    """Run independent verification checks on one scientific station bundle."""
    target = Path(bundle_dir).resolve()
    checks: list[CheckResult] = []

    manifest_path = target / "manifest.json"
    metrics_path = target / "metrics.json"
    probes_path = target / "probes.jsonl"
    billing_path = target / "billing.json"
    calls_path = target / "calls.jsonl"

    missing = [
        p.name
        for p in (manifest_path, metrics_path, probes_path, billing_path)
        if not p.is_file()
    ]
    if missing:
        checks.append(
            CheckResult(
                "required_files",
                False,
                f"missing required files: {', '.join(missing)}",
            )
        )
        return BundleVerificationResult(target, target.name, tuple(checks))

    try:
        manifest = _load_json(manifest_path)
        metrics = _load_json(metrics_path)
        billing = _load_json(billing_path)
        probes = _load_jsonl(probes_path)
        calls = _load_jsonl(calls_path) if calls_path.is_file() else []
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        checks.append(CheckResult("required_files", False, f"parse error: {exc}"))
        return BundleVerificationResult(target, target.name, tuple(checks))

    if not isinstance(manifest, dict) or not isinstance(metrics, dict) or not isinstance(billing, dict):
        checks.append(
            CheckResult("required_files", False, "manifest/metrics/billing must be JSON objects")
        )
        return BundleVerificationResult(target, target.name, tuple(checks))

    adapter = str(
        metrics.get("adapter")
        or (manifest.get("arm") or {}).get("adapter")
        or target.name
    )
    checks.append(
        CheckResult(
            "required_files",
            True,
            f"all required files valid ({len(probes)} probes, {len(calls)} calls)",
        )
    )

    # 2. Protocol & schema version
    schema_v = manifest.get("schema_version")
    proto = manifest.get("protocol")
    proto_ok = schema_v == 3 and proto == "memroi-0.3"
    checks.append(
        CheckResult(
            "protocol_version",
            proto_ok,
            f"schema_version={schema_v!r}, protocol={proto!r}",
        )
    )

    # 3. Spec digest
    spec_obj = manifest.get("spec")
    expected_spec_sha = manifest.get("spec_sha256")
    actual_spec_sha = digest(spec_obj) if isinstance(spec_obj, dict) else ""
    spec_ok = (
        isinstance(spec_obj, dict)
        and isinstance(expected_spec_sha, str)
        and actual_spec_sha == expected_spec_sha
    )
    checks.append(
        CheckResult(
            "spec_sha256",
            spec_ok,
            "matches manifest spec" if spec_ok else "spec digest mismatch",
        )
    )

    # 4. Corpus and rubric hashes
    if check_corpus:
        spec_dict = spec_obj if isinstance(spec_obj, dict) else {}
        c_raw = str(spec_dict.get("corpus_path") or "")
        r_raw = str(spec_dict.get("rubric_path") or "")
        m_corpus_sha = str(manifest.get("corpus_sha256") or "")
        m_rubric_sha = str(manifest.get("rubric_sha256") or "")
        builtin_c, builtin_r = _builtin_hash_lookup()

        hash_errors: list[str] = []
        hash_notes: list[str] = []
        for kind, raw_path, recorded_sha, builtin_map in (
            ("corpus", c_raw, m_corpus_sha, builtin_c),
            ("rubric", r_raw, m_rubric_sha, builtin_r),
        ):
            local = Path(raw_path) if raw_path else None
            if local and local.is_file():
                actual_sha = _sha256_file(local)
                if actual_sha != recorded_sha:
                    hash_errors.append(f"{kind}_sha256 mismatch vs {local}")
                else:
                    hash_notes.append(f"{kind} verified on disk")
            elif recorded_sha in builtin_map:
                hash_notes.append(f"{kind} matched built-in {builtin_map[recorded_sha]}")
            elif len(recorded_sha) == 64:
                hash_notes.append(f"{kind} path absent locally (external suite)")
            else:
                hash_errors.append(f"invalid {kind}_sha256")
        checks.append(
            CheckResult(
                "corpus_and_rubric_hashes",
                not hash_errors,
                "; ".join(hash_errors) if hash_errors else "; ".join(hash_notes),
            )
        )

    # 5. Recompute metrics from probes.jsonl
    re_passed = 0
    re_stale = 0
    re_incorrect = 0
    re_invalid = 0
    re_repairs = 0
    re_by_family: dict[str, dict[str, int]] = {}
    re_by_ckpt: dict[str, dict[str, int]] = {}
    agent_keys = (
        "input_tokens",
        "cached_input_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "successful_calls",
        "failed_billed_calls",
        "total_tokens",
    )
    re_agent_usage = {k: 0 for k in agent_keys}

    for rec in probes:
        verdict = rec.get("verdict") if isinstance(rec.get("verdict"), dict) else {}
        success = bool(verdict.get("success", False))
        if success:
            re_passed += 1
        re_repairs += int(rec.get("protocol_repairs") or 0)
        if verdict.get("status") != "completed":
            re_invalid += 1
        else:
            re_incorrect += len(verdict.get("incorrect_fields") or [])
            re_stale += len(verdict.get("forbidden_current_fields") or [])

        fam = str(rec.get("group") or "")
        ckpt = str(rec.get("checkpoint") or "")
        for bmap, bkey in ((re_by_family, fam), (re_by_ckpt, ckpt)):
            bucket = bmap.setdefault(bkey, {"passed": 0, "total": 0})
            bucket["total"] += 1
            if success:
                bucket["passed"] += 1

        pusage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
        for k in agent_keys:
            re_agent_usage[k] += int(pusage.get(k) or 0)

    mismatches: list[str] = []
    if metrics.get("probes_total") != len(probes):
        mismatches.append(f"probes_total ({metrics.get('probes_total')} != {len(probes)})")
    if metrics.get("probes_passed") != re_passed:
        mismatches.append(f"probes_passed ({metrics.get('probes_passed')} != {re_passed})")

    err_tax = metrics.get("error_taxonomy") if isinstance(metrics.get("error_taxonomy"), dict) else {}
    for field, expected_val in (
        ("stale_forbidden_fields", re_stale),
        ("incorrect_fields", re_incorrect),
        ("invalid_answers", re_invalid),
        ("protocol_repairs", re_repairs),
    ):
        if err_tax.get(field) != expected_val:
            mismatches.append(f"{field} ({err_tax.get(field)} != {expected_val})")

    for label, recorded_map, recomputed_map in (
        ("by_family", metrics.get("by_family"), re_by_family),
        ("by_checkpoint", metrics.get("by_checkpoint"), re_by_ckpt),
    ):
        if not isinstance(recorded_map, dict) or set(recorded_map) != set(recomputed_map):
            mismatches.append(f"{label} keys mismatch")
            continue
        for key, rec_bucket in recomputed_map.items():
            got_bucket = recorded_map.get(key) or {}
            if got_bucket.get("passed") != rec_bucket["passed"] or got_bucket.get("total") != rec_bucket["total"]:
                mismatches.append(f"{label}[{key}] passed/total mismatch")

    rec_agent = (metrics.get("tokens") or {}).get("agent") or {}
    for k in agent_keys:
        if rec_agent.get(k) != re_agent_usage[k]:
            mismatches.append(f"tokens.agent.{k} ({rec_agent.get(k)} != {re_agent_usage[k]})")

    checks.append(
        CheckResult(
            "probes_recompute",
            not mismatches,
            f"recomputed {re_passed}/{len(probes)} probes cleanly"
            if not mismatches
            else "; ".join(mismatches),
        )
    )

    # 6. Metering and scope consistency
    costs = metrics.get("costs") if isinstance(metrics.get("costs"), dict) else {}
    arm_meta = manifest.get("arm") if isinstance(manifest.get("arm"), dict) else {}
    mem_status = costs.get("memory_cost_status")
    cost_scope = costs.get("cost_scope")
    metering_pt = arm_meta.get("metering_point")
    meter_ok = True
    meter_msg = f"scope={cost_scope}, memory_cost_status={mem_status}, metering_point={metering_pt}"
    if mem_status == "proxy_metered":
        if metering_pt != "provider_boundary+service_proxy" or cost_scope != "agent+memory":
            meter_ok = False
    elif mem_status == "not_applicable":
        if cost_scope != "agent_only":
            meter_ok = False
    elif mem_status not in {"adapter_reported", "unmetered"}:
        meter_ok = False
    checks.append(CheckResult("metering_and_scope", meter_ok, meter_msg))

    # 7. Billing structure
    b_status = billing.get("status")
    b_delta = billing.get("billed_key_delta_usd")
    bill_ok = b_status in {"known", "unavailable", "not_applicable"}
    if b_status == "known":
        bill_ok = (
            isinstance(b_delta, (int, float))
            and not isinstance(b_delta, bool)
            and float(b_delta) >= 0.0
        )
    checks.append(
        CheckResult(
            "billing_structure",
            bill_ok,
            f"status={b_status!r}, billed_key_delta_usd={b_delta!r}",
        )
    )

    # 8. Secret redaction across all bundle files
    findings: list[str] = []
    _scan_secret_leaks(manifest, "manifest.json", findings)
    _scan_secret_leaks(metrics, "metrics.json", findings)
    _scan_secret_leaks(billing, "billing.json", findings)
    for idx, rec in enumerate(probes):
        _scan_secret_leaks(rec, f"probes.jsonl[{idx}]", findings)
    for idx, rec in enumerate(calls):
        _scan_secret_leaks(rec, f"calls.jsonl[{idx}]", findings)
    checks.append(
        CheckResult(
            "secret_redaction",
            not findings,
            "no exposed keys or tokens" if not findings else "; ".join(findings[:5]),
        )
    )

    return BundleVerificationResult(target, adapter, tuple(checks))
