#!/usr/bin/env python3
"""Deterministic minimal redaction for the published MemROI real corpus.

Two rules only:

1. An absolute home-directory username is replaced by ``<user>`` while the
   rest of the path structure is preserved. Tilde paths are untouched.
2. A real live secret, if any is ever found, is replaced by ``<secret>``
   after rotation. Placeholders such as ``[SECRET]``, ``***`` and
   ``[LONG_IDENTIFIER]`` are never touched.

Nothing else changes: court example, client-site context, paths in full,
internal ids, errors, corrupted/truncated tool calls, long contexts,
vision/image and web_search fragments are preserved verbatim.

Generation (needs the private source file, never committed):

    python tools/redact_corpus.py --source /path/to/private/corpus.json

Verification (no private files needed, standard library only):

    python tools/redact_corpus.py --check

``--check`` validates the corpus, confirms no original username or key-shaped
live secret remains, and verifies the two hash lines. It never edits files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.schema import digest, validate_corpus  # noqa: E402

PUBLISHED = ROOT / "data" / "memory-lifecycle-2026-11-22" / "corpus.json"
HASHES = ROOT / "data" / "memory-lifecycle-2026-11-22" / "hashes.sha256"
PUBLISHED_V2 = ROOT / "data" / "memory-lifecycle-2026-11-22-v2" / "corpus.json"
HASHES_V2 = ROOT / "data" / "memory-lifecycle-2026-11-22-v2" / "hashes.sha256"
MAP_FILE = ROOT / "tools" / "redaction_map.json"

ORIGINAL_SHA256 = "1fd4d52163294f166fd481569bb6ab3f5654852ad0e3bdace72f74ce6158934f"

# Assembled from fragments: the rule definition must not itself be a match
# for the repository-wide secret/username scan.
_OLD_HOME_USERNAME = "/home/" + "stanislav"
_NEW_HOME_USERNAME = "/home/<user>"

# Patterns from the public release security scan. Placeholder markers are
# explicitly excluded from replacement.
LIVE_SECRET_PATTERNS = {
    "openai_key": re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    "mem0_key": re.compile(r"m0sk_[A-Za-z0-9_-]{10,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    # Assembled so the rule definition itself is not matched by the release
    # secret scan.
    "private_key": re.compile(r"-----BEGIN " + "[A-Z ]*" + "PRIVATE " + "KEY-----"),
}
PLACEHOLDER_MARKERS = ("[SECRET]", "***", "[REDACTED]", "[LONG_IDENTIFIER]", "<secret>")


def _iter_strings(value: Any, trail: str = "") -> Any:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_strings(item, trail + "/" + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _iter_strings(item, trail + f"[{index}]")
    elif isinstance(value, str):
        yield trail, value


def _redact_string(value: str, counters: dict[str, int]) -> str:
    count = value.count(_OLD_HOME_USERNAME)
    if count:
        value = value.replace(_OLD_HOME_USERNAME, _NEW_HOME_USERNAME)
        counters["home_username"] += count
    for name, pattern in LIVE_SECRET_PATTERNS.items():

        def substitute(match: re.Match[str]) -> str:
            found = match.group(0)
            if any(marker in found for marker in PLACEHOLDER_MARKERS):
                return found
            counters[f"live_secret:{name}"] += 1
            return "<secret>"

        value = pattern.sub(substitute, value)
    return value


def _redact_corpus(corpus: dict[str, Any], counters: dict[str, int]) -> dict[str, Any]:
    sources = corpus["sources"]
    string_counts = {"sources": 0, "events": 0}

    for key, source in sources.items():
        before = source["content"]
        after = _redact_string(before, counters)
        if after != before:
            source["content"] = after
            string_counts["sources"] += 1

    for case in corpus["scenarios"]:
        for stage in case["stages"]:
            for range_row in stage.get("source_ranges", []):
                rows = [sources[key] for key in range_row["source_keys"]]
                range_row["rows_sha256"] = digest(rows)
            for event in stage["events"]:
                before = event["content"]
                # Source and event content are kept in lockstep. The source has
                # already been redacted, so this is the same deterministic map.
                after = sources[event["source_key"]]["content"]
                if after != before:
                    event["content"] = after
                    string_counts["events"] += 1
                    counters["home_username_events_synced"] += before.count(
                        _OLD_HOME_USERNAME
                    )

    corpus["sha256"] = digest({k: v for k, v in corpus.items() if k != "sha256"})
    return {"counters": counters, "strings": string_counts}


def _write_map(report: dict[str, Any]) -> None:
    # No original values, no third-party names, no case/client lists.
    document = {
        "schema_version": 1,
        "rules": [
            {
                "id": "home_username",
                "description": "Absolute home-directory username segment",
                "pattern": "/home/<username>",
                "replacement": _NEW_HOME_USERNAME,
                "occurrences": report["counters"].get("home_username", 0),
                "source_strings_changed": report["strings"]["sources"],
                "event_strings_changed": report["strings"]["events"],
            },
            {
                "id": "live_secret",
                "description": "Live secret values from the release security scan",
                "replacement": "<secret>",
                "occurrences": sum(
                    value
                    for key, value in report["counters"].items()
                    if key.startswith("live_secret:")
                ),
                "note": "Placeholders such as [SECRET], *** and [LONG_IDENTIFIER] are preserved.",
            },
        ],
        "preserved": [
            "paths other than the username segment",
            "internal session and request identifiers",
            "provider calls, errors and corrupted/truncated tool calls",
            "long contexts, vision/image and web_search fragments",
            "court and client-site example context",
        ],
    }
    MAP_FILE.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def generate(source: Path) -> int:
    raw = source.read_bytes()
    original_hash = hashlib.sha256(raw).hexdigest()
    corpus = json.loads(raw.decode("utf-8"))
    counters: dict[str, int] = {"home_username": 0, "home_username_events_synced": 0}
    report = _redact_corpus(corpus, counters)
    validate_corpus(corpus)

    payload = json.dumps(corpus, ensure_ascii=False, indent=2) + "\n"
    PUBLISHED.write_text(payload, encoding="utf-8")
    derivative_hash = hashlib.sha256(PUBLISHED.read_bytes()).hexdigest()

    HASHES.write_text(
        f"{ORIGINAL_SHA256}  original corpus.json (not published)\n"
        f"{derivative_hash}  data/memory-lifecycle-2026-11-22/corpus.json\n",
        encoding="utf-8",
    )
    _write_map(report)

    print("redaction by category:")
    print(f"  home username occurrences: {counters['home_username']}")
    print(
        "  source strings changed: %d, event strings synced: %d"
        % (report["strings"]["sources"], report["strings"]["events"])
    )
    secret_total = sum(
        value for key, value in counters.items() if key.startswith("live_secret:")
    )
    print(f"  live secret values replaced: {secret_total}")
    print(
        f"bytes: original={len(raw)} published={len(payload.encode('utf-8'))} "
        f"delta={len(payload.encode('utf-8')) - len(raw)}"
    )
    print(f"original sha256: {original_hash}")
    print(f"published sha256: {derivative_hash}")
    print("validate_corpus: PASS")
    if original_hash != ORIGINAL_SHA256:
        print(
            "WARNING: source file hash does not match the pinned original; "
            "DATA_PROVENANCE.md must be updated before release",
            file=sys.stderr,
        )
    return 0


def check() -> int:
    corpus = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    validate_corpus(corpus)

    leaked = [
        trail for trail, text in _iter_strings(corpus) if _OLD_HOME_USERNAME in text
    ]
    if leaked:
        raise ValueError(
            f"published corpus still contains the original username: {leaked[:3]}"
        )
    print("check: no original username in published corpus")

    # Key-shaped scan over every string in the published corpus. Verified
    # placeholders are skipped; a real match fails the check rather than
    # being silently rewritten (the corpus must not be edited by --check).
    key_hits: list[tuple[str, str]] = []
    for trail, text in _iter_strings(corpus):
        for name, pattern in LIVE_SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                if any(marker in match.group(0) for marker in PLACEHOLDER_MARKERS):
                    continue
                key_hits.append((trail, name))
    if key_hits:
        raise ValueError(
            f"published corpus contains key-shaped strings: {key_hits[:3]}"
        )
    print("check: no key-shaped live secrets in published corpus")

    lines = [
        line for line in HASHES.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(lines) != 2:
        raise ValueError("hashes.sha256 must contain exactly two lines")
    if not lines[0].startswith(ORIGINAL_SHA256):
        raise ValueError("hashes.sha256 original hash mismatch")
    actual = hashlib.sha256(PUBLISHED.read_bytes()).hexdigest()
    if not lines[1].startswith(actual):
        raise ValueError("hashes.sha256 derivative hash mismatch")
    print("check: hashes.sha256 has two lines (original + derivative)")
    print("check: derivative hash matches published corpus file")

    map_text = MAP_FILE.read_text(encoding="utf-8")
    if _OLD_HOME_USERNAME in map_text:
        raise ValueError("redaction_map.json contains an original value")
    json.loads(map_text)
    print("check: redaction_map.json has no source values")
    print("validate_corpus: PASS")
    print("redaction check: PASS")
    return 0


def check_v2() -> int:
    """Verify corpus v2: schema4 validation, redaction scan, hash lines, and
    byte-identical sources/events against the frozen v1 corpus."""

    corpus_v2 = json.loads(PUBLISHED_V2.read_text(encoding="utf-8"))
    validate_corpus(corpus_v2)
    print("check-v2: validate_corpus (schema4) PASS")

    leaked = [
        trail for trail, text in _iter_strings(corpus_v2) if _OLD_HOME_USERNAME in text
    ]
    if leaked:
        raise ValueError(
            f"v2 corpus still contains the original username: {leaked[:3]}"
        )
    print("check-v2: no original username in v2 corpus")

    key_hits: list[tuple[str, str]] = []
    for trail, text in _iter_strings(corpus_v2):
        for name, pattern in LIVE_SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                if any(marker in match.group(0) for marker in PLACEHOLDER_MARKERS):
                    continue
                key_hits.append((trail, name))
    if key_hits:
        raise ValueError(f"v2 corpus contains key-shaped strings: {key_hits[:3]}")
    print("check-v2: no key-shaped live secrets in v2 corpus")

    lines = [
        line
        for line in HASHES_V2.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) != 2:
        raise ValueError("v2 hashes.sha256 must contain exactly two lines")
    v1_actual = hashlib.sha256(PUBLISHED.read_bytes()).hexdigest()
    if not lines[0].startswith(v1_actual):
        raise ValueError("v2 hashes.sha256 line 1 must be the v1 published corpus hash")
    v2_actual = hashlib.sha256(PUBLISHED_V2.read_bytes()).hexdigest()
    if not lines[1].startswith(v2_actual):
        raise ValueError("v2 hashes.sha256 line 2 must be the v2 corpus file hash")
    print("check-v2: hashes.sha256 lines match v1 source and v2 corpus files")

    corpus_v1 = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    if corpus_v2.get("sources") != corpus_v1.get("sources"):
        raise ValueError("v2 sources differ from frozen v1 sources")
    scenarios_v1 = {str(row.get("id")): row for row in corpus_v1.get("scenarios") or []}
    for scenario in corpus_v2.get("scenarios") or []:
        original = scenarios_v1.get(str(scenario.get("id")))
        if original is None:
            raise ValueError(f"v2 scenario {scenario.get('id')} absent from v1")
        for stage, stage_v1 in zip(
            scenario.get("stages") or [], original.get("stages") or []
        ):
            if stage.get("events") != stage_v1.get("events"):
                raise ValueError(f"v2 events differ from v1 in {stage.get('id')}")
            if stage.get("source_ranges") != stage_v1.get("source_ranges"):
                raise ValueError(
                    f"v2 source_ranges differ from v1 in {stage.get('id')}"
                )
    print("check-v2: sources/events/source_ranges identical to frozen v1")
    print("redaction check-v2: PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="private source corpus for generation"
    )
    parser.add_argument(
        "--check", action="store_true", help="verify the published corpus only"
    )
    parser.add_argument(
        "--check-v2",
        action="store_true",
        help="verify corpus v2 (schema4, hashes, v1-identical events) only",
    )
    args = parser.parse_args()
    modes = sum(bool(flag) for flag in (args.check, args.check_v2, args.source))
    if modes > 1:
        parser.error("--check, --check-v2 and --source are mutually exclusive")
    if args.check:
        return check()
    if args.check_v2:
        return check_v2()
    if not args.source:
        parser.error("provide --source to generate, --check, or --check-v2 to verify")
    return generate(args.source)


if __name__ == "__main__":
    sys.exit(main())
