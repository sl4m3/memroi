"""Consistency checks for a published data directory.

A data directory holds ``corpus.json`` (the source of truth),
``sessions.json`` (Chat-history scenarios derived from it) and
``rubric.json`` (gold answers). The runner reads all three, so they must
agree. ``check_data_dir`` reports every disagreement it finds:

* ``corpus.sha256`` must be the canonical digest of the corpus without
  that key (sorted keys, compact separators, UTF-8), and
  ``sessions.source.corpus_sha256`` must name the same digest, so a
  sessions file built from an older corpus is caught;
* the declared ``probe_count``/``field_count`` of corpus and rubric must
  match the files' contents;
* corpus, sessions and rubric must list the same probes, every session
  probe's ``rubric_ref`` must resolve, every probe must have a valid
  checkpoint (a message count inside its scenario), and every scored
  field must have an expected value;
* every ``tool`` message must answer a tool call made earlier in its
  scenario, and every scenario's ``meta`` must be index-aligned with its
  messages.

``refresh_corpus_digest`` rewrites only the two digest strings in place,
so the files' formatting is untouched.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .session_action_baselines import (
    SessionActionError,
    frozen_assertion_rubric,
    iter_corpus_probes,
    load_json,
)


def corpus_digest(corpus: Mapping[str, Any]) -> str:
    """Canonical digest of a corpus, excluding its own ``sha256`` key."""

    body = {key: value for key, value in corpus.items() if key != "sha256"}
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paths(data_dir: Path) -> dict[str, Path]:
    return {name: data_dir / f"{name}.json" for name in ("corpus", "sessions", "rubric")}


def check_data_dir(data_dir: str | Path) -> list[str]:
    paths = _paths(Path(data_dir))
    corpus = load_json(paths["corpus"])
    sessions = load_json(paths["sessions"])
    rubric = load_json(paths["rubric"])
    errors: list[str] = []

    actual = corpus_digest(corpus)
    if corpus.get("sha256") != actual:
        errors.append(
            f"corpus.sha256 is {corpus.get('sha256')!r}, content digest is {actual}"
        )
    source = sessions.get("source") or {}
    if source.get("corpus_sha256") != actual:
        errors.append(
            "sessions.source.corpus_sha256 does not match the corpus content "
            "(sessions.json may be built from another corpus version)"
        )

    entries = list(iter_corpus_probes(corpus))
    corpus_ids = [str(entry["probe"]["id"]) for entry in entries]
    rubric_rows = [row for row in rubric.get("probes") or () if isinstance(row, Mapping)]
    rubric_index = {str(row.get("id")): row for row in rubric_rows}
    session_probes: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    for scenario in sessions.get("scenarios") or ():
        for row in scenario.get("probes") or ():
            session_probes[str(row.get("id"))] = (scenario, row)

    for label, ids in (("rubric", list(rubric_index)), ("sessions", list(session_probes))):
        missing = sorted(set(corpus_ids) - set(ids))
        extra = sorted(set(ids) - set(corpus_ids))
        if missing:
            errors.append(f"{label}.json lacks probes {missing}")
        if extra:
            errors.append(f"{label}.json has probes not in corpus.json: {extra}")
    if len(set(corpus_ids)) != len(corpus_ids):
        errors.append("corpus.json repeats a probe id")

    field_total = 0
    for entry in entries:
        probe = entry["probe"]
        probe_id = str(probe["id"])
        pair = session_probes.get(probe_id)
        if pair is None:
            continue
        scenario, session_probe = pair
        if str(scenario.get("id")) != entry["scenario_id"]:
            errors.append(
                f"{probe_id}: sessions scenario {scenario.get('id')} != "
                f"corpus scenario {entry['scenario_id']}"
            )
        rubric_ref = str(session_probe.get("rubric_ref") or probe_id)
        rubric_probe = rubric_index.get(rubric_ref)
        if rubric_probe is None:
            errors.append(f"{probe_id}: rubric_ref {rubric_ref} not in rubric.json")
            continue
        try:
            fields = frozen_assertion_rubric(probe, rubric_probe).get("fields") or {}
        except SessionActionError as exc:
            errors.append(f"{probe_id}: {exc}")
            continue
        field_total += len(fields)
        expected = rubric_probe.get("expected") or {}
        lacking = sorted(set(fields) - set(expected))
        if lacking:
            errors.append(f"{probe_id}: no expected value for {lacking}")
        checkpoints = [
            row
            for row in scenario.get("checkpoints") or ()
            if row.get("probe_id") == probe_id
        ]
        count = len(scenario.get("messages") or ())
        if len(checkpoints) != 1:
            errors.append(f"{probe_id}: {len(checkpoints)} checkpoints, expected 1")
        else:
            value = checkpoints[0].get("message_count")
            if not isinstance(value, int) or not 0 < value <= count:
                errors.append(f"{probe_id}: checkpoint message_count {value!r} out of range")

    for owner, payload in (("corpus", corpus), ("rubric", rubric)):
        declared = payload.get("probe_count")
        if declared is not None and declared != len(corpus_ids):
            errors.append(f"{owner}.probe_count {declared} != {len(corpus_ids)} probes")
        declared = payload.get("field_count")
        if declared is not None and declared != field_total:
            errors.append(f"{owner}.field_count {declared} != {field_total} fields")

    for scenario in sessions.get("scenarios") or ():
        scenario_id = scenario.get("id")
        messages = scenario.get("messages") or []
        meta = scenario.get("meta")
        if isinstance(meta, list) and len(meta) != len(messages):
            errors.append(f"{scenario_id}: meta has {len(meta)} entries for {len(messages)} messages")
        open_calls: set[str] = set()
        for index, message in enumerate(messages):
            for call in message.get("tool_calls") or ():
                if isinstance(call, Mapping) and call.get("id"):
                    open_calls.add(str(call["id"]))
            if message.get("role") == "tool":
                call_id = str(message.get("tool_call_id") or "")
                if call_id not in open_calls:
                    errors.append(
                        f"{scenario_id}: message {index} answers unknown tool call {call_id!r}"
                    )
    return errors


def refresh_corpus_digest(data_dir: str | Path) -> str:
    """Rewrite corpus.sha256 and sessions.source.corpus_sha256 in place."""

    paths = _paths(Path(data_dir))
    corpus = load_json(paths["corpus"])
    sessions = load_json(paths["sessions"])
    digest = corpus_digest(corpus)
    for name, old in (
        ("corpus", corpus.get("sha256")),
        ("sessions", (sessions.get("source") or {}).get("corpus_sha256")),
    ):
        if not old or old == digest:
            continue
        text = paths[name].read_text(encoding="utf-8")
        needle = f'"{old}"'
        if text.count(needle) != 1:
            raise SessionActionError(f"{name}.json: digest {old} is not unique")
        paths[name].write_text(text.replace(needle, f'"{digest}"'), encoding="utf-8")
    return digest
