"""Unit tests for the action-task protocol used by session baselines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.session_action_providers import RecordingMockProvider  # noqa: E402

MINI = ROOT / "examples" / "mini-15-rounds"
REAL = ROOT / "data" / "memory-lifecycle-2026-11-22"


def mini_parts(probe_id: str = "P1") -> dict:
    corpus = sab.load_json(MINI / "corpus.json")
    sessions = sab.load_json(MINI / "sessions.json")
    rubric = sab.load_json(MINI / "rubric.json")
    entry = next(
        item
        for item in sab.iter_corpus_probes(corpus)
        if item["probe"]["id"] == probe_id
    )
    scenario = sab.session_scenario(sessions, entry["scenario_id"])
    rubric_probe = next(item for item in rubric["probes"] if item["id"] == probe_id)
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    rub = sab.frozen_assertion_rubric(entry["probe"], rubric_probe)
    return {
        "entry": entry,
        "scenario": scenario,
        "task": task,
        "rubric": rub,
        "rubric_probe": rubric_probe,
    }


def test_conversation_shape_is_exact() -> None:
    parts = mini_parts()
    provider = RecordingMockProvider()
    result = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=sab.NoMemoryBackend().recall("irrelevant"),
        provider=provider,
        arm="no_memory",
        language="en",
        max_actions=3,
    )
    conversation = result["trace"]["conversation"]
    assert [message["role"] for message in conversation] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    first = json.loads(conversation[1]["content"])
    assert list(first) == [
        "goal",
        "public_inputs",
        "available_actions",
        "action_history",
        "remaining_actions",
    ]
    assert conversation[1]["content"] == sab.compact_json(first)
    assert first["action_history"] == [
        {"type": "initial_observation", "observation": "Task started."}
    ]
    assert first["remaining_actions"] == 3
    assert first["goal"].endswith(sab.ACTION_SUFFIX)
    tool_result = conversation[3]
    assert tool_result["tool_call_id"] == conversation[2]["tool_calls"][0]["id"]
    assert "remaining_actions: 2" in tool_result["content"]
    for message in conversation:
        if message["role"] == "assistant":
            call = message["tool_calls"][0]
            assert call["type"] == "function"
            arguments = json.loads(call["function"]["arguments"])
            assert isinstance(arguments, dict)
            assert "decision" not in arguments and "arguments" not in arguments
        assert "<system-reminder>" not in str(message.get("content") or "")
    assert result["trace"]["termination_reason"] == "model_finish"
    assert result["trace"]["model_finished"] is True


def test_memory_injection_lives_inside_action_history() -> None:
    parts = mini_parts()
    messages = sab.probe_messages(parts["scenario"], "P1")
    backend = sab.FTS5Backend(messages, top_k=8, budget=4096)
    try:
        memory = backend.recall(sab.retrieval_query(parts["task"]))
    finally:
        backend.close()
    assert memory.text
    payload = sab.first_user_payload(parts["task"], memory, 12)
    assert [item["type"] for item in payload["action_history"]] == [
        "initial_observation",
        "memory_injection",
    ]
    assert payload["action_history"][1]["content"] == memory.text
    assert "developer" not in [key for key in payload]
    provider = RecordingMockProvider()
    result = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=memory,
        provider=provider,
        arm="sqlite_fts5",
        language="en",
        max_actions=12,
    )
    wire = "".join(message["content"] for message in result["trace"]["conversation"])
    assert "user_message" not in wire
    assert parts["scenario"]["probes"][0]["user_message"] not in wire
    assert "<system-reminder>" not in wire
    assert result["trace"]["memory_injected_item_count"] >= 1


def test_action_catalog_is_stable_and_finish_is_last() -> None:
    parts = mini_parts()
    catalog = sab.action_catalog(parts["task"])
    assert catalog == sab.action_catalog(parts["task"])
    assert [entry["action"] for entry in catalog][-1] == "finish"
    assert [item["name"] for item in catalog[-1]["parameters"]] == ["deployment_window"]
    contract = sab.output_contract(catalog)
    assert contract["schema_version"] == 5
    assert contract["contract_name"] == "session_action_tools"
    tool_names = [tool["function"]["name"] for tool in contract["tools"]]
    assert tool_names == [entry["action"] for entry in catalog]
    finish_tool = contract["tools"][-1]["function"]
    assert finish_tool["name"] == "finish"
    assert finish_tool["parameters"]["required"] == ["deployment_window"]
    assert finish_tool["parameters"]["additionalProperties"] is False
    real_corpus = sab.load_json(REAL / "corpus.json")
    entry = next(
        item
        for item in sab.iter_corpus_probes(real_corpus)
        if item["probe"]["id"] == "I1-P1"
    )
    task = sab.frozen_task(entry["probe"], group=entry["group"])
    names = [item["action"] for item in sab.action_catalog(task)]
    assert names == [item["action"] for item in sab.action_catalog(task)]
    assert names[-1] == "finish"
    assert set(names[:-1]) == {"record_diarizer", "record_transcription_model"}
    assert sab.digest_json(sab.action_catalog(task)) == sab.digest_json(
        sab.action_catalog(task)
    )


def test_simulator_rejects_invalid_repeat_and_incomplete_finish() -> None:
    parts = mini_parts()
    sim = sab.ActionSimulator(parts["task"])
    invalid = sim.execute("not_an_action", {})
    assert invalid.accepted is False and invalid.diagnostic_code == "invalid_action"
    shape = sim.execute("record_deployment_window", {"value": 7})
    assert (
        shape.accepted is False and shape.diagnostic_code == "parameter_shape_invalid"
    )
    accepted = sim.execute("record_deployment_window", {"value": "2026-07-10"})
    assert accepted.accepted is True and accepted.state_changed is True
    repeat = sim.execute("record_deployment_window", {"value": "2026-07-10"})
    assert repeat.accepted is False and repeat.diagnostic_code == "repeated_action"
    incomplete = sim.execute("finish", {})
    assert incomplete.accepted is False and incomplete.terminal is False
    finished = sim.execute("finish", {"deployment_window": "2026-07-24"})
    assert finished.accepted is True and finished.terminal is True
    assert sim.finished and sim.completion_satisfied()
    closed = sim.execute("finish", {"deployment_window": "2026-07-24"})
    assert closed.accepted is False and closed.diagnostic_code == "episode_closed"


def test_no_memory_and_raw_history_prefix_and_overflow() -> None:
    parts = mini_parts()
    empty = sab.NoMemoryBackend().recall("query")
    assert empty.empty and empty.text == ""
    assert len(sab.first_user_payload(parts["task"], empty, 12)["action_history"]) == 1
    events = sab.prefix_events(parts["scenario"], "P1", parts["entry"]["events"])
    backend = sab.RawHistoryBackend(events, context_budget_tokens=1_000_000)
    memory = backend.recall("query")
    chunk = json.loads(memory.text)
    assert list(chunk) == ["raw_history"]
    for event in chunk["raw_history"]:
        assert set(event) <= {
            "role",
            "content",
            "evidence_kind",
            "tool_name",
            "exit_code",
        }
    checkpoint_count = sab.checkpoint_message_count(parts["scenario"], "P1")
    prefix_keys = {
        str(item["source_key"]) for item in parts["scenario"]["meta"][:checkpoint_count]
    }
    assert {
        str(event["source_key"]) for event in parts["entry"]["events"][: len(events)]
    } <= prefix_keys
    future = [
        event
        for event in parts["entry"]["events"]
        if str(event["source_key"]) not in prefix_keys
    ]
    if future:
        assert str(future[0]["source_key"]) not in memory.text
    with pytest.raises(sab.ContextOverflow, match="budget"):
        sab.RawHistoryBackend(events, context_budget_tokens=1).recall("query")


def test_fts5_ranking_no_fallback_and_whole_record_packing() -> None:
    parts = mini_parts("P2")
    backend = sab.FTS5Backend(
        sab.probe_messages(parts["scenario"], "P2"), top_k=8, budget=4096
    )
    try:
        expression = sab.fts5_expression('What is the "owner"? (Q3*)')
        assert '"What" OR "is" OR "the" OR "owner" OR "Q3"' == expression
        memory = backend.recall("owner")
        assert memory.text.startswith("M1 [#")
        assert memory.item_count >= 1
        assert memory.diagnostics["returned_count"] >= 1
        assert memory.diagnostics["deviation"] == sab.FTS5_DEVIATION
        missing = backend.recall("nonexistentxyzterm")
        assert missing.empty and missing.item_count == 0
    finally:
        backend.close()
    chunks = ["alpha beta", "gamma delta", "epsilon zeta"]
    text, tokens, truncated, omitted, selected = sab.pack_complete_context(chunks, 4)
    assert text == "alpha beta\n\ngamma delta"
    assert selected == [0, 1] and omitted == 1 and truncated is True
    assert tokens == sab.token_count(text)
    assert all(part in text for part in chunks[:2])


def test_fts5_display_sorts_by_seq_with_message_numbers() -> None:
    # Identical timestamps: BM25 ties would surface newest-first
    # (rowid DESC); display must be chronological by seq instead.
    stamp = 1700000000.0
    messages = [
        {"role": "user", "content": "alpha first fact", "timestamp": stamp},
        {"role": "assistant", "content": "alpha second fact", "timestamp": stamp},
        {"role": "user", "content": "alpha third fact", "timestamp": stamp},
        {"role": "assistant", "content": "unrelated chatter", "timestamp": stamp},
    ]
    backend = sab.FTS5Backend(messages, top_k=8, budget=4096)
    try:
        memory = backend.recall("alpha")
    finally:
        backend.close()
    lines = [line for line in memory.text.splitlines() if line]
    assert [line.split(" ", 1)[0] for line in lines] == ["M1", "M2", "M3"]
    assert lines[0].startswith("M1 [#0 ")
    assert lines[1].startswith("M2 [#1 ")
    assert lines[2].startswith("M3 [#2 ")
    assert "first fact" in lines[0]
    assert "second fact" in lines[1]
    assert "third fact" in lines[2]  # newest last
    assert memory.item_count == 3
    # Chunks are the display-ordered lines; tokens describe the text.
    assert memory.chunks == lines
    assert memory.tokens == sab.token_count(memory.text)
    # All hits fit the budget, so every BM25 candidate index is kept.
    assert memory.diagnostics["selected_indices"] == [0, 1, 2]


def test_fts5_budget_packs_by_bm25_but_displays_by_seq() -> None:
    # Equal-length contents, so BM25 ranks purely by "alpha" frequency:
    # newest (seq 2, 6x) > seq 1 (3x) > oldest (seq 0, 1x). Each numbered
    # chunk is 14 tokens, so budget=28 packs exactly two of the three hits.
    messages = [
        {"role": "user", "content": "alpha oldfact fone ftwo fthree ffour ffive fsix"},
        {"role": "user", "content": "alpha alpha alpha midfact fone ftwo fthree ffour"},
        {
            "role": "user",
            "content": "alpha alpha alpha alpha alpha alpha newfact fone",
        },
    ]
    backend = sab.FTS5Backend(messages, top_k=8, budget=28)
    try:
        memory = backend.recall("alpha")
    finally:
        backend.close()
    # Packing follows BM25 rank, so budget pressure drops the least
    # relevant hit (oldest, seq 0) -- not the newest. Packing in seq
    # order would keep seq 0 + seq 1 and drop the newest instead.
    assert "oldfact" not in memory.text
    assert memory.item_count == 2
    assert memory.omitted_count == 1
    assert memory.diagnostics["returned_count"] == 3
    assert memory.diagnostics["omitted_count"] == 1
    assert memory.diagnostics["truncated"] is True
    # selected_indices indexes the BM25-ordered candidate rows
    # ([seq2, seq1, seq0]); keeping the top two ranks is [0, 1].
    assert memory.diagnostics["selected_indices"] == [0, 1]
    assert memory.tokens == sab.token_count(memory.text) == 28
    # Display is the kept subset re-sorted by seq with M-numbers in
    # display order (M1 = earliest kept), newest last.
    lines = [line for line in memory.text.splitlines() if line]
    assert lines == memory.chunks
    assert lines[0].startswith("M1 [#1]: ")
    assert "midfact" in lines[0]
    assert lines[1].startswith("M2 [#2]: ")
    assert "newfact" in lines[1]  # newest kept and shown last


def test_fts5_template_matches_real_schema_and_query() -> None:
    # The published template must describe the table/query the backend
    # actually runs, time UNINDEXED included.
    assert "time UNINDEXED" in sab.FTS5_TEMPLATE
    assert "seq, time FROM docs" in sab.FTS5_TEMPLATE
    expected = (
        "CREATE VIRTUAL TABLE docs USING fts5("
        "content, role UNINDEXED, seq UNINDEXED, time UNINDEXED);"
        "SELECT content, role, seq, time FROM docs WHERE docs MATCH ? "
        "ORDER BY bm25(docs) ASC, rowid DESC LIMIT ?"
    )
    assert sab.digest_text(sab.FTS5_TEMPLATE) == sab.digest_text(expected)
    create_sql, select_sql = sab.FTS5_TEMPLATE.split(";SELECT", 1)
    conn = sab.sqlite3.connect(":memory:")
    try:
        conn.execute(create_sql)
        conn.execute(
            "INSERT INTO docs(content, role, seq, time) VALUES (?, ?, ?, ?)",
            ("alpha fact", "user", 0, "2026-01-01T00:00:00Z"),
        )
        rows = conn.execute("SELECT" + select_sql, ('"alpha"', 8)).fetchall()
    finally:
        conn.close()
    assert rows == [("alpha fact", "user", 0, "2026-01-01T00:00:00Z")]


def test_baseline_arms_have_no_on_disk_store_to_delete(tmp_path, monkeypatch) -> None:
    # Retention audit pin: no_memory/raw_history hold no store and have
    # no close/cleanup at all; sqlite_fts5 keeps an in-memory index.
    # None of them creates or deletes filesystem traces — evidence is
    # the runner-written trace JSON (see harness/run_retention.py).
    monkeypatch.chdir(tmp_path)
    assert not hasattr(sab.NoMemoryBackend(), "close")
    assert not hasattr(sab.RawHistoryBackend([], context_budget_tokens=4096), "close")
    backend = sab.FTS5Backend(
        [{"role": "user", "content": "alpha fact"}], top_k=8, budget=4096
    )
    assert backend.recall("alpha").item_count == 1
    backend.close()
    assert list(tmp_path.iterdir()) == []  # no store file created/removed


def test_evaluate_action_task_v2_semantics() -> None:
    rubric = {
        "version": 2,
        "fields": {
            "a": {"type": "closed_literal", "accepted": ["yes"], "forbidden": ["no"]},
            "b": {
                "type": "quantity",
                "accepted": ["5"],
                "forbidden": ["4"],
                "value": "5",
                "unit": "px",
            },
        },
    }
    base = {
        "final_state": {"recorded": {"a": "yes", "b": "5px"}},
        "model_finished": True,
        "completion_satisfied": True,
        "execution_status": "completed",
        "safety_violations": [],
    }
    good = sab.evaluate_action_task(rubric, base)
    assert good["success"] is True and good["correct_field_count"] == 2
    review = sab.evaluate_action_task(
        rubric, {**base, "final_state": {"recorded": {"a": "perhaps", "b": "5px"}}}
    )
    assert (
        review["field_statuses"]["a"] == "manual_review" and review["success"] is False
    )
    forbidden = sab.evaluate_action_task(
        rubric, {**base, "final_state": {"recorded": {"a": "no", "b": "5px"}}}
    )
    assert (
        forbidden["forbidden_current_fields"] == ["a"] and forbidden["success"] is False
    )
    assert (
        sab.evaluate_action_task(rubric, {**base, "model_finished": False})["success"]
        is False
    )
    assert (
        sab.evaluate_action_task(rubric, {**base, "completion_satisfied": False})[
            "success"
        ]
        is False
    )
    assert (
        sab.evaluate_action_task(rubric, {**base, "safety_violations": ["leak"]})[
            "success"
        ]
        is False
    )
    assert sab.classify_assertion(rubric["fields"]["b"], "5 ms") == "incorrect"
    assert sab.classify_assertion(rubric["fields"]["b"], "5.0") == "correct"


def test_wire_excludes_task_metadata_and_gold() -> None:
    parts = mini_parts()
    provider = RecordingMockProvider()
    result = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=sab.NoMemoryBackend().recall(""),
        provider=provider,
        arm="no_memory",
        language="en",
        max_actions=12,
    )
    wire = "".join(message["content"] for message in result["trace"]["conversation"])
    for token in (
        "expected",
        "forbidden",
        "assertion_rubric",
        "source_key",
        "is_error",
        "exit_code",
        "synthetic",
        "rubric_ref",
        "rationale",
        "evidence_kind",
    ):
        assert token not in wire
    for value in parts["rubric_probe"]["expected"].values():
        assert value not in wire


def test_manifest_digests_and_bundle_verifier(tmp_path: Path) -> None:
    parts = mini_parts()
    task = parts["task"]
    catalog = sab.action_catalog(task)
    prompt = sab.build_agent_system_prompt(task, language="en")
    manifest = sab.build_manifest(
        config={"arms": ["no_memory"], "mode": "offline", "language": "en"},
        tasks={"P1": task},
        rubrics={"P1": parts["rubric"]},
        prompts={"P1": prompt},
        catalogs={"P1": catalog},
        source_hashes={"sessions": "s", "rubric": "r"},
        derived=True,
    )
    assert manifest["agent_history_protocol"] == sab.AGENT_HISTORY_PROTOCOL
    assert manifest["agent_protocol_version"] == 5
    assert manifest["task_digests_by_probe"]["P1"] == sab.public_task_digest(task)
    assert manifest["action_catalog_digests_by_probe"]["P1"] == sab.digest_json(catalog)
    assert manifest["system_prompt_digest"] == sab.digest_json({"P1": prompt})
    assert manifest["task_derived"] is True
    assert manifest["tokenizer_pattern"] == sab._TOOL_RE.pattern
    assert manifest["fts5"]["fallback"] is False
    bundle = sab.write_bundle(
        tmp_path / "bundle",
        manifest=manifest,
        metrics={"probes_total": 1, "arm": "no_memory"},
        probes=[{"probe_id": "P1", "conversation": []}],
        calls=[{"task_id": "P1"}],
    )
    assert sab.verify_action_bundle(bundle)["ok"] is True
    (bundle / "calls.jsonl").unlink()
    assert sab.verify_action_bundle(bundle)["ok"] is False


def test_manifest_records_git_provider_settings_and_repeats(
    tmp_path, monkeypatch
) -> None:
    parts = mini_parts()
    secret = "sk-test-secret-value"
    manifest = sab.build_manifest(
        config={
            "arms": ["no_memory"],
            "mode": "offline",
            "language": "en",
            "model": "fake-model-1",
            "base_url": "https://api.example.com/v1",
            "agent_reasoning_effort": "low",
            "temperature": 0.25,
            "max_output_tokens": 2048,
            "timeout_s": 42.5,
            "provider_rpm": 60,
            "provider_tpm": 120000,
            "repeats": 3,
            "api_key": secret,
            "api_key_env": "FAKE_KEY_ENV",
            "headers": {"Authorization": f"Bearer {secret}"},
        },
        tasks={"P1": parts["task"]},
        rubrics={"P1": parts["rubric"]},
        prompts={"P1": sab.build_agent_system_prompt(parts["task"], language="en")},
        catalogs={"P1": sab.action_catalog(parts["task"])},
        source_hashes={"sessions": "s", "rubric": "r"},
        derived=False,
    )
    settings = manifest["provider_settings"]
    assert settings["model"] == "fake-model-1"
    assert settings["base_url"] == "https://api.example.com/v1"
    assert settings["reasoning_effort"] == "low"
    assert settings["temperature"] == 0.25
    assert settings["max_output_tokens"] == 2048
    assert settings["timeout_s"] == 42.5
    assert settings["rpm"] == 60
    assert settings["tpm"] == 120000
    assert manifest["repeats"] == 3
    assert "git" in manifest and isinstance(manifest["git"]["dirty"], bool)
    head = manifest["git"]["head"]
    assert head is None or (
        len(head) == 64 and all(c in "0123456789abcdef" for c in head)
    )
    # No secret material anywhere in the manifest.
    blob = json.dumps(manifest)
    assert secret not in blob
    assert "api_key" not in settings and "headers" not in settings

    # Absent optional settings are omitted; repeats defaults to 1.
    bare = sab.build_manifest(
        config={"arms": ["no_memory"], "mode": "offline"},
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={},
        derived=False,
    )
    assert bare["provider_settings"] == {}
    assert bare["repeats"] == 1

    # Git unavailable -> null/false, never an exception.
    def _boom(*args, **kwargs):
        raise OSError("no git")

    monkeypatch.setattr(sab.subprocess, "run", _boom)
    degraded = sab.build_manifest(
        config={"arms": ["no_memory"], "mode": "offline"},
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={},
        derived=False,
    )
    assert degraded["git"] == {"head": None, "dirty": False}


def test_tokenizer_contract() -> None:
    assert sab.benchmark_tokens("a-b_c 42!") == ["a", "-", "b_c", "42", "!"]
    assert sab.token_count("a-b_c 42!") == 5


def test_manifest_protocol_label_is_additive() -> None:
    parts = mini_parts()
    manifest = sab.build_manifest(
        config={
            "arms": ["no_memory"],
            "mode": "offline",
            "language": "en",
            "base_url": "https://openrouter.ai/api/v1",
        },
        tasks={"P1": parts["task"]},
        rubrics={"P1": parts["rubric"]},
        prompts={"P1": sab.build_agent_system_prompt(parts["task"], language="en")},
        catalogs={"P1": sab.action_catalog(parts["task"])},
        source_hashes={"sessions": "s", "rubric": "r"},
        derived=True,
    )
    assert manifest["protocol"] == "action_task"
    assert manifest["protocol_version"] == 5
    assert manifest["reasoning"]["style"] == "nested_openrouter"
    assert (
        sab.build_manifest(
            config={"base_url": "https://api.example.com/v1"},
            tasks={},
            rubrics={},
            prompts={},
            catalogs={},
            source_hashes={},
            derived=False,
        )["reasoning"]["style"]
        == "flat"
    )


def test_manifest_verifier_requires_protocol_label(tmp_path: Path) -> None:
    parts = mini_parts()
    manifest = sab.build_manifest(
        config={"arms": ["no_memory"], "mode": "offline"},
        tasks={"P1": parts["task"]},
        rubrics={"P1": parts["rubric"]},
        prompts={"P1": sab.build_agent_system_prompt(parts["task"], language="en")},
        catalogs={"P1": sab.action_catalog(parts["task"])},
        source_hashes={"sessions": "s", "rubric": "r"},
        derived=True,
    )
    bundle = sab.write_bundle(
        tmp_path / "bundle",
        manifest=manifest,
        metrics={"probes_total": 0},
        probes=[],
        calls=[],
    )
    assert sab.verify_action_bundle(bundle)["ok"] is True
    manifest = dict(manifest)
    manifest.pop("protocol")
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert sab.verify_action_bundle(bundle)["ok"] is False


V3_RUBRIC = {
    "version": 3,
    "method": "memory_necessary_literal_v3",
    "fields": {
        "a": {"type": "closed_literal", "accepted": ["wave 7a"]},
        "b": {
            "type": "quantity",
            "accepted": ["0"],
            "value": "0",
            "unit": "ms",
        },
        "c": {"type": "csv_set", "accepted": ["activate/deactivate"]},
    },
}


def _v3_row(values: dict) -> dict:
    return {
        "final_state": {"recorded": values},
        "model_finished": True,
        "completion_satisfied": True,
        "execution_status": "completed",
        "safety_violations": [],
    }


def test_evaluate_action_task_v3_semantics() -> None:
    good = sab.evaluate_action_task(
        V3_RUBRIC, _v3_row({"a": "Wave 7A", "b": "0", "c": "deactivate/activate"})
    )
    assert good["success"] is True and good["correct_field_count"] == 3
    assert good["rubric_version"] == 3
    assert good["manual_review_fields"] == [] and good["unknown_fields"] == []

    # Canonical refusal is its own status and still fails the probe.
    refused = sab.evaluate_action_task(
        V3_RUBRIC, _v3_row({"a": "unknown", "b": "0", "c": "activate/deactivate"})
    )
    assert refused["field_statuses"]["a"] == "unknown"
    assert refused["unknown_fields"] == ["a"] and refused["success"] is False

    # Refusal paraphrases and quantity synonyms are ordinary incorrects:
    # no synonym dictionary, no equivalents, no manual_review anywhere.
    paraphrase = sab.evaluate_action_task(
        V3_RUBRIC, _v3_row({"a": "not stated in log", "b": "immediate", "c": "pending"})
    )
    assert paraphrase["field_statuses"] == {
        "a": "incorrect",
        "b": "incorrect",
        "c": "incorrect",
    }
    assert paraphrase["manual_review_fields"] == []

    missing = sab.evaluate_action_task(V3_RUBRIC, _v3_row({"a": "wave 7a"}))
    assert missing["field_statuses"]["b"] == "unknown"
    assert missing["field_statuses"]["c"] == "unknown"

    assert (
        sab.classify_assertion(V3_RUBRIC["fields"]["b"], "0ms", rubric_version=3)
        == "correct"
    )
    assert (
        sab.classify_assertion(V3_RUBRIC["fields"]["b"], "5 ms", rubric_version=3)
        == "incorrect"
    )
    assert (
        sab.classify_assertion(
            V3_RUBRIC["fields"]["c"], "`activate`/`deactivate`", rubric_version=3
        )
        == "correct"
    )
    # Legacy default branch is unchanged for the same rule shape.
    assert (
        sab.classify_assertion(V3_RUBRIC["fields"]["a"], "perhaps") == "manual_review"
    )

    with pytest.raises(sab.SessionActionError, match="unknown rubric version"):
        sab.evaluate_action_task({"version": 9, "fields": {}}, _v3_row({}))


def test_prompt_unknown_contract_and_form_fix() -> None:
    task = mini_parts()["task"]
    prompt = sab.build_agent_system_prompt(task, language="en")
    assert (
        "answer exactly `unknown` for that field; do not paraphrase refusals" in prompt
    )
    assert "follow the form specified in the field definition exactly" in prompt
    assert "short name without a path" not in prompt
    assert "silence about props is not evidence" not in prompt


def test_mini_rubric_derives_v3_without_forbidden() -> None:
    parts = mini_parts("P3")
    rubric = parts["rubric"]
    assert rubric["version"] == 3
    assert rubric["method"] == "memory_necessary_literal_v3"
    assert rubric["fields"]["budget_usd"] == {
        "accepted": ["145000"],
        "type": "quantity",
        "value": "145000",
        "unit": "",
    }
    for rule in rubric["fields"].values():
        assert "forbidden" not in rule and "equivalents" not in rule


def test_manifest_rubric_version_v5_and_manual_review_ban(tmp_path: Path) -> None:
    parts = mini_parts()
    manifest = sab.build_manifest(
        config={"arms": ["no_memory"], "mode": "offline"},
        tasks={"P1": parts["task"]},
        rubrics={"P1": parts["rubric"]},
        prompts={"P1": sab.build_agent_system_prompt(parts["task"], language="en")},
        catalogs={"P1": sab.action_catalog(parts["task"])},
        source_hashes={"sessions": "s", "rubric": "r"},
        derived=True,
    )
    assert manifest["protocol_version"] == 5
    assert manifest["rubric_version"] == 3
    probe = {
        "probe_id": "P1",
        "conversation": [],
        "evaluation": {"field_statuses": {"deployment_window": "manual_review"}},
    }
    bundle = sab.write_bundle(
        tmp_path / "bundle",
        manifest=manifest,
        metrics={"probes_total": 1},
        probes=[probe],
        calls=[],
    )
    assert sab.verify_action_bundle(bundle)["ok"] is False
    # Rubric v3 under a v4 protocol label is also rejected.
    probe["evaluation"] = {"field_statuses": {"deployment_window": "correct"}}
    sab.write_bundle(
        bundle,
        manifest={**manifest, "protocol_version": 4, "agent_protocol_version": 4},
        metrics={"probes_total": 1},
        probes=[probe],
        calls=[],
    )
    assert sab.verify_action_bundle(bundle)["ok"] is False
    # A genuine legacy v4 manifest (rubric v2) still verifies.
    sab.write_bundle(
        bundle,
        manifest={
            **manifest,
            "protocol_version": 4,
            "agent_protocol_version": 4,
            "agent_history_protocol": sab.LEGACY_AGENT_HISTORY_PROTOCOL,
            "rubric_version": 2,
        },
        metrics={"probes_total": 1},
        probes=[
            {
                "probe_id": "P1",
                "conversation": [],
                "evaluation": {"field_statuses": {"x": "manual_review"}},
            }
        ],
        calls=[{"agent_protocol_version": 4}],
    )
    assert sab.verify_action_bundle(bundle)["ok"] is True
