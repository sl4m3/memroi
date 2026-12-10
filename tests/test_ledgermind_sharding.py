"""Family-sharded ledgermind execution (schema A, plan S1-S8).

Offline only: fake shard servers model cumulative per-space round
state, fake backends (or the real backend over a fake hook) drive the
runner seams. Live runs are out of scope here (plan S9/S10).

Corpus fact pinned by these tests: on the real all-ledgermind corpus
every family's probe messages are a message-prefix continuation of
the previous probe (P1 subset P2), the unique-round total is 322 and
LPT loads over 4 shards are {72, 90, 88, 72}. One family (E2) has a
mid-round checkpoint — P1 ends inside a round that P2 continues — so
the boundary round is split into part1/part2 fragments (323 actual
submissions, 323 unique stable round_ids); see
``_ledgermind_families``. Ledgermind always runs this family path,
regardless of ``workers``/``ledgermind_shards``.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import ledgermind_backend as lmb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError, split_rounds  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

ALL_LM_CONFIG = ROOT / "configs" / "scenarios" / "all-v3-ledgermind.json"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


# ---------------------------------------------------------------------------
# S2: grouping / LPT on the real corpus + synthetics
# ---------------------------------------------------------------------------


def _real_jobs() -> list[dict]:
    config = runner.load_config(ALL_LM_CONFIG)
    jobs, _hashes, _derived = runner.build_jobs(config)
    return jobs


def test_real_corpus_families_prefix_and_loads() -> None:
    jobs = _real_jobs()
    families = runner._ledgermind_families(jobs)
    assert len(families) == 12
    assert sum(len(fam["entries"]) for fam in families) == 24
    assert sum(fam["total_rounds"] for fam in families) == 322
    # Actual submissions: 322 unique rounds + 1 boundary fragment (E2).
    assert sum(fam["rounds_planned"] for fam in families) == 323

    for fam in families:
        entries = fam["entries"]
        # Message-level prefix chain P1 subset P2 ...
        for prev, cur in zip(entries, entries[1:]):
            prev_messages = prev["job"]["messages"]
            cur_messages = cur["job"]["messages"]
            assert list(cur_messages[: len(prev_messages)]) == list(prev_messages)
        # ... and segment concatenation reconstructs the last probe's
        # messages (clean split) or, under the Q1 fallback format,
        # the last probe's messages with the boundary round repeated
        # in full as part2 (see _LEDGERMIND_PART2_FULL_ROUND).
        concatenated_messages: list = []
        segment_ids: list[str] = []
        for entry in entries:
            for segment in entry["segments"]:
                segment_ids.append(segment["round_id"])
                concatenated_messages.extend(segment["messages"])
        assert len(segment_ids) == len(set(segment_ids))
        last_rounds = split_rounds(entries[-1]["job"]["messages"])
        if runner._LEDGERMIND_PART2_FULL_ROUND:
            expected_messages = (
                list(entries[0]["job"]["messages"]) + list(last_rounds[-1])
                if fam["scenario_id"] == "E2"
                else list(entries[-1]["job"]["messages"])
            )
        else:
            expected_messages = list(entries[-1]["job"]["messages"])
        assert concatenated_messages == expected_messages
        if fam["scenario_id"] == "E2":
            partial_last = split_rounds(entries[0]["job"]["messages"])[-1]
            full_boundary = last_rounds[-1]
            part1 = entries[0]["segments"][-1]
            part2 = entries[-1]["segments"][0]
            assert (part1["round_id"], part1["part"]) == ("E2-r3-part1", "1")
            assert part1["messages"] == partial_last
            assert (part2["round_id"], part2["part"]) == ("E2-r3-part2", "2")
            if runner._LEDGERMIND_PART2_FULL_ROUND:
                assert part2["messages"] == full_boundary
                assert not part2.get("prompt")
            else:
                assert part2["messages"] == full_boundary[len(partial_last) :]
                assert part2["prompt"]
            # Semantic rounds stay 322 corpus-wide; submissions are 323.
            assert fam["rounds_planned"] == fam["total_rounds"] + 1
        else:
            assert all(
                segment["part"] == "full"
                for entry in entries
                for segment in entry["segments"]
            )
            assert fam["rounds_planned"] == fam["total_rounds"]
        assert fam["total_rounds"] == len(last_rounds)
        assert fam["space_id"] == f"memroi-{fam['scenario_id']}"

    assignment = runner._assign_ledgermind_families(families, 4)
    loads = sorted(sum(fam["total_rounds"] for fam in shard) for shard in assignment)
    assert loads == [72, 72, 88, 90]
    assert sum(loads) == 322
    # Deterministic: identical repeat assignment, disjoint coverage.
    again = runner._assign_ledgermind_families(families, 4)
    assert [[fam["scenario_id"] for fam in shard] for shard in assignment] == [
        [fam["scenario_id"] for fam in shard] for shard in again
    ]
    covered = [fam["scenario_id"] for shard in assignment for fam in shard]
    assert sorted(covered) == sorted(fam["scenario_id"] for fam in families)
    # Effective shard count caps at the number of families.
    assert len(runner._assign_ledgermind_families(families, 99)) == 12


def _job(scenario_id: str, probe_id: str, messages: list[dict]) -> dict:
    return {
        "probe_id": probe_id,
        "scenario_id": scenario_id,
        "messages": messages,
        "task": {"id": probe_id},
        "rubric": {},
        "events": messages,
    }


def _turns(*texts: str) -> list[dict]:
    messages: list[dict] = []
    for text in texts:
        messages.append({"role": "user", "content": text})
        messages.append({"role": "assistant", "content": f"ok: {text}"})
    return messages


def test_family_grouping_rejects_non_prefix_synthetic() -> None:
    jobs = [
        _job("S1", "S1-P1", _turns("alpha")),
        _job("S1", "S1-P2", _turns("beta", "gamma")),
    ]
    with pytest.raises(sab.SessionActionError, match="S1-P2"):
        runner._ledgermind_families(jobs)


def test_family_grouping_midround_and_empty_delta() -> None:
    first = _turns("one") + [
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "partial"},
    ]
    continued = first + [
        {"role": "assistant", "content": "continued"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "ok: three"},
    ]
    jobs = [
        _job("S2", "S2-P1", first),
        _job("S2", "S2-P2", continued),
        _job("S2", "S2-P3", list(continued)),
        _job("SOLO", "SOLO-P1", _turns("only")),
    ]
    families = runner._ledgermind_families(jobs)
    fam = next(row for row in families if row["scenario_id"] == "S2")
    assert fam["total_rounds"] == 3
    # P1: round 1 + boundary part1; P2: boundary part2 + round 3; P3: empty.
    assert [len(entry["segments"]) for entry in fam["entries"]] == [2, 2, 0]
    part1 = fam["entries"][0]["segments"][-1]
    part2 = fam["entries"][1]["segments"][0]
    assert (part1["round_id"], part1["part"]) == ("S2-r2-part1", "1")
    assert (part2["round_id"], part2["part"]) == ("S2-r2-part2", "2")
    if runner._LEDGERMIND_PART2_FULL_ROUND:
        assert part2["messages"] == [
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "partial"},
            {"role": "assistant", "content": "continued"},
        ]
        assert not part2.get("prompt")
    else:
        assert part2["messages"] == [{"role": "assistant", "content": "continued"}]
        assert part2["prompt"] == "two"
    assert fam["entries"][1]["segments"][1]["round_id"] == "S2-r3"
    assert fam["entries"][2]["segments"] == []
    concatenated = [
        message
        for entry in fam["entries"]
        for segment in entry["segments"]
        for message in segment["messages"]
    ]
    if runner._LEDGERMIND_PART2_FULL_ROUND:
        # part1 (to checkpoint) + full boundary round as part2 + round 3.
        assert concatenated == first + continued[2:]
    else:
        assert concatenated == continued
    assert fam["rounds_planned"] == 4
    solo = next(row for row in families if row["scenario_id"] == "SOLO")
    assert len(solo["entries"]) == 1
    assert solo["rounds_planned"] == 1


def test_assign_families_lpt_tie_breaks() -> None:
    def fam(sid: str, load: int) -> dict:
        return {"scenario_id": sid, "total_rounds": load}

    assignment = runner._assign_ledgermind_families(
        [fam("B", 10), fam("A", 10), fam("C", 5)], 3
    )
    # Equal loads: scenario_id ascending gets the lower shard index.
    assert [[row["scenario_id"] for row in shard] for shard in assignment] == [
        ["A"],
        ["B"],
        ["C"],
    ]
    with pytest.raises(sab.SessionActionError, match="ledgermind_shards"):
        runner._assign_ledgermind_families([fam("A", 1)], 0)


def test_family_path_regardless_of_workers_and_shards(tmp_path: Path) -> None:
    # workers=1 / ledgermind_shards=None now run the same family path
    # (single pool thread / single shard) instead of the legacy
    # per-probe re-seed path: mini family (LF, 6 unique rounds).
    for label, workers, shards in (("w1", 1, None), ("w2", 2, None), ("w1s", 1, 1)):
        config, registry = _offline_config(
            tmp_path / label, MINI_CONFIG, workers=workers, shards=shards
        )
        runner.run(config)
        bundle = _read_bundle(tmp_path / label, config["name"])
        extraction = bundle["metrics"]["memory_extraction"]
        assert extraction["rounds_submitted"] == 6, label
        assert extraction["rounds_terminal"] == 6, label
        assert extraction["live_rounds_submitted"] == 0, label
        shards_block = bundle["manifest"]["ledgermind"]["shards"]
        assert len(shards_block) == 1, label
        assert shards_block[0]["probe_read_path"] == "hook_fork", label
        assert bundle["manifest"]["ledgermind"]["probe_read_path"] == "hook_fork"
        assert all(not backend.live_requested for backend in registry["backends"]), (
            label
        )


# ---------------------------------------------------------------------------
# S3: real backend facades over a fake hook
# ---------------------------------------------------------------------------

FAKE_HOOK_BODY = """
import json, os, sys

def main():
    args = sys.argv[1:]
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {"_unparsed": raw}
    event = None
    if "--event" in args:
        event = args[args.index("--event") + 1]
    record = os.environ.get("FAKE_LM_RECORD")
    if record:
        with open(record, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"argv": args, "event": event, "payload": payload}) + "\\n")
    if args and args[0] == "drain":
        print(json.dumps({"delivered": 0, "pending_capture": 0, "ready_delivery": 0, "inflight": 0, "failed": 0}))
        return 0
    print("{}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


def _write_fake_hook(tmp_path: Path) -> Path:
    path = tmp_path / "fake-ledgermind-hook"
    path.write_text(f"#!{sys.executable}\n" + FAKE_HOOK_BODY, encoding="utf-8")
    path.chmod(0o755)
    return path


def _valid_raw(hook_binary: str) -> dict:
    return {
        "schema_version": 1,
        "hook_binary": hook_binary,
        "local_python": sys.executable,
        "core_binary": None,
        "generation": {
            "profile": "memory_write_v5",
            "model": None,
            "base_url": None,
            "route": None,
            "reasoning_effort": "minimal",
            "max_output_tokens": 16384,
            "api_key_env": "TEST_LM_GEN_KEY",
            "api_key_token_file": None,
        },
        "embedding": {
            "endpoint": "http://127.0.0.1:8766/v1",
            "model": "nemotron-3-embed-1b-bf16",
            "dimensions": 2048,
            "api_key_env": None,
            "api_key_token_file": None,
            "batch_size": 32,
            "max_concurrency": 16,
            "max_wait_seconds": 0.05,
            "timeout_seconds": 120,
            "max_retries": 0,
        },
        "reranker": {
            "endpoint": "http://127.0.0.1:8768/rerank",
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "api_key_env": None,
            "api_key_token_file": None,
            "timeout_seconds": 30,
            "soft_budget": 4096,
            "selection_policy": "adaptive_k",
        },
        "resolution_decision": "jev",
        "resolution_decision_api_key_env": "TEST_LM_RES_KEY",
        "resolution_decision_api_key_token_file": None,
        "generation_concurrency": 50,
        "semantic_language": None,
        "limits": {
            "max_rounds_per_probe": 240,
            "max_rounds_per_run": 4000,
            "terminal_timeout_s": 5,
            "probe_deadline_s": 10,
            "poll_interval_s": 0.01,
            "hook_timeout_s": 5,
            "startup_timeout_s": 5,
            "drain_timeout_s": 5,
        },
    }


def _resolved(hook: Path) -> object:
    return lmb.validate_ledgermind_config(
        _valid_raw(str(hook)),
        run_base_url="https://api.meta.ai/v1",
        run_model="muse-ember-1.1",
    )


class EchoServer:
    """Fake Local server: terminal echoes the cumulative expectation."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.token_file = self.home / "server.token"
        self.token_file.write_text("fake-token\n", encoding="utf-8")
        self.base_url = "http://127.0.0.1:9"
        self.bound_spaces: list[str] = []
        self.wait_calls: list[tuple[str, int]] = []

    def bind_space(self, space_id: str) -> None:
        self.bound_spaces.append(space_id)

    def wait_space_terminal(self, space_id, submitted, **kwargs):
        self.wait_calls.append((space_id, submitted))
        return {"terminal": submitted, "missing": 0}


def _make_real_backend(tmp_path, hook, server, **overrides):
    kwargs = {
        "probe_id": "P1",
        "workdir": tmp_path / "work",
        "budget_tokens": 4096,
        "top_k": 8,
        "server": server,
        "run_token": "fixedtok",
        "sleep_fn": lambda _seconds: None,
        "memory_space_id": "memroi-P1",
    }
    kwargs.update(overrides)
    return lmb.LedgerMindBackend(_resolved(hook), **kwargs)


def _round(text: str) -> list[dict]:
    return [
        {"role": "user", "content": f"question {text}"},
        {"role": "assistant", "content": f"answer {text}"},
    ]


def test_backend_family_facades_cumulative_terminal(tmp_path, monkeypatch) -> None:
    hook = _write_fake_hook(tmp_path)
    record_path = tmp_path / "records.jsonl"
    monkeypatch.setenv("FAKE_LM_RECORD", str(record_path))
    server = EchoServer(tmp_path / "home")
    shared_counter: dict = {"rounds": 0}
    shared_lock = threading.Lock()

    def seg(round_id: str, text: str) -> dict:
        return {"round_id": round_id, "messages": _round(text), "part": "full"}

    first = _make_real_backend(
        tmp_path,
        hook,
        server,
        probe_id="FAM-P1",
        workdir=tmp_path / "w1",
        memory_space_id="memroi-FAM",
        prior_rounds_submitted=0,
        run_counter=shared_counter,
        run_lock=shared_lock,
    )
    assert first.memory_space_id == "memroi-FAM"
    first.ingest_rounds([seg("FAM-r1", "a"), seg("FAM-r2", "b")])
    second = _make_real_backend(
        tmp_path,
        hook,
        server,
        probe_id="FAM-P2",
        workdir=tmp_path / "w2",
        memory_space_id="memroi-FAM",
        prior_rounds_submitted=2,
        run_counter=shared_counter,
        run_lock=shared_lock,
    )
    second.ingest_rounds([seg("FAM-r3", "c")])
    # Server-side waits are cumulative over the shared space.
    assert server.wait_calls == [("memroi-FAM", 2), ("memroi-FAM", 3)]
    # Per-facade stats stay local.
    assert first.stats()["rounds_submitted"] == 2
    assert first.stats()["rounds_terminal"] == 2
    assert second.stats()["rounds_submitted"] == 1
    assert second.stats()["rounds_terminal"] == 1
    assert first.stats()["rounds_submitted"] + second.stats()["rounds_submitted"] == 3
    # Stable ids: every facade of the family ingests under the same
    # seed session with the planner's turn_ids verbatim.
    records = [
        json.loads(line)
        for line in record_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ups = [row for row in records if row["event"] == "UserPromptSubmit"]
    assert [row["payload"]["turn_id"] for row in ups] == ["FAM-r1", "FAM-r2", "FAM-r3"]
    assert {row["payload"]["session_id"] for row in ups} == {"memroi-FAM-fixedtok-seed"}
    seed_starts = [
        row
        for row in records
        if row["event"] == "SessionStart"
        and row["payload"].get("source") == "startup"
        and row["payload"].get("session_id") == "memroi-FAM-fixedtok-seed"
    ]
    assert len(seed_starts) == 1  # once per family, not per facade
    # Empty delta: no-op ingest, no terminal wait, no failure.
    third = _make_real_backend(
        tmp_path,
        hook,
        server,
        probe_id="FAM-P3",
        workdir=tmp_path / "w3",
        memory_space_id="memroi-FAM",
        prior_rounds_submitted=3,
        run_counter=shared_counter,
        run_lock=shared_lock,
    )
    third.ingest_rounds([])
    assert third.stats()["rounds_submitted"] == 0
    assert server.wait_calls == [("memroi-FAM", 2), ("memroi-FAM", 3)]
    # No explicit space: loud error instead of the legacy per-probe
    # default (``memroi-PX`` used to be minted silently).
    with pytest.raises(sab.SessionActionError, match="memory_space_id"):
        _make_real_backend(tmp_path, hook, server, probe_id="PX", memory_space_id=None)
    for backend in (first, second, third):
        backend.close()


def test_backend_ingest_equals_ingest_rounds(tmp_path, monkeypatch) -> None:
    hook = _write_fake_hook(tmp_path)
    messages = _turns("alpha", "beta")
    record1 = tmp_path / "records-ingest.jsonl"
    record2 = tmp_path / "records-rounds.jsonl"
    workdir = tmp_path / "shared-work"
    monkeypatch.setenv("FAKE_LM_RECORD", str(record1))
    server1 = EchoServer(tmp_path / "home1")
    backend1 = _make_real_backend(tmp_path, hook, server1, workdir=workdir)
    backend1.ingest(messages)
    backend1.close()
    monkeypatch.setenv("FAKE_LM_RECORD", str(record2))
    server2 = EchoServer(tmp_path / "home2")
    backend2 = _make_real_backend(tmp_path, hook, server2, workdir=workdir)
    backend2.ingest_rounds(split_rounds(messages))
    backend2.close()

    def records(path: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    assert records(record1) == records(record2)
    assert server1.wait_calls == server2.wait_calls == [("memroi-P1", 2)]


# ---------------------------------------------------------------------------
# S4: factory seams
# ---------------------------------------------------------------------------


def test_work_root_and_shard_resolved(tmp_path) -> None:
    config = {"out_dir": str(tmp_path), "name": "run1"}
    root = runner.ledgermind_work_root(config, "ledgermind")
    assert root == tmp_path / "run1" / "ledgermind_work"
    assert runner.ledgermind_work_root(config, "ledgermind", 2) == root / "shard-2"
    hook = _write_fake_hook(tmp_path)
    base = _resolved(hook)
    assert base.generation_concurrency == 50
    split4 = runner._ledgermind_shard_resolved(base, 4)
    assert split4.generation_concurrency == 13
    assert split4 is not base
    assert runner._ledgermind_shard_resolved(base, 2).generation_concurrency == 25
    assert runner._ledgermind_shard_resolved(base, 1) is base
    assert runner._ledgermind_shard_resolved(None, 4) is None


def test_server_factory_receives_shard_args(tmp_path) -> None:
    hook = _write_fake_hook(tmp_path)
    base = _resolved(hook)
    per_shard = runner._ledgermind_shard_resolved(base, 2)
    captured: dict = {}

    def recorder(resolved, *, space_ids, workdir, run_token):
        captured.update(
            resolved=resolved, space_ids=space_ids, workdir=workdir, run_token=run_token
        )
        return "server-sentinel"

    config = {
        "_ledgermind_config": base,
        "_ledgermind_server_factory": recorder,
        "out_dir": str(tmp_path),
        "name": "run1",
    }
    workdir = runner.ledgermind_work_root(config, "ledgermind", 1)
    result = runner._make_ledgermind_server(
        config,
        [{"probe_id": "P1"}],
        run_token="tok-s1",
        space_ids=["memroi-FAM"],
        workdir=workdir,
        resolved_config=per_shard,
    )
    assert result == "server-sentinel"
    assert captured["resolved"] is per_shard
    assert captured["space_ids"] == ["memroi-FAM"]
    assert captured["workdir"] == workdir
    assert captured["run_token"] == "tok-s1"


def test_backend_factory_kwargs_only_when_declared(tmp_path) -> None:
    hook = _write_fake_hook(tmp_path)
    base = _resolved(hook)
    job = {"probe_id": "P1"}

    def strict_factory(
        resolved,
        probe_id,
        workdir,
        budget_tokens,
        top_k,
        server,
        run_token,
        run_counter,
        run_lock,
        guard,
    ):
        return ("strict", probe_id, workdir)

    strict_config = {
        "_ledgermind_config": base,
        "_ledgermind_backend_factory": strict_factory,
        "out_dir": str(tmp_path),
        "name": "run1",
        "memory_injection_budget_tokens": 4096,
        "top_k": 8,
    }
    # A strict legacy factory must not receive the new kwargs.
    made = runner._make_ledgermind_backend(
        strict_config,
        job,
        server=object(),
        run_counter={"rounds": 0},
        run_lock=threading.Lock(),
        run_token="tok",
        guard=object(),
        workdir=tmp_path / "shard-0",
        memory_space_id="memroi-FAM",
        prior_rounds_submitted=7,
    )
    assert made == ("strict", "P1", tmp_path / "shard-0")

    captured: dict = {}

    def declaring_factory(
        resolved,
        probe_id,
        workdir,
        budget_tokens,
        top_k,
        server,
        run_token,
        run_counter,
        run_lock,
        guard,
        memory_space_id=None,
        prior_rounds_submitted=0,
    ):
        captured.update(
            memory_space_id=memory_space_id,
            prior_rounds_submitted=prior_rounds_submitted,
        )
        return "declaring-sentinel"

    declaring_config = dict(
        strict_config, _ledgermind_backend_factory=declaring_factory
    )
    made = runner._make_ledgermind_backend(
        declaring_config,
        job,
        server=object(),
        run_counter={"rounds": 0},
        run_lock=threading.Lock(),
        run_token="tok",
        guard=object(),
        memory_space_id="memroi-FAM",
        prior_rounds_submitted=7,
    )
    assert made == "declaring-sentinel"
    assert captured == {
        "memory_space_id": "memroi-FAM",
        "prior_rounds_submitted": 7,
    }


# ---------------------------------------------------------------------------
# S5/S8: fake shard pool end-to-end
# ---------------------------------------------------------------------------


def _fingerprint(round_messages) -> str:
    return json.dumps(round_messages, sort_keys=True, ensure_ascii=False, default=str)


class FakeShardServer:
    """Stateful fake Local+Core: cumulative rounds per memory space."""

    def __init__(self, resolved, *, space_ids, workdir, run_token):
        self.resolved_config = resolved
        self.space_ids = list(space_ids)
        self.workdir = Path(workdir)
        self.run_token = run_token
        self.core_sha256 = "fake-shard-core-sha"
        self.core_source = "fake"
        self._lock = threading.Lock()
        self._spaces: dict[str, list[str]] = {sid: [] for sid in space_ids}
        self._space_ids_by_space: dict[str, list[str]] = {sid: [] for sid in space_ids}
        self.wait_calls: list[tuple[str, int]] = []
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def bind_space(self, space_id: str) -> None:
        with self._lock:
            self._spaces.setdefault(space_id, [])

    def append_rounds(self, space_id: str, segments) -> None:
        with self._lock:
            fps = self._spaces.setdefault(space_id, [])
            ids = self._space_ids_by_space.setdefault(space_id, [])
            for segment in segments:
                messages = segment["messages"] if isinstance(segment, dict) else segment
                fps.append(_fingerprint(messages))
                ids.append(
                    str(segment.get("round_id")) if isinstance(segment, dict) else None
                )

    def receipt(self, space_id: str) -> list[str]:
        with self._lock:
            return list(self._spaces.get(space_id, []))

    def receipt_ids(self, space_id: str) -> list:
        with self._lock:
            return list(self._space_ids_by_space.get(space_id, []))

    def wait_space_terminal(self, space_id, submitted, **kwargs):
        with self._lock:
            self.wait_calls.append((space_id, submitted))
            terminal = len(self._spaces.get(space_id, []))
        return {"terminal": terminal, "missing": max(0, submitted - terminal)}

    def close(self) -> None:
        self.closed = True


class FakeLiveCapture:
    def __init__(self, backend: "FakeFamilyBackend") -> None:
        self._backend = backend

    def on_pre_tool(self, *args, **kwargs) -> None:
        pass

    def on_post_tool(self, *args, **kwargs) -> None:
        pass

    def on_stop(self, *args, **kwargs) -> None:
        self._backend.live_stops += 1


class FakeFamilyBackend:
    """Facade fake: ingest appends rounds to its (possibly shared) space."""

    def __init__(
        self,
        resolved,
        *,
        probe_id,
        workdir,
        budget_tokens,
        top_k,
        server,
        run_token,
        run_counter,
        run_lock,
        guard,
        memory_space_id=None,
        prior_rounds_submitted=0,
        fail_ingest=False,
    ) -> None:
        self.probe_id = str(probe_id)
        self.server = server
        self.space_id = memory_space_id or f"memroi-{probe_id}"
        self.prior = int(prior_rounds_submitted)
        self._fail_ingest = fail_ingest
        self.submitted = 0
        self.terminal_local = 0
        self.live_requested = False
        self.live_stops = 0
        self.closed = False
        self.events: list[str] = []

    def prepare(self) -> None:
        self.server.bind_space(self.space_id)

    def ingest(self, messages) -> dict:
        return self.ingest_rounds(split_rounds(messages))

    def ingest_rounds(self, rounds) -> dict:
        self.prepare()
        self.events.append("ingest")
        if self._fail_ingest:
            raise MemoryBackendError(f"injected ingest failure for {self.probe_id}")
        segments = [
            item
            if isinstance(item, dict)
            else {
                "round_id": f"{self.probe_id}-r{index}",
                "messages": list(item),
            }
            for index, item in enumerate(rounds)
        ]
        self.server.append_rounds(self.space_id, segments)
        self.submitted += len(segments)
        result = self.server.wait_space_terminal(
            self.space_id, self.prior + self.submitted
        )
        self.terminal_local = int(result["terminal"]) - self.prior
        if self.terminal_local < self.submitted:
            raise MemoryBackendError(
                f"terminal short for {self.probe_id}: "
                f"{self.terminal_local} < {self.submitted}"
            )
        return self.stats()

    def recall(self, query: str) -> sab.MemoryContext:
        self.events.append("recall")
        chunks = [
            f"round-{index}:{fp}"
            for index, fp in enumerate(self.server.receipt(self.space_id))
        ]
        text = "\n".join(chunks)
        return sab.MemoryContext(
            text=text,
            chunks=chunks,
            tokens=sab.token_count(text),
            item_count=len(chunks),
            omitted_count=0,
            diagnostics={
                "backend": "ledgermind",
                "memory_space_id": self.space_id,
                "probe_read_path": "hook_fork",
            },
        )

    def live_capture(self) -> FakeLiveCapture:
        self.live_requested = True
        return FakeLiveCapture(self)

    def stats(self) -> dict:
        return {
            "probe_id": self.probe_id,
            "memory_space_id": self.space_id,
            "rounds": self.submitted,
            "rounds_submitted": self.submitted,
            "add_calls": self.submitted,
            "rounds_terminal": self.terminal_local,
            "rounds_missing": max(0, self.submitted - self.terminal_local),
            "rounds_hook_failed": 0,
            "skipped_no_user": 0,
            "skipped_orphan_tool_results": 0,
            "rounds_fabricated_final": 0,
            "rounds_delivered": self.submitted,
            "drain_delivered_explicit": 0,
            "drain_failed": 0,
            "live_rounds_submitted": self.live_stops,
            "live_skipped_budget": 0,
            "hook_calls": 0,
            "hook_failures": 0,
            "recall_calls": 1,
            "search_calls": 1,
            "extraction_calls": 0,
            "extraction_prompt_tokens": 0,
            "extraction_completion_tokens": 0,
            "extraction_cost_usd": 0.0,
            "telemetry_complete": True,
            "cap_exceeded": False,
        }

    def close(self) -> None:
        self.closed = True


def _make_factories(registry: dict, fail_probe_ids=frozenset()):
    def server_factory(resolved, *, space_ids, workdir, run_token):
        server = FakeShardServer(
            resolved, space_ids=space_ids, workdir=workdir, run_token=run_token
        )
        registry["servers"].append(server)
        return server

    def backend_factory(
        resolved,
        *,
        probe_id,
        workdir,
        budget_tokens,
        top_k,
        server,
        run_token,
        run_counter,
        run_lock,
        guard,
        memory_space_id=None,
        prior_rounds_submitted=0,
    ):
        backend = FakeFamilyBackend(
            resolved,
            probe_id=probe_id,
            workdir=workdir,
            budget_tokens=budget_tokens,
            top_k=top_k,
            server=server,
            run_token=run_token,
            run_counter=run_counter,
            run_lock=run_lock,
            guard=guard,
            memory_space_id=memory_space_id,
            prior_rounds_submitted=prior_rounds_submitted,
            fail_ingest=str(probe_id) in fail_probe_ids,
        )
        registry["backends"].append(backend)
        return backend

    return server_factory, backend_factory


def _offline_config(
    tmp_path: Path,
    source: Path,
    *,
    workers: int,
    shards: int | None,
    scenarios: list[str] | None = None,
    fail_probe_ids=frozenset(),
) -> tuple[dict, dict]:
    config = runner.load_config(source)
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        judge_enabled=False,
        workers=workers,
        ledgermind_shards=shards,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        arms=["ledgermind"],
        max_calls=None,
        out_dir=str(tmp_path),
    )
    if scenarios is not None:
        config["scenarios"] = list(scenarios)
    registry: dict = {"servers": [], "backends": []}
    server_factory, backend_factory = _make_factories(registry, fail_probe_ids)
    config["_ledgermind_server_factory"] = server_factory
    config["_ledgermind_backend_factory"] = backend_factory
    runner.validate_config(config)
    return config, registry


def _read_bundle(out_dir: Path, name: str, arm: str = "ledgermind") -> dict:
    bundle = out_dir / name / arm
    return {
        "dir": bundle,
        "manifest": json.loads((bundle / "manifest.json").read_text(encoding="utf-8")),
        "metrics": json.loads((bundle / "metrics.json").read_text(encoding="utf-8")),
        # Split on "\n" only: splitlines() would also break on
        # U+2028/U+2029 characters inside real-corpus trace text.
        "probes": [
            json.loads(line)
            for line in (bundle / "probes.jsonl")
            .read_text(encoding="utf-8")
            .split("\n")
            if line.strip()
        ],
    }


def _signature(bundle: dict) -> list[tuple]:
    return [
        (
            row["probe_id"],
            row["status"],
            row["memory_injected_item_count"],
            row["memory_injection_tokens"],
            row["evaluation"]["success"],
            row["evaluation"]["correct_field_count"],
        )
        for row in bundle["probes"]
    ]


def test_workers2_family_matches_workers1_seq(tmp_path: Path) -> None:
    # Mini corpus: one family (LF) with probes P1/P2/P3.
    seq_config, _seq_registry = _offline_config(
        tmp_path / "seq", MINI_CONFIG, workers=1, shards=2
    )
    par_config, par_registry = _offline_config(
        tmp_path / "par", MINI_CONFIG, workers=2, shards=2
    )
    runner.run(seq_config)
    runner.run(par_config)
    seq = _read_bundle(tmp_path / "seq", seq_config["name"])
    par = _read_bundle(tmp_path / "par", par_config["name"])
    assert sab.verify_action_bundle(seq["dir"])["ok"] is True
    assert sab.verify_action_bundle(par["dir"])["ok"] is True
    assert [row["probe_id"] for row in par["probes"]] == ["P1", "P2", "P3"]
    assert _signature(par) == _signature(seq)
    # Both sides run the family path now: each unique round is
    # submitted once (3 + 3 segment + 0 empty) = 6, also at workers=1
    # (the legacy per-probe re-seed used to submit 3+6+6=15 there).
    assert seq["metrics"]["memory_extraction"]["rounds_submitted"] == 6
    assert seq["metrics"]["memory_extraction"]["rounds_terminal"] == 6
    assert par["metrics"]["memory_extraction"]["rounds_submitted"] == 6
    assert par["metrics"]["memory_extraction"]["rounds_terminal"] == 6
    # The probe fork never requests live capture, for any probe.
    for registry in (_seq_registry, par_registry):
        live_by_probe = {
            backend.probe_id: backend.live_requested for backend in registry["backends"]
        }
        assert live_by_probe == {"P1": False, "P2": False, "P3": False}
        # Stage barrier per facade: ingest (terminal wait) before recall.
        assert all(
            backend.events == ["ingest", "recall"] for backend in registry["backends"]
        )
    # The shared family space received exactly the unique rounds.
    assert len(par_registry["servers"]) == 1
    server = par_registry["servers"][0]
    assert server.closed is True
    receipt = server.receipt("memroi-LF")
    assert len(receipt) == 6
    assert len(set(receipt)) == 6
    assert server.receipt_ids("memroi-LF") == [
        "LF-r1",
        "LF-r2",
        "LF-r3",
        "LF-r4",
        "LF-r5",
        "LF-r6",
    ]
    assert all(backend.closed for backend in par_registry["backends"])
    # Single effective shard: template concurrency untouched.
    shards_block = par["manifest"]["ledgermind"]["shards"]
    assert len(shards_block) == 1
    assert shards_block[0]["families"] == ["LF"]
    assert shards_block[0]["rounds_planned"] == 6
    assert shards_block[0]["generation_concurrency"] == 50


def test_family_ingest_failure_poisons_family_tail(tmp_path: Path) -> None:
    config, registry = _offline_config(
        tmp_path, MINI_CONFIG, workers=2, shards=2, fail_probe_ids={"P2"}
    )
    runner.run(config)
    bundle = _read_bundle(tmp_path, config["name"])
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    by_probe = {row["probe_id"]: row for row in bundle["probes"]}
    assert by_probe["P1"]["status"] != "memory_error"
    assert by_probe["P2"]["status"] == "memory_error"
    # P3 never executed: no backend was even constructed for it.
    assert by_probe["P3"]["status"] == "memory_error"
    created = {backend.probe_id for backend in registry["backends"]}
    assert created == {"P1", "P2"}
    assert all(server.closed for server in registry["servers"])
    assert bundle["metrics"]["memory_extraction"]["rounds_submitted"] == 3


def test_family_ingest_failure_leaves_other_families_intact(
    tmp_path: Path,
) -> None:
    config, registry = _offline_config(
        tmp_path,
        ALL_LM_CONFIG,
        workers=2,
        shards=2,
        scenarios=["I1", "I2"],
        fail_probe_ids={"I1-P1"},
    )
    runner.run(config)
    bundle = _read_bundle(tmp_path, config["name"])
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    by_probe = {row["probe_id"]: row for row in bundle["probes"]}
    assert by_probe["I1-P1"]["status"] == "memory_error"
    assert by_probe["I1-P2"]["status"] == "memory_error"  # poisoned tail
    assert by_probe["I2-P1"]["status"] != "memory_error"
    assert by_probe["I2-P2"]["status"] != "memory_error"
    created = {backend.probe_id for backend in registry["backends"]}
    assert "I1-P2" not in created
    assert len(registry["servers"]) == 2
    assert all(server.closed for server in registry["servers"])


def test_full_corpus_fake_run_shards_manifest_and_derived(
    tmp_path: Path,
) -> None:
    jobs = _real_jobs()
    config, registry = _offline_config(tmp_path, ALL_LM_CONFIG, workers=4, shards=4)
    runner.run(config)
    bundle = _read_bundle(tmp_path, config["name"])
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    assert [row["probe_id"] for row in bundle["probes"]] == [
        job["probe_id"] for job in jobs
    ]
    extraction = bundle["metrics"]["memory_extraction"]
    # 323 submissions (322 unique + E2 boundary fragment), all terminal.
    assert extraction["rounds_submitted"] == 323
    assert extraction["rounds_terminal"] == 323
    # Derived: agent calls (24 x max_actions) + segment submissions,
    # with NO per-family live-Stop reserve (probes seal nothing).
    expected_max_calls = len(jobs) * int(config["max_actions"]) + 323
    assert bundle["metrics"]["budget_guard"]["max_calls"] == expected_max_calls
    assert bundle["metrics"]["budget_guard"]["calls"] <= expected_max_calls

    # S7 manifest shard topology.
    block = bundle["manifest"]["ledgermind"]
    assert block["generation_concurrency"] == 50  # template preserved
    assert block["core_binary_sha256"] == "fake-shard-core-sha"
    shards_block = block["shards"]
    assert len(shards_block) == 4
    assert [entry["workdir"] for entry in shards_block] == [
        "shard-0",
        "shard-1",
        "shard-2",
        "shard-3",
    ]
    assert all(entry["generation_concurrency"] == 13 for entry in shards_block)
    assert all(
        entry["core_binary_sha256"] == "fake-shard-core-sha" for entry in shards_block
    )
    covered_families = [sid for entry in shards_block for sid in entry["families"]]
    assert sorted(covered_families) == sorted({job["scenario_id"] for job in jobs})
    assert len(covered_families) == len(set(covered_families)) == 12
    assert sum(entry["rounds_planned"] for entry in shards_block) == 323
    covered_spaces = [
        sid for entry in shards_block for sid in entry["memory_space_ids"]
    ]
    assert sorted(covered_spaces) == sorted(f"memroi-{sid}" for sid in covered_families)

    # Shard servers: sequential starts, disjoint spaces, per-shard
    # resolved concurrency 13, all closed at the end.
    assert len(registry["servers"]) == 4
    assert [srv.workdir.name for srv in registry["servers"]] == [
        "shard-0",
        "shard-1",
        "shard-2",
        "shard-3",
    ]
    assert all(
        srv.resolved_config.generation_concurrency == 13 for srv in registry["servers"]
    )
    assert all(srv.started and srv.closed for srv in registry["servers"])
    server_spaces = [set(srv.space_ids) for srv in registry["servers"]]
    assert sum(len(spaces) for spaces in server_spaces) == 12
    assert len(set().union(*server_spaces)) == 12

    # Live capture is never requested, for any probe including the
    # last probe of each family; nothing is sealed by probes.
    assert len(registry["backends"]) == 24
    assert all(not backend.live_requested for backend in registry["backends"])
    assert all(
        backend.events == ["ingest", "recall"] for backend in registry["backends"]
    )
    assert block["probe_read_path"] == "hook_fork"
    assert all(entry.get("probe_read_path") == "hook_fork" for entry in shards_block)

    # E2 space holds boundary part1 + part2 (clean split): 4 stored
    # submissions for 3 semantic rounds, ids distinct and stable.
    e2_server = next(srv for srv in registry["servers"] if "memroi-E2" in srv.space_ids)
    e2_jobs = sorted(
        (job for job in jobs if job["scenario_id"] == "E2"),
        key=lambda job: len(job["messages"]),
    )
    e2_rounds_last = split_rounds(e2_jobs[-1]["messages"])
    partial_boundary = split_rounds(e2_jobs[0]["messages"])[-1]
    continuation = e2_rounds_last[-1][len(partial_boundary) :]
    receipt = e2_server.receipt("memroi-E2")
    assert len(receipt) == 4
    assert receipt[-2] == _fingerprint(partial_boundary)
    expected_last = (
        e2_rounds_last[-1] if runner._LEDGERMIND_PART2_FULL_ROUND else continuation
    )
    assert receipt[-1] == _fingerprint(expected_last)
    assert e2_server.receipt_ids("memroi-E2") == [
        "E2-r1",
        "E2-r2",
        "E2-r3-part1",
        "E2-r3-part2",
    ]
    assert all(backend.closed for backend in registry["backends"])
