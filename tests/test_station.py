"""Scientific station (ExperimentSpec, lifecycle_rounds, ActionLoopAgent, run_experiment) tests."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.agent import ActionLoopAgent, cap_context_by_tokens  # noqa: E402
from harness.cli import main as cli_main  # noqa: E402
from harness.providers.openai_compatible import OpenAICompatibleProvider  # noqa: E402
from harness.schema import lifecycle_rounds, load_corpus, public_replay  # noqa: E402
from harness.spec import (  # noqa: E402
    ArmSpec,
    EmbeddingProfile,
    ExecutionPolicy,
    ExperimentSpec,
    ModelProfile,
    PricingSpec,
    load_experiment_spec,
)
from harness.station import run_experiment  # noqa: E402

REAL_CORPUS = ROOT / "data/memory-lifecycle-2026-11-22/corpus.json"
MINI_CORPUS = ROOT / "examples/mini-15-rounds/corpus.json"
MINI_RUBRIC = ROOT / "examples/mini-15-rounds/rubric.json"
EXAMPLE_SPEC = ROOT / "examples/experiment.example.json"


class ExperimentSpecTest(unittest.TestCase):
    def test_requires_explicit_reasoning_effort_for_live_models(self) -> None:
        with self.assertRaises(ValueError):
            ModelProfile(
                provider="openai_compatible",
                base_url="https://example.com/v1",
                model="m1",
                reasoning_effort=None,
            )
        with self.assertRaises(ValueError):
            ModelProfile(
                provider="openai_compatible",
                base_url="https://example.com/v1",
                model="m1",
                reasoning_effort="ultra",
            )
        mock_profile = ModelProfile(provider="mock", reasoning_effort=None)
        self.assertEqual(mock_profile.provider, "mock")

    def test_loads_example_spec_and_hashes_deterministically(self) -> None:
        spec = load_experiment_spec(EXAMPLE_SPEC)
        self.assertEqual(spec.name, "mini-station-demo")
        self.assertEqual(spec.execution.agent_mode, "action_loop")
        self.assertEqual(spec.execution.ingest_granularity, "round")
        self.assertEqual(spec.agent_llm.reasoning_effort, "low")
        self.assertEqual(spec.memory_llm.reasoning_effort, "minimal")
        self.assertEqual(len(spec.sha256()), 64)
        self.assertEqual(spec.sha256(), spec.sha256())


class LifecycleRoundsTest(unittest.TestCase):
    def test_real_corpus_splits_into_323_rounds(self) -> None:
        corpus = load_corpus(REAL_CORPUS)
        total_rounds = sum(
            len(lifecycle_rounds(step["events"]))
            for case in corpus["scenarios"]
            for step in public_replay({"stages": case["stages"]})
            if step["kind"] == "ingest"
        )
        self.assertEqual(total_rounds, 323)


class _LoopUpstreamHandler(BaseHTTPRequestHandler):
    agent_replies: list[dict[str, Any]] = []
    chat_requests: list[dict[str, Any]] = []
    embedding_requests: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        if self.path.endswith("/embeddings"):
            type(self).embedding_requests.append(body)
            resp = {
                "data": [{"embedding": [0.1, 0.2]}],
                "usage": {"total_tokens": 25, "cost": 0.00001},
            }
        else:
            type(self).chat_requests.append(body)
            messages = body.get("messages", [])
            user_text = messages[-1]["content"] if messages else ""
            if type(self).agent_replies:
                reply_obj = type(self).agent_replies.pop(0)
            elif "historical_events" in user_text or "extract" in user_text.lower():
                reply_obj = {"memories": ["fact"]}
            else:
                # Generic action_loop driver for mini corpus probes
                payload = json.loads(user_text)
                remaining = payload.get("remaining_fields", [])
                if not remaining:
                    reply_obj = {"action": "finish", "arguments": {}}
                else:
                    field = remaining[0]
                    values = {
                        "deployment_window": "2026-07-24",
                        "owner": "Miguel Santos",
                        "budget_usd": "145000",
                    }
                    reply_obj = {
                        "action": f"record_{field}",
                        "arguments": {"value": values.get(field, "unknown")},
                    }
            resp = {
                "choices": [{"message": {"content": json.dumps(reply_obj)}}],
                "usage": {
                    "prompt_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 20},
                    "completion_tokens": 20,
                    "completion_tokens_details": {"reasoning_tokens": 6},
                    "cost": 0.0001,
                },
            }
        encoded = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args: object) -> None:
        return None


class ActionLoopAgentTest(unittest.TestCase):
    def setUp(self) -> None:
        _LoopUpstreamHandler.agent_replies = []
        _LoopUpstreamHandler.chat_requests = []
        _LoopUpstreamHandler.embedding_requests = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _LoopUpstreamHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_cap_context_by_tokens_respects_budget(self) -> None:
        kept, used = cap_context_by_tokens(["a" * 40, "b" * 40, "c" * 40], 22)
        self.assertEqual(len(kept), 2)
        self.assertEqual(used, 20)
        kept_all, used_all = cap_context_by_tokens(["a" * 40, "b" * 40, "c" * 40], None)
        self.assertEqual(len(kept_all), 3)
        self.assertEqual(used_all, 30)

    def test_action_loop_repairs_unknown_action_and_avoids_double_count(self) -> None:
        _LoopUpstreamHandler.agent_replies = [
            {"action": "record_owner", "arguments": {"value": "Miguel Santos"}},
            {"action": "bogus_action", "arguments": {"value": "oops"}},
            {"action": "record_budget_usd", "arguments": {"value": "145000"}},
            {"action": "finish", "arguments": {}},
        ]
        provider = OpenAICompatibleProvider(
            base_url=self.base_url,
            model="test-model",
            reasoning_effort="low",
        )
        agent = ActionLoopAgent(
            injection_token_cap=1024, max_action_steps=8, max_protocol_repairs=2
        )
        res = agent.run_probe(
            provider=provider,
            probe_id="P9",
            goal="Record owner and budget",
            context=["Miguel Santos owns it. Budget 145000."],
            fields=["owner", "budget_usd"],
        )
        self.assertEqual(res.answer, {"owner": "Miguel Santos", "budget_usd": "145000"})
        self.assertEqual(res.steps, 4)
        self.assertEqual(res.protocol_repairs, 1)
        self.assertEqual(len(res.rendered_prompt_sha256 or ""), 64)
        self.assertGreater(res.injection_tokens, 0)
        # Append-only CLI conversation: 4 calls -> messages grow 2, 4, 6, 8 with immutable prefix
        self.assertEqual(len(_LoopUpstreamHandler.chat_requests), 4)
        msg_counts = [len(req["messages"]) for req in _LoopUpstreamHandler.chat_requests]
        self.assertEqual(msg_counts, [2, 4, 6, 8])
        prefix_user = _LoopUpstreamHandler.chat_requests[0]["messages"][1]["content"]
        for req in _LoopUpstreamHandler.chat_requests[1:]:
            self.assertEqual(req["messages"][1]["content"], prefix_user)
        last_roles = [m["role"] for m in _LoopUpstreamHandler.chat_requests[-1]["messages"]]
        self.assertEqual(
            last_roles,
            ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"],
        )
        self.assertEqual(res.usage.input_tokens, 400)
        self.assertEqual(res.usage.cached_input_tokens, 80)
        # 4 calls * (20 completion - 6 reasoning = 14 visible output) = 56
        self.assertEqual(res.usage.output_tokens, 56)
        self.assertEqual(res.usage.reasoning_tokens, 24)
        self.assertAlmostEqual(res.provider_cost_usd or 0.0, 0.0004, places=8)

    def test_action_loop_preserves_usage_on_malformed_json(self) -> None:
        class _RawStr(str):
            pass

        # Bypass json.dumps in _LoopUpstreamHandler by sending non-JSON via raw provider
        class _MalformedProvider(OpenAICompatibleProvider):
            def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
                if len(getattr(self, "_calls", [])) == 0:
                    self._calls = [1]
                    return {
                        "choices": [{"message": {"content": "not json at all"}}],
                        "usage": {
                            "prompt_tokens": 80,
                            "completion_tokens": 30,
                            "completion_tokens_details": {"reasoning_tokens": 10},
                            "cost": 0.00025,
                        },
                    }
                if len(self._calls) == 1:
                    self._calls.append(2)
                    content = json.dumps(
                        {"action": "record_owner", "arguments": {"value": "Miguel Santos"}}
                    )
                else:
                    content = json.dumps({"action": "finish", "arguments": {}})
                return {
                    "choices": [{"message": {"content": content}}],
                    "usage": {
                        "prompt_tokens": 90,
                        "completion_tokens": 20,
                        "completion_tokens_details": {"reasoning_tokens": 5},
                        "cost": 0.00015,
                    },
                }

        provider = _MalformedProvider(
            base_url="http://127.0.0.1:1/v1",
            model="test-model",
            reasoning_effort="low",
        )
        agent = ActionLoopAgent(max_action_steps=6, max_protocol_repairs=2)
        res = agent.run_probe(
            provider=provider,
            probe_id="P2",
            goal="Record owner",
            context=["Miguel Santos"],
            fields=["owner"],
        )
        self.assertEqual(res.answer, {"owner": "Miguel Santos"})
        self.assertEqual(res.protocol_repairs, 1)
        # All 3 billed calls must be counted (80 + 90 + 90 = 260)
        self.assertEqual(res.usage.input_tokens, 260)
        self.assertAlmostEqual(res.provider_cost_usd or 0.0, 0.00055, places=8)
        self.assertEqual(res.calls[0]["status"], "parse_error")
        self.assertEqual(res.calls[0]["usage"]["input_tokens"], 80)


class StationEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        _LoopUpstreamHandler.agent_replies = []
        _LoopUpstreamHandler.chat_requests = []
        _LoopUpstreamHandler.embedding_requests = []
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _LoopUpstreamHandler)
        self.upstream_thread = threading.Thread(
            target=self.upstream.serve_forever, daemon=True
        )
        self.upstream_thread.start()
        self.upstream_url = f"http://127.0.0.1:{self.upstream.server_address[1]}/v1"

        class _FakeMem0(BaseHTTPRequestHandler):
            ingest_count = 0

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length))
                proxy_url = os.environ["MEMROI_ACTIVE_PROXY_URL"]
                if self.path == "/memories":
                    type(self).ingest_count += 1
                    for suffix, payload in (
                        (
                            "/chat/completions",
                            {
                                "model": "mem-model",
                                "messages": [{"role": "user", "content": "extract"}],
                            },
                        ),
                        (
                            "/embeddings",
                            {"model": "emb-model", "input": "extract"},
                        ),
                    ):
                        req = urllib.request.Request(
                            proxy_url + suffix,
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            resp.read()
                    body = {"results": [{"id": "1"}]}
                else:
                    body = {
                        "results": [
                            {"memory": "deployment_window=2026-07-24; owner=Miguel Santos; budget_usd=145000"}
                        ]
                    }
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args: object) -> None:
                return None

        self._fake_mem0_cls = _FakeMem0
        self.mem0_server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeMem0)
        self.mem0_thread = threading.Thread(
            target=self.mem0_server.serve_forever, daemon=True
        )
        self.mem0_thread.start()
        self.mem0_url = f"http://127.0.0.1:{self.mem0_server.server_address[1]}"

    def tearDown(self) -> None:
        self.mem0_server.shutdown()
        self.mem0_server.server_close()
        self.mem0_thread.join(timeout=5)
        self.upstream.shutdown()
        self.upstream.server_close()
        self.upstream_thread.join(timeout=5)

    def test_run_experiment_writes_five_file_scientific_bundle(self) -> None:
        spec = ExperimentSpec(
            name="loopback-station-e2e",
            suite="mini",
            corpus_path=MINI_CORPUS,
            rubric_path=MINI_RUBRIC,
            agent_llm=ModelProfile(
                provider="openai_compatible",
                base_url=self.upstream_url,
                model="agent-model",
                reasoning_effort="low",
                pricing=PricingSpec(
                    input_per_m=Decimal("1.00"),
                    cached_input_per_m=Decimal("0.20"),
                    output_per_m=Decimal("2.00"),
                    reasoning_per_m=Decimal("2.00"),
                ),
            ),
            memory_llm=ModelProfile(
                provider="openai_compatible",
                base_url=self.upstream_url,
                model="mem-model",
                reasoning_effort="minimal",
                pricing=PricingSpec(
                    input_per_m=Decimal("0.50"),
                    cached_input_per_m=Decimal("0.10"),
                    output_per_m=Decimal("1.00"),
                    reasoning_per_m=Decimal("1.00"),
                ),
            ),
            embedding=EmbeddingProfile(
                provider="openai_compatible",
                base_url=self.upstream_url,
                model="emb-model",
                dimensions=512,
                builtin_local=False,
                pricing=PricingSpec(embedding_per_m=Decimal("0.10")),
            ),
            execution=ExecutionPolicy(
                agent_mode="action_loop",
                ingest_granularity="round",
                budget_cap_usd=Decimal("1.00"),
            ),
            arms=(
                ArmSpec(
                    adapter="mem0",
                    version="2.2.1",
                    mode="live",
                    base_url=self.mem0_url,
                    use_proxy=True,
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            result = run_experiment(spec, out_root)
            self.assertEqual(len(result["arms"]), 1)
            arm_dir = out_root / "loopback-station-e2e" / "mem0"
            for fname in (
                "manifest.json",
                "metrics.json",
                "probes.jsonl",
                "calls.jsonl",
                "billing.json",
            ):
                self.assertTrue((arm_dir / fname).is_file(), fname)

            manifest = json.loads((arm_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 3)
            self.assertEqual(manifest["protocol"], "memroi-0.3")
            self.assertEqual(manifest["spec_sha256"], spec.sha256())
            self.assertEqual(
                manifest["arm"]["metering_point"],
                "provider_boundary+service_proxy",
            )

            metrics = json.loads((arm_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["probes_passed"], 3)
            self.assertEqual(metrics["probes_total"], 3)
            self.assertEqual(metrics["fields_correct"], 3)
            self.assertEqual(metrics["fields_total"], 3)
            self.assertIn("by_family", metrics)
            self.assertIn("by_checkpoint", metrics)
            self.assertIn("error_taxonomy", metrics)
            self.assertEqual(metrics["costs"]["cost_scope"], "agent+memory")
            self.assertEqual(metrics["costs"]["memory_cost_status"], "proxy_metered")
            self.assertGreater(metrics["costs"]["model_priced_usd"]["agent"], 0.0)
            self.assertGreater(metrics["costs"]["model_priced_usd"]["memory_llm"], 0.0)
            self.assertGreater(metrics["costs"]["model_priced_usd"]["embedding"], 0.0)
            self.assertGreater(metrics["costs"]["reference_usd"]["total"], 0.0)
            self.assertIsNotNone(metrics["costs"]["actual_provider_usd"])
            self.assertIn("ingest_p50", metrics["latency_ms"])
            self.assertIn("answer_p95", metrics["latency_ms"])

            # Mini corpus has 6 user-started rounds across two stages -> 6 /memories POSTs in round mode
            self.assertEqual(self._fake_mem0_cls.ingest_count, 6)
            probes_lines = [
                json.loads(line)
                for line in (arm_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual(len(probes_lines), 3)
            self.assertTrue(all(len(p["rendered_prompt_sha256"]) == 64 for p in probes_lines))
            calls_lines = [
                json.loads(line)
                for line in (arm_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
            # 5 chat + 5 embedding proxy calls + 6 agent calls (2 steps each for 3 single-field probes)
            self.assertGreaterEqual(len(calls_lines), 16)

    def test_cli_experiment_command_runs_offline_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "cli-offline-exp",
                        "suite": "mini",
                        "agent_llm": {"provider": "mock"},
                        "memory_llm": {"provider": "mock"},
                        "execution": {"agent_mode": "action_loop", "ingest_granularity": "round"},
                        "arms": [{"adapter": "no_memory"}, {"adapter": "raw_history"}],
                    }
                ),
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "out"
            rc = cli_main(["experiment", str(spec_path), "--output", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "cli-offline-exp" / "no_memory" / "metrics.json").is_file())
            self.assertTrue((out_dir / "cli-offline-exp" / "raw_history" / "metrics.json").is_file())

    def test_repeats_runs_multiple_replicates_and_aggregates_variance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "repeats-spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "repeats-exp",
                        "suite": "mini",
                        "agent_llm": {"provider": "mock"},
                        "memory_llm": {"provider": "mock"},
                        "execution": {
                            "agent_mode": "action_loop",
                            "ingest_granularity": "round",
                            "repeats": 3,
                        },
                        "arms": [{"adapter": "raw_history"}],
                    }
                ),
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "out"
            rc = cli_main(["experiment", str(spec_path), "--output", str(out_dir)])
            self.assertEqual(rc, 0)
            arm_dir = out_dir / "repeats-exp" / "raw_history"
            for idx in (1, 2, 3):
                self.assertTrue((arm_dir / f"rep-{idx}" / "metrics.json").is_file())
            metrics = json.loads((arm_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["probes_total"], 9)
            self.assertEqual(metrics["probes_passed"], 9)
            self.assertEqual(metrics["variance"]["repeats"], 3)
            self.assertEqual(metrics["variance"]["accuracy_pct"]["mean"], 100.0)
            self.assertEqual(metrics["variance"]["accuracy_pct"]["std"], 0.0)

            from harness.bundle_verify import discover_bundles, verify_bundle

            discovered = discover_bundles([out_dir / "repeats-exp"])
            self.assertEqual(discovered, [arm_dir.resolve()])
            self.assertTrue(verify_bundle(arm_dir).ok)
            self.assertTrue(verify_bundle(arm_dir / "rep-1").ok)

    def test_resume_skips_completed_scenarios_and_passes_verify_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state_path = tmp_path / "adapter_state.json"
            state_path.write_text(
                json.dumps({"crash_armed": True, "reset_count": 0, "ingest_batches": 0}),
                encoding="utf-8",
            )
            plugin_path = tmp_path / "crash_once_plugin.py"
            plugin_path.write_text(
                "\n".join(
                    [
                        "import json",
                        "from pathlib import Path",
                        f"STATE = Path({str(state_path)!r})",
                        "class CrashOnceAdapter:",
                        "    name = 'crash_once'",
                        "    version = '0.1.0'",
                        "    mode = 'live'",
                        "    def __init__(self, **kwargs):",
                        "        self._items = []",
                        "    def _bump(self, key):",
                        "        d = json.loads(STATE.read_text(encoding='utf-8'))",
                        "        d[key] = int(d.get(key, 0)) + 1",
                        "        STATE.write_text(json.dumps(d), encoding='utf-8')",
                        "        return d",
                        "    def reset(self):",
                        "        self._items = []",
                        "        self._bump('reset_count')",
                        "    def ingest(self, events):",
                        "        self._bump('ingest_batches')",
                        "        for ev in events:",
                        "            self._items.append(str(ev.get('content', '')))",
                        "    def retrieve(self, query, top_k=8):",
                        "        d = json.loads(STATE.read_text(encoding='utf-8'))",
                        "        # Crash on 2nd probe of scenario 2 (after I2-P1 finished)",
                        "        if d.get('reset_count', 0) >= 2:",
                        "            d['s2_retrieves'] = int(d.get('s2_retrieves', 0)) + 1",
                        "            STATE.write_text(json.dumps(d), encoding='utf-8')",
                        "            if d.get('crash_armed') and d['s2_retrieves'] >= 2:",
                        "                d['crash_armed'] = False",
                        "                STATE.write_text(json.dumps(d), encoding='utf-8')",
                        "                raise RuntimeError('simulated crash mid-scenario 2')",
                        "        return list(self._items[:top_k])",
                        "    def health(self):",
                        "        return {'ok': True}",
                        "    def close(self):",
                        "        return None",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            spec_dict = {
                "name": "resume-exp",
                "suite": "real",
                "scenario_filter": ["I1", "I2"],
                "agent_llm": {"provider": "mock"},
                "memory_llm": {"provider": "mock"},
                "execution": {"agent_mode": "action_loop", "ingest_granularity": "round"},
                "arms": [{"adapter": f"{plugin_path}:CrashOnceAdapter"}],
            }
            spec_path = tmp_path / "resume-spec.json"
            spec_path.write_text(json.dumps(spec_dict), encoding="utf-8")
            out_dir = tmp_path / "out"

            from harness.spec import experiment_spec_from_dict
            from harness.station import run_experiment
            from harness.bundle_verify import verify_bundle

            spec = experiment_spec_from_dict(spec_dict)
            with self.assertRaises(RuntimeError):
                run_experiment(spec, out_dir)

            arm_dir = out_dir / "resume-exp" / "crash_once_plugin_CrashOnceAdapter"
            ckpt_path = arm_dir / "checkpoint.json"
            self.assertTrue(ckpt_path.is_file())
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            self.assertEqual(ckpt["completed_scenarios"], ["I1"])
            # Uncommitted probe I2-P1 from crashed scenario I2 must NOT leak into checkpoint
            self.assertEqual([p["probe_id"] for p in ckpt["probe_records"]], ["I1-P1", "I1-P2"])
            mid_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(mid_state["reset_count"], 2)

            # Spec mismatch must refuse to resume
            bad_spec_dict = dict(spec_dict)
            bad_spec_dict["execution"] = {"agent_mode": "single_shot", "ingest_granularity": "round"}
            with self.assertRaises(ValueError):
                run_experiment(experiment_spec_from_dict(bad_spec_dict), out_dir, resume=True)

            # Valid --resume must skip I1 and only reset once more (for I2)
            rc = cli_main(["experiment", str(spec_path), "--output", str(out_dir), "--resume"])
            self.assertEqual(rc, 0)
            self.assertFalse(ckpt_path.exists())
            end_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(end_state["reset_count"], 3)
            self.assertTrue(verify_bundle(arm_dir).ok)
            resumed_metrics = json.loads((arm_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed_metrics["probes_total"], 4)

            # Running --resume again on already completed arm returns cached metrics without running
            rc2 = cli_main(["experiment", str(spec_path), "--output", str(out_dir), "--resume"])
            self.assertEqual(rc2, 0)
            self.assertEqual(
                json.loads(state_path.read_text(encoding="utf-8"))["reset_count"], 3
            )

    def test_dropped_rounds_recorded_without_aborting_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plugin_path = tmp_path / "drop_one_round_plugin.py"
            plugin_path.write_text(
                "\n".join(
                    [
                        "class DropOneRoundAdapter:",
                        "    name = 'drop_one'",
                        "    version = '0.1.0'",
                        "    mode = 'live'",
                        "    def __init__(self, **kwargs):",
                        "        self._items = []",
                        "        self._n = 0",
                        "    def reset(self):",
                        "        self._items = []",
                        "        self._n = 0",
                        "    def ingest(self, events):",
                        "        self._n += 1",
                        "        if self._n == 2:",
                        "            raise RuntimeError('HTTP 400: max_context_length exceeded')",
                        "        for ev in events:",
                        "            self._items.append(str(ev.get('content', '')))",
                        "    def retrieve(self, query, top_k=8):",
                        "        return list(self._items[:top_k])",
                        "    def close(self):",
                        "        return None",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            from harness.bundle_verify import verify_bundle
            from harness.compare import compare_bundles, render_markdown
            from harness.spec import experiment_spec_from_dict
            from harness.station import run_experiment

            spec = experiment_spec_from_dict(
                {
                    "name": "drop-exp",
                    "suite": "mini",
                    "agent_llm": {"provider": "mock"},
                    "memory_llm": {"provider": "mock"},
                    "execution": {"agent_mode": "action_loop", "ingest_granularity": "round"},
                    "arms": [{"adapter": f"{plugin_path}:DropOneRoundAdapter"}],
                }
            )
            out_dir = tmp_path / "runs"
            res = run_experiment(spec, out_dir)
            m = res["arms"][0]
            self.assertEqual(m["probes_total"], 3)
            self.assertEqual(m["ingest_health"]["rounds_total"], 6)
            self.assertEqual(m["ingest_health"]["rounds_succeeded"], 5)
            self.assertEqual(m["ingest_health"]["dropped_rounds_count"], 1)
            dropped = m["ingest_health"]["dropped_rounds"][0]
            self.assertEqual(dropped["round_id"], "LF-R2")
            self.assertIn("max_context_length", dropped["error"])

            arm_dir = out_dir / "drop-exp" / "drop_one_round_plugin_DropOneRoundAdapter"
            self.assertTrue(verify_bundle(arm_dir).ok)
            md = render_markdown(compare_bundles([arm_dir], verify=True))
            self.assertIn("Dropped Rounds", md)

    def test_parallel_scenario_concurrency_preserves_order_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            from harness.bundle_verify import verify_bundle
            from harness.spec import experiment_spec_from_dict
            from harness.station import run_experiment

            spec = experiment_spec_from_dict(
                {
                    "name": "par-exp",
                    "suite": "real",
                    "scenario_filter": ["I1", "I2"],
                    "agent_llm": {"provider": "mock"},
                    "memory_llm": {"provider": "mock"},
                    "execution": {
                        "agent_mode": "action_loop",
                        "ingest_granularity": "round",
                        "scenario_concurrency": 2,
                    },
                    "arms": [{"adapter": "sqlite_fts5", "mode": "live"}],
                }
            )
            out_dir = Path(tmp) / "runs"
            res = run_experiment(spec, out_dir)
            m = res["arms"][0]
            self.assertEqual(m["probes_total"], 4)
            arm_dir = out_dir / "par-exp" / "sqlite_fts5"
            probe_rows = [
                json.loads(line)
                for line in (arm_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                [r["probe_id"] for r in probe_rows],
                ["I1-P1", "I1-P2", "I2-P1", "I2-P2"],
            )
            self.assertTrue(verify_bundle(arm_dir).ok)


if __name__ == "__main__":
    unittest.main()
