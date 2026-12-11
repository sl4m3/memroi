"""Shared fakes for the honcho arm tests (no Docker, no node, no network)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import honcho_backend as hb  # noqa: E402

RUN_BASE_URL = "https://api.meta.ai/v1"
RUN_MODEL = "muse-ember-1.1"


def load_raw() -> dict[str, Any]:
    return json.loads((ROOT / "configs" / "honcho.json").read_text(encoding="utf-8"))


def resolved_shipped() -> hb.ResolvedHonchoConfig:
    return hb.validate_honcho_config(
        load_raw(), run_base_url=RUN_BASE_URL, run_model=RUN_MODEL
    )


def resolved_for_tests(tmp_path: Path, **limits: Any) -> hb.ResolvedHonchoConfig:
    """Shipped config with a stub plugin tree whose pins match it."""

    root = tmp_path / "plugin"
    (root / "dist").mkdir(parents=True, exist_ok=True)
    entry = root / "dist" / "codex-honcho.mjs"
    entry.write_text("// stub entrypoint\n", encoding="utf-8")
    package_json = root / "package.json"
    package_json.write_text('{"name":"@honcho-ai/codex-honcho"}\n', encoding="utf-8")
    base = resolved_shipped()
    new_limits = dataclasses.replace(
        base.limits,
        **{"settle_s": 0.0, "poll_interval_s": 0.01, **limits},
    )
    return dataclasses.replace(
        base,
        plugin_root=str(root),
        entrypoint_sha256=hashlib.sha256(entry.read_bytes()).hexdigest(),
        package_json_sha256=hashlib.sha256(package_json.read_bytes()).hexdigest(),
        runtime=sys.executable,
        limits=new_limits,
    )


def _key(session_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)


class FakePluginHooks:
    """Emulates the pinned plugin's verbs on its own state files.

    ``observe`` and ``writeback`` append to the queue the way the plugin
    does; delivery marks the ``.sent`` count when ``deliver`` is true;
    ``recall`` writes the context cache only when ``recall_ok`` is true.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.deliver = True
        self.recall_ok = True
        self.representation_lines = ["The user prefers pnpm", "Deploys on Fridays"]
        self.peer_card = ["Name: Stas"]

    def __call__(self, argv, payload_text, *, timeout, cwd, env):
        verb = argv[-1]
        payload = json.loads(payload_text)
        home = Path(env["HONCHO_CONFIG_DIR"])
        self.calls.append(
            {"verb": verb, "payload": payload, "env": dict(env), "argv": list(argv)}
        )
        session = str(payload.get("session_id") or "")
        queue_dir = home / "codex" / "queue"
        queue_dir.mkdir(parents=True, exist_ok=True)
        queue = queue_dir / f"{_key(session)}.jsonl"
        sent = queue_dir / f"{_key(session)}.sent"
        if verb == "observe":
            with queue.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "role": "tool",
                            "text": f"used {payload.get('tool_name')}",
                            "clock_ms": env.get("MEMROI_HOOK_CLOCK_MS"),
                        }
                    )
                    + "\n"
                )
            return 0, "", ""
        if verb == "writeback":
            cursor = home / "codex" / "cursors" / f"{session}.json"
            cursor.parent.mkdir(parents=True, exist_ok=True)
            done = int(json.loads(cursor.read_text())["n"]) if cursor.exists() else 0
            rows = []
            path = Path(payload["transcript_path"])
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                item = row.get("payload") or {}
                if (
                    row.get("type") == "response_item"
                    and item.get("type") == "message"
                    and item.get("role") in ("user", "assistant")
                ):
                    rows.append(item)
            with queue.open("a", encoding="utf-8") as handle:
                for item in rows[done:]:
                    handle.write(json.dumps({"role": item["role"]}) + "\n")
            cursor.write_text(json.dumps({"n": len(rows)}), encoding="utf-8")
            self._flush(queue, sent)
            return 0, "", ""
        if verb == "flush":
            self._flush(queue, sent)
            return 0, "", ""
        if verb == "recall":
            if not self.recall_ok:
                return 0, "", ""
            ctx = home / "codex" / "context" / f"{_key(session)}.json"
            ctx.parent.mkdir(parents=True, exist_ok=True)
            ctx.write_text("{}", encoding="utf-8")
            lines = [f"- {line}" for line in self.representation_lines]
            if self.peer_card:
                lines.append("Profile: " + "; ".join(self.peer_card))
            block = '<honcho-memory peer="user">\n' + "\n".join(lines) + "\n</honcho-memory>"
            text = "\n".join(
                [
                    block,
                    "Honcho memory tools are available via MCP — call honcho search.",
                    "View this session in Honcho: https://app.honcho.dev/explore?x=1",
                ]
            )
            out = {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": text,
                }
            }
            return 0, json.dumps(out), ""
        if verb == "prompt":
            return 0, "", ""
        return 2, "", f"unknown verb {verb}"

    def _flush(self, queue: Path, sent: Path) -> None:
        if not self.deliver or not queue.exists():
            return
        total = sum(1 for line in queue.read_text().splitlines() if line.strip())
        sent.write_text(str(total), encoding="utf-8")

    def verbs(self) -> list[str]:
        return [call["verb"] for call in self.calls]


class FakeProxy:
    """Counters that grow by one LLM call per snapshot after a capture."""

    def __init__(self) -> None:
        self.calls = 0
        self.cost = 0.0

    def bump(self, calls: int = 1, cost: float = 0.001) -> None:
        self.calls += calls
        self.cost += cost

    def snapshot(self) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "llm_prompt_tokens": 100 * self.calls,
            "llm_completion_tokens": 10 * self.calls,
            "llm_cached_tokens": 0,
            "llm_cost_usd": self.cost,
            "embedding_calls": self.calls,
            "embedding_tokens": 5 * self.calls,
        }


class FakeServer:
    """Observational surface the backend uses, all in memory."""

    def __init__(self) -> None:
        self.base_url = "http://127.0.0.1:18000"
        self.proxy = FakeProxy()
        self.proxy_baseline0 = self.proxy.snapshot()
        self.statuses: list[dict[str, int]] = []
        self.conclusions: dict[str, int] = {}
        self.dreams: list[tuple[str, str, str, str]] = []
        self.status_calls = 0
        self.meter = True
        self.image_digest = ""
        self.api_version = "3.8.0"
        self.container_starts_ms = [1.0]

    def queue_status(self, workspace: str) -> dict[str, int]:
        self.status_calls += 1
        # The deriver's work during a barrier is what the proxy meters.
        if self.meter:
            self.proxy.bump()
        if self.statuses:
            return self.statuses.pop(0)
        return {"pending_work_units": 0, "in_progress_work_units": 0}

    def explicit_conclusion_count(self, workspace: str, observer: str, observed: str):
        return self.conclusions.get(observer, 0)

    def schedule_dream(self, workspace, observer, observed, session_name) -> bool:
        self.dreams.append((workspace, observer, observed, session_name))
        return True


def segment(round_id: str, base: float, *, with_tool: bool = True) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"task {round_id}", "timestamp": base},
    ]
    if with_tool:
        messages += [
            {
                "role": "assistant",
                "content": "checking",
                "tool_calls": [
                    {
                        "id": f"{round_id}-c1",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command":"ls"}'},
                    }
                ],
                "timestamp": base + 1,
            },
            {
                "role": "tool",
                "tool_call_id": f"{round_id}-c1",
                "content": "README.md",
                "timestamp": base + 2,
            },
        ]
    messages.append({"role": "assistant", "content": f"done {round_id}", "timestamp": base + 3})
    return {"round_id": round_id, "messages": messages}
