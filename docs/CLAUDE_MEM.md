# claude-mem arm (`claude_mem`)

[claude-mem](https://github.com/thedotmack/claude-mem) (npm `claude-mem`,
Apache-2.0) is a persistent-memory plugin for coding agents with official
Codex CLI support. memroi runs it the way it runs under Codex: through the
hooks it registers with Codex and its own local worker. Nothing here uses a
cloud service; the only network egress is the memroi metering route to the
run's model endpoint.

## Pins

- npm `claude-mem` **17.3.5**, tarball sha256
  `430e03e7b0f57a3ec1433172e077d9c5019229913ec2ac2b6651e23706514e7c`.
- sha256 of every plugin file the adapter runs, checked at prepare:
  `scripts/worker-service.cjs`, `scripts/bun-runner.js`,
  `hooks/codex-hooks.json` (`configs/claude_mem.json`). A different build
  stops the run before any spend. The worker's `/api/health` version must
  also be 17.3.5.
- Hook timeouts are read from the pinned `codex-hooks.json` (what Codex
  itself enforces): SessionStart 20 s, UserPromptSubmit 20 s,
  PostToolUse 5 s, Stop 60 s.

## Setup (once per machine)

```bash
mkdir -p ~/.cache/memroi/claude-mem-17.3.5 && cd ~/.cache/memroi/claude-mem-17.3.5
npm pack claude-mem@17.3.5
sha256sum claude-mem-17.3.5.tgz   # must print 430e03e7…514e7c
tar xzf claude-mem-17.3.5.tgz     # -> package/plugin
```

Requirements: `node` (22+) and `bun` on `PATH` (claude-mem's own
`bun-runner.js` starts the worker with bun). The plugin's `node_modules` are
not needed: `worker-service.cjs` is a self-contained bundle. Set
`CLAUDE_MEM_PLUGIN_ROOT` if you unpack elsewhere, `MEMROI_NODE` for a
non-default node, and `MODEL_API_KEY` (or the provider token file) as for
every live run.

```bash
python tools/run_session_baselines.py --config configs/scenarios/all-claude-mem.json
```

## What runs

One local claude-mem install per scenario family: its own `HOME`,
`CLAUDE_MEM_DATA_DIR` (SQLite) and worker port under
`<out_dir>/<name>/claude_mem_work/<run_token>/<scenario>/`. The worker is
started with claude-mem's own `start` command and stopped at the end of the
family.

**Writes.** The recorded session is replayed through the shipped Codex
hooks, in the order Codex fires them, with one Codex session per family:

| Recorded | Codex hook | claude-mem command |
|---|---|---|
| family start | `SessionStart` (`source: startup`) | `hook codex context` |
| user message | `UserPromptSubmit` (`prompt`) | `hook codex session-init` |
| assistant tool call + its recorded result | `PostToolUse` (`tool_name`, `tool_input`, `tool_response`, `tool_use_id`) | `hook codex observation` |
| assistant text that ends the turn | `Stop` (`last_assistant_message`) | `hook codex summarize` |

claude-mem's observer LLM then turns each tool use into an observation and
each turn into a summary, with its own prompts and defaults. After every
stage memroi waits until the worker is idle: `/api/processing-status` not
processing with an empty queue, the hook spool empty and no
`pending_messages` rows, on consecutive polls.

**Reads.** A probe opens a fresh Codex session in the same project: only
`SessionStart` fires, and its `additionalContext` (claude-mem's context
index: recent sessions, observations and the last summary, under the
shipped context settings) is the memory the agent sees, packed whole line by
line into the shared 4096-token budget. This hook only reads (row counts are
recorded before and after each probe).

**Memory LLM.** `CLAUDE_MEM_PROVIDER=openai-compatible`, pointed at the
family's metering route (`claude-mem-<scenario>`), with the run's model and
endpoint. The route sets the run's `memory_reasoning_effort` on every call,
as for every arm; claude-mem's own effort setting is set too (its
`CLAUDE_MEM_OPENAI_COMPAT_REASONING_EFFORT`, or its `EXTRA_BODY` knob for an
effort it does not list, such as `minimal`). The worker only sees the
route's per-start client key. claude-mem asks for streaming first; the
metering route refuses streaming and claude-mem's own fallback resends
without it (one refused call per worker, counted as `rejected_stream_calls`).

## Deviations (also in the manifest)

- The probe agent has no claude-mem MCP tools (`search`, `timeline`,
  `get_observations`) and no `mem-search` skill: every memroi arm is
  recall-only. The index lists observation titles; full observations are
  normally fetched through those tools, so this arm sees less than a live
  claude-mem user would.
- Hooks take no timestamps: claude-mem stamps events with its own clock, so
  the dates in its index are run dates, not the corpus' dates.
- `PreToolUse` (`file-context`) is not fired during replay: it only injects
  file history into a live agent and stores nothing.
- The hook command is the last line of the registered command
  (`node scripts/bun-runner.js scripts/worker-service.cjs hook codex <event>`
  with `CLAUDE_MEM_CODEX_HOOK=1`); the registered `/bin/sh` wrapper only
  finds the plugin under `~/.claude`.
- `CLAUDE_MEM_CHROMA_ENABLED=false`: Chroma backs only the MCP search tools
  and semantic injection (off by default), neither of which reaches the
  probe; turning it on downloads `chroma-mcp` at run time.
- Telemetry off (`DO_NOT_TRACK=1`, `CLAUDE_MEM_TELEMETRY=0`).
- The probe does not fire `UserPromptSubmit`: with the shipped settings it
  returns no context and would store the probe question in memory.

## Cost and limits

Observer calls settle into the run's budget guard after every stage; one
guard slot is reserved per stage. Caps: 600 hook events per family, 3000
per run (the corpus plans about 2080), barrier timeout 2400 s. The arm
refuses to continue if tool uses were replayed but the metering route saw
no observer call.
