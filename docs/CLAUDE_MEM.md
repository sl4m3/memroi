# claude-mem arm (`claude_mem`)

[claude-mem](https://github.com/thedotmack/claude-mem) (npm `claude-mem`,
Apache-2.0) is a persistent-memory plugin for coding agents with official
Codex CLI support. memroi runs it the way it runs under Codex: through the
hooks it registers with Codex, its own local worker, its own MCP search
tools for the agent and its local Chroma vector search. Nothing here uses a
cloud service; at run time the only network egress is the memroi metering
route to the run's model endpoint (plus the one-time Chroma download below).

## Pins

- npm `claude-mem` **17.3.5**, tarball sha256
  `430e03e7b0f57a3ec1433172e077d9c5019229913ec2ac2b6651e23706514e7c`.
  The tarball pin is enforced at prepare when the tarball is present
  at its expected path beside the unpacked tree
  (`<dir>/claude-mem-17.3.5.tgz` next to `package/`; see Setup) — a
  present-but-wrong tarball stops the run before any worker starts.
  When the tarball is absent (only the unpacked tree was kept) the
  pin is recorded in the manifest only, and the four plugin-file pins
  below are the enforced integrity check.
- sha256 of every plugin file the adapter runs, checked at prepare:
  `scripts/worker-service.cjs`, `scripts/bun-runner.js`,
  `scripts/mcp-server.cjs`, `hooks/codex-hooks.json`
  (`configs/claude_mem.json`). A different build
  stops the run before any spend. The worker's `/api/health` version must
  also be 17.3.5.
- Hook timeouts are read from the pinned `codex-hooks.json` (what Codex
  itself enforces): SessionStart 20 s, UserPromptSubmit 20 s,
  PostToolUse 5 s, Stop 60 s.
- Chroma runs in the environment the pinned worker itself asks uvx for:
  Python 3.13, `chroma-mcp==0.2.6`, `chromadb==1.5.9`, `onnxruntime>=1.20`,
  `protobuf<7`, `pydantic<2.14`, packages no newer than
  2026-11-25T00:00:00Z. memroi checks these pins are in the pinned worker
  before it downloads anything.

## Setup (once per machine)

```bash
mkdir -p ~/.cache/memroi/claude-mem-17.3.5 && cd ~/.cache/memroi/claude-mem-17.3.5
npm pack claude-mem@17.3.5
sha256sum claude-mem-17.3.5.tgz   # must print 430e03e7…514e7c
tar xzf claude-mem-17.3.5.tgz     # -> package/plugin
```

Requirements: `node` (22+) and `bun` on `PATH` (claude-mem's own
`bun-runner.js` starts the worker with bun), and
[uv](https://docs.astral.sh/uv/) (`uvx` on `PATH` or `~/.local/bin`, or set
`MEMROI_UVX`) for Chroma. The plugin's `node_modules` are
not needed: `worker-service.cjs` is a self-contained bundle. Set
`CLAUDE_MEM_PLUGIN_ROOT` if you unpack elsewhere, `MEMROI_NODE` for a
non-default node, `CLAUDE_MEM_CACHE_DIR` to move the Chroma download cache
(default `~/.cache/memroi/claude-mem-17.3.5/cache`), and `MODEL_API_KEY` (or
the provider token file) as for every live run.

Before the families start, the runner downloads claude-mem's chroma-mcp
environment (about 500 MB) and Chroma's default ONNX embedding model
(`all-MiniLM-L6-v2`, about 170 MB unpacked) once into that cache. Later runs
reuse it. Every family links its `~/.cache/chroma` to the cached model and
shares uv's cache, so parallel workers never download at the same time.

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
processing with an empty queue, the hook spool empty, no
`pending_messages` rows and every row indexed in Chroma, on consecutive
polls. The Chroma check is claude-mem's own index-lag rule: per project,
rows above the watermark in `chroma-sync-state.json` plus its pending ids.

**Reads.** A probe opens a fresh Codex session in the same project: only
`SessionStart` fires, and its `additionalContext` (claude-mem's context
index: recent sessions, observations and the last summary, under the
shipped context settings) is the memory the agent sees, packed whole line by
line into the shared 4096-token budget. This hook only reads (row counts are
recorded before and after each probe).

**Search tools.** The probe agent also gets claude-mem's own MCP search
tools, served by the plugin's `scripts/mcp-server.cjs` (started the way the
plugin's `.mcp.json` starts it, one per family, talking to that family's
worker). The agent sees them next to the task's tools, with the server's own
names, descriptions and input schemas:

| Tool | What it does (server's description, short) |
|---|---|
| `search` | Smart search, step 1: an index of matching observations, sessions and prompts (SQLite full text plus Chroma) |
| `timeline` | Step 2: context around a result |
| `get_observations` | Step 3: full observations for chosen ids |
| `dumb_search` | One-call lookup, fast but shallow |
| `get_tool_uses` | Raw recorded tool input and output for chosen ids |
| `important_workflow` | The three-step workflow, as text |

Only tools the server marks `readOnlyHint: true` can be listed in
`mcp.tools`; memroi checks this against the live server. Searches run
locally (SQLite and Chroma with local embeddings) and make no memory-LLM
calls. Each search is one more agent turn: its tokens and cost are counted
with the rest of the agent's calls. Searches do not use the task's action
budget (12 actions); a probe may make up to 8 (`mcp.max_calls_per_probe`),
and a search past that counts as an invalid task action. The 4096-token
budget still applies to the context injected at the start.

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

- The agent gets only the read-only search tools above. Not offered:
  write tools (`save_memory`, `work_state_write`, `import_review_cards`,
  the corpus tools), because one probe must not change the next probe's
  memory; the code-outline tools (`smart_search`, `smart_unfold`,
  `smart_outline`), which read source files, not memory; Review Stack and
  `session_start_context` (the injected context already covers it).
- The MCP server's instructions and the plugin's skills (`mem-search` and
  others) are not added to the agent prompt. The instructions are mostly
  about the work-state write tools; the search workflow is in the tools'
  own descriptions.
- Tool arguments reach memroi as strings (the probe protocol) and are
  converted to the type each tool's own schema declares.
- Hooks take no timestamps: claude-mem stamps events with its own clock, so
  the dates in its index are run dates, not the corpus' dates.
- `PreToolUse` (`file-context`) is not fired during replay: it only injects
  file history into a live agent and stores nothing.
- The hook command is the last line of the registered command
  (`node scripts/bun-runner.js scripts/worker-service.cjs hook codex <event>`
  with `CLAUDE_MEM_CODEX_HOOK=1`); the registered `/bin/sh` wrapper only
  finds the plugin under `~/.claude`.
- Chroma is on, as shipped. Its first download happens once per machine
  before the families start (see Setup), not inside a family.
- Telemetry off (`DO_NOT_TRACK=1`, `CLAUDE_MEM_TELEMETRY=0`).
- The probe does not fire `UserPromptSubmit`: with the shipped settings it
  returns no context and would store the probe question in memory.

## Cost and limits

Observer calls settle into the run's budget guard after every stage; one
guard slot is reserved per stage, plus up to 8 agent calls per probe for
searches. Caps: 600 hook events per family, 3000
per run (the corpus plans about 2080), barrier timeout 2400 s. The arm
refuses to continue if tool uses were replayed but the metering route saw
no observer call.
