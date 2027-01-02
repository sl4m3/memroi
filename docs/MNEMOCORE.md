# MnemoCore (`mnemocore`)

`mnemocore` runs [MnemoCore](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)
(`RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory`, MIT, zero runtime
dependencies, Python 3.10+ stdlib only) locally as a single-file SQLite memory
engine using its shipped read-only stdio MCP server (`mnemocore-mcp`).

## Pin & setup

- **Package pin:** `mnemocore==9.0.0` (git tag `v9.0.0`, commit
  `1651a7dc43a2e218cc669ce8df1c76a2afec7700`)
- **Optional extra:** `pip install '.[mnemocore]'`
- **No external services:** runs completely locally with zero Docker
  containers, zero daemon processes, zero LLM calls, and zero paid embedding
  calls (`embedder=None`, `semantic_weight=0.0`).
- **Config template:** `configs/mnemocore.json`
- **Scenario config:** `configs/scenarios/all-mnemocore.json`

## Shipped wiring (`v9.0.0`)

- **MCP surface:** `V3StdioMCPServer.open(db_path, scope=scope, allow_write=False, allow_export=False, time_zone=UTC)`
  (`src/mnemocore/mcp/v3_stdio.py:2255-2289, 2431-2521`), which wraps
  `AgentMemory` + `ScopedProjectionStore.for_main_db(..., read_only=True)` +
  `HybridMemoryRuntime(..., decay=DecayConfig.kind_aware())` (`min_factor=0.9`,
  `src/mnemocore/hybrid/retrieval.py:586-591`; `enable_ppr=False`,
  `src/mnemocore/hybrid/runtime.py:893, 1006`; UTC default for Python callers
  at `runtime.py:933`; empty date-period fallback via `_recall_all_dates`,
  `runtime.py:1418`).
- **Exposed read-only probe tools (3 default core tools, verbatim from `server.list_tools()`):**
  `memory_search`, `memory_get`, `memory_history` (`DEFAULT_TOOL_SET = "core"`,
  `v3_stdio.py:255`; all 11 read-only tools remain in `READ_ONLY_TOOL_NAMES` at
  `v3_stdio.py:222`). Write tools are hard-blocked inside `V3StdioMCPServer`
  itself (`allow_write=False`).
- **Default v9.0.0 response settings:** `response_format="compact"`
  (`v3_stdio.py:373`), `max_total_chars=4_000` with newest-first match-centered
  excerpts (`v3_stdio.py:379`, `src/mnemocore/hybrid/snippets.py`),
  `MAX_CALLER_TOTAL_CHARS = 12_000` clamping caller overrides above `12_000` or
  `0` (`v3_stdio.py:383, 2869-2883`), `DEFAULT_GUARANTEE_TOP = 5`
  (`v3_stdio.py:385`), `memory_get` paging at `DEFAULT_GET_CHARS = 4_000` or
  focused passage retrieval with `query` within `DEFAULT_FOCUS_CHARS = 3_000`
  (`v3_stdio.py:389, 392, 435`), and `later_related=2`
  (`src/mnemocore/hybrid/later.py:43`, `_MAX_ACTIVE_QUERIES = 16` at `:59`).
  For compact tool calls (`memory_search`, `memory_get`, `memory_history`), the
  in-process adapter calls `await server.render_compact(tool_name, payload)`
  (`v3_stdio.py:2578-2595`, documented at `docs/API.md:233-240`) — the exact
  same framed plain-text renderer invoked by stdio `handle_message()`
  (`v3_stdio.py:3669-3681`). Explicit `memory_search(..., response_format="full")`
  returns compact JSON matching `_json_text()` (`v3_stdio.py:1271-1274`). With
  `mnemocore` installed, `tests/test_mnemocore_backend.py` compares in-process
  tool definitions and outputs byte-for-byte against a real `mnemocore-mcp`
  subprocess.
- **Tool cap:** `DEFAULT_MEMORY_TOOL_MAX_CALLS = 8` per probe via
  `CallableMemoryTools`.

## Declared deviations

1. **Tool-backed standalone MCP-only (no prompt hook):** The `pip install mnemocore`
   package and standalone `mnemocore-mcp` server (`Any MCP client` / Official
   MCP Registry entry) expose read-only MCP tools with no automatic prompt
   injection. MnemoCore 9.0.0 also ships optional client plugins for Claude
   Code, Codex, and Gemini CLI that wire the experimental `mnemocore recall-hook`
   (`docs/CLI.md:221`, `docs/ROADMAP.md:101`); that hook is off in a plain
   package/MCP install and is not enabled here, so `recall()` continues to
   return an empty `MemoryContext` (tool-backed MCP-only, mirroring `graphiti`
   and `kyb_journal`). The MCP server's `instructions` text is not added to the
   probe prompt.
2. **In-process and UTC:** Tools run in the harness process instead of a
   separate stdio process and count days / format dates in UTC, the default for
   Python callers (`runtime.py:933`), whereas the `mnemocore-mcp` CLI defaults
   to the host computer's local time zone unless `--timezone UTC` or
   `MNEMOCORE_TIMEZONE=UTC` is set.
3. **Programmatic ingest without LLM extraction or synthetic `supersede()`:**
   During harness ingest, each segment's dialogue and compact tool-event lines
   are appended verbatim via `SyncAgentMemory.remember(..., kind="observation")`
   (`MemoryKind.OBSERVATION`) with `--admission off` (shipped server default,
   `v3_stdio.py:3862-3866`). Because `remember()` is pure append
   (`sqlite_writes.py:517-760`), overwritten facts remain active observations
   unless superseded by a caller. We deliberately do not add an LLM extractor
   or synthetic `supersede()` heuristics.
4. **Timestamps:** Recorded message epoch timestamps (when present) are passed
   as ISO-8601 UTC `observed_at` and `valid_from`; omitted on logical-clock
   families (`drop_timestamps=True`).
5. **Chunking over `MAX_CONTENT_LENGTH`:** Messages exceeding MnemoCore's
   shipped `MAX_CONTENT_LENGTH = 100_000` (`models.py:20`) are split
   sequentially into ordered chunks so no text is silently dropped.
6. **Cost status:** Zero LLM or embedding spend. `memory_cost_status` stays
   `"not_applicable"` with `memory_cost_usd` omitted so `run_summary.py`
   reports `cost_complete=True` and `comparable=True` identically to
   `sqlite_fts5`.
7. **Store retention:** One SQLite DB per family under `work_dir`, obeying
   global `KEEP_STORE_DEFAULT = "always"`.

## Local verification

```bash
python3 -m pytest tests/test_mnemocore_backend.py -q
python3 -m compileall -q harness tools examples/mini-15-rounds
python3 tools/check_data.py
```
