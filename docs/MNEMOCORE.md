# MnemoCore (`mnemocore`)

`mnemocore` runs [MnemoCore](https://github.com/RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory)
(`RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory`, MIT, zero runtime
dependencies, Python 3.10+ stdlib only) locally as a single-file SQLite memory
engine using its shipped read-only stdio MCP server (`mnemocore-mcp`).

## Pin & setup

- **Package pin:** `mnemocore==8.1.0` (git tag `v8.1.0`, commit
  `0a9727dc36e406cfd2d74c0a1b3f76d1928b25d7`)
- **Optional extra:** `pip install '.[mnemocore]'`
- **No external services:** runs completely locally with zero Docker
  containers, zero daemon processes, zero LLM calls, and zero paid embedding
  calls (`embedder=None`, `semantic_weight=0.0`).
- **Config template:** `configs/mnemocore.json`
- **Scenario config:** `configs/scenarios/all-mnemocore.json`

## Shipped wiring (`v8.1.0`)

- **MCP surface:** `V3StdioMCPServer.open(db_path, scope=scope, allow_write=False, allow_export=False)`
  (`src/mnemocore/mcp/v3_stdio.py:1830-1844`), which wraps `AgentMemory` +
  `ScopedProjectionStore.for_main_db(..., read_only=True)` +
  `HybridMemoryRuntime(..., decay=DecayConfig.kind_aware())` (`min_factor=0.9`,
  `src/mnemocore/hybrid/retrieval.py:710,715`; `enable_ppr=False`,
  `src/mnemocore/hybrid/runtime.py:762`; empty date-period fallback via
  `_recall_all_dates`, `runtime.py:452-460,1092-1105`).
- **Exposed read-only probe tools (3 default core tools, verbatim from `server.list_tools()`):**
  `memory_search`, `memory_get`, `memory_history` (`DEFAULT_TOOL_SET = "core"`,
  `v3_stdio.py:211, 214-221`; all 11 read-only tools remain in
  `READ_ONLY_TOOL_NAMES` at `v3_stdio.py:178-192`). Write tools are
  hard-blocked inside `V3StdioMCPServer` itself (`allow_write=False`).
- **Default v8.1.0 response settings:** `response_format="compact"`
  (`v3_stdio.py:328`), `max_total_chars=6_000` with match-centered excerpts,
  `MAX_CALLER_TOTAL_CHARS = 12_000` clamping caller overrides above `12_000` or
  `0` (`v3_stdio.py:333, 337, 1976-1994`), and `DEFAULT_GUARANTEE_TOP = 5`
  (`v3_stdio.py:339`, `src/mnemocore/hybrid/snippets.py:1-10`), `memory_get`
  paging at `DEFAULT_GET_CHARS = 12_000` (`v3_stdio.py:343`), and
  `later_related=2` (`src/mnemocore/hybrid/later.py:30`). In `v8.1.0`,
  `structuredContent` is omitted on compact `memory_search` stdio replies
  (`v3_stdio.py:2777`); this adapter calls `call_tool()` directly, which is
  unchanged.
- **Tool cap:** `DEFAULT_MEMORY_TOOL_MAX_CALLS = 8` per probe via
  `CallableMemoryTools`.

## Declared deviations

1. **Tool-backed MCP-only:** MnemoCore ships no auto-capture plugin (only an
   opt-in `mnemocore-v3 recall-hook` template in `integrations/README.md`).
   Accordingly, `recall()` returns an empty `MemoryContext` (tool-backed
   MCP-only, mirroring `graphiti`).
2. **Programmatic ingest without LLM extraction or synthetic `supersede()`:**
   During harness ingest, each segment's dialogue and compact tool-event lines
   are appended verbatim via `SyncAgentMemory.remember(..., kind="observation")`
   (`MemoryKind.OBSERVATION`) with `--admission off` (shipped default, `v3_stdio.py:2900-2903`). Because
   `remember()` is pure append (`sqlite_writes.py:491-709`), overwritten facts
   remain active observations unless superseded by a caller. We deliberately do
   not add an LLM extractor or synthetic `supersede()` heuristics.
3. **Timestamps:** Recorded message epoch timestamps (when present) are passed
   as ISO-8601 UTC `observed_at` and `valid_from`; omitted on logical-clock
   families (`drop_timestamps=True`).
4. **Chunking over `MAX_CONTENT_LENGTH`:** Messages exceeding MnemoCore's
   shipped `MAX_CONTENT_LENGTH = 100_000` (`models.py:20`) are split
   sequentially into ordered chunks so no text is silently dropped.
5. **Cost status:** Zero LLM or embedding spend. `memory_cost_status` stays
   `"not_applicable"` with `memory_cost_usd` omitted so `run_summary.py`
   reports `cost_complete=True` and `comparable=True` identically to
   `sqlite_fts5`.
6. **Store retention:** One SQLite DB per family under `work_dir`, obeying
   global `KEEP_STORE_DEFAULT = "always"`.

## Local verification

```bash
python3 -m pytest tests/test_mnemocore_backend.py -q
python3 -m compileall -q harness tools examples/mini-15-rounds
python3 tools/check_data.py
```
