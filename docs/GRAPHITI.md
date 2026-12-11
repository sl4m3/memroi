# Graphiti arm (`graphiti`)

[Graphiti](https://github.com/getzep/graphiti) (Zep, Apache-2.0) is a
temporal knowledge-graph memory. Its developer's integration for coding
agents is the **Graphiti MCP server** (`mcp_server/` in the same repo).
The arm runs Graphiti the way that server does, with the server's own
code from a pinned checkout wherever the server has code for it.

## What is pinned

| Piece | Pin |
| --- | --- |
| MCP server | tag `mcp-v1.1.5`, commit `231ebdcf6409c7e9bcf57bea328108cd64297777` |
| graphiti-core | `0.32.0` (what `mcp-v1.1.5/mcp_server/uv.lock` pins; `pip install '.[graphiti]'`) |
| Graph database | FalkorDB, the server's default, `falkordb/falkordb:v4.24.0` by digest |
| Server files the adapter loads | sha256 per file in `configs/graphiti.json` (`mcp_server.file_sha256`) |

A different checkout or graphiti-core version fails at start, not
silently.

## What comes from the developer, unchanged

- LLM, embedder and cross-encoder clients: built by the server's
  `services/factories.py` from the server's `config/schema.py`. For an
  OpenAI-compatible endpoint that is not api.openai.com the factory
  picks `OpenAIGenericClient` (`structured_output_mode: json_schema`),
  temperature unset, `max_tokens` 4096: the server defaults.
- Cross-encoder: for `provider="openai"` the server's
  `CrossEncoderFactory` returns graphiti-core's `OpenAIRerankerClient`
  pointed at the same metering proxy (core default model
  `gpt-4.1-mini` while its config model is unset; this adapter pins
  the client's model to the run model). The RRF paths used here —
  `add_episode` candidate search and `search`/`search_nodes` — never
  call its `rank()`, so no reranker calls are made or metered and the
  local BGE fallback weights are never downloaded. Startup asserts
  this client type, so a factory-default change fails loud instead of
  silently downloading BGE.
- Entity types: the ten listed in the server's `config/config.yaml`
  (Preference, Requirement, Procedure, Location, Event, Organization,
  Document, Topic, Person, Object), built by the server's
  `build_entity_types` (its rich models from `models/entity_types.py`).
  No edge types (none shipped).
- Writes: the `add_memory` tool path, `Graphiti.add_episode` with
  `source=message`, sequential per `group_id` like the server queue,
  `update_communities=false`. Contradicting facts are invalidated inside
  `add_episode` (Graphiti's temporal edges); there is no separate
  reflection step.
- Reads: facts first, then nodes — `search_memory_facts`
  (`EDGE_HYBRID_SEARCH_RRF`, 10 facts, the tool default) plus
  `search_nodes` (`NODE_HYBRID_SEARCH_RRF`, 10 nodes, tool default; no
  node-label/type filter is set). Rendering is per item in
  graphiti-core's key layout — `FACT` lines (`fact`/`valid_at`/
  `invalid_at`), then `ENTITY` lines (`entity_name`/`summary`) — under
  the core's FACTS/ENTITIES preamble only: no EPISODES/COMMUNITIES
  sections and no core context-string section headers. Whole items
  are injected with no benchmark cap (the tool defaults `max_facts` 10
  and `max_nodes` 10 are the only limits).
- `SEMAPHORE_LIMIT` 10 (server default) as `max_coroutines`.

## Where the benchmark differs from a live MCP session

- No MCP transport and no agent choosing what to store: every recorded
  round becomes one episode (`user: …` / `assistant: …` lines) with its
  real recorded time as `reference_time`.
- Tool calls and tool results are not fed.
- Communities are not built (`build_communities` is a separate tool and
  the server's search tools never read communities). Set
  `graphiti.build_communities_after_stage: true` to build them after
  each stage.
- One FalkorDB graph per scenario family (`memroi-<run>-<scenario>`).
- Every LLM and embedding call goes through a memroi metering proxy
  (one gateway route per family) for exact cost and the run-wide rate
  limit; the shared `memory_reasoning_effort` is applied there in the
  provider's own style (`reasoning_style` derived from the resolved
  base_url).

## Running it

```bash
# 1. Pinned MCP server checkout (only read, never run as a server)
git clone --branch mcp-v1.1.5 https://github.com/getzep/graphiti ~/Проекты/graphiti-mcp-1.1.5-src
export GRAPHITI_MCP_ROOT=~/Проекты/graphiti-mcp-1.1.5-src/mcp_server

# 2. FalkorDB
docker run -d --name memroi-falkordb -p 6379:6379 \
  falkordb/falkordb:v4.24.0@sha256:d5352cbd4059f7fe38cf04c431f5507510e22f4bde8057675ede323c6a96d7ec

# 3. Python deps
pip install -e '.[graphiti]'

# 4. Run (model key, embeddings endpoint and token as for the other arms)
python tools/run_session_baselines.py --config configs/scenarios/all-graphiti.json
```

`GRAPHITI_MCP_ROOT=… pytest tests/test_graphiti_backend.py` also checks
your checkout against the pinned digests.
