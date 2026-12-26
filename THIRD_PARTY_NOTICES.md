# Third-party notices

MemROI's harness core is standard-library only (`dependencies = []` in
`pyproject.toml`, Python 3.10+). External memory arms are integrated
through the optional extras, pinned images/binaries/plugins in
`configs/<arm>.json`, and one vendored file (`harness/vendor/`).

License evidence was checked 2026-12-15 against local package metadata
(`.venv` dist-info / installed distributions), PyPI metadata for the
pinned version, or the upstream `LICENSE` file at the pinned tag.
"Not verified" means the license of the pinned version could not be
confirmed in this revision — see the upstream project; do not assume
it. Full digests are pinned in the configs; only short prefixes are
shown here.

## A. Python extras (`pyproject.toml`)

| Package | Extra | License | Evidence |
|---|---|---|---|
| `mem0ai==2.2.1` | `mem0` | Apache-2.0 | dist-info `License-Expression` (installed 2.2.1) |
| `memobase==0.0.27` | `memobase` | Apache-2.0 | upstream `memodb-io/memobase` LICENSE at tag `v0.0.27` (the SDK pin's version) |
| `langmem==0.0.30` | `langmem` | see upstream; **not verified** for the 0.0.30 pin | upstream `langchain-ai/langmem` LICENSE on `main` is MIT; no matching tag was found to verify against the pin |
| `orjson` (unpinned) | `langmem` | MPL-2.0 AND (Apache-2.0 OR MIT) | PyPI classifiers at latest; installed 3.13.0 metadata states the same expression — MemROI does not pin its version |
| `openai==2.6.1` | `langmem` | Apache-2.0 | PyPI metadata for 2.6.1 (classifier: `License :: OSI Approved :: Apache Software License`) |
| `graphiti-core[falkordb]==0.32.0` | `graphiti` | Apache-2.0 | `getzep/graphiti` LICENSE at tag `mcp-v1.1.5` (that tag's lockfile pins core 0.32.0) |
| `pydantic-settings>=2` | `graphiti` | MIT | installed dist-info (2.14.1); MemROI pins only a lower bound |
| `pyyaml>=6` | `graphiti` | MIT | installed dist-info (6.0.4); MemROI pins only a lower bound |
| `mnemocore==8.1.0` | `mnemocore` | MIT | `RobinALG87/MnemoCore-Persistent-Cognitive-Ai-Memory` LICENSE at tag `v8.1.0` (`0a9727d`); zero runtime dependencies |

`pytest` is not part of any extra. Transitive dependencies of the
extras (for example `trustcall`, used by LangMem) are not listed here;
their licenses were not verified in this revision.

## B. External products, images, binaries, plugins (per arm)

Pin source: `configs/<arm>.json` (`image`, `plugin`, `server`,
`package`, `release` fields), with full digests there.

| Arm / component | Pin | License |
|---|---|---|
| `mem0_oss` | in-process extra (Table A) | see Table A |
| `langmem` | in-process extra (Table A); `trustcall` arrives transitively | see Table A; trustcall not verified |
| `cognee` image | `cognee/cognee:1.6.10@sha256:b000b272…` | Apache-2.0 (LICENSE at tag `v1.6.10`) |
| `cognee` plugin | `topoteretes/cognee-integrations` 1.8.2, commit `3c7614cf…`, tarball `81ccff0a…` | see upstream; not verified in this revision |
| `hindsight` image | `images.hindsight.ai/hindsight:0.10.2-slim@sha256:5b4211d9…` | MIT (LICENSE at tag `v0.10.2`) |
| `hindsight` database | `timescale/timescaledb-ha:pg17@sha256:92e315f9…` | see upstream; not verified |
| `hindsight` plugin | `@vectorize-io/hindsight-coding-agents` 0.9.1 | see upstream; not verified |
| `honcho` image | `ghcr.io/plastic-labs/honcho:v3.8.0@sha256:4ceff9c3…` | AGPL-3.0 (LICENSE at tag `v3.8.0`) |
| `honcho` database/cache | `pgvector/pgvector:pg15`, `redis:8.2` (digest-pinned) | see upstream; not verified |
| `honcho` plugin | `@honcho-ai/codex-honcho` 0.1.1 | see upstream; not verified |
| `letta` image | `letta/letta:0.34.98@sha256:6d7c7015…` | see upstream; not verified at the pinned tag (LICENSE on `main` of `letta-ai/letta` is Apache-2.0) |
| `letta-code` package | `@letta-ai/letta-code` 0.34.98, tarball `a8acc552…` | Apache-2.0 (LICENSE at tag `v0.34.98`) |
| `agent-trajectory` | 0.5.0 (wheel sha256 in config) | see upstream (PyPI); not verified in this revision |
| vendored Letta dream prompt | `harness/vendor/letta_dream_prompt_0.34.98.md`, sha256 `191872e3…` | vendored prompt text; upstream Letta Code is Apache-2.0 (above) |
| `reme` image | `ghcr.io/agentscope-ai/reme:0.4.2.3@sha256:b2ef47a4…` | Apache-2.0 (LICENSE at tag `v0.4.2.3`); plugin ships in the same repository |
| `memobase` image | `ghcr.io/memodb-io/memobase:0.0.42@sha256:1647d7c7…` | Apache-2.0 (LICENSE at tag `v0.0.42`) |
| `memobase` database/cache | `pgvector/pgvector:pg17`, `redis:7.4` (digest-pinned) | see upstream; not verified |
| `graphiti` MCP server | 1.1.5, commit `231ebdcf…` (per-file sha256 in config) | Apache-2.0 (LICENSE at tag `mcp-v1.1.5`) |
| `graphiti` database | `falkordb/falkordb:v4.24.0@sha256:d5352cbd…` | see upstream; not verified in this revision |
| `claude_mem` package | npm `claude-mem` 17.3.5, tarball `430e03e7…` | Apache-2.0 (license field in `configs/claude_mem.json`) |
| `supermemory` server | binary 0.0.9, per-platform sha256 in config | see `LICENSING.md` (proprietary/lite server binary); upstream repo LICENSE on `main` is MIT, but coverage of the pinned `server-v0.0.9` binary was not verified — treat as not verified |
| `supermemory` plugin | `codex-supermemory` 1.2.1, tarball `e15201e2…` | see upstream; not verified in this revision |
| `ledgermind` | release 5.7.0, bundle sha256 `0a72e3da…` | BUSL-1.1 for `local/`; Rust Core closed; live runs owner-only (see `GOVERNANCE.md` / `LICENSING.md`) |
| `loom` image | `ghcr.io/clickhouse/loom:1.4.2@sha256:4996cffa…` | Apache-2.0 (image label `org.opencontainers.image.licenses` at tag `v1.4.2`) |
| `loom-extractor` image | `ghcr.io/clickhouse/loom-extractor:1.4.2@sha256:c89d1899…` | Apache-2.0 (same label at tag `v1.4.2`) |
| `loom` database | `clickhouse/clickhouse-server:26.9.18.11@sha256:e5bc0bf2…` | see upstream; not verified in this revision |
| `loom` plugin | `integrations/codex-plugin` 1.2.158 (per-file sha256 in config) | Apache-2.0 (`plugin.json` license at tag `v1.4.2`) |
| `mnemocore` | `mnemocore==8.1.0` (tag `v8.1.0`, commit `0a9727d`) | MIT (`LICENSE` at tag `v8.1.0`; zero runtime dependencies) |
| `kyb_journal` | `alex09x/kyb` tag `v0.10.9`, commit `1d9f0f5a…`, built from source | MIT (`LICENSE` at tag `v0.10.9`) |
| `kyb_journal` embedding model | `onnx-community/granite-embedding-97m-multilingual-r2-ONNX` at `536a9f24…` (per-file sha256 in config) | Apache-2.0 (model card at that revision) |

## Notes

- **Python 3.10+ standard library** — PSF License. Harness core only.
- **LedgerMind benchmark action-task protocol** — observed wire/scoring
  contract for the session-baselines contour. **Protocol-compatible
  reimplementation** by the owner of `ledgermind-platform` in
  `harness/session_action_baselines.py` and
  `harness/session_action_providers.py`: independently written from the
  observable contract, no source code copied, no license transferred,
  no runtime import of `ledgermind_lab`. Lab code is
  marked all-rights-reserved/private; compatibility is claimed only for
  the public message and scoring format.
- Exactly one file is vendored: `harness/vendor/letta_dream_prompt_0.34.98.md`
  (sha256 pinned in `configs/letta.json`).
- The published real corpus is not a third-party dependency; its
  provenance and consent basis are in `DATA_PROVENANCE.md`.
