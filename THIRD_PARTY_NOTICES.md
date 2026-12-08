# Third-party notices

No third-party source is vendored into this repository. Services run as
separate processes or containers; the Python harness and adapters use only the
standard library. License statements follow the pinned pilot versions; public
verification date: 2026-12-06.

| Component | Role | License | Notes |
|---|---|---|---|
| Mem0 OSS 2.2.1 | Optional memory service (v0.1) | Apache-2.0 | Service image `mem0/mem0-api-server:v2.2.1` in `lab/docker-compose.yml`; no Python client is required |
| ReMe 0.4.2.3 | Adapter preview arm | Apache-2.0 | Separate service image `ghcr.io/agentscope-ai/reme:0.4.2.3`; HTTP client only, no vendored code. Apache-2.0 verified on main; LICENSE on the pinned tag was not separately checked |
| Cognee 1.6.10 | Adapter preview arm | Apache-2.0 | Separate service image `cognee/cognee:1.6.10`; HTTP client only, no vendored code. Apache-2.0 verified on main; LICENSE on the pinned tag was not separately checked |
| Hindsight 1.2.3 | Adapter preview arm | MIT | Separate service; MIT is sufficient for a process boundary, but the product code is not copied into the harness |
| Zep CE 0.27.2 | Adapter (`adapters/zep.py`) | Apache-2.0 | Separate service (`v1`/`v2` REST); HTTP client only, no vendored code |
| Supermemory Local 0.0.9 | Adapter preview arm | Public repository MIT; **server binary proprietary/lite, SPDX unverified** | The MIT license covers the public repository only. The self-hosted binary is closed source, limited to 10,000 stored documents under its lite license; the service must not be described as MIT. Pilot `v3`/`v4` endpoints sunset on 2026-12-31; live work should use v5. Separate process, no vendoring |
| Claude-Mem 16.0.4 | Adapter preview arm | Apache-2.0 | Bun/Express worker with SQLite and Chroma; separate process, no vendoring. An earlier third-party license claim was disproved by the pinned tag's `LICENSE` |
| LedgerMind 5.0.0 | Adapter preview arm | `protocol/`, `integrations/` and `cloud/`: Apache-2.0; `local/`: BUSL-1.1; closed Core | BUSL-1.1 Licensor Stanislav Zotov, Additional Use Grant for internal tools and non-commercial deployments, Change Date 2029-08-04, Change License GPL-3.0-or-later. Closed Rust Core, Cloud backend, inference and lab code are not in the public repository. Public HTTP/CLI contract only; no linked code, no vendoring; any live run is owner-only with COI disclosure |
| LedgerMind benchmark action-task protocol | Observed wire/scoring contract for the session-baselines contour | Not a code dependency | **Protocol-compatible reimplementation** by the owner of `ledgermind-platform` in `harness/session_action_baselines.py` and `harness/session_action_providers.py`: independently written from the observable contract, no source code copied, no license transferred, no runtime import of `ledgermind_lab`. Lab code is marked all-rights-reserved/private; compatibility is claimed only for the public message and scoring format |
| PostgreSQL + pgvector, Neo4j Community | Storage in the optional compose stack | Upstream community licenses | Separate containers, not linked into harness code and not redistributed here |
| Python 3.10+ standard library | Harness and adapter core | PSF License | `json`, `hashlib`, `decimal`, `urllib`, `argparse` |

The preview adapters pin the versions above; no service image was pulled or
started for v0.2. The harness has no Python runtime dependency. Check the
upstream distribution for exact license texts before redistributing any of
these components. The published real corpus is not a third-party dependency;
its provenance and consent basis are in `DATA_PROVENANCE.md`.
