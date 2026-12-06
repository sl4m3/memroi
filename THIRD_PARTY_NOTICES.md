# Third-party notices

No third-party source is vendored into this repository. The memory service and
its stores run as separate container images; the Python harness has no
third-party runtime dependency.

| Component | Role | License | Notes |
|---|---|---|---|
| Mem0 OSS 2.2.1 | Optional memory service in `lab/` | Apache-2.0 | Service image `mem0/mem0-api-server:v2.2.1` in `lab/docker-compose.yml`; no Python client is required |
| PostgreSQL + pgvector | Vector storage in the compose stack | PostgreSQL License | Separate service, not redistributed |
| Neo4j Community | Graph storage in the compose stack | GPLv3 | Separate service, not linked into harness code |
| Python 3.10+ standard library | Harness core | PSF License | `json`, `hashlib`, `decimal`, `urllib`, `argparse` |

The Mem0 service version is pinned by `lab/docker-compose.yml`
(`mem0/mem0-api-server:v2.2.1`); no Python runtime dependency is pinned because
the harness and adapter use only the standard library. Check the upstream
distribution for exact license texts before redistributing any of these
components.

The published real corpus is not a third-party dependency; its provenance and
consent basis are documented in `DATA_PROVENANCE.md`.
