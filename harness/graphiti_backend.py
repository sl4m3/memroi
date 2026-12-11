"""Graphiti memory arm (``graphiti``) as its developer ships it for agents.

Graphiti (getzep/graphiti, Apache-2.0) is a temporal knowledge-graph
memory library. Its developer's integration for coding agents is the
Graphiti MCP server (``mcp_server/`` in the same repository). This
adapter reproduces what that server does, using the server's own code
from a pinned checkout wherever the server has code for it:

- **Pins.** MCP server release ``mcp-v1.1.5`` (commit ``231ebdcf``),
  whose ``uv.lock`` pins ``graphiti-core 0.32.0``; FalkorDB, the
  server's default graph database. ``configs/graphiti.json`` pins the
  sha256 of every server file the adapter loads, so a different
  checkout fails at load time instead of silently running.
- **Clients.** LLM, embedder and cross-encoder clients are built by
  the server's own ``services.factories`` (``LLMClientFactory``,
  ``EmbedderFactory``, ``CrossEncoderFactory``) from the server's own
  ``config.schema`` models. For an OpenAI-compatible endpoint that is
  not api.openai.com the factory picks ``OpenAIGenericClient`` with
  the configured ``structured_output_mode`` -- exactly what the server
  does for such endpoints. Temperature is the server default (unset).
- **Entity types.** The ten entity types listed in the server's
  shipped ``config/config.yaml`` (Preference, Requirement, Procedure,
  ...), built by the server's ``utils.type_config.build_entity_types``
  (which prefers the server's rich models in ``models.entity_types``).
- **Writes** follow the server's ``add_memory`` tool -> its
  ``QueueService``: one ``Graphiti.add_episode`` per episode,
  sequential per ``group_id``, ``update_communities=False`` (tool
  default), no ``previous_episode_uuids`` (core picks the context
  episodes itself). ``reference_time`` is the real recorded time of
  the round (shared benchmark setting; the tool accepts it).
- **Reads** run facts first, then nodes (the code's actual order, not
  the ``docs/cursor_rules.md`` "search nodes ... search facts too"
  workflow order): one ``search_memory_facts`` (``Graphiti.search`` ->
  EDGE_HYBRID_SEARCH_RRF, tool default ``max_facts=10``) plus one
  ``search_nodes`` (``Graphiti.search_`` with NODE_HYBRID_SEARCH_RRF,
  tool default ``max_nodes=10``; no node-label/type filter is set --
  the tool default). Rendering is per item in graphiti-core's key
  layout, not ``search_results_to_context_string`` output: ``FACT``
  lines (``fact``/``valid_at``/``invalid_at`` JSON), then ``ENTITY``
  lines (``entity_name``/``summary``), under the FACTS/ENTITIES
  preamble copied from core only -- no EPISODES/COMMUNITIES sections
  and no core context-string section headers. Whole items are injected
  in rank order with no benchmark injection cap (the tool defaults
  max_facts=10 and max_nodes=10 are the only limits).

Deviations from a live MCP session, all forced by the benchmark:

- There is no MCP transport and no agent deciding *what* to store:
  the harness replays the recorded history, one episode per round,
  ``source=message`` with ``user: ...`` / ``assistant: ...`` lines (the
  speaker format graphiti-core's message extraction expects). Tool
  calls and tool results are not conversation messages and are not
  fed (no Graphiti integration feeds raw tool output; see
  ``GRAPHITI_RENDER_DEVIATION``).
- The probe reads once, with the task text as the query, like every
  other arm.

Reflection: graphiti-core resolves and invalidates contradicting facts
inside ``add_episode`` itself (its temporal consolidation). Community
building is a separate, optional operation (``build_communities``
tool); the server's search tools never read communities, so it is off
by default (``graphiti.build_communities_after_stage``).

LLM and embedding traffic goes through one memroi metering proxy per
family (exact per-family token/cost accounting; the run's provider
rate table; the run-wide egress bucket when routed through the
gateway). Secrets are resolved from env vars or token files in memory
only and never written to manifests.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError, resolve_secret
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
    token_count,
)

GRAPHITI_CORE_VERSION = "0.32.0"
GRAPHITI_MCP_VERSION = "1.1.5"
GRAPHITI_INGEST_FORMAT = "graphiti_message_episode_per_round_v1"
GRAPHITI_RENDER_DEVIATION = (
    "graphiti: one episode per recorded round (source=message, "
    "'user: ...'/'assistant: ...' lines, real round time as "
    "reference_time); tool calls/results not fed (no Graphiti "
    "integration feeds raw tool output; the MCP server stores what the "
    "agent chooses to write); no MCP transport; probe reads = "
    "search_memory_facts + search_nodes with the MCP tool defaults"
)

# graphiti-core and the MCP server's files the adapter imports. Their
# sha256 pins live in configs/graphiti.json (mcp_server.file_sha256).
_MCP_FILES = (
    "config/config.yaml",
    "docs/cursor_rules.md",
    "src/graphiti_mcp_server.py",
    "src/config/schema.py",
    "src/services/factories.py",
    "src/services/queue_service.py",
    "src/utils/type_config.py",
    "src/models/entity_types.py",
    "src/models/edge_types.py",
)

# Logical clock for fixtures without recorded times (legacy mini
# corpus): 2026-01-01T00:00:00Z + one minute per round ordinal.
_LOGICAL_EPOCH = 1767225600.0

_GROUP_RE = re.compile(r"[^A-Za-z0-9_-]+")

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "graphiti_core",
        "mcp_server",
        "database",
        "llm",
        "embedding",
        "graphiti",
        "recall",
        "limits",
    }
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedGraphitiConfig:
    core_version: str
    mcp_version: str
    mcp_commit: str
    mcp_root: str
    mcp_file_sha256: dict[str, str]
    db_provider: str
    db_host: str
    db_port: int
    db_username: str | None
    db_password_env: str | None
    db_image: str
    db_image_digest: str
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    llm_max_tokens: int
    llm_temperature: float | None
    llm_structured_output_mode: str
    embedding_base_url: str
    embedding_model: str
    embedding_dimensions: int
    embedding_api_key_env: str | None
    embedding_api_key_token_file: str | None
    semaphore_limit: int
    update_communities: bool
    build_communities_after_stage: bool
    max_facts: int
    max_nodes: int
    max_episodes_per_family: int
    max_episodes_per_run: int
    episode_timeout_s: float
    search_timeout_s: float
    startup_timeout_s: float

    @property
    def image_ref(self) -> str:
        return f"{self.db_image}@{self.db_image_digest}"

    def redacted_dict(self) -> dict[str, Any]:
        """Digest input: secret references only, never values."""

        return {
            "graphiti_core": {"version": self.core_version},
            "mcp_server": {
                "version": self.mcp_version,
                "commit": self.mcp_commit,
                "file_sha256": dict(sorted(self.mcp_file_sha256.items())),
            },
            "database": {
                "provider": self.db_provider,
                "host": self.db_host,
                "port": self.db_port,
                "username": self.db_username,
                "password_env": self.db_password_env,
                "image": self.image_ref,
                "graph": "<group_id>",
            },
            "llm": {
                "provider": "openai",
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "api_key": None,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
                "max_tokens": self.llm_max_tokens,
                "temperature": self.llm_temperature,
                "structured_output_mode": self.llm_structured_output_mode,
            },
            "embedding": {
                "provider": "openai",
                "base_url": self.embedding_base_url,
                "model": self.embedding_model,
                "dimensions": self.embedding_dimensions,
                "api_key": None,
                "api_key_env": self.embedding_api_key_env,
                "api_key_token_file": self.embedding_api_key_token_file,
            },
            "graphiti": {
                "semaphore_limit": self.semaphore_limit,
                "update_communities": self.update_communities,
                "build_communities_after_stage": self.build_communities_after_stage,
                "entity_types": "mcp_server config/config.yaml",
            },
            "recall": {
                "max_facts": self.max_facts,
                "max_nodes": self.max_nodes,
                "facts": "Graphiti.search (EDGE_HYBRID_SEARCH_RRF)",
                "nodes": "Graphiti.search_ (NODE_HYBRID_SEARCH_RRF)",
            },
            "limits": {
                "max_episodes_per_family": self.max_episodes_per_family,
                "max_episodes_per_run": self.max_episodes_per_run,
                "episode_timeout_s": self.episode_timeout_s,
                "search_timeout_s": self.search_timeout_s,
                "startup_timeout_s": self.startup_timeout_s,
            },
        }


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"graphiti config: {message}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _check_keys(obj: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise _fail(f"{label} has unknown keys: {unknown}")


def _text(value: Any, label: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    return value.strip()


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return int(value)


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(f"{label} must be a positive number")
    return float(value)


def _flag(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(f"{label} must be true or false")
    return value


_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_graphiti_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
) -> ResolvedGraphitiConfig:
    """Validate ``configs/graphiti.json`` and resolve run defaults.

    ``llm.model``/``llm.base_url`` null mean "the run's provider model
    and endpoint" (the same model every memory arm uses). Placeholders
    (``${VAR:-default}``) are expanded first; secrets stay references.
    """

    try:
        raw = expand_config_env(dict(raw))
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    _check_keys(raw, set(_TOP_KEYS), "top level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")

    core = _section(raw, "graphiti_core")
    _check_keys(core, {"version"}, "graphiti_core")
    core_version = _text(core.get("version"), "graphiti_core.version")
    assert core_version is not None
    if core_version != GRAPHITI_CORE_VERSION:
        raise _fail(
            f"graphiti_core.version {core_version} differs from the adapter "
            f"pin {GRAPHITI_CORE_VERSION}"
        )

    mcp = _section(raw, "mcp_server")
    _check_keys(mcp, {"version", "commit", "root", "file_sha256"}, "mcp_server")
    mcp_version = _text(mcp.get("version"), "mcp_server.version")
    if mcp_version != GRAPHITI_MCP_VERSION:
        raise _fail(
            f"mcp_server.version {mcp_version} differs from the adapter pin "
            f"{GRAPHITI_MCP_VERSION}"
        )
    mcp_commit = _text(mcp.get("commit"), "mcp_server.commit")
    mcp_root = _text(mcp.get("root"), "mcp_server.root")
    assert mcp_commit is not None and mcp_root is not None
    shas = mcp.get("file_sha256")
    if not isinstance(shas, Mapping) or set(shas) != set(_MCP_FILES):
        raise _fail(f"mcp_server.file_sha256 must pin exactly {list(_MCP_FILES)}")
    for name, value in shas.items():
        if not isinstance(value, str) or not _SHA_RE.match(value):
            raise _fail(f"mcp_server.file_sha256[{name}] must be a sha256 hex digest")

    db = _section(raw, "database")
    _check_keys(
        db,
        {"provider", "host", "port", "username", "password_env", "image"},
        "database",
    )
    if db.get("provider") != "falkordb":
        raise _fail("database.provider must be falkordb (the MCP server default)")
    image = _section(db, "image")
    _check_keys(image, {"name", "tag", "digest"}, "database.image")
    digest = _text(image.get("digest"), "database.image.digest")
    assert digest is not None
    if not digest.startswith("sha256:"):
        raise _fail("database.image.digest must be a sha256 digest")
    port_raw = db.get("port")
    if isinstance(port_raw, str) and port_raw.strip().isdigit():
        port_raw = int(port_raw.strip())
    db_port = _positive_int(port_raw, "database.port")

    llm = _section(raw, "llm")
    _check_keys(
        llm,
        {
            "model",
            "base_url",
            "api_key_env",
            "api_key_token_file",
            "max_tokens",
            "temperature",
            "structured_output_mode",
        },
        "llm",
    )
    llm_model = llm.get("model") or run_model
    llm_base_url = llm.get("base_url") or run_base_url
    if not llm_model:
        raise _fail("llm.model is null and the run has no model")
    if not llm_base_url:
        raise _fail("llm.base_url is null and the run has no base_url")
    temperature = llm.get("temperature")
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, (int, float))
    ):
        raise _fail("llm.temperature must be a number or null")
    mode = llm.get("structured_output_mode")
    if mode not in {"json_schema", "json_object"}:
        raise _fail("llm.structured_output_mode must be json_schema or json_object")
    if not (llm.get("api_key_env") or llm.get("api_key_token_file")):
        raise _fail("llm needs api_key_env or api_key_token_file")

    emb = _section(raw, "embedding")
    _check_keys(
        emb,
        {"base_url", "model", "dimensions", "api_key_env", "api_key_token_file"},
        "embedding",
    )
    if not (emb.get("api_key_env") or emb.get("api_key_token_file")):
        raise _fail("embedding needs api_key_env or api_key_token_file")

    graphiti = _section(raw, "graphiti")
    _check_keys(
        graphiti,
        {"semaphore_limit", "update_communities", "build_communities_after_stage"},
        "graphiti",
    )
    recall = _section(raw, "recall")
    _check_keys(recall, {"max_facts", "max_nodes"}, "recall")
    limits = _section(raw, "limits")
    _check_keys(
        limits,
        {
            "max_episodes_per_family",
            "max_episodes_per_run",
            "episode_timeout_s",
            "search_timeout_s",
            "startup_timeout_s",
        },
        "limits",
    )

    return ResolvedGraphitiConfig(
        core_version=core_version,
        mcp_version=str(mcp_version),
        mcp_commit=mcp_commit,
        mcp_root=mcp_root,
        mcp_file_sha256={str(k): str(v) for k, v in shas.items()},
        db_provider="falkordb",
        db_host=str(_text(db.get("host"), "database.host")),
        db_port=db_port,
        db_username=_text(db.get("username"), "database.username", optional=True),
        db_password_env=_text(
            db.get("password_env"), "database.password_env", optional=True
        ),
        db_image=f"{_text(image.get('name'), 'database.image.name')}:"
        f"{_text(image.get('tag'), 'database.image.tag')}",
        db_image_digest=digest,
        llm_model=str(llm_model),
        llm_base_url=str(llm_base_url).rstrip("/"),
        llm_api_key_env=_text(llm.get("api_key_env"), "llm.api_key_env", optional=True),
        llm_api_key_token_file=_text(
            llm.get("api_key_token_file"), "llm.api_key_token_file", optional=True
        ),
        llm_max_tokens=_positive_int(llm.get("max_tokens"), "llm.max_tokens"),
        llm_temperature=None if temperature is None else float(temperature),
        llm_structured_output_mode=str(mode),
        embedding_base_url=str(_text(emb.get("base_url"), "embedding.base_url")).rstrip(
            "/"
        ),
        embedding_model=str(_text(emb.get("model"), "embedding.model")),
        embedding_dimensions=_positive_int(
            emb.get("dimensions"), "embedding.dimensions"
        ),
        embedding_api_key_env=_text(
            emb.get("api_key_env"), "embedding.api_key_env", optional=True
        ),
        embedding_api_key_token_file=_text(
            emb.get("api_key_token_file"), "embedding.api_key_token_file", optional=True
        ),
        semaphore_limit=_positive_int(
            graphiti.get("semaphore_limit"), "graphiti.semaphore_limit"
        ),
        update_communities=_flag(
            graphiti.get("update_communities"), "graphiti.update_communities"
        ),
        build_communities_after_stage=_flag(
            graphiti.get("build_communities_after_stage"),
            "graphiti.build_communities_after_stage",
        ),
        max_facts=_positive_int(recall.get("max_facts"), "recall.max_facts"),
        max_nodes=_positive_int(recall.get("max_nodes"), "recall.max_nodes"),
        max_episodes_per_family=_positive_int(
            limits.get("max_episodes_per_family"), "limits.max_episodes_per_family"
        ),
        max_episodes_per_run=_positive_int(
            limits.get("max_episodes_per_run"), "limits.max_episodes_per_run"
        ),
        episode_timeout_s=_positive_float(
            limits.get("episode_timeout_s"), "limits.episode_timeout_s"
        ),
        search_timeout_s=_positive_float(
            limits.get("search_timeout_s"), "limits.search_timeout_s"
        ),
        startup_timeout_s=_positive_float(
            limits.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
    )


# ---------------------------------------------------------------------------
# Episode rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    name: str
    body: str
    reference_time: datetime
    reference_time_source: str  # "recorded" | "logical"
    messages: int
    dialogue_turns: int
    tool_messages_skipped: int


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    return content.strip() if isinstance(content, str) else ""


def render_episode(record: Mapping[str, Any]) -> Episode | None:
    """One memroi segment record -> one Graphiti message episode.

    ``user``/``assistant`` messages with text become ``role: text``
    lines in source order (graphiti-core's message format is
    ``<speaker>: <content>``). ``system``/``tool`` messages and the
    tool-call part of assistant messages are not conversation and are
    skipped (counted). The reference time is the recorded time of the
    record's first timestamped message; fixtures without times get a
    deterministic logical clock. Returns ``None`` when the record has
    no dialogue at all.
    """

    messages = list(record.get("messages") or [])
    lines: list[str] = []
    skipped = 0
    stamp: float | None = None
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        value = message.get("timestamp")
        if (
            stamp is None
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            stamp = float(value)
        role = str(message.get("role") or "")
        text = _message_text(message)
        if role in {"user", "assistant"} and text:
            lines.append(f"{role}: {text}")
        elif role == "tool" or message.get("tool_calls"):
            skipped += 1
    if not lines:
        return None
    source = "recorded"
    if stamp is None:
        source = "logical"
        stamp = _LOGICAL_EPOCH + 60.0 * float(record.get("ordinal") or 0)
    return Episode(
        name=str(record.get("round_id") or "round"),
        body="\n".join(lines),
        reference_time=datetime.fromtimestamp(stamp, tz=timezone.utc),
        reference_time_source=source,
        messages=len(messages),
        dialogue_turns=len(lines),
        tool_messages_skipped=skipped,
    )


def group_id_for(run_token: str, scenario_id: str) -> str:
    """FalkorDB graph / Graphiti group id: ``[A-Za-z0-9_-]+`` only."""

    return _GROUP_RE.sub("_", f"memroi-{run_token}-{scenario_id}")


# ---------------------------------------------------------------------------
# Recall rendering (per item, graphiti-core key layout; not its full
# search_results_to_context_string output: no EPISODES/COMMUNITIES
# sections, no core section headers)
# ---------------------------------------------------------------------------

_CONTEXT_HEADER = (
    "FACTS and ENTITIES represent relevant context to the current conversation.\n"
    "These are the most relevant facts and their valid and invalid dates. Facts are "
    "considered valid between their valid_at and invalid_at dates. Facts with an "
    'invalid_at date of "Present" are considered valid.'
)


def _fact_item(fact: Mapping[str, Any]) -> str:
    return "FACT " + json.dumps(
        {
            "fact": str(fact.get("fact") or ""),
            "valid_at": str(fact.get("valid_at")),
            "invalid_at": str(fact.get("invalid_at") or "Present"),
        },
        ensure_ascii=False,
    )


def _entity_item(node: Mapping[str, Any]) -> str:
    return "ENTITY " + json.dumps(
        {
            "entity_name": str(node.get("name") or ""),
            "summary": str(node.get("summary") or ""),
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# Live client (graphiti-core + the MCP server's own factories)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_mcp_root(resolved: ResolvedGraphitiConfig) -> Path:
    """Check the pinned MCP server checkout file by file (fail-fast)."""

    root = Path(resolved.mcp_root).expanduser()
    if not root.is_dir():
        raise SessionActionError(
            f"graphiti: MCP server checkout not found at {root} "
            "(set GRAPHITI_MCP_ROOT to <graphiti mcp-v1.1.5>/mcp_server)"
        )
    for name, expected in resolved.mcp_file_sha256.items():
        path = root / name
        if not path.is_file():
            raise SessionActionError(f"graphiti: pinned MCP file missing: {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise SessionActionError(
                f"graphiti: {name} sha256 {actual} differs from the pin {expected} "
                f"(wrong MCP server checkout at {root})"
            )
    return root


def graphiti_core_installed_version() -> str:
    try:
        from importlib.metadata import version

        return version("graphiti-core")
    except Exception:
        return ""


_IMPORT_LOCK = threading.Lock()


def _load_mcp_modules(root: Path) -> dict[str, Any]:
    """Import the server's own modules from the verified checkout."""

    src = str(root / "src")
    with _IMPORT_LOCK:
        if src not in sys.path:
            sys.path.insert(0, src)
        modules = {
            "schema": importlib.import_module("config.schema"),
            "factories": importlib.import_module("services.factories"),
            "type_config": importlib.import_module("utils.type_config"),
        }
    for name, module in modules.items():
        origin = Path(getattr(module, "__file__", "") or "").resolve()
        if root.resolve() not in origin.parents:
            raise SessionActionError(
                f"graphiti: module {name} resolved outside the pinned MCP "
                f"checkout ({origin}); another package shadows it"
            )
    return modules


def _shipped_entity_type_configs(root: Path, schema: Any) -> list[Any]:
    import yaml  # MCP server dependency (pyyaml)

    data = yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))
    rows = ((data or {}).get("graphiti") or {}).get("entity_types") or []
    return [
        schema.EntityTypeConfig(name=str(row["name"]), description=str(row["description"]))
        for row in rows
    ]


class _LoopThread:
    """A private asyncio loop on a daemon thread (sync facade for async core)."""

    def __init__(self, name: str) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self.loop.run_forever, name=name, daemon=True
        )
        self._thread.start()

    def run(self, coro: Any, timeout_s: float) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout=timeout_s)
        except TimeoutError:
            future.cancel()
            raise

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=10)


class LiveGraphitiClient:
    """graphiti-core client configured exactly like the MCP server's."""

    def __init__(
        self,
        resolved: ResolvedGraphitiConfig,
        *,
        group_id: str,
        llm_base_url: str,
        embedding_base_url: str,
        api_key: str,
    ) -> None:
        self.resolved = resolved
        self.group_id = group_id
        root = verify_mcp_root(resolved)
        installed = graphiti_core_installed_version()
        if installed != resolved.core_version:
            raise SessionActionError(
                f"graphiti: graphiti-core {installed or 'not installed'} != pinned "
                f"{resolved.core_version} (pip install -e '.[graphiti]')"
            )
        mods = _load_mcp_modules(root)
        schema, factories, type_config = (
            mods["schema"],
            mods["factories"],
            mods["type_config"],
        )
        # Same objects GraphitiService.initialize() builds from config.yaml,
        # with the endpoints pointed at this family's metering proxy.
        llm_cfg = schema.LLMConfig(
            provider="openai",
            model=resolved.llm_model,
            temperature=resolved.llm_temperature,
            max_tokens=resolved.llm_max_tokens,
            structured_output_mode=resolved.llm_structured_output_mode,
            providers=schema.LLMProvidersConfig(
                openai=schema.OpenAIProviderConfig(api_key=api_key, api_url=llm_base_url)
            ),
        )
        emb_cfg = schema.EmbedderConfig(
            provider="openai",
            model=resolved.embedding_model,
            dimensions=resolved.embedding_dimensions,
            providers=schema.EmbedderProvidersConfig(
                openai=schema.OpenAIProviderConfig(
                    api_key=api_key, api_url=embedding_base_url
                )
            ),
        )
        self._entity_types = type_config.build_entity_types(
            _shipped_entity_type_configs(root, schema)
        )
        llm_client = factories.LLMClientFactory.create(llm_cfg)
        embedder = factories.EmbedderFactory.create(emb_cfg)
        cross_encoder = factories.CrossEncoderFactory.create(llm_cfg, emb_cfg)
        # Cross-encoder disclosure (docs/GRAPHITI.md): with
        # provider="openai" the server factory returns graphiti-core's
        # OpenAIRerankerClient (base_url = this family's metering
        # proxy; core default model gpt-4.1-mini while config.model is
        # unset). The RRF paths used here (add_episode candidate
        # search, search/search_nodes) never call its rank(), so no
        # reranker traffic exists and no local BGE weights are
        # downloaded. The factory has no cross-encoder model parameter,
        # so pin the client's config model to the run model and fail
        # loud if the factory default ever returns another client type
        # (e.g. the BGE fallback).
        from graphiti_core.cross_encoder.openai_reranker_client import (
            OpenAIRerankerClient,
        )

        if not isinstance(cross_encoder, OpenAIRerankerClient):
            raise SessionActionError(
                "graphiti: CrossEncoderFactory did not return an "
                f"OpenAIRerankerClient (got {type(cross_encoder).__name__}); "
                "refusing to start because a different cross-encoder "
                "(e.g. the local BGE fallback) would change downloads "
                "and cost silently"
            )
        cross_encoder.config.model = resolved.llm_model

        from graphiti_core import Graphiti
        from graphiti_core.driver.falkordb_driver import FalkorDriver

        password = None
        if resolved.db_password_env:
            import os

            password = os.environ.get(resolved.db_password_env) or None
        self._loop = _LoopThread(f"graphiti-{group_id}")
        driver = FalkorDriver(
            host=resolved.db_host,
            port=resolved.db_port,
            username=resolved.db_username,
            password=password,
            database=group_id,
        )
        self._graphiti = Graphiti(
            graph_driver=driver,
            llm_client=llm_client,
            embedder=embedder,
            cross_encoder=cross_encoder,
            max_coroutines=resolved.semaphore_limit,
        )
        self._loop.run(
            self._graphiti.build_indices_and_constraints(), resolved.startup_timeout_s
        )

    def add_episode(
        self, *, name: str, body: str, source_description: str, reference_time: datetime
    ) -> dict[str, int]:
        from graphiti_core.nodes import EpisodeType

        # graphiti_mcp_server.add_memory -> QueueService.add_episode.
        result = self._loop.run(
            self._graphiti.add_episode(
                name=name,
                episode_body=body,
                source_description=source_description,
                source=EpisodeType.message,
                group_id=self.group_id,
                reference_time=reference_time,
                entity_types=self._entity_types,
                edge_types=None,
                edge_type_map=None,
                excluded_entity_types=None,
                previous_episode_uuids=None,
                custom_extraction_instructions=None,
                update_communities=self.resolved.update_communities,
                saga=None,
                saga_previous_episode_uuid=None,
            ),
            self.resolved.episode_timeout_s,
        )
        return {
            "nodes": len(getattr(result, "nodes", []) or []),
            "edges": len(getattr(result, "edges", []) or []),
        }

    def search_facts(self, query: str, limit: int) -> list[dict[str, Any]]:
        from graphiti_core.search.search_filters import SearchFilters

        # graphiti_mcp_server.search_memory_facts (no center node).
        edges = self._loop.run(
            self._graphiti.search(
                group_ids=[self.group_id],
                query=query,
                num_results=limit,
                center_node_uuid=None,
                search_filter=SearchFilters(),
            ),
            self.resolved.search_timeout_s,
        )
        return [
            {
                "fact": edge.fact,
                "name": edge.name,
                "valid_at": edge.valid_at,
                "invalid_at": edge.invalid_at,
            }
            for edge in edges or []
        ]

    def search_nodes(self, query: str, limit: int) -> list[dict[str, Any]]:
        from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF
        from graphiti_core.search.search_filters import SearchFilters

        # graphiti_mcp_server.search_nodes (no center node, no type filter).
        results = self._loop.run(
            self._graphiti.search_(
                query=query,
                config=NODE_HYBRID_SEARCH_RRF,
                group_ids=[self.group_id],
                center_node_uuid=None,
                search_filter=SearchFilters(node_labels=None),
            ),
            self.resolved.search_timeout_s,
        )
        nodes = (results.nodes or [])[:limit]
        return [
            {"name": node.name, "summary": node.summary, "labels": list(node.labels or [])}
            for node in nodes
        ]

    def build_communities(self) -> int:
        communities, _edges = self._loop.run(
            self._graphiti.build_communities(group_ids=[self.group_id]),
            self.resolved.episode_timeout_s,
        )
        return len(communities)

    def close(self) -> None:
        try:
            self._loop.run(self._graphiti.close(), 30.0)
        except Exception:
            pass
        self._loop.stop()


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@dataclass
class _Stats:
    episodes: int = 0
    empty_records: int = 0
    rounds: int = 0
    messages: int = 0
    dialogue_turns: int = 0
    tool_messages_skipped: int = 0
    logical_reference_times: int = 0
    nodes_written: int = 0
    edges_written: int = 0
    community_builds: int = 0
    communities: int = 0
    search_calls: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    episode_duration_ms_max: float = 0.0
    search_duration_ms_max: float = 0.0
    cap_exceeded: bool = False
    error: str | None = None


_ADDITIVE = (
    "episodes",
    "empty_records",
    "rounds",
    "messages",
    "dialogue_turns",
    "tool_messages_skipped",
    "logical_reference_times",
    "nodes_written",
    "edges_written",
    "community_builds",
    "communities",
    "search_calls",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "embedding_calls",
    "embedding_tokens",
)


class GraphitiBackend:
    """Per-family continuous Graphiti memory: one group/graph per scenario.

    Stage segments are written once, in checkpoint order, through
    ``ingest_rounds`` (each call returns only after every episode of the
    stage is fully processed: that is the stage barrier); probes only
    read through ``recall``. ``meter`` is this family's metering proxy
    (anything with ``snapshot()``); every episode settles its exact LLM
    cost into the run's budget guard.
    """

    name = "graphiti"

    def __init__(
        self,
        resolved_config: ResolvedGraphitiConfig,
        *,
        scenario_id: str,
        budget_tokens: int | None,
        run_token: str,
        run_counter: dict[str, int] | None = None,
        run_lock: threading.Lock | None = None,
        guard: Any | None = None,
        meter: Any | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if budget_tokens is not None and budget_tokens <= 0:
            raise SessionActionError("graphiti backend budget must be positive")
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.run_token = str(run_token)
        self.group_id = group_id_for(self.run_token, self.scenario_id)
        self._run_counter = run_counter if run_counter is not None else {"episodes": 0}
        self._run_lock = run_lock if run_lock is not None else threading.Lock()
        self.guard = guard
        self.meter = meter
        self._client_factory = client_factory
        self._client: Any = None
        self._stats = _Stats()
        self._lock = threading.RLock()
        self._submitted: set[str] = set()
        self._closed = False

    # -- lifecycle ----------------------------------------------------------

    def prepare(self) -> None:
        if self._client is not None:
            return
        if self._client_factory is None:
            raise SessionActionError(
                "graphiti backend needs a client factory (live client or test seam)"
            )
        try:
            self._client = self._client_factory(
                self.config, group_id=self.group_id, scenario_id=self.scenario_id
            )
        except SessionActionError:
            raise
        except Exception as exc:
            raise SessionActionError(
                f"graphiti: client start failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        client, self._client = self._client, None
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                close()

    # -- metering -----------------------------------------------------------

    def _meter_snapshot(self) -> dict[str, Any]:
        if self.meter is None:
            return {}
        return dict(self.meter.snapshot())

    def _settle(self, before: Mapping[str, Any]) -> float:
        after = self._meter_snapshot()
        if not after:
            return 0.0

        def diff(key: str) -> float:
            return float(after.get(key) or 0) - float(before.get(key) or 0)

        cost = max(0.0, diff("llm_cost_usd"))
        with self._lock:
            s = self._stats
            s.extraction_calls += int(diff("llm_calls"))
            s.extraction_prompt_tokens += int(diff("llm_prompt_tokens"))
            s.extraction_completion_tokens += int(diff("llm_completion_tokens"))
            s.extraction_cached_tokens += int(diff("llm_cached_tokens"))
            s.extraction_cost_usd += cost
            s.embedding_calls += int(diff("embedding_calls"))
            s.embedding_tokens += int(diff("embedding_tokens"))
        if cost > 0 and self.guard is not None:
            self.guard.record_cost(cost)
        return cost

    # -- ingest -------------------------------------------------------------

    def _error(self, message: str, exc: BaseException | None = None) -> MemoryBackendError:
        with self._lock:
            self._stats.error = message
        error = MemoryBackendError(message)
        if exc is not None:
            error.__cause__ = exc
        return error

    def _claim_episode(self) -> None:
        cfg = self.config
        with self._lock:
            if self._stats.episodes >= cfg.max_episodes_per_family:
                self._stats.cap_exceeded = True
                raise self._error(
                    f"graphiti: episode cap per family reached "
                    f"({cfg.max_episodes_per_family}) at {self.scenario_id}"
                )
        with self._run_lock:
            used = int(self._run_counter.get("episodes", 0) or 0)
            if used >= cfg.max_episodes_per_run:
                with self._lock:
                    self._stats.cap_exceeded = True
                raise self._error(
                    f"graphiti: episode cap per run reached ({cfg.max_episodes_per_run})"
                )
            self._run_counter["episodes"] = used + 1
        if self.guard is not None:
            try:
                self.guard.reserve()
            except Exception as exc:
                raise self._error(
                    f"graphiti: budget guard rejected an episode for "
                    f"{self.scenario_id}: {type(exc).__name__}: {exc}",
                    exc,
                ) from exc

    def ingest_rounds(self, segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Write one stage: one episode per record, sequentially (barrier)."""

        self.prepare()
        written = 0
        for record in segments:
            round_id = str(record.get("round_id") or "")
            if not round_id or round_id in self._submitted:
                raise self._error(
                    f"graphiti: duplicate or missing round_id {round_id!r} "
                    f"in {self.scenario_id}"
                )
            self._submitted.add(round_id)
            episode = render_episode(record)
            with self._lock:
                self._stats.rounds += 1
                self._stats.messages += len(record.get("messages") or [])
            if episode is None:
                with self._lock:
                    self._stats.empty_records += 1
                continue
            self._claim_episode()
            before = self._meter_snapshot()
            started = time.perf_counter()
            try:
                counts = self._client.add_episode(
                    name=episode.name,
                    body=episode.body,
                    source_description="coding agent conversation",
                    reference_time=episode.reference_time,
                )
            except Exception as exc:
                self._settle(before)
                raise self._error(
                    f"graphiti: add_episode failed for {self.scenario_id} "
                    f"{episode.name}: {type(exc).__name__}: {exc}",
                    exc,
                ) from exc
            duration = (time.perf_counter() - started) * 1000.0
            self._settle(before)
            written += 1
            with self._lock:
                s = self._stats
                s.episodes += 1
                s.dialogue_turns += episode.dialogue_turns
                s.tool_messages_skipped += episode.tool_messages_skipped
                if episode.reference_time_source == "logical":
                    s.logical_reference_times += 1
                s.nodes_written += int((counts or {}).get("nodes", 0))
                s.edges_written += int((counts or {}).get("edges", 0))
                s.episode_duration_ms_max = max(s.episode_duration_ms_max, duration)
        if written and self.config.build_communities_after_stage:
            before = self._meter_snapshot()
            try:
                built = int(self._client.build_communities())
            except Exception as exc:
                self._settle(before)
                raise self._error(
                    f"graphiti: build_communities failed for {self.scenario_id}: "
                    f"{type(exc).__name__}: {exc}",
                    exc,
                ) from exc
            self._settle(before)
            with self._lock:
                self._stats.community_builds += 1
                self._stats.communities = built
        if written and self.meter is not None:
            with self._lock:
                calls = self._stats.extraction_calls
            if calls == 0:
                raise self._error(
                    f"graphiti: {written} episode(s) written for {self.scenario_id} "
                    "but the metering proxy saw no LLM call; refusing unmetered memory"
                )
        return {"episodes": written}

    # -- recall -------------------------------------------------------------

    def recall(self, query: str) -> MemoryContext:
        self.prepare()
        cfg = self.config
        before = self._meter_snapshot()
        started = time.perf_counter()
        try:
            facts = list(self._client.search_facts(query, cfg.max_facts))
            nodes = list(self._client.search_nodes(query, cfg.max_nodes))
        except Exception as exc:
            self._settle(before)
            raise MemoryBackendError(
                f"graphiti: search failed for {self.scenario_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        duration = (time.perf_counter() - started) * 1000.0
        self._settle(before)
        with self._lock:
            self._stats.search_calls += 2
            self._stats.search_duration_ms_max = max(
                self._stats.search_duration_ms_max, duration
            )
        items = [_fact_item(f) for f in facts] + [_entity_item(n) for n in nodes]
        text, tokens, truncated, omitted, selected = pack_complete_context(
            items, self.budget_tokens, min_items=0, preamble=_CONTEXT_HEADER, separator="\n"
        )
        kept = [items[i] for i in selected]
        return MemoryContext(
            text=text,
            chunks=kept,
            tokens=tokens,
            item_count=len(kept),
            omitted_count=omitted,
            diagnostics={
                "backend": self.name,
                "scenario_id": self.scenario_id,
                "group_id": self.group_id,
                "deviation": GRAPHITI_RENDER_DEVIATION,
                "facts_returned": len(facts),
                "nodes_returned": len(nodes),
                "facts_kept": sum(1 for i in selected if i < len(facts)),
                "nodes_kept": sum(1 for i in selected if i >= len(facts)),
                "selected_indices": selected,
                "omitted_count": omitted,
                "truncated": truncated,
                "header_tokens": token_count(_CONTEXT_HEADER),
            },
        )

    # -- stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        with self._lock:
            row = dict(self._stats.__dict__)
        row["scenario_id"] = self.scenario_id
        row["group_id"] = self.group_id
        row["metering_complete"] = self.meter is not None
        return row

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        delta: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _ADDITIVE:
            delta[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        delta["extraction_cost_usd"] = float(
            after.get("extraction_cost_usd") or 0.0
        ) - float(before.get("extraction_cost_usd") or 0.0)
        delta["embedding_cost_usd"] = 0.0
        delta["episode_duration_ms_max"] = after.get("episode_duration_ms_max", 0.0)
        delta["search_duration_ms_max"] = after.get("search_duration_ms_max", 0.0)
        delta["cap_exceeded"] = bool(after.get("cap_exceeded"))
        delta["error"] = after.get("error")
        delta["metering_complete"] = bool(after.get("metering_complete"))
        return delta


def make_live_client_factory(
    *,
    llm_base_url: str,
    embedding_base_url: str,
    api_key: str,
) -> Callable[..., LiveGraphitiClient]:
    """Factory binding one family's metering proxy endpoints and key."""

    def factory(
        resolved: ResolvedGraphitiConfig, *, group_id: str, scenario_id: str
    ) -> LiveGraphitiClient:
        return LiveGraphitiClient(
            resolved,
            group_id=group_id,
            llm_base_url=llm_base_url,
            embedding_base_url=embedding_base_url,
            api_key=api_key,
        )

    return factory


def resolve_graphiti_secrets(resolved: ResolvedGraphitiConfig) -> tuple[str, str]:
    """(llm key, embedding key) for the metering proxy's upstream legs."""

    llm = resolve_secret(
        resolved.llm_api_key_env, resolved.llm_api_key_token_file, "graphiti llm"
    )
    emb = resolve_secret(
        resolved.embedding_api_key_env,
        resolved.embedding_api_key_token_file,
        "graphiti embedding",
    )
    return llm, emb


__all__ = [
    "GRAPHITI_CORE_VERSION",
    "GRAPHITI_INGEST_FORMAT",
    "GRAPHITI_MCP_VERSION",
    "GRAPHITI_RENDER_DEVIATION",
    "Episode",
    "GraphitiBackend",
    "LiveGraphitiClient",
    "ResolvedGraphitiConfig",
    "graphiti_core_installed_version",
    "group_id_for",
    "make_live_client_factory",
    "render_episode",
    "resolve_graphiti_secrets",
    "validate_graphiti_config",
    "verify_mcp_root",
]
