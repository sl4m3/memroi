"""Standalone LedgerMind Local driver for the memroi ``ledgermind`` arm.

Executed under the lab venv interpreter (``local_python`` in
``configs/ledgermind.json`` convention). Protocol: one JSON spec line on
stdin (env *names* only, never secret values — values are inherited via
this process's environment), one READY JSON line on stdout; diagnostics go
to stderr without secrets. Mirrors the lab ``LocalProductHarness`` seeding
pattern: ``config_for`` + ``copy_signed_core`` + ``seed_local`` per space,
strict-profile flip, reranker secret, detached Local process, capture-ready
wait, then a forced strict probe of the OPERATIONAL and OBJECT_RESOLUTION
slots (startup fails loudly when probing fails).
"""

from __future__ import annotations

import json
import os
import secrets as _secrets
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_SCRUB_ENV = (
    "LEDGERMIND_BATCH_CACHE_PATH",
    "LEDGERMIND_BATCH_MODEL",
    "LEDGERMIND_BATCH_PROVIDER",
    "LEDGERMIND_BATCH_REASONING",
    "LEDGERMIND_BATCH_POLL_INTERVAL_SECONDS",
    "LEDGERMIND_OPENROUTER_API_KEY",
    # Review LOW-2: provider credentials are resolved into the Local home
    # secrets.json by this driver; the detached Local/Core processes must
    # not inherit the raw values through their environment.
    "OPENROUTER_API_KEY",
    "MODEL_API_KEY",
)
_TRANSIENT_PROBE_CODES = {
    "transient_provider_error",
    "provider_timeout",
    "provider_unavailable",
}


def _resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(
                f"ledgermind driver: {label} token file is not readable: {path}"
            ) from exc
        if value:
            return value
        raise RuntimeError(f"ledgermind driver: {label} token file is empty: {path}")
    expected = env_name or token_file or "<unset>"
    raise RuntimeError(
        f"ledgermind driver: {label} credential unavailable (expected env {expected})"
    )


def _shipped_retry_attempts() -> int:
    """LedgerMind's own default retry count for inference profiles.

    The installer writes ``advanced.retry_attempts`` into ``max_retries``
    of every generation and embedding profile
    (installer/config_writer.py). The arm reads that shipped default from
    the installed package instead of pinning a number of its own.
    """

    from ledgermind_local.installer.models import AdvancedConfig

    default = AdvancedConfig.model_fields["retry_attempts"].default
    return int(default)


def _shipped_generation_timeout_seconds() -> float:
    """LedgerMind's own default generation call timeout.

    The installer writes ``generation.timeout_seconds`` into every
    generation profile (installer/config_writer.py); its default lives on
    ``GenerationConfig`` (installer/models.py, 180 s in 5.5.2). The arm
    reads it from the installed package.
    """

    from ledgermind_local.installer.models import GenerationConfig

    return float(GenerationConfig.model_fields["timeout_seconds"].default)


class _ReasoningProfile:
    def __init__(self, reasoning_effort: str | None) -> None:
        self.extra_body: dict[str, Any] = {}
        self.reasoning_effort = reasoning_effort


class _Generation:
    def __init__(self, spec: dict[str, Any], token: str) -> None:
        from pydantic import SecretStr

        self.provider = "openai_compatible"
        self.endpoint = str(spec["endpoint"])
        self.model = str(spec["model"])
        self.route = spec.get("route")
        self.token = SecretStr(token)
        self.timeout_seconds = _shipped_generation_timeout_seconds()
        self.max_retries = _shipped_retry_attempts()
        self.max_output_tokens = int(spec.get("max_output_tokens") or 16384)
        self.structured_output_modes = ("strict_json_schema",)
        effort = spec.get("reasoning_effort") or "minimal"
        profile = _ReasoningProfile(str(effort))
        self.reasoning = SimpleNamespace(
            for_provider_model=lambda _provider, _model: profile
        )

    def resolved_token(self) -> str:
        return self.token.get_secret_value()


class _Embedding:
    def __init__(self, spec: dict[str, Any], token: str) -> None:
        from pydantic import SecretStr

        self.endpoint = str(spec["endpoint"])
        self.model = str(spec["model"])
        self.dimensions = spec.get("dimensions")
        self.token = SecretStr(token)
        self.batch_size = int(spec.get("batch_size") or 32)
        self.max_concurrency = int(spec.get("max_concurrency") or 16)
        self.max_wait_seconds = float(spec.get("max_wait_seconds") or 0.05)
        self.timeout_seconds = float(spec.get("timeout_seconds") or 120)
        configured_retries = spec.get("max_retries")
        self.max_retries = (
            _shipped_retry_attempts()
            if configured_retries is None
            else int(configured_retries)
        )


class _RuntimeConfig:
    def __init__(
        self,
        *,
        generation: _Generation,
        embedding: _Embedding,
        generation_concurrency: int,
        semantic_language: str | None,
        resolution_decision: Any | None,
        profile_name: str,
    ) -> None:
        self.generation = generation
        self.embedding = embedding
        self.generation_concurrency = generation_concurrency
        # LocalConfig.semantic_language is a required BCP-47 string; never
        # forward None from a hand-built spec into config_for.
        self.semantic_language = semantic_language or "en"
        self.benchmark = None
        self.resolution_decision = resolution_decision
        self._profile_name = profile_name

    def generation_profile_for_task(self, _task_kind: str) -> str:
        return self._profile_name

    def with_profiles(self, *, generation_profile: str | None = None) -> Any:
        return SimpleNamespace(generation=self.generation, embedding=self.embedding)


def _force_strict_profile_preference(rounds_db: Path) -> None:
    from ledgermind_local.inference.profile_store import InferenceProfileStore

    connection = sqlite3.connect(rounds_db)
    try:
        store = InferenceProfileStore(connection)
        for profile_id in (
            "generation-operational",
            "generation-object-resolution",
            "resolution-decision",
        ):
            profile = store.get(profile_id)
            if (
                profile is not None
                and profile.structured_output_preference != "strict_json_schema"
            ):
                store.upsert(
                    profile.model_copy(
                        update={"structured_output_preference": "strict_json_schema"}
                    )
                )
        connection.commit()
    finally:
        connection.close()


def _probe_profiles(rounds_db: Path, home: Path, space_id: str) -> None:
    from ledgermind_local.inference.profile_slots import (
        DatabaseBackedProfileResolver,
        ProfileSlot,
    )
    from ledgermind_local.inference.profile_store import (
        DatabaseBackedCapabilityStore,
    )
    from ledgermind_local.inference.provider_probe import ProviderProbe
    from ledgermind_local.inference.secrets import SecretStore

    resolver = DatabaseBackedProfileResolver(rounds_db)
    probe = ProviderProbe(
        profile_resolver=resolver,
        secret_store=SecretStore(home / "secrets.json"),
        capability_store=DatabaseBackedCapabilityStore(str(rounds_db)),
        capability_ttl_seconds=86_400,
    )
    failed: dict[str, Any] = {}
    for slot in (ProfileSlot.OPERATIONAL, ProfileSlot.OBJECT_RESOLUTION):
        result = None
        for attempt in range(3):
            result = probe.probe(
                space_id, slot, force=True, mode_override="strict_json_schema"
            )
            if result.status == "passed":
                break
            if result.error_code not in _TRANSIENT_PROBE_CODES:
                break
            time.sleep(1.0 * (attempt + 1))
        if result is None or result.status != "passed":
            failed[slot.value] = {
                "status": result.status if result is not None else "missing",
                "error_code": result.error_code if result is not None else None,
            }
    if failed:
        raise RuntimeError(
            "ledgermind driver: provider capability probe failed: "
            + json.dumps(failed, ensure_ascii=False, sort_keys=True)
        )


def _assert_valid_localconfig_file(config_path: Path) -> None:
    """Validate the seeded home config with the real model before spawn.

    Runs in the driver process (the lab venv interpreter that also runs
    ``serve``), so the exact file `serve` will re-read is proven valid
    here; a broken seed fails startup loudly instead of crashing serve.
    """

    from ledgermind_local.config import LocalConfig

    try:
        LocalConfig.model_validate_json(Path(config_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"ledgermind driver: seeded LocalConfig in {config_path} is "
            f"invalid: {type(exc).__name__}: {exc}"
        ) from exc


def _seed_home(spec: dict[str, Any]) -> Any:
    """Create+seed the Local home; returns the seeded pieces run() needs.

    Writes the full ``LocalConfig`` (``config_for`` + reranker overlay,
    ``to_json`` with all fields) to ``home/config.json`` — the exact file
    ``ledgermind_local.cli serve`` re-reads at startup.
    """

    from pydantic import SecretStr

    from ledgermind_local.config import RerankerConfig
    from ledgermind_local.inference.secrets import SecretStore
    from ledgermind_local.paths import ServicePaths
    from ledgermind_local.production_support import (
        config_for,
        copy_signed_core,
        free_port,
        seed_local,
    )

    home = Path(str(spec["home"])).expanduser()
    if not home.is_absolute():
        home = (Path.cwd() / home).resolve()
    if home.exists():
        raise RuntimeError(f"ledgermind driver: home already exists: {home}")
    home.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    home.mkdir(mode=0o700)

    generation_spec = dict(spec["generation"])
    embedding_spec = dict(spec["embedding"])
    generation_token = _resolve_secret(
        generation_spec.get("api_key_env"),
        generation_spec.get("api_key_token_file"),
        "generation",
    )
    if embedding_spec.get("api_key_env") or embedding_spec.get("api_key_token_file"):
        embedding_token = _resolve_secret(
            embedding_spec.get("api_key_env"),
            embedding_spec.get("api_key_token_file"),
            "embedding",
        )
    else:
        embedding_token = "local"
    resolution_spec = spec.get("resolution_decision")
    resolution_decision = None
    if resolution_spec:
        if resolution_spec.get("api_key_env") or resolution_spec.get(
            "api_key_token_file"
        ):
            resolution_token = _resolve_secret(
                resolution_spec.get("api_key_env"),
                resolution_spec.get("api_key_token_file"),
                "resolution-decision",
            )
        else:
            # Explicit null refs in config: reuse the generation credential
            # (seed_local does the same when its token is empty).
            resolution_token = generation_token
        resolution_decision = SimpleNamespace(
            backend="jev", token=SecretStr(resolution_token)
        )

    generation = _Generation(generation_spec, generation_token)
    embedding = _Embedding(embedding_spec, embedding_token)
    runtime = _RuntimeConfig(
        generation=generation,
        embedding=embedding,
        generation_concurrency=int(spec.get("generation_concurrency") or 50),
        semantic_language=spec.get("semantic_language"),
        resolution_decision=resolution_decision,
        profile_name=str(generation_spec.get("profile") or "memory_write_v5"),
    )

    paths = ServicePaths(home)
    port = free_port()
    config = config_for(home=home, runtime_config=runtime, port=port)
    reranker_spec = spec.get("reranker")
    reranker_token = "local"
    if reranker_spec:
        config = config.model_copy(
            update={
                "reranker": RerankerConfig(
                    mode="api",
                    endpoint=str(reranker_spec["endpoint"]),
                    model=str(reranker_spec["model"]),
                    secret_ref="reranker-api",
                    timeout_seconds=float(reranker_spec.get("timeout_seconds") or 30),
                    soft_budget=int(reranker_spec.get("soft_budget") or 4096),
                    selection_policy=str(
                        reranker_spec.get("selection_policy") or "adaptive_k"
                    ),
                )
            }
        )
        if reranker_spec.get("api_key_env") or reranker_spec.get("api_key_token_file"):
            reranker_token = _resolve_secret(
                reranker_spec.get("api_key_env"),
                reranker_spec.get("api_key_token_file"),
                "reranker",
            )

    paths.config_file.write_text(config.to_json(), encoding="utf-8")
    os.chmod(paths.config_file, 0o600)
    _assert_valid_localconfig_file(paths.config_file)
    token = f"memroi-ledgermind-{_secrets.token_hex(16)}"
    paths.token_file.write_text(token + "\n", encoding="utf-8")
    os.chmod(paths.token_file, 0o600)
    core_binary = Path(str(spec["core_binary"])).expanduser()
    if not core_binary.is_absolute():
        core_binary = (Path.cwd() / core_binary).resolve()
    copy_signed_core(core_binary, paths)

    space_ids = [str(item) for item in spec.get("memory_space_ids") or []]
    if not space_ids:
        raise RuntimeError("ledgermind driver: memory_space_ids must be non-empty")
    for space_id in space_ids:
        seed_local(
            paths=paths,
            config=config,
            runtime_config=runtime,
            memory_space_id=space_id,
            source_client="memroi-ledgermind",
        )
    rounds_db = paths.resolve_rounds_database_path(config.rounds_database_path)
    _force_strict_profile_preference(rounds_db)
    if reranker_spec:
        SecretStore(home / "secrets.json").put(
            "reranker-api", reranker_token or "local"
        )

    return SimpleNamespace(
        home=home,
        config=config,
        paths=paths,
        rounds_db=rounds_db,
        token=token,
        generation=generation,
        space_ids=space_ids,
    )


def run(spec: dict[str, Any]) -> dict[str, Any]:
    from ledgermind_local.production_support import (
        http_json,
        start_local,
        terminate,
        wait_until,
    )

    seeded = _seed_home(spec)
    home = seeded.home
    config = seeded.config
    rounds_db = seeded.rounds_db
    token = seeded.token
    generation = seeded.generation
    space_ids = seeded.space_ids
    port = config.bind_port

    environment = dict(os.environ)
    for name in _SCRUB_ENV:
        environment.pop(name, None)
    environment["LEDGERMIND_PROVIDER_TELEMETRY_PATH"] = str(
        home / "provider-telemetry.jsonl"
    )
    # Kept on purpose (the installer does not set it; Core's own default
    # is 8000): see LEDGERMIND_SETTINGS_DEVIATIONS in the manifest.
    environment["LEDGERMIND_ROUND_SEMANTIC_OUTPUT_BUDGET"] = str(
        generation.max_output_tokens
    )
    log_path = home / "local.log"
    process = start_local(home=home, port=port, env=environment, log_path=log_path)
    # Fix the detached Local pid/port on disk BEFORE any readiness wait so
    # the spawning manager can always reclaim it, even when this driver is
    # killed on a startup timeout (review MEDIUM-3).
    (home / "server.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    (home / "server.port").write_text(f"{port}\n", encoding="utf-8")
    base_url = f"http://127.0.0.1:{port}"

    def _accepting() -> bool:
        if process.poll() is not None:
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            except OSError:
                pass
            raise RuntimeError(
                f"ledgermind driver: Local exited during startup "
                f"(exit={process.poll()}), log tail:\n{tail}"
            )
        status, payload = http_json(base_url, "/health/capture-ready", token=token)
        return status == 200 and payload.get("capture_ready") is True

    try:
        wait_until(
            _accepting,
            timeout=float(spec.get("startup_timeout_s") or 600),
            interval=1.0,
        )
        _probe_profiles(rounds_db, home, space_ids[0])
    except BaseException:
        terminate(process)
        raise
    return {
        "pid": process.pid,
        "port": port,
        "base_url": base_url,
        "home": str(home),
        "ready": True,
    }


def main() -> int:
    line = sys.stdin.readline()
    if not line.strip():
        print("ledgermind driver: empty spec on stdin", file=sys.stderr)
        return 2
    try:
        spec = json.loads(line)
        if not isinstance(spec, dict):
            raise RuntimeError("ledgermind driver: spec must be a JSON object")
        ready = run(spec)
    except Exception as exc:
        print(f"ledgermind driver error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(ready, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
