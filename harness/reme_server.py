"""Docker lifecycle for one ReMe shard server (``reme`` arm).

One shard = one metering proxy + (at any moment) one container.
The service keeps a single workspace (``/data``) with no per-request
workspace parameter, so a family gets a fresh workspace by recreating
the container with a fresh bind-mount (owner decision 6; phase-0 G4
measured ~3 s to healthy). Families inside a shard run sequentially.

All service calls made from this module are observational only:
``health_check``, ``status`` and ``app_config`` (the barrier's chunk
counts come from the ``health_check`` component snapshot). Memory
delivery and recall happen exclusively inside the native hook script
(see ``harness/reme_backend.py``); this module never calls the
``auto_memory`` or ``search`` jobs, and never polls with search
(canary-search is forbidden by owner decision).
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.reme_backend import ResolvedRemeConfig, resolve_secret
from harness.session_action_baselines import SessionActionError, reasoning_style

DockerRunner = Callable[[Sequence[str]], tuple[int, str, str]]

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Finite upstream timeout for per-shard ReMe metering proxies.
# ReMe ships parameters.max_tokens=65536 (reme/config/default.yaml,
# v0.4.2.3) and the arm now uses that factory value. The slowest
# completion observed on this endpoint streamed ~127 tok/s (shard-9
# ledger of the ledgermind-reme run: 16384 tokens in 128.8 s), so a
# legitimate 65536-token reply needs up to ~520 s. The earlier 180 s
# bound was sized for our old 16384 cap and would cut such a reply
# mid-answer, which is our harness breaking a shipped default. 900 s
# matches the runner/core egress proxies, leaves ~1.7x headroom over
# that worst legitimate case, and still bounds a hung upstream call
# (which otherwise writes no ledger row and stalls the service job).
REME_PROXY_REQUEST_TIMEOUT_S = 900.0


def _subprocess_docker_runner(argv: Sequence[str]) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(item) for item in argv],
        capture_output=True,
        text=True,
        timeout=300,
        shell=False,
        check=False,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _yaml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


class RemeShardServer:
    """One shard: proxy + per-family container recreation."""

    def __init__(
        self,
        resolved: ResolvedRemeConfig,
        *,
        shard_index: int,
        workdir: str | Path,
        run_token: str,
        rates: Mapping[str, float] | None = None,
        docker_runner: DockerRunner | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        http_timeout_s: float = 30.0,
        limiter: Any | None = None,
        gateway: GatewayProxy | None = None,
        memory_reasoning_effort: str | None = None,
    ) -> None:
        self.config = resolved
        self._memory_reasoning_effort = memory_reasoning_effort
        self.shard_index = int(shard_index)
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = str(run_token)
        self._rates = dict(rates) if rates else dict(_DEFAULT_RATES)
        self._docker_runner = docker_runner or _subprocess_docker_runner
        self._sleep = sleep_fn
        self._clock = clock
        self._http_timeout_s = float(http_timeout_s)
        # Shared run-wide provider token bucket (created once by the
        # runner and passed to every shard); forwarded to this shard's
        # metering proxy in start(). None = unlimited (prior behavior).
        self._limiter = limiter
        # Shared single-door gateway for the whole run: when set, this
        # shard's proxy is embedded behind it as route reme-s<i> and
        # binds no own listener; when None (tests/autonomous use) the
        # shard proxy keeps its historical own listener.
        self._gateway = gateway
        self.proxy: MeteringProxy | None = None
        self._container_name: str | None = None
        self._published_port: int | None = None
        self._current_family: str | None = None
        self._current_data_dir: Path | None = None
        self.container_starts_ms: list[float] = []
        self.image_digest = resolved.image_digest
        self.closed = False

    # -- identity / urls ------------------------------------------------------

    @property
    def base_url(self) -> str:
        if self._published_port is None:
            raise SessionActionError("reme shard: container is not started")
        return f"http://127.0.0.1:{self._published_port}"

    @property
    def mcp_url(self) -> str:
        return f"{self.base_url}/mcp"

    @property
    def _container_label(self) -> str:
        safe_token = re.sub(r"[^A-Za-z0-9_.-]", "-", self.run_token)
        return f"memroi-reme-{self.shard_index}-{safe_token}"

    # -- docker helpers ---------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "reme shard: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"reme shard: docker command timed out: {argv[:3]}"
            ) from exc

    def _remove_container(self) -> None:
        if not self._container_name:
            return
        self._docker(["docker", "rm", "-f", self._container_name])

    # -- lifecycle ----------------------------------------------------------------

    def start(self) -> None:
        """Start the metering proxy (containers start per family)."""

        if self.proxy is not None:
            return
        llm_key = resolve_secret(
            self.config.llm_api_key_env,
            self.config.llm_api_key_token_file,
            "llm",
        )
        embedding_key = resolve_secret(
            self.config.embedding_api_key_env,
            self.config.embedding_api_key_token_file,
            "embedding",
        )
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ledger_path = self.workdir / f"proxy-ledger-{self.run_token}.jsonl"
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=self.config.llm_base_url,
            upstream_embedding_base_url=self.config.embedding_upstream_base_url,
            llm_api_key=llm_key,
            embedding_api_key=embedding_key,
            rates=self._rates,
            ledger_path=ledger_path,
            limiter=self._limiter,
            request_timeout_s=REME_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # One memory reasoning effort for every arm (provider.json).
            reasoning_effort=self._memory_reasoning_effort,
            reasoning_style=reasoning_style(self.config.llm_base_url),
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
        )
        if embedded:
            assert self._gateway is not None
            self._gateway.register_route(f"reme-s{self.shard_index}", self.proxy)
        else:
            self.proxy.start()

    def start_family(self, scenario_id: str) -> Path:
        """(Re)create the shard container with a fresh family workspace."""

        if self.proxy is None:
            self.start()
        assert self.proxy is not None
        scenario_id = str(scenario_id)
        if self._current_family == scenario_id and self._current_data_dir is not None:
            if self.health():
                return self._current_data_dir
            self._current_family = None
            self._current_data_dir = None
            self._remove_container()
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", scenario_id)
        family_root = self.workdir / f"{safe}-{self.run_token}"
        data_dir = family_root / "data"
        if data_dir.exists():
            raise SessionActionError(
                f"reme shard: family workspace already exists: {data_dir}"
            )
        data_dir.mkdir(mode=0o700, parents=True)
        try:
            resolved_root = data_dir.resolve()
            resolved_workdir = self.workdir.resolve()
            if not resolved_root.is_relative_to(resolved_workdir):
                raise SessionActionError(
                    f"reme shard: family data dir escapes shard workdir: {data_dir}"
                )
        except OSError as exc:
            raise SessionActionError(
                f"reme shard: cannot resolve family data dir {data_dir}: {exc}"
            ) from exc
        service_config = self._write_service_config(family_root)
        self._remove_container()
        self._container_name = self._container_label
        self._published_port = _free_port()
        argv = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self._container_name,
            "-p",
            f"127.0.0.1:{self._published_port}:{self.config.service_port}",
            "--add-host=host.docker.internal:host-gateway",
            "-v",
            f"{data_dir}:/data",
            "-v",
            f"{service_config}:/config/reme.yaml:ro",
            "-e",
            f"TZ={self.config.timezone}",
            "-e",
            f"REME_TIMEZONE={self.config.timezone}",
            "-e",
            "REME_WORKSPACE_DIR=/data",
            "-e",
            "REME_CONFIG=/config/reme.yaml",
            self.config.image_ref,
        ]
        started = self._clock()
        exit_code, stdout, stderr = self._docker(argv)
        if exit_code != 0:
            self._published_port = None
            raise SessionActionError(
                "reme shard: docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._wait_healthy()
        self.container_starts_ms.append(float((self._clock() - started) * 1000.0))
        self._verify_app_config()
        self._current_family = scenario_id
        self._current_data_dir = data_dir
        return data_dir

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._remove_container()
        finally:
            self._current_family = None
            self._current_data_dir = None
            self._published_port = None
            if self.proxy is not None:
                self.proxy.stop()
                self.proxy = None

    # -- service config -------------------------------------------------------------

    def _write_service_config(self, family_root: Path) -> Path:
        assert self.proxy is not None
        cfg = self.config
        proxy_base = self.proxy.base_url
        lines = [
            "extends: default",
            "components:",
            "  as_embedding:",
            "    default:",
            "      backend: openai",
            f"      model: {_yaml_str(cfg.embedding_model)}",
            f"      dimensions: {int(cfg.embedding_dimensions)}",
            "      credential:",
            f"        api_key: {_yaml_str(self.proxy.client_api_key)}",
            f"        base_url: {_yaml_str(proxy_base)}",
            "      parameters: {}",
            "  embedding_store:",
            "    default:",
            "      backend: local",
            "      as_embedding: default",
            "  file_store:",
            "    default:",
            "      backend: local",
            "      store_name: local",
            "      embedding_store: default",
            "      keyword_index: default",
            "      file_graph: default",
            "      tag_index: default",
            "  as_llm:",
            "    default:",
            "      backend: openai",
            f"      model: {_yaml_str(cfg.llm_model)}",
            "      stream: false",
            "      context_size: 200000",
            "      credential:",
            f"        api_key: {_yaml_str(self.proxy.client_api_key)}",
            f"        base_url: {_yaml_str(proxy_base)}",
            "      parameters:",
            f"        max_tokens: {int(cfg.llm_max_tokens)}",
            f"        temperature: {float(cfg.llm_temperature)}",
            # The plugin's scheduled execute_dream is driven by the
            # backend at each probe barrier (REME_DREAM_DEVIATION); the
            # service's own wall-clock dream cron must not fire mid-run.
            "jobs:",
            "  dream_cron:",
            "    enabled: false",
        ]
        path = family_root / "reme-service.yaml"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return path

    # -- observational calls -----------------------------------------------------------

    def _post_job(
        self, job: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{job}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload or {}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._http_timeout_s) as response:
            parsed = json.load(response)
        if not isinstance(parsed, dict):
            raise SessionActionError(f"reme shard: {job} returned a non-object reply")
        return parsed

    def health(self) -> bool:
        if self._published_port is None:
            return False
        try:
            reply = self._post_job("health_check")
        except Exception:
            return False
        if reply.get("success") is not True:
            return False
        metadata = reply.get("metadata")
        health = metadata.get("health") if isinstance(metadata, Mapping) else None
        return isinstance(health, Mapping) and health.get("healthy") is True

    def app_config(self) -> dict[str, Any]:
        try:
            reply = self._post_job("app_config")
        except Exception as exc:
            raise SessionActionError(
                f"reme shard: app_config call failed: {type(exc).__name__}: {exc}"
            ) from exc
        answer = reply.get("answer")
        return dict(answer) if isinstance(answer, Mapping) else {}

    def status(self) -> dict[str, Any]:
        """Observational snapshot for the backend barrier.

        Merges the ``status`` memory snapshot with the ``health_check``
        component counts (file_store chunks / embedding health). Never
        issues memory-mutating jobs.
        """

        result: dict[str, Any] = {
            "n_chunks": None,
            "n_chunks_with_embedding": None,
            "embedding_healthy": None,
            "healthy": False,
        }
        if self._published_port is None:
            return result
        try:
            health_reply = self._post_job("health_check")
        except Exception:
            health_reply = {}
        metadata = (
            health_reply.get("metadata") if isinstance(health_reply, dict) else None
        )
        health = metadata.get("health") if isinstance(metadata, Mapping) else None
        if isinstance(health, Mapping):
            result["healthy"] = health.get("healthy") is True
            components = health.get("components")
            if isinstance(components, Mapping):
                file_store = components.get("file_store")
                fs_default = (
                    file_store.get("default")
                    if isinstance(file_store, Mapping)
                    else None
                )
                if isinstance(fs_default, Mapping):
                    for key in ("n_chunks", "n_chunks_with_embedding"):
                        value = fs_default.get(key)
                        if isinstance(value, (int, float)) and not isinstance(
                            value, bool
                        ):
                            result[key] = int(value)
                    result["file_store"] = dict(fs_default)
                embedding_store = components.get("embedding_store")
                es_default = (
                    embedding_store.get("default")
                    if isinstance(embedding_store, Mapping)
                    else None
                )
                if isinstance(es_default, Mapping):
                    result["embedding_store"] = dict(es_default)
                    value = es_default.get("is_healthy")
                    if isinstance(value, bool):
                        result["embedding_healthy"] = bool(value)
                    dims = es_default.get("dimensions")
                    if isinstance(dims, (int, float)) and not isinstance(dims, bool):
                        result["embedding_dimensions"] = int(dims)
        try:
            status_reply = self._post_job("status")
        except Exception:
            status_reply = {}
        if isinstance(status_reply, dict):
            result["status_reply"] = status_reply
        return result

    # -- preflight ------------------------------------------------------------------------

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            if self.health():
                return
            if self._clock() >= deadline:
                self._remove_container()
                self._published_port = None
                raise SessionActionError(
                    "reme shard: container did not become healthy within "
                    f"{self.config.limits.startup_timeout_s}s "
                    f"(shard={self.shard_index})"
                )
            self._sleep(0.5)

    def _verify_app_config(self) -> None:
        assert self.proxy is not None
        config = self.app_config()
        components = config.get("components")
        if not isinstance(components, Mapping):
            raise SessionActionError("reme shard: app_config has no components block")
        for component in ("as_llm", "as_embedding"):
            group = components.get(component)
            default = group.get("default") if isinstance(group, Mapping) else None
            if not isinstance(default, Mapping):
                raise SessionActionError(
                    f"reme shard: app_config missing components.{component}.default"
                )
            credential = default.get("credential")
            base_url = (
                credential.get("base_url") if isinstance(credential, Mapping) else None
            )
            expected = f":{self.proxy.port}/"
            if not isinstance(base_url, str) or expected not in base_url:
                raise SessionActionError(
                    f"reme shard: {component} base_url does not point at the "
                    f"metering proxy (got {base_url!r}); refusing live run"
                )
        embedding = components["as_embedding"]["default"]
        dims = embedding.get("dimensions")
        if dims != self.config.embedding_dimensions:
            raise SessionActionError(
                f"reme shard: embedding dimensions {dims!r} != template "
                f"{self.config.embedding_dimensions}"
            )
        file_store = components.get("file_store")
        fs_default = (
            file_store.get("default") if isinstance(file_store, Mapping) else None
        )
        store = (
            fs_default.get("embedding_store")
            if isinstance(fs_default, Mapping)
            else None
        )
        if store != "default":
            raise SessionActionError(
                f"reme shard: file_store embedding_store is {store!r}, expected "
                "'default' (hybrid 2048d not configured)"
            )
