"""Local self-hosted Honcho server for the ``honcho`` arm.

One pinned Honcho deployment serves every family of a run, as the
developer's ``docker-compose.yml.example`` lays it out: a pgvector
Postgres database, a Redis cache, the API container
(``sh docker/entrypoint.sh``: provisions the schema, then serves
FastAPI on port 8000) and the deriver worker
(``python -m src.deriver``), all from pinned images on one run-scoped
docker network. Nothing runs in Honcho's cloud: the plugin is pointed
at this server, authentication stays off (the developer's local
default) and no cloud key exists anywhere.

Families are isolated by workspace (``memroi-hon-{run_token}-{scenario}``,
see ``honcho_workspace_name``). The workspace, its peers and its session
are created by the plugin's own hooks; this module makes only
observational calls (``/health``, ``/openapi.json`` for the version,
the workspace queue status, explicit-conclusion counts) plus the
developer's ``schedule_dream`` endpoint, which the backend uses to run
Honcho's dream thresholds on the recorded session clock.

All provider egress (deriver, summaries, dreams, dialectic and
embeddings) goes through the run's ``GatewayProxy`` on the ``honcho``
route (or an owned ``MeteringProxy`` listener in autonomous use): the
containers receive the proxy route URL and the proxy's dummy client
key, never the upstream credentials.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.honcho_backend import (
    ResolvedHonchoConfig,
    honcho_workspace_name,
    resolve_secret,
)
from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_baselines import SessionActionError

DockerRunner = Callable[[Sequence[str]], tuple[int, str, str]]

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Finite upstream timeout, same bound as the other server-backed arms.
HONCHO_PROXY_REQUEST_TIMEOUT_S = 180.0

# Every Honcho module that makes an LLM call (src/config.py at v3.8.0).
# Each gets the run model through the proxy with the openai transport.
_LLM_MODULE_PREFIXES: tuple[str, ...] = (
    "DERIVER_MODEL_CONFIG",
    "SUMMARY_MODEL_CONFIG",
    "DREAM_DEDUCTION_MODEL_CONFIG",
    "DREAM_INDUCTION_MODEL_CONFIG",
    "DIALECTIC_LEVELS__minimal__MODEL_CONFIG",
    "DIALECTIC_LEVELS__low__MODEL_CONFIG",
    "DIALECTIC_LEVELS__medium__MODEL_CONFIG",
    "DIALECTIC_LEVELS__high__MODEL_CONFIG",
    "DIALECTIC_LEVELS__max__MODEL_CONFIG",
)

_THINKING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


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


_INIT_SQL = (
    "CREATE EXTENSION IF NOT EXISTS vector;\n"
    "CREATE EXTENSION IF NOT EXISTS pg_trgm;\n"
    "CREATE EXTENSION IF NOT EXISTS btree_gin;\n"
)


class HonchoServer:
    """One local Honcho deployment for the whole run."""

    def __init__(
        self,
        resolved: ResolvedHonchoConfig,
        *,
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
        if memory_reasoning_effort is not None and (
            str(memory_reasoning_effort) not in _THINKING_EFFORTS
        ):
            raise SessionActionError(
                f"honcho server: memory_reasoning_effort "
                f"{memory_reasoning_effort!r} is not a Honcho thinking_effort "
                f"({sorted(_THINKING_EFFORTS)})"
            )
        self.config = resolved
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = str(run_token)
        self._rates = dict(rates) if rates else dict(_DEFAULT_RATES)
        self._docker_runner = docker_runner or _subprocess_docker_runner
        self._sleep = sleep_fn
        self._clock = clock
        self._http_timeout_s = float(http_timeout_s)
        self._limiter = limiter
        self._gateway = gateway
        self.memory_reasoning_effort = memory_reasoning_effort
        self.proxy: MeteringProxy | None = None
        # Run-wide telescoping-settle baseline, taken before the
        # embedding preflight writes its ledger row.
        self.proxy_baseline0: dict[str, Any] = {}
        self._started = False
        self.closed = False
        self._families: set[str] = set()
        self._families_lock = threading.Lock()
        self._api_port: int | None = None
        self._env_files: list[Path] = []
        self._containers: list[str] = []
        self._network_created = False
        self.container_starts_ms: list[float] = []
        self.image_digest = resolved.image_digest
        self.api_version: str | None = None

    # -- identity / urls ------------------------------------------------------

    @staticmethod
    def _safe_token(run_token: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_token))

    def _name(self, role: str) -> str:
        return f"memroi-hon-{role}-{self._safe_token(self.run_token)}"

    @property
    def network_name(self) -> str:
        return self._name("net")

    @property
    def base_url(self) -> str:
        if self._api_port is None:
            raise SessionActionError("honcho server: api container is not started")
        return f"http://127.0.0.1:{self._api_port}"

    def workspace_name(self, scenario_id: str) -> str:
        return honcho_workspace_name(self.run_token, str(scenario_id))

    # -- docker helpers ---------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "honcho server: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"honcho server: docker command timed out: {list(argv)[:3]}"
            ) from exc

    def _write_private_file(self, name: str, text: str, *, track: bool) -> Path:
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workdir / name
        path.write_text(text, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        if track:
            self._env_files.append(path)
        return path

    def _run_container(self, name: str, argv_tail: Sequence[str], label: str) -> None:
        exit_code, stdout, stderr = self._docker(
            ["docker", "run", "-d", "--name", name, "--network", self.network_name]
            + list(argv_tail)
        )
        if exit_code != 0:
            raise SessionActionError(
                f"honcho server: docker run ({label}) failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._containers.append(name)

    def _proxy_kwargs(self) -> dict[str, Any]:
        """``reasoning_effort`` only where the proxy supports it (PR #8)."""

        params = inspect.signature(MeteringProxy.__init__).parameters
        if self.memory_reasoning_effort and "reasoning_effort" in params:
            return {"reasoning_effort": self.memory_reasoning_effort}
        return {}

    def server_env_lines(self, *, route_base: str, client_key: str) -> list[str]:
        """Honcho settings for the API and deriver containers.

        Everything not listed keeps the developer's default; see the
        module docstring and the PR notes for each choice.
        """

        cfg = self.config
        db_host = self._name("db")
        cache_host = self._name("cache")
        lines = [
            f"DB_CONNECTION_URI=postgresql+psycopg://postgres:postgres@{db_host}:5432/postgres",
            f"CACHE_URL=redis://{cache_host}:6379/0?suppress=true",
            "CACHE_ENABLED=true",
            "AUTH_USE_AUTH=false",
            "LOG_LEVEL=INFO",
            f"TZ={cfg.timezone}",
            # LLM egress: OpenAI-compatible transport into the metering proxy.
            f"LLM_OPENAI_API_KEY={client_key}",
            f"LLM_OPENAI_BASE_URL={route_base}",
            # Embeddings: local Nemotron through the proxy at 1536 dims.
            f"EMBEDDING_MODEL_CONFIG__MODEL={cfg.embedding_model}",
            "EMBEDDING_MODEL_CONFIG__TRANSPORT=openai",
            f"EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL={route_base}",
            f"EMBEDDING_MODEL_CONFIG__OVERRIDES__API_KEY={client_key}",
            f"EMBEDDING_VECTOR_DIMENSIONS={int(cfg.embedding_dimensions)}",
            # Dreams: the auto idle timer is pushed past any run; the
            # backend applies the developer's thresholds on the recorded
            # clock and schedules through the developer's endpoint.
            "DREAM_ENABLED=true",
            "DREAM_IDLE_TIMEOUT_MINUTES=1440",
        ]
        for prefix in _LLM_MODULE_PREFIXES:
            lines.append(f"{prefix}__MODEL={cfg.llm_model}")
            lines.append(f"{prefix}__TRANSPORT=openai")
            if self.memory_reasoning_effort:
                lines.append(f"{prefix}__THINKING_EFFORT={self.memory_reasoning_effort}")
        return lines

    # -- lifecycle --------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        cfg = self.config
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        embedding_key = resolve_secret(
            cfg.embedding_api_key_env, cfg.embedding_api_key_token_file, "embedding"
        )
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ledger_path = self.workdir / f"honcho-proxy-ledger-{self.run_token}.jsonl"
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            upstream_embedding_base_url=cfg.embedding_upstream_base_url,
            llm_api_key=llm_key,
            embedding_api_key=embedding_key,
            rates=self._rates,
            ledger_path=ledger_path,
            limiter=self._limiter,
            request_timeout_s=HONCHO_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # Honcho picks encoding_format="float" itself for hosts it
            # does not know to accept base64 (resolve_encoding_format).
            normalize_embedding_encoding_format=False,
            **self._proxy_kwargs(),
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        started = self._clock()
        try:
            if embedded:
                assert self._gateway is not None
                self._gateway.register_route("honcho", self.proxy)
            else:
                self.proxy.start()
            route_base = self.proxy.base_url  # container-reachable .../v1
            self._start_containers(route_base)
            self._started = True
            self._wait_healthy()
            self.container_starts_ms.append(
                float((self._clock() - started) * 1000.0)
            )
            # Preflight is part of start(): a version/embedding mismatch
            # must tear down everything raised so far, not leak it.
            self._verify_preflight()
        except BaseException:
            self._teardown_after_failed_start()
            raise

    def _start_containers(self, route_base: str) -> None:
        cfg = self.config
        assert self.proxy is not None
        code, stdout, stderr = self._docker(
            ["docker", "network", "create", self.network_name]
        )
        if code != 0:
            raise SessionActionError(
                f"honcho server: docker network create failed (exit={code}): "
                f"{(stderr or stdout).strip()[:400]}"
            )
        self._network_created = True
        token = self._safe_token(self.run_token)
        self._run_container(
            self._name("db"),
            [
                "-e",
                "POSTGRES_DB=postgres",
                "-e",
                "POSTGRES_USER=postgres",
                "-e",
                "POSTGRES_PASSWORD=postgres",
                "-e",
                "POSTGRES_HOST_AUTH_METHOD=trust",
                cfg.database_image_ref,
                "postgres",
                "-c",
                "max_connections=200",
            ],
            "database",
        )
        self._run_container(self._name("cache"), [cfg.cache_image_ref], "cache")
        self._wait_database()
        # The developer's database/init.sql, run once the server is up.
        code, stdout, stderr = self._docker(
            ["docker", "exec", self._name("db"), "psql", "-v", "ON_ERROR_STOP=1",
             "-h", "127.0.0.1", "-U", "postgres", "-d", "postgres", "-c", _INIT_SQL]
        )
        if code != 0:
            raise SessionActionError(
                f"honcho server: database init.sql failed (exit={code}): "
                f"{(stderr or stdout).strip()[:400]}"
            )
        env_file = self._write_private_file(
            f"honcho-srv-{token}.env",
            "\n".join(
                self.server_env_lines(
                    route_base=route_base, client_key=self.proxy.client_api_key
                )
            )
            + "\n",
            track=True,
        )
        self._api_port = _free_port()
        self._run_container(
            self._name("api"),
            [
                "--add-host=host.docker.internal:host-gateway",
                "-p",
                f"127.0.0.1:{self._api_port}:{cfg.service_port}",
                "--env-file",
                str(env_file),
                "--entrypoint",
                "sh",
                cfg.image_ref,
                "docker/entrypoint.sh",
            ],
            "api",
        )
        self._run_container(
            self._name("deriver"),
            [
                "--add-host=host.docker.internal:host-gateway",
                "--env-file",
                str(env_file),
                "--entrypoint",
                "/app/.venv/bin/python",
                cfg.image_ref,
                "-m",
                "src.deriver",
            ],
            "deriver",
        )

    def _wait_database(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            code, _out, _err = self._docker(
                [
                    "docker",
                    "exec",
                    self._name("db"),
                    "pg_isready",
                    # TCP, not the socket: the image's init-time server
                    # listens on the socket only and then restarts.
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                    "-d",
                    "postgres",
                ]
            )
            if code == 0:
                return
            if self._clock() >= deadline:
                raise SessionActionError(
                    "honcho server: database did not become ready within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(1.0)

    def start_family(self, scenario_id: str) -> str:
        """Register a family and return its workspace name.

        The workspace itself is created by the plugin's hooks
        (``getOrCreate`` in the SDK); this module never creates it.
        """

        if not self._started:
            self.start()
        scenario_id = str(scenario_id)
        with self._families_lock:
            self._families.add(scenario_id)
        return self.workspace_name(scenario_id)

    @property
    def families(self) -> list[str]:
        with self._families_lock:
            return sorted(self._families)

    def _teardown_containers(self) -> None:
        for name in reversed(self._containers):
            try:
                self._docker(["docker", "rm", "-f", "-v", name])
            except SessionActionError:
                pass
        self._containers.clear()
        if self._network_created:
            try:
                self._docker(["docker", "network", "rm", self.network_name])
            except SessionActionError:
                pass
            self._network_created = False

    def _teardown_after_failed_start(self) -> None:
        """Undo a failed start(): containers, network, proxy, env files.

        ``closed`` stays False so a later ``start()`` retries from
        scratch (including a fresh preflight) instead of being a no-op.
        """

        self._started = False
        try:
            self._teardown_containers()
        finally:
            self._api_port = None
            for path in self._env_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._env_files.clear()
            if self.proxy is not None:
                try:
                    if not self.proxy.embedded:
                        self.proxy.stop()
                finally:
                    self.proxy = None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._teardown_containers()
        finally:
            self._started = False
            self._api_port = None
            for path in self._env_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._env_files.clear()
            if self.proxy is not None:
                if not self.proxy.embedded:
                    self.proxy.stop()
                self.proxy = None

    # -- observational calls -----------------------------------------------------

    def _request_json(
        self, method: str, path: str, *, body_obj: Any = None
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body_obj).encode("utf-8") if body_obj is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self._http_timeout_s) as response:
                raw = response.read()
                return int(response.status), json.loads(raw or b"null")
        except urllib.error.HTTPError as exc:
            raw = exc.read() if exc.fp is not None else b""
            try:
                return int(exc.code), json.loads(raw or b"null")
            except (ValueError, UnicodeDecodeError):
                return int(exc.code), None

    def health(self) -> bool:
        if self._api_port is None:
            return False
        try:
            status, body = self._request_json("GET", "/health")
        except Exception:
            return False
        return status == 200 and isinstance(body, Mapping) and body.get("status") == "ok"

    def version(self) -> str:
        try:
            status, body = self._request_json("GET", "/openapi.json")
        except Exception:
            return ""
        if status != 200 or not isinstance(body, Mapping):
            return ""
        info = body.get("info")
        return str(info.get("version") or "") if isinstance(info, Mapping) else ""

    def queue_status(self, workspace: str) -> dict[str, Any] | None:
        """Deriver queue status of one workspace (None when unreadable)."""

        if self._api_port is None:
            return None
        path = f"/v3/workspaces/{urllib.parse.quote(str(workspace), safe='')}/queue/status"
        try:
            status, body = self._request_json("GET", path)
        except Exception:
            return None
        if status == 404:
            # Fail closed: by the time the barrier polls, the workspace
            # exists (the seed recall created it), so a 404 means a
            # broken route/API shape, not an empty queue. Returning
            # zeros here would fake a drained queue; None makes the
            # barrier wait and then fail loudly at its deadline.
            return None
        if status != 200 or not isinstance(body, Mapping):
            return None
        return dict(body)

    def explicit_conclusion_count(
        self, workspace: str, observer: str, observed: str
    ) -> int | None:
        """Explicit conclusions of one collection (the dream threshold count)."""

        if self._api_port is None:
            return None
        path = (
            f"/v3/workspaces/{urllib.parse.quote(str(workspace), safe='')}"
            "/conclusions/list?page=1&size=1"
        )
        body_obj = {
            "filters": {
                "observer_id": str(observer),
                "observed_id": str(observed),
                "level": "explicit",
            }
        }
        try:
            status, body = self._request_json("POST", path, body_obj=body_obj)
        except Exception:
            return None
        if status != 200 or not isinstance(body, Mapping):
            return None
        total = body.get("total")
        return int(total) if isinstance(total, int) and not isinstance(total, bool) else None

    def schedule_dream(
        self, workspace: str, observer: str, observed: str, session_name: str
    ) -> bool:
        """The developer's manual dream endpoint (omni dream, 204 on success)."""

        if self._api_port is None:
            return False
        path = f"/v3/workspaces/{urllib.parse.quote(str(workspace), safe='')}/schedule_dream"
        body_obj = {
            "observer": str(observer),
            "observed": str(observed),
            "dream_type": "omni",
            "session_id": str(session_name),
        }
        status, _body = self._request_json("POST", path, body_obj=body_obj)
        return status in (200, 202, 204)

    # -- preflight ------------------------------------------------------------------

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            if self.health():
                return
            if self._clock() >= deadline:
                raise SessionActionError(
                    "honcho server: api did not become healthy within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(1.0)

    def _verify_preflight(self) -> None:
        assert self.proxy is not None
        api_version = self.version()
        expected = self.config.server_version
        if api_version != expected:
            raise SessionActionError(
                f"honcho server: api version {api_version!r} does not match the "
                f"pinned image {self.config.image_tag!r}; refusing live run"
            )
        self.api_version = api_version
        # Embedding preflight through the metering route: the local
        # upstream must answer vectors of the configured size when asked
        # with ``dimensions`` (Honcho sends it because the vector size is
        # set explicitly).
        payload = {
            "model": self.config.embedding_model,
            "input": ["honcho preflight"],
            "encoding_format": "float",
            "dimensions": int(self.config.embedding_dimensions),
        }
        request = urllib.request.Request(
            f"{self.proxy.host_base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.proxy.client_api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._http_timeout_s) as response:
                reply = json.loads(response.read() or b"{}")
        except Exception as exc:
            raise SessionActionError(
                f"honcho server: embedding preflight failed: {type(exc).__name__}: {exc}"
            ) from exc
        data = reply.get("data") if isinstance(reply, Mapping) else None
        first = data[0] if isinstance(data, list) and data else None
        embedding = first.get("embedding") if isinstance(first, Mapping) else None
        dims = len(embedding) if isinstance(embedding, list) else None
        if dims != int(self.config.embedding_dimensions):
            raise SessionActionError(
                f"honcho server: embedding preflight dims {dims!r} != template "
                f"{self.config.embedding_dimensions}; the upstream must honor "
                f"'dimensions' (Honcho's pgvector store caps at 2000); refusing live run"
            )
