"""Self-hosted Memobase server lifecycle for the ``memobase`` arm.

The developer's own local deployment is the docker-compose stack in
``memodb-io/memobase/src/server``: a ``pgvector/pgvector:pg17``
database, ``redis:7.4`` with a password, and the Memobase API server
(``ghcr.io/memodb-io/memobase``). This module starts the same three
containers, pinned by digest, on a private per-run docker network, and
removes them (and the network and the generated env files) on close.
Nothing here talks to Memobase Cloud.

Server configuration is the shipped default: no ``config.yaml`` is
mounted, so every value comes from ``memobase_server/env.py`` except
the few ``MEMOBASE_*`` environment overrides the arm needs to use the
benchmark's shared model and local embedder instead of OpenAI (LLM and
embedding endpoints, model names, embedding size).

All model egress (profile/event extraction, merges, event summaries,
embeddings) goes through the run's ``GatewayProxy`` on the
``memobase`` route, or an owned ``MeteringProxy`` listener in
autonomous use: the container gets the route URL and the proxy's dummy
client key; real upstream credentials never leave the host process.
The root ``ACCESS_TOKEN``, the database and the redis passwords are
generated per run, written only to ``0600`` files (env files, plus a
read-only mounted ``redis.conf`` for redis — its password never appears
in the long-lived ``redis-server`` argv) in the run's work directory
and deleted on close.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.memobase_backend import (
    MEMOBASE_SERVER_VERSION,
    ResolvedMemobaseConfig,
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

# Memobase's own LLM client uses timeout=120 per completion; the proxy
# bound is a little above it so the server, not the proxy, times out.
MEMOBASE_PROXY_REQUEST_TIMEOUT_S = 180.0
_DB_USER = "memobase"
_DB_NAME = "memobase"
# The redis password lives in this read-only mounted config file, never
# in the redis-server argv (visible in host `ps` / `docker inspect`).
_REDIS_CONF_CONTAINER_PATH = "/run/memroi/redis.conf"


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


def memobase_server_env(
    config: ResolvedMemobaseConfig,
    *,
    route_base: str,
    client_api_key: str,
) -> dict[str, str]:
    """The ``MEMOBASE_*`` overrides (everything else: shipped default)."""

    return {
        "MEMOBASE_LLM_STYLE": "openai",
        "MEMOBASE_LLM_BASE_URL": route_base,
        "MEMOBASE_LLM_API_KEY": client_api_key,
        "MEMOBASE_BEST_LLM_MODEL": config.llm_model,
        # Only the roleplay endpoints read thinking_llm_model; it is set
        # to the run model so no code path can ask for an OpenAI model.
        "MEMOBASE_THINKING_LLM_MODEL": config.llm_model,
        "MEMOBASE_EMBEDDING_PROVIDER": "openai",
        "MEMOBASE_EMBEDDING_BASE_URL": route_base,
        "MEMOBASE_EMBEDDING_API_KEY": client_api_key,
        "MEMOBASE_EMBEDDING_MODEL": config.embedding_model,
        "MEMOBASE_EMBEDDING_DIM": str(int(config.embedding_dimensions)),
    }


class MemobaseServer:
    """One local Memobase stack (db + redis + api) for the whole run."""

    def __init__(
        self,
        resolved: ResolvedMemobaseConfig,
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
        proxy_cls: Any = MeteringProxy,
    ) -> None:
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
        self._proxy_cls = proxy_cls
        self.proxy: Any | None = None
        self.proxy_baseline0: dict[str, Any] = {}
        self.reasoning_effort_applied = False
        self._started = False
        self.closed = False
        self._api_port: int | None = None
        self._env_files: list[Path] = []
        self._containers: list[str] = []
        self._network_created = False
        self.container_starts_ms: list[float] = []
        self.api_version: str | None = None
        self._access_token = secrets.token_urlsafe(24)
        self._db_password = secrets.token_urlsafe(24)
        self._redis_password = secrets.token_hex(16)

    # -- identity --------------------------------------------------------------

    @staticmethod
    def _safe_token(run_token: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_token))

    def _name(self, part: str) -> str:
        return f"memroi-mb-{part}-{self._safe_token(self.run_token)}"

    @property
    def network_name(self) -> str:
        return self._name("net")

    @property
    def project_url(self) -> str:
        if self._api_port is None:
            raise SessionActionError("memobase server: container is not started")
        return f"http://127.0.0.1:{self._api_port}"

    @property
    def access_token(self) -> str:
        """Root token for the SDK client (in memory only, never logged)."""

        return self._access_token

    # -- docker helpers --------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "memobase server: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"memobase server: docker command timed out: {list(argv)[:3]}"
            ) from exc

    def _checked(self, argv: Sequence[str], what: str) -> str:
        code, stdout, stderr = self._docker(argv)
        if code != 0:
            raise SessionActionError(
                f"memobase server: {what} failed (exit={code}): "
                f"{(stderr or stdout).strip()[:400]}"
            )
        return stdout

    def _write_secret_file(self, name: str, content: str) -> Path:
        """Create a ``0600`` secret file atomically; any failure is loud.

        ``O_CREAT|O_EXCL`` plus an ``fchmod`` on the open descriptor
        means the file is never world-readable, even briefly, and a
        pre-existing path (stale secret from an earlier run) fails the
        start instead of being silently overwritten with new secrets.
        """

        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workdir / name
        self._env_files.append(path)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    fd = -1
                    handle.write(content)
            except BaseException:
                if fd >= 0:
                    os.close(fd)
                raise
        except OSError as exc:
            raise SessionActionError(
                f"memobase server: cannot write secret file {name}: {exc}"
            ) from exc
        return path

    def _write_env_file(self, name: str, values: Mapping[str, str]) -> Path:
        return self._write_secret_file(
            name, "".join(f"{key}={value}\n" for key, value in values.items())
        )

    def _redis_conf(self) -> str:
        return (
            "bind 0.0.0.0 -::1\n"
            "protected-mode no\n"
            "port 6379\n"
            f"requirepass {self._redis_password}\n"
        )

    def _write_redis_conf(self) -> Path:
        return self._write_secret_file(
            f"mb-redis-{self._safe_token(self.run_token)}.conf", self._redis_conf()
        )

    # -- lifecycle -------------------------------------------------------------

    def _make_proxy(self) -> Any:
        cfg = self.config
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        embedding_key = resolve_secret(
            cfg.embedding_api_key_env, cfg.embedding_api_key_token_file, "embedding"
        )
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "upstream_llm_base_url": cfg.llm_base_url,
            "upstream_embedding_base_url": cfg.embedding_upstream_base_url,
            "llm_api_key": llm_key,
            "embedding_api_key": embedding_key,
            "rates": self._rates,
            "ledger_path": self.workdir
            / f"memobase-proxy-ledger-{self._safe_token(self.run_token)}.jsonl",
            "limiter": self._limiter,
            "request_timeout_s": MEMOBASE_PROXY_REQUEST_TIMEOUT_S,
            "embedded": self._gateway is not None,
            # The server's openai embedding call sends
            # encoding_format="float" itself.
            "normalize_embedding_encoding_format": False,
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            "retry_rate_limited": True,
        }
        # One memory_reasoning_effort for every memory LLM call: the
        # shared MeteringProxy accepts it as a constructor option.
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort
            self.reasoning_effort_applied = True
        return self._proxy_cls(**kwargs)

    def start(self) -> None:
        if self._started:
            return
        cfg = self.config
        self.proxy = self._make_proxy()
        self.proxy_baseline0 = dict(self.proxy.snapshot())
        if self._gateway is not None:
            self._gateway.register_route("memobase", self.proxy)
        else:
            self.proxy.start()
        route_base = str(self.proxy.base_url)  # container-reachable .../v1
        started = self._clock()
        self._started = True
        try:
            self._checked(
                ["docker", "network", "create", self.network_name], "network create"
            )
            self._network_created = True
            db_env = self._write_env_file(
                f"mb-db-{self._safe_token(self.run_token)}.env",
                {
                    "POSTGRES_USER": _DB_USER,
                    "POSTGRES_PASSWORD": self._db_password,
                    "POSTGRES_DB": _DB_NAME,
                },
            )
            self._run_container(
                "db",
                ["--env-file", str(db_env), cfg.database.ref],
            )
            redis_conf = self._write_redis_conf()
            self._run_container(
                "redis",
                [
                    "-v",
                    f"{redis_conf}:{_REDIS_CONF_CONTAINER_PATH}:ro",
                    cfg.redis.ref,
                    "redis-server",
                    _REDIS_CONF_CONTAINER_PATH,
                ],
            )
            self._wait_backing_services()
            api_env = self._write_env_file(
                f"mb-api-{self._safe_token(self.run_token)}.env",
                {
                    "DATABASE_URL": (
                        f"postgresql://{_DB_USER}:{self._db_password}"
                        f"@{self._name('db')}:5432/{_DB_NAME}"
                    ),
                    "REDIS_URL": (
                        f"redis://:{self._redis_password}@{self._name('redis')}:6379/0"
                    ),
                    "ACCESS_TOKEN": self._access_token,
                    "PROJECT_ID": cfg.project_id,
                    **memobase_server_env(
                        cfg,
                        route_base=route_base,
                        client_api_key=str(self.proxy.client_api_key),
                    ),
                },
            )
            self._api_port = _free_port()
            self._run_container(
                "api",
                [
                    "--add-host=host.docker.internal:host-gateway",
                    "-p",
                    f"127.0.0.1:{self._api_port}:{cfg.service_port}",
                    "--env-file",
                    str(api_env),
                    cfg.image.ref,
                ],
            )
            self._wait_healthy()
            self.container_starts_ms.append(float((self._clock() - started) * 1000.0))
            self._verify_preflight()
        except BaseException:
            self.close()
            raise

    def _run_container(self, part: str, tail: Sequence[str]) -> None:
        name = self._name(part)
        self._checked(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                name,
                "--network",
                self.network_name,
                *tail,
            ],
            f"docker run {part}",
        )
        self._containers.append(name)

    def _wait_backing_services(self) -> None:
        deadline = self._clock() + float(self.config.startup_timeout_s)
        db_ready = redis_ready = False
        while True:
            if not db_ready:
                code, _out, _err = self._docker(
                    [
                        "docker",
                        "exec",
                        self._name("db"),
                        "pg_isready",
                        "-U",
                        _DB_USER,
                        "-d",
                        _DB_NAME,
                    ]
                )
                db_ready = code == 0
            if not redis_ready:
                # No password in host argv or env: inside the container,
                # redis-cli reads REDISCLI_AUTH extracted from the
                # read-only mounted redis.conf (transient exec only).
                code, out, _err = self._docker(
                    [
                        "docker",
                        "exec",
                        self._name("redis"),
                        "sh",
                        "-c",
                        'REDISCLI_AUTH=$(sed -n "s/^requirepass //p" '
                        f"{_REDIS_CONF_CONTAINER_PATH}); "
                        "export REDISCLI_AUTH; exec redis-cli ping",
                    ]
                )
                redis_ready = code == 0 and "PONG" in (out or "")
            if db_ready and redis_ready:
                return
            if self._clock() >= deadline:
                raise SessionActionError(
                    "memobase server: database/redis did not become ready within "
                    f"{self.config.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for name in reversed(self._containers):
                try:
                    self._docker(["docker", "rm", "-f", name])
                except Exception:
                    pass
            self._containers.clear()
            if self._network_created:
                try:
                    self._docker(["docker", "network", "rm", self.network_name])
                except Exception:
                    pass
                self._network_created = False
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
                if not getattr(self.proxy, "embedded", False):
                    try:
                        self.proxy.stop()
                    except Exception:
                        pass
                self.proxy = None

    # -- observational calls ---------------------------------------------------

    def _get_json(self, path: str) -> tuple[int, Any]:
        request = urllib.request.Request(f"{self.project_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self._http_timeout_s) as resp:
                return int(resp.status), json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            return int(exc.code), None

    def health(self) -> bool:
        if self._api_port is None:
            return False
        try:
            status, body = self._get_json("/api/v1/healthcheck")
        except Exception:
            return False
        return status == 200 and isinstance(body, Mapping) and body.get("errno") == 0

    def version(self) -> str:
        try:
            status, body = self._get_json("/openapi.json")
        except Exception:
            return ""
        if status != 200 or not isinstance(body, Mapping):
            return ""
        info = body.get("info")
        return str(info.get("version") or "") if isinstance(info, Mapping) else ""

    # -- preflight -------------------------------------------------------------

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.startup_timeout_s)
        while True:
            if self.health():
                return
            if self._clock() >= deadline:
                raise SessionActionError(
                    "memobase server: api did not become healthy within "
                    f"{self.config.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def _verify_preflight(self) -> None:
        assert self.proxy is not None
        api_version = self.version()
        if api_version != MEMOBASE_SERVER_VERSION:
            raise SessionActionError(
                f"memobase server: api version {api_version!r} does not match the "
                f"pinned {MEMOBASE_SERVER_VERSION!r}; refusing live run"
            )
        self.api_version = api_version
        # Embedding preflight through the metering route, with the same
        # request shape the server sends (encoding_format + dimensions):
        # the local upstream must answer vectors of the template size.
        payload = {
            "model": self.config.embedding_model,
            "input": ["memobase preflight"],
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
            with urllib.request.urlopen(request, timeout=self._http_timeout_s) as resp:
                reply = json.loads(resp.read() or b"{}")
        except Exception as exc:
            raise SessionActionError(
                f"memobase server: embedding preflight failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        data = reply.get("data") if isinstance(reply, Mapping) else None
        first = data[0] if isinstance(data, list) and data else None
        embedding = first.get("embedding") if isinstance(first, Mapping) else None
        dims = len(embedding) if isinstance(embedding, list) else None
        if dims != int(self.config.embedding_dimensions):
            raise SessionActionError(
                f"memobase server: embedding preflight dims {dims!r} != template "
                f"{self.config.embedding_dimensions}; refusing live run"
            )
