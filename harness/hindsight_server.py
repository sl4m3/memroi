"""Local Hindsight server lifecycle for the ``hindsight`` arm.

One server + one external PostgreSQL (pgvectorscale, pinned) serve
every family; isolation is per-family banks
(``memroi-hs-{run_token}-{scenario_id}``), which the plugin resolves
from the explicit ``bankId`` in each family's synthesized config.
The server module makes only observational calls (``GET /health``,
``GET /version``, operations listing); memory delivery and recall
happen exclusively inside the pinned plugin hook entrypoints (see
``harness/hindsight_backend.py``) — this module never calls retain or
recall endpoints.

All provider egress (LLM extraction/consolidation and embeddings)
goes through the run's single ``GatewayProxy`` on the ``hindsight``
route (or an owned ``MeteringProxy`` listener in autonomous use):
the containers receive the proxy route URL and the proxy's dummy
client key; real upstream credentials never leave the host process.
Only the pinned slim image is used (no local embedding/reranker
models): the product's Cohere-compatible reranker client is pointed,
through the same route, at the operator's reranker service.
"""

from __future__ import annotations

import json
import os
import re
import secrets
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

from harness.hindsight_backend import (
    ResolvedHindsightConfig,
    hindsight_bank_id,
    resolve_secret,
)
from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_baselines import SessionActionError, reasoning_style

DockerRunner = Callable[[Sequence[str]], tuple[int, str, str]]

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Finite upstream timeout for the hindsight metering proxy.
# Justification mirrors the ReMe precedent (REME_PROXY_REQUEST_TIMEOUT_S
# =180: p99 ~18s, observed max ~36s in the ReMe ledgers); Hindsight
# extraction calls in phase 0 completed in ~2-7s. 180s bounds a hung
# upstream instead of letting it stall a stage barrier.
HINDSIGHT_PROXY_REQUEST_TIMEOUT_S = 180.0

_MIN_API_VERSION = (0, 8, 6)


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


def _semver(text: Any) -> tuple[int, int, int] | None:
    if not isinstance(text, str):
        return None
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", text.strip())
    if not match:
        return None
    return (
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3) or 0),
    )


class HindsightServer:
    """One local Hindsight server + PG for the whole run."""

    def __init__(
        self,
        resolved: ResolvedHindsightConfig,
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
        self.config = resolved
        self._memory_reasoning_effort = memory_reasoning_effort
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = str(run_token)
        self._rates = dict(rates) if rates else dict(_DEFAULT_RATES)
        self._docker_runner = docker_runner or _subprocess_docker_runner
        self._sleep = sleep_fn
        self._clock = clock
        self._http_timeout_s = float(http_timeout_s)
        self._limiter = limiter
        self._gateway = gateway
        self.proxy: MeteringProxy | None = None
        # Run-wide telescoping-settle baseline (hindsight_backend):
        # snapshot taken right after proxy creation, BEFORE the
        # embedding preflight probe writes its row to the same ledger,
        # so family deltas sum to the ledger total including preflight.
        self.proxy_baseline0: dict[str, Any] = {}
        self._started = False
        self.closed = False
        self._families: set[str] = set()
        self._families_lock = threading.Lock()
        self._api_port: int | None = None
        self._pg_port: int | None = None
        self._env_files: list[Path] = []
        self.container_starts_ms: list[float] = []
        self.image_digest = resolved.image_digest
        self.database_digest = resolved.database_digest
        self.api_version: str | None = None

    # -- identity / urls ------------------------------------------------------

    @staticmethod
    def _safe_token(run_token: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_token))

    @property
    def _network(self) -> str:
        return f"memroi-hs-{self._safe_token(self.run_token)}"

    @property
    def _pg_name(self) -> str:
        return f"memroi-hs-pg-{self._safe_token(self.run_token)}"

    @property
    def _api_name(self) -> str:
        return f"memroi-hs-api-{self._safe_token(self.run_token)}"

    @property
    def base_url(self) -> str:
        if self._api_port is None:
            raise SessionActionError("hindsight server: container is not started")
        return f"http://127.0.0.1:{self._api_port}"

    def bank_id(self, scenario_id: str) -> str:
        return hindsight_bank_id(self.run_token, str(scenario_id))

    # -- docker helpers ---------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "hindsight server: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"hindsight server: docker command timed out: {argv[:3]}"
            ) from exc

    def _remove_container(self, name: str) -> None:
        self._docker(["docker", "rm", "-f", name])

    def _write_env_file(self, name: str, lines: Sequence[str]) -> Path:
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workdir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        self._env_files.append(path)
        return path

    # -- lifecycle --------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        cfg = self.config
        llm_key = resolve_secret(cfg.llm_api_key_env, cfg.llm_api_key_token_file, "llm")
        embedding_key = resolve_secret(
            cfg.embedding_api_key_env,
            cfg.embedding_api_key_token_file,
            "embedding",
        )
        self.workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ledger_path = self.workdir / f"hindsight-proxy-ledger-{self.run_token}.jsonl"
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            upstream_embedding_base_url=cfg.embedding_upstream_base_url,
            llm_api_key=llm_key,
            embedding_api_key=embedding_key,
            rates=self._rates,
            ledger_path=ledger_path,
            limiter=self._limiter,
            request_timeout_s=HINDSIGHT_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # The hindsight server's embeddings client (openai SDK
            # default) sends encoding_format="base64" that the local
            # Nemotron upstream rejects (phase-0 G4); only this route
            # opts into the proxy-side normalization.
            normalize_embedding_encoding_format=True,
            # The hindsight server's reflect agent sends
            # tool_choice="required" with tools, which the Meta
            # upstream rejects (only "auto" is supported); only this
            # route opts into the proxy-side normalization (flagged
            # per-row in the ledger as tool_choice_rewritten).
            normalize_tool_choice=True,
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
            # One memory reasoning effort for every arm (provider.json).
            reasoning_effort=self._memory_reasoning_effort,
            reasoning_style=reasoning_style(cfg.llm_base_url),
            # The product's own reranker client (Cohere-compatible)
            # reaches the operator's reranker service through this hop:
            # the container cannot reach host loopback directly.
            upstream_rerank_url=(
                cfg.reranker_endpoint if cfg.reranker_provider == "cohere" else None
            ),
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        if embedded:
            assert self._gateway is not None
            self._gateway.register_route("hindsight", self.proxy)
        else:
            self.proxy.start()
        assert self.proxy is not None
        route_base = self.proxy.base_url  # container-reachable .../v1

        pg_password = secrets.token_urlsafe(24)
        pg_env = self._write_env_file(
            f"pg-{self.run_token}.env",
            [
                f"POSTGRES_PASSWORD={pg_password}",
                "POSTGRES_USER=hindsight",
                "POSTGRES_DB=hindsight",
            ],
        )
        started = self._clock()
        exit_code, _out, stderr = self._docker(
            ["docker", "network", "create", self._network]
        )
        if exit_code != 0:
            # Network may already exist from a previous start in tests.
            pass
        self._pg_port = _free_port()
        exit_code, stdout, stderr = self._docker(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self._pg_name,
                "--network",
                self._network,
                "-p",
                f"127.0.0.1:{self._pg_port}:5432",
                "--env-file",
                str(pg_env),
                cfg.database_ref,
            ]
        )
        if exit_code != 0:
            raise SessionActionError(
                "hindsight server: postgres docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._wait_pg_ready()

        srv_env = self._write_env_file(
            f"srv-{self.run_token}.env",
            [
                f"HINDSIGHT_API_DATABASE_URL=postgresql://hindsight:{pg_password}@{self._pg_name}:5432/hindsight",
                "HINDSIGHT_API_LLM_PROVIDER=openai",
                f"HINDSIGHT_API_LLM_BASE_URL={route_base}",
                f"HINDSIGHT_API_LLM_MODEL={cfg.llm_model}",
                f"HINDSIGHT_API_LLM_API_KEY={self.proxy.client_api_key}",
                f"HINDSIGHT_API_LLM_TEMPERATURE={float(cfg.llm_temperature)}",
                f"HINDSIGHT_API_LLM_MAX_CONCURRENT={int(cfg.llm_max_concurrent)}",
                # Skip the product's startup LLM connection-check call:
                # it is a metered LLM call outside any family stage and
                # would break the ledger == extraction reconciliation
                # (measured in the phase-5 smoke). Our own preflight
                # (health + version + embedding probe) still gates start.
                "HINDSIGHT_API_SKIP_LLM_VERIFICATION=true",
                "HINDSIGHT_API_EMBEDDINGS_PROVIDER=openai",
                f"HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL={route_base}",
                f"HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL={cfg.embedding_model}",
                f"HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY={self.proxy.client_api_key}",
                f"HINDSIGHT_API_EMBEDDINGS_OPENAI_DIMENSIONS={int(cfg.embedding_dimensions)}",
                f"HINDSIGHT_API_EMBEDDINGS_MAX_INPUT_TOKENS={int(cfg.embedding_max_input_tokens)}",
                f"HINDSIGHT_API_RERANKER_PROVIDER={cfg.reranker_provider}",
                *(
                    [
                        f"HINDSIGHT_API_RERANKER_COHERE_BASE_URL={route_base}/rerank",
                        f"HINDSIGHT_API_RERANKER_COHERE_MODEL={cfg.reranker_model}",
                        f"HINDSIGHT_API_RERANKER_COHERE_API_KEY={self.proxy.client_api_key}",
                    ]
                    if cfg.reranker_provider == "cohere"
                    else []
                ),
                f"HINDSIGHT_API_VECTOR_EXTENSION={cfg.vector_extension}",
                f"HINDSIGHT_API_WORKER_ID=memroi-hs-{self.run_token}",
                "HINDSIGHT_ENABLE_CP=false",
                f"TZ={cfg.timezone}",
            ],
        )
        self._api_port = _free_port()
        exit_code, stdout, stderr = self._docker(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self._api_name,
                "--network",
                self._network,
                "--add-host=host.docker.internal:host-gateway",
                "-p",
                f"127.0.0.1:{self._api_port}:{cfg.service_port}",
                "--env-file",
                str(srv_env),
                "--stop-timeout",
                "75",
                cfg.image_ref,
            ]
        )
        if exit_code != 0:
            self._remove_container(self._pg_name)
            self._api_port = None
            raise SessionActionError(
                "hindsight server: docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._started = True
        self._wait_healthy()
        self.container_starts_ms.append(float((self._clock() - started) * 1000.0))
        self._verify_preflight()

    def _wait_pg_ready(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            exit_code, _out, _err = self._docker(
                [
                    "docker",
                    "exec",
                    self._pg_name,
                    "pg_isready",
                    "-U",
                    "hindsight",
                    "-d",
                    "hindsight",
                ]
            )
            if exit_code == 0:
                return
            if self._clock() >= deadline:
                self._remove_container(self._pg_name)
                raise SessionActionError(
                    "hindsight server: postgres did not become ready within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def start_family(self, scenario_id: str) -> str:
        """Register a family and return its deterministic bank id.

        The bank itself is created by the plugin's SessionStart
        bank-configure step; this module never creates banks through
        memory APIs.
        """

        if not self._started:
            self.start()
        scenario_id = str(scenario_id)
        with self._families_lock:
            self._families.add(scenario_id)
        return self.bank_id(scenario_id)

    @property
    def families(self) -> list[str]:
        with self._families_lock:
            return sorted(self._families)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._remove_container(self._api_name)
        finally:
            self._remove_container(self._pg_name)
            self._docker(["docker", "network", "rm", self._network])
            self._started = False
            self._api_port = None
            self._pg_port = None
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

    # -- observational calls -----------------------------------------------------------

    def _get_json(self, path: str) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(
                request, timeout=self._http_timeout_s
            ) as response:
                parsed = json.load(response)
                return int(response.status), dict(parsed) if isinstance(
                    parsed, Mapping
                ) else {}
        except urllib.error.HTTPError as exc:
            try:
                parsed = json.loads(exc.read() or b"{}")
            except (ValueError, UnicodeDecodeError):
                parsed = {}
            return int(exc.code), dict(parsed) if isinstance(parsed, Mapping) else {}

    def health(self) -> bool:
        if self._api_port is None:
            return False
        try:
            status, body = self._get_json("/health")
        except Exception:
            return False
        return status == 200 and body.get("status") == "healthy"

    def version(self) -> dict[str, Any]:
        status, body = self._get_json("/version")
        if status != 200:
            status, body = self._get_json("/v1/version")
        return body if status == 200 else {}

    def operations(
        self,
        bank_id: str,
        *,
        status: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[dict[str, Any]]:
        """Observational operations listing for one bank (404 -> []).

        The server lists operations most-recent-first with ``limit``
        defaulting to 20 (range 1-100) and optional ``status``/``type``
        filters plus ``offset`` pagination (API reference, operations
        page). Callers that need receipts for specific operation ids
        must not rely on first-page membership (see
        ``operation_status``) and callers that need a pending count
        must paginate the status filters (see ``pending_operations``).
        """

        if self._api_port is None:
            return []
        params: dict[str, Any] = {}
        if status is not None:
            params["status"] = status
        if limit is not None:
            params["limit"] = int(limit)
        if offset is not None:
            params["offset"] = int(offset)
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        try:
            code, body = self._get_json(
                f"/v1/default/banks/{bank_id}/operations{query}"
            )
        except Exception:
            return []
        if code == 404:
            return []
        ops = body.get("operations") or body.get("items") or []
        return [dict(op) for op in ops if isinstance(op, Mapping)]

    def pending_operations(self, bank_id: str) -> list[dict[str, Any]]:
        """All non-terminal operations of a bank (pending + processing).

        Paginates the ``status`` filters at the server maximum page
        size so the count is not bounded by the default first page
        (20 most recent operations of *any* status).
        """

        collected: list[dict[str, Any]] = []
        seen: set[str] = set()
        page_size = 100
        for status_filter in ("pending", "processing"):
            offset = 0
            for _page in range(1000):
                page = self.operations(
                    bank_id, status=status_filter, limit=page_size, offset=offset
                )
                fresh = 0
                for op in page:
                    op_id = str(op.get("operation_id") or op.get("id") or "")
                    if op_id and op_id in seen:
                        continue
                    if op_id:
                        seen.add(op_id)
                    fresh += 1
                    collected.append(op)
                if len(page) < page_size or fresh == 0:
                    break
                offset += len(page)
        return [
            op
            for op in collected
            if str(op.get("status") or "").lower()
            not in ("completed", "failed", "cancelled", "error")
        ]

    def operation_status(
        self, bank_id: str, operation_id: str
    ) -> dict[str, Any] | None:
        """Observational per-operation status lookup (404 -> None)."""

        if self._api_port is None:
            return None
        quoted = urllib.parse.quote(str(operation_id), safe="")
        try:
            code, body = self._get_json(
                f"/v1/default/banks/{bank_id}/operations/{quoted}"
            )
        except Exception:
            return None
        if code != 200 or not body:
            return None
        nested = body.get("operation")
        row = nested if isinstance(nested, Mapping) else body
        return dict(row)

    def status(self, bank_id: str | None = None) -> dict[str, Any]:
        """Observational snapshot: health + operation counts."""

        result: dict[str, Any] = {"healthy": self.health()}
        if bank_id:
            ops = self.operations(bank_id)
            pending = self.pending_operations(bank_id)
            result["operations_total"] = len(ops)
            result["operations_pending"] = len(pending)
            result["operations"] = ops
        return result

    # -- preflight ------------------------------------------------------------------------

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            if self.health():
                return
            if self._clock() >= deadline:
                self._remove_container(self._api_name)
                self._remove_container(self._pg_name)
                self._api_port = None
                raise SessionActionError(
                    "hindsight server: container did not become healthy within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def _verify_preflight(self) -> None:
        assert self.proxy is not None
        version = self.version()
        api_version = version.get("api_version") or version.get("version")
        parsed = _semver(api_version)
        if parsed is None or parsed < _MIN_API_VERSION:
            raise SessionActionError(
                f"hindsight server: api_version {api_version!r} is below "
                f"the plugin's idempotent-retain floor "
                f"{'.'.join(str(p) for p in _MIN_API_VERSION)}; refusing live run"
            )
        self.api_version = str(api_version)
        # Embedding preflight through the metering route (also exercises
        # the base64 -> float normalization): the local upstream must
        # answer 2048-dim vectors. This is a metering-path probe, not a
        # memory call, and it lands before any family snapshot.
        payload = {
            "model": self.config.embedding_model,
            "input": ["hindsight preflight"],
            "encoding_format": "base64",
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
            with urllib.request.urlopen(
                request, timeout=self._http_timeout_s
            ) as response:
                reply = json.loads(response.read() or b"{}")
        except Exception as exc:
            raise SessionActionError(
                f"hindsight server: embedding preflight failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        data = reply.get("data") if isinstance(reply, Mapping) else None
        first = data[0] if isinstance(data, list) and data else None
        embedding = first.get("embedding") if isinstance(first, Mapping) else None
        dims = len(embedding) if isinstance(embedding, list) else None
        if dims != int(self.config.embedding_dimensions):
            raise SessionActionError(
                f"hindsight server: embedding preflight dims {dims!r} != "
                f"template {self.config.embedding_dimensions}; refusing live run"
            )
