"""Local Cognee server lifecycle for the ``cognee`` arm.

One pinned ``cognee/cognee`` container serves every family;
isolation is per-family datasets (``memroi-cog-{run_token}-{scenario_id}``)
backed by per-dataset stores. Phase-0 G3 measured that dataset
isolation on the pinned server requires backend access control ON
(with it off, all datasets share one store and scoped recall leaks
across families), so the container starts with
``ENABLE_BACKEND_ACCESS_CONTROL=true`` and a per-run generated
default-user password (env file, ``0600``, deleted on close; the
plugin hooks log in as that user — the password is handed to the
backend in memory only, never to the manifest or logs).

The server module makes only observational calls (``GET /health``,
``GET /api/v1/datasets``, dataset status / pipeline-runs listings,
login for its own observational token, dataset delete on cleanup);
memory delivery and recall happen exclusively inside the pinned
plugin hook entrypoints (see ``harness/cognee_backend.py``) — this
module never calls remember/recall/improve endpoints.

All provider egress (LLM extraction/improve and embeddings) goes
through the run's single ``GatewayProxy`` on the ``cognee`` route
(or an owned ``MeteringProxy`` listener in autonomous use): the
container receives the proxy route URL and the proxy's dummy client
key; real upstream credentials never leave the host process. The
pinned server's ``openai_compatible`` embedding engine sends
``encoding_format="float"`` itself (phase-0 G2), so this route does
NOT enable proxy-side encoding normalization.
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

from harness.cognee_backend import (
    ResolvedCogneeConfig,
    cognee_dataset_name,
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

# Upstream timeout for the cognee metering proxy = what Cognee ships.
# The pinned server (cognee 1.6.10, default structured_output_framework
# "litellm_native") calls litellm.acompletion with no timeout argument
# (cognee/infrastructure/llm/structured_output_framework/litellm_native/
# native_adapter.py), so its per-call limit is litellm's default
# request_timeout: DEFAULT_REQUEST_TIMEOUT_SECONDS = 6000.0 in
# litellm/constants.py (cognee pins litellm>=1.102.2,<2.0.0; checked on
# 1.105.0). A shorter proxy timeout would cut calls the product itself
# would still wait for (the ReMe/Letta pattern), so the proxy must not
# be stricter than the product. The stage barrier budget still bounds
# a hung upstream for the run as a whole.
COGNEE_PROXY_REQUEST_TIMEOUT_S = 6000.0

_DOWNLOAD_MARKERS = ("pplx-embed-v1", "GLiNER", "gliner")
_DEFAULT_USER_EMAIL = "default_user@example.com"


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


class CogneeServer:
    """One local Cognee server for the whole run."""

    def __init__(
        self,
        resolved: ResolvedCogneeConfig,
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
        # Run-wide telescoping-settle baseline (cognee_backend):
        # snapshot taken right after proxy creation, BEFORE the
        # embedding preflight probe writes its row to the same ledger,
        # so family deltas sum to the ledger total including preflight.
        self.proxy_baseline0: dict[str, Any] = {}
        self._started = False
        self.closed = False
        self._families: set[str] = set()
        self._families_lock = threading.Lock()
        self._api_port: int | None = None
        self._env_files: list[Path] = []
        self.container_starts_ms: list[float] = []
        self.image_digest = resolved.image_digest
        self.api_version: str | None = None
        # Per-run generated default-user password (server env file +
        # in-memory hand-off to the backend hook env; never persisted
        # anywhere else, never logged).
        self._auth_password = secrets.token_urlsafe(24)
        self._auth_token: str | None = None
        self._auth_lock = threading.Lock()

    # -- identity / urls ------------------------------------------------------

    @staticmethod
    def _safe_token(run_token: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "-", str(run_token))

    @property
    def _api_name(self) -> str:
        return f"memroi-cog-api-{self._safe_token(self.run_token)}"

    @property
    def base_url(self) -> str:
        if self._api_port is None:
            raise SessionActionError("cognee server: container is not started")
        return f"http://127.0.0.1:{self._api_port}"

    @property
    def auth_password(self) -> str:
        return self._auth_password

    def dataset_name(self, scenario_id: str) -> str:
        return cognee_dataset_name(self.run_token, str(scenario_id))

    # -- docker helpers ---------------------------------------------------------

    def _docker(self, argv: Sequence[str]) -> tuple[int, str, str]:
        try:
            return self._docker_runner(list(argv))
        except FileNotFoundError as exc:
            raise SessionActionError(
                "cognee server: docker CLI is not available on PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SessionActionError(
                f"cognee server: docker command timed out: {argv[:3]}"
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
        ledger_path = self.workdir / f"cognee-proxy-ledger-{self.run_token}.jsonl"
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            upstream_embedding_base_url=cfg.embedding_upstream_base_url,
            llm_api_key=llm_key,
            embedding_api_key=embedding_key,
            rates=self._rates,
            ledger_path=ledger_path,
            limiter=self._limiter,
            request_timeout_s=COGNEE_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # Phase-0 G2: the pinned server's openai_compatible
            # embedding engine sends encoding_format="float" itself;
            # no proxy-side normalization on this route.
            normalize_embedding_encoding_format=False,
            # One memory reasoning effort for every arm (provider.json).
            reasoning_effort=self._memory_reasoning_effort,
            reasoning_style=reasoning_style(cfg.llm_base_url),
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        if embedded:
            assert self._gateway is not None
            self._gateway.register_route("cognee", self.proxy)
        else:
            self.proxy.start()
        assert self.proxy is not None
        route_base = self.proxy.base_url  # container-reachable .../v1

        storage_dir = self.workdir / f"storage-{self._safe_token(self.run_token)}"
        storage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if cfg.llm_model.startswith(("openai/", "azure/", "anthropic/", "gemini/")):
            llm_model_qualified = cfg.llm_model
        else:
            llm_model_qualified = f"openai/{cfg.llm_model}"
        srv_env = self._write_env_file(
            f"srv-{self.run_token}.env",
            [
                "ENABLE_BACKEND_ACCESS_CONTROL=true",
                f"DEFAULT_USER_PASSWORD={self._auth_password}",
                f"DEFAULT_USER_EMAIL={_DEFAULT_USER_EMAIL}",
                "HF_HUB_OFFLINE=1",
                "LLM_PROVIDER=openai",
                f"LLM_MODEL={llm_model_qualified}",
                f"LLM_ENDPOINT={route_base}",
                f"LLM_API_KEY={self.proxy.client_api_key}",
                f"LLM_TEMPERATURE={float(cfg.llm_temperature)}",
                "EMBEDDING_PROVIDER=openai_compatible",
                f"EMBEDDING_MODEL={cfg.embedding_model}",
                f"EMBEDDING_DIMENSIONS={int(cfg.embedding_dimensions)}",
                f"EMBEDDING_ENDPOINT={route_base}",
                f"EMBEDDING_API_KEY={self.proxy.client_api_key}",
                f"EMBEDDING_MAX_COMPLETION_TOKENS={int(cfg.embedding_max_input_tokens)}",
                f"DATASET_QUEUE_MAX_CONCURRENT={int(cfg.dataset_queue_max_concurrent)}",
                f"TZ={cfg.timezone}",
            ],
        )
        started = self._clock()
        self._api_port = _free_port()
        exit_code, stdout, stderr = self._docker(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self._api_name,
                "--add-host=host.docker.internal:host-gateway",
                "-p",
                f"127.0.0.1:{self._api_port}:{cfg.service_port}",
                "--env-file",
                str(srv_env),
                "--stop-timeout",
                "75",
                "-v",
                f"{storage_dir}:/cognee-storage",
                cfg.image_ref,
            ]
        )
        if exit_code != 0:
            self._api_port = None
            raise SessionActionError(
                "cognee server: docker run failed "
                f"(exit={exit_code}): {(stderr or stdout).strip()[:400]}"
            )
        self._started = True
        self._wait_healthy()
        self.container_starts_ms.append(float((self._clock() - started) * 1000.0))
        self._verify_preflight()

    def start_family(self, scenario_id: str) -> str:
        """Register a family and return its deterministic dataset name.

        The dataset itself is ensured by the plugin's SessionStart
        (dataset_ensured); this module never creates datasets through
        memory APIs.
        """

        if not self._started:
            self.start()
        scenario_id = str(scenario_id)
        with self._families_lock:
            self._families.add(scenario_id)
        return self.dataset_name(scenario_id)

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

    # -- observational calls -----------------------------------------------------------

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(url, data=body, method=method)
        if content_type:
            request.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(
                request, timeout=self._http_timeout_s
            ) as response:
                raw = response.read()
                return int(response.status), json.loads(raw or b"null")
        except urllib.error.HTTPError as exc:
            raw = exc.read() if exc.fp is not None else b""
            try:
                return int(exc.code), json.loads(raw or b"null")
            except (ValueError, UnicodeDecodeError):
                return int(exc.code), None

    def _login(self) -> str:
        with self._auth_lock:
            if self._auth_token:
                return self._auth_token
            form = urllib.parse.urlencode(
                {"username": _DEFAULT_USER_EMAIL, "password": self._auth_password}
            ).encode("utf-8")
            status, payload = self._request_json(
                "POST",
                "/api/v1/auth/login",
                body=form,
                content_type="application/x-www-form-urlencoded",
            )
            if (
                status != 200
                or not isinstance(payload, Mapping)
                or not payload.get("access_token")
            ):
                raise SessionActionError(
                    f"cognee server: login failed (status={status}); refusing live run"
                )
            self._auth_token = str(payload["access_token"])
            return self._auth_token

    def _authed_json(
        self, method: str, path: str, *, body_obj: Any = None, retry_login: bool = True
    ) -> tuple[int, Any]:
        token = self._login()
        data = json.dumps(body_obj).encode("utf-8") if body_obj is not None else None
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Authorization", f"Bearer {token}")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(
                request, timeout=self._http_timeout_s
            ) as response:
                raw = response.read()
                return int(response.status), json.loads(raw or b"null")
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and retry_login:
                with self._auth_lock:
                    self._auth_token = None
                return self._authed_json(
                    method, path, body_obj=body_obj, retry_login=False
                )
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
        if status != 200 or not isinstance(body, Mapping):
            return False
        return body.get("health") == "healthy" or body.get("status") in (
            "healthy",
            "ready",
        )

    def version(self) -> dict[str, Any]:
        try:
            status, body = self._request_json("GET", "/health")
        except Exception:
            return {}
        return dict(body) if status == 200 and isinstance(body, Mapping) else {}

    def datasets(self) -> list[dict[str, Any]]:
        """Observational datasets listing (name -> UUID resolution)."""

        if self._api_port is None:
            return []
        try:
            status, body = self._authed_json("GET", "/api/v1/datasets")
        except Exception:
            return []
        if status != 200 or not isinstance(body, list):
            return []
        return [dict(row) for row in body if isinstance(row, Mapping)]

    def dataset_id_for(self, dataset_name: str) -> str | None:
        for row in self.datasets():
            if str(row.get("name") or "") == str(dataset_name):
                return str(row.get("id") or "") or None
        return None

    def dataset_status(self, dataset_name: str) -> str:
        """Observational per-dataset processing status ("" when absent)."""

        if self._api_port is None:
            return ""
        dataset_id = str(dataset_name)
        if not re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            dataset_id,
        ):
            resolved = self.dataset_id_for(dataset_id)
            if not resolved:
                return ""
            dataset_id = resolved
        try:
            status, body = self._authed_json(
                "GET",
                f"/api/v1/datasets/status?dataset={urllib.parse.quote(dataset_id)}",
            )
        except Exception:
            return ""
        if status != 200 or not isinstance(body, Mapping):
            return ""
        value = body.get(dataset_id)
        if value is None and len(body) == 1:
            value = next(iter(body.values()))
        if isinstance(value, Mapping):
            value = value.get("cognify_pipeline") or value.get("status") or ""
        return str(value or "")

    def pipeline_runs(
        self, dataset_name: str, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Observational pipeline/operation runs for one dataset."""

        if self._api_port is None:
            return []
        dataset_id = str(dataset_name)
        if not re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            dataset_id,
        ):
            resolved = self.dataset_id_for(dataset_id)
            if not resolved:
                return []
            dataset_id = resolved
        query = urllib.parse.urlencode({"dataset_id": dataset_id, "limit": int(limit)})
        try:
            status, body = self._authed_json(
                "GET", f"/api/v1/activity/pipeline-runs?{query}"
            )
        except Exception:
            return []
        if status != 200 or not isinstance(body, list):
            return []
        return [dict(row) for row in body if isinstance(row, Mapping)]

    def delete_dataset(self, dataset_name: str) -> bool:
        """Cleanup-only dataset deletion by name (UUID resolved here)."""

        if self._api_port is None:
            return False
        dataset_id = self.dataset_id_for(str(dataset_name))
        if not dataset_id:
            return False
        try:
            status, _body = self._authed_json(
                "DELETE", f"/api/v1/datasets/{dataset_id}"
            )
        except Exception:
            return False
        return status == 200

    def model_downloads_observed(self) -> int:
        """Count keyless-fallback model markers in the container log."""

        if self._api_port is None:
            return 0
        try:
            exit_code, stdout, _stderr = self._docker(
                ["docker", "logs", "--tail", "4000", self._api_name]
            )
        except Exception:
            return 0
        if exit_code != 0:
            return 0
        text = stdout or ""
        return sum(text.count(marker) for marker in _DOWNLOAD_MARKERS)

    # -- preflight ------------------------------------------------------------------------

    def _wait_healthy(self) -> None:
        deadline = self._clock() + float(self.config.limits.startup_timeout_s)
        while True:
            if self.health():
                return
            if self._clock() >= deadline:
                self._remove_container(self._api_name)
                self._api_port = None
                raise SessionActionError(
                    "cognee server: container did not become healthy within "
                    f"{self.config.limits.startup_timeout_s}s"
                )
            self._sleep(0.5)

    def _verify_preflight(self) -> None:
        assert self.proxy is not None
        version = self.version()
        api_version = str(version.get("version") or "")
        expected_tag = self.config.image_tag
        if api_version and not api_version.startswith(expected_tag):
            raise SessionActionError(
                f"cognee server: api_version {api_version!r} does not match "
                f"the pinned image tag {expected_tag!r}; refusing live run"
            )
        self.api_version = api_version or expected_tag
        # Default-user login must work before any family starts (the
        # sequential warmup: the user is created by the server at
        # container start from DEFAULT_USER_PASSWORD).
        self._login()
        # Embedding preflight through the metering route: the local
        # upstream must answer 2048-dim vectors. This is a metering-path
        # probe, not a memory call, and it lands after baseline0.
        payload = {
            "model": self.config.embedding_model,
            "input": ["cognee preflight"],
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
            with urllib.request.urlopen(
                request, timeout=self._http_timeout_s
            ) as response:
                reply = json.loads(response.read() or b"{}")
        except Exception as exc:
            raise SessionActionError(
                f"cognee server: embedding preflight failed: {type(exc).__name__}: {exc}"
            ) from exc
        data = reply.get("data") if isinstance(reply, Mapping) else None
        first = data[0] if isinstance(data, list) and data else None
        embedding = first.get("embedding") if isinstance(first, Mapping) else None
        dims = len(embedding) if isinstance(embedding, list) else None
        if dims != int(self.config.embedding_dimensions):
            raise SessionActionError(
                f"cognee server: embedding preflight dims {dims!r} != "
                f"template {self.config.embedding_dimensions}; refusing live run"
            )
        downloads = self.model_downloads_observed()
        if downloads:
            raise SessionActionError(
                f"cognee server: keyless model download markers observed "
                f"({downloads}) at startup; refusing live run"
            )
