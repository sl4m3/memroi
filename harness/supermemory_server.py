"""Supermemory Local server lifecycle for the ``supermemory`` arm.

One pinned ``supermemory-server`` process (the developer's self-hosted
binary, Supermemory Local 0.0.9+, installed with ``npx supermemory
local`` or ``curl -fsSL https://supermemory.ai/install | bash``) serves
every family of the run on ``127.0.0.1``; isolation is one container
tag per family (``harness/supermemory_backend.py``). Its data
directory, auth secret and encrypted store live under the run's
workdir, so each run starts from an empty memory.

This module makes no memory calls: it starts the binary, reads the API
key the server prints in its "supermemory ready" banner, and exposes
``base_url``/``api_key`` to the backend, whose plugin hooks do all
writes and reads.

The server's own LLM slot is the developer's OpenAI-compatible one
(``OPENAI_BASE_URL`` / ``OPENAI_API_KEY`` / ``OPENAI_MODEL``). It points
at the run's ``MeteringProxy`` (gateway route ``supermemory``), which
forwards to the run's provider model with the run's single
``memory_reasoning_effort`` and meters every call; the real provider
key never leaves this process. Every other provider env the binary
would pick up (Anthropic, Gemini, Groq, Vertex, Workers AI) is left out
of its environment. Embeddings stay on the server's built-in local
model (the developer default); its weights are cached in
``server.model_cache_dir`` and shared across runs.
"""

from __future__ import annotations

import os
import platform
import re
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.metering_proxy import GatewayProxy, MeteringProxy
from harness.session_action_baselines import SessionActionError, reasoning_style
from harness.supermemory_backend import (
    ResolvedSupermemoryConfig,
    resolve_secret,
    sha256_file,
)

ProcessFactory = Callable[..., Any]

_DEFAULT_RATES: dict[str, float] = {
    "input": 0.07,
    "cached_input": 0.002,
    "output": 0.35,
}

# Finite upstream timeout for the memory proxy (same bound as the
# hindsight/reme routes): a hung upstream fails a call instead of
# stalling the dreaming barrier.
SUPERMEMORY_PROXY_REQUEST_TIMEOUT_S = 180.0

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_KEY_LINE_RE = re.compile(r"(?:^|[\s│|])api key\s+([A-Za-z0-9_\-.:]+)")
_READY_MARKER = "supermemory ready"


def current_platform() -> str:
    """The installer's platform label (``linux-x64`` etc.)."""

    system = platform.system().casefold()
    machine = platform.machine().casefold()
    os_label = {"linux": "linux", "darwin": "darwin"}.get(system)
    arch_label = {
        "x86_64": "x64",
        "amd64": "x64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine)
    if os_label is None or arch_label is None:
        raise SessionActionError(
            f"supermemory: Supermemory Local has no build for {system}/{machine}"
        )
    return f"{os_label}-{arch_label}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def parse_ready_banner(lines: Sequence[str]) -> str | None:
    """API key from the server's "supermemory ready" banner, if printed."""

    seen_ready = False
    for raw in lines:
        line = _ANSI_RE.sub("", raw)
        if _READY_MARKER in line:
            seen_ready = True
            continue
        if not seen_ready:
            continue
        match = _KEY_LINE_RE.search(line)
        if match:
            return match.group(1)
    return None


def _subprocess_factory(
    argv: Sequence[str], *, env: Mapping[str, str], cwd: Path
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [str(item) for item in argv],
        env=dict(env),
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        shell=False,
    )


class SupermemoryLocalServer:
    """One local ``supermemory-server`` process for the whole run."""

    def __init__(
        self,
        resolved: ResolvedSupermemoryConfig,
        *,
        workdir: str | Path,
        run_token: str,
        rates: Mapping[str, float] | None = None,
        limiter: Any | None = None,
        gateway: GatewayProxy | None = None,
        memory_reasoning_effort: str | None = None,
        process_factory: ProcessFactory | None = None,
        port_probe: Callable[[int], bool] | None = None,
        platform_label: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = resolved
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = str(run_token)
        self._rates = dict(rates) if rates else dict(_DEFAULT_RATES)
        self._limiter = limiter
        self._gateway = gateway
        self._memory_reasoning_effort = memory_reasoning_effort
        self._process_factory = process_factory or _subprocess_factory
        self._port_probe = port_probe or _port_open
        self._platform_label = platform_label
        self._sleep = sleep_fn
        self._clock = clock
        self.proxy: MeteringProxy | None = None
        # Run-wide telescoping-settle baseline, taken right after the
        # proxy exists and before the server can make any call.
        self.proxy_baseline0: dict[str, Any] = {}
        self.port: int | None = None
        self.api_key: str | None = None
        self.binary_sha256: str | None = None
        self.platform: str | None = None
        self.boot_ms: float | None = None
        self.closed = False
        self._process: Any = None
        self._reader: threading.Thread | None = None
        self._lines: list[str] = []
        self._lines_lock = threading.Lock()
        self._log_handle: Any = None

    # -- paths -------------------------------------------------------------------

    @property
    def base_url(self) -> str:
        if self.port is None:
            return ""
        return f"http://127.0.0.1:{self.port}"

    @property
    def data_dir(self) -> Path:
        return self.workdir / f"supermemory-data-{self.run_token}"

    @property
    def home_dir(self) -> Path:
        return self.workdir / f"supermemory-home-{self.run_token}"

    @property
    def log_path(self) -> Path:
        return self.workdir / f"supermemory-server-{self.run_token}.log"

    @property
    def ledger_path(self) -> Path:
        return self.workdir / f"supermemory-proxy-ledger-{self.run_token}.jsonl"

    # -- pins --------------------------------------------------------------------

    def verify_binary(self) -> Path:
        """Check the binary against the template's version and sha256 pins."""

        binary = self.config.resolved_server_binary()
        if not binary.is_file():
            raise SessionActionError(
                f"supermemory: Supermemory Local server binary is missing: {binary} "
                f"(install {self.config.server_version}: see README, Supermemory setup)"
            )
        label = self._platform_label or current_platform()
        expected = self.config.server_binary_sha256.get(label)
        if expected is None:
            raise SessionActionError(
                f"supermemory: no sha256 pin for platform {label} in "
                "configs/supermemory.json server.binary_sha256"
            )
        actual = sha256_file(binary)
        if actual != expected:
            raise SessionActionError(
                f"supermemory: server binary sha256 mismatch for {label} "
                f"(template {expected}, actual {actual}): {binary}; "
                f"install Supermemory Local {self.config.server_version}"
            )
        version_file = binary.with_name(binary.name + ".version")
        if version_file.is_file():
            installed = version_file.read_text(encoding="utf-8").strip()
            if installed and installed.lstrip("v") != self.config.server_version:
                raise SessionActionError(
                    f"supermemory: installed server version {installed!r} is not "
                    f"the pinned {self.config.server_version}"
                )
        self.binary_sha256 = actual
        self.platform = label
        return binary

    # -- env -----------------------------------------------------------------------

    def _server_env(self, proxy: MeteringProxy) -> dict[str, str]:
        # Built from scratch: no other provider key (Anthropic, Gemini,
        # Groq, Vertex, Workers AI) from the host env reaches the binary.
        env: dict[str, str] = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.home_dir),
            "TMPDIR": str(self.home_dir / "tmp"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PORT": str(self.port),
            "SUPERMEMORY_PORT": str(self.port),
            "SUPERMEMORY_HOST": "127.0.0.1",
            "SUPERMEMORY_DATA_DIR": str(self.data_dir),
            # The developer's OpenAI-compatible slot, pointed at the
            # metering proxy; fast/text models default to OPENAI_MODEL.
            "OPENAI_BASE_URL": proxy.host_base_url,
            "OPENAI_API_KEY": proxy.client_api_key,
            "OPENAI_MODEL": self.config.llm_model,
            # Operational switches the developer documents: no
            # telemetry, no self-update check, no browser, plain output.
            "SUPERMEMORY_DISABLE_TELEMETRY": "1",
            "SUPERMEMORY_NO_UPDATE_CHECK": "1",
            "SUPERMEMORY_NO_OPEN": "1",
            "SUPERMEMORY_NO_COLOR": "1",
            "NO_COLOR": "1",
        }
        for key in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        # Loopback (the metering proxy) never goes through an env proxy;
        # the first-run embedding model download may.
        no_proxy = [p for p in env.get("NO_PROXY", "").split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in no_proxy:
                no_proxy.append(host)
        env["NO_PROXY"] = ",".join(no_proxy)
        return env

    def _prepare_dirs(self) -> None:
        for path in (self.workdir, self.data_dir, self.home_dir, self.home_dir / "tmp"):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        # The server caches its local embedding model under
        # dataDir/models; point that at the shared cache so a fresh
        # per-run data dir does not download the weights again.
        cache = Path(self.config.server_model_cache_dir).expanduser()
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        link = self.data_dir / "models"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(cache, target_is_directory=True)

    # -- lifecycle -------------------------------------------------------------------

    def _read_output(self, stream: Any) -> None:
        for raw in iter(stream.readline, ""):
            line = raw.rstrip("\n")
            with self._lines_lock:
                self._lines.append(line)
                key = self.api_key
            if self._log_handle is not None:
                redacted = line.replace(key, "<api key>") if key else line
                if key is None and "api key" in _ANSI_RE.sub("", line):
                    redacted = _KEY_LINE_RE.sub(" api key <api key>", _ANSI_RE.sub("", line))
                try:
                    self._log_handle.write(redacted + "\n")
                    self._log_handle.flush()
                except (OSError, ValueError):
                    pass

    def start(self) -> None:
        if self._process is not None:
            return
        cfg = self.config
        binary = self.verify_binary()
        llm_key = resolve_secret(
            cfg.llm_api_key_env, cfg.llm_api_key_token_file, "memory LLM key"
        )
        self._prepare_dirs()
        embedded = self._gateway is not None
        self.proxy = MeteringProxy(
            upstream_llm_base_url=cfg.llm_base_url,
            # The server embeds locally; the embedding upstream is unused.
            upstream_embedding_base_url=cfg.llm_base_url,
            llm_api_key=llm_key,
            embedding_api_key=llm_key,
            rates=self._rates,
            ledger_path=self.ledger_path,
            limiter=self._limiter,
            request_timeout_s=SUPERMEMORY_PROXY_REQUEST_TIMEOUT_S,
            embedded=embedded,
            # The Meta upstream accepts only tool_choice="auto"; a
            # forced choice is rewritten and flagged per ledger row
            # (same route option as hindsight).
            normalize_tool_choice=True,
            reasoning_effort=self._memory_reasoning_effort,
            reasoning_style=reasoning_style(cfg.llm_base_url),
            # 429s here come from the benchmark's shared quota, not from
            # what a real user would see: the hop waits and retries.
            retry_rate_limited=True,
        )
        self.proxy_baseline0 = self.proxy.snapshot()
        if embedded:
            assert self._gateway is not None
            self._gateway.register_route("supermemory", self.proxy)
        else:
            self.proxy.start()
        self.port = _free_port()
        env = self._server_env(self.proxy)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        try:
            os.chmod(self.log_path, 0o600)
        except OSError:
            pass
        started = self._clock()
        try:
            self._process = self._process_factory([str(binary)], env=env, cwd=self.home_dir)
        except Exception as exc:
            self.close()
            raise SessionActionError(
                f"supermemory: could not start the server: {type(exc).__name__}: {exc}"
            ) from exc
        stdout = getattr(self._process, "stdout", None)
        if stdout is not None:
            self._reader = threading.Thread(
                target=self._read_output, args=(stdout,), daemon=True
            )
            self._reader.start()
        deadline = started + cfg.limits.startup_timeout_s
        try:
            while True:
                with self._lines_lock:
                    lines = list(self._lines)
                key = parse_ready_banner(lines)
                if key and self._port_probe(int(self.port)):
                    with self._lines_lock:
                        self.api_key = key
                    break
                code = self._process.poll()
                if code is not None:
                    raise SessionActionError(
                        f"supermemory: server exited with code {code} before it was "
                        f"ready (log: {self.log_path})"
                    )
                if self._clock() >= deadline:
                    raise SessionActionError(
                        f"supermemory: server not ready after "
                        f"{cfg.limits.startup_timeout_s}s (banner key "
                        f"{'seen' if key else 'missing'}; log: {self.log_path})"
                    )
                self._sleep(0.25)
        except BaseException:
            self.close()
            raise
        self.boot_ms = round((self._clock() - started) * 1000.0, 3)

    def snapshot(self) -> dict[str, Any]:
        return self.proxy.snapshot() if self.proxy is not None else {}

    def manifest(self) -> dict[str, Any]:
        return {
            "binary_version": self.config.server_version,
            "binary_sha256": self.binary_sha256,
            "platform": self.platform,
            "host": "127.0.0.1",
            "boot_ms": self.boot_ms,
            "llm_model": self.config.llm_model,
            "memory_reasoning_effort": self._memory_reasoning_effort,
            "embeddings": "server built-in local model (developer default)",
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        process = self._process
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except Exception:
                        process.kill()
                        process.wait(timeout=15)
            except Exception:
                pass
        if self._reader is not None:
            self._reader.join(timeout=5)
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None
        if self.proxy is not None and not self.proxy.embedded:
            try:
                self.proxy.stop()
            except Exception:
                pass
        self.api_key = None
