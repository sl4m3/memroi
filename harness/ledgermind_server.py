"""Arm-level LedgerMind Local+Core server manager for the ``ledgermind`` arm.

One isolated Local+Core instance serves a whole arm run; each probe gets
its own ``memory_space_id`` (``memroi-<probe_id>``) inside it. The server is
started by ``harness/ledgermind_driver.py`` running under the lab venv
interpreter declared in ``configs/ledgermind.json`` (``local_python``);
secret *values* are inherited through the driver process environment and
land only in the Local home's own ``secrets.json`` (0600). The driver spec
carries env *names* only.

Terminal round status is polled read-only from the Local/Core SQLite
databases (the lab pattern): deliveries in ``rounds.db``, operational
round states and pending tasks/jobs in ``knowledge.db``.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from harness.ledgermind_backend import ROOT, ResolvedLedgerMindConfig
from harness.mem0_oss_backend import MemoryBackendError
from harness.run_retention import KEEP_STORE_DEFAULT
from harness.session_action_baselines import SessionActionError

TERMINAL_ROUND_STATUSES = frozenset(
    {
        "completed",
        "completed_with_rejections",
        "no_values",
        "no_semantic_candidates",
        "knowledge_resolution_completed",
    }
)
FAILED_ROUND_STATUSES = frozenset(
    {"failed", "knowledge_resolution_failed", "execution_semantic_failed"}
)

_BINDINGS_JEV = (
    ("operational", "generation-operational"),
    ("object_resolution", "generation-object-resolution"),
    ("background", "generation-background"),
    ("embedding", "embedding-api"),
    ("resolution_decision", "resolution-decision"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_core_binary(
    explicit: str | Path | None = None,
    *,
    local_python: str | Path | None = None,
) -> tuple[Path, str, str]:
    """Resolve the Core binary; returns (path, source kind, sha256).

    Order: explicit config path -> installed
    ``~/.local/share/ledgermind/bin/ledgermind-core`` -> ``which``.
    An explicit path is pinned: if it is missing or not executable the
    resolver raises immediately instead of silently falling back to a
    different build (which would corrupt the measurement). Only when
    ``explicit`` is None does the installed/PATH fallback run.
    The binary is re-signed by ``copy_signed_core`` at seed time, so only
    the executable itself is needed. ``local_python`` is accepted for
    call-site compatibility and ignored.
    """

    # No silent fallback to a lab-artifact binary: a stale/foreign build
    # would silently corrupt the measurement.
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if not (path.is_file() and os.access(path, os.X_OK)):
            raise SessionActionError(
                f"ledgermind: explicit Core binary is not an executable file: {path} "
                "(fetch the release bundle first: "
                "python3 tools/fetch_ledgermind_release.py)"
            )
        return path, "config", _sha256_file(path)
    candidates: list[tuple[Path, str]] = []
    checked: list[str] = []
    installed = Path.home() / ".local/share/ledgermind/bin/ledgermind-core"
    candidates.append((installed, "installed"))
    checked.append(f"installed:{installed}")
    which = shutil.which("ledgermind-core")
    if which:
        candidates.append((Path(which), "path"))
        checked.append(f"path:{which}")
    for path, kind in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path, kind, _sha256_file(path)
    raise SessionActionError(
        "ledgermind: no executable Core binary found; checked: "
        + ", ".join(checked)
        + " (fetch the release bundle first: "
        "python3 tools/fetch_ledgermind_release.py)"
    )


def driver_spec(
    config: ResolvedLedgerMindConfig,
    *,
    home: Path,
    core_binary: Path,
    space_ids: list[str],
) -> dict[str, Any]:
    """Build the driver spec (env names only; never secret values)."""

    # Single choke point: the spec crossing into the driver subprocess
    # carries absolute paths only (the driver/serve processes run with
    # different cwds than the writer).
    spec: dict[str, Any] = {
        "home": str(Path(home).expanduser().resolve()),
        "core_binary": str(core_binary),
        "memory_space_ids": list(space_ids),
        "generation": {
            "profile": config.generation_profile,
            "model": config.generation_model,
            "endpoint": config.generation_base_url,
            "route": config.generation_route,
            "reasoning_effort": config.generation_reasoning_effort,
            "max_output_tokens": config.generation_max_output_tokens,
            "api_key_env": config.generation_api_key_env,
            "api_key_token_file": config.generation_api_key_token_file,
        },
        "embedding": {
            "endpoint": config.embedding_endpoint,
            "model": config.embedding_model,
            "dimensions": config.embedding_dimensions,
            "batch_size": config.embedding_batch_size,
            "max_concurrency": config.embedding_max_concurrency,
            "max_wait_seconds": config.embedding_max_wait_seconds,
            "timeout_seconds": config.embedding_timeout_seconds,
            "max_retries": config.embedding_max_retries,
            "api_key_env": config.embedding_api_key_env,
            "api_key_token_file": config.embedding_api_key_token_file,
        },
        "reranker": None
        if config.reranker_endpoint is None
        else {
            "endpoint": config.reranker_endpoint,
            "model": config.reranker_model,
            "api_key_env": config.reranker_api_key_env,
            "api_key_token_file": config.reranker_api_key_token_file,
            "timeout_seconds": config.reranker_timeout_seconds,
            "soft_budget": config.reranker_soft_budget,
            "selection_policy": config.reranker_selection_policy,
        },
        "resolution_decision": None
        if config.resolution_decision != "jev"
        else {
            "backend": "jev",
            "api_key_env": config.resolution_api_key_env,
            "api_key_token_file": config.resolution_api_key_token_file,
        },
        "generation_concurrency": config.generation_concurrency,
        "semantic_language": config.semantic_language,
        "startup_timeout_s": config.limits.startup_timeout_s,
    }
    return spec


def _terminate_pid(pid: int, *, sleep_fn: Callable[[float], None]) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    for _ in range(200):
        try:
            reaped_pid, _status = os.waitpid(pid, os.WNOHANG)
            if reaped_pid == pid:
                return
        except (ChildProcessError, OSError):
            pass  # not our child (usual case: Local is a grandchild)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        except OSError:
            return
        sleep_fn(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


class LedgerMindLocalServer:
    """One Local+Core instance for a whole arm (spaces bound per probe).

    Retention invariant (benchmark evidence): ``close()`` retention
    is governed solely by the global ``KEEP_STORE_DEFAULT`` constant
    (``harness/run_retention.py``) — ``"always"`` preserves the full
    run trace (the whole ``root`` tree: home with
    ``rounds.db``/``secrets.json``, core ``knowledge.db``, provider
    telemetry, logs) after every run, on success and on error alike.
    There is no per-instance policy knob and no ``close()`` override;
    the shipped path never removes the home (the removal in
    ``close()`` runs only if the global constant itself were changed
    to a non-retaining policy).
    """

    def __init__(
        self,
        resolved_config: ResolvedLedgerMindConfig,
        *,
        space_ids: list[str],
        workdir: str | Path,
        run_token: str | None = None,
        driver_factory: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
        driver_script: str | Path | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = resolved_config
        self.space_ids: list[str] = list(dict.fromkeys(space_ids))
        # Absolute paths only: the driver writes the seeded home config
        # from the runner's cwd, while the Local subprocess it spawns runs
        # with cwd inside ledgermind_local — a relative home would make
        # `serve` look for config.json in the wrong tree and fall back to
        # a minimal config that fails validation.
        self.workdir = Path(workdir).expanduser().resolve()
        self.run_token = run_token or uuid.uuid4().hex[:8]
        self._driver_factory = driver_factory
        self._driver_script = (
            Path(driver_script).expanduser().resolve() if driver_script else None
        )
        self._sleep = sleep_fn or time.sleep
        self._clock = clock or time.monotonic
        self.root = self.workdir / f"server-{self.run_token}"
        self.home = self.root / "home"
        self.core_data_dir = self.root / "core"
        self.token_file = self.home / "server.token"
        self.base_url: str | None = None
        self.pid: int | None = None
        self.port: int | None = None
        self.core_binary_path: Path | None = None
        self.core_source: str = ""
        self.core_sha256: str = ""
        self._started = False
        self._dirty = False
        # Shared ledgermind-core gateway route proxy + pre-arm baseline0,
        # attached by the runner before start() (one MeteringProxy serves
        # every shard's Core generation; the driver capability probes
        # already spend through it, so baseline0 must predate start()).
        # The backend telescopes snapshot deltas against these.
        self.proxy: Any = None
        self.proxy_baseline0: dict[str, Any] = {}
        self._atexit_registered = False
        self._prev_signal_handlers: dict[int, Any] = {}

    # -- lifecycle -----------------------------------------------------------

    def mark_dirty(self) -> None:
        self._dirty = True

    def start(self) -> None:
        if self._started:
            return
        # Register cleanup before spawning anything: a startup timeout (or
        # an interpreter exit mid-startup) must still reclaim a detached
        # Local via its pidfile (review MEDIUM-3).
        if not self._atexit_registered:
            atexit.register(self._atexit_kill)
            self._atexit_registered = True
        self._install_signal_handlers()
        core_path, source, sha = resolve_core_binary(
            self.config.core_binary, local_python=self.config.local_python
        )
        self.core_binary_path = core_path
        self.core_source = source
        self.core_sha256 = sha
        spec = driver_spec(
            self.config,
            home=self.home,
            core_binary=core_path,
            space_ids=self.space_ids,
        )
        if self._driver_factory is not None:
            ready = self._driver_factory(spec, self.root)
            self._apply_ready(ready)
        else:
            self._apply_ready(self._spawn_driver(spec))
        self._started = True

    def _apply_ready(self, ready: Any) -> None:
        if not isinstance(ready, dict) or ready.get("ready") is not True:
            raise SessionActionError(
                f"ledgermind: driver did not report readiness: {ready!r}"
            )
        pid = ready.get("pid")
        port = ready.get("port")
        base_url = ready.get("base_url")
        if (
            not isinstance(pid, int)
            or not isinstance(port, int)
            or not isinstance(base_url, str)
        ):
            raise SessionActionError(
                f"ledgermind: driver READY line is incomplete: {ready!r}"
            )
        self.pid = pid
        self.port = port
        self.base_url = base_url.rstrip("/")

    def _spawn_driver(self, spec: dict[str, Any]) -> dict[str, Any]:
        local_python = self.config.resolved_local_python_path()
        if not local_python.is_file():
            raise SessionActionError(
                f"ledgermind: local_python not found: {local_python} "
                "(fetch the release bundle first: "
                "python3 tools/fetch_ledgermind_release.py)"
            )
        driver_path = self._driver_script or Path(__file__).resolve().with_name(
            "ledgermind_driver.py"
        )
        if not driver_path.is_file():
            raise SessionActionError(
                f"ledgermind: driver script not found: {driver_path}"
            )
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        process = subprocess.Popen(
            [str(local_python), str(driver_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            env=dict(os.environ),
        )
        timeout_s = float(spec.get("startup_timeout_s") or 600)
        lines: list[str] = []

        def _reader() -> None:
            try:
                for line in process.stdout or []:
                    lines.append(line)
                    if '"ready"' in line:
                        break
            except Exception:
                pass

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()

        def _cleanup_started_local() -> None:
            # The driver may already have started a detached Local (its
            # pid/port are fixed in the home pidfile/portfile before any
            # readiness wait). Killing only the driver would leak it.
            try:
                if process.poll() is None:
                    process.kill()
            except OSError:
                pass
            self._kill_pidfile_local()

        try:
            assert process.stdin is not None
            process.stdin.write(json.dumps(spec, ensure_ascii=False) + "\n")
            process.stdin.flush()
            process.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            _cleanup_started_local()
            raise SessionActionError(
                f"ledgermind: driver process died before START: {type(exc).__name__}"
            ) from exc
        reader.join(timeout=timeout_s)
        if reader.is_alive():
            _cleanup_started_local()
            raise SessionActionError(
                f"ledgermind: driver startup timed out after {timeout_s:.0f}s "
                f"(local_python={local_python})"
            )
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        for line in reversed(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed.get("ready") is True:
                return parsed
        _cleanup_started_local()
        raise SessionActionError(
            f"ledgermind: driver exited without READY (exit={process.poll()}); "
            "see driver stderr above"
        )

    def _pidfile_pid(self) -> int | None:
        try:
            text = (self.home / "server.pid").read_text(encoding="utf-8").strip()
            pid = int(text)
            return pid if pid > 0 else None
        except (OSError, ValueError):
            return None

    def _kill_pidfile_local(self) -> None:
        pid = self._pidfile_pid()
        if pid is not None:
            _terminate_pid(pid, sleep_fn=self._sleep)

    def _install_signal_handlers(self) -> None:
        """Kill the detached Local on SIGTERM/SIGINT (atexit does not run
        on signal death). Main thread only; previous handlers restored in
        close(). The handler itself keeps the home for forensics and
        re-raises the signal with the default disposition.
        """

        if threading.current_thread() is not threading.main_thread():
            return
        for signum in (signal.SIGTERM, signal.SIGINT):
            if signum in self._prev_signal_handlers:
                continue
            try:
                previous = signal.getsignal(signum)
                if previous == self._signal_handler:
                    continue
                signal.signal(signum, self._signal_handler)
            except (ValueError, OSError):
                continue
            self._prev_signal_handlers[signum] = previous

    def _restore_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for signum, previous in list(self._prev_signal_handlers.items()):
            try:
                if signal.getsignal(signum) == self._signal_handler:
                    signal.signal(signum, previous)
            except (ValueError, OSError):
                continue
            del self._prev_signal_handlers[signum]

    def _handle_terminate_signal(self, signum: int) -> None:
        """Terminate the Local process only (home kept for forensics)."""

        if self.pid is not None:
            _terminate_pid(self.pid, sleep_fn=time.sleep)
            self.pid = None
        else:
            self._kill_pidfile_local()
        self._started = False

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        self._handle_terminate_signal(signum)
        try:
            signal.signal(signum, signal.SIG_DFL)
        except (ValueError, OSError):
            pass
        os.kill(os.getpid(), signum)

    def _atexit_kill(self) -> None:
        if self.pid is not None:
            _terminate_pid(self.pid, sleep_fn=time.sleep)
            self.pid = None
        else:
            self._kill_pidfile_local()
        self._started = False

    def close(self) -> None:
        self._restore_signal_handlers()
        if self.pid is not None:
            _terminate_pid(self.pid, sleep_fn=self._sleep)
            self.pid = None
        else:
            self._kill_pidfile_local()
        self._started = False
        keep = KEEP_STORE_DEFAULT == "always" or (
            KEEP_STORE_DEFAULT == "on_error" and self._dirty
        )
        if keep:
            return
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    # -- space binding ---------------------------------------------------------

    def bind_space(self, memory_space_id: str) -> None:
        if memory_space_id in self.space_ids:
            return
        if not self._started:
            self.space_ids.append(memory_space_id)
            return
        rounds_db = self.home / "rounds.db"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        bindings = [
            (slot, profile)
            for slot, profile in _BINDINGS_JEV
            if slot != "resolution_decision" or self.config.resolution_decision == "jev"
        ]
        try:
            connection = sqlite3.connect(rounds_db, timeout=30.0)
            try:
                connection.execute(
                    """
                    INSERT INTO memory_spaces(memory_space_id, source_client, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(memory_space_id) DO NOTHING
                    """,
                    (memory_space_id, "memroi-ledgermind", now, now),
                )
                for slot, profile_id in bindings:
                    connection.execute(
                        """
                        INSERT INTO memory_space_model_profiles (
                            memory_space_id, profile_slot, profile_id, updated_at
                        ) VALUES (?, ?, ?, ?)
                        ON CONFLICT(memory_space_id, profile_slot) DO UPDATE SET
                            profile_id = excluded.profile_id, updated_at = excluded.updated_at
                        """,
                        (memory_space_id, slot, profile_id, now),
                    )
                connection.commit()
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise SessionActionError(
                f"ledgermind: failed to bind memory space {memory_space_id}: {exc}"
            ) from exc
        self.space_ids.append(memory_space_id)

    # -- terminal poll -----------------------------------------------------------

    @property
    def rounds_database(self) -> Path:
        return self.home / "rounds.db"

    @property
    def knowledge_database(self) -> Path:
        return self.core_data_dir / "knowledge.db"

    @staticmethod
    def _connect_ro(path: Path) -> sqlite3.Connection | None:
        if not path.is_file():
            return None
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout = 5000")
        except sqlite3.Error:
            pass
        return connection

    def _poll_state(self, space_id: str) -> dict[str, Any]:
        core_ids: list[str] = []
        delivery_failed = False
        rounds_conn = self._connect_ro(self.rounds_database)
        if rounds_conn is not None:
            try:
                rows = rounds_conn.execute(
                    """
                    SELECT d.core_raw_round_id, d.transport_status
                    FROM raw_round_core_deliveries d
                    JOIN raw_rounds r ON r.raw_round_id = d.raw_round_id
                    WHERE r.memory_space_id = ?
                    """,
                    (space_id,),
                ).fetchall()
                for row in rows:
                    core_id = row[0]
                    if core_id:
                        core_ids.append(str(core_id))
                    if str(row[1] or "") in {"failed", "rejected"}:
                        delivery_failed = True
            except sqlite3.Error:
                pass
            finally:
                rounds_conn.close()
        statuses: dict[str, str] = {}
        pending = 0
        knowledge_conn = self._connect_ro(self.knowledge_database)
        if knowledge_conn is not None:
            try:
                if core_ids:
                    placeholders = ", ".join("?" for _ in core_ids)
                    rows = knowledge_conn.execute(
                        f"SELECT raw_round_id, status FROM operational_round_states "
                        f"WHERE raw_round_id IN ({placeholders})",
                        core_ids,
                    ).fetchall()
                    for row in rows:
                        statuses[str(row[0])] = str(row[1] or "")
                for table in ("model_tasks", "contour_jobs"):
                    try:
                        row = knowledge_conn.execute(
                            f"SELECT COUNT(*) FROM {table} WHERE memory_space_id = ? "
                            "AND status IN ('queued', 'pending', 'leased')",
                            (space_id,),
                        ).fetchone()
                        pending += int(row[0]) if row else 0
                    except sqlite3.Error:
                        pass
            except sqlite3.Error:
                pass
            finally:
                knowledge_conn.close()
        failed_status: str | None = None
        for status in statuses.values():
            if status in FAILED_ROUND_STATUSES:
                failed_status = status
                break
        if failed_status is None and delivery_failed:
            failed_status = "delivery_failed"
        return {
            "core_ids": core_ids,
            "statuses": statuses,
            "pending": pending,
            "failed_status": failed_status,
        }

    def wait_space_terminal(
        self,
        space_id: str,
        submitted: int,
        *,
        terminal_timeout_s: float = 900.0,
        probe_deadline_s: float = 1800.0,
        interval_s: float = 1.0,
        sleep_fn: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        sleep = sleep_fn or self._sleep
        now_fn = clock or self._clock
        if submitted <= 0:
            return {"terminal": 0, "missing": 0, "core_raw_round_ids": []}
        started = now_fn()
        deadline = started + float(probe_deadline_s)
        last_progress = started
        last_terminal = -1
        while True:
            state = self._poll_state(space_id)
            if state["failed_status"]:
                raise MemoryBackendError(
                    f"ledgermind: round reached failed status "
                    f"{state['failed_status']} for space {space_id}"
                )
            statuses: dict[str, str] = state["statuses"]
            terminal = sum(
                1 for status in statuses.values() if status in TERMINAL_ROUND_STATUSES
            )
            if terminal > last_terminal:
                last_terminal = terminal
                last_progress = now_fn()
            if terminal >= submitted and int(state["pending"]) == 0:
                return {
                    "terminal": terminal,
                    "missing": 0,
                    "core_raw_round_ids": list(state["core_ids"]),
                }
            current = now_fn()
            if current >= deadline:
                raise MemoryBackendError(
                    f"ledgermind: probe deadline exceeded waiting for space "
                    f"{space_id}: terminal={terminal}/{submitted} "
                    f"pending={state['pending']}"
                )
            if current - last_progress > float(terminal_timeout_s):
                raise MemoryBackendError(
                    f"ledgermind: no terminal progress for space {space_id} "
                    f"within {terminal_timeout_s:.0f}s: "
                    f"terminal={terminal}/{submitted} pending={state['pending']}"
                )
            sleep(float(interval_s))
