"""Letta memory arm (``letta``): Letta Code's own ``dream`` over the history.

Product and pin. Letta's self-hosted product today is Letta Code (the
old Python Letta server is retired; the ``letta/letta`` image now ships
Letta Code). The arm runs the pinned ``letta/letta:0.34.98`` image, which
contains ``@letta-ai/letta-code@0.34.98`` installed by npm, against the
local backend (``--backend local``): agents, conversations and memory
live in a per-family state directory, nothing goes to Letta Cloud and
telemetry is off (``LETTA_CODE_TELEM=0``, the product's own switch).

What the arm runs. ``letta dream <trajectories-dir>`` is Letta's own way
to turn past agent sessions into memory: it creates a new agent and
has it rewrite its own memory files (MemFS, a git repository) from the
trajectories, using the product's bundled dream prompt. In 0.34.98 the
subcommand always adds ``--memfs``, and the local backend refuses that
flag ("--memfs is not supported by this backend yet", measured) while
it turns MemFS on for every new local agent by itself. So the arm runs
the subcommand's own expansion without that one flag: the bundled dream
prompt (vendored byte-for-byte in ``harness/vendor``, sha256 pinned in
``configs/letta.json``) with ``{{corpus}}`` replaced, the bundled
headless flags ``--new-agent --base-tools none --yolo``, and the two
environment variables the subcommand sets (``LETTA_DREAM_REASONING_EFFORT``
and an empty ``LETTA_WORKFLOW_ALLOWED_MODELS``). No budget flag is
passed: the product default is no budget.

Checkpoints. Every probe checkpoint gets its own immutable corpus
directory with one Codex rollout file of the family's history up to
that checkpoint (shared renderer, real message times), and one dream
run over it. Each dream creates a fresh agent, exactly as the product
does, so a probe never sees memory written from later history.

Probe read path. The probe receives the dreamed agent's core memory as
Letta Code itself compiles it into the agent's system prompt (MemFS v2:
every root Markdown file as ``<label><description>…</description>body
</label>``, then ``<memory>`` with ``MEMORY.md`` and the deferred-memory
directory index), read from the committed git HEAD like the product
does. ``render_core_memory`` is a line-for-line port of the bundled
``collectCommittedMemoryFiles`` / ``renderRootMemoryProjection``; the
query is not used, because Letta's core memory is always in context
rather than retrieved. Deferred memory (child directories) appears only
as its index, as in the product; the benchmark's probe agent has no
tools to open those files.

Accounting. All dream LLM calls go through the server module's model
front (``harness/letta_server.py``), which relays them to the run's
metering route and counts them per family; the arm reconciles the
per-family totals with the route ledger at the end.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.codex_transcript import first_segment_timestamp, render_codex_rollout
from harness.config_env import ConfigEnvError, expand_config_env
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import (
    MemoryContext,
    SessionActionError,
    pack_complete_context,
)

ROOT = Path(__file__).resolve().parents[1]

# ``DREAM_HEADLESS_FLAGS`` of the pinned 0.34.98 bundle are
# ``--new-agent --memfs --base-tools none --yolo``; ``--memfs`` is the
# one flag the local backend rejects (it enables MemFS itself).
LETTA_DREAM_HEADLESS_FLAGS: tuple[str, ...] = (
    "--new-agent",
    "--base-tools",
    "none",
    "--yolo",
)
LETTA_DREAM_DROPPED_FLAGS: tuple[str, ...] = ("--memfs",)
LETTA_CORPUS_MOUNT = "/corpus"
LETTA_STATE_MOUNT = "/root/.letta"
LETTA_PROBE_READ_PATH = "core_memory_projection"
LETTA_DREAM_DEVIATION = (
    "letta dream on the local backend: the subcommand's own expansion "
    "(bundled prompt, --new-agent --base-tools none --yolo, "
    "LETTA_DREAM_REASONING_EFFORT, empty LETTA_WORKFLOW_ALLOWED_MODELS) "
    "without --memfs, which 0.34.98 refuses on the local backend while "
    "the local backend enables MemFS for every new agent itself"
)

_TOP_KEYS = frozenset({"schema_version", "image", "letta_code", "llm", "limits"})
_IMAGE_KEYS = frozenset({"name", "tag", "digest"})
_CODE_KEYS = frozenset(
    {
        "package",
        "version",
        "tarball_sha256",
        "dream_prompt_file",
        "dream_prompt_sha256",
    }
)
_LLM_KEYS = frozenset({"model", "base_url", "api_key_env", "api_key_token_file"})
_LIMITS_KEYS = frozenset(
    {
        "dream_timeout_s",
        "calls_per_dream_reserve",
        "max_rounds_per_probe",
        "startup_timeout_s",
    }
)
_PLACEHOLDER_RE = re.compile(r"<[^>]+>")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _fail(message: str) -> SessionActionError:
    return SessionActionError(f"letta config: {message}")


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise _fail(f"unknown keys in {label}: {unknown}")


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise _fail(f"{key} must be an object")
    return value


def _required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{label} must be a non-empty string")
    if _PLACEHOLDER_RE.search(value):
        raise _fail(f"{label} still holds a placeholder: {value!r}")
    return value.strip()


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _required_string(value, label)


def _sha256_value(value: Any, label: str) -> str:
    text = _required_string(value, label)
    if not _SHA256_RE.match(text):
        raise _fail(f"{label} must be 64 lowercase hex characters")
    return text


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _fail(f"{label} must be a positive integer")
    return int(value)


def _positive_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(f"{label} must be a positive number")
    return float(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_secret(env_name: str | None, token_file: str | None, label: str) -> str:
    """Resolve a credential by reference (env wins, else token file).

    Values stay in memory only; callers must never log or persist them.
    """

    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    if token_file:
        path = Path(token_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise _fail(f"{label} token file is not readable: {path}") from exc
        if value:
            return value
        raise _fail(f"{label} token file is empty: {path}")
    raise _fail(
        f"{label} credential is not available (expected env {env_name or '<unset>'})"
    )


def letta_family_slug(run_token: str, scenario_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(scenario_id))
    return f"memroi-lt-{run_token}-{safe}"


@dataclass(frozen=True)
class LettaLimits:
    dream_timeout_s: float
    calls_per_dream_reserve: int
    max_rounds_per_probe: int
    startup_timeout_s: float


@dataclass(frozen=True)
class ResolvedLettaConfig:
    image_name: str
    image_tag: str
    image_digest: str
    package: str
    version: str
    tarball_sha256: str
    dream_prompt_file: str
    dream_prompt_sha256: str
    llm_model: str
    llm_base_url: str
    llm_api_key_env: str | None
    llm_api_key_token_file: str | None
    limits: LettaLimits

    @property
    def image_ref(self) -> str:
        return f"{self.image_name}@{self.image_digest}"

    @property
    def model_handle(self) -> str:
        """Letta Code model handle for the connected OpenAI-compatible provider."""

        return f"openai-compatible/{self.llm_model}"

    def redacted_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "image": {
                "name": self.image_name,
                "tag": self.image_tag,
                "digest": self.image_digest,
            },
            "letta_code": {
                "package": self.package,
                "version": self.version,
                "tarball_sha256": self.tarball_sha256,
                "dream_prompt_file": self.dream_prompt_file,
                "dream_prompt_sha256": self.dream_prompt_sha256,
            },
            "llm": {
                "model": self.llm_model,
                "base_url": self.llm_base_url,
                "api_key_env": self.llm_api_key_env,
                "api_key_token_file": self.llm_api_key_token_file,
            },
            "limits": {
                "dream_timeout_s": self.limits.dream_timeout_s,
                "calls_per_dream_reserve": self.limits.calls_per_dream_reserve,
                "max_rounds_per_probe": self.limits.max_rounds_per_probe,
                "startup_timeout_s": self.limits.startup_timeout_s,
            },
        }


def validate_letta_config(
    raw: Mapping[str, Any],
    *,
    run_base_url: str | None = None,
    run_model: str | None = None,
    root: Path = ROOT,
) -> ResolvedLettaConfig:
    """Validate the letta template strictly; inherit the run model/url."""

    if not isinstance(raw, Mapping):
        raise _fail("expected a JSON object")
    try:
        raw = expand_config_env(raw)
    except ConfigEnvError as exc:
        raise _fail(str(exc)) from exc
    _check_keys(raw, _TOP_KEYS, "top level")
    if raw.get("schema_version") != 1:
        raise _fail("schema_version must be 1")

    image = _section(raw, "image")
    _check_keys(image, _IMAGE_KEYS, "image")
    image_name = _required_string(image.get("name"), "image.name")
    image_tag = _required_string(image.get("tag"), "image.tag")
    digest = _required_string(image.get("digest"), "image.digest")
    if not digest.startswith("sha256:") or not _SHA256_RE.match(digest[7:]):
        raise _fail("image.digest must be sha256:<64 hex>")

    code = _section(raw, "letta_code")
    _check_keys(code, _CODE_KEYS, "letta_code")
    package = _required_string(code.get("package"), "letta_code.package")
    version = _required_string(code.get("version"), "letta_code.version")
    if version != image_tag:
        raise _fail(
            "letta_code.version must equal image.tag (the image installs "
            "that exact npm version)"
        )
    tarball_sha = _sha256_value(code.get("tarball_sha256"), "letta_code.tarball_sha256")
    prompt_rel = _required_string(
        code.get("dream_prompt_file"), "letta_code.dream_prompt_file"
    )
    prompt_path = (root / prompt_rel).resolve()
    if not prompt_path.is_relative_to(root.resolve()):
        raise _fail("letta_code.dream_prompt_file escapes the repository")
    prompt_sha = _sha256_value(
        code.get("dream_prompt_sha256"), "letta_code.dream_prompt_sha256"
    )

    llm = _section(raw, "llm")
    _check_keys(llm, _LLM_KEYS, "llm")
    model = llm.get("model")
    if model is None:
        if not run_model:
            raise _fail("llm.model is null and no run model to inherit")
        model = run_model
    model = _required_string(model, "llm.model")
    base_url = llm.get("base_url")
    if base_url is None:
        if not run_base_url:
            raise _fail("llm.base_url is null and no run base_url to inherit")
        base_url = run_base_url
    base_url = _required_string(base_url, "llm.base_url")
    key_env = _optional_string(llm.get("api_key_env"), "llm.api_key_env")
    key_file = _optional_string(llm.get("api_key_token_file"), "llm.api_key_token_file")
    if not key_env and not key_file:
        raise _fail(
            "llm credential reference is required (api_key_env or api_key_token_file)"
        )

    limits_raw = _section(raw, "limits")
    _check_keys(limits_raw, _LIMITS_KEYS, "limits")
    limits = LettaLimits(
        dream_timeout_s=_positive_float(
            limits_raw.get("dream_timeout_s"), "limits.dream_timeout_s"
        ),
        calls_per_dream_reserve=_positive_int(
            limits_raw.get("calls_per_dream_reserve"), "limits.calls_per_dream_reserve"
        ),
        max_rounds_per_probe=_positive_int(
            limits_raw.get("max_rounds_per_probe"), "limits.max_rounds_per_probe"
        ),
        startup_timeout_s=_positive_float(
            limits_raw.get("startup_timeout_s"), "limits.startup_timeout_s"
        ),
    )
    return ResolvedLettaConfig(
        image_name=image_name,
        image_tag=image_tag,
        image_digest=digest,
        package=package,
        version=version,
        tarball_sha256=tarball_sha,
        dream_prompt_file=str(prompt_path),
        dream_prompt_sha256=prompt_sha,
        llm_model=model,
        llm_base_url=base_url,
        llm_api_key_env=key_env,
        llm_api_key_token_file=key_file,
        limits=limits,
    )


def load_dream_prompt(cfg: ResolvedLettaConfig) -> str:
    """The pinned bundled dream prompt, verified against its sha256."""

    path = Path(cfg.dream_prompt_file)
    try:
        actual = sha256_file(path)
    except OSError as exc:
        raise _fail(f"dream prompt file is not readable: {path}") from exc
    if actual != cfg.dream_prompt_sha256:
        raise _fail(
            f"dream prompt sha256 mismatch for {path.name}: "
            f"{actual} != pinned {cfg.dream_prompt_sha256}"
        )
    return path.read_text(encoding="utf-8")


def build_dream_argv(
    prompt: str, *, model_handle: str, corpus_dir: str = LETTA_CORPUS_MOUNT
) -> list[str]:
    """``letta`` argv equal to the bundled dream expansion minus ``--memfs``."""

    return [
        "letta",
        "-p",
        prompt.replace("{{corpus}}", corpus_dir),
        *LETTA_DREAM_HEADLESS_FLAGS,
        "--backend",
        "local",
        "--model",
        model_handle,
        "--output-format",
        "json",
    ]


# ---------------------------------------------------------------------------
# Core memory projection (port of the bundled 0.34.98 local compiler)
# ---------------------------------------------------------------------------

GitRunner = Callable[[Path, Sequence[str]], str]


def _git_output(memory_dir: Path, args: Sequence[str]) -> str:
    # safe.directory: the container writes the repo as root; the host
    # reader may be another user, and git refuses such repos otherwise.
    completed = subprocess.run(
        ["git", "-c", "safe.directory=*", "--git-dir=.git", *args],
        cwd=str(memory_dir),
        capture_output=True,
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode, list(args), completed.stdout, completed.stderr
        )
    return completed.stdout.decode("utf-8", errors="replace")


def _parse_block_scalar(lines: list[str], style: str, chomping: str) -> str:
    indents = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    content_indent = min(indents) if indents else None
    deindented = [
        line[content_indent:] if line.strip() and content_indent is not None else ""
        for line in lines
    ]
    if style == "|":
        value = "\n".join(deindented)
    else:
        pending = 0
        value = ""
        for line in deindented:
            if not line:
                pending += 1
                continue
            if value:
                value += "\n" * pending if pending > 0 else " "
            elif pending > 0:
                value += "\n" * pending
            value += line
            pending = 0
        value += "\n" * pending
    if chomping == "+":
        return value + "\n"
    stripped = re.sub(r"\n+$", "", value)
    return stripped if chomping == "-" else stripped + "\n"


_FRONTMATTER_RE = re.compile(r"^---\n([\s\S]*?)\n---(?:\n([\s\S]*))?$")


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Port of the bundled ``parseFrontmatter`` (body is trimmed)."""

    normalized = content.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONTMATTER_RE.match(normalized)
    if not match or match.group(1) is None:
        return {}, normalized
    lines = match.group(1).split("\n")
    body = match.group(2) or ""
    frontmatter: dict[str, Any] = {}
    current_key: str | None = None
    current_array: list[str] = []

    def save_pending() -> None:
        nonlocal current_key, current_array
        if not current_key:
            return
        frontmatter[current_key] = current_array if current_array else ""
        current_key = None
        current_array = []

    index = 0
    while index < len(lines):
        line = lines[index]
        trimmed = line.strip()
        indentation = len(line) - len(line.lstrip())
        if indentation > 0:
            if indentation <= 2 and trimmed.startswith("-") and current_key:
                current_array.append(trimmed[1:].strip())
            index += 1
            continue
        save_pending()
        colon = line.find(":")
        if colon > 0:
            key = line[:colon].strip()
            value = line[colon + 1 :].strip()
            block = re.match(r"^([|>])([+-]?)$", value)
            if block:
                block_lines: list[str] = []
                cursor = index + 1
                while cursor < len(lines):
                    candidate = lines[cursor]
                    if candidate.strip() and candidate == candidate.lstrip():
                        break
                    block_lines.append(candidate)
                    cursor += 1
                frontmatter[key] = _parse_block_scalar(
                    block_lines, block.group(1), block.group(2) or ""
                )
                index = cursor
                continue
            if value:
                frontmatter[key] = value
            else:
                current_key = key
                current_array = []
        index += 1
    save_pending()
    return frontmatter, body.strip()


def _is_core_memory_path(path: str, fmt: str) -> bool:
    normalized = path.replace("\\", "/")
    if not normalized.endswith(".md"):
        return False
    if fmt == "memfs-v2":
        return "/" not in normalized
    return normalized.startswith("system/")


def _is_projected_memory_path(path: str, all_paths: set[str], fmt: str) -> bool:
    normalized = path.replace("\\", "/")
    if fmt == "memfs-v1":
        return True
    if normalized == "skills" or normalized.startswith("skills/"):
        return False
    if "/" not in normalized:
        return True
    current = ""
    for directory in normalized.split("/")[:-1]:
        current = f"{current}/{directory}" if current else directory
        if f"{current}/MEMORY.md" not in all_paths:
            return False
    return True


def _label(path: str) -> str:
    return re.sub(r"\.md$", "", path.replace("\\", "/"))


def _locale_key(text: str) -> tuple[str, str]:
    # JS ``localeCompare`` (ICU root collation) orders case-insensitively
    # first; casefold + raw text is the closest stable Python order for
    # the ASCII labels MemFS uses.
    return (text.casefold(), text)


def _escape_xml_attribute(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


@dataclass(frozen=True)
class CoreMemory:
    blocks: list[str]
    revision: str | None
    fmt: str
    file_count: int

    @property
    def text(self) -> str:
        return "\n\n".join(self.blocks)


def _render_system_tree(files: list[dict[str, str]]) -> str:
    tree: dict[str, Any] = {}
    for item in files:
        label = re.sub(r"^system/", "", item["label"])
        parts = [part for part in label.split("/") if part]
        if not parts:
            continue
        node = tree
        for part in parts:
            existing = node.get(part)
            if not isinstance(existing, dict):
                node[part] = {}
            node = node[part]
        node["__value__"] = item["value"]
        node["__description__"] = item["description"]
    lines: list[str] = []

    def render(node: dict[str, Any], indent: int, path_parts: list[str]) -> None:
        pad = "  " * indent
        keys = sorted(
            (key for key in node if key not in ("__value__", "__description__")),
            key=_locale_key,
        )
        for key in keys:
            child = node[key]
            child_parts = [*path_parts, key]
            lines.append(f"{pad}<{key}>")
            if "__value__" in child:
                lines.append(
                    f"{pad}  <projection>$MEMORY_DIR/system/"
                    f"{'/'.join(child_parts)}.md</projection>"
                )
                description = str(child.get("__description__") or "").strip()
                if description:
                    lines.append(f"{pad}  <description>{description}</description>")
                value = str(child.get("__value__") or "").rstrip()
                if value:
                    lines.append(f"{pad}  {value}")
            render(child, indent + 1, child_parts)
            lines.append(f"{pad}</{key}>")

    render(tree, 0, [])
    return "\n".join(lines)


def _render_external_projection(files: list[dict[str, str]]) -> str:
    root: dict[str, Any] = {}
    for item in files:
        parts = [part for part in item["relative_path"].split("/") if part]
        if not parts:
            continue
        node = root
        for part in parts[:-1]:
            existing = node.get(part)
            if not isinstance(existing, dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = None
    lines = ["<external_projection>", "$MEMORY_DIR/"]

    def render(node: dict[str, Any], prefix: str) -> None:
        entries = sorted(
            node.items(),
            key=lambda pair: (0 if isinstance(pair[1], dict) else 1, *_locale_key(pair[0])),
        )
        for index, (name, child) in enumerate(entries):
            last = index == len(entries) - 1
            connector = "└── " if last else "├── "
            is_dir = isinstance(child, dict)
            lines.append(f"{prefix}{connector}{name}{'/' if is_dir else ''}")
            if is_dir:
                render(child, prefix + ("    " if last else "│   "))

    render(root, "")
    lines.append("</external_projection>")
    return "\n".join(lines)


def render_core_memory(memory_dir: Path, *, git: GitRunner = _git_output) -> CoreMemory:
    """Core memory exactly as the local backend compiles it (committed HEAD)."""

    memory_dir = Path(memory_dir)
    if not (memory_dir / ".git").exists():
        return CoreMemory(blocks=[], revision=None, fmt="memfs-v1", file_count=0)
    try:
        revision = git(memory_dir, ["rev-parse", "--verify", "--quiet", "HEAD"]).strip()
    except subprocess.CalledProcessError:
        revision = ""
    if not revision:
        return CoreMemory(blocks=[], revision=None, fmt="memfs-v1", file_count=0)
    tree = git(memory_dir, ["ls-tree", "-rz", "--name-only", revision])
    paths = [path for path in tree.split("\x00") if path.endswith(".md")]
    fmt = "memfs-v2" if "MEMORY.md" in paths else "memfs-v1"
    all_paths = set(paths)
    files: list[dict[str, str]] = []
    for rel in paths:
        should_read = (
            fmt == "memfs-v1"
            or _is_core_memory_path(rel, fmt)
            or (
                re.match(r"^[^/]+/MEMORY\.md$", rel) is not None
                and _is_projected_memory_path(rel, all_paths, fmt)
            )
        )
        if not should_read:
            files.append(
                {"relative_path": rel, "label": _label(rel), "value": "", "description": ""}
            )
            continue
        raw = git(memory_dir, ["show", f"{revision}:{rel}"])
        frontmatter, body = parse_frontmatter(raw)
        description = frontmatter.get("description")
        files.append(
            {
                "relative_path": rel,
                "label": _label(rel),
                "value": body,
                "description": description.strip() if isinstance(description, str) else "",
            }
        )
    files.sort(key=lambda item: _locale_key(item["label"]))
    if not files:
        return CoreMemory(blocks=[], revision=revision, fmt=fmt, file_count=0)
    if fmt == "memfs-v2":
        blocks = _render_root_projection(files)
        return CoreMemory(blocks=blocks, revision=revision, fmt=fmt, file_count=len(files))
    lines = ["Reminder: <projection> contains the local path of the memory file projection."]
    persona = next((item for item in files if item["label"] == "system/persona"), None)
    if persona is not None:
        lines.extend(
            [
                "",
                "<self>",
                "<projection>$MEMORY_DIR/system/persona.md</projection>",
                persona["value"].rstrip(),
                "</self>",
            ]
        )
    system_files = [
        item
        for item in files
        if item["label"].startswith("system/") and item["label"] != "system/persona"
    ]
    external = [
        item
        for item in files
        if not item["label"].startswith("system/")
        and not item["label"].startswith("skills/")
    ]
    if system_files or external:
        lines.extend(["", "<memory>"])
        system_tree = _render_system_tree(system_files)
        if system_tree:
            lines.append(system_tree)
        if external:
            lines.append(_render_external_projection(external))
        lines.append("</memory>")
    return CoreMemory(
        blocks=["\n".join(lines)], revision=revision, fmt=fmt, file_count=len(files)
    )


def _render_root_projection(files: list[dict[str, str]]) -> list[str]:
    all_paths = {item["relative_path"] for item in files}
    root_files = sorted(
        (
            item
            for item in files
            if _is_core_memory_path(item["relative_path"], "memfs-v2")
            and item["relative_path"] != "MEMORY.md"
        ),
        key=lambda item: _locale_key(item["label"]),
    )
    root_index = next((item for item in files if item["relative_path"] == "MEMORY.md"), None)
    child_indexes = sorted(
        (
            item
            for item in files
            if re.match(r"^[^/]+/MEMORY\.md$", item["relative_path"])
            and not item["relative_path"].startswith("skills/")
            and _is_projected_memory_path(item["relative_path"], all_paths, "memfs-v2")
        ),
        key=lambda item: _locale_key(item["relative_path"]),
    )
    blocks: list[str] = []
    for item in root_files:
        lines = [f"<{item['label']}>"]
        description = item["description"].strip()
        if description:
            lines.append(f"<description>{description}</description>")
        value = item["value"].rstrip()
        if value:
            lines.append(value)
        lines.append(f"</{item['label']}>")
        blocks.append("\n".join(lines))
    if root_index is not None:
        lines = ["<memory>"]
        value = root_index["value"].rstrip()
        if value:
            lines.append(value)
        if child_indexes:
            lines.append("<deferred-memory>")
        for item in child_indexes:
            directory = _escape_xml_attribute(item["relative_path"][: -len("/MEMORY.md")])
            lines.append(f'<directory path="{directory}/" index="{directory}/MEMORY.md" />')
        if child_indexes:
            lines.append("</deferred-memory>")
        lines.append("</memory>")
        blocks.append("\n".join(lines))
    return blocks


def parse_dream_result(stdout: str) -> dict[str, Any]:
    """The headless ``--output-format json`` result object."""

    text = (stdout or "").strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON result on stdout")
    result = json.loads(text[start:])
    if not isinstance(result, dict) or result.get("type") != "result":
        raise ValueError("stdout JSON is not a headless result")
    return result


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

_STATS_INT_KEYS = (
    "captures",
    "capture_missing",
    "segments_incomplete",
    "dropped_tool_messages",
    "dropped_intermediate_assistant",
    "dropped_system_messages",
    "dream_runs",
    "dream_failures",
    "recall_calls",
    "search_calls",
    "extraction_calls",
    "extraction_prompt_tokens",
    "extraction_completion_tokens",
    "extraction_cached_tokens",
    "embedding_calls",
    "embedding_tokens",
)


@dataclass
class _Stats:
    captures: int = 0
    capture_missing: int = 0
    segments_incomplete: int = 0
    dropped_tool_messages: int = 0
    dropped_intermediate_assistant: int = 0
    dropped_system_messages: int = 0
    dream_runs: int = 0
    dream_failures: int = 0
    recall_calls: int = 0
    extraction_calls: int = 0
    extraction_prompt_tokens: int = 0
    extraction_completion_tokens: int = 0
    extraction_cached_tokens: int = 0
    extraction_cost_usd: float = 0.0
    cap_exceeded: bool = False
    dream_errors: list[str] = field(default_factory=list)


class LettaBackend:
    """One scenario family: render history, dream per checkpoint, read core memory."""

    name = "letta"

    def __init__(
        self,
        resolved_config: ResolvedLettaConfig,
        *,
        scenario_id: str,
        workdir: str | Path,
        budget_tokens: int | None,
        server: Any,
        run_token: str,
        top_k: int | None = None,
        guard: Any | None = None,
        reasoning_effort: str | None = None,
        git: GitRunner = _git_output,
        prompt_text: str | None = None,
    ) -> None:
        self.config = resolved_config
        self.scenario_id = str(scenario_id)
        self.workdir = Path(workdir)
        self.budget_tokens = None if budget_tokens is None else int(budget_tokens)
        self.top_k = top_k
        self.server = server
        self.run_token = str(run_token)
        self.guard = guard
        self.reasoning_effort = reasoning_effort
        self._git = git
        self._prompt_text = prompt_text
        self.slug = letta_family_slug(self.run_token, self.scenario_id)
        self.session_id = re.sub(r"[^A-Za-z0-9._-]", "_", f"memroi-{self.scenario_id}")
        self._records: list[dict[str, Any]] = []
        self._round_index = 0
        self._ts_base: float | None = None
        self._ts_tick = 0.0
        self._history_floor: float | None = None
        self._checkpoint = 0
        self._agent_id: str | None = None
        self._last_dream: dict[str, Any] = {}
        self._stats = _Stats()
        self._prepared = False
        self._closed = False
        self._lock = threading.Lock()
        self._error: BaseException | None = None

    # -- paths ---------------------------------------------------------------

    @property
    def family_dir(self) -> Path:
        return self.workdir / "families" / self.slug

    @property
    def state_dir(self) -> Path:
        return self.family_dir / "letta-home"

    def corpus_dir(self, checkpoint: int) -> Path:
        return self.family_dir / f"corpus-{checkpoint:03d}"

    def memory_dir(self, agent_id: str) -> Path:
        return self.state_dir / "lc-local-backend" / "memfs" / agent_id / "memory"

    # -- lifecycle -----------------------------------------------------------

    def prepare(self) -> None:
        if self._prepared:
            return
        if self._prompt_text is None:
            self._prompt_text = load_dream_prompt(self.config)
        self.family_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            self.server.connect_family(
                self.slug, state_dir=self.state_dir, guard=self.guard
            )
        except SessionActionError as exc:
            self._error = exc
            raise MemoryBackendError(f"letta: provider connect failed: {exc}") from exc
        self._prepared = True

    def ingest(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self.ingest_rounds([{"messages": list(messages)}])

    def ingest_rounds(self, segments: Sequence[Any]) -> dict[str, Any]:
        """Append the checkpoint's rounds, then dream over the history so far.

        The family's history is one Codex session: every round is rendered
        with the shared renderer as its own turn (real message times, clock
        never going backwards), and the rollout file holds one
        ``session_meta`` row followed by all turns up to this checkpoint.
        """

        self.prepare()
        if len(segments) > self.config.limits.max_rounds_per_probe:
            self._stats.cap_exceeded = True
            raise MemoryBackendError(
                f"letta: {len(segments)} rounds exceed max_rounds_per_probe="
                f"{self.config.limits.max_rounds_per_probe}"
            )
        if self._ts_base is None:
            start = first_segment_timestamp(list(segments))
            self._ts_base = start if start is not None else time.time()
        for record in segments:
            messages = record.get("messages") if isinstance(record, Mapping) else record
            if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
                self._stats.capture_missing += 1
                continue
            self._round_index += 1
            rollout = render_codex_rollout(
                [dict(m) for m in messages if isinstance(m, Mapping)],
                turn_id=f"{self.scenario_id}-r{self._round_index}",
                session_id=self.session_id,
                base_ts=self._ts_base + self._ts_tick,
                floor_ts=self._history_floor,
            )
            body = [row for row in rollout.records if row.get("type") != "session_meta"]
            if not self._records:
                meta = [row for row in rollout.records if row.get("type") == "session_meta"]
                self._records.extend(meta[:1])
            self._records.extend(body)
            self._ts_tick += float(len(rollout.records))
            if rollout.real_time:
                self._history_floor = rollout.last_ts
            if rollout.complete:
                self._stats.captures += 1
            else:
                self._stats.segments_incomplete += 1
            self._stats.dropped_tool_messages += int(rollout.dropped_tool_messages)
            self._stats.dropped_intermediate_assistant += int(
                rollout.dropped_intermediate_assistant
            )
            self._stats.dropped_system_messages += int(rollout.dropped_system_messages)
        self._checkpoint += 1
        corpus = self.corpus_dir(self._checkpoint)
        corpus.mkdir(mode=0o700, parents=True, exist_ok=False)
        (corpus / f"rollout-{self.session_id}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self._records),
            encoding="utf-8",
        )
        return self._dream(corpus)

    def _dream(self, corpus: Path) -> dict[str, Any]:
        assert self._prompt_text is not None
        argv = build_dream_argv(self._prompt_text, model_handle=self.config.model_handle)
        before = self.server.family_usage(self.slug)
        self._stats.dream_runs += 1
        try:
            outcome = self.server.run_letta(
                self.slug,
                argv,
                state_dir=self.state_dir,
                corpus_dir=corpus,
                env=self._dream_env(),
                timeout_s=self.config.limits.dream_timeout_s,
                name_suffix=f"d{self._checkpoint:03d}",
            )
        finally:
            self._book_usage(before)
        exit_code = int(outcome.get("exit_code", 1))
        stdout = str(outcome.get("stdout") or "")
        stderr = str(outcome.get("stderr") or "")
        if self.server.family_cap_hit(self.slug):
            self._stats.cap_exceeded = True
        try:
            result = parse_dream_result(stdout) if exit_code == 0 else None
        except (ValueError, json.JSONDecodeError):
            result = None
        if exit_code != 0 or not result or result.get("is_error"):
            self._stats.dream_failures += 1
            text = (
                f"letta: dream failed at checkpoint {self._checkpoint} "
                f"(exit={exit_code}): {(stderr or stdout).strip()[-400:]}"
            )
            self._stats.dream_errors.append(text)
            self._error = MemoryBackendError(text)
            raise self._error
        agent_id = str(result.get("agent_id") or "")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", agent_id):
            self._stats.dream_failures += 1
            text = f"letta: dream result has no usable agent_id: {agent_id!r}"
            self._stats.dream_errors.append(text)
            self._error = MemoryBackendError(text)
            raise self._error
        self._agent_id = agent_id
        self._last_dream = {
            "checkpoint": self._checkpoint,
            "agent_id": agent_id,
            "num_turns": result.get("num_turns"),
            "duration_ms": result.get("duration_ms"),
            "usage": result.get("usage"),
        }
        return dict(self._last_dream)

    def _dream_env(self) -> dict[str, str]:
        # The two variables ``letta dream`` itself sets (0.34.98 bundle).
        env = {"LETTA_WORKFLOW_ALLOWED_MODELS": ""}
        if self.reasoning_effort:
            env["LETTA_DREAM_REASONING_EFFORT"] = str(self.reasoning_effort)
        return env

    def _book_usage(self, before: Mapping[str, Any]) -> None:
        after = self.server.family_usage(self.slug)
        s = self._stats
        s.extraction_calls += int(after.get("llm_calls", 0)) - int(before.get("llm_calls", 0))
        s.extraction_prompt_tokens += int(after.get("llm_prompt_tokens", 0)) - int(
            before.get("llm_prompt_tokens", 0)
        )
        s.extraction_completion_tokens += int(after.get("llm_completion_tokens", 0)) - int(
            before.get("llm_completion_tokens", 0)
        )
        s.extraction_cached_tokens += int(after.get("llm_cached_tokens", 0)) - int(
            before.get("llm_cached_tokens", 0)
        )
        s.extraction_cost_usd += float(after.get("llm_cost_usd", 0.0)) - float(
            before.get("llm_cost_usd", 0.0)
        )

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        """The last dreamed agent's core memory, injected whole (no benchmark cap)."""

        self._stats.recall_calls += 1
        if self._agent_id is None:
            raise MemoryBackendError(
                f"letta: probe {probe_id or '?'} has no dreamed agent (ingest first)"
            )
        memory_dir = self.memory_dir(self._agent_id)
        try:
            core = render_core_memory(memory_dir, git=self._git)
        except (OSError, subprocess.SubprocessError) as exc:
            raise MemoryBackendError(
                f"letta: reading core memory of {self._agent_id} failed: {exc}"
            ) from exc
        if core.revision is None:
            # Fail closed: no committed MemFS HEAD means the dreamed
            # agent's repository is missing/unreadable, not legitimately
            # empty memory (a live revision with zero files stays legal
            # above). Silently returning text='' would score the probe
            # as a no-memory arm with no error anywhere.
            raise MemoryBackendError(
                f"letta: agent {self._agent_id} has no committed MemFS "
                f"revision at {memory_dir} (missing .git/HEAD); "
                f"refusing to recall empty core memory for probe {probe_id or '?'}"
            )
        packed, tokens, _truncated, omitted, selected = pack_complete_context(
            core.blocks, self.budget_tokens
        )
        diagnostics: dict[str, Any] = {
            "backend": self.name,
            "deviation": LETTA_DREAM_DEVIATION,
            "probe_read_path": LETTA_PROBE_READ_PATH,
            "agent_id": self._agent_id,
            "checkpoint": self._checkpoint,
            "memfs_revision": core.revision,
            "memfs_format": core.fmt,
            "memory_files": core.file_count,
            "returned_count": len(core.blocks),
            "selected_indices": selected,
            "omitted_count": int(omitted),
            "query_used": False,
            "dream": dict(self._last_dream),
        }
        return MemoryContext(
            text=packed,
            chunks=[core.blocks[index] for index in selected],
            tokens=tokens,
            item_count=len(selected),
            omitted_count=int(omitted),
            diagnostics=diagnostics,
        )

    def stats(self) -> dict[str, Any]:
        s = self._stats
        return {
            "scenario_id": self.scenario_id,
            "captures": s.captures,
            "rounds_submitted": s.captures,
            "capture_missing": s.capture_missing,
            "segments_incomplete": s.segments_incomplete,
            "dropped_tool_messages": s.dropped_tool_messages,
            "dropped_intermediate_assistant": s.dropped_intermediate_assistant,
            "dropped_system_messages": s.dropped_system_messages,
            "dream_runs": s.dream_runs,
            "dream_failures": s.dream_failures,
            "recall_calls": s.recall_calls,
            "search_calls": s.recall_calls,
            "extraction_calls": s.extraction_calls,
            "extraction_prompt_tokens": s.extraction_prompt_tokens,
            "extraction_completion_tokens": s.extraction_completion_tokens,
            "extraction_cached_tokens": s.extraction_cached_tokens,
            "extraction_cost_usd": s.extraction_cost_usd,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "metering_complete": True,
            "cap_exceeded": bool(s.cap_exceeded),
            "mcp_tool_calls": 0,
            "agent_id": self._agent_id,
            "error": (
                f"{type(self._error).__name__}: {self._error}"
                if self._error is not None
                else None
            ),
            "fork_errors": list(s.dream_errors),
        }

    def stats_delta(self, before: Mapping[str, Any]) -> dict[str, Any]:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key in _STATS_INT_KEYS:
            row[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
        row["extraction_cost_usd"] = float(after.get("extraction_cost_usd") or 0.0) - float(
            before.get("extraction_cost_usd") or 0.0
        )
        row["embedding_cost_usd"] = 0.0
        row["rounds_submitted"] = row["captures"]
        row["mcp_tool_calls"] = 0
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = bool(after.get("cap_exceeded"))
        row["agent_id"] = after.get("agent_id")
        row["error"] = after.get("error")
        before_errors = before.get("fork_errors") or []
        after_errors = after.get("fork_errors") or []
        row["fork_errors"] = list(after_errors[len(before_errors) :])
        return row

    def close(self) -> None:
        self._closed = True
