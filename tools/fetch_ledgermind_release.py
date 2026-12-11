#!/usr/bin/env python3
"""Fetch and unpack the public LedgerMind release used by the ``ledgermind`` arm.

The arm runs the published, signed LedgerMind Local release (Linux x86_64
bundle from https://github.com/sl4m3/ledgermind/releases), not a private
build. This tool downloads the bundle named in ``configs/ledgermind.json``
(``release`` block), checks its SHA-256 against the value pinned there
(the same value the release's signed ``install-manifest.json`` lists),
unpacks it and writes two small launchers the harness uses:

- ``memroi-bin/python``: the bundle's own Python 3.12 runtime with the
  bundle's ``python/local`` and ``python/site-packages`` on PYTHONPATH,
  exactly as the bundle's ``bin/ledgermind-local`` launcher sets it
  (``local_python`` in the arm config);
- ``memroi-bin/ledgermind-integrations``: the bundle's
  ``ledgermind_integrations.cli`` entry point (``hook_binary``).

``core_binary`` is the bundle's own ``bin/ledgermind-core``.

Nothing is installed into the user's LedgerMind home and no agent is
connected: the harness starts its own isolated Local+Core per run.

Usage::

    python3 tools/fetch_ledgermind_release.py [--dest DIR] [--bundle FILE]

``--bundle`` uses an already downloaded ``ledgermind-linux-x86_64.tar.zst``
instead of downloading it. The resulting absolute paths are printed as
JSON; they are the ``hook_binary`` / ``local_python`` / ``core_binary``
values for ``configs/ledgermind.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "ledgermind.json"
BUNDLE_ASSET = "ledgermind-linux-x86_64.tar.zst"
RELEASE_DOWNLOAD = "https://github.com/sl4m3/ledgermind/releases/download/v{version}/{asset}"


def release_block(config_path: Path) -> dict:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    release = raw.get("release")
    if not isinstance(release, dict):
        raise SystemExit(f"{config_path}: no 'release' block")
    for key in ("version", "bundle_sha256"):
        if not isinstance(release.get(key), str) or not release[key]:
            raise SystemExit(f"{config_path}: release.{key} is missing")
    return release


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=600) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def _inside(path: Path, root: Path) -> bool:
    root = root.resolve()
    resolved = path.resolve()
    return resolved == root or root in resolved.parents


def _safe_member(member: tarfile.TarInfo, root: Path) -> bool:
    if not _inside(root / member.name, root):
        return False
    if member.issym() or member.islnk():
        base = root if member.islnk() else (root / member.name).parent
        return _inside(base / member.linkname, root)
    return member.isfile() or member.isdir()


def unpack(bundle: Path, dest: Path) -> Path:
    try:
        import zstandard  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            "the 'zstandard' package is required to unpack the bundle "
            "(python3 -m pip install zstandard)"
        ) from exc
    dest.mkdir(parents=True, exist_ok=True)
    with bundle.open("rb") as handle:
        reader = zstandard.ZstdDecompressor().stream_reader(handle)
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            for member in archive:
                if not _safe_member(member, dest):
                    raise SystemExit(f"unsafe path in bundle: {member.name}")
                if sys.version_info >= (3, 12):
                    archive.extract(member, dest, filter="data")
                else:  # pragma: no cover - older interpreters
                    archive.extract(member, dest)
    root = dest / "bundle"
    if not (root / "bin" / "ledgermind-core").is_file():
        raise SystemExit(f"unpacked bundle has no bin/ledgermind-core under {root}")
    return root


def write_launchers(bundle_root: Path) -> dict[str, str]:
    bin_dir = bundle_root.parent / "memroi-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    runtime = bundle_root / "python" / "runtime" / "bin" / "python3.12"
    local_dir = bundle_root / "python" / "local"
    site = bundle_root / "python" / "site-packages"
    python_launcher = bin_dir / "python"
    python_launcher.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f'export PYTHONPATH="{local_dir}:{site}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        f'exec "{runtime}" "$@"\n',
        encoding="utf-8",
    )
    hook_launcher = bin_dir / "ledgermind-integrations"
    hook_launcher.write_text(
        f"#!{python_launcher}\n"
        "import sys\n"
        "from ledgermind_integrations.cli import main\n"
        "sys.exit(main())\n",
        encoding="utf-8",
    )
    for path in (python_launcher, hook_launcher):
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    return {
        "hook_binary": str(hook_launcher),
        "local_python": str(python_launcher),
        "core_binary": str(bundle_root / "bin" / "ledgermind-core"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--bundle", type=Path, default=None)
    args = parser.parse_args(argv)

    release = release_block(args.config)
    version = release["version"]
    expected = release["bundle_sha256"].lower()
    dest = (
        args.dest
        if args.dest is not None
        else Path.home() / ".cache" / "memroi" / f"ledgermind-{version}"
    ).expanduser().absolute()

    if args.bundle is not None:
        bundle = args.bundle.expanduser().absolute()
    else:
        dest.mkdir(parents=True, exist_ok=True)
        bundle = dest / BUNDLE_ASSET
        if not bundle.is_file() or sha256_file(bundle) != expected:
            url = RELEASE_DOWNLOAD.format(version=version, asset=BUNDLE_ASSET)
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                download(url, tmp_path)
                tmp_path.replace(bundle)
            finally:
                tmp_path.unlink(missing_ok=True)
    actual = sha256_file(bundle)
    if actual != expected:
        raise SystemExit(
            f"bundle sha256 mismatch: expected {expected}, got {actual} ({bundle})"
        )
    bundle_root = unpack(bundle, dest)
    paths = write_launchers(bundle_root)
    paths["release_version"] = version
    paths["bundle_sha256"] = actual
    paths["core_sha256"] = sha256_file(Path(paths["core_binary"]))
    print(json.dumps(paths, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
