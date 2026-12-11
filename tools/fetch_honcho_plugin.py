#!/usr/bin/env python3
"""Fetch the pinned Honcho Codex plugin into ``plugin.root``.

Downloads ``@honcho-ai/codex-honcho`` at the version pinned in
``configs/honcho.json`` from the npm registry, checks the tarball's
sha256 and npm sha512 integrity against the pins, extracts the
package into the plugin root and checks ``package.json`` and the
bundled entrypoint against their pins. Nothing is installed globally
and no ``codex-honcho install`` is run: the harness calls the bundled
entrypoint directly, as the hooks ``install`` would register do.

Usage::

    python tools/fetch_honcho_plugin.py [--config configs/honcho.json] [--root DIR]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.config_env import expand_config_env  # noqa: E402

REGISTRY = "https://registry.npmjs.org"


def tarball_url(package: str, version: str) -> str:
    name = package.split("/", 1)[-1]
    return f"{REGISTRY}/{package}/-/{name}-{version}.tgz"


def verify_tarball(data: bytes, *, sha256: str, integrity: str) -> None:
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != sha256:
        raise SystemExit(f"tarball sha256 mismatch: pinned {sha256}, got {actual_sha}")
    algo, _, expected = integrity.partition("-")
    if algo != "sha512":
        raise SystemExit(f"unsupported integrity algorithm: {algo}")
    actual = base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")
    if actual != expected:
        raise SystemExit("tarball sha512 integrity mismatch")


def extract_package(data: bytes, dest: Path) -> None:
    """Extract the tarball's ``package/`` tree into ``dest`` safely."""

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not (member.isfile() or member.isdir()):
                continue
            parts = Path(member.name).parts
            if ".." in parts or member.name.startswith("/"):
                # A traversal member is a hostile tarball, not a file to
                # skip quietly: refuse the whole extraction.
                raise SystemExit(f"unsafe path in tarball: {member.name}")
            if not parts or parts[0] != "package":
                continue
            target = dest.joinpath(*parts[1:]) if len(parts) > 1 else dest
            if not target.resolve().is_relative_to(dest.resolve()):
                raise SystemExit(f"unsafe path in tarball: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            assert source is not None
            target.write_bytes(source.read())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs" / "honcho.json"))
    parser.add_argument("--root", default=None, help="override plugin.root")
    args = parser.parse_args(argv)

    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    plugin = expand_config_env(raw)["plugin"]
    root = Path(args.root or plugin["root"]).expanduser()
    url = tarball_url(plugin["package"], plugin["version"])
    print(f"fetching {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    verify_tarball(
        data, sha256=plugin["tarball_sha256"], integrity=plugin["tarball_integrity"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "package"
        staging.mkdir()
        extract_package(data, staging)
        checks = {
            staging / "package.json": plugin["package_json_sha256"],
            staging / plugin["entrypoint"]: plugin["entrypoint_sha256"],
        }
        for path, expected in checks.items():
            if not path.is_file():
                raise SystemExit(f"missing in package: {path.relative_to(staging)}")
            actual = sha256_file(path)
            if actual != expected:
                raise SystemExit(
                    f"{path.relative_to(staging)} sha256 mismatch: "
                    f"pinned {expected}, got {actual}"
                )
        if root.exists():
            shutil.rmtree(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staging, root)
    print(f"ok: {plugin['package']}@{plugin['version']} -> {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
