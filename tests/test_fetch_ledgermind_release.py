"""Offline tests for tools/fetch_ledgermind_release.py (no network)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import fetch_ledgermind_release as flr  # noqa: E402

zstandard = pytest.importorskip("zstandard")


def _fake_bundle(tmp_path: Path, *, evil: bool = False) -> Path:
    files = {
        "bundle/bin/ledgermind-core": b"core",
        "bundle/python/local/ledgermind_local/__init__.py": b"",
        "bundle/python/site-packages/ledgermind_integrations/__init__.py": b"",
        "bundle/python/site-packages/ledgermind_integrations/cli.py": (
            b"def main(argv=None):\n    print('hook-ok')\n    return 0\n"
        ),
    }
    if evil:
        files["../escape.txt"] = b"x"
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(data))
    path = tmp_path / "bundle.tar.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(raw.getvalue()))
    return path


def _config(tmp_path: Path, sha: str) -> Path:
    path = tmp_path / "ledgermind.json"
    path.write_text(
        json.dumps({"release": {"version": "5.5.1", "bundle_sha256": sha}}),
        encoding="utf-8",
    )
    return path


def test_unpacks_verified_bundle_and_writes_launchers(tmp_path, capsys):
    bundle = _fake_bundle(tmp_path)
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    dest = tmp_path / "lm"
    assert flr.main(
        ["--config", str(_config(tmp_path, sha)), "--bundle", str(bundle), "--dest", str(dest)]
    ) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["release_version"] == "5.5.1"
    assert out["bundle_sha256"] == sha
    assert out["core_binary"] == str(dest / "bundle" / "bin" / "ledgermind-core")
    python_launcher = Path(out["local_python"])
    hook = Path(out["hook_binary"])
    assert hook.name == "ledgermind-integrations"
    assert hook.read_text().startswith(f"#!{python_launcher}\n")
    text = python_launcher.read_text()
    assert "python/local" in text and "python/site-packages" in text
    # The launcher runs the bundle's own runtime; with the host python
    # standing in for it, the hook entry point resolves from the bundle.
    runtime = dest / "bundle" / "python" / "runtime" / "bin" / "python3.12"
    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(sys.executable)
    completed = subprocess.run(
        [str(python_launcher), "-c", "import ledgermind_integrations.cli as c; c.main()"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.strip() == "hook-ok", completed.stderr


def test_sha_mismatch_refuses(tmp_path):
    bundle = _fake_bundle(tmp_path)
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        flr.main(
            ["--config", str(_config(tmp_path, "0" * 64)), "--bundle", str(bundle),
             "--dest", str(tmp_path / "lm")]
        )


def test_path_escape_refused(tmp_path):
    bundle = _fake_bundle(tmp_path, evil=True)
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="unsafe path"):
        flr.main(
            ["--config", str(_config(tmp_path, sha)), "--bundle", str(bundle),
             "--dest", str(tmp_path / "lm")]
        )
    assert not (tmp_path / "escape.txt").exists()
