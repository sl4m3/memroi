"""Offline tests for tools/fetch_honcho_plugin.py (synthetic tarballs)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

import tools.fetch_honcho_plugin as fetch_mod

PACKAGE_JSON = b'{"name":"@honcho-ai/codex-honcho","version":"0.1.1"}\n'
ENTRYPOINT = b"// entrypoint\n"
README = b"synthetic plugin\n"


def _tarball(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _good_members() -> dict[str, bytes]:
    return {
        "package/package.json": PACKAGE_JSON,
        "package/dist/codex-honcho.mjs": ENTRYPOINT,
        "package/README.md": README,
    }


def _integrity(data: bytes) -> str:
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")


def _config(tmp_path: Path, data: bytes, **plugin_overrides) -> Path:
    plugin = {
        "root": str(tmp_path / "plugin-root"),
        "package": "@honcho-ai/codex-honcho",
        "version": "0.1.1",
        "tarball_sha256": hashlib.sha256(data).hexdigest(),
        "tarball_integrity": _integrity(data),
        "package_json_sha256": hashlib.sha256(PACKAGE_JSON).hexdigest(),
        "entrypoint": "dist/codex-honcho.mjs",
        "entrypoint_sha256": hashlib.sha256(ENTRYPOINT).hexdigest(),
    }
    plugin.update(plugin_overrides)
    path = tmp_path / "honcho.json"
    path.write_text(json.dumps({"plugin": plugin}), encoding="utf-8")
    return path


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, data: bytes) -> None:
    monkeypatch.setattr(
        fetch_mod.urllib.request,
        "urlopen",
        lambda url, timeout=None: _FakeResponse(data),
    )


def _sentinel_root(tmp_path: Path) -> Path:
    root = tmp_path / "plugin-root"
    root.mkdir()
    (root / "sentinel.txt").write_text("previous install\n", encoding="utf-8")
    return root


def _assert_root_untouched(root: Path) -> None:
    assert (root / "sentinel.txt").read_text(encoding="utf-8") == "previous install\n"
    assert not (root / "package.json").exists()


def test_happy_path_installs_synthetic_tarball(tmp_path, monkeypatch):
    data = _tarball(_good_members())
    _serve(monkeypatch, data)
    config = _config(tmp_path, data)
    root = tmp_path / "plugin-root"
    assert fetch_mod.main(["--config", str(config), "--root", str(root)]) == 0
    assert (root / "package.json").read_bytes() == PACKAGE_JSON
    assert (root / "dist" / "codex-honcho.mjs").read_bytes() == ENTRYPOINT
    assert (root / "README.md").read_bytes() == README


def test_sha256_mismatch_refuses_before_unpacking(tmp_path, monkeypatch):
    data = _tarball(_good_members())
    _serve(monkeypatch, data)
    config = _config(tmp_path, data, tarball_sha256="0" * 64)
    root = _sentinel_root(tmp_path)
    with pytest.raises(SystemExit, match="tarball sha256 mismatch"):
        fetch_mod.main(["--config", str(config), "--root", str(root)])
    _assert_root_untouched(root)


def test_sha512_mismatch_refuses(tmp_path, monkeypatch):
    data = _tarball(_good_members())
    _serve(monkeypatch, data)
    wrong = _integrity(b"a different tarball")
    config = _config(tmp_path, data, tarball_integrity=wrong)
    root = _sentinel_root(tmp_path)
    with pytest.raises(SystemExit, match="sha512 integrity mismatch"):
        fetch_mod.main(["--config", str(config), "--root", str(root)])
    _assert_root_untouched(root)


@pytest.mark.parametrize("evil_name", ["../escape.txt", "package/../../escape.txt"])
def test_traversal_member_refuses_and_writes_nothing(tmp_path, monkeypatch, evil_name):
    members = _good_members()
    members[evil_name] = b"pwned\n"
    data = _tarball(members)
    _serve(monkeypatch, data)
    config = _config(tmp_path, data)
    root = _sentinel_root(tmp_path)
    with pytest.raises(SystemExit, match="unsafe path in tarball"):
        fetch_mod.main(["--config", str(config), "--root", str(root)])
    _assert_root_untouched(root)
    assert not (tmp_path / "escape.txt").exists()
    assert not (root.parent / "escape.txt").exists()


def test_traversal_member_refused_by_extract_package_directly(tmp_path):
    members = _good_members()
    members["../escape.txt"] = b"pwned\n"
    dest = tmp_path / "staging"
    dest.mkdir()
    with pytest.raises(SystemExit, match="unsafe path in tarball"):
        fetch_mod.extract_package(_tarball(members), dest)
    assert not (tmp_path / "escape.txt").exists()
    assert not (dest / "escape.txt").exists()


def test_bad_package_json_pin_refuses_before_replacing_root(tmp_path, monkeypatch):
    data = _tarball(_good_members())
    _serve(monkeypatch, data)
    config = _config(tmp_path, data, package_json_sha256="0" * 64)
    root = _sentinel_root(tmp_path)
    with pytest.raises(SystemExit, match="package.json sha256 mismatch"):
        fetch_mod.main(["--config", str(config), "--root", str(root)])
    _assert_root_untouched(root)


def test_bad_entrypoint_pin_refuses_before_replacing_root(tmp_path, monkeypatch):
    data = _tarball(_good_members())
    _serve(monkeypatch, data)
    config = _config(tmp_path, data, entrypoint_sha256="0" * 64)
    root = _sentinel_root(tmp_path)
    with pytest.raises(SystemExit, match="codex-honcho.mjs sha256 mismatch"):
        fetch_mod.main(["--config", str(config), "--root", str(root)])
    _assert_root_untouched(root)


def test_verify_tarball_rejects_unsupported_integrity_algo():
    data = _tarball(_good_members())
    with pytest.raises(SystemExit, match="unsupported integrity algorithm"):
        fetch_mod.verify_tarball(
            data,
            sha256=hashlib.sha256(data).hexdigest(),
            integrity="sha1-AAAA",
        )
