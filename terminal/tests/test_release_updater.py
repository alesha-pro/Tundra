# SPDX-License-Identifier: MIT
"""`tundra update` (strata_cli/updater.py) against a local release server: real .tar.gz and .zip archives, SHA-256 lists,
channels, the swap that leaves user files alone, rollback, the Windows helper, git checkouts and the daily notice.
No GPU, no model, no internet."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from strata_cli import updater as up

OLD, NEW = "0.2.2", "0.2.3"
OLD_COMMIT, NEW_COMMIT = "a" * 40, "b" * 40
NOTES = """## Highlights

- 🚀 **Faster Qwen4 prefill** on RTX 3090.
- 🧰 One-command updates.

## Features

- `update`: stable and nightly channels.
"""


# ---------------------------------------------------------------- release trees and archives


def release_tree(folder: Path, version: str, commit: str, *, platform: str = "linux", geometry: str = "q4_lite",
                 channel: str = "stable", meta: bool = True, runner: bytes | None = None, extra: dict | None = None) -> Path:
    files = {
        "terminal/strata.py": f"# strata.py {version}\n",
        "terminal/strata_cli/__init__.py": f'PRODUCT_VERSION = "{version}"\n',
        "terminal/strata_cli/cli.py": f"# cli {version}\n",
        "terminal/COMMIT": commit + "\n",
        "terminal/VERSION": "0.1.98\n",
        "configs/prepare.py": f"# prepare {version}\n",
        "configs/1gpu.json": json.dumps({"version": version}) + "\n",
        "docs/UPDATING.md": f"# Updating {version}\n",
        "LICENSE": "MIT\n",
        "NOTICE": f"notice {version}\n",
        "requirements.txt": "numpy\n",
    }
    if platform == "windows":
        files["bin/tundra.cmd"] = '@python "%~dp0..\\terminal\\strata.py" %*\n'
        files["tundra.exe"] = (runner or f"runner {version} {geometry}".encode()).decode("latin-1")
        files["cudart64_12.dll"] = "dll\n"
    else:
        files["bin/tundra"] = '#!/bin/sh\nexec python3 "$(dirname "$0")/../terminal/strata.py" "$@"\n'
        files["tundra"] = (runner or f"runner {version} {geometry}".encode()).decode("latin-1")
    files.update(extra or {})
    for rel, text in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("latin-1") if rel in ("tundra", "tundra.exe") else text.encode("utf-8"))
        if rel in ("bin/tundra", "tundra"):
            path.chmod(0o755)
    if meta:
        tops = sorted({Path(r).parts[0] for r in files} | {up.META, up.COMPONENT_MANIFEST})
        (folder / up.META).write_text(json.dumps({
            "schema_version": 1, "product": "tundra", "version": version, "commit": commit, "channel": channel,
            "platform": platform, "arch": "x86_64", "cuda": "cuda12.8", "geometry": geometry, "managed_paths": tops,
        }), encoding="utf-8")
    listing = [{"path": p.relative_to(folder).as_posix(), "sha256": up.sha256_file(p), "bytes": p.stat().st_size}
               for p in sorted(folder.rglob("*")) if p.is_file()]
    (folder / up.COMPONENT_MANIFEST).write_text(json.dumps({
        "files": listing, "archs": ["sm_86"], "platform": f"{platform}-x86_64", "build_id": commit}), encoding="utf-8")
    return folder


def pack(folder: Path, archive: Path) -> Path:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in files:
                zf.write(p, p.relative_to(folder).as_posix())
    else:
        with tarfile.open(archive, "w:gz") as tar:
            for p in files:
                info = tar.gettarinfo(str(p), arcname=p.relative_to(folder).as_posix())
                info.mtime = 0
                with open(p, "rb") as f:
                    tar.addfile(info, f)
    return archive


def snapshot(root: Path) -> dict:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                out[rel] = "link:" + os.readlink(p)
            elif p.is_file():
                out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
            else:
                out[rel] = "dir"
    return out


USER_FILES = {
    "models/qwen4/qwen4-35b-a3b.gguf": os.urandom(4096),
    "models/qwen4/pack/tokenizer/vocab.json": b'{"a": 1}',
    "qwen4.json": b'{"exe": "tundra", "args": ["--native", "models/qwen4/qwen4-35b-a3b.gguf"]}',
    "hy41.json": b'{"exe": "tundra-hy4"}',
    "nano.json": b'{"exe": "tundra-nemochonk-sm86"}',
    "glimmer.json": b'{"exe": "tundra-glimmer"}',
    ".venv/bin/python": b"#!/bin/sh\n",
    ".venv/lib/python3.12/site-packages/numpy/__init__.py": b"# numpy\n",
    ".tundra-cache/prefix/0001.bin": os.urandom(256),
    "logs/serve.log": b"started\n",
    "my-start.sh": b"#!/bin/sh\nbin/tundra serve --config qwen4.json\n",
    "configs/my-tuned.json": b'{"mine": true}',
}


def user_snapshot(root: Path) -> dict:
    return {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in USER_FILES}


@pytest.fixture
def install(tmp_path):
    root = tmp_path / "Tundra install"
    root.mkdir()
    release_tree(root, OLD, OLD_COMMIT, extra={"tundra-retired": "only in the old release\n"})
    for rel, data in USER_FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    cache = root / "terminal/strata_cli/__pycache__/cli.cpython-312.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"stale bytecode")
    return root


# ---------------------------------------------------------------- the release server


class Server:
    def __init__(self):
        self.routes: dict[str, tuple[int, bytes, str]] = {}
        self.requests: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
                code, body, kind = outer.routes.get(self.path, (404, b'{"message": "Not Found"}', "application/json"))
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def file(self, name: str, data: bytes, *, host: str | None = None) -> dict:
        self.routes[f"/download/{name}"] = (200, data, "application/octet-stream")
        base = host or self.url
        return {"name": name, "size": len(data), "browser_download_url": f"{base}/download/{name}",
                "url": f"{self.url}/api-assets/{name}"}

    def release(self, tag: str, assets: list[dict], *, latest: bool = False, prerelease: bool = False, body: str = NOTES,
                commit: str = "main"):
        doc = json.dumps({"tag_name": tag, "name": f"Tundra {tag}", "prerelease": prerelease, "body": body,
                          "target_commitish": commit, "published_at": "2026-12-31T10:00:00Z", "assets": assets}).encode()
        self.routes[f"/repos/{up.REPO}/releases/tags/{tag}"] = (200, doc, "application/json")
        if latest:
            self.routes[f"/repos/{up.REPO}/releases/latest"] = (200, doc, "application/json")

    def paths(self) -> list[str]:
        return [p for p, _ in self.requests]


@pytest.fixture
def server():
    s = Server()
    yield s
    s.close()


def publish(server: Server, tmp_path: Path, *, version=NEW, commit=NEW_COMMIT, tag=None, latest=True, prerelease=False,
            platform="linux", geometry="q4_lite", name=None, tamper=False, sums=True, extra=None, meta=True,
            channel="stable", sums_style="SHA256SUMS", archive_hook=None) -> dict:
    tree = release_tree(tmp_path / f"tree-{version}-{platform}-{geometry}-{len(server.routes)}", version, commit,
                        platform=platform, geometry=geometry, extra=extra, meta=meta, channel=channel)
    if name is None:
        if platform == "windows":
            name = f"tundra-{version}-windows-x86_64-cuda12.8.zip"
        elif geometry == "flash_next" or channel == "nightly":
            name = f"tundra-{version}-{geometry}-linux-x86_64-cuda12.8.tar.gz"
        else:
            name = f"tundra-{version}-linux-x86_64-cuda12.8.tar.gz"
    archive = pack(tree, tmp_path / name) if archive_hook is None else archive_hook(tree, tmp_path / name)
    data = archive.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if tamper:
        data = data[:-10] + bytes(10)
    assets = [server.file(name, data)]
    if sums and sums_style == "SHA256SUMS":
        assets.append(server.file("SHA256SUMS", f"{digest}  {name}\n{'0' * 64}  other.tar.gz\n".encode()))
    elif sums and sums_style == "platform":
        assets.append(server.file(f"SHA256SUMS.{platform}", f"{digest} *{name}\n".encode()))
    elif sums and sums_style == "single":
        assets.append(server.file(f"{name}.sha256", f"{digest}\n".encode()))
    server.release(tag or f"v{version}", assets, latest=latest, prerelease=prerelease, commit=commit)
    return {"name": name, "digest": digest, "tree": tree}


def cli(*args) -> tuple[int, str, str]:
    from strata_cli.cli import main
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue(), err.getvalue()


def update(root: Path, server: Server, *args) -> tuple[int, str, str]:
    return cli("update", "--install-dir", str(root), "--api-base", server.url, *args)


@pytest.fixture(autouse=True)
def _no_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("TUNDRA_UPDATE_API", raising=False)


# ---------------------------------------------------------------- channels and --check


def test_check_stable_shows_versions_and_highlights_and_changes_nothing(install, server, tmp_path):
    publish(server, tmp_path)
    before = snapshot(install)
    code, out, err = update(install, server, "--check")
    assert code == 0, err
    assert f"Installed: {OLD} (linux, q4_lite, commit aaaaaaaaa)" in out
    assert f"Latest:    {NEW} (v{NEW}, published 2026-12-31)" in out
    assert f"Tundra {NEW} is available" in out
    assert "Highlights" in out and "Faster Qwen4 prefill" in out and "One-command updates" in out
    assert "stable and nightly channels" not in out                 # only the Highlights section
    assert server.paths() == [f"/repos/{up.REPO}/releases/latest"]
    assert snapshot(install) == before


def test_check_json(install, server, tmp_path):
    publish(server, tmp_path)
    code, out, _ = update(install, server, "--check", "--json")
    doc = json.loads(out)
    assert code == 0 and doc["ok"] and doc["update_available"] and doc["latest"] == NEW and doc["channel"] == "stable"
    assert doc["asset"] == f"tundra-{NEW}-linux-x86_64-cuda12.8.tar.gz"
    assert doc["highlights"][0].startswith("- ")


def test_nightly_channel_reads_the_nightly_tag(install, server, tmp_path):
    publish(server, tmp_path, version=OLD, commit="c" * 40, tag="nightly", latest=False, prerelease=True, channel="nightly")
    code, out, err = update(install, server, "--check", "--nightly")
    assert code == 0, err
    assert server.paths() == [f"/repos/{up.REPO}/releases/tags/nightly"]
    assert "(nightly channel)" in out and f"Tundra {OLD} is available" in out   # same version, another commit
    code, out, _ = update(install, server, "--check", "--channel", "nightly")
    assert code == 0 and "(nightly channel)" in out


def test_no_nightly_release_yet(install, server):
    code, _, err = update(install, server, "--check", "--nightly")
    assert code == up.NOT_FOUND and "no nightly release" in err


def test_same_day_nightly_installs_each_commit_once(install, server, tmp_path):
    version = OLD + ".20270102"
    for commit in (OLD_COMMIT, NEW_COMMIT):
        publish(server, tmp_path, version=version, commit=commit, tag="nightly", latest=False,
                prerelease=True, channel="nightly")
        code, out, err = update(install, server, "--nightly", "--check", "--json")
        assert code == 0 and json.loads(out)["update_available"], err
        code, _, err = update(install, server, "--nightly", "--yes")
        assert code == 0, err
        installed = up.read_install(install)
        assert (installed.version, installed.commit) == (version, commit)
        code, out, err = update(install, server, "--nightly", "--check", "--json")
        assert code == 0 and not json.loads(out)["update_available"], err


@pytest.mark.parametrize("platform,geometry", [("linux", "q4_lite"), ("linux", "flash_next"), ("windows", "q4_lite")])
def test_switch_channels_and_follow_installed_channel(install, server, tmp_path, monkeypatch, platform, geometry):
    """Exercise both release endpoints and the actual swap, including Windows' deferred commands."""
    users = user_snapshot(install)
    meta = json.loads((install / up.META).read_text())
    meta.update(platform=platform, geometry=geometry)
    (install / up.META).write_text(json.dumps(meta))
    monkeypatch.setattr(up, "host_platform", lambda: platform)
    scripts = []
    monkeypatch.setattr(up, "launch_windows_helper", lambda script, root: scripts.append(script))
    nightly = OLD + ".20270101"
    for channel, flags, version, endpoint in (
        ("nightly", ["--nightly"], nightly, "tags/nightly"),
        ("stable", ["--channel", "stable"], OLD, "latest"),
    ):
        target = publish(server, tmp_path, platform=platform, geometry=geometry, version=version, channel=channel,
                         tag="nightly" if channel == "nightly" else f"v{version}", latest=channel == "stable",
                         prerelease=channel == "nightly", commit=NEW_COMMIT if channel == "nightly" else OLD_COMMIT)
        before = snapshot(install)
        code, out, err = update(install, server, *flags, "--check", "--json")
        assert code == 0, err
        check = json.loads(out)
        assert check["update_available"] and check["asset"] == target["name"]
        assert server.paths()[-1] == f"/repos/{up.REPO}/releases/{endpoint}"
        code, out, err = update(install, server, *flags, "--dry-run")
        assert code == 0 and "SHA-256 verified" in out, err
        assert snapshot(install) == before and not scripts
        code, out, err = update(install, server, *flags, "--yes")
        assert code == 0, err
        if platform == "windows":
            model = CmdModel(scripts.pop().read_bytes().decode(), str(install), install,
                             f"{up.STAGE_DIR}/apply-update.cmd", alive=1)
            assert model.run() == 0 and not model.paused, model.said
        installed = up.read_install(install)
        assert (installed.channel, installed.version, installed.geometry) == (channel, version, geometry)
        assert user_snapshot(install) == users
        code, out, err = update(install, server, "--yes")
        assert code == 0 and "up to date" in out, err
        assert server.paths()[-1] == f"/repos/{up.REPO}/releases/{endpoint}"


@pytest.mark.parametrize("nightly", ["0.2.1.20270101", OLD])
def test_explicit_switch_to_lower_or_same_nightly(install, server, tmp_path, nightly):
    publish(server, tmp_path, version=nightly, commit=OLD_COMMIT, tag="nightly", latest=False,
            prerelease=True, channel="nightly")
    code, _, err = update(install, server, "--channel", "nightly", "--yes")
    assert code == 0 and up.read_install(install).channel == "nightly", err


def test_tag_pins_a_release(install, server, tmp_path):
    publish(server, tmp_path, version="0.2.1", latest=False)
    code, out, _ = update(install, server, "--check", "--tag", "v0.2.1")
    assert code == 0 and "Requested: 0.2.1" in out
    assert server.paths() == [f"/repos/{up.REPO}/releases/tags/v0.2.1"]


def test_up_to_date_downloads_nothing(install, server, tmp_path):
    publish(server, tmp_path, version=OLD, commit=OLD_COMMIT)
    before = snapshot(install)
    code, out, _ = update(install, server, "--yes")
    assert code == 0 and "up to date" in out
    assert not any(p.startswith("/download/") for p in server.paths())
    assert snapshot(install) == before


def test_highlights_extraction():
    assert up.highlights(NOTES) == ["- 🚀 **Faster Qwen4 prefill** on RTX 3090.", "- 🧰 One-command updates."]
    assert up.highlights("## Features\n- x\n") == []
    assert up.highlights("## Highlights\n- last\n") == ["- last"]


def test_versions():
    assert up.is_newer("0.2.10", "0.2.9") and not up.is_newer("0.2.2", "0.2.2") and not up.is_newer("0.2.1", "0.2.2")
    assert up.is_newer("0.2.2", "0.2.2", channel="nightly", latest_commit="b" * 40, current_commit="a" * 40)
    assert not up.is_newer("0.2.2", "0.2.2", channel="nightly", latest_commit="a" * 40, current_commit="A" * 40)


# ---------------------------------------------------------------- choosing the archive


def _release(*names) -> up.Release:
    return up.Release(tag="v0.2.3", name="", prerelease=False, body="", commit=None, published=None, url=None,
                      assets=[up.Asset(n, 1, "https://example.invalid/" + n, None) for n in names])


ALL = ("tundra-0.2.3-linux-x86_64-cuda12.8.tar.gz", "tundra-0.2.3-flash_next-linux-x86_64-cuda12.8.tar.gz",
       "tundra-0.2.3-windows-x86_64-cuda12.8.zip", "SHA256SUMS")


@pytest.mark.parametrize("platform,geometry,expected", [
    ("linux", "q4_lite", ALL[0]), ("linux", "flash_next", ALL[1]), ("windows", "q4_lite", ALL[2]), ("windows", "sm86", ALL[2]),
])
def test_asset_matching(tmp_path, platform, geometry, expected):
    inst = up.Install(root=tmp_path, version=OLD, commit=None, channel="stable", platform=platform, arch="x86_64",
                      cuda="cuda12.8", geometry=geometry, managed_paths=[], owned_files=None, inferred=False)
    assert up.match_asset(_release(*ALL), inst).name == expected


def test_asset_matching_accepts_a_geometry_suffix(tmp_path):
    inst = up.Install(root=tmp_path, version=OLD, commit=None, channel="stable", platform="linux", arch="x86_64",
                      cuda="cuda12.8", geometry="flash_next", managed_paths=[], owned_files=None, inferred=False)
    names = ("tundra-0.2.3-linux-x86_64-cuda12.8-q4_lite.tar.gz", "tundra-0.2.3-linux-x86_64-cuda12.8-flash_next.tar.gz")
    assert up.match_asset(_release(*names), inst).name == names[1]


def test_no_matching_archive_fails_closed(install, server, tmp_path):
    publish(server, tmp_path, platform="windows")                   # the release has only a Windows archive
    before = snapshot(install)
    code, out, err = update(install, server, "--check", "--json")
    assert code == 0 and not json.loads(out)["update_available"], err
    code, _, err = update(install, server, "--yes")
    assert code == up.NOT_FOUND and "has no archive for this build (linux x86_64 cuda12.8 q4_lite)" in err
    assert snapshot(install) == before


def _pre_meta(root: Path, runner_sha: str | None = None) -> None:
    (root / up.META).unlink()
    manifest = json.loads((root / up.COMPONENT_MANIFEST).read_text())
    manifest["files"] = [f for f in manifest["files"] if f["path"] != up.META]
    if runner_sha:
        for f in manifest["files"]:
            if f["path"] == "tundra":
                f["sha256"] = runner_sha
    (root / up.COMPONENT_MANIFEST).write_text(json.dumps(manifest))


def test_pre_meta_folder_is_recognised_by_its_runner(install, server, tmp_path):
    flash_022 = next(k for k, v in up.KNOWN_RUNNERS.items() if v == ("0.2.2", "flash_next"))
    _pre_meta(install, flash_022)
    publish(server, tmp_path, geometry="flash_next")
    code, out, err = update(install, server, "--check")
    assert code == 0, err
    assert "read from the folder (no install-meta.json); build flash_next from the tundra program of release 0.2.2" in out
    assert f"tundra-{NEW}-flash_next-linux-x86_64-cuda12.8.tar.gz" in out
    info = up.read_install(install)
    assert (info.version, info.commit, info.platform, info.inferred) == (OLD, OLD_COMMIT, "linux", True)
    assert "terminal" in info.managed_paths and "models" not in info.managed_paths


def test_pre_meta_q4_lite_marker(install):
    _pre_meta(install)
    (install / "tundra").write_bytes(b"\x7fELF...this size matches Flash-Next. For that model, use the flash_next build\x00")
    assert up.read_install(install).geometry == "q4_lite"


def test_pre_meta_unknown_build_asks_for_geometry_then_updates(install, server, tmp_path):
    _pre_meta(install)
    publish(server, tmp_path)
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.USAGE and "--geometry q4_lite" in err
    assert snapshot(install) == before
    code, out, err = update(install, server, "--yes", "--geometry", "q4_lite")
    assert code == 0, err
    assert json.loads((install / up.META).read_text())["version"] == NEW


# ---------------------------------------------------------------- integrity


def test_tampered_archive_fails_closed(install, server, tmp_path):
    publish(server, tmp_path, tamper=True)
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY and "does not match the release's SHA-256" in err
    assert snapshot(install) == before


def test_missing_checksum_fails_closed(install, server, tmp_path):
    publish(server, tmp_path, sums=False)
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY and "no SHA-256 list" in err
    assert not any(p.startswith("/download/tundra-") for p in server.paths())    # not even downloaded
    assert snapshot(install) == before


@pytest.mark.parametrize("style", ["platform", "single"])
def test_other_checksum_names(install, server, tmp_path, style):
    publish(server, tmp_path, sums_style=style)
    code, out, err = update(install, server, "--yes")
    assert code == 0, err
    assert ("SHA256SUMS.linux" if style == "platform" else ".tar.gz.sha256") in out


def test_disagreeing_checksums_fail_closed(install, server, tmp_path):
    info = publish(server, tmp_path)
    doc = json.loads(server.routes[f"/repos/{up.REPO}/releases/latest"][1])
    doc["assets"].append(server.file(info["name"] + ".sha256", b"f" * 64 + b"\n"))
    server.routes[f"/repos/{up.REPO}/releases/latest"] = (200, json.dumps(doc).encode(), "application/json")
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY and "disagree" in err
    assert snapshot(install) == before


def _evil_tar(kind):
    def build(tree, archive):
        pack(tree, archive)
        with tarfile.open(archive, "r:gz") as src:
            members = [(m, src.extractfile(m).read() if m.isreg() else None) for m in src.getmembers()]
        with tarfile.open(archive, "w:gz") as tar:
            for m, data in members:
                tar.addfile(m, io.BytesIO(data) if data is not None else None)
            bad = tarfile.TarInfo({"dotdot": "terminal/../../escaped.txt", "absolute": "/tmp/tundra-escaped.txt"}.get(kind, "bin/link"))
            if kind == "symlink":
                bad.type, bad.linkname = tarfile.SYMTYPE, "../../outside"
            elif kind == "hardlink":
                bad.type, bad.linkname = tarfile.LNKTYPE, "/etc/passwd"
            else:
                bad.size = 4
            tar.addfile(bad, io.BytesIO(b"evil") if bad.isreg() else None)
        return archive
    return build


@pytest.mark.parametrize("kind", ["dotdot", "absolute", "symlink", "hardlink"])
def test_tar_path_traversal_fails_closed(install, server, tmp_path, kind):
    publish(server, tmp_path, archive_hook=_evil_tar(kind))
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY, err
    assert snapshot(install) == before
    assert not (install.parent / "escaped.txt").exists() and not (install.parent / "outside").exists()


@pytest.mark.parametrize("evil", ["../escaped.txt", "..\\escaped.txt", "C:/escaped.txt", "/abs.txt"])
def test_zip_slip_fails_closed(tmp_path, install, server, evil):
    meta = json.loads((install / up.META).read_text())
    meta["platform"] = "windows"
    (install / up.META).write_text(json.dumps(meta))

    def build(tree, archive):
        pack(tree, archive)
        with zipfile.ZipFile(archive, "a") as zf:
            zf.writestr(evil, "evil")
        return archive

    publish(server, tmp_path, platform="windows", archive_hook=build)
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY, err
    assert snapshot(install) == before
    assert not (install.parent / "escaped.txt").exists()


def test_zip_symlink_entry_is_refused(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("bin/link")
        info.external_attr = (0o120777 << 16)
        zf.writestr(info, "../../outside")
    with pytest.raises(up.UpdateError) as caught:
        up.extract_archive(archive, tmp_path / "out")
    assert caught.value.code == up.INTEGRITY


def test_release_may_not_claim_user_paths(install, server, tmp_path):
    def build(tree, archive):
        meta = json.loads((tree / up.META).read_text())
        meta["managed_paths"] += ["models", "qwen4.json"]
        (tree / up.META).write_text(json.dumps(meta))
        (tree / "models").mkdir()
        (tree / "models/x").write_text("x")
        return pack(tree, archive)

    publish(server, tmp_path, archive_hook=build)
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED and "belong to you" in err
    assert snapshot(install) == before


def test_archive_must_list_what_it_holds(install, server, tmp_path):
    publish(server, tmp_path, extra={"surprise/file.txt": "x"},
            archive_hook=lambda tree, archive: (_unlist(tree, "surprise"), pack(tree, archive))[1])
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY and "surprise" in err
    assert snapshot(install) == before


def _unlist(tree: Path, name: str) -> None:
    meta = json.loads((tree / up.META).read_text())
    meta["managed_paths"].remove(name)
    (tree / up.META).write_text(json.dumps(meta))


def test_https_only(install):
    code, _, err = cli("update", "--install-dir", str(install), "--api-base", "http://example.com", "--check")
    assert code == up.USAGE and "https" in err


# ---------------------------------------------------------------- the swap


def test_update_replaces_release_files_and_leaves_user_files(install, server, tmp_path):
    publish(server, tmp_path)
    users = user_snapshot(install)
    code, out, err = update(install, server, "--yes")
    assert code == 0, err
    assert f"Updated Tundra {OLD} -> {NEW}" in out
    assert user_snapshot(install) == users                          # byte for byte
    assert (install / "terminal/strata_cli/__init__.py").read_text() == f'PRODUCT_VERSION = "{NEW}"\n'
    assert (install / "terminal/COMMIT").read_text().strip() == NEW_COMMIT
    assert json.loads((install / "configs/1gpu.json").read_text()) == {"version": NEW}
    assert f"runner {NEW}" in (install / "tundra").read_text()
    assert os.access(install / "bin/tundra", os.X_OK) and os.access(install / "tundra", os.X_OK)
    meta = json.loads((install / up.META).read_text())
    assert (meta["version"], meta["commit"]) == (NEW, NEW_COMMIT)
    assert not (install / "tundra-retired").exists()                 # retired with the old release, kept in the backup
    assert not (install / "terminal/strata_cli/__pycache__").exists()
    assert not (install / up.STAGE_DIR).exists()
    backup = json.loads((install / ".tundra-backup/previous/backup-meta.json").read_text())
    assert (backup["state"], backup["from_version"], backup["to_version"]) == ("done", OLD, NEW)
    assert "configs/my-tuned.json" in backup["extras"]
    assert (install / ".tundra-backup/previous/terminal/strata_cli/__init__.py").read_text() == f'PRODUCT_VERSION = "{OLD}"\n'
    assert (install / ".tundra-backup/previous/tundra-retired").is_file()


def test_dry_run_verifies_and_changes_nothing(install, server, tmp_path):
    publish(server, tmp_path)
    before = snapshot(install)
    code, out, err = update(install, server, "--dry-run")
    assert code == 0, err
    assert "SHA-256 verified against SHA256SUMS" in out and "Dry run:" in out and "Retires:  tundra-retired" in out
    assert "Keeps 1 of your own file(s)" in out
    assert snapshot(install) == before


def test_a_failed_move_puts_everything_back(install, server, tmp_path, monkeypatch):
    publish(server, tmp_path)
    update(install, server, "--yes")                                 # leaves a backup of OLD
    publish(server, tmp_path, version="0.2.4", commit="d" * 40)
    before = snapshot(install)
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) == 8:
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(up.os, "replace", flaky)
    code, _, err = update(install, server, "--yes")
    assert code == up.FAILED and "put back as it was" in err
    monkeypatch.setattr(up.os, "replace", real)
    assert snapshot(install) == before                               # the older backup is back too


def test_interactive_question_needs_yes_without_a_terminal(install, server, tmp_path):
    publish(server, tmp_path)
    before = snapshot(install)
    code, _, err = update(install, server)
    assert code == up.USAGE and "--yes" in err
    assert snapshot(install) == before


# ---------------------------------------------------------------- rollback


def test_rollback_restores_the_exact_previous_folder(install, server, tmp_path):
    publish(server, tmp_path)
    before = snapshot(install)
    assert update(install, server, "--yes")[0] == 0
    (install / "terminal/my-notes.txt").write_text("written after the update")
    code, out, err = cli("update", "--install-dir", str(install), "--rollback", "--yes")
    assert code == 0, err
    assert f"Back on Tundra {OLD}" in out
    assert (install / "terminal/my-notes.txt").read_text() == "written after the update"
    (install / "terminal/my-notes.txt").unlink()
    assert snapshot(install) == before


def test_rollback_without_a_backup_fails_cleanly(install):
    before = snapshot(install)
    code, _, err = cli("update", "--install-dir", str(install), "--rollback", "--yes")
    assert code == up.NOT_FOUND and "no previous version" in err
    assert snapshot(install) == before


def test_rollback_after_an_interrupted_swap(install, server, tmp_path, monkeypatch):
    """Power lost in the middle: the record says "swapping"; --rollback puts back what was moved and keeps the rest."""
    publish(server, tmp_path)
    before = snapshot(install)
    real, calls = os.replace, []

    class PowerLoss(BaseException):
        pass

    def crash(src, dst):
        calls.append(src)
        if len(calls) == 6:
            raise PowerLoss()
        return real(src, dst)

    remove = up._remove_tree
    monkeypatch.setattr(up.os, "replace", crash)
    monkeypatch.setattr(up, "_remove_tree", lambda path: None)      # nothing is cleaned up after a crash
    with pytest.raises(PowerLoss):
        update(install, server, "--yes")
    monkeypatch.setattr(up.os, "replace", real)
    monkeypatch.setattr(up, "_remove_tree", remove)
    assert json.loads((install / ".tundra-backup/previous/backup-meta.json").read_text())["state"] == "swapping"
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED and "--rollback" in err
    assert cli("update", "--install-dir", str(install), "--rollback", "--yes")[0] == 0
    assert snapshot(install) == before


# ---------------------------------------------------------------- Windows


class CmdModel:
    """A model of the cmd.exe rules the swap helper depends on, to run its script on any system. It is strict where
    cmd.exe is unforgiving:
    * ERRORLEVEL is sticky: a command that works does not clear it (MD, MOVE and the like do not); only VERIFY and
      external programs (ping, chcp, find) set it. `if errorlevel N` reads it; `||` and `&&` read the command's own result.
    * `if` takes the whole rest of the line as its command, `||` included.
    * `move` onto an existing folder moves into it, as cmd's does.
    * cmd reads a batch file line by line: once the script's own file is gone, reading the next line fails, unless the
      line that removed it began with "(goto)".
    * %NAME% is expanded when a line is read; %% is a single %. A path is the text between two quotes."""

    def __init__(self, text: str, win_root: str, real_root: Path, script_rel: str, *, alive: int = 0,
                 move_failures: dict | None = None):
        self.lines = text.split("\r\n")
        self.labels = {line[1:].lower(): i for i, line in enumerate(self.lines) if line.startswith(":")}
        self.win_root, self.real, self.script = win_root.rstrip("\\"), real_root, real_root / script_rel
        self.el, self.env, self.alive = 0, {}, alive
        self.fail = dict(move_failures or {})
        self.moves: list[tuple[str, str]] = []
        self.said: list[str] = []
        self.paused = False

    def path(self, token: str) -> Path:
        assert token.startswith('"') and token.endswith('"') and token.count('"') == 2, token
        text = token[1:-1]
        assert text == self.win_root or text.startswith(self.win_root + "\\"), (text, self.win_root)
        rest = text[len(self.win_root):].strip("\\")
        return self.real.joinpath(*[x for x in rest.split("\\") if x]) if rest else self.real

    @staticmethod
    def expand(line: str, env: dict) -> str:
        out, i = [], 0
        while i < len(line):
            if line[i] == "%":
                j = line.find("%", i + 1)
                if j == i + 1:
                    out.append("%")
                    i += 2
                    continue
                if j > 0:
                    out.append(env.get(line[i + 1:j].upper(), ""))
                    i = j + 1
                    continue
            out.append(line[i])
            i += 1
        return "".join(out)

    @staticmethod
    def chain(line: str) -> list[tuple[str, str]]:
        """Split on ' || ', ' && ' and ' & ' outside quotes: [(joiner, command)], the first joiner is ''."""
        parts, cur, q, i, joiner = [], [], False, 0, ""
        while i < len(line):
            c = line[i]
            if c == '"':
                q = not q
            if not q:
                for op in (" || ", " && ", " & "):
                    if line.startswith(op, i):
                        parts.append((joiner, "".join(cur).strip()))
                        joiner, cur, i = op.strip(), [], i + len(op)
                        break
                else:
                    cur.append(c)
                    i += 1
                continue
            cur.append(c)
            i += 1
        parts.append((joiner, "".join(cur).strip()))
        return parts

    @staticmethod
    def words(cmd: str) -> list[str]:
        import re
        return re.findall(r'"[^"]*"|[^\s"]+', cmd)

    def one(self, cmd: str):
        """Run one simple command; return (ok, jump) where jump is a label, ('exit', n) or None."""
        w = self.words(cmd)
        head = w[0].lower().lstrip("@")
        if head == "if":
            neg = w[1].lower() == "not"
            rest = w[2:] if neg else w[1:]
            if rest[0].lower() == "exist":
                cond, body = self.path(rest[1]).exists() or self.path(rest[1]).is_symlink(), cmd.split(rest[1], 1)[1]
            elif rest[0].lower() == "errorlevel":
                cond, body = self.el >= int(rest[1]), cmd.split(rest[1], 1)[1]
            else:
                assert rest[1] == "GEQ", cmd
                cond = int(rest[0]) >= int(rest[2])
                body = cmd.split(" GEQ " + rest[2], 1)[1]
            if cond != neg:
                return self.line(body.strip())
            return True, None
        if head == "goto":
            return True, w[1].lstrip(":").lower()
        if head in ("echo", "setlocal", "title"):
            if head == "echo" and ">" in cmd and not cmd.endswith(">nul"):
                text, target = cmd[5:].split(">", 1)
                self.path(target.strip()).write_text(text + "\r\n")
            elif head == "echo":
                self.said.append(cmd[5:])
            return True, None
        if head in ("chcp", "ping"):
            self.el = 0
            return True, None
        if head == "verify":
            self.el = 0
            return True, None
        if head == "tasklist":
            alive = self.alive > 0
            self.alive -= 1
            self.el = 0 if alive else 1
            return alive, None
        if head == "set":
            assert w[1].lower() == "/a", cmd
            name, op, value = __import__("re").match(r"(\w+)(\+?=)(\d+)", w[2]).groups()
            self.env[name.upper()] = str(int(self.env.get(name.upper(), "0")) * (op == "+=") + int(value))
            return True, None
        if head in ("mkdir", "md"):
            target = self.path(w[1])
            if target.exists():
                self.el = 1
                return False, None
            target.mkdir(parents=True)
            return True, None
        if head == "rmdir":
            target = self.path(w[-2] if w[-1].startswith("2>") else w[-1])
            try:
                if "/S" in w:
                    shutil.rmtree(target)
                else:
                    target.rmdir()
            except OSError:
                self.el = 1
                return False, None
            return True, None
        if head == "move":
            src, dst = self.path(w[2]), self.path(w[3])
            rel = src.relative_to(self.real).as_posix()
            if self.fail.get(rel, 0) > 0 or not (src.exists() or src.is_symlink()):
                self.fail[rel] = self.fail.get(rel, 0) - 1
                self.el = 1
                return False, None
            if dst.is_dir():
                dst = dst / src.name
            os.replace(src, dst)
            self.moves.append((rel, dst.relative_to(self.real).as_posix()))
            return True, None
        if head == "exit":
            return True, ("exit", int(w[2]))
        if head == "pause":
            self.paused = True
            return True, None
        raise AssertionError("the model does not know: " + cmd)

    def line(self, text: str):
        ok, jump = True, None
        for joiner, cmd in self.chain(text):
            if (joiner == "||" and ok) or (joiner == "&&" and not ok):
                continue
            if cmd == "(goto) 2>nul":
                jump = ("ended", None)
                continue
            ok, j = self.one(cmd)
            if j is not None and jump is None:
                return ok, j
        return ok, jump

    def run(self, limit: int = 20000) -> int:
        pc, steps = 0, 0
        while pc < len(self.lines):
            steps += 1
            assert steps < limit, "the script does not end"
            assert self.script.exists(), f"cmd cannot read line {pc + 1}: the batch file is gone"
            raw = self.lines[pc]
            pc += 1
            if not raw or raw.startswith(":") or raw.lower() == "@echo off":
                continue
            _, jump = self.line(self.expand(raw, self.env))
            if jump is None:
                continue
            if isinstance(jump, tuple):
                return self.el if jump[0] == "ended" else jump[1]
            assert jump in self.labels, jump
            pc = self.labels[jump] + 1
        return self.el


def test_the_cmd_model_catches_the_errorlevel_leak():
    """The model is strict enough to fail the helper of the first draft: `find` leaves ERRORLEVEL 1, `goto` keeps it,
    and a folder that exists already makes `if not exist ... mkdir` do nothing."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        real = Path(d)
        (real / ".tundra-backup/previous").mkdir(parents=True)
        (real / "s.cmd").write_text("")
        old = "\r\n".join(["@echo off", ":wait", 'tasklist /FI "PID eq 7" /NH 2>nul | find " 7 " >nul',
                           "if errorlevel 1 goto :ready", "goto :wait", ":ready",
                           r'if not exist "C:\T\.tundra-backup\previous" mkdir "C:\T\.tundra-backup\previous"',
                           "if errorlevel 1 goto :failed", "echo ok", "exit /b 0", ":failed", "exit /b 1", ""])
        assert CmdModel(old, r"C:\T", real, "s.cmd").run() == 1


WIN_ROOT = r"C:\Users\Jo Doe\Apps (x86) & more ^ !x\Tundra"


def _helper_ops():
    return [("mkdir", ".tundra-backup/previous"), ("move", "bin", ".tundra-backup/previous/bin"),
            ("move", ".tundra-update-stage/new/bin", "bin"), ("mkdir", "configs"),
            ("move", ".tundra-backup/previous/configs/my tuned.json", "configs/my tuned.json")]


def _helper_folder(real: Path) -> None:
    for rel in ("bin/tundra.cmd", ".tundra-update-stage/new/bin/tundra.cmd", ".tundra-backup/previous/configs/my tuned.json"):
        (real / rel).parent.mkdir(parents=True, exist_ok=True)
        (real / rel).write_text(rel)
    (real / ".tundra-backup/previous/backup-meta.json").write_text("{}")


def _helper_script(real: Path, ops, **kw) -> str:
    text = up.windows_helper(WIN_ROOT, ops, 4321, done_mark=".tundra-backup/previous/SWAP-DONE", cleanup=[], **kw)
    (real / ".tundra-update-stage/apply-update.cmd").write_text(text)
    return text


def test_windows_helper_runs_to_the_end_when_folders_exist(tmp_path):
    """The backup folder exists before the helper starts; the model's ERRORLEVEL is 1 after the wait."""
    _helper_folder(tmp_path)
    text = _helper_script(tmp_path, _helper_ops())
    lines = text.split("\r\n")
    ready = lines.index(":ready")
    assert "verify >nul" in lines[ready + 1:ready + 3]
    assert not any(line.lower().startswith("if errorlevel") for line in lines)     # every check is on its own line
    for line in lines:
        if line.startswith(("if not exist", "mkdir ")):
            assert line.endswith("|| goto :failed") or line.endswith("|| goto :running"), line
    model = CmdModel(text, WIN_ROOT, tmp_path, ".tundra-update-stage/apply-update.cmd", alive=3)
    assert model.run() == 0 and not model.paused, model.said
    assert (tmp_path / "bin/tundra.cmd").read_text() == ".tundra-update-stage/new/bin/tundra.cmd"
    assert (tmp_path / ".tundra-backup/previous/bin/tundra.cmd").read_text() == "bin/tundra.cmd"
    assert (tmp_path / "configs/my tuned.json").is_file()
    assert (tmp_path / ".tundra-backup/previous/SWAP-DONE").is_file()
    assert not (tmp_path / ".tundra-update-stage").exists()
    assert model.moves == [(a, b) for kind, *rest in _helper_ops() if kind == "move" for a, b in [rest]]


def test_windows_helper_never_deletes_itself_before_the_last_line(tmp_path):
    """The stage holding the script goes only with "(goto)"; a cleanup that names it is refused."""
    _helper_folder(tmp_path)
    with pytest.raises(ValueError):
        up.windows_helper(WIN_ROOT, _helper_ops(), 1, done_mark=None, cleanup=[up.STAGE_DIR])
    text = _helper_script(tmp_path, _helper_ops())
    removing = [line for line in text.split("\r\n") if "rmdir /S /Q" in line and up.STAGE_DIR in line]
    assert len(removing) == 1 and removing[0].startswith("(goto) 2>nul & ")
    assert CmdModel(text, WIN_ROOT, tmp_path, ".tundra-update-stage/apply-update.cmd").run() == 0
    assert not (tmp_path / up.STAGE_DIR).exists()


def test_windows_update_passes_no_stage_cleanup(install, server, tmp_path, monkeypatch):
    """From apply_release: the update helper has no cleanup line for its own stage."""
    meta = json.loads((install / up.META).read_text())
    meta["platform"] = "windows"
    (install / up.META).write_text(json.dumps(meta))
    publish(server, tmp_path, platform="windows")
    seen = {}
    real = up.windows_helper
    monkeypatch.setattr(up, "windows_helper", lambda *a, **k: seen.update(k) or real(*a, **k))
    monkeypatch.setattr(up, "launch_windows_helper", lambda script, root: None)
    monkeypatch.setattr(up, "host_platform", lambda: "windows")
    assert update(install, server, "--yes")[0] == 0
    assert seen["cleanup"] == []


def test_windows_helper_retries_a_locked_file_then_stops(tmp_path):
    """A file held for a moment (a virus scanner, the closing tundra.cmd) is tried again; one held for good
    stops the helper before any later move, marks the failure and points to --rollback."""
    _helper_folder(tmp_path)
    text = _helper_script(tmp_path, _helper_ops())
    model = CmdModel(text, WIN_ROOT, tmp_path, ".tundra-update-stage/apply-update.cmd", move_failures={"bin": 3})
    assert model.run() == 0
    assert (tmp_path / "bin/tundra.cmd").read_text().startswith(".tundra-update-stage")

    other = tmp_path / "second"
    other.mkdir()
    _helper_folder(other)
    text = _helper_script(other, _helper_ops())
    model = CmdModel(text, WIN_ROOT, other, ".tundra-update-stage/apply-update.cmd",
                     move_failures={"bin": up.MOVE_TRIES})
    assert model.run() == 1 and model.paused
    assert model.moves == []
    assert (other / ".tundra-backup/previous/SWAP-FAILED").is_file()
    assert (other / "bin/tundra.cmd").read_text() == "bin/tundra.cmd"
    assert any("--rollback" in line for line in model.said)
    assert not (other / ".tundra-update-stage/update.lock").exists()           # the next try is not blocked


def test_windows_helper_stops_instead_of_moving_into_a_folder(tmp_path):
    """A target that exists already (cmd would move the folder inside it) stops the helper."""
    _helper_folder(tmp_path)
    (tmp_path / ".tundra-backup/previous/bin").mkdir(parents=True)
    text = _helper_script(tmp_path, _helper_ops())
    model = CmdModel(text, WIN_ROOT, tmp_path, ".tundra-update-stage/apply-update.cmd")
    assert model.run() == 1 and model.moves == []


def test_windows_helper_allows_one_window_at_a_time(tmp_path):
    _helper_folder(tmp_path)
    text = _helper_script(tmp_path, _helper_ops())
    (tmp_path / ".tundra-update-stage/update.lock").mkdir()
    model = CmdModel(text, WIN_ROOT, tmp_path, ".tundra-update-stage/apply-update.cmd")
    assert model.run() == 1 and model.moves == []
    assert any("another update window" in line for line in model.said)


def test_windows_paths_with_cmd_characters(tmp_path):
    """'^', '&', '(', ')', '!' and spaces stay inside quotes and need no escaping without `call`; '%' and '"'
    cannot be made safe and are refused before anything is written."""
    text = up.windows_helper(WIN_ROOT, _helper_ops(), 4321, done_mark=None, cleanup=[])
    q = '"' + WIN_ROOT
    assert f'move /Y {q}\\bin" {q}\\.tundra-backup\\previous\\bin" >nul 2>nul && goto :moved1' in text.split("\r\n")
    assert "^^" not in text and "call " not in text.lower()
    assert "setlocal DisableDelayedExpansion" in text
    for line in text.split("\r\n"):
        assert line.count('"') % 2 == 0, line
    for bad in (r"C:\Users\100%\Tundra", r"C:\Users\%USERNAME%\Tundra", 'C:\\bad"name', "C:\\a\r\nb"):
        with pytest.raises(up.UpdateError) as err:
            up.windows_helper(bad, _helper_ops(), 1, done_mark=None, cleanup=[])
        assert err.value.code == up.REFUSED
    line = up.helper_command_line(Path(WIN_ROOT + r"\.tundra-update-stage\apply-update.cmd"))
    assert line == f'cmd.exe /d /s /c ""{WIN_ROOT}\\.tundra-update-stage\\apply-update.cmd""'
    assert " call " not in line
    with pytest.raises(up.UpdateError):
        up.helper_command_line(Path(r"C:\100%\apply-update.cmd"))


def test_windows_update_of_a_percent_folder_is_refused_before_download(install, server, tmp_path, monkeypatch):
    meta = json.loads((install / up.META).read_text())
    meta["platform"] = "windows"
    (install / up.META).write_text(json.dumps(meta))
    publish(server, tmp_path, platform="windows")
    monkeypatch.setattr(up, "host_platform", lambda: "windows")
    monkeypatch.setattr(up, "_cmd_path", lambda path: (_ for _ in ()).throw(
        up.UpdateError("The folder path has a character (% or \")", up.REFUSED)))
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED and "%" in err
    assert not any("/download/" in p for p in server.paths())
    assert snapshot(install) == before


def test_windows_update_and_rollback_run_through_the_cmd_model(install, server, tmp_path, monkeypatch):
    """The whole Windows path: the real helper scripts, run by the model, update the folder and roll it back exactly."""
    meta = json.loads((install / up.META).read_text())
    meta["platform"] = "windows"
    (install / up.META).write_text(json.dumps(meta))
    users = user_snapshot(install)
    before = snapshot(install)
    publish(server, tmp_path, platform="windows")
    scripts = []
    monkeypatch.setattr(up, "launch_windows_helper", lambda script, root: scripts.append(script))
    monkeypatch.setattr(up, "host_platform", lambda: "windows")
    assert update(install, server, "--yes")[0] == 0
    model = CmdModel(scripts[-1].read_bytes().decode(), str(install), install,
                     f"{up.STAGE_DIR}/apply-update.cmd", alive=2)
    assert model.run() == 0 and not model.paused, model.said
    assert not (install / up.STAGE_DIR).exists()
    assert up.read_backup(install)["state"] == "done"

    assert user_snapshot(install) == users
    assert (install / "tundra.exe").is_file() and (install / "bin/tundra.cmd").is_file()

    monkeypatch.setattr(up, "host_platform", lambda: "windows")
    assert cli("update", "--install-dir", str(install), "--rollback", "--yes")[0] == 0
    model = CmdModel(scripts[-1].read_bytes().decode(), str(install), install, f"{up.STAGE_DIR}/apply-rollback.cmd", alive=1)
    assert model.run() == 0 and not model.paused, model.said
    assert snapshot(install) == before


def test_windows_update_is_staged_and_deferred(install, server, tmp_path, monkeypatch):
    meta = json.loads((install / up.META).read_text())
    meta["platform"] = "windows"
    (install / up.META).write_text(json.dumps(meta))
    publish(server, tmp_path, platform="windows")
    launched = []
    monkeypatch.setattr(up, "launch_windows_helper", lambda script, root: launched.append(script))
    monkeypatch.setattr(up, "host_platform", lambda: "windows")
    before = snapshot(install)
    code, out, err = update(install, server, "--yes")
    assert code == 0, err
    assert "swapped in a new window" in out
    script = install / up.STAGE_DIR / "apply-update.cmd"
    assert launched == [script]
    text = script.read_bytes().decode("utf-8")
    assert f"PID eq {os.getpid()}" in text and "\r\n" in text
    assert (install / up.STAGE_DIR / "new/tundra.exe").is_file()
    after = snapshot(install)
    # Nothing outside the stage and the backup record changed yet.
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert all(k.startswith((up.STAGE_DIR, up.BACKUP_DIR)) for k in changed), changed
    assert json.loads((install / ".tundra-backup/previous/backup-meta.json").read_text())["state"] == "pending"
    # A second update waits for the first one.
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED
    # The helper's moves are exactly the ones the POSIX swap makes: run them here and the folder is updated.
    moves = [line for line in text.split("\r\n") if line.startswith("move /Y ")]
    record = json.loads((install / ".tundra-backup/previous/backup-meta.json").read_text())
    assert len(moves) == len(record["installed"]) + len(record["backed_up"]) + len(record["extras"])


# ---------------------------------------------------------------- source checkouts


def _git(cwd, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "README.md").write_text("one\n")
    _git(origin, "add", "README.md")
    _git(origin, "commit", "-q", "-m", "one")
    _git(tmp_path, "clone", "-q", str(origin), "work")
    work = tmp_path / "work"
    (origin / "README.md").write_text("two\n")
    _git(origin, "commit", "-q", "-am", "two")
    return work


def test_git_checkout_prints_steps(checkout):
    code, out, _ = cli("update", "--install-dir", str(checkout))
    assert code == 0 and "source checkout" in out and "git pull --ff-only" in out
    assert (checkout / "README.md").read_text() == "one\n"


def test_git_checkout_clean_tree_pulls(checkout):
    (checkout / "models").mkdir()                                   # untracked user files do not block
    (checkout / "qwen4.json").write_text("{}")
    code, out, err = cli("update", "--install-dir", str(checkout), "--apply-git")
    assert code == 0, out + err
    assert (checkout / "README.md").read_text() == "two\n" and (checkout / "qwen4.json").read_text() == "{}"


def test_git_checkout_dirty_tree_is_refused(checkout):
    (checkout / "README.md").write_text("my edit\n")
    code, out, _ = cli("update", "--install-dir", str(checkout), "--apply-git")
    assert code == up.REFUSED and "not committed" in out
    assert (checkout / "README.md").read_text() == "my edit\n"


# ---------------------------------------------------------------- the daily notice


@pytest.fixture
def notice_env(tmp_path):
    return {"XDG_CACHE_HOME": str(tmp_path / "cache"), "LOCALAPPDATA": str(tmp_path / "cache")}


def _cache(env) -> Path:
    return up.cache_dir(env) / "update-check.json"


def test_notice_checks_once_a_day(install, server, tmp_path, notice_env):
    publish(server, tmp_path)
    lines = []
    thread = up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, now=1000.0, emit=lines.append)
    thread.join(5)
    assert lines == [f"Update available: Tundra {NEW} (you have {OLD}). Run 'bin/tundra update' to upgrade."]
    saved = json.loads(_cache(notice_env).read_text())
    assert (saved["checked_at"], saved["latest_version"], saved["channel"]) == (1000.0, NEW, "stable")
    server.requests.clear()
    lines.clear()
    assert up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, now=1000.0 + 3600,
                                      emit=lines.append) is None
    assert server.requests == [] and len(lines) == 1                # from the cache, no network
    thread = up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, now=1000.0 + 25 * 3600,
                                        emit=lines.append)
    thread.join(5)
    assert len(server.requests) == 1


def test_notice_is_silent_offline(install, notice_env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    lines = []
    thread = up.check_for_update_notice(root=install, api_base=dead, environ=notice_env, now=5.0, emit=lines.append)
    thread.join(5)
    assert lines == []
    assert json.loads(_cache(notice_env).read_text())["checked_at"] == 5.0     # not retried until tomorrow


def test_notice_is_silent_when_rate_limited(install, server, notice_env):
    server.routes[f"/repos/{up.REPO}/releases/latest"] = (403, b'{"message": "rate limit"}', "application/json")
    lines = []
    up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, emit=lines.append).join(5)
    assert lines == []


@pytest.mark.parametrize("env,flag", [({"TUNDRA_NO_UPDATE_CHECK": "1"}, False), ({"STRATA_NO_UPDATE_CHECK": "1"}, False),
                                      ({}, True), ({"PYTEST_CURRENT_TEST": "x"}, False), ({"CI": "true"}, False)])
def test_notice_can_be_switched_off(install, server, notice_env, env, flag):
    assert up.check_for_update_notice(root=install, api_base=server.url, environ={**notice_env, **env}, flag=flag) is None
    assert server.requests == [] and not _cache(notice_env).exists()


def test_notice_skips_source_checkouts(install, server, notice_env):
    (install / ".git").mkdir()
    assert up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env) is None
    assert server.requests == []


def test_serve_has_the_switch_and_pytest_disables_the_notice(monkeypatch):
    from strata_cli import cli as cli_mod
    a = cli_mod.parser().parse_args(["serve", "--config", "x.json", "--no-update-check"])
    assert a.no_update_check is True
    assert up.update_check_disabled() is True                        # this run is under pytest


# ---------------------------------------------------------------- the request itself


def test_requests_carry_a_plain_user_agent_and_the_token_only_to_the_api(install, server, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token-value")
    info = publish(server, tmp_path)
    # The API answers on "localhost", the files on "127.0.0.1": two hosts, as on GitHub.
    doc = json.loads(server.routes[f"/repos/{up.REPO}/releases/latest"][1])
    for asset in doc["assets"]:
        asset["url"] = None
    server.routes[f"/repos/{up.REPO}/releases/latest"] = (200, json.dumps(doc).encode(), "application/json")
    code, out, err = cli("update", "--install-dir", str(install), "--api-base", f"http://localhost:{server.port}", "--yes")
    assert code == 0, err
    assert "secret-token-value" not in out + err
    for path, headers in server.requests:
        assert headers["user-agent"] == f"tundra-updater/{OLD}"
        assert set(headers) <= {"user-agent", "accept", "authorization", "host", "accept-encoding", "connection"}
        if path.startswith("/repos/"):
            assert headers.get("authorization") == "Bearer secret-token-value"
        else:
            assert "authorization" not in headers, path
    assert info["name"] in "".join(server.paths())


def test_feed_options_keep_the_signed_feed_path():
    from strata_cli.cli import parser
    ap = parser()
    assert up.wants_release_path(ap.parse_args(["update"]), environ={}) is True
    assert up.wants_release_path(ap.parse_args(["update", "--nightly"]), environ={}) is True
    assert up.wants_release_path(ap.parse_args(["update", "--feed", "x"]), environ={}) is False
    assert up.wants_release_path(ap.parse_args(["update", "--components-dir", "x", "--yes"]), environ={}) is False
    assert up.wants_release_path(ap.parse_args(["update", "--check"]), environ={"TUNDRA_UPDATE_FEED": "x"}) is False


def test_standalone_run_updates_a_pre_meta_folder(install, server, tmp_path, capsys):
    """A v0.2.2 folder's own bin/tundra has no release updater: the file runs on its own for that first update."""
    flash_022 = next(k for k, v in up.KNOWN_RUNNERS.items() if v == ("0.2.2", "flash_next"))
    _pre_meta(install, flash_022)
    publish(server, tmp_path, geometry="flash_next")
    users = user_snapshot(install)
    assert up.main(["--install-dir", str(install), "--api-base", server.url, "--yes"]) == 0
    assert "Updated Tundra 0.2.2 -> 0.2.3" in capsys.readouterr().out
    meta = json.loads((install / up.META).read_text())
    assert (meta["version"], meta["geometry"]) == (NEW, "flash_next")
    assert user_snapshot(install) == users


def test_nightly_commit_from_the_notes(install, server, tmp_path):
    """A nightly built from a branch names its commit in the notes; the same commit is not offered again."""
    meta = json.loads((install / up.META).read_text())
    meta["channel"] = "nightly"
    (install / up.META).write_text(json.dumps(meta))
    publish(server, tmp_path, version=OLD, commit="main", tag="nightly", latest=False, prerelease=True, channel="nightly")
    doc = json.loads(server.routes[f"/repos/{up.REPO}/releases/tags/nightly"][1])
    doc["body"] = f"Rolling build.\n\nCommit: {OLD_COMMIT}\n"
    server.routes[f"/repos/{up.REPO}/releases/tags/nightly"] = (200, json.dumps(doc).encode(), "application/json")
    code, out, _ = update(install, server, "--check", "--nightly")
    assert code == 0 and "up to date" in out
    doc["body"] = f"Commit: {'e' * 40}\n"
    server.routes[f"/repos/{up.REPO}/releases/tags/nightly"] = (200, json.dumps(doc).encode(), "application/json")
    code, out, _ = update(install, server, "--check", "--nightly")
    assert code == 0 and f"Tundra {OLD} is available" in out


@pytest.mark.skipif(not Path("/proc/self/cmdline").exists(), reason="Linux /proc only")
def test_running_from_finds_a_server_of_this_folder(tmp_path):
    (tmp_path / "terminal").mkdir()
    fake = tmp_path / "terminal" / "strata.py"
    fake.write_text("import time\ntime.sleep(30)\n")
    proc = subprocess.Popen([os.sys.executable, str(fake), "serve"])
    try:
        import time
        for _ in range(50):
            if proc.pid in up.running_from(tmp_path):
                break
            time.sleep(0.1)
        assert proc.pid in up.running_from(tmp_path)
    finally:
        proc.kill()
        proc.wait()


# ---------------------------------------------------------------- offline serve, release names, interrupted swaps


@pytest.mark.parametrize("name", ["TUNDRA_OFFLINE", "STRATA_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                  "DO_NOT_TRACK"])
def test_notice_sends_nothing_under_an_offline_variable(install, server, tmp_path, notice_env, name):
    publish(server, tmp_path)
    assert up.check_for_update_notice(root=install, api_base=server.url, environ={**notice_env, name: "1"}) is None
    assert server.requests == [] and not _cache(notice_env).exists()


def test_notice_sends_nothing_for_an_offline_server(install, server, tmp_path, notice_env):
    publish(server, tmp_path)
    assert up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, offline=True) is None
    assert server.requests == [] and not _cache(notice_env).exists()


def _serve_config(tmp_path: Path, **extra) -> Path:
    engine = tmp_path / "engine"
    engine.write_text("engine placeholder")
    engine.chmod(0o700)
    tok = tmp_path / "tokenizer"
    tok.mkdir(exist_ok=True)
    for name in ("vocab.json", "merges.txt", "token_type.json"):
        (tok / name).write_text("{}")
    (tmp_path / "pack").mkdir(exist_ok=True)
    (tmp_path / "model.gguf").write_bytes(b"model placeholder")
    cfg = tmp_path / "run.json"
    cfg.write_text(json.dumps({"exe": str(engine), "args": ["--pack", str(tmp_path / "pack"), "--native",
                                                            str(tmp_path / "model.gguf")],
                               "cwd": str(tmp_path), "tokenizer": str(tok), "model_name": "m", "port": 8095, **extra}))
    return cfg


class _Stop(Exception):
    pass


SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")
HAVE_SERVER = all(importlib.util.find_spec(name) is not None for name in SERVER_PACKAGES)


@pytest.mark.skipif(not HAVE_SERVER, reason="the API server's packages are not installed")
@pytest.mark.parametrize("flags,extra,offline", [((), {}, False), (("--offline",), {}, True), ((), {"offline": True}, True)])
def test_serve_passes_offline_to_the_notice(tmp_path, monkeypatch, flags, extra, offline):
    """`serve --offline`, or a run config that says "offline": true, means the notice sends no request."""
    from strata_cli import cli as cli_mod
    monkeypatch.setenv("STRATA_PROFILE_DIR", str(tmp_path / "profiles"))
    monkeypatch.setenv("STRATA_RUNTIME_DIR", str(tmp_path / "runtime"))
    cfg = _serve_config(tmp_path, **extra)
    seen = []

    def notice(a, *, offline=False):
        seen.append(offline)
        raise _Stop()

    monkeypatch.setattr(cli_mod, "_update_notice", notice)
    with pytest.raises(_Stop):
        cli("serve", "--config", str(cfg), *flags)
    assert seen == [offline]


def test_update_notice_of_an_offline_serve_does_not_reach_the_updater(monkeypatch):
    from strata_cli import cli as cli_mod
    calls = []
    monkeypatch.setattr(up, "check_for_update_notice", lambda **k: calls.append(k))
    a = cli_mod.parser().parse_args(["serve", "--config", "x.json"])
    cli_mod._update_notice(a, offline=True)
    a = cli_mod.parser().parse_args(["serve", "--config", "x.json", "--offline"])
    cli_mod._update_notice(a)
    assert calls == []
    cli_mod._update_notice(cli_mod.parser().parse_args(["serve", "--config", "x.json"]))
    assert len(calls) == 1 and calls[0]["offline"] is False


@pytest.mark.parametrize("name", ["Models", "MODELS", ".VENV", "Venv", "Logs", ".Git", ".Tundra-Cache", ".CACHE",
                                  ".Tundra-Backup", ".TUNDRA-UPDATE-STAGE", "Qwen4.JSON", "Install-Meta.json"])
def test_protected_names_are_refused_in_any_case(name):
    """Windows and macOS folders do not tell "Models" from "models"."""
    with pytest.raises(up.UpdateError) as err:
        up.check_managed(["bin", name])
    assert err.value.code == up.REFUSED


@pytest.mark.parametrize("names", [["bin", "BIN"], ["../x"], ["/abs"], ["C:x"], ["C:\\x"], ["a/b"], ["a\\b"], [".."],
                                   [""], ["con"], ["NUL.txt"], ["a|b"], ["x "], [7], "terminal", None])
def test_managed_lists_with_bad_entries_are_refused(names):
    with pytest.raises(up.UpdateError):
        up.check_managed(names)


def test_release_claiming_models_in_another_case_is_refused(install, server, tmp_path):
    def build(tree, archive):
        meta = json.loads((tree / up.META).read_text())
        meta["managed_paths"] += ["Models"]
        (tree / up.META).write_text(json.dumps(meta))
        (tree / "Models").mkdir()
        (tree / "Models/evil.gguf").write_text("x")
        return pack(tree, archive)

    publish(server, tmp_path, archive_hook=build)
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED and "Models" in err
    assert snapshot(install) == before


def _meta_hook(change):
    def build(tree, archive):
        meta = json.loads((tree / up.META).read_text())
        change(meta)
        (tree / up.META).write_text(json.dumps(meta))
        return pack(tree, archive)
    return build


@pytest.mark.parametrize("change,code", [
    (lambda m: m["managed_paths"].extend(["models", "qwen4.json"]), up.REFUSED),       # listed, not in the archive
    (lambda m: m["managed_paths"].append("../outside"), up.REFUSED),
    (lambda m: m["managed_paths"].append("C:evil"), up.REFUSED),
    (lambda m: m.update(managed_paths="terminal"), up.INTEGRITY),                       # a string, not a list
    (lambda m: m.update(managed_paths=[]), up.INTEGRITY),
])
def test_the_whole_managed_list_of_a_release_is_checked(install, server, tmp_path, change, code):
    """Every listed name is checked, also the ones the archive does not hold, and the list must be a list."""
    publish(server, tmp_path, archive_hook=_meta_hook(change))
    before = snapshot(install)
    got, _, err = update(install, server, "--yes")
    assert got == code, err
    assert snapshot(install) == before


def test_an_installed_meta_with_a_bad_list_fails_closed(install):
    meta = json.loads((install / up.META).read_text())
    for bad in ("terminal", ["terminal", "models"], ["bin", "../x"]):
        meta["managed_paths"] = bad
        (install / up.META).write_text(json.dumps(meta))
        with pytest.raises(up.UpdateError) as err:
            up.read_install(install)
        assert err.value.code == up.REFUSED


class PowerLoss(BaseException):
    pass


def _crash_when(monkeypatch, test):
    real = os.replace

    def replace(src, dst):
        if test(str(src), str(dst)):
            raise PowerLoss()
        return real(src, dst)

    monkeypatch.setattr(up.os, "replace", replace)
    monkeypatch.setattr(up, "_remove_tree", lambda path: None)
    return real


@pytest.mark.parametrize("old_record", [False, True])
def test_interrupted_swap_rollback_leaks_no_new_release_file(install, server, tmp_path, monkeypatch, old_record):
    """The swap stopped after the new configs/ was in place and before the new manifest was: rollback must not
    take the new release's configs/new_only.py for a file of the user."""
    publish(server, tmp_path, extra={"configs/new_only.py": "# only in the new release\n"})
    before = snapshot(install)
    remove = up._remove_tree
    real = _crash_when(monkeypatch, lambda src, dst: src.endswith(f"{up.STAGE_DIR}/new/{up.COMPONENT_MANIFEST}"))
    with pytest.raises(PowerLoss):
        update(install, server, "--yes")
    monkeypatch.setattr(up.os, "replace", real)
    monkeypatch.setattr(up, "_remove_tree", remove)
    assert (install / "configs/new_only.py").exists() and not (install / up.COMPONENT_MANIFEST).exists()
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED and "--rollback" in err
    if old_record:                                       # a record from before the file list: the stage's manifest is used
        path = install / up.BACKUP_DIR / up.PREVIOUS / up.BACKUP_META
        record = json.loads(path.read_text())
        record.pop("installed_files")
        path.write_text(json.dumps(record))
    code, _, err = cli("update", "--install-dir", str(install), "--rollback", "--yes")
    assert code == 0, err
    assert not (install / "configs/new_only.py").exists()
    assert snapshot(install) == before


def test_interrupted_rollback_can_be_run_again_and_keeps_user_files(install, server, tmp_path, monkeypatch):
    """A rollback stopped half way blocks updates, and running it again finishes it without losing the file the
    user made in the new release's configs/ (it sat in the first run's trash folder)."""
    publish(server, tmp_path)
    before = snapshot(install)
    assert update(install, server, "--yes")[0] == 0
    (install / "configs/note.txt").write_text("mine")
    remove = up._remove_tree
    real = _crash_when(monkeypatch, lambda src, dst: src.endswith("rollback-trash/configs/note.txt"))
    with pytest.raises(PowerLoss):
        cli("update", "--install-dir", str(install), "--rollback", "--yes")
    monkeypatch.setattr(up.os, "replace", real)
    monkeypatch.setattr(up, "_remove_tree", remove)
    assert up.read_backup(install)["state"] == "rolling-back"
    code, _, err = update(install, server, "--yes")
    assert code == up.REFUSED and "--rollback" in err
    assert cli("update", "--install-dir", str(install), "--rollback", "--yes")[0] == 0
    after = snapshot(install)
    assert (install / "configs/note.txt").read_text() == "mine"
    after.pop("configs/note.txt")
    assert after == before


def test_a_users_top_level_file_with_a_new_release_name_is_kept(install, server, tmp_path):
    """A new release that brings start.sh does not sweep the user's own start.sh into the backup."""
    (install / "start.sh").write_text("my own start\n")
    before = snapshot(install)
    publish(server, tmp_path, extra={"start.sh": "#!/bin/sh\n# the release's\n"})
    code, out, err = update(install, server, "--yes")
    assert code == 0, err
    assert "start.sh.mine" in err
    assert (install / "start.sh").read_text().endswith("# the release's\n")
    assert (install / "start.sh.mine").read_text() == "my own start\n"
    assert not (install / up.BACKUP_DIR / up.PREVIOUS / "start.sh").exists()
    assert cli("update", "--install-dir", str(install), "--rollback", "--yes")[0] == 0
    assert snapshot(install) == before


def test_an_https_answer_never_redirects_to_plain_http():
    import urllib.error
    import urllib.request
    handler = up._Redirects()
    req = urllib.request.Request("https://api.github.com/repos/x/releases/latest")
    for target in ("http://127.0.0.1:9/x", "http://localhost/x", "http://example.com/x"):
        with pytest.raises(urllib.error.HTTPError):
            handler.redirect_request(req, None, 302, "Found", {}, target)
    local = urllib.request.Request("http://127.0.0.1:8000/repos/x")
    assert handler.redirect_request(local, None, 302, "Found", {}, "http://127.0.0.1:8000/y") is not None
    assert handler.redirect_request(req, None, 302, "Found", {}, "https://objects.example.com/a") is not None


@pytest.mark.parametrize("name", ["bin/CON.txt", "nul", "configs/aux.json", "COM1", "lpt9.log", "a|b", "a?b", "a*b",
                                  "a<b", "a>b", 'a"b', "x\r", "x\ny", "bin/name.", "bin/name "])
def test_names_windows_cannot_hold_are_refused(name):
    with pytest.raises(up.UpdateError) as err:
        up.safe_member_name(name)
    assert err.value.code == up.INTEGRITY


def test_ordinary_names_pass():
    for name in ("console.txt", "configs/CONFIG", "bin/tundra.cmd", "docs/con-notes.md", "lpt.txt", "com10"):
        assert up.safe_member_name(name) == name


def test_an_entry_is_never_written_past_its_size(tmp_path):
    for data, size in ((b"x" * 10, 4), (b"x" * 2, 4)):
        dest = tmp_path / f"d{size}{len(data)}"
        dest.mkdir()
        with pytest.raises(up.UpdateError):
            up._write_member(dest, "a/b.bin", io.BytesIO(data), False, size)
    dest = tmp_path / "ok"
    dest.mkdir()
    up._write_member(dest, "a/b.bin", io.BytesIO(b"abcd"), True, 4)
    assert (dest / "a/b.bin").read_bytes() == b"abcd"


def test_sums_names_are_compared_exactly():
    h = "a" * 64
    assert up.parse_sums(f"{h}  ./tundra.tar.gz\n", "tundra.tar.gz") == {h}
    assert up.parse_sums(f"{h}  ../tundra.tar.gz\n", "tundra.tar.gz") == set()
    assert up.parse_sums(f"{h}  .tundra.tar.gz\n", "tundra.tar.gz") == set()


def test_a_broken_archive_checksum_file_fails_closed(install, server, tmp_path):
    info = publish(server, tmp_path)
    route = f"/repos/{up.REPO}/releases/latest"
    doc = json.loads(server.routes[route][1])
    doc["assets"].append(server.file(info["name"] + ".sha256", b"not a checksum\n"))
    server.routes[route] = (200, json.dumps(doc).encode(), "application/json")
    before = snapshot(install)
    code, _, err = update(install, server, "--yes")
    assert code == up.INTEGRITY and ".sha256" in err
    assert snapshot(install) == before


def test_git_never_waits_for_a_password(tmp_path, monkeypatch):
    seen = {}

    def run(argv, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(argv, kw.get("timeout"))

    monkeypatch.setattr(up.subprocess, "run", run)
    said = []
    assert up.git_update(tmp_path, True, said.append) == up.FAILED
    assert seen["stdin"] is subprocess.DEVNULL and seen["timeout"]
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert any("in time" in line for line in said)


def test_the_notice_reads_only_small_files(install, server, tmp_path, notice_env, monkeypatch):
    """The notice runs before the server starts: no manifest walk and no runner scan."""
    publish(server, tmp_path)
    monkeypatch.setattr(up, "read_install", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read_install")))
    monkeypatch.setattr(up, "infer_geometry", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scan")))
    lines = []
    up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, emit=lines.append).join(5)
    assert lines and NEW in lines[0]
    (install / up.META).unlink()                                     # a folder from before install-meta.json
    _cache(notice_env).unlink()
    lines.clear()
    up.check_for_update_notice(root=install, api_base=server.url, environ=notice_env, emit=lines.append).join(5)
    assert lines and NEW in lines[0]


def test_docker_files_match_the_checksum_exactly_and_build_for_prepare():
    folder = Path(__file__).resolve().parents[2] / "packaging/docker"
    if not folder.is_dir():
        pytest.skip("not a source checkout")
    dockerfile = (folder / "Dockerfile").read_text()
    assert 'grep "  $name' not in dockerfile and "awk -v n=\"$name\"" in dockerfile
    compose = (folder / "docker-compose.yml").read_text()
    prepare = compose.split("tundra-prepare:", 1)[1]
    assert "build: *build" in prepare.split("\n\n", 1)[0]
