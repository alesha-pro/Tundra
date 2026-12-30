# SPDX-License-Identifier: MIT
"""`tundra update`: move a Tundra release folder to a newer release, or back to the previous one.

    tundra update                    the newest stable release for this folder's build (asks first)
    tundra update --nightly          the rolling nightly pre-release instead (same as --channel nightly)
    tundra update --tag v0.2.3       one release by its tag
    tundra update --check            say what is installed, what is newest and its highlights; change nothing
    tundra update --dry-run          download and verify the release and list what would change; change nothing
    tundra update --rollback         put back the version the last update replaced
    tundra update --geometry NAME    q4_lite or flash_next, for a folder from before install-meta.json

Only the release's own files are replaced: the top-level paths the release lists in install-meta.json (bin, terminal, configs,
the engine programs, licenses and so on). Models, profiles (*.json in the folder), .venv, caches, logs and any other file
of the user stay exactly as they are, also inside a replaced folder. The replaced files are kept in .tundra-backup/previous
until the next update, so one rollback is always possible.

Every archive is checked against the release's SHA-256 list before anything is unpacked, and an archive whose entries could
write outside the staging folder is refused. Any failure leaves the folder as it was.

Standard library only: this runs before the server's packages are importable, and from a folder that is being replaced.
"""

from __future__ import annotations

import sys
if sys.platform == "win32":
    # The same guard as strata.py: platform.machine() would otherwise load CPython's WMI helper (see strata.py).
    sys.modules["_wmi"] = None

import argparse
import datetime as dt
import hashlib
import json
import os
import platform as _platform
import re
import shutil
import stat
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

REPO = "alesha-pro/Tundra"
API_BASE = "https://api.github.com"
META = "install-meta.json"
COMPONENT_MANIFEST = "engine-component.json"
BACKUP_DIR = ".tundra-backup"
PREVIOUS = "previous"
BACKUP_META = "backup-meta.json"
STAGE_DIR = ".tundra-update-stage"
DONE_MARK = "SWAP-DONE"
FAILED_MARK = "SWAP-FAILED"
CHANNELS = ("stable", "nightly")
GEOMETRIES = ("q4_lite", "flash_next")
NIGHTLY_TAG = "nightly"
DEFAULT_CUDA = "cuda12.8"
DEFAULT_ARCH = "x86_64"

#: Top-level names an update never moves, whatever a release lists.
PROTECTED = frozenset({
    "models", ".venv", "venv", ".tundra-cache", ".cache", "logs", ".git",
    BACKUP_DIR, STAGE_DIR,
})
#: The only top-level JSON files a release may own. Every other *.json in the folder is a user's profile.
OWNED_JSON = frozenset({META, COMPONENT_MANIFEST})
#: Generated next to the sources; never carried from an old folder into a new one.
GENERATED = ("__pycache__",)

CHECK_INTERVAL = 24 * 3600
CHECK_TIMEOUT = 2.0
MAX_JSON = 16 << 20
MAX_SUMS = 1 << 20
MAX_ARCHIVE = 8 << 30
MAX_UNPACKED = 32 << 30

# Exit codes.
OK, FAILED, USAGE, NOT_FOUND, INTEGRITY, REFUSED, NETWORK = 0, 1, 2, 3, 4, 5, 6

ASSET = re.compile(
    r"^tundra-(?P<version>[0-9][0-9A-Za-z.+]*)"
    r"(?:-(?P<geo1>q4_lite|flash_next|sm86))?"
    r"-(?P<platform>linux|windows)-(?P<arch>x86_64)-(?P<cuda>cuda[0-9]+(?:\.[0-9]+)?)"
    r"(?:-(?P<geo2>q4_lite|flash_next|sm86))?"
    r"\.(?P<ext>tar\.gz|zip)$"
)
SUM_LINE = re.compile(r"^([0-9a-fA-F]{64})(?:\s+\*?(\S.*?))?\s*$")


class UpdateError(Exception):
    def __init__(self, message: str, code: int = FAILED):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- the installed folder


def default_root() -> Path:
    """The folder this file runs from: <root>/terminal/strata_cli/updater.py."""
    return Path(__file__).resolve().parents[2]


def is_git_checkout(root: Path) -> bool:
    return (root / ".git").exists()


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def host_platform() -> str:
    return "windows" if sys.platform.startswith(("win", "cygwin")) else "linux"


def host_arch() -> str:
    machine = (_platform.machine() or "").lower()
    return DEFAULT_ARCH if machine in ("", "x86_64", "amd64", "x64") else machine


def product_version(root: Path) -> str | None:
    """The release number of the folder's own files (PRODUCT_VERSION), not the engine build number in terminal/VERSION."""
    try:
        text = (root / "terminal/strata_cli/__init__.py").read_text(encoding="utf-8")
    except OSError:
        text = ""
    m = re.search(r'^PRODUCT_VERSION\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if m:
        return m.group(1)
    for name in ("terminal/strata_control/brand.json", "brand/brand.json"):
        data = _read_json(root / name)
        if data and data.get("version"):
            return str(data["version"])
    return None


#: The `tundra` program of every Linux release from before install-meta.json, by the SHA-256 its own component manifest
#: lists. Both Linux archives of those releases carry the same GPU list, so the program is what tells them apart.
KNOWN_RUNNERS = {
    "9b186606668c74c76bb40ccdc078190bb041bd859db39df8d24784830de4a90e": ("0.1.0", "q4_lite"),
    "a99ef1dc4351cb6abdd84306275b8ac9060826e2839947de6cd50c947973aeb9": ("0.1.0", "flash_next"),
    "4126a0abf8bb4e99b70e968ea774943574c4ab6ec7847d4a95098623a33a2fa5": ("0.2.0", "q4_lite"),
    "8f511ab8ab5847b152a7673975e564f3e1cf50b8545fcf7acad73f5bd0b2d84b": ("0.2.0", "flash_next"),
    "715c06026c1e0efca31083e805076d17968441880cd99ea095ddf88cf7093ac3": ("0.2.1", "q4_lite"),
    "ae90206abef8e7ef487828c196b80c648dfec2b296f18989110962b71d4379ce": ("0.2.1", "flash_next"),
    "67259bf527eb15bd948a36f8eef95da75d4c3cddf991f53f43474717bf15e5b4": ("0.2.2", "q4_lite"),
    "bd3040ae34ad4e5f2ab56a1a64adad87b8608b115c4d97c00dae560d1325268e": ("0.2.2", "flash_next"),
}
#: A message only a q4_lite build of the runner carries (it points Flash-Next users to the other archive).
Q4_LITE_MARK = b"use the flash_next build"


def _contains(path: Path, needle: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            tail = b""
            for chunk in iter(lambda: f.read(8 << 20), b""):
                if needle in tail + chunk:
                    return True
                tail = chunk[-len(needle):]
    except OSError:
        pass
    return False


def infer_geometry(root: Path, manifest: dict | None, platform_name: str) -> tuple[str | None, str]:
    """Which build a folder from before install-meta.json is, and how that was found out."""
    if platform_name == "windows":
        return "q4_lite", "the Windows archive (one build)"
    entry = next((f for f in (manifest or {}).get("files") or [] if isinstance(f, dict) and f.get("path") == "tundra"), None)
    known = KNOWN_RUNNERS.get(str((entry or {}).get("sha256") or "").lower())
    if known:
        return known[1], f"the tundra program of release {known[0]}"
    if _contains(root / "tundra", Q4_LITE_MARK):
        return "q4_lite", "a message only q4_lite builds carry"
    return None, "unknown"


@dataclass
class Install:
    root: Path
    version: str | None
    commit: str | None
    channel: str
    platform: str
    arch: str
    cuda: str
    geometry: str | None
    managed_paths: list[str]
    owned_files: set[str] | None
    inferred: bool
    geometry_source: str = "install-meta.json"

    def describe(self) -> str:
        bits = [self.platform]
        if self.geometry:
            bits.append(self.geometry)
        if self.commit:
            bits.append("commit " + self.commit[:9])
        return f"{self.version or 'unknown'} ({', '.join(bits)})"


def _owned_files(root: Path) -> set[str] | None:
    """Every file the installed release put there, from its component manifest (all release archives have one)."""
    manifest = _read_json(root / COMPONENT_MANIFEST)
    files = (manifest or {}).get("files")
    if not isinstance(files, list):
        return None
    owned = {str(item.get("path")) for item in files if isinstance(item, dict) and item.get("path")}
    return owned | {COMPONENT_MANIFEST, META}


def _top_levels(paths) -> list[str]:
    return sorted({PurePosixPath(p).parts[0] for p in paths if p and PurePosixPath(p).parts})


def read_install(root: Path, *, geometry: str | None = None, platform_name: str | None = None) -> Install:
    """What this folder is. A folder from before install-meta.json (0.2.2 and older) is read from its component manifest,
    terminal/strata_cli and terminal/COMMIT, and the host; --geometry overrides the guess."""
    root = Path(root)
    meta = _read_json(root / META)
    manifest = _read_json(root / COMPONENT_MANIFEST)
    owned = _owned_files(root)
    if meta is not None and meta.get("product") == "tundra":
        geo = geometry or meta.get("geometry")
        raw = meta.get("managed_paths")
        if not isinstance(raw, list):
            raise UpdateError(f"{root / META} has no valid managed_paths list, so it is not clear which "
                              "files are the release's. Nothing was changed; reinstall the release from its archive.", REFUSED)
        managed = check_managed(raw)
        return Install(root=root, version=meta.get("version") or product_version(root), commit=meta.get("commit"),
                       channel=meta.get("channel") if meta.get("channel") in CHANNELS else "stable",
                       platform=meta.get("platform") or platform_name or host_platform(), arch=meta.get("arch") or DEFAULT_ARCH,
                       cuda=meta.get("cuda") or DEFAULT_CUDA, geometry=geo, managed_paths=managed, owned_files=owned,
                       inferred=False, geometry_source="--geometry" if geometry else "install-meta.json")
    plat, arch = platform_name or host_platform(), host_arch()
    if manifest and str(manifest.get("platform", "")).startswith(("linux-", "windows-")):
        named, arch = str(manifest["platform"]).split("-", 1)    # "linux-x86_64": the archive's own system
        plat = platform_name or named
    guessed, how = infer_geometry(root, manifest, plat) if not geometry else (None, "")
    try:
        commit = (root / "terminal/COMMIT").read_text(encoding="utf-8").strip() or None
    except OSError:
        commit = (manifest or {}).get("build_id")
    managed = _top_levels(owned) if owned else []
    return Install(root=root, version=product_version(root), commit=commit, channel="stable", platform=plat,
                   arch=arch, cuda=DEFAULT_CUDA, geometry=geometry or guessed, managed_paths=managed, owned_files=owned,
                   inferred=True, geometry_source="--geometry" if geometry else how)


def looks_like_release(root: Path) -> bool:
    return (root / "terminal/strata.py").is_file() and ((root / META).is_file() or (root / COMPONENT_MANIFEST).is_file())


# ---------------------------------------------------------------- versions


def version_key(text: str | None) -> tuple | None:
    m = re.match(r"^v?([0-9]+(?:\.[0-9]+)*)", text or "")
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def is_newer(latest: str | None, current: str | None, *, channel: str = "stable",
             latest_commit: str | None = None, current_commit: str | None = None) -> bool:
    a, b = version_key(latest), version_key(current)
    if a is None:
        return False
    if b is None:
        return True
    if a != b:
        return a > b
    if channel == "nightly" and latest_commit and current_commit:
        return latest_commit.lower() != current_commit.lower()
    return False


# ---------------------------------------------------------------- network


def _token(environ=None) -> str | None:
    environ = os.environ if environ is None else environ
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        value = (environ.get(name) or "").strip()
        if value:
            return value
    return None


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _is_loopback_http(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme == "http" and (parts.hostname or "") in LOOPBACK


def _allowed_url(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return True
    return _is_loopback_http(url)


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to https, and never carry the token to another host. Plain http on this machine (a local
    test mirror) is followed only from plain http on this machine: an https answer never sends us to http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        down = urllib.parse.urlsplit(newurl).scheme != "https" and not _is_loopback_http(req.full_url)
        if not _allowed_url(newurl) or down:
            raise urllib.error.HTTPError(newurl, code, "redirect to an address that is not https", headers, fp)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            for name in list(new.headers):
                if name.lower() == "authorization":
                    del new.headers[name]
            new.unredirected_hdrs.pop("Authorization", None)
        return new


@dataclass
class Http:
    user_agent: str
    token: str | None = None
    api_host: str | None = None
    timeout: float = 30.0

    def open(self, url: str, *, accept: str | None = None, timeout: float | None = None):
        if not _allowed_url(url):
            raise UpdateError(f"Refusing to download from {url}: only https addresses are used.", REFUSED)
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        if accept:
            req.add_header("Accept", accept)
        if self.token and urllib.parse.urlsplit(url).netloc == self.api_host:
            req.add_unredirected_header("Authorization", "Bearer " + self.token)
        opener = urllib.request.build_opener(_Redirects())
        try:
            return opener.open(req, timeout=self.timeout if timeout is None else timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise UpdateError("not found", NOT_FOUND) from None
            if exc.code in (403, 429):
                raise UpdateError("GitHub refused the request (rate limit). Wait a while, or set GITHUB_TOKEN.", NETWORK) from None
            raise UpdateError(f"the server answered HTTP {exc.code}", NETWORK) from None
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise UpdateError(f"could not reach {urllib.parse.urlsplit(url).netloc} ({reason})", NETWORK) from None

    def read(self, url: str, limit: int, *, accept: str | None = None, timeout: float | None = None) -> bytes:
        with self.open(url, accept=accept, timeout=timeout) as resp:
            data = resp.read(limit + 1)
        if len(data) > limit:
            raise UpdateError(f"{url} is larger than expected", INTEGRITY)
        return data

    def download(self, url: str, dest: Path, *, size: int | None = None, accept: str | None = None, progress=None) -> str:
        """Stream to `dest` and return the SHA-256 of what arrived."""
        digest = hashlib.sha256()
        got = 0
        with self.open(url, accept=accept) as resp, open(dest, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                got += len(chunk)
                if got > MAX_ARCHIVE or (size and got > size):
                    raise UpdateError("the download is larger than the release says", INTEGRITY)
                digest.update(chunk)
                out.write(chunk)
                if progress:
                    progress(got, size)
        if size and got != size:
            raise UpdateError(f"the download stopped early ({got} of {size} bytes)", NETWORK)
        return digest.hexdigest()


def make_http(api_base: str, version: str | None, environ=None, timeout: float = 30.0) -> Http:
    return Http(user_agent=f"tundra-updater/{version or 'unknown'}", token=_token(environ),
                api_host=urllib.parse.urlsplit(api_base).netloc, timeout=timeout)


@dataclass
class Asset:
    name: str
    size: int | None
    browser_url: str
    api_url: str | None

    def url_for(self, http: Http) -> tuple[str, str | None]:
        # With a token, the API address works for private repositories too (it redirects to a signed download).
        if http.token and self.api_url:
            return self.api_url, "application/octet-stream"
        return self.browser_url, None


@dataclass
class Release:
    tag: str
    name: str
    prerelease: bool
    body: str
    commit: str | None
    published: str | None
    url: str | None
    assets: list[Asset] = field(default_factory=list)

    @property
    def version(self) -> str | None:
        if version_key(self.tag):
            return self.tag.lstrip("v")
        for asset in self.assets:
            m = ASSET.match(asset.name)
            if m:
                return m.group("version")
        return None


def release_path(channel: str, tag: str | None, repo: str = REPO) -> str:
    if tag:
        return f"/repos/{repo}/releases/tags/{urllib.parse.quote(tag, safe='')}"
    if channel == "nightly":
        return f"/repos/{repo}/releases/tags/{NIGHTLY_TAG}"
    return f"/repos/{repo}/releases/latest"


def fetch_release(http: Http, api_base: str, channel: str, tag: str | None = None, *, repo: str = REPO,
                  timeout: float | None = None) -> Release:
    url = api_base.rstrip("/") + release_path(channel, tag, repo)
    try:
        raw = http.read(url, MAX_JSON, accept="application/vnd.github+json", timeout=timeout)
    except UpdateError as exc:
        if exc.code == NOT_FOUND:
            what = f"release {tag}" if tag else ("nightly release" if channel == "nightly" else "stable release")
            raise UpdateError(f"There is no {what} of {repo} yet.", NOT_FOUND) from None
        raise
    try:
        doc = json.loads(raw)
    except ValueError:
        raise UpdateError("the release information is not valid JSON", NETWORK) from None
    if not isinstance(doc, dict) or not isinstance(doc.get("assets"), list):
        raise UpdateError("the release information has no file list", NETWORK)
    assets = []
    for item in doc["assets"]:
        if isinstance(item, dict) and item.get("name") and item.get("browser_download_url"):
            assets.append(Asset(name=str(item["name"]), size=item.get("size") if isinstance(item.get("size"), int) else None,
                                browser_url=str(item["browser_download_url"]), api_url=item.get("url")))
    commitish = str(doc.get("target_commitish") or "")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commitish):
        # A nightly built from a branch names its commit in the notes ("Commit: <sha>").
        named = re.search(r"\bcommit\b\W{0,3}([0-9a-fA-F]{40})\b", str(doc.get("body") or ""), re.IGNORECASE)
        commitish = named.group(1) if named else commitish
    return Release(tag=str(doc.get("tag_name") or ""), name=str(doc.get("name") or ""), prerelease=bool(doc.get("prerelease")),
                   body=str(doc.get("body") or ""), commit=commitish if re.fullmatch(r"[0-9a-fA-F]{40}", commitish) else None,
                   published=doc.get("published_at"), url=doc.get("html_url"), assets=assets)


def highlights(body: str) -> list[str]:
    """The bullets under the release notes' `## Highlights` heading."""
    m = re.search(r"^##[ \t]+Highlights[ \t]*\r?\n(.*?)(?=^##[ \t]|\Z)", body or "", re.MULTILINE | re.DOTALL)
    if not m:
        return []
    return [line.rstrip() for line in m.group(1).strip().splitlines() if line.strip()]


# ---------------------------------------------------------------- choosing the archive and its checksum


def _norm_geo(value: str | None) -> str:
    return "q4_lite" if value in (None, "", "sm86", "q4_lite") else value


def match_asset(release: Release, install: Install) -> Asset:
    want_ext = "zip" if install.platform == "windows" else "tar.gz"
    if install.platform == "linux" and install.geometry not in GEOMETRIES:
        raise UpdateError("This folder does not say which build it is. Run the update again with "
                          "--geometry q4_lite (the main archive) or --geometry flash_next (the Flash-Next archive).", USAGE)
    found = []
    for asset in release.assets:
        m = ASSET.match(asset.name)
        if not m or m.group("ext") != want_ext:
            continue
        if (m.group("platform"), m.group("arch"), m.group("cuda")) != (install.platform, install.arch, install.cuda):
            continue
        if _norm_geo(m.group("geo1") or m.group("geo2")) != _norm_geo(install.geometry):
            continue
        found.append(asset)
    if not found:
        what = f"{install.platform} {install.arch} {install.cuda}" + (f" {install.geometry}" if install.platform == "linux" else "")
        raise UpdateError(f"Release {release.tag or '?'} has no archive for this build ({what}). Nothing was changed.", NOT_FOUND)
    if len(found) > 1:
        raise UpdateError(f"Release {release.tag} has more than one archive for this build: "
                          + ", ".join(a.name for a in found) + ". Nothing was changed.", NOT_FOUND)
    return found[0]


def checksum_assets(release: Release, asset: Asset, platform_name: str) -> list[Asset]:
    names = ("SHA256SUMS", f"SHA256SUMS.{platform_name}", f"{asset.name}.sha256")
    by_name = {a.name: a for a in release.assets}
    return [by_name[n] for n in names if n in by_name]


def parse_sums(text: str, asset_name: str, *, single: bool = False) -> set[str]:
    """Hashes for `asset_name` in a SHA256SUMS-style list. A `<asset>.sha256` file may hold the bare hash."""
    found = set()
    for line in text.splitlines():
        m = SUM_LINE.match(line.strip())
        if not m:
            continue
        name = (m.group(2) or "").strip()
        if name == asset_name or name.removeprefix("./") == asset_name or (single and not name):
            found.add(m.group(1).lower())
    return found


def expected_sha256(http: Http, release: Release, asset: Asset, platform_name: str) -> tuple[str, list[str]]:
    sources = checksum_assets(release, asset, platform_name)
    if not sources:
        raise UpdateError(f"Release {release.tag} has no SHA-256 list for {asset.name}, so it cannot be verified. Nothing was changed.",
                          INTEGRITY)
    hashes, used = set(), []
    for src in sources:
        url, accept = src.url_for(http)
        text = http.read(url, MAX_SUMS, accept=accept).decode("utf-8", "replace")
        got = parse_sums(text, asset.name, single=src.name.endswith(".sha256"))
        if not got and src.name == f"{asset.name}.sha256":
            # The archive's own checksum file must name it: a broken one is not quietly passed over for another list.
            raise UpdateError(f"{src.name} in release {release.tag} holds no SHA-256 for {asset.name}. Nothing was changed.",
                              INTEGRITY)
        if got:
            used.append(src.name)
        hashes |= got
    if not hashes:
        raise UpdateError(f"The SHA-256 lists of release {release.tag} do not name {asset.name}. Nothing was changed.", INTEGRITY)
    if len(hashes) > 1:
        raise UpdateError(f"The SHA-256 lists of release {release.tag} disagree about {asset.name}. Nothing was changed.", INTEGRITY)
    return hashes.pop(), used


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- safe unpacking


#: Names Windows keeps for devices, with or without an extension ("CON", "nul.txt"), and characters it does not allow.
WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3])(\..*)?$", re.IGNORECASE)
WINDOWS_BAD_CHARS = frozenset('<>:"|?*\\')


def windows_unsafe_part(part: str) -> bool:
    """True for one path component Windows cannot hold, or would read as something else."""
    return (any(c in WINDOWS_BAD_CHARS or ord(c) < 32 for c in part) or part.rstrip(" .") != part
            or bool(WINDOWS_RESERVED.match(part)))


def safe_member_name(name: str) -> str:
    """The relative POSIX path an archive entry may have, or UpdateError for anything that could leave the staging folder."""
    if not name or "\x00" in name or "\\" in name:
        raise UpdateError(f"unsafe path in the archive: {name!r}", INTEGRITY)
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise UpdateError(f"absolute path in the archive: {name!r}", INTEGRITY)
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts and name.strip("/") in ("", "."):
        return ""                                            # the archive's own top folder entry ("./")
    if not parts or any(p == ".." for p in parts):
        raise UpdateError(f"path that leaves the folder in the archive: {name!r}", INTEGRITY)
    if any(windows_unsafe_part(p) for p in parts):
        raise UpdateError(f"path that is unsafe on Windows in the archive: {name!r}", INTEGRITY)
    return "/".join(parts)


def _check_unique(names: list[str]) -> None:
    seen = {}
    for name in names:
        key = name.lower()
        if key in seen and seen[key] != name:
            raise UpdateError(f"the archive has two entries that differ only in case: {name!r}", INTEGRITY)
        if key in seen:
            raise UpdateError(f"the archive has a duplicate entry: {name!r}", INTEGRITY)
        seen[key] = name


def _inside(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _write_member(dest: Path, rel: str, source, executable: bool, size: int) -> None:
    """Write one entry, never more bytes than its header says (an older zipfile or tarfile would trust the stream)."""
    out = dest.joinpath(*rel.split("/"))
    out.parent.mkdir(parents=True, exist_ok=True)
    if not _inside(dest, out.parent) or out.is_symlink():
        raise UpdateError(f"path that leaves the folder in the archive: {rel!r}", INTEGRITY)
    got = 0
    with open(out, "xb") as f:
        while True:
            chunk = source.read(min(1 << 20, size - got + 1))
            if not chunk:
                break
            got += len(chunk)
            if got > size:
                raise UpdateError(f"an entry in the archive is larger than it says: {rel!r}", INTEGRITY)
            f.write(chunk)
    if got != size:
        raise UpdateError(f"an entry in the archive is shorter than it says: {rel!r}", INTEGRITY)
    # The archive's times are 0. A fresh time keeps old *.pyc files from being taken for the new sources.
    os.chmod(out, 0o755 if executable else 0o644)


def extract_archive(archive: Path, dest: Path) -> list[str]:
    """Unpack a release archive into an empty `dest`. Every entry is checked before the first byte is written: regular files
    and folders only (no links, devices or pipes), relative paths that stay inside `dest`, no duplicates."""
    dest.mkdir(parents=True, exist_ok=False)
    name = archive.name
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            plan, total = [], 0
            for info in infos:
                rel = safe_member_name(info.filename)
                if not rel and not info.is_dir():
                    raise UpdateError(f"unsafe path in the archive: {info.filename!r}", INTEGRITY)
                if not rel:
                    continue
                kind = (info.external_attr >> 16) & 0o170000
                if kind and kind not in (stat.S_IFREG, stat.S_IFDIR):
                    raise UpdateError(f"the archive holds a link or special file: {info.filename!r}", INTEGRITY)
                if info.file_size < 0 or info.compress_size < 0:
                    raise UpdateError(f"an entry in the archive has a negative size: {info.filename!r}", INTEGRITY)
                total += info.file_size
                plan.append((info, rel, info.is_dir()))
            if total > MAX_UNPACKED:
                raise UpdateError("the archive unpacks to more than expected", INTEGRITY)
            _check_unique([rel for _, rel, is_dir in plan if not is_dir])
            for info, rel, is_dir in plan:
                if is_dir:
                    dest.joinpath(*rel.split("/")).mkdir(parents=True, exist_ok=True)
                    continue
                with zf.open(info) as src:
                    _write_member(dest, rel, src, bool((info.external_attr >> 16) & 0o100), info.file_size)
        return sorted(rel for _, rel, is_dir in plan if not is_dir)
    if not name.endswith((".tar.gz", ".tgz")):
        raise UpdateError(f"unknown archive type: {name}", INTEGRITY)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        plan, total = [], 0
        for member in members:
            rel = safe_member_name(member.name)
            if not rel and not member.isdir():
                raise UpdateError(f"unsafe path in the archive: {member.name!r}", INTEGRITY)
            if not rel:
                continue
            if not (member.isreg() or member.isdir()):
                raise UpdateError(f"the archive holds a link or special file: {member.name!r}", INTEGRITY)
            if member.size < 0:
                raise UpdateError(f"an entry in the archive has a negative size: {member.name!r}", INTEGRITY)
            total += member.size
            plan.append((member, rel))
        if total > MAX_UNPACKED:
            raise UpdateError("the archive unpacks to more than expected", INTEGRITY)
        _check_unique([rel for member, rel in plan if member.isreg()])
        for member, rel in plan:
            if member.isdir():
                dest.joinpath(*rel.split("/")).mkdir(parents=True, exist_ok=True)
                continue
            src = tar.extractfile(member)
            if src is None:
                raise UpdateError(f"unreadable entry in the archive: {member.name!r}", INTEGRITY)
            with src:
                _write_member(dest, rel, src, bool(member.mode & 0o100), member.size if member.isreg() else 0)
    return sorted(rel for member, rel in plan if member.isreg())


# ---------------------------------------------------------------- planning the swap


PROTECTED_LOWER = frozenset(n.lower() for n in PROTECTED)
OWNED_JSON_LOWER = frozenset(n.lower() for n in OWNED_JSON)


def managed_name_ok(n) -> bool:
    """One top-level name a release may own. Compared without case: Windows and macOS folders do not tell "Models" from
    "models", so a release that lists "Models" would otherwise take the user's models folder."""
    if not isinstance(n, str) or n in ("", ".", "..") or "/" in n or "\\" in n or windows_unsafe_part(n):
        return False
    low = n.lower()
    if low in PROTECTED_LOWER:
        return False
    if low.endswith(".json") and n not in OWNED_JSON:            # a user's profile, or an owned name in another case
        return False
    return True


def check_managed(names) -> list[str]:
    """The checked, sorted list of top-level names a release owns. Anything else is refused before a file moves:
    a protected name in any case, a path with a folder or drive in it, a profile (*.json), a name Windows cannot hold,
    and two names that differ only in case."""
    if isinstance(names, (str, bytes)) or not isinstance(names, (list, tuple, set, frozenset)):
        raise UpdateError("The release's list of its own paths is not a list. Nothing was changed.", REFUSED)
    names = list(names)
    bad = [repr(n) if not isinstance(n, str) else n for n in names if not managed_name_ok(n)]
    if bad:
        raise UpdateError("The release wants to replace paths that belong to you (" + ", ".join(sorted(bad))
                          + "). Nothing was changed.", REFUSED)
    seen: dict[str, str] = {}
    for n in names:
        if seen.get(n.lower(), n) != n:
            raise UpdateError(f"The release lists {seen[n.lower()]!r} and {n!r}, which are the same folder on Windows. "
                              "Nothing was changed.", REFUSED)
        seen[n.lower()] = n
    return sorted(set(names))


def staged_managed(stage: Path) -> list[str]:
    """The top-level paths the new release owns: its install-meta.json list, which must cover what it holds."""
    present = sorted(p.name for p in stage.iterdir())
    meta = _read_json(stage / META)
    if meta is None:
        # A release from before install-meta.json: what it holds is what it owns.
        return check_managed(present)
    if meta.get("product") != "tundra":
        raise UpdateError("The downloaded archive is not a Tundra release. Nothing was changed.", INTEGRITY)
    raw = meta.get("managed_paths")
    if not isinstance(raw, list) or not raw:
        raise UpdateError("The downloaded release's install-meta.json has no list of its paths. Nothing was changed.",
                          INTEGRITY)
    listed = set(check_managed(raw))                             # every listed name, also the ones the archive lacks
    extra = [p for p in present if p not in listed]
    if extra:
        raise UpdateError("The archive holds paths its install-meta.json does not list (" + ", ".join(extra)
                          + "). Nothing was changed.", INTEGRITY)
    return check_managed([p for p in present if p in listed])


def _walk_files(folder: Path) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if d not in GENERATED]
        base = Path(dirpath)
        for f in filenames:
            out.append((base / f).relative_to(folder).as_posix())
    return out


def user_extras(root: Path, names, owned: set[str] | None, incoming: set[str]) -> list[str]:
    """Files inside the folders an update replaces that the installed release did not put there (a note, a custom
    profile in configs/). They are moved into the new folder so the update never takes them away. Without a file list of
    the installed release every file the new release does not bring counts as the user's."""
    extras = []
    for name in names:
        path = root / name
        if not path.is_dir() or path.is_symlink():
            continue
        for rel in _walk_files(path):
            full = f"{name}/{rel}"
            if full.endswith(".pyc"):
                continue
            if owned is not None and full in owned:
                continue
            if owned is None and full in incoming:
                continue
            extras.append(full)
    return sorted(extras)


@dataclass
class Plan:
    """Moves inside the install folder. Paths are relative to the root and use '/'."""
    ops: list[tuple[str, ...]]
    replaced: list[str]
    added: list[str]
    removed: list[str]
    extras: list[str]
    kept_back: list[str]
    renamed: list[tuple[str, str]] = field(default_factory=list)


def _free_name(root: Path, name: str, taken: set[str]) -> str:
    for i in range(1, 1000):
        candidate = f"{name}.mine" if i == 1 else f"{name}.mine{i}"
        if candidate.lower() not in taken and not (root / candidate).exists() and not (root / candidate).is_symlink():
            return candidate
    raise UpdateError(f"Could not find a free name to keep your {name}. Nothing was changed.", FAILED)


def plan_update(root: Path, install: Install, stage_rel: str, new_names: list[str], new_files: list[str]) -> Plan:
    backup = f"{BACKUP_DIR}/{PREVIOUS}"
    old_names = check_managed([n for n in install.managed_paths if (root / n).exists() or (root / n).is_symlink()])
    old_lower = {n.lower() for n in old_names}
    # A top-level path the new release brings (start.sh, say) that the installed release did not own is the user's:
    # it is renamed to <name>.mine next to it, not swept into the backup, which the next update deletes.
    taken = {n.lower() for n in new_names} | old_lower
    renamed = []
    for name in sorted(new_names):
        if name.lower() not in old_lower and ((root / name).exists() or (root / name).is_symlink()):
            mine = _free_name(root, name, taken)
            taken.add(mine.lower())
            renamed.append((name, mine))
    collided = {n for n, _ in renamed}
    current = sorted({n for n in set(old_names) | (set(new_names) - collided)
                      if (root / n).exists() or (root / n).is_symlink()})
    incoming = set(new_files)
    extras_all = user_extras(root, current, install.owned_files, incoming)
    extras = [e for e in extras_all if e not in incoming]
    kept_back = [e for e in extras_all if e in incoming]
    ops: list[tuple[str, ...]] = [("mkdir", backup)]
    for name, mine in renamed:
        ops.append(("move", name, mine))
    for name in current:
        ops.append(("move", name, f"{backup}/{name}"))
    for name in new_names:
        ops.append(("move", f"{stage_rel}/{name}", name))
    made = set(new_names)
    for rel in extras:
        parent = str(PurePosixPath(rel).parent)
        if parent not in made:                               # cmd's mkdir makes the folders in between too
            made.add(parent)
            ops.append(("mkdir", parent))
        ops.append(("move", f"{backup}/{rel}", rel))
    return Plan(ops=ops, replaced=[n for n in current if n in new_names], added=[n for n in new_names if n not in current],
                removed=[n for n in current if n not in new_names], extras=extras, kept_back=kept_back, renamed=renamed)


ROLLBACK_TRASH = "rollback-trash"


def rollback_owned(root: Path, meta: dict) -> set[str] | None:
    """Every file the update installed. The backup record has the list (from 0.2.3 on); an older record falls back to the
    installed manifest, then to the one still in the stage when the swap stopped before moving it."""
    listed = meta.get("installed_files")
    if isinstance(listed, list) and all(isinstance(x, str) for x in listed):
        return set(listed) | {META, COMPONENT_MANIFEST}
    return _owned_files(root) or _owned_files(root / STAGE_DIR / "new")


def plan_rollback(root: Path, meta: dict) -> tuple[list[tuple[str, ...]], list[str]]:
    """Undo the last update: move what it installed aside, put the kept files back, carry the user's new files over.
    A rollback that was stopped half way can be run again: its earlier trash folders are searched for the user's files
    too, and a new one is used, so nothing the user made is left behind in a folder that is deleted at the end."""
    backup = f"{BACKUP_DIR}/{PREVIOUS}"
    installed = [n for n in meta.get("installed") or [] if isinstance(n, str)]
    backed = [n for n in meta.get("backed_up") or [] if isinstance(n, str)]
    check_managed(installed + backed)
    stage = root / STAGE_DIR
    earlier = sorted(p.name for p in stage.glob(ROLLBACK_TRASH + "*") if p.is_dir()) if stage.is_dir() else []
    n = 1
    while f"{ROLLBACK_TRASH}{n if n > 1 else ''}" in earlier:
        n += 1
    trash = f"{STAGE_DIR}/{ROLLBACK_TRASH}{n if n > 1 else ''}"
    ops: list[tuple[str, ...]] = [("mkdir", STAGE_DIR), ("mkdir", trash)]
    aside = []
    for name in sorted(set(installed) | set(backed)):
        here = (root / name).exists() or (root / name).is_symlink()
        kept = (root / backup / name).exists() or (root / backup / name).is_symlink()
        # A name the update had not reached yet (an interrupted update) is still the old one: leave it.
        if here and (kept or name not in backed):
            ops.append(("move", name, f"{trash}/{name}"))
            aside.append(name)
    for name in sorted(backed):
        if (root / backup / name).exists():
            ops.append(("move", f"{backup}/{name}", name))
    for old, mine in meta.get("renamed") or []:
        if isinstance(old, str) and isinstance(mine, str) and managed_name_ok(old) and (root / mine).exists() \
                and (old in aside or not (root / old).exists()):
            ops.append(("move", mine, old))
    owned = rollback_owned(root, meta)
    returning = {f"{n}/{rel}" for n in backed if (root / backup / n).is_dir() for rel in _walk_files(root / backup / n)}
    made, placed = set(), set()
    # (where the files are now, where they are moved from, the top-level names): this run's own aside folders are
    # still in place while planning; the earlier runs' are in their trash folders.
    sources = [(root, trash, aside)]
    sources += [(stage / d, f"{STAGE_DIR}/{d}", [x.name for x in (stage / d).iterdir() if managed_name_ok(x.name)])
                for d in earlier]
    for here_dir, folder, names in sources:
        for rel in user_extras(here_dir, names, owned, set()):
            top = PurePosixPath(rel).parts[0]
            stays = (root / rel).exists() and top not in aside        # an old file already back in place
            if rel in returning or rel in placed or stays:
                continue
            placed.add(rel)
            parent = str(PurePosixPath(rel).parent)
            if parent not in made:
                made.add(parent)
                ops.append(("mkdir", parent))
            ops.append(("move", f"{folder}/{rel}", rel))
    return ops, aside


def run_ops(root: Path, ops: list[tuple[str, ...]]) -> None:
    """Carry out the moves in order; on any failure move everything back and raise."""
    done: list[tuple[str, ...]] = []
    try:
        for op in ops:
            if op[0] == "mkdir":
                target = root / op[1]
                if not target.exists():
                    target.mkdir(parents=True)
                    done.append(op)
            elif op[0] == "move":
                src, dst = root / op[1], root / op[2]
                if dst.exists() or dst.is_symlink():
                    raise OSError(f"{op[2]} is in the way")
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
                done.append(op)
            else:
                raise ValueError(op[0])
    except OSError as exc:
        for op in reversed(done):
            try:
                if op[0] == "move":
                    os.replace(root / op[2], root / op[1])
                elif op[0] == "mkdir":
                    (root / op[1]).rmdir()
            except OSError:
                pass
        raise UpdateError(f"Could not replace the files ({exc}). The folder was put back as it was.", FAILED) from None


def _remove_tree(path: Path) -> None:
    def unlock(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            func(p)
        except OSError:
            pass
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, onerror=unlock)
    elif path.exists() or path.is_symlink():
        path.unlink()


# ---------------------------------------------------------------- the Windows swap helper


#: Characters a Windows install path may not hold for the helper: cmd.exe expands '%' even inside quotes (in the
#: launch line and in the script), and '"' or a line break would end a quoted path.
CMD_UNSAFE = '"%\r\n'
MOVE_TRIES = 5


def _cmd_path(path) -> str:
    text = str(path)
    if any(c in text for c in CMD_UNSAFE) or any(ord(c) < 32 for c in text):
        raise UpdateError(f"The folder path {text!r} has a character (% or \") that Windows command files cannot use "
                          "safely. Move Tundra to a folder without it and update again.", REFUSED)
    return '"' + text + '"'


def windows_helper(root, ops: list[tuple[str, ...]], pid: int, *, done_mark: str | None, cleanup: list[str],
                   self_dir: str = STAGE_DIR, title: str = "Tundra update", rollback_hint: bool = True,
                   lock: str = "update", remove_empty: tuple[str, ...] = ()) -> str:
    """A cmd.exe script that waits for process `pid` (the running Tundra) to exit, then makes the same moves run_ops makes.
    Windows does not let a running program's files or folders be renamed under it, so the swap waits until it is gone.

    Rules the script keeps, each one a bug it once had:
    * ERRORLEVEL is reset (`verify >nul`) right after the wait: the `find` that ends the wait leaves it at 1, `goto`
      keeps it, and an `if not exist` that is false does not change it.
    * Every command checks its own result on the same line (`cmd || goto :failed`), never a later `if errorlevel`.
    * A move whose target already exists stops (move would put the folder inside it), and a move that fails is tried
      again a few times: a virus scanner or the closing tundra.cmd can hold a file for a moment.
    * Paths are always quoted and never pass through `call` (which doubles carets and expands '%' again); a path with
      '%' or '"' is refused before the script is written.
    * One helper at a time: a lock folder inside `self_dir`.
    * The script lives in `self_dir` and removes that folder only with its very last command ("(goto)" first ends the
      batch, so cmd never reads the deleted file again). `cleanup` must not name `self_dir` or a folder above it."""
    root_w = str(root).rstrip("\\/")
    for rel in cleanup:
        if rel == self_dir or self_dir.startswith(rel.rstrip("/") + "/"):
            raise ValueError(f"cleanup {rel} would delete the running script")

    def p(rel: str) -> str:
        return _cmd_path(root_w + "\\" + rel.replace("/", "\\"))

    _cmd_path(root_w)
    pid = int(pid)
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        "chcp 65001 >nul",
        f"title {title}",
        f"mkdir {p(self_dir + '/' + lock + '.lock')} 2>nul || goto :running",
        f"echo {title}: waiting for Tundra (process {pid}) to close...",
        "set /a TRIES=0",
        ":wait",
        f'tasklist /FI "PID eq {pid}" /NH 2>nul | find " {pid} " >nul || goto :ready',
        "set /a TRIES+=1",
        "if %TRIES% GEQ 300 goto :busy",
        "ping -n 2 127.0.0.1 >nul",
        "goto :wait",
        ":ready",
        "ping -n 3 127.0.0.1 >nul",
        "verify >nul",
    ]
    for i, op in enumerate(ops):
        if op[0] == "mkdir":
            lines.append(f"if not exist {p(op[1])} mkdir {p(op[1])} || goto :failed")
        elif op[0] == "move":
            src, dst = p(op[1]), p(op[2])
            lines += [
                f"if exist {dst} goto :failed",
                "set /a TRIES=0",
                f":move{i}",
                f"move /Y {src} {dst} >nul 2>nul && goto :moved{i}",
                "set /a TRIES+=1",
                f"if %TRIES% GEQ {MOVE_TRIES} goto :failed",
                "ping -n 2 127.0.0.1 >nul",
                f"goto :move{i}",
                f":moved{i}",
            ]
        else:
            raise ValueError(op[0])
    if done_mark:
        lines.append(f"echo done>{p(done_mark)}")
    lines.append(f"echo {title}: finished.")
    for rel in cleanup:
        lines.append(f"if exist {p(rel)} rmdir /S /Q {p(rel)}")
    for rel in remove_empty:                                 # only if empty: no /S
        lines.append(f"rmdir {p(rel)} 2>nul")
    lines.append(f"(goto) 2>nul & rmdir /S /Q {p(self_dir)}")
    lines += [":running", f"echo {title}: another update window is still working. Let it finish first.", "exit /b 1",
              ":busy", f"echo {title}: Tundra is still running. Close it and run the command again.",
              f"rmdir {p(self_dir + '/' + lock + '.lock')} 2>nul", "exit /b 1", ":failed"]
    if rollback_hint:
        lines.append(f"echo failed>{p(BACKUP_DIR + '/' + PREVIOUS + '/' + FAILED_MARK)}")
        lines.append(f"echo {title}: a file could not be moved. Run bin\\tundra.cmd update --rollback to go back.")
    else:
        lines.append(f"echo {title}: a file could not be moved.")
    lines += [f"rmdir {p(self_dir + '/' + lock + '.lock')} 2>nul", "pause", "exit /b 1", ""]
    return "\r\n".join(lines)


def helper_command_line(script: Path) -> str:
    """The command line that starts a helper: no `call`, and /s keeps the quotes around a path with spaces, '&' or '('."""
    return f'cmd.exe /d /s /c "{_cmd_path(script)}"'


def launch_windows_helper(script: Path, root: Path):  # pragma: no cover - Windows only
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10)
    return subprocess.Popen(helper_command_line(script), cwd=str(root), creationflags=flags, close_fds=True)


# ---------------------------------------------------------------- backup record


def backup_root(root: Path) -> Path:
    return root / BACKUP_DIR / PREVIOUS


def read_backup(root: Path) -> dict | None:
    meta = _read_json(backup_root(root) / BACKUP_META)
    if meta is None:
        return None
    if meta.get("state") in ("pending", "swapping") and (backup_root(root) / DONE_MARK).exists():
        meta["state"] = "done"
    return meta


def write_backup_meta(root: Path, data: dict) -> None:
    folder = backup_root(root)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (BACKUP_META + ".part")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, folder / BACKUP_META)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- git checkouts


GIT_TIMEOUT = 30
GIT_PULL_TIMEOUT = 600


def _git(root: Path, *args, check: bool = False, timeout: float = GIT_TIMEOUT) -> subprocess.CompletedProcess:
    """git that never stops to ask: no terminal, no password prompt, and a time limit."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_ASKPASS": "",
           "SSH_ASKPASS": "", "GIT_SSH_COMMAND": os.environ.get("GIT_SSH_COMMAND") or "ssh -o BatchMode=yes"}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=check,
                          stdin=subprocess.DEVNULL, env=env, timeout=timeout)


def git_update(root: Path, apply: bool, say) -> int:
    """A source checkout is updated with git, never with a release archive."""
    say("This folder is a source checkout (it has .git), not a release archive.")
    if not apply:
        say("Update it with git, then build the engine again (see downstream/docs/BUILDING.md):")
        say("  git pull --ff-only")
        say("Or let Tundra run that for you: bin/tundra update --apply-git")
        return OK
    try:
        dirty = _git(root, "status", "--porcelain", "--untracked-files=no")
        branch = _git(root, "symbolic-ref", "--quiet", "--short", "HEAD")
    except OSError:
        say("git is not installed or not on PATH.")
        return REFUSED
    except subprocess.TimeoutExpired:
        say("git did not answer in time; nothing was changed.")
        return FAILED
    if dirty.returncode != 0:
        say("git could not read this checkout: " + (dirty.stderr.strip() or "unknown error"))
        return REFUSED
    if dirty.stdout.strip():
        say("The checkout has changes that are not committed. Commit or set them aside first; nothing was changed.")
        return REFUSED
    if branch.returncode != 0 or not branch.stdout.strip():
        say("The checkout is not on a branch (detached HEAD). Switch to a branch first; nothing was changed.")
        return REFUSED
    try:
        upstream = _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        if upstream.returncode != 0:
            say(f"Branch {branch.stdout.strip()} has no upstream branch to pull from; nothing was changed.")
            return REFUSED
        pulled = _git(root, "pull", "--ff-only", timeout=GIT_PULL_TIMEOUT)
    except subprocess.TimeoutExpired:
        say("git pull did not finish in time (does it wait for a password?). Run 'git pull --ff-only' yourself.")
        return FAILED
    if pulled.returncode != 0:
        say("git pull --ff-only failed: " + (pulled.stderr.strip() or pulled.stdout.strip()))
        return FAILED
    say(pulled.stdout.strip() or "Up to date.")
    say("Build the engine again before serving (see downstream/docs/BUILDING.md).")
    return OK


# ---------------------------------------------------------------- the 24 hour notice


def cache_dir(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    if host_platform() == "windows":
        base = environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "tundra"
    base = environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "tundra"


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() not in ("", "0", "false", "no", "off")


#: Any of these set means "no network from this process": the serve notice then asks nothing. The same names
#: strata_control.offline sets for the offline server's children, plus Tundra's own.
OFFLINE_VARS = ("TUNDRA_OFFLINE", "STRATA_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DO_NOT_TRACK")
NO_CHECK_VARS = ("TUNDRA_NO_UPDATE_CHECK", "STRATA_NO_UPDATE_CHECK")


def update_check_disabled(environ=None, *, flag: bool = False, offline: bool = False) -> bool:
    environ = os.environ if environ is None else environ
    if flag or offline:
        return True
    if any(_truthy(environ.get(name)) for name in NO_CHECK_VARS + OFFLINE_VARS):
        return True
    return bool(environ.get("PYTEST_CURRENT_TEST")) or _truthy(environ.get("CI"))


def light_install(root: Path) -> tuple[str | None, str, str | None]:
    """(version, channel, commit) from small files only, for the notice: no manifest walk, no binary scan."""
    meta = _read_json(root / META)
    if meta is not None and meta.get("product") == "tundra":
        channel = meta.get("channel") if meta.get("channel") in CHANNELS else "stable"
        return meta.get("version") or product_version(root), channel, meta.get("commit")
    try:
        commit = (root / "terminal/COMMIT").read_text(encoding="utf-8").strip() or None
    except OSError:
        commit = None
    return product_version(root), "stable", commit


def notice_line(latest: str, current: str) -> str:
    launcher = "bin\\tundra.cmd" if host_platform() == "windows" else "bin/tundra"
    return f"Update available: Tundra {latest} (you have {current}). Run '{launcher} update' to upgrade."


def check_for_update_notice(*, root: Path | None = None, api_base: str = API_BASE, environ=None, now: float | None = None,
                            timeout: float = CHECK_TIMEOUT, emit=None, flag: bool = False, background: bool = True,
                            offline: bool = False):
    """At most once a day, ask GitHub for the newest release of this folder's channel and print one line when it is newer.
    Never raises, never waits on the network in the caller's thread (with background=True), and says nothing on any failure.
    Returns the checking thread, or None when nothing was started. `offline` (tundra serve --offline, or a profile that
    says so) and every offline variable mean no request at all."""
    try:
        environ = os.environ if environ is None else environ
        if update_check_disabled(environ, flag=flag, offline=offline):
            return None
        root = Path(root) if root else default_root()
        if is_git_checkout(root) or not looks_like_release(root):
            return None
        current, channel, commit = light_install(root)
        install = argparse.Namespace(channel=channel, commit=commit)
        if not current:
            return None
        emit = emit or (lambda line: print(line, file=sys.stderr, flush=True))
        now = time.time() if now is None else now
        cache = cache_dir(environ) / "update-check.json"
        saved = _read_json(cache) or {}
        fresh = (saved.get("channel") == install.channel and isinstance(saved.get("checked_at"), (int, float))
                 and 0 <= now - saved["checked_at"] < CHECK_INTERVAL)
        if fresh:
            latest = saved.get("latest_version")
            if latest and is_newer(latest, current, channel=install.channel, latest_commit=saved.get("latest_commit"),
                                   current_commit=install.commit):
                emit(notice_line(latest, current))
            return None
        # The attempt is written before the network is touched, so an offline PC tries again tomorrow, not at every start.
        _write_cache(cache, {"checked_at": now, "channel": install.channel, "latest_version": saved.get("latest_version")
                             if saved.get("channel") == install.channel else None})

        def work():
            try:
                http = make_http(api_base, current, environ, timeout=timeout)
                release = fetch_release(http, api_base, install.channel, timeout=timeout)
                latest = release.version
                _write_cache(cache, {"checked_at": now, "channel": install.channel, "latest_version": latest,
                                     "latest_commit": release.commit})
                if latest and is_newer(latest, current, channel=install.channel, latest_commit=release.commit,
                                       current_commit=install.commit):
                    emit(notice_line(latest, current))
            except Exception:  # noqa: BLE001 - the notice never breaks or slows serving
                pass

        if not background:
            work()
            return None
        thread = threading.Thread(target=work, name="tundra-update-check", daemon=True)
        thread.start()
        return thread
    except Exception:  # noqa: BLE001
        return None


def _write_cache(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


# ---------------------------------------------------------------- the command


RELEASE_FLAGS = ("nightly", "channel", "tag", "rollback", "dry_run", "geometry", "api_base", "apply_git", "install_dir")
FEED_FLAGS = ("feed", "components_dir", "backend", "model_config", "app", "app_version", "no_engine", "want_engine",
              "no_control", "stop_model", "start_again", "_after_control_update", "force", "wait")


def add_arguments(p: argparse.ArgumentParser) -> None:
    """The release updater's options on `tundra update` (the signed-feed options stay for setups that use a feed)."""
    p.description = ("Update this Tundra folder to the newest release from GitHub. Models, profiles, .venv and caches are never "
                     "touched, and the replaced files are kept for one --rollback.")
    group = p.add_argument_group("release updates")
    group.add_argument("--channel", choices=CHANNELS, default=None, help="stable (the default) or nightly")
    group.add_argument("--nightly", action="store_true", help="the same as --channel nightly")
    group.add_argument("--tag", default=None, metavar="vX.Y.Z", help="update to this release instead of the newest one")
    group.add_argument("--rollback", action="store_true", help="put back the version the last update replaced")
    group.add_argument("--dry-run", action="store_true", help="download and verify the release and show what would change")
    group.add_argument("--geometry", choices=GEOMETRIES, default=None,
                       help="which Linux build this folder is, for folders from before install-meta.json")
    group.add_argument("--apply-git", action="store_true", help="in a source checkout, run git pull --ff-only (clean trees only)")
    group.add_argument("--api-base", default=None, help=argparse.SUPPRESS)
    group.add_argument("--install-dir", default=None, help=argparse.SUPPRESS)  # the folder to update (tests, standalone runs)


def wants_release_path(a, environ=None) -> bool:
    """`tundra update` runs the release updater unless it is asked for the signed engine feed."""
    environ = os.environ if environ is None else environ
    if any(getattr(a, name, None) for name in RELEASE_FLAGS):
        return True
    if any(getattr(a, name, None) for name in FEED_FLAGS):
        return False
    if environ.get("TUNDRA_UPDATE_FEED") or environ.get("STRATA_UPDATE_FEED"):
        return False
    try:
        from strata_control import brand_names as brand
        return not brand.UPDATE_FEED_URL
    except Exception:  # noqa: BLE001
        return True


def running_from(root: Path) -> list[int]:
    """Other processes started from this folder (Linux /proc). They keep their old files open and should be restarted."""
    found = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    marks = [str(root / "terminal" / "strata.py"), str(root / "tundra")]
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(w.decode("utf-8", "replace").startswith(tuple(marks)) for w in words):
            found.append(int(entry.name))
    return sorted(found)


def _mb(n: int | None) -> str:
    return "size unknown" if not n else f"{n / 1e6:.1f} MB"


@dataclass
class Ui:
    machine: bool
    quiet: bool
    yes: bool
    lines: list = field(default_factory=list)

    def say(self, text: str = "") -> None:
        self.lines.append(text)
        if not self.machine and not self.quiet:
            print(text, flush=True)

    def warn(self, text: str) -> None:
        self.lines.append(text)
        if not self.machine:
            print(text, file=sys.stderr, flush=True)

    def confirm(self, question: str) -> bool:
        if self.yes:
            return True
        if self.machine or not sys.stdin or not sys.stdin.isatty():
            raise UpdateError("Add --yes to update without a question.", USAGE)
        try:
            answer = input(question + " [y/N] ").strip().lower()
        except EOFError:
            return False
        return answer in ("y", "yes")


def run(a) -> int:
    machine = getattr(a, "output", "human") in ("json", "jsonl")
    ui = Ui(machine=machine, quiet=bool(getattr(a, "quiet", False)), yes=bool(getattr(a, "yes", False)))
    result: dict = {"schema_version": 1}
    try:
        code = _run(a, ui, result)
    except UpdateError as exc:
        code = exc.code
        result["error"] = {"code": exc.code, "message": str(exc)}
        ui.warn(f"tundra: {exc}")
    except KeyboardInterrupt:
        code = 130
        result["error"] = {"code": 130, "message": "stopped"}
    result["ok"] = code == 0
    if machine:
        print(json.dumps(result, sort_keys=True))
    return code


def _run(a, ui: Ui, result: dict) -> int:
    root = Path(a.install_dir).resolve() if getattr(a, "install_dir", None) else default_root()
    if a.nightly and a.channel == "stable":
        raise UpdateError("--nightly and --channel stable contradict each other.", USAGE)
    if a.rollback and (a.check or a.dry_run or a.tag or a.nightly or a.channel):
        raise UpdateError("--rollback takes no other release option.", USAGE)
    if is_git_checkout(root):
        result["mode"] = "git"
        return git_update(root, bool(a.apply_git), ui.say)
    if a.apply_git:
        raise UpdateError("--apply-git is for source checkouts; this folder is a release archive.", USAGE)
    if read_backup(root) is not None and not looks_like_release(root):
        # A swap that stopped between the two manifests leaves neither in place; the backup record is enough.
        if a.rollback:
            return rollback(root, ui, result)
        raise UpdateError("An earlier update did not finish. Run 'bin/tundra update --rollback' first.", REFUSED)
    if not looks_like_release(root):
        raise UpdateError(f"{root} does not look like a Tundra release folder (no {META} or {COMPONENT_MANIFEST}).", REFUSED)
    if a.rollback:
        return rollback(root, ui, result)
    install = read_install(root, geometry=a.geometry)
    channel = "nightly" if a.nightly else (a.channel or install.channel or "stable")
    api_base = (a.api_base or os.environ.get("TUNDRA_UPDATE_API") or API_BASE).rstrip("/")
    if not _allowed_url(api_base):
        raise UpdateError("--api-base must be an https address.", USAGE)
    http = make_http(api_base, install.version)
    release = fetch_release(http, api_base, channel, a.tag)
    latest = release.version
    newer = is_newer(latest, install.version, channel=channel, latest_commit=release.commit, current_commit=install.commit)
    result.update({"mode": "release", "channel": channel, "installed": install.version, "installed_commit": install.commit,
                   "latest": latest, "tag": release.tag, "update_available": newer, "highlights": highlights(release.body)})
    ui.say(f"Tundra update ({channel} channel)")
    ui.say(f"  Installed: {install.describe()}")
    if install.inferred:
        ui.say(f"             read from the folder (no {META}); build {install.geometry or 'unknown'} from {install.geometry_source}")
    published = f", published {release.published[:10]}" if release.published else ""
    label = "Requested:" if a.tag else "Latest:"
    ui.say(f"  {label:<10} {latest or '?'} ({release.tag}{published})")
    try:
        asset = match_asset(release, install)
        result["asset"] = asset.name
        ui.say(f"  Archive:   {asset.name} ({_mb(asset.size)})")
    except UpdateError as exc:
        if not a.check:
            raise
        asset = None
        ui.say(f"  Archive:   {exc}")
    notes = result["highlights"]
    if a.check:
        if newer:
            how = "Run the same command without --check" if install.inferred else "Run 'bin/tundra update'"
            ui.say(f"  Status:    Tundra {latest} is available. {how} to upgrade.")
        else:
            ui.say("  Status:    up to date.")
        if notes:
            ui.say("")
            ui.say("Highlights")
            for line in notes:
                ui.say("  " + line)
        return OK
    if not newer and not a.tag and not a.dry_run:
        ui.say("  Status:    up to date. Nothing to do.")
        return OK
    if a.tag and version_key(latest) and version_key(install.version) and version_key(latest) < version_key(install.version):
        ui.say("  Note:      this release is older than the installed one.")
    previous = read_backup(root)
    if previous and previous.get("state") != "done" and not a.dry_run:
        raise UpdateError("An earlier update did not finish. Run 'bin/tundra update --rollback' first.", REFUSED)
    if (root / STAGE_DIR / "pending.json").exists():
        raise UpdateError("An update is waiting to finish after Tundra closes. Close every Tundra window and try again.", REFUSED)
    if not a.dry_run and not ui.confirm(f"Update Tundra {install.version} to {latest}?"):
        ui.say("Nothing was changed.")
        return OK
    return apply_release(root, install, release, asset, http, ui, result, dry_run=bool(a.dry_run), channel=channel)


def apply_release(root: Path, install: Install, release: Release, asset: Asset, http: Http, ui: Ui, result: dict, *,
                  dry_run: bool, channel: str, windows: bool | None = None, pid: int | None = None) -> int:
    windows = (install.platform == "windows" and host_platform() == "windows") if windows is None else windows
    if windows:
        _cmd_path(root)                                      # refuse a folder the helper cannot name, before any download
    expected, sources = expected_sha256(http, release, asset, install.platform)
    stage = root / STAGE_DIR
    if stage.exists():
        _remove_tree(stage)                                  # what an interrupted run of ours left behind
    free = shutil.disk_usage(root).free
    if asset.size and free < asset.size * 4:
        raise UpdateError(f"Not enough free disk space next to the install ({_mb(free)} free, about {_mb(asset.size * 4)} needed).",
                          FAILED)
    keep_stage = False
    try:
        (stage / "download").mkdir(parents=True)
        archive = stage / "download" / asset.name
        url, accept = asset.url_for(http)
        ui.say(f"Downloading {asset.name} ...")
        got = http.download(url, archive, size=asset.size, accept=accept)
        if got != expected:
            raise UpdateError(f"{asset.name} does not match the release's SHA-256 ({', '.join(sources)}): expected {expected}, "
                              f"got {got}. The download was thrown away and nothing was changed.", INTEGRITY)
        ui.say(f"  SHA-256 verified against {', '.join(sources)}")
        new = stage / "new"
        files = extract_archive(archive, new)
        archive.unlink()
        names = staged_managed(new)
        new_meta = _read_json(new / META) or {}
        if new_meta and (new_meta.get("platform") not in (None, install.platform)):
            raise UpdateError("The archive is for another system. Nothing was changed.", INTEGRITY)
        if not (new / "terminal" / "strata.py").is_file():
            raise UpdateError("The archive has no terminal/strata.py. Nothing was changed.", INTEGRITY)
        plan = plan_update(root, install, f"{STAGE_DIR}/new", names, files)
        result["plan"] = {"replace": plan.replaced, "add": plan.added, "remove": plan.removed, "keep_user_files": plan.extras,
                          "kept_in_backup": plan.kept_back}
        ui.say(f"  Replaces: {', '.join(plan.replaced) or 'nothing'}")
        if plan.added:
            ui.say(f"  Adds:     {', '.join(plan.added)}")
        if plan.removed:
            ui.say(f"  Retires:  {', '.join(plan.removed)} (kept in {BACKUP_DIR}/{PREVIOUS})")
        if plan.extras:
            ui.say(f"  Keeps {len(plan.extras)} of your own file(s) inside those folders")
        for rel in plan.kept_back:
            ui.warn(f"  The new release brings its own {rel}; your copy stays in {BACKUP_DIR}/{PREVIOUS}/{rel}")
        for name, mine in plan.renamed:
            ui.warn(f"  The new release brings its own {name}; yours is kept as {mine}")
        result["plan"]["renamed"] = [list(x) for x in plan.renamed]
        if dry_run:
            ui.say(f"Dry run: {len(plan.ops)} moves planned, nothing was changed.")
            result["dry_run"] = True
            return OK
        # One step back is kept. The older backup is parked in the stage and only goes away once the new swap is done.
        old_backup, parked = backup_root(root), stage / "older-backup"
        if old_backup.exists():
            os.replace(old_backup, parked)
        record = {"schema_version": 1, "created_at": _now(), "state": "swapping", "from_version": install.version,
                  "from_commit": install.commit, "to_version": release.version, "to_tag": release.tag, "channel": channel,
                  "platform": install.platform, "geometry": install.geometry, "installed": names,
                  "backed_up": [n for n in plan.replaced + plan.removed], "extras": plan.extras,
                  "renamed": [list(x) for x in plan.renamed], "installed_files": files}
        try:
            write_backup_meta(root, record)
            if not windows:
                run_ops(root, plan.ops)
        except BaseException:
            # run_ops put every moved file back, so the new record is all that is in the backup folder. If a move could
            # not be undone, the folder still holds files and is kept for --rollback.
            left = [x.name for x in backup_root(root).iterdir()] if backup_root(root).is_dir() else []
            if set(left) <= {BACKUP_META}:
                _remove_tree(backup_root(root))
                if parked.exists():
                    os.replace(parked, old_backup)
            else:
                keep_stage = True
            raise
        if windows:
            record["state"] = "pending"
            write_backup_meta(root, record)
            script = stage / "apply-update.cmd"
            script.write_text(windows_helper(root, plan.ops, os.getpid() if pid is None else pid,
                                             done_mark=f"{BACKUP_DIR}/{PREVIOUS}/{DONE_MARK}", cleanup=[]),
                              encoding="utf-8", newline="")
            (stage / "pending.json").write_text(json.dumps({"to_version": release.version, "created_at": _now()}) + "\n",
                                                encoding="utf-8")
            keep_stage = True
            result["deferred"] = str(script)
            launch_windows_helper(script, root)
            ui.say(f"Tundra {release.version} is ready. The files are swapped in a new window as soon as this command exits.")
            return OK
        record["state"] = "done"
        write_backup_meta(root, record)
        busy = running_from(root)
        if busy:
            ui.warn("Tundra is still running from this folder (process " + ", ".join(map(str, busy))
                    + "). Restart it to use the new version.")
        ui.say(f"Updated Tundra {install.version} -> {release.version}. Your models, profiles and .venv were not touched.")
        ui.say("If anything is wrong: bin/tundra update --rollback")
        result["updated"] = True
        return OK
    except UpdateError:
        raise
    except (OSError, tarfile.TarError, zipfile.BadZipFile, EOFError) as exc:
        raise UpdateError(f"The update failed ({exc}). Nothing was changed.", FAILED) from None
    finally:
        if not keep_stage and stage.exists():
            _remove_tree(stage)
        if not any((root / BACKUP_DIR).glob("*")):
            try:
                (root / BACKUP_DIR).rmdir()
            except OSError:
                pass


def rollback(root: Path, ui: Ui, result: dict, *, windows: bool | None = None, pid: int | None = None) -> int:
    windows = host_platform() == "windows" if windows is None else windows
    meta = read_backup(root)
    result["mode"] = "rollback"
    if not meta:
        raise UpdateError("There is no previous version to go back to (no .tundra-backup/previous). Nothing was changed.", NOT_FOUND)
    if meta.get("state") == "pending" and not (backup_root(root) / FAILED_MARK).exists():
        ui.warn("The last update was waiting for Tundra to close. Make sure its update window is closed.")
    if windows:
        _cmd_path(root)
        if (root / STAGE_DIR / "rollback.lock").exists():
            raise UpdateError("A rollback window is still open, or was closed half way. Close it; if none is open, delete "
                              f"{STAGE_DIR}\\rollback.lock and run the command again.", REFUSED)
    ops, aside = plan_rollback(root, meta)
    result.update({"from": meta.get("to_version"), "to": meta.get("from_version"), "restore": meta.get("backed_up")})
    ui.say(f"Going back from Tundra {meta.get('to_version') or '?'} to {meta.get('from_version') or '?'}")
    if not ui.confirm("Roll back?"):
        ui.say("Nothing was changed.")
        return OK
    cleanup = [f"{BACKUP_DIR}/{PREVIOUS}"]
    # Marked first: an update refuses to start until a rollback that was stopped half way is run again to the end.
    write_backup_meta(root, {**meta, "state": "rolling-back"})
    if windows:
        script = root / STAGE_DIR / "apply-rollback.cmd"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(windows_helper(root, ops, os.getpid() if pid is None else pid, done_mark=None, cleanup=cleanup,
                                         self_dir=STAGE_DIR, title="Tundra rollback", rollback_hint=False,
                                         lock="rollback", remove_empty=(BACKUP_DIR,)),
                          encoding="utf-8", newline="")
        result["deferred"] = str(script)
        launch_windows_helper(script, root)
        ui.say("The previous version is put back in a new window as soon as this command exits.")
        return OK
    run_ops(root, ops)
    for rel in (*cleanup, STAGE_DIR):
        _remove_tree(root / rel)
    try:
        (root / BACKUP_DIR).rmdir()
    except OSError:
        pass
    ui.say(f"Back on Tundra {meta.get('from_version') or 'previous version'}. Your models, profiles and .venv were not touched.")
    result["rolled_back"] = True
    return OK


def main(argv: list[str] | None = None) -> int:
    """Run this file on its own: the first update of a folder whose bin/tundra predates this updater (v0.2.2 and older).
        python3 updater.py --install-dir /path/to/tundra [--check | --dry-run | --yes ...]"""
    p = argparse.ArgumentParser(prog="updater.py", description="Update a Tundra release folder.")
    add_arguments(p)
    for action in p._actions:
        if action.dest == "install_dir":
            action.help = "the Tundra folder to update (default: the current folder)"
    p.add_argument("--check", action="store_true", help="say what is installed and what is newest; change nothing")
    p.add_argument("--yes", action="store_true", help="ask nothing")
    p.add_argument("--output", choices=("human", "json"), default="human")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    if not a.install_dir:
        a.install_dir = os.getcwd()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
