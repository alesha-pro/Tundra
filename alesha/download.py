"""Resumable Hugging Face downloads for the Alesha model switcher (stdlib only).

The switcher reads its catalog from presets.json. Every preset may list files that
must be fetched before the model can start; this module turns those lists into a
download plan, resumes partial `.part` files and reports progress.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
TREE_TTL = 12 * 3600
CHUNK = 256 * 1024
DISK_RESERVE = 1 << 30


class Cancelled(Exception):
    """Raised when the user stopped the download from the web panel."""


class DownloadError(RuntimeError):
    pass


class DiskFullError(DownloadError):
    """The local disk refused a write; retrying the network request will not help."""



def _headers(extra=None):
    h = {"User-Agent": "tundra-alesha-switch/1.0"}
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        h["Authorization"] = "Bearer " + tok
    if extra:
        h.update(extra)
    return h


def platform_ok(spec, platform=None):
    """A preset or download entry may restrict itself to some platforms ("linux", "win32")."""
    platform = sys.platform if platform is None else platform
    if not spec:
        return True
    if isinstance(spec, str):
        return platform == spec or platform.startswith(spec)
    return any(platform == p or platform.startswith(p) for p in spec)


def _match(path, pattern):
    pattern = pattern.strip()
    if not pattern:
        return False
    if pattern.endswith("/"):
        pattern += "*"
    if "/" in pattern:
        return fnmatch.fnmatchcase(path, pattern)
    return path == pattern or fnmatch.fnmatchcase(path.rsplit("/", 1)[-1], pattern)


class Trees:
    """File lists of Hugging Face repositories, cached in alesha/cache/hf."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.mem = {}

    def _path(self, repo, revision):
        return self.cache_dir / (repo.replace("/", "__") + "@" + revision.replace("/", "_") + ".json")

    def _read(self, repo, revision):
        try:
            data = json.loads(self._path(repo, revision).read_text(encoding="utf-8"))
            if isinstance(data.get("files"), list):
                return data
        except (OSError, ValueError):
            pass
        return None

    def cached(self, repo, revision="main"):
        key = (repo, revision)
        with self.lock:
            if key in self.mem:
                return self.mem[key]
        data = self._read(repo, revision)
        if data is None:
            return None
        files = data["files"]
        with self.lock:
            self.mem[key] = files
        return files

    def tree(self, repo, revision="main", max_age=TREE_TTL):
        key = (repo, revision)
        data = self._read(repo, revision)
        fresh = data is not None and (time.time() - float(data.get("fetched") or 0)) < max_age
        files = self.cached(repo, revision)
        if files is not None and fresh:
            return files
        try:
            files = self._fetch(repo, revision)
        except Exception as exc:
            if files is not None:
                return files
            raise DownloadError("не удалось получить список файлов %s: %s" % (repo, exc))
        with self.lock:
            self.mem[key] = files
        try:
            tmp = self._path(repo, revision).with_suffix(".tmp")
            payload = {"repo": repo, "revision": revision, "fetched": time.time(), "files": files}
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._path(repo, revision))
        except OSError:
            pass
        return files

    @staticmethod
    def _fetch(repo, revision):
        url = "%s/api/models/%s/tree/%s?recursive=true&expand=false" % (
            HF, repo, urllib.parse.quote(revision, safe=""))
        req = urllib.request.Request(url, headers=_headers())
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        files = []
        for item in raw:
            if item.get("type") != "file":
                continue
            path = str(item.get("path") or "")
            if not path or path.startswith("/") or ".." in path.split("/"):
                continue
            size = item.get("size")
            files.append({"path": path, "size": int(size) if isinstance(size, (int, float)) else None})
        if not files:
            raise DownloadError("в репозитории %s не нашлось файлов" % repo)
        return files


def plan(preset, trees, root, platform=None, require_cache=False):
    """Files of one preset: list of dicts, or None when require_cache and a tree is not cached yet."""
    platform = sys.platform if platform is None else platform
    root = Path(root).resolve()
    seen = set()
    out = []
    for entry in preset.get("download") or []:
        if not platform_ok(entry.get("platform"), platform):
            continue
        repo = entry["repo"]
        revision = entry.get("revision") or "main"
        files = trees.cached(repo, revision) if require_cache else trees.tree(repo, revision)
        if files is None:
            return None
        includes = entry.get("include") or []
        local_dir = (root / (entry.get("local_dir") or "models")).resolve()
        for item in files:
            if not any(_match(item["path"], pat) for pat in includes):
                continue
            target = (local_dir / item["path"]).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                continue
            key = str(target).lower()
            if key in seen:
                continue
            seen.add(key)
            out.append({"repo": repo, "revision": revision, "path": item["path"], "size": item["size"],
                        "target": target})
    return out


def _part(task):
    return Path(str(task["target"]) + ".part")


def have_bytes(task):
    """(bytes on disk, is complete) for one planned file. An unknown size never counts as complete."""
    target = Path(task["target"])
    size = task["size"]
    have = 0
    if target.exists():
        tsz = target.stat().st_size
        if size is not None and tsz == size:
            return tsz, True
        if size is None:
            return tsz, False
        have = max(have, tsz)
    part = _part(task)
    if part.exists():
        psz = part.stat().st_size
        if size is not None and psz >= size:
            return psz, psz == size
        have = max(have, psz)
    return have, False


def progress(preset, trees, root, platform=None):
    """Totals of the preset download from cached trees only; None while a tree is not cached yet."""
    tasks = plan(preset, trees, root, platform=platform, require_cache=True)
    if tasks is None:
        return None
    total = done = files_done = 0
    for task in tasks:
        size = task["size"] or 0
        have, complete = have_bytes(task)
        total += size
        done += have
        if complete and task["size"] is not None:
            files_done += 1
    return {"total": total, "done": done, "files": len(tasks), "files_done": files_done}


class Downloader:
    """Downloads the missing files of one preset into its local_dir, resuming partial files."""

    def __init__(self, trees, root, log=None):
        self.trees = trees
        self.root = Path(root)
        self.log = log or (lambda msg: None)

    @staticmethod
    def _url(task):
        return "%s/%s/resolve/%s/%s" % (
            HF, task["repo"], urllib.parse.quote(task["revision"], safe=""),
            urllib.parse.quote(task["path"], safe="/"))

    def _probe_size(self, task):
        try:
            req = urllib.request.Request(self._url(task), headers=_headers(), method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as resp:
                for name in ("Content-Length", "X-Linked-Size"):
                    val = str(resp.headers.get(name) or "").strip()
                    if val.isdigit() and int(val) > 0:
                        return int(val)
        except Exception as exc:
            self.log("probe %s: %r" % (task["path"], exc))
        return None

    @staticmethod
    def _total_from_response(resp, offset):
        cr = resp.headers.get("Content-Range") or ""
        m = re.search(r"/(\d+)\s*$", cr)
        if m:
            return int(m.group(1))
        cl = str(resp.headers.get("Content-Length") or "").strip()
        if resp.status == 200 and cl.isdigit():
            return int(cl)
        return None

    def _free_text(self):
        try:
            return "%.1f ГБ" % (shutil.disk_usage(self.root).free / (1024 ** 3))
        except OSError:
            return "неизвестно"

    def run(self, preset, state, cancel, platform=None):
        tasks = plan(preset, self.trees, self.root, platform=platform, require_cache=False)
        if not tasks:
            raise DownloadError("для этой модели не заданы файлы для скачивания")
        for task in tasks:
            if task.get("size") is None:
                got = self._probe_size(task)
                if got is not None:
                    task["size"] = got
        total = 0
        done = 0
        files_done = 0
        missing = 0
        for task in tasks:
            size = task["size"] or 0
            have, complete = have_bytes(task)
            total += size
            done += have
            if complete:
                files_done += 1
            elif task["size"] is not None:
                missing += max(0, task["size"] - have)
        if missing > 0:
            try:
                free = shutil.disk_usage(self.root).free
            except OSError:
                free = None
            if free is not None and free < missing + DISK_RESERVE:
                raise DownloadError("недостаточно места на диске: нужно скачать %.1f ГБ, свободно %.1f ГБ (нужен запас на запись)"
                                    % (missing / (1024 ** 3), free / (1024 ** 3)))
        state.update(total=total, done=done, files=len(tasks), files_done=files_done, current="", speed=0.0)
        for task in tasks:
            if cancel.is_set():
                raise Cancelled()
            have, complete = have_bytes(task)
            if complete:
                continue
            self._fetch(task, state, cancel)
            files_done += 1
            state.update(files_done=files_done, current="", speed=0.0)
        return total

    @staticmethod
    def _bump(part, best, attempts, threshold):
        cur = part.stat().st_size if part.exists() else 0
        if cur > best + threshold:
            return 0, cur
        return attempts + 1, max(best, cur)

    def _fetch(self, task, state, cancel):
        target = Path(task["target"])
        target.parent.mkdir(parents=True, exist_ok=True)
        part = _part(task)
        size = task["size"]
        state["current"] = task["path"]
        attempts = 0
        best = 0
        threshold = 4 << 20
        if size:
            threshold = max(1 << 18, min(threshold, size // 8))
        while True:
            if cancel.is_set():
                raise Cancelled()
            if target.exists():
                tsz = target.stat().st_size
                if size is None:
                    size = self._probe_size(task)
                    task["size"] = size
                if size is not None and tsz == size:
                    return
                if not part.exists():
                    os.replace(target, part)
            offset = part.stat().st_size if part.exists() else 0
            best = max(best, offset)
            if size is not None and offset >= size:
                if offset == size:
                    os.replace(part, target)
                    return
                state["done"] -= offset
                open(part, "wb").close()
                offset = 0
                best = 0
            url = self._url(task)
            headers = _headers({"Range": "bytes=%d-" % offset} if offset else None)
            req = urllib.request.Request(url, headers=headers)
            try:
                resp = urllib.request.urlopen(req, timeout=30)
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and size is not None and offset >= size:
                    os.replace(part, target)
                    return
                if exc.code in (401, 403):
                    raise DownloadError("доступ к %s запрещён (для закрытых репозиториев нужен HF_TOKEN)" % task["repo"])
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise DownloadError("HTTP %d при скачивании %s" % (exc.code, task["path"]))
                attempts, best = self._bump(part, best, attempts, threshold)
                if attempts > 8:
                    raise DownloadError("не скачивается %s: HTTP %d" % (task["path"], exc.code))
                time.sleep(min(20, 1.5 * attempts))
                continue
            except Exception as exc:
                attempts, best = self._bump(part, best, attempts, threshold)
                if attempts > 8:
                    raise DownloadError("сеть недоступна при скачивании %s: %s" % (task["path"], exc))
                self.log("download %s: %r, retry %d" % (task["path"], exc, attempts))
                time.sleep(min(20, 1.5 * attempts))
                continue
            try:
                if resp.status == 200 and offset:
                    old = part.stat().st_size if part.exists() else 0
                    state["done"] -= old
                    open(part, "wb").close()
                    offset = 0
                if size is None:
                    derived = self._total_from_response(resp, offset)
                    if derived is not None:
                        size = derived
                        task["size"] = size
                mode = "ab" if offset else "wb"
                with open(part, mode) as out:
                    last_t = time.time()
                    last_done = state["done"]
                    while True:
                        if cancel.is_set():
                            raise Cancelled()
                        try:
                            chunk = resp.read(CHUNK)
                        except Exception as exc:
                            if cancel.is_set():
                                raise Cancelled()
                            raise DownloadError("обрыв связи: %s" % exc)
                        if not chunk:
                            break
                        try:
                            out.write(chunk)
                        except OSError as exc:
                            raise DiskFullError("ошибка записи на диск: %s (свободно %s)" % (exc, self._free_text()))
                        state["done"] += len(chunk)
                        now = time.time()
                        if now - last_t >= 0.5:
                            state["speed"] = (state["done"] - last_done) / (now - last_t)
                            last_t, last_done = now, state["done"]
            except Cancelled:
                raise
            except DiskFullError:
                raise
            except DownloadError as exc:
                attempts, best = self._bump(part, best, attempts, threshold)
                self.log("stream %s: %s, retry %d" % (task["path"], exc, attempts))
                if attempts > 8:
                    raise
                time.sleep(min(20, 1.5 * attempts))
                continue
            except Exception as exc:
                attempts, best = self._bump(part, best, attempts, threshold)
                self.log("stream %s: %r, retry %d" % (task["path"], exc, attempts))
                if attempts > 8:
                    raise DownloadError("не скачивается %s: %s" % (task["path"], exc))
                time.sleep(min(20, 1.5 * attempts))
                continue
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
            final = part.stat().st_size if part.exists() else 0
            if size is None:
                size = self._probe_size(task) or self._total_from_response(resp, offset)
                task["size"] = size
            if size is None:
                raise DownloadError("не удалось подтвердить размер %s — файл не переименован" % task["path"])
            if final == size:
                os.replace(part, target)
                return
            if final > size:
                state["done"] -= final
                open(part, "wb").close()
            attempts, best = self._bump(part, best, attempts, threshold)
            if attempts > 8:
                raise DownloadError("%s скачался не полностью: %d из %d байт" % (task["path"], final, size))
            time.sleep(1.5)
