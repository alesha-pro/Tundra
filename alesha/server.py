"""Alesha model switcher for Tundra.

Supervisor + HTTP reverse proxy on 127.0.0.1:8080:
  * forwards every request to the internal Tundra server on 127.0.0.1:18080;
  * injects alesha/panel.js (the model dropdown) into the Tundra web page;
  * switches presets from presets.json by stopping the Tundra child and starting
    it with another run config plus optional CLI flags (for example --cvec FILE:1.0);
  * downloads missing model files from Hugging Face (resumable) and builds the run
    config through Tundra's own prepare module or launch.py on first use.

Tundra release files are left untouched: everything lives in the alesha/ folder.
Model artifacts that Tundra's own prepare module writes under models/ are the
only files created outside it (no run config is written into the release root).
"""
from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from download import Cancelled, Downloader, Trees, platform_ok, progress

ALESHA = Path(__file__).resolve().parent
ROOT = ALESHA.parent
CONFIGS = ALESHA / "configs"
LOGS = ALESHA / "logs"
CACHE = ALESHA / "cache" / "hf"
STATE_FILE = ALESHA / "state.json"
PRESETS_FILE = ALESHA / "presets.json"
PANEL_JS = ALESHA / "panel.js"
SUP_LOG = LOGS / "supervisor.log"
MCP_CONFIG = ALESHA / "mcp.json"

LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = 8080
UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = 18080
MAX_BODY = 256 << 20
UPSTREAM_TIMEOUT = float(os.environ.get("ALESHA_UPSTREAM_TIMEOUT", "900") or 900)
GIB = 1024 ** 3
DISK_RESERVE_GB = 2.0
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
       "te", "trailers", "transfer-encoding", "upgrade", "content-length"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

LOADING_HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="2"><title>Tundra - загрузка модели</title>
<style>body{font:16px system-ui;background:#0b1220;color:#e2e8f0;display:grid;place-items:center;height:100vh;margin:0}
div{text-align:center}h1{font-size:20px;font-weight:600}p{opacity:.7}</style></head>
<body><div><h1>Модель загружается…</h1><p>Страница обновится сама, когда движок будет готов.</p></div></body></html>"""

RECOVERY_HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Tundra - выбор модели</title>
<style>body{margin:0;font:16px system-ui;background:#0b1220;color:#e2e8f0;min-height:100vh;display:grid;place-items:center}
.r{max-width:520px;padding:28px;text-align:center}h1{font-size:20px;font-weight:600;margin:0 0 10px}
p{opacity:.75;line-height:1.45;margin:0 0 6px}
#alesha-standalone{position:fixed;top:12px;right:12px;z-index:9998}</style></head>
<body><div class="r"><h1>Tundra не запущена</h1>
<p id="alesha-recovery-text">Выберите модель в меню справа. Недостающие файлы можно скачать прямо из меню.</p>
<p>Переключение перезапускает движок Tundra.</p></div>
<div id="alesha-standalone"></div>
<script src="/alesha/panel.js" defer></script></body></html>"""


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + str(msg)
    try:
        with open(SUP_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    try:
        sys.stderr.write("[alesha] " + line + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False


def detect_ram_gb():
    try:
        if sys.platform == "win32":
            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return round(m.ullTotalPhys / GIB, 1)
        elif Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) * 1024 / GIB, 1)
    except Exception:
        pass
    return None


def detect_vram_gb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=6, creationflags=CREATE_NO_WINDOW)
        vals = []
        for line in (r.stdout or "").splitlines():
            line = line.strip()
            try:
                vals.append(float(line))
            except ValueError:
                pass
        if vals:
            return round(max(vals) / 1024.0, 1)
    except Exception:
        pass
    return None


def detect_hardware():
    try:
        free = round(shutil.disk_usage(ROOT).free / GIB, 1)
    except OSError:
        free = None
    return {"vram_gb": detect_vram_gb(), "ram_gb": detect_ram_gb(), "free_disk_gb": free}


class Job:
    """One download/prepare/switch task started from the panel."""

    def __init__(self, pid: str):
        self.id = pid
        self.state = "queued"
        self.message = ""
        self.total = 0
        self.done = 0
        self.files = 0
        self.files_done = 0
        self.current = ""
        self.speed = 0.0
        self.cancel = threading.Event()
        self.thread = None

    def snap(self) -> dict:
        return {"state": self.state, "done": self.done, "total": self.total, "files": self.files,
                "files_done": self.files_done, "current": self.current,
                "speed": round(self.speed, 1), "message": self.message}


class Supervisor:
    def __init__(self):
        self.lock = threading.RLock()
        self.start_lock = threading.RLock()
        self.config_lock = threading.RLock()
        self.proc = None
        self.logf = None
        self.active = None
        self.candidate = None
        self.phase = "idle"
        self.message = ""
        self.presets = []
        self.by_id = {}
        self.default = None
        self.fallback = None
        self.trees = Trees(CACHE)
        self.downloads = {}
        self._hw = None
        self._hw_at = 0.0
        self.load_presets()
        self.active = self.pick_default()
        threading.Thread(target=self._warm_trees, daemon=True).start()

    def hardware(self):
        now = time.time()
        if self._hw is None or now - self._hw_at > 20:
            self._hw_at = now
            self._hw = detect_hardware()
        return dict(self._hw)

    def load_presets(self):
        data = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        self.presets = data["presets"]
        self.by_id = {p["id"]: p for p in self.presets}
        self.default = data.get("default")
        self.fallback = data.get("fallback")

    def _warm_trees(self):
        """Cache file lists of the repositories so the panel can show sizes and progress."""
        seen = set()
        for p in self.presets:
            for entry in p.get("download") or []:
                if not platform_ok(entry.get("platform"), sys.platform):
                    continue
                key = (entry["repo"], entry.get("revision") or "main")
                if key in seen:
                    continue
                seen.add(key)
                try:
                    self.trees.tree(*key)
                except Exception as exc:
                    log("tree %s: %s" % (entry["repo"], exc))

    @staticmethod
    def _build_present(name: str) -> bool:
        stem = name.replace("_", "-")
        pats = ["tundra-%s*" % stem, "tundra-%s*" % name,
                "engine/build/*%s*/tundra*" % stem, "engine/build/*%s*/tundra*" % name]
        for pat in pats:
            try:
                if any(ROOT.glob(pat)):
                    return True
            except (ValueError, OSError):
                pass
        return False

    def unsupported_reason(self, preset):
        if not platform_ok(preset.get("platforms"), sys.platform):
            return "только Linux"
        build = preset.get("build")
        if build and not self._build_present(build):
            return "нужен билд %s — его нет в этой сборке Tundra" % build
        return None

    def supported(self, preset) -> bool:
        return self.unsupported_reason(preset) is None

    def available(self, preset) -> bool:
        if not self.supported(preset):
            return False
        for req in preset.get("requires") or []:
            try:
                found = any(ROOT.glob(req))
            except (ValueError, OSError):
                found = False
            if not found:
                return False
        return True

    def _fit_info(self, preset, prog, hw):
        res = preset.get("resources") or {}
        issues = []
        vram_ok = ram_ok = disk_ok = None
        need_bytes = None
        if prog is not None:
            need_bytes = max(0, prog["total"] - prog["done"])
        if res.get("vram_gb") is not None and hw.get("vram_gb") is not None:
            vram_ok = float(hw["vram_gb"]) >= float(res["vram_gb"])
            if not vram_ok:
                issues.append("нужно ~%s ГБ видеопамяти (на этом ПК %s ГБ)" % (res["vram_gb"], hw["vram_gb"]))
        if res.get("ram_gb") is not None and hw.get("ram_gb") is not None:
            ram_ok = float(hw["ram_gb"]) >= float(res["ram_gb"])
            if not ram_ok:
                issues.append("нужно ~%s ГБ оперативной памяти (на этом ПК %s ГБ)" % (res["ram_gb"], hw["ram_gb"]))
        free = hw.get("free_disk_gb")
        if prog is not None and free is not None and need_bytes is not None:
            need_gb = need_bytes / GIB
            need_total = need_gb + float(res.get("disk_extra_gb") or 0.0) + (DISK_RESERVE_GB if need_bytes > 0 else 0.0)
            disk_ok = float(free) >= need_total
            if not disk_ok:
                issues.append("не хватает места на диске: нужно ~%.1f ГБ, свободно %.1f ГБ" % (need_total, free))
        checks = [x for x in (vram_ok, ram_ok, disk_ok) if x is not None]
        fits = None if not checks else all(checks)
        return {"fits": fits, "issues": issues, "disk_ok": disk_ok, "vram_ok": vram_ok, "ram_ok": ram_ok,
                "need_gb": None if need_bytes is None else round(need_bytes / GIB, 2)}

    def pick_default(self):
        saved = None
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if data.get("active"):
                saved = data["active"]
        except Exception:
            pass
        cands = [saved, self.default, self.fallback]
        cands.append(self.presets[0]["id"] if self.presets else None)
        for cand in cands:
            if cand and cand in self.by_id and self.available(self.by_id[cand]):
                return cand
        return None

    def save_state(self, pid: str):
        try:
            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps({"active": pid}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, STATE_FILE)
        except OSError as e:
            log("state write failed: %s" % e)

    def _active_job(self, exclude=None):
        for job in self.downloads.values():
            if job.id != exclude and job.state in ("queued", "downloading", "preparing"):
                return job
        return None

    def page_is_loading(self) -> bool:
        with self.lock:
            if self.phase in ("starting", "switching", "preparing"):
                return True
            return self.proc is not None and self.proc.poll() is None

    def status(self) -> dict:
        hw = self.hardware()
        with self.lock:
            if self.phase == "ready" and (self.proc is None or self.proc.poll() is not None):
                self.phase = "error"
                self.message = "Движок Tundra остановился сам — выберите модель заново"
            items = []
            for p in self.presets:
                item = {"id": p["id"], "model": p.get("model", ""), "title": p["title"],
                        "short": p.get("short", ""), "hint": p.get("hint", ""), "tech": p.get("tech", ""),
                        "thinking": p.get("thinking"),
                        "tier": p.get("tier", "catalog"), "warning": p.get("warning") or "",
                        "resources": p.get("resources") or {},
                        "size": None, "missing": None, "download": None}
                unsupported = self.unsupported_reason(p)
                item["supported"] = unsupported is None
                item["unsupported"] = unsupported or ""
                item["available"] = self.available(p)
                prog = progress(p, self.trees, ROOT)
                fit = self._fit_info(p, prog, hw)
                item["fits"] = fit["fits"]
                item["disk_ok"] = fit["disk_ok"]
                item["issues"] = fit["issues"]
                item["need_gb"] = fit["need_gb"]
                if prog is not None:
                    item["size"] = prog["total"]
                    item["missing"] = max(0, prog["total"] - prog["done"])
                job = self.downloads.get(p["id"])
                if job is not None:
                    item["download"] = job.snap()
                items.append(item)
            return {"ok": True, "active": self.active, "phase": self.phase, "message": self.message,
                    "candidate": self.candidate, "hardware": hw,
                    "mcp": {"present": MCP_CONFIG.is_file(), "path": str(MCP_CONFIG)},
                    "presets": items}

    def _log_tail(self, preset_id: str, n: int = 8) -> str:
        try:
            data = (LOGS / (preset_id + ".log")).read_bytes()[-8000:]
            lines = [l for l in data.decode("utf-8", "replace").splitlines() if l.strip()]
            return " | ".join(lines[-n:])[:800]
        except OSError:
            return ""

    def _spawn(self, preset):
        cfg = CONFIGS / preset["config"]
        cmd = [sys.executable, "-u", str(ROOT / "terminal" / "strata.py"), "serve", "--config", str(cfg)]
        cmd += [str(a) for a in preset.get("extra_args", [])]
        mcp = MCP_CONFIG.is_file()
        if mcp:
            cmd += ["--mcp-config", str(MCP_CONFIG)]
        logf = open(LOGS / (preset["id"] + ".log"), "ab")
        logf.write(("\n===== %s start %s =====\n" % (preset["id"], time.strftime("%Y-%m-%d %H:%M:%S"))).encode("utf-8"))
        logf.flush()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                creationflags=CREATE_NO_WINDOW, env=env)
        self.proc = proc
        self.logf = logf
        log("spawned %s pid=%s%s" % (preset["id"], proc.pid, " (mcp)" if mcp else ""))

    def _kill_child(self):
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                               creationflags=CREATE_NO_WINDOW, timeout=30)
            except Exception as e:
                log("taskkill failed: %s" % e)
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            log("stopped pid=%s" % proc.pid)
        if self.logf is not None:
            try:
                self.logf.close()
            except Exception:
                pass
            self.logf = None
        deadline = time.time() + 25
        while time.time() < deadline:
            if not port_open(UPSTREAM_PORT):
                return True
            time.sleep(0.5)
        log("port %d still busy after kill" % UPSTREAM_PORT)
        return False

    def _abort_proc(self, proc):
        if proc is not None and proc.poll() is None:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                               creationflags=CREATE_NO_WINDOW, timeout=30)
            except Exception as e:
                log("taskkill failed: %s" % e)
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            log("aborted failed start pid=%s" % proc.pid)
        if self.proc is proc:
            self.proc = None
        if self.logf is not None:
            try:
                self.logf.close()
            except Exception:
                pass
            self.logf = None

    @staticmethod
    def _expected_model(preset):
        try:
            cfg = json.loads((CONFIGS / preset["config"]).read_text(encoding="utf-8"))
        except Exception:
            return None
        name = cfg.get("model_name")
        return str(name).lower() if name else None

    def _wait_ready(self, preset, proc, timeout=300.0):
        deadline = time.time() + timeout
        expected = self._expected_model(preset)
        mismatch_logged = False
        while time.time() < deadline:
            if proc is None or proc.poll() is not None:
                code = None if proc is None else proc.returncode
                tail = self._log_tail(preset["id"])
                return False, "Движок завершился (код %s). %s" % (code, tail)
            try:
                conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=3)
                conn.request("GET", "/health")
                r = conn.getresponse()
                body = r.read()
                conn.close()
                if r.status == 200:
                    j = json.loads(body.decode("utf-8", "replace"))
                    if proc.poll() is not None:
                        continue
                    if j.get("loaded"):
                        got = str(j.get("model") or j.get("model_name") or "").lower()
                        if expected and got and got != expected:
                            if not mismatch_logged:
                                log("health model %r while waiting for %r; ignoring" % (got, expected))
                                mismatch_logged = True
                        else:
                            return True, j
            except Exception:
                pass
            time.sleep(1.0)
        return False, "Модель не загрузилась за %d с" % int(timeout)

    @staticmethod
    def _template_sha(tpl_name: str):
        try:
            return hashlib.sha256((CONFIGS / "templates" / tpl_name).read_bytes()).hexdigest()
        except OSError:
            return None

    def _find_preset_by_config(self, cfg_name: str):
        for p in self.presets:
            if p.get("config") == cfg_name:
                return p
        return None

    def _write_config(self, cfg_path, cfg):
        CONFIGS.mkdir(parents=True, exist_ok=True)
        tmp = cfg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, cfg_path)

    def _needs_config(self, preset) -> bool:
        cfg_path = CONFIGS / preset["config"]
        base = preset.get("base_config")
        if base:
            base_preset = self._find_preset_by_config(base)
            if base_preset is not None and self._needs_config(base_preset):
                return True
        if not cfg_path.exists():
            return True
        tpl = preset.get("template")
        if tpl:
            side = cfg_path.with_suffix(".src.json")
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
                return meta.get("template") != tpl or meta.get("sha256") != self._template_sha(tpl)
            except (OSError, ValueError):
                return True
        return False

    def _ensure_config(self, preset):
        """Build alesha/configs/<config> through Tundra's own prepare module or launch.py."""
        with self.config_lock:
            cfg_path = CONFIGS / preset["config"]
            base = preset.get("base_config")
            if base:
                base_preset = self._find_preset_by_config(base)
                if base_preset is None:
                    raise RuntimeError("не найден базовый пресет для конфига %s" % base)
                self._ensure_config(base_preset)
                if not self._needs_config(preset):
                    return
                cfg = json.loads((CONFIGS / base).read_text(encoding="utf-8"))
                cfg["port"] = UPSTREAM_PORT
                cfg["host"] = UPSTREAM_HOST
                self._write_config(cfg_path, cfg)
                log("config copied from %s: %s" % (base, cfg_path))
                return
            if not self._needs_config(preset):
                return
            prep = preset.get("prepare")
            tpl = preset.get("template")
            if not prep and not tpl:
                raise RuntimeError("нет конфига %s, а правило его сборки не задано" % preset["config"])
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            side_meta = {}
            if tpl:
                cfg = json.loads((CONFIGS / "templates" / tpl).read_text(encoding="utf-8"))
                exe = cfg.get("exe")
                if isinstance(exe, str) and os.name != "nt" and exe.lower().endswith(".exe"):
                    cfg["exe"] = exe[:-4]
                side_meta = {"template": tpl, "sha256": self._template_sha(tpl)}
            elif prep.get("profile"):
                profile = str(prep["profile"])
                code = (
                    "import json, sys; "
                    "sys.path.insert(0, 'configs'); "
                    "import prepare; "
                    "sys.stdout.write('\\nALESHA_CFG\\n' + json.dumps(prepare.prepare(%r)))"
                ) % profile
                cmd = [sys.executable, "-u", "-c", code]
                log("prepare: %s (module mode)" % profile)
                r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=3600, env=env)
                if r.returncode != 0:
                    tail = " | ".join((r.stderr or r.stdout or "").strip().splitlines()[-6:])
                    raise RuntimeError("prepare %s завершился с кодом %d: %s" % (profile, r.returncode, tail[:400]))
                marker = "\nALESHA_CFG\n"
                if marker not in (r.stdout or ""):
                    raise RuntimeError("prepare %s не вернул конфиг: %s" % (profile, (r.stdout or "")[-200:]))
                raw = r.stdout.rsplit(marker, 1)[1].strip().splitlines()[0]
                cfg = json.loads(raw)
                side_meta = {"prepare": prep}
            elif prep.get("launch"):
                l = prep["launch"]
                cmd = [sys.executable, "-u", "configs/launch.py", str(int(l.get("cards", 1))),
                       "--weights", str(l.get("weights", ".")), "--context", str(int(l.get("context", 262144))),
                       "--print-config"]
                if l.get("model"):
                    cmd += ["--model", str(l["model"])]
                log("launch: %s" % " ".join(cmd))
                r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=300, env=env)
                if r.returncode != 0:
                    tail = " | ".join((r.stderr or r.stdout or "").strip().splitlines()[-6:])
                    raise RuntimeError("launch.py завершился с кодом %d: %s" % (r.returncode, tail[:400]))
                cfg = json.loads(r.stdout.strip().splitlines()[-1])
                side_meta = {"prepare": prep}
            else:
                raise RuntimeError("неизвестное правило сборки конфига")
            cfg["port"] = UPSTREAM_PORT
            cfg["host"] = UPSTREAM_HOST
            self._write_config(cfg_path, cfg)
            if side_meta:
                try:
                    side = cfg_path.with_suffix(".src.json")
                    tmp = side.with_suffix(".tmp")
                    tmp.write_text(json.dumps(side_meta, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, side)
                except OSError as e:
                    log("sidecar write failed: %s" % e)
            log("config written: %s" % cfg_path)

    def start_initial(self):
        with self.lock:
            pid = self.active
            if not pid:
                self.phase = "empty"
                self.message = "Модель не выбрана — откройте меню и выберите модель"
                return
            self.phase = "starting"
            self.message = "Загружаю модель…"
        threading.Thread(target=self._do_start, args=(pid, False), daemon=True).start()

    def select(self, pid: str, confirm: bool = False):
        with self.lock:
            preset = self.by_id.get(pid)
            if preset is None:
                return 404, "неизвестный пресет"
            reason = self.unsupported_reason(preset)
            if reason:
                return 409, "эта модель недоступна: " + reason
            if self.phase in ("starting", "switching", "preparing"):
                return 409, "уже выполняется запуск или переключение"
            active = self._active_job()
            if active is not None and active.id != pid:
                other = self.by_id.get(active.id, {}).get("title", active.id)
                return 409, "сначала дождитесь или остановите скачивание: %s" % other
            if not self.available(preset):
                job = self.downloads.get(pid)
                if job is not None and job.state in ("queued", "downloading", "preparing"):
                    return 200, {"ok": True, "id": pid, "phase": "downloading"}
                prog = progress(preset, self.trees, ROOT)
                fit = self._fit_info(preset, prog, self.hardware())
                if fit["disk_ok"] is False:
                    return 409, "; ".join(fit["issues"]) or "недостаточно места на диске"
                if not confirm:
                    missing_gb = fit["need_gb"]
                    msg = ("Скачать модель (~%.1f ГБ) и переключиться?" % missing_gb) if missing_gb else "Скачать модель и переключиться?"
                    return 200, {"ok": False, "need_confirm": True, "id": pid,
                                 "title": preset.get("title", pid),
                                 "size": None if prog is None else max(0, prog["total"] - prog["done"]),
                                 "size_gb": missing_gb, "issues": fit["issues"],
                                 "warning": preset.get("warning") or "", "message": msg}
                job = Job(pid)
                job.state = "downloading"
                job.message = "Начинаю загрузку…"
                self.downloads[pid] = job
                job.thread = threading.Thread(target=self._download_job, args=(pid,), daemon=True)
                job.thread.start()
                log("select %s: files missing, download started" % pid)
                return 200, {"ok": True, "id": pid, "phase": "downloading"}
            self.candidate = pid
            need_prepare = self._needs_config(preset)
            self.phase = "preparing" if need_prepare else "switching"
            self.message = "Готовлю конфиг модели…" if need_prepare else "Переключаю модель…"
            phase = self.phase
        log("select %s" % pid)
        threading.Thread(target=self._do_start, args=(pid, True), daemon=True).start()
        return 200, {"ok": True, "id": pid, "phase": phase}

    def cancel(self, pid: str):
        with self.lock:
            job = self.downloads.get(pid)
            if job is None or job.state not in ("queued", "downloading"):
                return 409, "сейчас эта модель не скачивается"
            job.cancel.set()
        log("cancel %s" % pid)
        return 200, {"ok": True, "id": pid}

    def _download_job(self, pid: str):
        preset = self.by_id[pid]
        job = self.downloads[pid]
        dl = Downloader(self.trees, ROOT, log=log)
        try:
            dl.run(preset, job.__dict__, job.cancel)
        except Cancelled:
            job.state = "cancelled"
            job.current = ""
            job.speed = 0.0
            log("download cancelled: %s" % pid)
            return
        except Exception as e:
            job.state = "error"
            job.message = str(e)[:500]
            job.speed = 0.0
            log("download error %s: %s" % (pid, e))
            return
        job.state = "preparing"
        job.message = "Файлы скачаны, готовлю конфиг…"
        try:
            self._ensure_config(preset)
        except Exception as e:
            job.state = "error"
            job.message = str(e)[:500]
            log("prepare error %s: %s" % (pid, e))
            return
        if job.cancel.is_set():
            job.state = "cancelled"
            return
        with self.lock:
            if self.phase in ("starting", "switching", "preparing"):
                job.state = "error"
                job.message = "скачивание закончено, но сейчас идёт другое переключение — выберите модель ещё раз"
                return
            self.candidate = pid
            self.phase = "switching"
            self.message = "Переключаю модель…"
        log("download done, switching to %s" % pid)
        self._do_start(pid, True)
        if self.phase == "ready" and self.active == pid:
            job.state = "done"
        else:
            job.state = "error"
            job.message = (self.message or "не удалось запустить модель")[:500]

    def _do_start(self, pid: str, restart: bool):
        with self.start_lock:
            preset = self.by_id.get(pid)
            if preset is None:
                with self.lock:
                    self.phase = "error"
                    self.candidate = None
                    self.message = "неизвестный пресет %s" % pid
                return
            prev = self.active
            try:
                if self._needs_config(preset):
                    with self.lock:
                        self.phase = "preparing"
                        self.message = "Готовлю конфиг модели…"
                    try:
                        self._ensure_config(preset)
                    except Exception as e:
                        with self.lock:
                            self.phase = "error"
                            self.candidate = None
                            self.message = str(e)[:900]
                        log("config error %s: %s" % (pid, e))
                        return
                if restart:
                    if not self._kill_child():
                        with self.lock:
                            self.phase = "error"
                            self.candidate = None
                            self.message = "не удалось остановить движок: порт %d всё ещё занят другим процессом" % UPSTREAM_PORT
                        log("restart refused: port %d still busy" % UPSTREAM_PORT)
                        return
                else:
                    if port_open(UPSTREAM_PORT):
                        with self.lock:
                            self.phase = "error"
                            self.candidate = None
                            self.message = "порт %d уже занят другим процессом Tundra; остановите его и перезапустите alesha/server.py" % UPSTREAM_PORT
                        log("initial start refused: port %d busy" % UPSTREAM_PORT)
                        return
                with self.lock:
                    self.phase = "switching" if restart else "starting"
                    self.message = "Переключаю модель…" if restart else "Загружаю модель…"
                    self._spawn(preset)
                    proc = self.proc
                ok, info = self._wait_ready(preset, proc)
                if ok:
                    with self.lock:
                        self.active = pid
                        self.candidate = None
                        self.phase = "ready"
                        self.message = "Готово: " + preset["title"] + " · контекст " + str(info.get("max_context", "?")) + " токенов"
                        self.save_state(pid)
                    log("ready %s: %s" % (pid, json.dumps(info, ensure_ascii=False)[:300]))
                    return
                self._abort_proc(proc)
                failure = str(info)[:900]
                log("error %s: %s" % (pid, failure))
                if restart and prev and prev != pid:
                    prev_preset = self.by_id.get(prev)
                    if prev_preset is not None and self.available(prev_preset) and self.supported(prev_preset):
                        log("rollback to %s after failed %s" % (prev, pid))
                        with self.lock:
                            self.phase = "switching"
                            self.message = "Не получилось: возвращаю прежнюю модель…"
                            self._spawn(prev_preset)
                            proc2 = self.proc
                        ok2, info2 = self._wait_ready(prev_preset, proc2)
                        if ok2:
                            with self.lock:
                                self.candidate = None
                                self.phase = "ready"
                                self.active = prev
                                self.message = ("Не удалось включить %s: %s. Вернул прежнюю модель."
                                                % (preset.get("short") or pid, failure[:300]))
                            log("rollback ready %s" % prev)
                            return
                        self._abort_proc(proc2)
                        failure = failure + " · откат на прежнюю модель тоже не удался: " + str(info2)[:400]
                with self.lock:
                    self.phase = "error"
                    self.candidate = None
                    if not restart:
                        self.active = None
                    self.message = failure
            except Exception as e:
                with self.lock:
                    self.phase = "error"
                    self.candidate = None
                    self.message = "ошибка запуска: %r" % (e,)
                log("exception %s: %r" % (pid, e))


SUP = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "alesha-switch/1.0"

    def log_message(self, fmt, *args):
        pass

    # ---------------------------------------------------------------- helpers
    def _json(self, code, obj, extra_headers=None):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response_only(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _html_page(self, html, code, method):
        data = html.encode("utf-8")
        self.send_response_only(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if method != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _read_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            data = bytearray()
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    break
                try:
                    size = int(line.split(b";")[0].strip() or b"0", 16)
                except ValueError:
                    break
                if size == 0:
                    while True:
                        l2 = self.rfile.readline(65536)
                        if not l2 or l2 in (b"\r\n", b"\n"):
                            break
                    break
                chunk = self.rfile.read(size)
                if not chunk:
                    break
                data += chunk
                self.rfile.read(2)
                if len(data) > MAX_BODY:
                    break
            return bytes(data)
        cl = self.headers.get("Content-Length")
        if cl:
            try:
                n = int(cl)
            except ValueError:
                return b""
            if n <= 0:
                return b""
            return self.rfile.read(min(n, MAX_BODY))
        return b""

    def _local_post_ok(self) -> bool:
        """Reject control POSTs whose Host/Origin are not this local page (DNS rebinding)."""
        host = (self.headers.get("Host") or "").strip().lower()
        if not host:
            return False
        hp = urlsplit("//" + host)
        try:
            port = hp.port
        except ValueError:
            return False
        if (hp.hostname or "").lower() not in LOCAL_HOSTS or port != LISTEN_PORT:
            return False
        origin = self.headers.get("Origin")
        if origin:
            op = urlsplit(origin)
            try:
                oport = op.port
            except ValueError:
                return False
            if op.scheme != "http" or (op.hostname or "").lower() not in LOCAL_HOSTS or oport != LISTEN_PORT:
                return False
        return True

    def _drain_body(self):
        """Consume a small request body before an early error response so Windows does not reset the socket."""
        try:
            cl = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            cl = 0
        if 0 < cl <= (1 << 20):
            try:
                self.rfile.read(cl)
            except Exception:
                pass

    def _json_post(self):
        """Read a small JSON body posted by the local page; (obj, error_response_sent)."""
        if not (self.headers.get("Content-Type", "").startswith("application/json")):
            self._drain_body()
            self._json(415, {"error": {"message": "send application/json"}})
            return None, True
        if not self._local_post_ok():
            self._drain_body()
            self._json(403, {"error": {"message": "only from the local page"}})
            return None, True
        try:
            body = self._read_body()
            obj = json.loads(body.decode("utf-8") if body else "{}")
            if not isinstance(obj, dict):
                raise ValueError("not an object")
            return obj, False
        except Exception:
            self._json(400, {"error": {"message": "bad json"}})
            return None, True

    # --------------------------------------------------------------- routing
    def do_GET(self):
        self._handle("GET")

    def do_HEAD(self):
        self._handle("HEAD")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_PATCH(self):
        self._handle("PATCH")

    def do_DELETE(self):
        self._handle("DELETE")

    def do_OPTIONS(self):
        self._handle("OPTIONS")

    def _handle(self, method):
        try:
            path = self.path.split("?")[0]
            if path.startswith("/alesha/"):
                self._own(method, path)
            else:
                self._proxy(method)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception as e:
            log("handler error %s %s: %r" % (method, self.path, e))
            try:
                self._json(502, {"error": {"type": "server_error", "message": "proxy error: %s" % e}})
            except Exception:
                pass

    # ------------------------------------------------------------ own routes
    def _own(self, method, path):
        if path in ("/alesha/status", "/alesha/presets") and method in ("GET", "HEAD"):
            self._json(200, SUP.status())
            return
        if path == "/alesha/panel.js" and method in ("GET", "HEAD"):
            data = PANEL_JS.read_bytes()
            self.send_response_only(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if method == "GET":
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        if path == "/alesha/select" and method == "POST":
            obj, failed = self._json_post()
            if failed:
                return
            code, res = SUP.select(str(obj.get("id") or ""), bool(obj.get("confirm")))
            self._json(code, res if isinstance(res, dict) else {"error": {"message": res}})
            return
        if path == "/alesha/cancel" and method == "POST":
            obj, failed = self._json_post()
            if failed:
                return
            code, res = SUP.cancel(str(obj.get("id") or ""))
            self._json(code, res if isinstance(res, dict) else {"error": {"message": res}})
            return
        self._json(404, {"error": {"message": "not found"}})

    # --------------------------------------------------------------- proxying
    def _proxy(self, method):
        path = self.path
        body = b""
        if (method in ("POST", "PUT", "PATCH", "DELETE")
                or self.headers.get("Content-Length") or self.headers.get("Transfer-Encoding")):
            body = self._read_body()
        hdrs = {}
        for k, v in self.headers.items():
            lk = k.lower()
            if lk in HOP or lk == "accept-encoding":
                continue
            hdrs[k] = v
        if body or method in ("POST", "PUT", "PATCH"):
            hdrs["Content-Length"] = str(len(body))
        hdrs["Connection"] = "close"
        inject = (method in ("GET", "HEAD") and path.split("?")[0] == "/")
        # Tundra's server does not implement HEAD (it answers 501), so answer a HEAD from the GET
        # representation: upstream status and headers, no body, length of what GET would send.
        up_method = "GET" if method == "HEAD" else method
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=UPSTREAM_TIMEOUT)
            conn.request(up_method, path, body=(body if body else (b"" if method in ("POST", "PUT", "PATCH") else None)), headers=hdrs)
            resp = conn.getresponse()
        except (socket.timeout, TimeoutError) as e:
            log("upstream timeout %s %s after %ss: %r" % (method, path, UPSTREAM_TIMEOUT, e))
            self._upstream_timeout(method, path, e)
            return
        except (ConnectionRefusedError, ConnectionResetError, http.client.RemoteDisconnected,
                http.client.BadStatusLine, OSError) as e:
            self._upstream_down(method, path, e)
            return
        try:
            if method == "HEAD":
                self._head_from_get(resp, inject)
            elif inject:
                data = resp.read()
                self._send_buffered(resp, data, inject_html=True)
            else:
                self._relay_stream(resp)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _upstream_down(self, method, path, exc):
        if method in ("GET", "HEAD") and path.split("?")[0] == "/":
            loading = SUP is not None and SUP.page_is_loading()
            self._html_page(LOADING_HTML if loading else RECOVERY_HTML, 503, method)
            return
        self._json(503, {"error": {"type": "server_error", "message": "Tundra is starting or switching the model, retry shortly"}},
                   extra_headers={"Retry-After": 2})

    def _upstream_timeout(self, method, path, exc):
        if method in ("GET", "HEAD") and path.split("?")[0] == "/":
            self._html_page(RECOVERY_HTML, 504, method)
            return
        self._json(504, {"error": {"type": "timeout", "message": "Движок Tundra не ответил за %d с" % int(UPSTREAM_TIMEOUT)}},
                   extra_headers={"Retry-After": 5})

    def _thinking_boot(self) -> str:
        """Head script: offer the active preset's preferred thinking level without writing it into the shared
        localStorage. Tundra's page keeps its own saved choice; the first save by the page drops the shim."""
        try:
            preset = SUP.by_id.get(SUP.active) if SUP is not None else None
            value = (preset or {}).get("thinking")
        except Exception:
            value = None
        if not isinstance(value, str) or not value:
            return ""
        return ("<script>(function(){try{var k='tundra.sampling';"
                "if(localStorage.getItem(k)||localStorage.getItem('strata.sampling'))return;"
                "var P=Storage.prototype,gi=P.getItem,si=P.setItem,used=false;"
                "P.getItem=function(key){if(!used&&key===k&&gi.call(this,key)===null)return JSON.stringify({thinking:%s,samplingVersion:1});"
                "return gi.apply(this,arguments);};"
                "P.setItem=function(key,val){if(key===k){used=true;P.getItem=gi;P.setItem=si;}return si.apply(this,arguments);};"
                "}catch(e){}})();</script>") % json.dumps(value)

    def _render_html(self, data):
        html = data.decode("utf-8", "replace")
        boot = self._thinking_boot()
        if boot:
            if "</head>" in html:
                html = html.replace("</head>", boot + "\n</head>", 1)
            else:
                html = boot + html
        tag = '<script src="/alesha/panel.js" defer></script>'
        if "</body>" in html:
            html = html.replace("</body>", tag + "\n</body>", 1)
        else:
            html += tag
        return html.encode("utf-8")

    def _head_from_get(self, resp, inject):
        ctype = resp.getheader("Content-Type", "") or ""
        length = None
        if inject and resp.status == 200 and "text/html" in ctype:
            length = len(self._render_html(resp.read()))
        elif not resp.chunked:
            cl = resp.getheader("Content-Length")
            if cl is not None:
                try:
                    length = int(cl)
                except ValueError:
                    length = None
            else:
                length = resp.length
        self.send_response_only(resp.status, resp.reason or "")
        for k, v in resp.getheaders():
            if k.lower() in HOP:
                continue
            self.send_header(k, v)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _send_buffered(self, resp, data, inject_html=False):
        ctype = resp.getheader("Content-Type", "") or ""
        if inject_html and resp.status == 200 and "text/html" in ctype:
            data = self._render_html(data)
        self.send_response_only(resp.status, resp.reason or "")
        for k, v in resp.getheaders():
            if k.lower() in HOP:
                continue
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _relay_stream(self, resp):
        status = resp.status
        if self.command == "HEAD":
            self.send_response_only(status, resp.reason or "")
            cl = resp.getheader("Content-Length")
            for k, v in resp.getheaders():
                lk = k.lower()
                if lk in HOP and lk != "content-length":
                    continue
                self.send_header(k, v)
            if cl is None:
                self.send_header("Content-Length", str(resp.length if resp.length is not None else 0))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return
        no_body = status in (204, 304) or (100 <= status < 200)
        self.send_response_only(status, resp.reason or "")
        for k, v in resp.getheaders():
            if k.lower() in HOP:
                continue
            self.send_header(k, v)
        self.close_connection = True
        if no_body:
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if resp.chunked or resp.length is None:
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            broken = ""
            try:
                while True:
                    try:
                        piece = resp.read1(4096)
                    except (socket.timeout, TimeoutError) as exc:
                        broken = "timeout: %r" % (exc,)
                        break
                    except Exception as exc:
                        broken = "broken: %r" % (exc,)
                        break
                    if not piece:
                        break
                    self.wfile.write(("%x\r\n" % len(piece)).encode("ascii") + piece + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            if broken:
                log("stream truncated (%s)" % broken)
                self.close_connection = True
                return
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return
        remaining = resp.length
        self.send_header("Content-Length", str(remaining))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.flush()
            while remaining > 0:
                try:
                    piece = resp.read(min(65536, remaining))
                except (socket.timeout, TimeoutError) as exc:
                    log("stream truncated (timeout), %d bytes left: %r" % (remaining, exc))
                    self.close_connection = True
                    return
                except Exception as exc:
                    log("stream truncated (broken), %d bytes left: %r" % (remaining, exc))
                    self.close_connection = True
                    return
                if not piece:
                    log("stream truncated: upstream closed with %d bytes left" % remaining)
                    self.close_connection = True
                    return
                self.wfile.write(piece)
                self.wfile.flush()
                remaining -= len(piece)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def main() -> int:
    global SUP
    LOGS.mkdir(parents=True, exist_ok=True)
    SUP = Supervisor()
    log("starting supervisor; active preset: %s" % (SUP.active or "none"))
    try:
        server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    except OSError as e:
        log("cannot bind %s:%d: %s" % (LISTEN_HOST, LISTEN_PORT, e))
        return 3
    server.daemon_threads = True
    SUP.start_initial()
    log("listening on http://%s:%d/ (upstream %s:%d)" % (LISTEN_HOST, LISTEN_PORT, UPSTREAM_HOST, UPSTREAM_PORT))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
