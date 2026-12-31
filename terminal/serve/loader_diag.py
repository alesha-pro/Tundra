"""serve/loader_diag.py - name the file a Windows engine could not load.

A Windows program that imports a DLL which is not there ends with exit code 0xC0000135 and prints nothing. The person only sees
"the engine stopped". This reads the engine's import table (the same reader as packaging/binary_deps.py, copied because the
packaging folder does not travel with Control) and lists the DLLs that are neither beside the engine, nor in the Windows
folders, nor part of the GPU driver, so the start error can say which file is missing.
"""

from __future__ import annotations

import os
import re
import site
import struct
import subprocess
import sys
from pathlib import Path

LOADER_FAILURE_CODES = (0xC0000135,)          # STATUS_DLL_NOT_FOUND
LINUX_LOADER_EXIT_CODE = 127
LINUX_CUDA12_LIBS = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
_LINUX_CUDA12_TOOLKIT_DIRS = (
    "/usr/local/cuda-12.8/lib64",
    "/usr/local/cuda-12/lib64",
    "/opt/cuda-12.8/lib64",
    "/opt/cuda-12/lib64",
)
_LINUX_SYSTEM_LIB_DIRS = (
    "/usr/lib/x86_64-linux-gnu",
    "/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/lib64",
    "/lib",
)
_LINUX_NVIDIA_WHEEL_SUBDIRS = (
    "nvidia/cuda_runtime/lib",
    "nvidia/cublas/lib",
)
_LINUX_MISSING_SO_RE = re.compile(
    r"error while loading shared libraries:\s*([A-Za-z0-9_.+-]+\.so(?:\.[0-9]+)*)",
    re.IGNORECASE,
)
# CUDA 12.8 ELF DT_NEEDED entries name the exact major SONAMEs in LINUX_CUDA12_LIBS
# (not patch-level filenames such as libcudart.so.12.1 or CUDA 13 SONAMEs).
_LINUX_CUDA12_SONAMES = frozenset(LINUX_CUDA12_LIBS)

def pe_imports(path: Path) -> list[str]:
    """DLL names a PE file imports at load time (import table) plus delay-load imports."""
    data = path.read_bytes()
    if data[:2] != b"MZ":
        raise ValueError("not a PE file")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("bad PE header")
    nsec, = struct.unpack_from("<H", data, pe + 6)
    opt_size, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    magic, = struct.unpack_from("<H", data, opt)
    dd = opt + (112 if magic == 0x20B else 96)
    sections = []
    sec = opt + opt_size
    for i in range(nsec):
        vsize, va, rsize, raw = struct.unpack_from("<IIII", data, sec + i * 40 + 8)
        sections.append((va, max(vsize, rsize), raw))

    def off(rva: int) -> int:
        for va, size, raw in sections:
            if va <= rva < va + size:
                return raw + rva - va
        raise ValueError("RVA outside every section")

    def cstr(o: int) -> str:
        return data[o:data.index(b"\0", o)].decode("ascii", "replace")

    names: list[str] = []
    imp_rva, imp_size = struct.unpack_from("<II", data, dd + 8)
    if imp_rva and imp_size:
        o = off(imp_rva)
        while True:
            _, _, _, name_rva, _ = struct.unpack_from("<IIIII", data, o)
            if not name_rva:
                break
            names.append(cstr(off(name_rva)))
            o += 20
    delay_rva, delay_size = struct.unpack_from("<II", data, dd + 13 * 8)
    if delay_rva and delay_size:
        o = off(delay_rva)
        while True:
            attrs, name_rva = struct.unpack_from("<II", data, o)
            if not name_rva:
                break
            names.append(cstr(off(name_rva)))
            o += 32
    return names


def missing_files(exe, system_dirs=None) -> list[str]:
    """DLL names the engine (and the DLLs beside it) import that cannot be found: not in the engine's folder, not a Windows or
    driver library, and not in a Windows folder on this PC. Sorted, without duplicates; [] when nothing is missing or the file
    cannot be read (this is advice for an error message, it never raises)."""
    try:
        exe = Path(exe)
        folder = exe.parent
        here = {p.name.lower() for p in folder.iterdir() if p.is_file()}
        if system_dirs is None:
            root = os.environ.get("SystemRoot") or r"C:\Windows"
            system_dirs = [Path(root) / "System32", Path(root)]
        files = [exe] + [p for p in sorted(folder.glob("*.dll"))]
        missing: set[str] = set()
        for f in files:
            try:
                names = pe_imports(f)
            except (ValueError, OSError, struct.error):
                continue
            for name in names:
                low = name.lower()
                if low in here or low.startswith(("api-ms-win-", "ext-ms-win-")):
                    continue                    # beside the engine, or a virtual API-set name Windows resolves itself
                if any((d / name).exists() for d in system_dirs):
                    continue
                missing.add(name)               # not found anywhere the loader looks (a missing driver DLL is named too)
        return sorted(missing, key=str.lower)
    except OSError:
        return []


def missing_note(rc, exe) -> str:
    """The sentence for the start error, or "" when the exit status is not a missing-library one or nothing can be named."""
    if rc is None or (rc & 0xFFFFFFFF) not in LOADER_FAILURE_CODES or not exe:
        return ""
    names = missing_files(exe)
    if not names:
        return ""
    return (f"\n  The engine is missing a file it needs ({', '.join(names)}). Reinstall the engine in Settings > Engine, "
            f"or send us the log.")


def _default_site_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        for entry in site.getsitepackages():
            dirs.append(Path(entry))
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            dirs.append(Path(user_site))
    except Exception:
        pass
    for entry in sys.path:
        if entry:
            p = Path(entry)
            if p.name in ("site-packages", "dist-packages"):
                dirs.append(p)
    seen: set[str] = set()
    unique: list[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def linux_cuda12_lib_dirs(extra_dirs=(), site_dirs=None, toolkit_dirs=None) -> list[str]:
    """Existing directories that carry CUDA 12 runtime libraries (nvidia-*-cu12 wheels, bundled lib/, or CUDA 12 toolkits)."""
    candidates: list[Path] = [Path(d) for d in extra_dirs if d]
    roots = _default_site_dirs() if site_dirs is None else [Path(d) for d in site_dirs]
    for root in roots:
        for sub in _LINUX_NVIDIA_WHEEL_SUBDIRS:
            candidates.append(root / sub)
    for d in (_LINUX_CUDA12_TOOLKIT_DIRS if toolkit_dirs is None else toolkit_dirs):
        candidates.append(Path(d))
    found: list[str] = []
    seen: set[str] = set()
    for directory in candidates:
        try:
            if not directory.is_dir():
                continue
            if not any((directory / lib).exists() for lib in LINUX_CUDA12_LIBS):
                continue
            text = str(directory)
            if text not in seen:
                seen.add(text)
                found.append(text)
        except OSError:
            continue
    return found


def with_linux_cuda12_env(env=None, *, extra_dirs=(), site_dirs=None, toolkit_dirs=None) -> dict[str, str]:
    """Copy `env` with normalized LD_LIBRARY_PATH and discovered CUDA 12 runtime directories appended (preserving user entries first)."""
    out = dict(os.environ if env is None else env)
    had_ld = "LD_LIBRARY_PATH" in out
    existing: list[str] = []
    for part in out.get("LD_LIBRARY_PATH", "").split(":"):
        if part and part not in existing:
            existing.append(part)
    discovered = linux_cuda12_lib_dirs(extra_dirs=extra_dirs, site_dirs=site_dirs, toolkit_dirs=toolkit_dirs)
    merged = list(existing)
    for d in discovered:
        if d not in merged:
            merged.append(d)
    if merged:
        out["LD_LIBRARY_PATH"] = ":".join(merged)
    elif had_ld:
        out.pop("LD_LIBRARY_PATH", None)
    return out


def _ldconfig_cache_text() -> str:
    for cmd in ("ldconfig", "/sbin/ldconfig", "/usr/sbin/ldconfig"):
        try:
            done = subprocess.run([cmd, "-p"], capture_output=True, text=True, timeout=5)
            if done.returncode == 0 and done.stdout:
                return done.stdout
        except (OSError, subprocess.SubprocessError):
            continue
    return ""


def missing_linux_cuda12_libs(
    env=None,
    *,
    extra_dirs=(),
    site_dirs=None,
    toolkit_dirs=None,
    system_dirs=None,
    ldconfig_output=None,
) -> list[str]:
    """Return CUDA 12 runtime .so names that cannot be found in LD_LIBRARY_PATH, wheel/toolkit dirs, system dirs, or ldconfig."""
    env_map = os.environ if env is None else env
    search: list[Path] = [Path(p) for p in env_map.get("LD_LIBRARY_PATH", "").split(":") if p]
    search.extend(Path(p) for p in linux_cuda12_lib_dirs(extra_dirs=extra_dirs, site_dirs=site_dirs, toolkit_dirs=toolkit_dirs))
    search.extend(Path(p) for p in (_LINUX_SYSTEM_LIB_DIRS if system_dirs is None else system_dirs))
    cache_text = _ldconfig_cache_text() if ldconfig_output is None else str(ldconfig_output)
    cache_sonames = {line.strip().split()[0] for line in cache_text.splitlines() if line.strip()}
    missing: list[str] = []
    for lib in LINUX_CUDA12_LIBS:
        if any((d / lib).exists() for d in search):
            continue
        if lib in cache_sonames:
            continue
        missing.append(lib)
    return missing


def linux_cuda12_missing_note(missing) -> str:
    """Actionable hint when Linux CUDA 12 runtime libraries are absent (for example on Arch Linux / CUDA 13)."""
    names = [str(x).strip() for x in missing if str(x).strip()]
    if not names:
        return ""
    joined = ", ".join(dict.fromkeys(names))
    return (
        f"\n  Missing CUDA 12 runtime shared library(s): {joined}."
        "\n  If your system ships CUDA 13 (for example Arch Linux), install the CUDA 12 runtime wheels in your venv:"
        "\n    python -m pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12"
        "\n  Tundra picks up those wheel library paths automatically (or add them to LD_LIBRARY_PATH)."
    )


def linux_loader_note(
    rc,
    log_text: str = "",
    env=None,
    *,
    extra_dirs=(),
    site_dirs=None,
    toolkit_dirs=None,
    system_dirs=None,
    ldconfig_output=None,
) -> str:
    """Return a crisp diagnostic when a Linux CUDA binary fails to load libcudart.so.12 / libcublas*.so.12."""
    found = [m.group(1) for m in _LINUX_MISSING_SO_RE.finditer(log_text or "")]
    cuda12_hits = [lib for lib in found if lib in _LINUX_CUDA12_SONAMES]
    if cuda12_hits:
        return linux_cuda12_missing_note(cuda12_hits)
    if rc == LINUX_LOADER_EXIT_CODE:
        missing = missing_linux_cuda12_libs(
            env=env,
            extra_dirs=extra_dirs,
            site_dirs=site_dirs,
            toolkit_dirs=toolkit_dirs,
            system_dirs=system_dirs,
            ldconfig_output=ldconfig_output,
        )
        if missing:
            return linux_cuda12_missing_note(missing)
    return ""
