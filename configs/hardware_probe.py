# SPDX-License-Identifier: MIT
"""Look at this computer and report what Tundra can use. Read only, standard library only.

    python configs/hardware_probe.py                 a short summary
    python configs/hardware_probe.py --json          the same facts for a script or a GUI
    python configs/hardware_probe.py --mock-hardware FILE.json
                                                     describe another computer from a file

It reads the NVIDIA cards (name, compute capability, total and free VRAM, what the desktop
holds, direct card-to-card access), the RAM, the CPU threads and vector instructions, the
drive the models go to, the driver and the CUDA toolkit, and the system. Nothing is changed
and nothing is loaded onto a GPU.

Every question to the computer goes through one small object (System), so a test can hand
in canned answers and check any hardware without owning it.

Portions adapted from QEngine, tools/setup/hw.py, Copyright (c) 2026 Krzysztof Jagus, under
the MIT terms in notices/QENGINE-BPX03-MIT.txt: how a command is run without a console
window, where nvidia-smi is looked for, the nvidia-smi query with its fallback for old
drivers, the CUDA version in the nvidia-smi header, the Windows memory call and the nearest
existing folder for free disk space.

The idea of probing first and recommending second also follows ODS by Osmantic (Apache-2.0,
notices/ODS-OSMANTIC-APACHE-2.0.txt). No ODS code is used here.
"""
import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys

SCHEMA = 1
#: The CUDA targets Tundra is built for (downstream/docs/HARDWARE.md).
SUPPORTED_ARCHS = ("sm_86", "sm_80")
#: The CUDA version of the prebuilt packages. The driver has to support at least this.
CUDA_RUNTIME = (12, 8)
MIB_PER_GIB = 1024
QUERY = "index,pci.bus_id,name,memory.total,memory.used,memory.free,display_active,driver_version"

# Compute capability by card name, for drivers too old to report it.
_NAME_CAPS = (
    (r"\bA100\b|\bA30\b", "8.0"),
    (r"RTX 30\d\d|RTX A[2456]000|RTX A4500|RTX A5500|\bA40\b|\bA10G?\b|\bA16\b|\bA2\b", "8.6"),
    (r"RTX 40\d\d|\bL4\b|\bL40S?\b|RTX [456]000 Ada", "8.9"),
    (r"RTX 50\d\d", "12.0"),
    (r"\bH100\b|\bH200\b", "9.0"),
    (r"RTX 20\d\d|GTX 16\d\d|TITAN RTX|Quadro RTX|\bT4\b", "7.5"),
)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class System:
    """What the probe asks the computer. Replace it in a test to describe any machine."""

    def __init__(self, environ=None):
        self.environ = dict(os.environ if environ is None else environ)

    def os_name(self):
        return platform.system() or "unknown"

    def run(self, argv, timeout=20):
        """(exit code, output) of a read-only command. -1 when it cannot be started."""
        flags = 0x08000000 if os.name == "nt" else 0     # no console window on Windows
        try:
            done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                                  encoding="utf-8", errors="replace", creationflags=flags)
        except (OSError, subprocess.SubprocessError):
            return -1, ""
        return done.returncode, done.stdout

    def read(self, path):
        try:
            with open(path, encoding="utf-8", errors="replace") as file:
                return file.read()
        except OSError:
            return None

    def which(self, name):
        return shutil.which(name)

    def exists(self, path):
        return os.path.exists(path)

    def glob(self, pattern):
        return sorted(glob.glob(pattern))

    def cpu_threads(self):
        try:
            return len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return os.cpu_count() or 0

    def cpu_name(self):
        return platform.processor() or self.environ.get("PROCESSOR_IDENTIFIER", "")

    def disk_free_bytes(self, path):
        try:
            return shutil.disk_usage(path).free
        except OSError:
            return None

    def windows_memory(self):
        """(total bytes, available bytes) on Windows, or None."""
        try:
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                            ("extended", ctypes.c_ulonglong)]

            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total, status.available
        except (AttributeError, OSError, ImportError):
            pass
        return None

    def windows_cpu_feature(self, number):
        """IsProcessorFeaturePresent(number) on Windows, or None when it cannot be asked."""
        try:
            import ctypes
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(number))
        except (AttributeError, OSError, ImportError):
            return None


def arch_of(compute_cap):
    """"8.6" becomes "sm_86". None stays None."""
    match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(compute_cap or ""))
    return "sm_%s%s" % (match[1], match[2]) if match else None


def cap_from_name(name):
    for pattern, cap in _NAME_CAPS:
        if re.search(pattern, name or "", re.IGNORECASE):
            return cap
    return None


def _number(text):
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def find_nvidia_smi(system):
    found = system.which("nvidia-smi")
    if found:
        return found
    if system.os_name() == "Windows":
        root = system.environ.get("SystemRoot", r"C:\Windows")
        places = [root + r"\System32\nvidia-smi.exe", root + r"\Sysnative\nvidia-smi.exe"]
    else:
        places = ["/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]
    return next((place for place in places if system.exists(place)), None)


def parse_gpus(text, with_cap=True):
    """The rows of `nvidia-smi --query-gpu=QUERY[,compute_cap] --format=csv,noheader,nounits`."""
    cards = []
    for line in (text or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 8:
            continue
        total = _number(cells[3])
        if total is None:
            continue
        used = _number(cells[4])
        free = _number(cells[5])
        cap = cells[8] if with_cap and len(cells) > 8 and re.fullmatch(r"\d+\.\d+", cells[8]) else None
        cards.append({"index": _number(cells[0]), "bus": cells[1], "name": cells[2], "total_mib": total,
                      "used_mib": used, "free_mib": free, "display": cells[6].lower() == "enabled",
                      "driver": cells[7], "compute_cap": cap})
    return cards


def parse_compute_apps(text):
    """MiB held by compute programs, by PCI bus id. None for a row the driver cannot size."""
    held = {}
    for line in (text or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != 2:
            continue
        size = _number(cells[1])
        if size is None:
            held[cells[0]] = None
        elif held.get(cells[0], 0) is not None:
            held[cells[0]] = held.get(cells[0], 0) + size
    return held


def parse_p2p(text):
    """The table of `nvidia-smi topo -p2p r` as {"0-1": True, ...}. Empty when it has no rows."""
    pairs = {}
    for line in _ANSI.sub("", text or "").splitlines():
        cells = line.split()
        if len(cells) < 2 or not re.fullmatch(r"GPU\d+", cells[0]):
            continue
        row = int(cells[0][3:])
        if not all(cell in ("X", "OK", "CNS", "GNS", "TNS", "NS", "DR", "U") for cell in cells[1:]):
            continue
        for column, cell in enumerate(cells[1:]):
            if column != row:
                key = "%d-%d" % (min(row, column), max(row, column))
                pairs[key] = pairs.get(key, True) and cell == "OK"
    return pairs


def p2p_status(pairs, cards):
    if cards < 2:
        return "n/a"
    if not pairs:
        return "unknown"
    values = list(pairs.values())
    return "yes" if all(values) else "some" if any(values) else "no"


def cuda_from_header(text):
    """The newest CUDA version the driver supports, from the first lines of plain `nvidia-smi`."""
    match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+\.\d+)", text or "")
    return match[1] if match else None


def _gpus(system, warnings):
    smi = find_nvidia_smi(system)
    empty = {"gpus": [], "p2p": {"status": "n/a", "pairs": {}}, "driver": None, "cuda_driver": None}
    if not smi:
        warnings.append("nvidia-smi was not found. Install the NVIDIA driver, then run this again.")
        return empty
    form = "--format=csv,noheader,nounits"
    code, text = system.run([smi, "--query-gpu=" + QUERY + ",compute_cap", form])
    cards = parse_gpus(text) if code == 0 else []
    if not cards:                      # a driver from before compute_cap
        code, text = system.run([smi, "--query-gpu=" + QUERY, form])
        cards = parse_gpus(text, with_cap=False) if code == 0 else []
    if not cards:
        warnings.append("nvidia-smi found no NVIDIA card it can talk to. Check the driver with `nvidia-smi`.")
        return empty
    code, text = system.run([smi, "--query-compute-apps=gpu_bus_id,used_memory", form])
    held = parse_compute_apps(text) if code == 0 else {}
    for card in cards:
        card["compute_cap"] = card["compute_cap"] or cap_from_name(card["name"])
        card["arch"] = arch_of(card["compute_cap"])
        if card["used_mib"] is None and card["free_mib"] is not None:
            card["used_mib"] = card["total_mib"] - card["free_mib"]
        if card["free_mib"] is None:
            card["free_mib"] = card["total_mib"] - (card["used_mib"] or 0)
        compute = held.get(card["bus"], 0)
        card["compute_mib"] = compute
        # What is in use and belongs to no compute program: the desktop, a browser, a game.
        card["desktop_mib"] = max(0, (card["used_mib"] or 0) - compute) if compute is not None else None
    pairs = {}
    if len(cards) > 1:
        code, text = system.run([smi, "topo", "-p2p", "r"])
        pairs = parse_p2p(text) if code == 0 else {}
    code, text = system.run([smi])
    driver = cards[0].pop("driver", None)
    for card in cards[1:]:
        card.pop("driver", None)
    return {"gpus": cards, "p2p": {"status": p2p_status(pairs, len(cards)), "pairs": pairs},
            "driver": driver, "cuda_driver": cuda_from_header(text) if code == 0 else None}


def parse_meminfo(text):
    """(total GiB, available GiB) from /proc/meminfo."""
    found = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)\s+kB", text or "", re.MULTILINE))
    total = int(found["MemTotal"]) / 1024 ** 2 if "MemTotal" in found else None
    available = int(found["MemAvailable"]) / 1024 ** 2 if "MemAvailable" in found else None
    return total, available


def _ram(system):
    if system.os_name() == "Windows":
        memory = system.windows_memory()
        if memory:
            return {"total_gib": round(memory[0] / 2 ** 30, 1), "available_gib": round(memory[1] / 2 ** 30, 1)}
        return {"total_gib": None, "available_gib": None}
    total, available = parse_meminfo(system.read("/proc/meminfo"))
    return {"total_gib": None if total is None else round(total, 1),
            "available_gib": None if available is None else round(available, 1)}


def isa_from_flags(flags):
    """The vector instruction sets Tundra's CPU paths care about, widest first."""
    have = set(flags)
    names = []
    if "avx512_vnni" in have or "avx512vnni" in have:
        names.append("AVX-512 VNNI")
    if "avx512_bf16" in have:
        names.append("AVX-512 BF16")
    if "avx512bw" in have:
        names.append("AVX-512BW")
    if "avx2" in have:
        names.append("AVX2")
    return names


def _cpu(system):
    cpu = {"name": "", "threads": system.cpu_threads(), "isa": [], "isa_checked": "no"}
    if system.os_name() == "Windows":
        cpu["name"] = system.cpu_name()
        avx2, avx512 = system.windows_cpu_feature(40), system.windows_cpu_feature(41)
        if avx2 is not None:
            # Windows names AVX-512F only. VNNI, BF16 and BW cannot be asked this way.
            cpu["isa"] = (["AVX-512F"] if avx512 else []) + (["AVX2"] if avx2 else [])
            cpu["isa_checked"] = "partial"
        return cpu
    text = system.read("/proc/cpuinfo") or ""
    name = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
    flags = re.search(r"^flags\s*:\s*(.+)$", text, re.MULTILINE)
    cpu["name"] = name[1].strip() if name else system.cpu_name()
    if flags:
        cpu["isa"] = isa_from_flags(flags[1].split())
        cpu["isa_checked"] = "yes"
    return cpu


def parse_lsblk(text):
    """nvme, sata-ssd, hdd or unknown from `lsblk -n -s -o NAME,TYPE,ROTA,TRAN DEVICE`."""
    disks = []
    for line in (text or "").splitlines():
        cells = re.sub(r"^[^A-Za-z0-9/]+", "", line).split()
        if len(cells) >= 3 and cells[1] == "disk":
            disks.append((cells[0], cells[2], cells[3] if len(cells) > 3 else ""))
    if not disks:
        return "unknown", ""
    names = ",".join(name for name, _, _ in disks)
    if any(rota == "1" for _, rota, _ in disks):
        return "hdd", names
    if all(tran == "nvme" or name.startswith("nvme") for name, _, tran in disks):
        return "nvme", names
    return "sata-ssd", names


def existing_parent(system, path):
    path = os.path.abspath(path)
    while not system.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path


def _disk(system, path):
    place = existing_parent(system, path)
    free = system.disk_free_bytes(place)
    disk = {"path": os.path.abspath(path), "free_gib": None if free is None else round(free / 2 ** 30, 1),
            "type": "unknown", "device": ""}
    if system.os_name() == "Windows":
        letter = os.path.splitdrive(place)[0].rstrip(":")
        if len(letter) == 1 and letter.isalpha():
            script = ("$p=Get-Partition -DriveLetter %s; $d=Get-Disk -Number $p.DiskNumber; "
                      "$m=(Get-PhysicalDisk | Where-Object DeviceId -eq $p.DiskNumber).MediaType; "
                      "\"$($d.BusType)|$m\"" % letter)
            code, text = system.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], 30)
            if code == 0 and "|" in text:
                bus, media = [part.strip().lower() for part in text.strip().splitlines()[-1].split("|", 1)]
                disk["type"] = "nvme" if bus == "nvme" else "hdd" if media == "hdd" else "sata-ssd" if media == "ssd" else "unknown"
                disk["device"] = letter + ":"
        return disk
    code, source = system.run(["findmnt", "-n", "-o", "SOURCE", "-T", place])
    source = source.strip().splitlines()[0] if code == 0 and source.strip() else ""
    if source.startswith("/dev/"):
        code, text = system.run(["lsblk", "-n", "-s", "-o", "NAME,TYPE,ROTA,TRAN", source])
        if code == 0:
            disk["type"], disk["device"] = parse_lsblk(text)
    return disk


def _toolkit(system):
    """The CUDA toolkit version from nvcc, or None. The prebuilt packages do not need it."""
    names = [system.which("nvcc")]
    for variable in ("CUDAToolkit_ROOT", "CUDA_PATH", "CUDA_HOME"):
        if system.environ.get(variable):
            names.append(os.path.join(system.environ[variable], "bin", "nvcc"))
    names.append("/usr/local/cuda/bin/nvcc")
    for name in names:
        if name and (system.exists(name) or system.exists(name + ".exe")):
            code, text = system.run([name, "--version"])
            match = re.search(r"release\s+(\d+\.\d+)", text) if code == 0 else None
            if match:
                return match[1]
    return None


def _runtime(system):
    """Does Linux find the CUDA 12 runtime libraries the prebuilt package loads? None on Windows."""
    if system.os_name() != "Linux":
        return None
    code, text = system.run(["ldconfig", "-p"])
    listed = text if code == 0 else ""
    folders = [f for f in system.environ.get("LD_LIBRARY_PATH", "").split(":") if f]

    def found(name):
        return name in listed or any(system.glob(os.path.join(folder, name + "*")) for folder in folders)

    return {"cudart": found("libcudart.so.12"), "cublas": found("libcublas.so.12")}


def _os(system):
    name = system.os_name()
    detail, wsl = platform.release(), False
    if name == "Linux":
        release = system.read("/etc/os-release") or ""
        pretty = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', release, re.MULTILINE)
        detail = pretty[1] if pretty else detail
        wsl = "microsoft" in (system.read("/proc/version") or "").lower()
    elif name == "Windows":
        detail = "Windows " + platform.release()
    return {"name": name, "detail": detail, "wsl": wsl}


def _version(text):
    match = re.fullmatch(r"(\d+)\.(\d+)", str(text or ""))
    return (int(match[1]), int(match[2])) if match else None


def review(hw):
    """Plain warnings about the computer itself. Model advice is in recommend.py."""
    notes = []
    system = hw["os"]["name"]
    if system not in ("Linux", "Windows"):
        notes.append("Tundra runs on Linux and Windows with NVIDIA Ampere cards. This system is %s, so nothing "
                     "can be started here." % system)
    cards = hw["gpus"]
    if not cards and not any("nvidia-smi" in note for note in hw.get("warnings", [])):
        notes.append("No NVIDIA card was found. Tundra needs an RTX 30 series card, an RTX A series card or an A100.")
    for card in cards:
        if card.get("arch") not in SUPPORTED_ARCHS:
            notes.append("%s is %s. Tundra is built for Ampere cards (sm_86 and sm_80), so this card is left out."
                         % (card["name"], card.get("arch") or "an unknown CUDA target"))
    if any(card.get("arch") == "sm_80" for card in cards):
        notes.append("A100 is sm_80. The prebuilt packages are sm_86 only, so build Tundra from source with the "
                     "ampere-80 preset (downstream/docs/BUILDING.md).")
    newest = _version(hw.get("cuda_driver"))
    if cards and newest and newest < CUDA_RUNTIME:
        notes.append("The NVIDIA driver supports CUDA up to %s. Tundra's packages use CUDA %d.%d. Update the driver."
                     % (hw["cuda_driver"], *CUDA_RUNTIME))
    runtime = hw.get("cuda_runtime")
    if cards and runtime and not (runtime.get("cudart") and runtime.get("cublas")):
        missing = [name for key, name in (("cudart", "libcudart.so.12"), ("cublas", "libcublas.so.12"))
                   if not runtime.get(key)]
        notes.append("The CUDA 12 runtime was not found (%s). The Linux package needs the CUDA 12.8 runtime "
                     "libraries on the loader path." % ", ".join(missing))
    if hw["os"].get("wsl"):
        notes.append("This is WSL. Tundra's speeds were measured on native Linux, not inside WSL.")
    return notes


def normalize(raw, source="mock"):
    """Fill the gaps of a hardware description, so a short hand-written file is enough.
    The result has the shape probe() returns. ValueError names a field that makes no sense."""
    if not isinstance(raw, dict):
        raise ValueError("a hardware file holds one JSON object")
    system = raw.get("os", "Linux")
    system = dict(system) if isinstance(system, dict) else {"name": str(system)}
    system = {"name": system.get("name", "Linux"), "detail": system.get("detail", ""), "wsl": bool(system.get("wsl"))}
    cards = []
    for position, item in enumerate(raw.get("gpus") or []):
        if not isinstance(item, dict) or not item.get("name"):
            raise ValueError("gpus[%d] needs a name" % position)
        total = _number(item.get("total_mib"))
        if total is None or total <= 0:
            raise ValueError("gpus[%d] needs total_mib, the card's VRAM in MiB" % position)
        used = _number(item.get("used_mib"))
        free = _number(item.get("free_mib"))
        used = total - free if used is None and free is not None else used or 0
        free = total - used if free is None else free
        cap = item.get("compute_cap") or cap_from_name(item["name"])
        compute = item.get("compute_mib", 0)
        desktop = item.get("desktop_mib")
        if desktop is None and compute is not None:
            desktop = max(0, used - compute)
        cards.append({"index": item.get("index", position), "bus": item.get("bus", ""), "name": item["name"],
                      "total_mib": total, "used_mib": used, "free_mib": free, "display": bool(item.get("display")),
                      "compute_cap": cap, "arch": item.get("arch") or arch_of(cap), "compute_mib": compute,
                      "desktop_mib": desktop})
    p2p = raw.get("p2p", {})
    p2p = {"status": p2p} if isinstance(p2p, str) else dict(p2p or {})
    pairs = {str(key): bool(value) for key, value in (p2p.get("pairs") or {}).items()}
    status = p2p.get("status") or p2p_status(pairs, len(cards))
    if len(cards) < 2:
        status = "n/a"
    if status not in ("yes", "no", "some", "unknown", "n/a"):
        raise ValueError("p2p is yes, no, some or unknown")
    ram = raw.get("ram") or {}
    cpu = raw.get("cpu") or {}
    disk = raw.get("disk") or {}
    kind = disk.get("type", "unknown")
    if kind not in ("nvme", "sata-ssd", "hdd", "unknown"):
        raise ValueError("disk.type is nvme, sata-ssd, hdd or unknown")
    hw = {
        "schema": SCHEMA, "source": raw.get("source") or source, "os": system, "gpus": cards,
        "p2p": {"status": status, "pairs": pairs},
        "driver": raw.get("driver"), "cuda_driver": raw.get("cuda_driver"), "cuda_toolkit": raw.get("cuda_toolkit"),
        "cuda_runtime": raw.get("cuda_runtime"),
        "ram": {"total_gib": ram.get("total_gib"), "available_gib": ram.get("available_gib", ram.get("total_gib"))},
        "cpu": {"name": cpu.get("name", ""), "threads": cpu.get("threads", 0), "isa": list(cpu.get("isa") or []),
                "isa_checked": cpu.get("isa_checked", "yes" if cpu.get("isa") else "no")},
        "disk": {"path": disk.get("path", "models"), "free_gib": disk.get("free_gib"), "type": kind,
                 "device": disk.get("device", "")},
        "warnings": [],
    }
    hw["warnings"] = review(hw)
    return hw


def probe(system=None, models_dir="models"):
    """The facts of this computer. Reads only; safe to run next to a working model."""
    system = system or System()
    warnings = []
    cards = _gpus(system, warnings)
    hw = {
        "schema": SCHEMA, "source": "live", "os": _os(system), **cards,
        "cuda_toolkit": _toolkit(system), "cuda_runtime": _runtime(system) if cards["gpus"] else None,
        "ram": _ram(system), "cpu": _cpu(system), "disk": _disk(system, models_dir), "warnings": warnings,
    }
    hw["warnings"] = warnings + review(hw)
    return hw


def load(path):
    """A hardware description from a JSON file, for --mock-hardware."""
    with open(path, encoding="utf-8") as file:
        return normalize(json.load(file))


def gib(mib):
    return "%.1f" % (mib / MIB_PER_GIB)


def summary(hw):
    """The computer in a few plain lines."""
    lines = []
    system = hw["os"]
    lines.append("System   %s%s" % (system["detail"] or system["name"], " (WSL)" if system.get("wsl") else ""))
    for card in hw["gpus"]:
        busy = []
        if card.get("desktop_mib"):
            busy.append("desktop and apps hold %s GiB" % gib(card["desktop_mib"]))
        if card.get("compute_mib"):
            busy.append("other programs hold %s GiB" % gib(card["compute_mib"]))
        if card.get("display"):
            busy.append("drives a display")
        lines.append("GPU %-4s %s, %s, %s GiB, %s GiB free%s" % (
            card["index"], card["name"], card.get("arch") or "unknown target", gib(card["total_mib"]),
            gib(card["free_mib"]), ("; " + ", ".join(busy)) if busy else ""))
    if not hw["gpus"]:
        lines.append("GPU      none found")
    if len(hw["gpus"]) > 1:
        words = {"yes": "yes, the cards exchange data directly", "no": "no, the cards cannot exchange data directly",
                 "some": "between some of the cards only", "unknown": "could not be read"}
        lines.append("P2P      " + words.get(hw["p2p"]["status"], hw["p2p"]["status"]))
    ram = hw["ram"]
    if ram.get("total_gib") is not None:
        lines.append("RAM      %.0f GiB, %.0f GiB available" % (ram["total_gib"], ram.get("available_gib") or 0))
    cpu = hw["cpu"]
    isa = ", ".join(cpu["isa"]) if cpu["isa"] else "not read" if cpu.get("isa_checked") == "no" else "no AVX2"
    if cpu.get("isa_checked") == "partial":
        isa += " (Windows does not report VNNI, BF16 or BW)"
    lines.append("CPU      %s%d threads, %s" % ((cpu["name"] + ", ") if cpu["name"] else "", cpu["threads"], isa))
    disk = hw["disk"]
    kinds = {"nvme": "NVMe", "sata-ssd": "SATA SSD", "hdd": "hard disk", "unknown": "type not read"}
    free = "%.0f GiB free" % disk["free_gib"] if disk.get("free_gib") is not None else "free space not read"
    lines.append("Disk     %s, %s (%s)" % (kinds[disk["type"]], free, disk["path"]))
    if hw.get("driver"):
        lines.append("Driver   %s, CUDA up to %s, toolkit %s" % (
            hw["driver"], hw.get("cuda_driver") or "not read", hw.get("cuda_toolkit") or "not installed"))
    else:
        lines.append("Driver   NVIDIA driver not found")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show what Tundra can use on this computer. Nothing is changed.")
    parser.add_argument("--json", action="store_true", help="print the facts as JSON")
    parser.add_argument("--mock-hardware", metavar="FILE", help="describe the computer in FILE.json, not this one")
    parser.add_argument("--models-dir", default="models", help="the folder the models go to (default: models)")
    args = parser.parse_args(argv)
    try:
        hw = load(args.mock_hardware) if args.mock_hardware else probe(models_dir=args.models_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(hw, indent=2))
    else:
        print("\n".join(summary(hw)))
        for note in hw["warnings"]:
            print("Warning: " + note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
