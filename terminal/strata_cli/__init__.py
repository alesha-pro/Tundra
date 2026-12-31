"""Terminal clients for the shared Strata server."""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import re
from pathlib import Path

SCHEMA_VERSION = 1

#: The version people are told: Tundra's own release number (brand/brand.json "version" and the release archive's name carry the same one;
#: downstream/ci/test_product_version.py keeps them equal). `version()` below is the files' build number, which the engine-compatibility
#: checks compare against the model tables, so it stays numeric and is not shown to people.
PRODUCT_VERSION = "0.2.2"


def installed_version() -> tuple[str, str | None]:
    """Return (version, channel) from packaged install-meta.json when present, else (PRODUCT_VERSION, None)."""
    meta_path = Path(__file__).resolve().parents[2] / "install-meta.json"
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return PRODUCT_VERSION, None
    if isinstance(data, dict) and data.get("product") == "tundra":
        ver = data.get("version")
        if isinstance(ver, str) and ver.strip():
            channel = data.get("channel")
            return ver.strip(), (str(channel) if isinstance(channel, str) and channel.strip() else None)
    return PRODUCT_VERSION, None

def version() -> str:
    """The terminal's version: the VERSION file of an archive, else the source tree's CMake project version."""
    root = Path(__file__).resolve().parents[1]
    try:
        text = (root / "VERSION").read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    try:
        m = re.search(r"^\s*project\([^)]*?VERSION\s+([0-9]+(?:\.[0-9]+)+)",
                      (root / "CMakeLists.txt" if (root / "CMakeLists.txt").is_file() else root.parent / "engine" / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
        if m:
            return m.group(1)
    except OSError:
        pass
    return "unknown"
