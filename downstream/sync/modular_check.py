#!/usr/bin/env python3
"""Structural check of the standalone Tundra v2 tree.

The upstream line budget is retired. Divergence from Strata in engine/ or
terminal/ is not measured and never fails a build. Four checks remain:

  decommissioned  the retired budget and merge-base choke points stay retired
  cleanroom       no ggml or MMQ names in the modular tree
  layering        the modular headers and sources follow the subsystem graph
  paths           no machine-specific absolute paths in tracked files

Run with no option for all four, or name the ones to run.
"""

import argparse
import posixpath
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RETIRED = ("downstream/sync/diff_budget.py", "downstream/sync/w5-lines.json", "downstream/sync/upstream.rev")
# Commands that tied a build to the imported upstream tree.
CHOKE = re.compile(
    r"diff_budget|w5-lines|upstream\.rev|merge-base\s+--is-ancestor"
    r"|git\s+diff\s+--exit-code\s+\S+\s+--\s+terminal/data/settings-register\.json"
)
AUTOMATION = re.compile(r"^[^#\n]*\bgit\b[^\n|;&]*\s(?:merge|rebase|pull)(?:\s|$)", re.MULTILINE)
TEMPLATES = ("tundra-ci.yml", "tundra-release.yml")

# A subsystem may include its own headers and those of the subsystems listed.
LAYERS = {
    "core": (),
    "comm": (),
    "kv_archive": (),
    "specdec": (),
    "plugins": ("core",),
    "parallel": ("core",),
    "experts": ("core",),
    "gpu_plugins": ("core", "plugins", "experts", "parallel"),
    "adapters": ("core", "plugins", "parallel", "experts", "gpu_plugins", "specdec"),
}
FAMILIES = ("hy41", "qwen4", "glimmer_nano", "inkling_dsv41")
PUBLIC = "engine/include/tundra/"
PRIVATE = "engine/src/modular/"
MODULAR = (PUBLIC, PRIVATE, "engine/src/tp/", "engine/include/strata/tp/", "engine/tests/modular/",
           "engine/cmake/ModularTundra.cmake")
CODE = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hh", ".hpp", ".inc", ".inl"}
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(["<])([^">]+)[">]', re.MULTILINE)
GUARD = re.compile(r"^[ \t]*#[ \t]*(?:pragma[ \t]+once|ifndef[ \t]+\w+)", re.MULTILINE)

FOREIGN = re.compile(
    r"ggml|llama[_.]|mtmd_|\bmmq\b|mmq_|_mmq|mul_mat_q|load_tiles_|vec_dot_\w+_(?:mma|dp4a)", re.IGNORECASE
)
# Names that belong to the GGUF file format or to Strata's own headers:
# the tokenizer keys, the magic of the old file format as a quoted literal,
# and the language switches of strata/quant/strata-quant-common.h.
FORMAT_KEYS = re.compile(r'tokenizer\.ggml\.\w+|"GGML"|\bGGML_COMMON_(?:DECL|IMPL)_[A-Z]+\b')

# Absolute paths of one build machine or one home directory.
LOCAL = re.compile("/mnt/" + "(?:nvme|ssd)" + r"\d*(?:/|\b)|/home/" + "alexey" + r"\b|/Users/" + "superalesha" + r"\b")


def tracked(root):
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
    ).decode().split("\0")
    return sorted(n for n in names if n and (root / n).is_file() and not (root / n).is_symlink())


def text(root, name):
    raw = (root / name).read_bytes()
    return None if b"\0" in raw[:8192] else raw.decode("utf-8", "replace")


def line_of(data, offset):
    return data.count("\n", 0, offset) + 1


def decommissioned(root, files):
    for name in RETIRED:
        if (root / name).exists():
            yield f"{name}: retired file is back"
    workflows = [n for n in files if n.startswith(".github/workflows/") and n.endswith((".yml", ".yaml"))]
    for name in [*workflows, *(n for n in files if n.startswith("downstream/ci/") and n.endswith(".yml"))]:
        data = text(root, name) or ""
        for match in CHOKE.finditer(data):
            yield f"{name}:{line_of(data, match.start())}: retired upstream gate '{match[0]}'"
    script = "downstream/sync/sync.sh"
    data = text(root, script) if script in files else ""
    for match in AUTOMATION.finditer(data or ""):
        yield f"{script}:{line_of(data, match.start())}: automatic upstream integration"
    for name in TEMPLATES:
        installed, template = root / ".github/workflows" / name, root / "downstream/ci" / name
        if installed.is_file() and (not template.is_file() or installed.read_bytes() != template.read_bytes()):
            yield f".github/workflows/{name}: differs from downstream/ci/{name}"


def cleanroom(root, files):
    for name in files:
        if not name.startswith(MODULAR):
            continue
        data = text(root, name)
        if data is None:
            continue
        for match in FOREIGN.finditer(FORMAT_KEYS.sub(lambda m: " " * len(m[0]), data)):
            yield f"{name}:{line_of(data, match.start())}: foreign name '{match[0]}'"


def subsystem(name):
    """Return (layer, unit) for a modular file. The unit of an adapter is its family."""
    for prefix in (PUBLIC, PRIVATE):
        if name.startswith(prefix):
            parts = name[len(prefix):].split("/")
            if len(parts) == 1:
                return None, None
            if parts[0] == "adapters" and prefix == PRIVATE:
                return "adapters", "adapters/" + parts[1] if len(parts) > 2 else "adapters"
            return parts[0], parts[0]
    return None, None


def layering(root, files):
    known = set(files)
    for name in files:
        public, private = name.startswith(PUBLIC), name.startswith(PRIVATE)
        if not (public or private):
            continue
        layer, unit = subsystem(name)
        if layer is None:
            if private:
                yield f"{name}: file outside a subsystem directory"
            continue
        if layer not in LAYERS:
            yield f"{name}: unknown subsystem '{layer}', add it to the graph first"
            continue
        if private and layer == "adapters" and unit.split("/")[-1] not in FAMILIES:
            yield f"{name}: unknown adapter family, add it to the graph first"
            continue
        if Path(name).suffix.lower() not in CODE:
            continue
        data = text(root, name) or ""
        if public and not GUARD.search(data):
            yield f"{name}: public header has no include guard"
        for match in INCLUDE.finditer(data):
            quote, target = match[1], match[2].replace("\\", "/")
            where = f"{name}:{line_of(data, match.start())}"
            if target.startswith("tundra/"):
                other = target.split("/")[1] if target.count("/") > 1 else None
                if other is not None and other not in LAYERS:
                    yield f"{where}: unknown subsystem '{other}'"
                elif other is not None and other != layer and other not in LAYERS[layer]:
                    yield f"{where}: {layer} must not include {other}"
                continue
            if quote == "<":
                continue
            # Resolve a quoted include the way the compiler does: next to the
            # file first, then from the source roots.
            bases = (posixpath.dirname(name), "engine/src", "engine/src/modular", "engine/include")
            found = next((p for p in (posixpath.normpath(posixpath.join(b, target)) for b in bases) if p in known), None)
            if found is None:
                continue
            if public and not found.startswith("engine/include/"):
                yield f"{where}: public header reaches into {posixpath.dirname(found)}"
            elif found.startswith(PRIVATE) and subsystem(found)[1] not in (None, unit):
                yield f"{where}: private file of {subsystem(found)[1]}, use its public header"
            elif found.startswith(PUBLIC):
                other = subsystem(found)[0]
                if other in LAYERS and other != layer and other not in LAYERS[layer]:
                    yield f"{where}: {layer} must not include {other}"


def paths(root, files):
    for name in files:
        data = text(root, name)
        if data is None:
            continue
        match = LOCAL.search(data)
        if match:
            yield f"{name}:{line_of(data, match.start())}: machine-specific path '{match[0].rstrip('/')}'"


CHECKS = {"decommissioned": decommissioned, "cleanroom": cleanroom, "layering": layering, "paths": paths}


def run(root, selected=()):
    files = tracked(root)
    failures = {}
    for name in selected or CHECKS:
        failures[name] = list(CHECKS[name](root, files))
    return files, failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="checkout to inspect")
    for name in CHECKS:
        ap.add_argument("--" + name, action="append_const", dest="selected", const=name)
    a = ap.parse_args(argv)
    files, failures = run(a.root.resolve(), a.selected or ())
    for name, found in failures.items():
        for item in found:
            print(f"FAIL {name}: {item}")
    summary = " ".join(f"{name}={'ok' if not found else len(found)}" for name, found in failures.items())
    print(f"modular check: {summary} ({len(files)} files)")
    return int(any(failures.values()))


if __name__ == "__main__":
    sys.exit(main())
