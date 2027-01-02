"""Build an unsigned candidate for offline review with the existing feed tools."""

import argparse
import datetime as dt
import gzip
import json
import mmap
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/packaging"))
import feed_tool as ft
import package_terminal as terminal
from strata_cli import PRODUCT_VERSION, version as build_version
from strata_control import engine_component as ec
from strata_control import feed

PROGRAMS = (
    "tundra",
    "tundra-hy4",
    "src/inkling2/tundra-inkling",
    "tundra-glimmer",
    "tundra-dsv41",
    "nemochonk/tundra-nemochonk",
    "bin/tundra-vision",
)
WIN = os.name == "nt"
PLATFORM = ("windows" if WIN else "linux") + "-x86_64"
SUFFIX = ".exe" if WIN else ""
CUDA = "cuda12.8"
#: The file `tundra update` reads to learn what a release folder is and which top-level paths it may replace.
INSTALL_META = "install-meta.json"
CHANNELS = ("stable", "nightly")
GEOMETRIES = ("q4_lite", "flash_next")


def programs(build):
    paths = [build / (name + SUFFIX) for name in PROGRAMS]
    cache = build / "CMakeCache.txt"
    if cache.is_file():
        flags = set(cache.read_text(encoding="utf-8").splitlines())
        if "STRATA_NANO_SM86:BOOL=ON" in flags:
            paths.extend(build / "nemochonk" / (name + SUFFIX) for name in ("tundra-nemochonk-sm86", "tundra-nano-tp-probe"))
        if not WIN and "STRATA_GLIMMER_SM86:BOOL=ON" in flags:
            paths.extend(build / "glimmer/sm86" / name for name in ("tundra-glimmer-sm86", "tundra-glimmer-tp-probe"))
    return paths


def build_archs(build, arch=None):
    if arch is None:
        cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
        profile = re.search(r"^AMPERE_PROFILE:\w+=(\w+)$", cache, re.MULTILINE)
        if not profile or profile[1] not in ("AMPERE_FIRST", "AMPERE_80", "AMPERE_PAIR"):
            raise ValueError("Expected an Ampere CUDA build")
        arch = {"AMPERE_FIRST": "86", "AMPERE_80": "80", "AMPERE_PAIR": "pair"}[profile[1]]
    return ["sm_86", "sm_80"] if arch == "pair" else ["sm_" + arch]


def build_geometry(build):
    """The model shape the build was compiled for (STRATA_GEOMETRY in its CMake cache). The Ampere presets set q4_lite."""
    cache = Path(build) / "CMakeCache.txt"
    if not cache.is_file():
        return "q4_lite"
    found = re.search(r"^STRATA_GEOMETRY:\w+=(\w+)$", cache.read_text(encoding="utf-8"), re.MULTILINE)
    geometry = found[1] if found else "q4_lite"
    if geometry not in GEOMETRIES:
        raise ValueError(f"unexpected build geometry {geometry}")
    return geometry


def install_meta(folder, version, revision, channel, geometry):
    """What the release folder is, and the top-level paths it owns. Everything else in an install is the user's."""
    if channel not in CHANNELS:
        raise ValueError(f"unknown release channel {channel}")
    owned = {p.name for p in folder.iterdir()} | {INSTALL_META, ec.MANIFEST}
    return {
        "schema_version": 1,
        "product": "tundra",
        "version": version,
        "commit": revision,
        "channel": channel,
        "platform": "windows" if WIN else "linux",
        "arch": "x86_64",
        "cuda": CUDA,
        "geometry": geometry,
        "managed_paths": sorted(owned),
    }


def check_images(build, expected):
    for exe in programs(build):
        output = subprocess.check_output(["cuobjdump", "--list-elf", exe], text=True)
        found = set(re.findall(r"sm_[0-9]+[a-z]?", output))
        if found != set(expected):
            raise ValueError(f"{exe.name}: unexpected architecture set {found}")
        print(exe.name, sorted(found))


def build_paths(build=None, extra=()):
    """The paths of this build machine that a package must not name."""
    own = [ROOT, Path.home()] + ([Path(build).resolve()] if build else [])
    # A folder directly under the root (/root, /w) is too short to search for.
    return sorted({str(p) for p in own if len(p.parts) > 2} | {str(p) for p in extra})


def leaked_paths(folder, paths):
    """Search every file, and every device image inside a program, for `paths`."""
    needles = [(path, path.encode()) for path in paths]
    hits = []
    images = 0

    def search(file, label):
        if not file.stat().st_size:
            return
        with open(file, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            hits.extend(f"{label}: {path}" for path, needle in needles if data.find(needle) != -1)

    files = sorted(f for f in folder.rglob("*") if f.is_file() and not f.is_symlink())
    for file in files:
        name = file.relative_to(folder).as_posix()
        search(file, name)
        with open(file, "rb") as f:
            if f.read(4) != b"\x7fELF":
                continue
        # nvcc may compress device code, so search what cuobjdump unpacks too.
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(
                ["cuobjdump", "-xelf", "all", file.resolve()],
                cwd=tmp, capture_output=True, text=True,
            )
            text = done.stdout + done.stderr
            if done.returncode and "does not contain device code" not in text:
                raise ValueError(f"{name}: cuobjdump failed: {text.strip()}")
            for image in sorted(Path(tmp).iterdir()):
                images += 1
                search(image, f"{name}!{image.name}")
    return hits, len(files), images


def check_paths(folder, paths, archive=None):
    """Fail when the staged folder, or the finished archive, names a build path."""
    hits, files, images = leaked_paths(folder, paths)
    if archive:
        # The tar stream as a whole: member names and owners are in its headers.
        with tempfile.TemporaryDirectory() as tmp:
            stream = Path(tmp) / "tar stream"
            with gzip.open(archive, "rb") as src, open(stream, "wb") as dst:
                shutil.copyfileobj(src, dst)
            hits += leaked_paths(Path(tmp), paths)[0]
    for hit in hits:
        print("build path:", hit, file=sys.stderr)
    if hits:
        raise ValueError(f"{len(hits)} build-machine path(s) in the package")
    print(f"build paths: 0 hits in {files} files and {images} device images for", *paths)


def scan_archive(archive, paths):
    """Search a finished .tar.gz: its headers, its files and their device images."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.unpack_archive(archive, tmp)
        check_paths(Path(tmp), paths, archive)


def write_json(file, data):
    file.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stage_guides(folder, revision):
    """Keep the guides and their artwork usable in the extracted package."""
    brand = json.loads((ROOT / "brand/brand.json").read_text(encoding="utf-8"))
    src = "https://github.com/" + brand["repo_slug"]
    glimmer = "engine/src/glimmer/sm86/README.md"
    shutil.copy2(ROOT / glimmer, folder / "README.glimmer.md")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    sync = "downstream/sync/sync.sh"
    readme = readme.replace(f"]({glimmer})", "](README.glimmer.md)")
    readme = readme.replace(f"]({sync})", f"]({src}/blob/{revision}/{sync})")
    # The model cards and the research page are read on GitHub at this revision.
    for page in ("docs/models/", "docs/RESEARCH.md"):
        readme = readme.replace(f"]({page}", f"]({src}/blob/{revision}/{page}")
        readme = readme.replace(f'href="{page}', f'href="{src}/blob/{revision}/{page}')
    (folder / "README.tundra.md").write_text(readme, encoding="utf-8")

    docs = Path("downstream/docs")
    (folder / docs).mkdir(parents=True)
    for name in ("BUILDING.md", "BENCHMARKS.md", "HARDWARE.md", "UPSTREAM-SYNC.md"):
        text = (ROOT / docs / name).read_text(encoding="utf-8")
        text = text.replace("](../../README.md", "](../../README.tundra.md")
        text = text.replace(f"](../../{glimmer})", "](../../README.glimmer.md)")
        for profile in ("configs/ampere-profiles", "downstream/profiles"):
            local = os.path.relpath(profile, docs).replace(os.sep, "/")
            text = text.replace(f"]({local}/)", f"]({src}/tree/{revision}/{profile})")
        (folder / docs / name).write_text(text, encoding="utf-8")

    (folder / "docs").mkdir(exist_ok=True)
    for guide in ("docs/UPDATING.md", "docs/HARDWARE.md", "docs/FROST.md", "docs/SERVING.md", "docs/LING.md", "CHANGELOG.md"):
        shutil.copy2(ROOT / guide, folder / guide)

    for theme in ("light", "dark"):
        path = Path(f"downstream/brand/assets/tundra-wordmark-{theme}.svg")
        (folder / path.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, folder / path)
    icons = Path("docs/media/models")
    (folder / icons).mkdir(parents=True)
    shutil.copy2(ROOT / "docs/media/frost.png", folder / "docs/media/frost.png")
    for name in (
        "qwen.svg",
        "meta.svg",
        "mistral.svg",
        "deepseek.svg",
        "hunyuan.svg",
        "thinking-machines.png",
        "thinking-machines-white.png",
        "README.md",
        "LICENSE",
    ):
        shutil.copy2(ROOT / icons / name, folder / icons / name)


def stage_windows_runtime(folder):
    cuda = os.environ.get("CUDAToolkit_ROOT") or os.environ.get("CUDA_PATH")
    redist = os.environ.get("VCToolsRedistDir")
    if not cuda or not redist:
        raise ValueError("Set CUDA_PATH or CUDAToolkit_ROOT and run from the x64 VS developer shell")
    for name in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
        shutil.copy2(Path(cuda) / "bin" / name, folder / name)
    eula = Path(cuda) / "EULA.txt"
    if not eula.is_file():
        eula = Path(cuda) / "LICENSE"
    shutil.copy2(eula, folder / "CUDA-EULA.txt")
    omp = Path(redist) / "x64/Microsoft.VC143.OpenMP/vcomp140.dll"
    shutil.copy2(omp, folder / "VCOMP140.DLL")


def stage(build, folder, version, archs, channel="stable", geometry=None):
    folder.mkdir()
    for program in programs(build):
        shutil.copy2(program, folder / program.name)
    if WIN:
        stage_windows_runtime(folder)
    else:
        subprocess.run(
            ["cmake", "-P", Path(__file__).with_name("strip_rpath.cmake")],
            check=True,
            cwd=folder,
        )
    for file in (
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
        "terminal/requirements.txt",
    ):
        shutil.copy2(ROOT / file, folder)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    stage_guides(folder, revision)
    (folder / "configs").mkdir(exist_ok=True)
    patterns = ["prepare.py", "launch.py", "[124]gpu.json"]
    # The setup wizard: its three programs, the model catalog and the one-command starter.
    patterns += ["wizard.py", "hardware_probe.py", "recommend.py", "catalog.json"]
    shutil.copy2(ROOT / ("start.ps1" if WIN else "start.sh"), folder)
    if not WIN:
        patterns.append("hy41-*gpu-256k*.sh")
    for pattern in patterns:
        for path in (ROOT / "configs").glob(pattern):
            shutil.copy2(path, folder / "configs" / path.name)
    for file in (
        "third_party/project-maya/LICENSE",
        "third_party/project-maya/NOTICE.md",
        "docs/AMPERE_HARVEST_ATTRIBUTION.md",
        "engine/src/glimmer/sm86/LICENSE",
        "engine/src/glimmer/sm86/third_party/nlohmann/LICENSE.MIT",
        "engine/third_party/ggml/LICENSE",
        "engine/third_party/strata-ggml/LICENSE",
        "engine/third_party/strata-gguf-py/LICENSE",
        "engine/third_party/strata-gguf-py/converter/LICENSE",
        "engine/third_party/sfnx/LICENSE",
        "engine/third_party/sfnx/NOTICE.md",
        "engine/third_party/gufo/NOTICE.md",
        "engine/third_party/libstrix/NOTICE.md",
        "engine/sycl/include/dpct/LICENSE.TXT",
        "notices/DFLASH2-TJM8874-MIT.txt",
        "notices/QENGINE-BPX03-MIT.txt",
        "notices/ODS-OSMANTIC-APACHE-2.0.txt",
        "notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt",
        "notices/QWEN4-35B-A3B-APACHE-2.0.txt",
        "docs/media/models/LICENSE",
        "tools/packaging/notices/strata-static-components.txt",
        "tools/packaging/notices/nvidia-cuda-runtime.txt",
        "tools/packaging/glimmer/NOTICE-glimmer.txt",
        "tools/packaging/dsv41/NOTICE-dsv41.txt",
        "tools/packaging/nemochonk/NOTICE-nemochonk.txt",
        "engine/src/nemochonk/NOTICE.md",
        "engine/src/glimmer/hip/LICENSE.gufo",
        "engine/third_party/zstd-dec/LICENSE",
        "engine/third_party/stb/LICENSE",
    ):
        if WIN and file.endswith("/nvidia-cuda-runtime.txt"):
            # The generic notice contains the terms for other toolkit versions.
            continue
        dest = folder / "licenses" / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / file, dest)
    if (folder / "tundra-glimmer-sm86").is_file():
        for name in ("glimmer_protocol.py", "glimmer_serve.py", "glimmer_vision.py", "glimmer_mmproj.py"):
            shutil.copy2(ROOT / "engine/src/glimmer/sm86" / name, folder)
    for sub in ("strata_control", "strata_cli", "serve", "data", "bench/prompts/standard-v1"):
        shutil.copytree(
            ROOT / "terminal" / sub,
            folder / "terminal" / sub,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test_*.py", "*.log"),
        )
    if build_version() == "unknown":
        raise ValueError("No engine build number")
    (folder / "terminal/VERSION").write_text(build_version() + "\n", encoding="utf-8")
    (folder / "terminal/COMMIT").write_text(revision + "\n", encoding="utf-8")
    tools = folder / "terminal/tools"
    tools.mkdir()
    entries = tuple(Path(item).stem for item in terminal.TOOLS_SUBSET) + (
        "nemochonk_tokenizer", "iq_pack", "qwen4_split_gguf",
    )
    for name in terminal.local_imports(ROOT / "terminal", entries):
        shutil.copy2(ROOT / "terminal/tools" / (name + ".py"), tools)
    shutil.copy2(ROOT / "terminal/strata.py", folder / "terminal")
    shutil.copy2(ROOT / "terminal/modular_flags.py", folder / "terminal")
    (folder / "terminal/strata.py").chmod(0o644)
    shutil.copy2(ROOT / "brand/brand.json", folder / "terminal/strata_control")
    (folder / "bin").mkdir()
    if WIN:
        launcher = folder / "bin/tundra.cmd"
        launcher.write_text('@python "%~dp0..\\terminal\\strata.py" %*\n')
    else:
        launcher = folder / "bin/tundra"
        launcher.write_text(
            '#!/bin/sh\n'
            'TUNDRA_HOME="$(cd "$(dirname "$0")/.." && pwd)"\n'
            '_ld_clean=""\n'
            '_ld_rem="${LD_LIBRARY_PATH:-}"\n'
            'while [ -n "$_ld_rem" ]; do\n'
            '  case "$_ld_rem" in\n'
            '    *:*) _ld_item="${_ld_rem%%:*}"; _ld_rem="${_ld_rem#*:}" ;;\n'
            '    *) _ld_item="$_ld_rem"; _ld_rem="" ;;\n'
            '  esac\n'
            '  [ -n "$_ld_item" ] || continue\n'
            '  case ":${_ld_clean}:" in\n'
            '    *":${_ld_item}:"*) ;;\n'
            '    *) _ld_clean="${_ld_clean:+${_ld_clean}:}${_ld_item}" ;;\n'
            '  esac\n'
            'done\n'
            'for d in "$TUNDRA_HOME/lib" /usr/local/cuda-12.8/lib64 /usr/local/cuda-12/lib64 /opt/cuda-12.8/lib64 /opt/cuda-12/lib64; do\n'
            '  if [ -d "$d" ]; then\n'
            '    case ":${_ld_clean}:" in\n'
            '      *":$d:"*) ;;\n'
            '      *) _ld_clean="${_ld_clean:+${_ld_clean}:}$d" ;;\n'
            '    esac\n'
            '  fi\n'
            'done\n'
            'if [ -n "$_ld_clean" ]; then\n'
            '  LD_LIBRARY_PATH="$_ld_clean"\n'
            '  export LD_LIBRARY_PATH\n'
            'else\n'
            '  unset LD_LIBRARY_PATH\n'
            'fi\n'
            'exec python3 "$TUNDRA_HOME/terminal/strata.py" "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)
    write_json(folder / INSTALL_META,
               install_meta(folder, version, revision, channel, geometry or build_geometry(build)))
    files = [
        {
            "path": p.relative_to(folder).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": ft._sha256(p),
        }
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    ]
    manifest = {
        "schema_version": ec.SCHEMA_VERSION,
        "id": ec.COMPONENT_ID,
        "name": ec.COMPONENT_ID,
        "version": version,
        "platform": PLATFORM,
        "backend": "cuda",
        "variant": "cuda12",
        "archs": archs,
        "entrypoint": "tundra" + SUFFIX,
        "files": files,
        "signature": None,
        "build_id": revision,
        "notes": "Includes CUDA and OpenMP runtimes. Requires NVIDIA driver, Python and requirements.txt."
        if WIN else "Requires CUDA 12.8 runtime libraries, Python and requirements.txt.",
    }
    write_json(folder / ec.MANIFEST, manifest)
    ec.verify(ec.read_manifest(folder), full=True)
    return manifest


def package(build, out, version, archs, forbid=(), channel="stable"):
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2,3}", version):
        raise ValueError("expected a numeric release version")
    check_images(build, archs)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / f"{version}-{PLATFORM}-{CUDA}"
        manifest = stage(build, folder, version, archs, channel, build_geometry(build))
        if not WIN:
            # Stop before an archive that names this machine is written.
            check_paths(folder, build_paths(build, forbid))
        out.mkdir(parents=True)
        write_json(out / "manifest.template.json", manifest)
        entry = ft.pack_engine(
            folder, out, "zip" if WIN else "tar.gz", prefix="tundra", url_prefix=""
        )
        doc = {
            "schema_version": feed.SCHEMA_VERSION,
            "feed": "strata-updates",
            "channel": "candidate",
            "sequence": 0,
            "generated_at": dt.datetime.now(dt.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "engine": {"packages": [entry]},
        }
        template = out / "feed.template.json"
        write_json(template, doc)
        parsed = feed.parse(
            template.read_bytes(), source=str(template), key_id="unsigned"
        )
        if len(parsed.engine) != 1 or parsed.engine[0].sha256 != entry["sha256"]:
            raise ValueError("incomplete feed")
        write_json(
            out / "feed.template.json.sig",
            {
                "alg": "ed25519",
                "key_id": "<offline key ID>",
                "value": "<offline signature>",
            },
        )
        sums = "".join(f"{ft._sha256(p)}  {p.name}\n" for p in sorted(out.iterdir()))
        (out / "SHA256SUMS").write_bytes(sums.encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path, help="the build folder; with --scan a finished .tar.gz")
    p.add_argument("--out", type=Path, default=Path("dist"))
    p.add_argument("--version", default=PRODUCT_VERSION)
    p.add_argument("--arch", choices=["pair", "86", "80"], default=None)
    p.add_argument("--forbid-path", action="append", default=[], metavar="PATH",
                   help="one more build-machine path the package must not name")
    p.add_argument("--channel", choices=CHANNELS, default=os.environ.get("TUNDRA_RELEASE_CHANNEL") or "stable",
                   help="the release channel written to install-meta.json (default stable, or $TUNDRA_RELEASE_CHANNEL)")
    p.add_argument("--scan", action="store_true",
                   help="only search a finished archive for build-machine paths")
    a = p.parse_args()
    if a.scan:
        try:
            scan_archive(a.build, build_paths(extra=a.forbid_path))
        except ValueError as error:
            sys.exit(f"{a.build.name}: {error}")
        sys.exit(0)
    if not a.version:
        p.error("--version is required")
    package(a.build, a.out, a.version, build_archs(a.build, a.arch), a.forbid_path, a.channel)
