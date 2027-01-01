#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Cleanroom Linux CUDA Docker smoke test for a built Tundra release bundle.
#
# Usage:
#   downstream/ci/docker_smoke_linux.sh <archive.tar.gz|unpacked-dir> [--image IMAGE] [--dry-run]
#
# Verifies inside a fresh CUDA 12.8 runtime container:
#   1. Archive extraction (and SHA256SUMS if adjacent)
#   2. Python venv install of requirements.txt including pinned tokenizers
#   3. bin/tundra --version, bin/tundra serve --help, and configs/prepare.py --help
#   4. Modular CLI/server Python modules and glimmer_serve.py syntax
#   5. Shared library resolution (ldd) for all packaged ELF binaries (zero missing CUDA 12 or system libs)

set -euo pipefail

IMAGE="nvidia/cuda:12.8.1-runtime-ubuntu22.04"
DRY_RUN=0
TARGET=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --image)
      shift
      [ "$#" -gt 0 ] || { echo "error: --image requires a value" >&2; exit 2; }
      IMAGE="$1"
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      sed -n '3,14p' "$0"
      exit 0
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      exit 2
      ;;
    *)
      if [ -n "$TARGET" ]; then
        echo "error: unexpected extra argument: $1" >&2
        exit 2
      fi
      TARGET="$1"
      ;;
  esac
  shift
done

if [ -z "$TARGET" ]; then
  echo "error: pass a Tundra Linux .tar.gz archive or extracted release directory" >&2
  exit 2
fi

if [ ! -e "$TARGET" ]; then
  echo "error: target not found: $TARGET" >&2
  exit 2
fi

ABS_TARGET="$(cd "$(dirname "$TARGET")" && pwd)/$(basename "$TARGET")"
MODE="dir"
MOUNT_SRC="$ABS_TARGET"
ARCHIVE_NAME=""
if [ -f "$ABS_TARGET" ]; then
  MODE="archive"
  MOUNT_SRC="$(dirname "$ABS_TARGET")"
  ARCHIVE_NAME="$(basename "$ABS_TARGET")"
fi

INNER_SCRIPT='
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

if ! command -v python3 >/dev/null 2>&1 || ! python3 -m venv --help >/dev/null 2>&1 ||
   ! dpkg -s libgomp1 >/dev/null 2>&1; then
  apt-get update
  apt-get install -y --no-install-recommends python3 python3-venv ca-certificates libgomp1
  rm -rf /var/lib/apt/lists/*
fi

WORK=/tmp/tundra-smoke
APP="$WORK/app"
rm -rf "$WORK"
mkdir -p "$APP"

if [ "$TUNDRA_SMOKE_MODE" = "archive" ]; then
  if [ -f "/input/SHA256SUMS" ]; then
    awk -v n="$TUNDRA_SMOKE_ARCHIVE" '\''{ sub(/\r$/, ""); f = $2; sub(/^\*/, "", f); sub(/^\.\//, "", f); if (f == n) print $1 "  " "/input/" n }'\'' /input/SHA256SUMS > "$WORK/want.sha256"
    if [ ! -s "$WORK/want.sha256" ]; then
      echo "ERROR: /input/SHA256SUMS has no entry for $TUNDRA_SMOKE_ARCHIVE" >&2
      exit 1
    fi
    sha256sum -c "$WORK/want.sha256"
  fi
  tar xzf "/input/$TUNDRA_SMOKE_ARCHIVE" -C "$APP"
else
  cp -a /input/. "$APP/"
fi

cd "$APP"
test -x bin/tundra
test -f requirements.txt
grep -Eq "^tokenizers==" requirements.txt

python3 -m venv "$WORK/.venv"
"$WORK/.venv/bin/pip" install --no-cache-dir -r requirements.txt
export PATH="$WORK/.venv/bin:$PATH"

python3 -c "import tokenizers, jinja2, yaml, regex, psutil, requests, numpy, PIL; print(\"imports ok: tokenizers\", tokenizers.__version__)"

ver_out="$(bin/tundra --version)"
echo "$ver_out"
if [ -f install-meta.json ]; then
  expected_ver="$(python3 -c "import json; d = json.load(open(\"install-meta.json\", encoding=\"utf-8\")); print(d.get(\"version\", \"\"))")"
  if [ -n "$expected_ver" ] && ! printf "%s\n" "$ver_out" | grep -Fq "$expected_ver"; then
    echo "ERROR: bin/tundra --version did not report installed version $expected_ver" >&2
    exit 1
  fi
fi
bin/tundra serve --help >/dev/null
python3 configs/prepare.py --help >/dev/null

python3 -c "
import pathlib, py_compile, sys
sys.path.insert(0, str(pathlib.Path(\"terminal\").resolve()))
import modular_flags
from serve import modular_env, loader_diag
assert modular_flags.KV_TYPES
assert hasattr(loader_diag, \"missing_linux_cuda12_libs\")
if pathlib.Path(\"glimmer_serve.py\").is_file():
    py_compile.compile(\"glimmer_serve.py\", doraise=True)
print(\"modular checks ok\")
"

missing_libs=0
elf_count=0
MANDATORY_BINS="tundra tundra-hy4 tundra-inkling tundra-glimmer tundra-dsv41 tundra-nemochonk tundra-vision"
OPTIONAL_BINS="tundra-glimmer-sm86 tundra-glimmer-tp-probe tundra-nemochonk-sm86 tundra-nano-tp-probe"

manifest_bins=""
if [ -f engine-component.json ]; then
  manifest_bins="$(python3 -c "
import json
d = json.load(open(\"engine-component.json\", encoding=\"utf-8\"))
names = {str(f.get(\"path\", \"\")) for f in d.get(\"files\") or [] if isinstance(f, dict)}
want = [\"tundra-glimmer-sm86\", \"tundra-glimmer-tp-probe\", \"tundra-nemochonk-sm86\", \"tundra-nano-tp-probe\"]
print(\" \".join(n for n in want if n in names))
")"
fi

check_elf_bin() {
  bin_path="$1"
  required="$2"
  if [ ! -f "$bin_path" ]; then
    if [ "$required" = "1" ]; then
      echo "ERROR: mandatory binary missing: $bin_path" >&2
      missing_libs=1
    fi
    return
  fi
  if ! head -c 4 "$bin_path" | grep -q $'\''\x7fELF'\''; then
    echo "ERROR: expected ELF binary is empty or not ELF: $bin_path" >&2
    missing_libs=1
    return
  fi
  elf_count=$((elf_count + 1))
  echo "ldd $bin_path:"
  set +e
  out="$(ldd "$bin_path" 2>&1)"
  ldd_rc=$?
  set -e
  echo "$out"
  if [ "$ldd_rc" -ne 0 ]; then
    echo "ERROR: ldd failed (rc=$ldd_rc) while inspecting $bin_path" >&2
    missing_libs=1
    return
  fi
  if ! printf "%s\n" "$out" | grep -Eq "=>|statically linked|not a dynamic executable"; then
    echo "ERROR: unexpected ldd output for $bin_path" >&2
    missing_libs=1
    return
  fi
  # On CPU-only Docker hosts without --gpus, exact libcuda.so.1 comes from the host NVIDIA driver.
  # Every CUDA 12 runtime library (libcudart.so.12, libcublas.so.12, libcublasLt.so.12), libcuda.so.12, and system lib must resolve.
  bad="$(printf "%s\n" "$out" | awk '\''/not found/ && $1 != "libcuda.so.1" { print }'\'')"
  if [ -n "$bad" ]; then
    echo "ERROR: unresolved shared libraries in $bin_path:" >&2
    printf "%s\n" "$bad" >&2
    missing_libs=1
  fi
}

for bin_path in $MANDATORY_BINS; do
  check_elf_bin "$bin_path" 1
done

for bin_path in $OPTIONAL_BINS; do
  case " $manifest_bins " in
    *" $bin_path "*) check_elf_bin "$bin_path" 1 ;;
    *) check_elf_bin "$bin_path" 0 ;;
  esac
done

if [ "$elf_count" -eq 0 ]; then
  echo "ERROR: no ELF binaries were found to inspect in $APP" >&2
  exit 1
fi
if [ "$missing_libs" -ne 0 ]; then
  exit 1
fi
echo "Tundra Linux CUDA Docker smoke PASS (inspected $elf_count ELF binaries)"
'

DOCKER_CMD=(
  docker run --rm
  -e "TUNDRA_SMOKE_MODE=$MODE"
  -e "TUNDRA_SMOKE_ARCHIVE=$ARCHIVE_NAME"
  -v "${MOUNT_SRC}:/input:ro"
  "$IMAGE"
  bash -c "$INNER_SCRIPT"
)

if [ "$DRY_RUN" -eq 1 ]; then
  printf 'DRY RUN: docker run --rm -e TUNDRA_SMOKE_MODE=%s -e TUNDRA_SMOKE_ARCHIVE=%s -v %s:/input:ro %s bash -c <smoke>\n' \
    "$MODE" "$ARCHIVE_NAME" "$MOUNT_SRC" "$IMAGE"
  exit 0
fi

command -v docker >/dev/null 2>&1 || { echo "error: docker CLI not found on PATH" >&2; exit 127; }
exec "${DOCKER_CMD[@]}"
