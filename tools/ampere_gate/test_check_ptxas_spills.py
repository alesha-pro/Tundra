import sys
import hashlib
import json
from pathlib import Path

import pytest

from . import check_ptxas_spills as gate

LOG = """ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'test' for 'sm_86'
ptxas info    : Function properties for test
    8 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, used 0 barriers, 128 bytes smem, 400 bytes cmem[0]
"""
DUMP = """arch = sm_86
Resource usage:
 Common:
  GLOBAL:0
 Function test:
  REG:38 STACK:8 SHARED:128 LOCAL:0
"""


@pytest.mark.parametrize("launcher", ["", "sccache"])
def test_cuda_capture_wraps_launcher(tmp_path, launcher):
    import subprocess

    module = Path(__file__).resolve().parents[2] / "engine/cmake/SpillGate.cmake"
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(probe NONE)
include("{module.as_posix()}")
file(WRITE launcher.txt "${{CMAKE_CUDA_COMPILER_LAUNCHER}}")
""")
    subprocess.run(["cmake", "-S", tmp_path, "-B", tmp_path,
                    f"-DCMAKE_CUDA_COMPILER_LAUNCHER={launcher}"], check=True)
    python, capture, *rest = (tmp_path / "launcher.txt").read_text().split(";")
    assert python and Path(capture).resolve() == Path(gate.__file__).with_name("capture.py").resolve()
    assert rest == ([launcher] if launcher else [])


def test_resources():
    rows = gate.parse_ptxas(LOG + LOG.replace("86", "80"), "a.cu")
    assert [r["sm"] for r in rows] == ["sm_86", "sm_80"]
    assert not gate.spilled(rows[0])
    assert rows[0]["smem_bytes"] == 128
    assert gate.resources(DUMP)[("sm_86", "test", 38, 128, 8, 0)] == 1


@pytest.mark.parametrize(
    "log",
    [
        "",
        LOG[:-1],
        LOG[:80],
        LOG[:180],
        LOG.replace("for test", "for other"),
        LOG.replace("bytes spill", "bytes X"),
        LOG + LOG[:120],
    ],
)
def test_truncated(log):
    with pytest.raises(ValueError):
        gate.parse_ptxas(log, "bad")


@pytest.mark.parametrize("what", ["loads", "stores"])
def test_any_spill(what, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    row = gate.parse_ptxas(LOG.replace("0 bytes spill " + what, "4 bytes spill " + what), "x")
    assert gate.spilled(row[0])
    assert gate.report(row, [], {}, 1) == 1
    assert not json.loads(Path("spills.json").read_text())["passed"]


def test_device_callee():
    rows = gate.parse_ptxas(
        LOG
        + """ptxas info : Function properties for device
    0 bytes stack frame, 1 bytes spill stores, 0 bytes spill loads
""",
        "x",
    )
    assert gate.spilled(rows[0])


def test_graph():
    assert gate.objects("python /x/capture.py /x/nvcc -c a.cu -o a.o") == {Path("a.o"): "a.cu"}
    for command in ("", "nvcc -c a.cu -o a.o"):
        with pytest.raises(ValueError):
            gate.objects(command)


def test_receipt(tmp_path):
    obj = tmp_path / "a.o"
    obj.write_bytes(b"obj")
    tool = tmp_path / "dump"
    tool.write_text("#!/bin/sh\ncat <<'EOF'\n" + DUMP + "EOF\n")
    tool.chmod(0o700)
    if sys.platform == "win32":
        tool = tool.with_suffix(".cmd")
        tool.write_text("@echo off\n" + "".join("echo " + line + "\n" for line in DUMP.splitlines()))

    def verify():
        return gate.verify(obj, "a.cu", {"sm_86"}, tool)

    with pytest.raises(OSError):
        verify()
    log = tmp_path / "a.o.ptxas"
    log.write_text(LOG)
    (tmp_path / "a.o.receipt").write_text(
        json.dumps(
            {
                "object": hashlib.sha256(b"obj").hexdigest(),
                "log": hashlib.sha256(log.read_bytes()).hexdigest(),
                "argv": ["a.cu"],
            }
        )
    )
    assert verify()[0][0]["regs"] == 38
    with pytest.raises(ValueError):
        gate.verify(obj, "a.cu", {"sm_80", "sm_86"}, tool)
    tool.write_text(tool.read_text().replace("REG:38", "REG:37"))
    with pytest.raises(ValueError):
        verify()
    log.write_text(LOG[:-1])
    with pytest.raises(ValueError, match="truncated"):
        verify()


@pytest.mark.parametrize("data", ["", DUMP[:-23], DUMP + " Function other:\n"])
def test_bad_dump(data):
    with pytest.raises(ValueError):
        gate.resources(data)


def baseline_row():
    return {
        "tu": "src/k.cu",
        "source": "src/k.cu",
        "deps_sha256": "original",
        "signature": "kernel<1>",
        "sm": "sm_86",
        "spill_stores_bytes": 4,
        "spill_loads_bytes": 8,
        "products": ["strata"],
        "entry_function": "kernel",
        "stack_frame_bytes": 16,
        "smem_bytes": 0,
        "regs": 120,
    }


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({}, "upstream"),
        ({"spill_stores_bytes": 1}, "upstream"),
        ({"spill_loads_bytes": 9, "spill_stores_bytes": 1}, "upstream"),
        ({"spill_stores_bytes": 5}, "upstream"),
        ({"sm": "sm_80"}, "new"),
        ({"signature": "kernel<2>"}, "new"),
        ({"source": "src/b.cu"}, "new"),
        ({"deps_sha256": "header edit"}, "changed source or header"),
    ],
)
def test_policy(changes, reason, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = gate.spill_policy
    row = dict(baseline_row(), **changes)
    lock = {
        "upstream": p.UPSTREAM,
        "sm": "sm_86",
        "files": {"src/k.cu": {"deps_sha256": "original", "entries": {"kernel<1>": [4, 8]}}},
    }
    p.decide([row], lock)
    assert row["policy"] == reason
    assert gate.report([row], [], {"strata": 1}, 1, "upstream-delta") == int(reason != "upstream")
    result = json.loads(Path("spills.json").read_text())
    assert not result["strict_passed"]
    grew = False
    if reason == "upstream":
        delta = [row["spill_stores_bytes"] - 4, row["spill_loads_bytes"] - 8]
        grew = max(delta) > 0
        assert row["spill_delta_bytes"] == delta
        assert result["byte_growth"] == int(grew)
        assert result["byte_changes"] == int(any(delta))
        assert ("Upstream byte changes" in Path("spills.md").read_text()) == any(delta)
    assert gate.report([row], [], {"strata": 1}, 1, "upstream-bytes") == int(reason != "upstream" or grew)
    assert gate.report([row], [], {"strata": 1}, 1) == 1
    with pytest.raises(ValueError):
        p.decide([row, row], lock)


def test_active_trace(tmp_path):
    exe = tmp_path / "strata"
    exe.write_bytes(b"image")
    product = {str(exe): 1}
    sha = hashlib.sha256(exe.read_bytes()).hexdigest()
    trace = {
        "profile": "test",
        "binary_sha256": {"strata": sha},
        "entries": [{"binary": "strata", "sm": "sm_86", "entry_function": "kernel"}],
    }
    row = dict(baseline_row(), policy="upstream")
    check = gate.spill_policy.check_trace
    with pytest.raises(ValueError, match="active kernel spills"):
        check([row], trace, product)
    row.update(spill_stores_bytes=0, spill_loads_bytes=0)
    assert check([row], trace, product, "strata") == 1
    for broken in [
        dict(trace, entries=[]),
        dict(trace, binary_sha256={"strata": "stale"}),
        dict(trace, profile=""),
    ]:
        with pytest.raises(ValueError):
            check([row], broken, product)
    with pytest.raises(ValueError):
        check([row], trace, product, "missing")
    with pytest.raises(ValueError):
        check([], trace, product)


def test_transitive_dependency_hash(tmp_path, monkeypatch):
    p = gate.spill_policy
    monkeypatch.setattr(p, "ROOT", tmp_path)
    tu, header, build = tmp_path / "x.cu", tmp_path / "x.h", tmp_path / "build"
    build.mkdir()
    monkeypatch.chdir(build)
    tu.write_text('#include "x.h"')
    header.write_text("old")
    monkeypatch.setattr(
        p.subprocess, "check_output", lambda *a, **k: f"x.o: #deps 2 (VALID)\n    {tu}\n    {header}\n"
    )
    first = p.dependency_hash("x.o", tu)
    header.write_text("new")
    assert p.dependency_hash("x.o", tu) != first


@pytest.fixture
def vendor_image(tmp_path, monkeypatch):
    policy = gate.spill_policy
    manifest = json.loads(policy.VENDOR.read_bytes())
    name = next(iter(manifest["symbols"]))
    manifest["symbols"] = {name: dict(manifest["symbols"][name], offset=4)}
    library = tmp_path / manifest["soname"]
    library.write_bytes(b"ELF\0" + name.encode() + b"\0")
    manifest["sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    lock = tmp_path / "library.json"
    lock.write_text(json.dumps(manifest))
    monkeypatch.setattr(policy, "VENDOR", lock)
    monkeypatch.setattr(policy, "VENDOR_SHA256", hashlib.sha256(lock.read_bytes()).hexdigest())

    def output(argv, **kwargs):
        if argv[0] == "readelf":
            return "0x0000000e (SONAME) Library soname: [libcublasLt.so.12]"
        assert argv == ["ninja", "-t", "commands", "ampere-products"]
        return "python /x/capture.py /x/nvcc -c a.cu -o a.o"

    monkeypatch.setattr(policy.subprocess, "check_output", output)
    return library, name, manifest["binary"]


@pytest.mark.parametrize("symbol", [None, "cutlass_fake_kernel", "new_local_entry", "ampere_bf16_s16816gemm"])
def test_vendor_trace_cli(tmp_path, monkeypatch, vendor_image, symbol):
    library, external, binary = vendor_image
    monkeypatch.chdir(tmp_path)
    exe = tmp_path / binary
    exe.write_bytes(b"image")
    trace = {
        "profile": "nano", "binary_sha256": {binary: hashlib.sha256(exe.read_bytes()).hexdigest()},
        "entries": [
            {"binary": binary, "sm": "sm_86", "entry_function": "test", "launches": 4},
            {"binary": binary, "sm": "sm_86", "entry_function": symbol or external, "launches": 32},
        ],
    }
    Path("active.json").write_text(json.dumps(trace))
    row = dict(gate.parse_ptxas(LOG, "a.cu")[0], products=[])
    row.update(sass_stack_bytes=8, sass_local_bytes=0)
    data = gate.resources(DUMP)
    monkeypatch.setattr(gate, "verify", lambda *args: ([row], data))
    monkeypatch.setattr(gate, "dump", lambda *args: data)
    monkeypatch.setattr(gate.sys, "argv", [
        "gate", "--arch", "86-real", "--cuobjdump", "cuobjdump", "--active", "active.json",
        "--compare-upstream", "--external-lib", str(library), str(exe),
    ])
    assert gate.main() == int(symbol is not None)
    report = json.loads(Path("spills.json").read_text())
    if symbol:
        assert "unknown active entry" in report["errors"][0]
        return
    result, = report["trace_checks"]
    assert result["owned_entries"] == 1 and result["owned_launches"] == 4
    item, = result["external_vendor"]
    assert item["entry_function"] == external and item["launches"] == 32
    assert item["soname"] == "libcublasLt.so.12" and "spill_stores_bytes" not in item
    assert "external_vendor" in Path("spills.md").read_text()


def test_vendor_cannot_override_local_spills(tmp_path, vendor_image):
    library, symbol, binary = vendor_image
    vendor = gate.spill_policy.verified_vendor(library)
    row = dict(baseline_row(), products=[binary], entry_function=symbol)
    exe = tmp_path / binary
    exe.write_bytes(b"exe")
    trace = {"profile": "nano", "binary_sha256": {binary: hashlib.sha256(b"exe").hexdigest()},
             "entries": [{"binary": binary, "sm": "sm_86", "entry_function": symbol}]}
    with pytest.raises(ValueError, match="active kernel spills"):
        gate.spill_policy.check_trace([row], trace, {str(exe): 1}, vendor=vendor)
    with pytest.raises(ValueError, match="unknown active entry"):
        gate.spill_policy.check_trace([], trace, {str(exe): 1})
    trace["entries"][0]["sm"] = "sm_80"
    with pytest.raises(ValueError, match="unknown active entry"):
        gate.spill_policy.check_trace([], trace, {str(exe): 1}, vendor=vendor)


def test_vendor_library_identity(vendor_image, monkeypatch):
    library, _, _ = vendor_image
    policy = gate.spill_policy
    monkeypatch.setattr(policy.subprocess, "check_output", lambda *a, **kw: "(SONAME) [other.so]")
    with pytest.raises(ValueError, match="SONAME"):
        policy.verified_vendor(library)
    library.write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA-256"):
        policy.verified_vendor(library)
    policy.VENDOR.write_text("{}")
    with pytest.raises(ValueError, match="unreviewed"):
        policy.verified_vendor(library)


def test_vendor_exact_name_at_reviewed_offset(vendor_image, monkeypatch):
    library, name, _ = vendor_image
    policy = gate.spill_policy
    data = json.loads(policy.VENDOR.read_text())
    data["symbols"][name]["offset"] += 1
    policy.VENDOR.write_text(json.dumps(data))
    monkeypatch.setattr(policy, "VENDOR_SHA256", hashlib.sha256(policy.VENDOR.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="reviewed offset"):
        policy.verified_vendor(library)


def test_replay_source_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    policy = gate.spill_policy
    monkeypatch.setattr(policy, "ROOT", tmp_path / "current")
    previous = tmp_path / "capture"
    Path("CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={previous}/engine\n")
    assert policy.source_root(previous / "engine/src/entry.cu") == previous
    with pytest.raises(ValueError, match="cannot locate"):
        policy.source_root(tmp_path / "other/src/entry.cu")


def test_windows_signatures(monkeypatch):
    from . import spill_policy as policy

    symbol = "_ZN47_GLOBAL__N__629c4860_14_native_mmvq_cu_02b5bc2824kernelILi5EEEv"
    other_root = symbol.replace("629c4860", "abcdef01")
    assert policy.windows_signature(symbol) == policy.windows_signature(other_root)
    assert policy.windows_signature(symbol) != policy.windows_signature(symbol.replace("Li5", "Li6"))
    monkeypatch.setattr(policy.shutil, "which", lambda _: None)
    assert policy.windows_signature("?func@@YAHH@Z") == "?func@@YAHH@Z"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Ninja paths and MSVC tools")
def test_windows_tools():
    from . import spill_policy as policy

    command = r'python "D:\gate tools\capture.py" "D:\CUDA tools\NVCC.EXE" -c "D:\src files\a.cu" -o a.obj'
    assert gate.objects(command) == {Path("a.obj"): r"D:\src files\a.cu"}
    assert policy.windows_signature("?func@@YAHH@Z") == "int __cdecl func(int)"
