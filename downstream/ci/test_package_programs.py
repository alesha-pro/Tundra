import os
from types import SimpleNamespace

import pytest

import package
from package import PROGRAMS, SUFFIX, build_archs, programs
from strata_cli import bench_facts, bench_standard


@pytest.mark.parametrize("nano,glimmer", [(False, False), (True, False), (False, True), (True, True)])
def test_companions_follow_build_flags(tmp_path, nano, glimmer):
    cache = tmp_path / "CMakeCache.txt"
    defaults = [tmp_path / (p + SUFFIX) for p in PROGRAMS]
    assert programs(tmp_path) == defaults
    # Leftovers from an earlier build must never enter an unrelated archive.
    for sub, probe in (("nemochonk", "tundra-nano-tp-probe"), ("glimmer/sm86", "tundra-glimmer-tp-probe")):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / (probe + SUFFIX)).touch()
    cache.write_text(
        f"STRATA_NANO_SM86:BOOL={'ON' if nano else 'OFF'}\n"
        f"STRATA_GLIMMER_SM86:BOOL={'ON' if glimmer else 'OFF'}\n"
    )
    expected = defaults.copy()
    if nano:
        expected.extend(tmp_path / "nemochonk" / (name + SUFFIX) for name in ("tundra-nemochonk-sm86", "tundra-nano-tp-probe"))
    if glimmer and os.name != "nt":
        expected.extend(tmp_path / "glimmer/sm86" / name for name in ("tundra-glimmer-sm86", "tundra-glimmer-tp-probe"))
    assert programs(tmp_path) == expected


@pytest.mark.parametrize("profile,expected", [
    ("AMPERE_FIRST", ["sm_86"]), ("AMPERE_80", ["sm_80"]), ("AMPERE_PAIR", ["sm_86", "sm_80"]),
])
def test_product_architectures(tmp_path, profile, expected):
    (tmp_path / "CMakeCache.txt").write_text(f"AMPERE_PROFILE:UNINITIALIZED={profile}\n")
    assert build_archs(tmp_path) == expected


@pytest.mark.parametrize("windows", [False, True])
def test_release_benchmark(tmp_path, monkeypatch, windows):
    # Stage both layouts without a CUDA toolkit or native executables.
    monkeypatch.setattr(package, "WIN", windows)
    monkeypatch.setattr(package, "SUFFIX", ".exe" if windows else "")
    monkeypatch.setattr(package, "PLATFORM", ("windows" if windows else "linux") + "-x86_64")
    monkeypatch.setattr(package, "stage_windows_runtime", lambda folder: None)
    monkeypatch.setattr(package, "subprocess", SimpleNamespace(
        check_output=package.subprocess.check_output, run=lambda *args, **kwargs: None))
    for path in programs(tmp_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runner")
        path.chmod(0o755)
    folder = tmp_path / "release"
    manifest = package.stage(tmp_path, folder, package.PRODUCT_VERSION, ["sm_86"])
    terminal = folder / "terminal"
    prompts = terminal / "bench/prompts/standard-v1"
    assert (prompts / "MANIFEST.sha256").is_file()
    assert bench_standard.load_corpus(prompts).sha256 == bench_standard.load_corpus().sha256
    assert (terminal / "COMMIT").read_text(encoding="utf-8").strip() == manifest["build_id"]
    assert bench_facts.git_commit(terminal) == manifest["build_id"]


@pytest.mark.parametrize("windows,channel,geometry", [(False, "stable", "q4_lite"), (False, "nightly", "flash_next"),
                                                     (True, "stable", "q4_lite")])
def test_install_meta(tmp_path, monkeypatch, windows, channel, geometry):
    """Every archive says what it is and which top-level paths it owns, so `tundra update` replaces only those."""
    import json
    monkeypatch.setattr(package, "WIN", windows)
    monkeypatch.setattr(package, "SUFFIX", ".exe" if windows else "")
    monkeypatch.setattr(package, "PLATFORM", ("windows" if windows else "linux") + "-x86_64")
    monkeypatch.setattr(package, "stage_windows_runtime", lambda folder: None)
    monkeypatch.setattr(package, "subprocess", SimpleNamespace(
        check_output=package.subprocess.check_output, run=lambda *args, **kwargs: None))
    build = tmp_path / "build"
    for path in programs(build):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runner")
        path.chmod(0o755)
    (build / "CMakeCache.txt").write_text(f"STRATA_GEOMETRY:STRING={geometry}\n")
    folder = tmp_path / "release"
    manifest = package.stage(build, folder, package.PRODUCT_VERSION, ["sm_86"], channel=channel)
    meta = json.loads((folder / package.INSTALL_META).read_text(encoding="utf-8"))
    assert meta == {
        "schema_version": 1, "product": "tundra", "version": package.PRODUCT_VERSION, "commit": manifest["build_id"],
        "channel": channel, "platform": "windows" if windows else "linux", "arch": "x86_64", "cuda": "cuda12.8",
        "geometry": geometry, "managed_paths": meta["managed_paths"],
    }
    assert len(meta["commit"]) == 40
    # It names every top-level path of the archive and nothing that belongs to the user.
    assert sorted(p.name for p in folder.iterdir()) == meta["managed_paths"]
    for owned in ("bin", "terminal", "configs", "docs", "licenses", "LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md",
                  "install-meta.json", "engine-component.json", "tundra" + (".exe" if windows else "")):
        assert owned in meta["managed_paths"]
    assert not {"models", ".venv", ".tundra-cache"} & set(meta["managed_paths"])
    assert not [p for p in meta["managed_paths"] if p.endswith(".json") and p not in ("install-meta.json", "engine-component.json")]
    assert package.INSTALL_META in {f["path"] for f in manifest["files"]}
    assert (folder / "docs/UPDATING.md").is_file()
    # The updater accepts what the packager wrote.
    from strata_cli import updater
    assert updater.staged_managed(folder) == meta["managed_paths"]


def test_install_meta_refuses_an_unknown_channel(tmp_path):
    tmp_path.joinpath("bin").mkdir()
    with pytest.raises(ValueError, match="channel"):
        package.install_meta(tmp_path, "0.3.1", "a" * 40, "beta", "q4_lite")


@pytest.mark.parametrize("text,expected", [("", "q4_lite"), ("STRATA_GEOMETRY:STRING=flash_next\n", "flash_next"),
                                           ("STRATA_GEOMETRY:STRING=q4_lite\n", "q4_lite")])
def test_build_geometry(tmp_path, text, expected):
    (tmp_path / "CMakeCache.txt").write_text(text)
    assert package.build_geometry(tmp_path) == expected
    (tmp_path / "CMakeCache.txt").write_text("STRATA_GEOMETRY:STRING=mystery\n")
    with pytest.raises(ValueError):
        package.build_geometry(tmp_path)


def test_staged_package_pins_tokenizers_and_linux_cuda12_wrapper(tmp_path, monkeypatch):
    """Issue #57: packaged requirements.txt pins tokenizers and Linux bin/tundra probes CUDA 12 lib dirs."""
    monkeypatch.setattr(package, "WIN", False)
    monkeypatch.setattr(package, "SUFFIX", "")
    monkeypatch.setattr(package, "PLATFORM", "linux-x86_64")
    monkeypatch.setattr(package, "subprocess", SimpleNamespace(
        check_output=package.subprocess.check_output, run=lambda *args, **kwargs: None))
    build = tmp_path / "build"
    for path in programs(build):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runner")
        path.chmod(0o755)
    folder = tmp_path / "release"
    manifest = package.stage(build, folder, package.PRODUCT_VERSION, ["sm_86"])
    reqs = (folder / "requirements.txt").read_text(encoding="utf-8")
    assert any(line.strip().startswith("tokenizers==") for line in reqs.splitlines())
    assert "requirements.txt" in {f["path"] for f in manifest["files"]}
    wrapper = (folder / "bin/tundra").read_text(encoding="utf-8")
    assert wrapper.startswith("#!/bin/sh\n")
    assert "LD_LIBRARY_PATH" in wrapper
    assert "/usr/local/cuda-12.8/lib64" in wrapper
    assert "terminal/strata.py" in wrapper

    if os.name != "nt":
        import subprocess as real_sub

        (folder / "lib").mkdir()
        probe = tmp_path / "print_ld.py"
        probe.write_text("import os, sys; print(os.environ.get('LD_LIBRARY_PATH', '<UNSET>'))\n", encoding="utf-8")
        # Replace final exec target with python3 probe to inspect normalized LD_LIBRARY_PATH in /bin/sh.
        test_wrap = tmp_path / "test_wrap.sh"
        test_wrap.write_text(
            wrapper.replace('"$TUNDRA_HOME/terminal/strata.py"', f'"{probe}"').replace(
                'TUNDRA_HOME="$(cd "$(dirname "$0")/.." && pwd)"',
                f'TUNDRA_HOME="{folder}"',
            ),
            encoding="utf-8",
        )
        test_wrap.chmod(0o755)
        env = dict(os.environ, LD_LIBRARY_PATH=":/user::/path with space:/user:")
        got = real_sub.check_output(["/bin/sh", str(test_wrap)], env=env, text=True).strip()
        assert got.startswith("/user:/path with space:")
        assert "::" not in got
        assert not got.startswith(":") and not got.endswith(":")
        assert str(folder / "lib") in got.split(":")


def test_staged_nightly_reports_installed_nightly_version(tmp_path, monkeypatch):
    """P2-5: staged nightly bin/tundra --version prints the installed nightly version from install-meta.json."""
    import subprocess as real_sub
    import sys

    monkeypatch.setattr(package, "WIN", False)
    monkeypatch.setattr(package, "SUFFIX", "")
    monkeypatch.setattr(package, "PLATFORM", "linux-x86_64")
    monkeypatch.setattr(package, "subprocess", SimpleNamespace(
        check_output=package.subprocess.check_output, run=lambda *args, **kwargs: None))
    build = tmp_path / "build"
    for path in programs(build):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runner")
        path.chmod(0o755)
    folder = tmp_path / "nightly-release"
    package.stage(build, folder, "0.3.0.20261231", ["sm_86"], channel="nightly")
    done = real_sub.run(
        [sys.executable, str(folder / "terminal/strata.py"), "--version"],
        capture_output=True,
        text=True,
        cwd=folder,
        check=True,
    )
    assert done.stdout.startswith("tundra 0.3.0.20261231 (nightly; python "), done.stdout
