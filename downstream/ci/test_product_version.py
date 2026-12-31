"""Tundra has one product version. Every place that states it must agree."""

import json
import re
import shlex
import subprocess
import sys

from package import ROOT

sys.path.insert(0, str(ROOT / "terminal"))

import modular_flags  # noqa: E402
import strata_cli  # noqa: E402

BRAND = json.loads((ROOT / "brand/brand.json").read_text(encoding="utf-8"))
VERSION = BRAND["version"]
ARCHIVE = f"tundra-{VERSION}-linux-x86_64-cuda12.8.tar.gz"
GUIDES = ("README.md", "downstream/docs/README.tundra.md")
PROFILES = {
    "hy41.json": "hy41",
    "qwen4.json": "qwen4",
    "flash.json": "qwen4",
    "glimmer.json": "glimmer",
    "nano.json": "nano",
    "inkling.json": "inkling",
    "dsv41.json": "dsv41",
}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_the_version_is_a_plain_release_number():
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION)
    assert VERSION == "0.3.0"


def test_python_and_native_programs_carry_it():
    assert strata_cli.PRODUCT_VERSION == VERSION
    header = read("engine/include/strata/platform/product.hpp")
    assert f'#define TUNDRA_PRODUCT_VERSION "{VERSION}"' in header
    assert f'#define TUNDRA_PRODUCT "{BRAND["cli_prog"]}"' in header


def test_the_launcher_prints_it_without_a_build_number():
    done = subprocess.run(
        [sys.executable, str(ROOT / "terminal/strata.py"), "--version"],
        capture_output=True,
        text=True,
        cwd=ROOT / "terminal",
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(f"tundra {VERSION} (python "), done.stdout
    assert "build" not in done.stdout


def test_guides_name_the_archive_of_this_version():
    for name in GUIDES:
        text = read(name)
        assert ARCHIVE in text, name
        assert f"/releases/download/v{VERSION}/{ARCHIVE}" in text, name
        assert f"version-v{VERSION}-" in text, name
        assert set(re.findall(r"tundra-([0-9.]+)-linux", text)) == {VERSION}, name
    for name in ("downstream/docs/BUILDING.md", "downstream/docs/RELEASE.md"):
        assert set(re.findall(r"--version ([0-9.]+)", read(name))) == {VERSION}, name


def test_the_web_page_shows_it():
    page = read("terminal/serve/web/index.html")
    shown = re.findall(r"data-product-version>v([0-9.]+)<", page)
    assert shown and set(shown) == {VERSION}
    assert "<title>Tundra</title>" in page


def test_guide_commands_are_real():
    """Every serve line in the guides parses, and its model takes the flags."""
    for name in GUIDES:
        lines = [x for x in read(name).splitlines() if x.startswith("bin/tundra ")]
        assert len(lines) >= 10, name
        for line in lines:
            words = shlex.split(line)
            assert words[1] == "serve", line
            config, rest = modular_flags.parse(words[2:], {}, check_files=False, cwd=ROOT)
            family = PROFILES[rest[rest.index("--config") + 1]]
            assert modular_flags.family_errors(family, config) == [], line
            assert set(rest[::2]) <= {"--config", "--port"}, line
        cards = re.findall(r"^python3? configs/launch\.py ([124]) ", read(name), re.MULTILINE)
        multi = re.findall(r"^python3? configs/launch\.py ([24]) ", read("downstream/docs/BUILDING.md"), re.MULTILINE)
        assert cards + multi == ["1", "2", "4"], name
        assert (ROOT / "configs/launch.py").is_file()
