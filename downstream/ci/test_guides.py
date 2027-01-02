"""Check local Markdown links and GitHub picture sources in both layouts."""

import posixpath
import re
import shutil
from pathlib import Path

import pytest
from package import ROOT, stage_guides

DOCS = Path("downstream/docs")
GUIDES = ("BENCHMARKS.md", "BUILDING.md", "HARDWARE.md", "UPSTREAM-SYNC.md")
LINK = re.compile(
    r'(?<=\]\()[^\s)]+|(?<=src=")[^"]+|(?<=srcset=")[^"]+|(?<=href=")[^"]+'
)


def check_links(root, page):
    text = page.read_text(encoding="utf-8")
    for url in LINK.findall(text):
        if url.startswith(("http://", "https://")):
            continue
        name, _, fragment = url.partition("#")
        path = (page.parent / name).resolve() if name else page.resolve()
        assert path.is_relative_to(root.resolve()) and path.exists(), (page, url)
        if fragment:
            titles = re.findall(
                r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE
            )
            slugs = {
                re.sub(r"[^\w -]", "", s.lower()).replace(" ", "-") for s in titles
            }
            assert fragment in slugs, (page, url)


def test_readme_mirror():
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    mirror = (ROOT / DOCS / "README.tundra.md").read_text(encoding="utf-8")

    def relative(match):
        url = match[0]
        if url.startswith(("http://", "https://", "#")):
            return url
        path, sep, anchor = url.partition("#")
        return posixpath.relpath(path, DOCS.as_posix()) + sep + anchor

    assert LINK.sub(relative, source) == mirror
    assert len(source.splitlines()) <= 150
    assert source.count("<details>") == source.count("</details>") == 7
    rows = re.findall(r"<details>\s*<summary><(?:img|picture).*?<b>([^<]+)</b></summary>", source)
    assert rows == [
        "Qwen4-35B-A3B", "Meta Muse-Glimmer 1.5 30B", "Qwen3.8-Flash-Next",
        "Hy4.1-Flash", "Inkling 2 Mini", "Mistral 5 NemoChonk Nano", "DeepSeek-V4.1-Flash",
    ]
    assert "modular" not in source.lower() and not re.search(r"^\|", source, re.MULTILINE)
    assert source.count("bin/tundra serve --config ") >= 13
    assert "](engine/src/glimmer/sm86/README.md)" in source
    for theme in ("dark", "light"):
        assert f"downstream/brand/assets/tundra-wordmark-{theme}.svg" in source
    for guide in GUIDES[:3]:
        assert f"downstream/docs/{guide}" in source


@pytest.mark.parametrize(
    "name", ["README.md", DOCS / "README.tundra.md", *(DOCS / g for g in GUIDES)]
)
def test_repository_links(name):
    check_links(ROOT, ROOT / name)


def test_archive_guides(tmp_path):
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md"):
        shutil.copy2(ROOT / name, tmp_path / name)
    revision = "a" * 40
    stage_guides(tmp_path, revision)
    for page in tmp_path.rglob("*.md"):
        if page.name != "THIRD_PARTY_LICENSES.md":
            check_links(tmp_path, page)
    readme = (tmp_path / "README.tundra.md").read_text(encoding="utf-8")
    assert (tmp_path / "docs/media/frost.png").read_bytes() == (ROOT / "docs/media/frost.png").read_bytes()
    assert "](docs/FROST.md)" in readme
    assert "](docs/HARDWARE.md)" in readme
    assert "](README.glimmer.md)" in readme
    assert f"/blob/{revision}/downstream/sync/sync.sh" in readme
    assert (
        f"/tree/{revision}/configs/ampere-profiles"
        in (tmp_path / DOCS / "HARDWARE.md").read_text()
    )
