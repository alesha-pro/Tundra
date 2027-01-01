"""The front end can locate a bundled engine before any model is loaded."""

import runpy
import shutil
from pathlib import Path


def test_runner_in_archive_and_checkout(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[2] / "engine/src/glimmer/sm86"
    archive = tmp_path / "unpacked"
    archive.mkdir()
    for name in ("glimmer_serve.py", "glimmer_protocol.py"):
        shutil.copy2(src / name, archive)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(archive))
    choose = runpy.run_path(str(archive / "glimmer_serve.py"))["default_runner"]
    assert choose() == Path("build/glimmer/sm86/tundra-glimmer-sm86")
    bundled = archive / "strata-glimmer-sm86"
    bundled.touch()
    assert choose() == bundled
    preferred = archive / "tundra-glimmer-sm86"
    preferred.touch()
    assert choose() == preferred


def test_prepare_from_source_build(tmp_path, monkeypatch):
    import os
    import pytest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "configs"))
    import prepare

    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    root = tmp_path / "models/glimmer/gsq-rco-gguf"
    root.mkdir(parents=True)
    for name in ("Muse-IQ3_XXS.gguf", "dflash-Q4_K.gguf", "mmproj-Q8_0.gguf"):
        (root / name).touch()
    suffix = ".exe" if os.name == "nt" else ""
    for preset in ("ampere-80", "ampere-86"):
        build = tmp_path / "engine/build" / preset
        fast = build / "glimmer/sm86" / ("tundra-glimmer-sm86" + suffix)
        fast.parent.mkdir(parents=True)
        (build / ("tundra" + suffix)).touch()
        (build / ("tundra-glimmer" + suffix)).touch()
        assert "--model" in prepare.prepare("glimmer", build)["args"]
        fast.touch()
        cfg = prepare.prepare("glimmer", build)
        assert cfg["exe"] == str(fast)
        assert cfg["args"][:6] == ["--model-dir", str(root.parent), "--gguf", str(root / "Muse-IQ3_XXS.gguf"),
                                   "--draft-gguf", str(root / "dflash-Q4_K.gguf")]
        if preset == "ampere-80":
            assert prepare.prepare("glimmer") == cfg
    with pytest.raises(ValueError, match="Multiple Ampere"):
        prepare.prepare("glimmer")

    (root / "Muse-IQ2_S.gguf").touch()
    with pytest.raises(ValueError) as exc:
        prepare.prepare("glimmer", build)
    assert str(exc.value).endswith("found 2: Muse-IQ2_S.gguf, Muse-IQ3_XXS.gguf")


def test_parallel_rejects_draft_gguf(tmp_path):
    import subprocess
    import sys

    serve = Path(__file__).resolve().parents[2] / "engine/src/glimmer/sm86/glimmer_serve.py"
    res = subprocess.run(
        [
            sys.executable,
            str(serve),
            "serve",
            "--model-dir",
            str(tmp_path),
            "--gguf",
            str(tmp_path / "target.gguf"),
            "--draft-gguf",
            str(tmp_path / "draft.gguf"),
            "--parallel",
            "2",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "--draft-gguf is not supported with --parallel > 1" in res.stderr
