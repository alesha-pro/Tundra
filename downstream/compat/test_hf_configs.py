import json

import check_hf_configs as compat
import pytest

FIX = compat.HERE / "fixtures"


@pytest.mark.parametrize(
    "name",
    [
        "strata-qwen4-gsq-iq3s-1x3090-uncensored.json",
        "strata-qwen4-gsq-iq3xxs-1x3090-uncensored.json",
        "strata-qwen4-gsq-iq3xxs-batch-uncensored.json",
    ],
)
def test_card_command(name):
    env = {"STRATA_NO_ARENA_THP": "1", "STRATA_GDN_SPLIT": "16", "STRATA_MOE_SH9": "0"}
    assert compat.check(FIX / name, env)[1] == 3


def test_environment_precedence():
    assert compat.check(
        FIX / "cache.json", {"STRATA_MOE_SH9": "1", "TUNDRA_MOE_SH9": "0"}
    ) == (6, 2)


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_vision(mode, tmp_path):
    file = tmp_path / "config.json"
    cfg = json.loads((FIX / "vision.json").read_text())
    cfg["args"][5] = mode
    file.write_text(json.dumps(cfg))
    assert compat.check(file) == (8, 1)


@pytest.mark.parametrize(
    "actual", [[], ["--prompt-cache", "1"], ["--prompt-cache", "6"] * 2]
)
def test_detect_changed_cache(actual):
    with pytest.raises(ValueError):
        compat.verify_flags(["--prompt-cache", "6"], actual)


def test_detect_bad_vision():
    with pytest.raises(ValueError):
        compat.verify_flags(["--vision-mode", "cpu"], ["--vision-mode", "gpu"])


def test_environment_loss(monkeypatch):
    monkeypatch.setattr(compat.server.brand, "export_env", lambda env: {})
    with pytest.raises(ValueError, match="alias mismatch"):
        compat.check(FIX / "cache.json")


def test_build_guide_plan(tmp_path):
    doc = (compat.HERE.parent / "docs/BUILDING.md").read_text()
    raw = doc.split("```json\n", 1)[1].split("```", 1)[0]
    cfg = json.loads(raw)
    assert cfg["arch"] == "muse-glimmer"
    for flag in ("--model", "--mmproj"):
        filename = cfg["args"][cfg["args"].index(flag) + 1].split("/")[-1]
        assert f'--include "{filename}"' in doc or f'"{filename}" --local-dir' in doc
    path = tmp_path / "run.json"
    path.write_text(raw)
    assert compat.check(path) == (8, 0)


def test_qwen4_release_dflash_prefill(tmp_path, monkeypatch, capsys):
    from configs import prepare

    root = tmp_path / "models/qwen4"
    (root / "ngram").mkdir(parents=True)
    for name in ("model-00001-of-00002.gguf", "ngram/ple.gguf", "expert-profile.bin",
                 "dflash2.pack", "mmproj-F16.gguf"):
        (root / name).touch()
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    build = tmp_path / "engine/build/ampere-80"
    (build / "bin").mkdir(parents=True)
    suffix = ".exe" if prepare.os.name == "nt" else ""
    (build / ("tundra" + suffix)).touch()
    (build / "bin" / ("tundra-vision" + suffix)).touch()
    calls = []
    # The Qwen4 vision probe also uses subprocess.run, but expects a CompletedProcess.
    with monkeypatch.context() as prep:
        prep.setattr(prepare.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
        cfg = prepare.prepare("qwen4")
    assert cfg["exe"] == str(build / ("tundra" + suffix))
    assert cfg["vision"]["exe"] == str(build / "bin" / ("tundra-vision" + suffix))
    trunk = root / "trunk40.gguf"
    assert calls[0][1:] == [prepare.TOOLS / "qwen4_split_gguf.py", "--gguf",
                            str(root / "model-00001-of-00002.gguf"), "--out", trunk]
    assert calls[1][1:4] == [prepare.TOOLS / "iq_pack.py", "--gguf", str(trunk)]
    assert cfg["vision"]["mmproj"] == str(root / "mmproj-F16.gguf")
    assert cfg["args"][cfg["args"].index("--prefill") + 1] == "auto"
    monkeypatch.setattr(compat.drafting, "pack_ready", lambda *a: True)
    monkeypatch.setattr(compat.drafting, "computer_language_signals", lambda: {"ui": ["ru"]})
    monkeypatch.setattr(compat.drafting, "hardware_of_config", lambda cfg: ("cuda", ["sm_86"]))
    monkeypatch.setattr(compat.server, "drafting_vram_mib", lambda *a: 12288)
    for prefill in ("auto", None, "512"):
        raw = cfg["args"].copy()
        i = raw.index("--prefill")
        raw[i:i+2] = ["--prefill", prefill] if prefill else []
        args = compat.server.engine_args({**cfg, "args": raw}, cfg["exe"])
        assert args[args.index("--native") + 1] == str(trunk)
        assert args[args.index("--ple-gguf") + 1] == str(root / "ngram/ple.gguf")
        assert args.count("--prefill") == 1
        assert args[args.index("--prefill") + 1] == (prefill or "auto")
        assert args[args.index("--spec") + 1] == "6"
        assert args[args.index("--draft") + 1] == "dflash2"
        assert args[args.index("--draft-conf") + 1] == "0.35"
        assert args[args.index("--mtp-draft-vocab") + 1].endswith("draft_vocab_cyrillic.bin")
        assert "--vision" in args and "--mmproj" not in args
    output = capsys.readouterr().out
    assert "[tundra] drafting: draft vocabulary: draft_vocab_cyrillic.bin" in output
    assert "[strata] drafting:" not in output


def test_prepare_nano_and_glimmer_defaults(tmp_path, monkeypatch):
    from configs import prepare

    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    build = tmp_path / "engine/build/ampere-86"
    (build / "nemochonk").mkdir(parents=True)
    (build / "glimmer/sm86").mkdir(parents=True)
    suffix = ".exe" if prepare.os.name == "nt" else ""
    (build / ("tundra" + suffix)).touch()
    (build / "nemochonk" / ("tundra-nemochonk-sm86" + suffix)).touch()
    (build / "glimmer/sm86" / ("tundra-glimmer-sm86" + suffix)).touch()

    (tmp_path / "models/nano").mkdir(parents=True)
    nano_cfg = prepare.prepare("nano")
    nano_args = nano_cfg["args"]
    expected_reserve = "1.0" if prepare.os.name == "nt" else "0.5"
    assert nano_args[nano_args.index("--vram-reserve-gb") + 1] == expected_reserve
    assert "--route-packet" in nano_args
    assert "--split-early-cpu" in nano_args
    assert nano_args[nano_args.index("--cache-budget") + 1] == "4"
    assert compat.server.engine_args(nano_cfg) == nano_args
    for override in (dict(vram_reserve_mib=2048), dict(user_args=["--vram-reserve-mib", "2048"])):
        argv = compat.server.engine_args({**nano_cfg, **override})
        assert "--vram-reserve-mib" not in argv and argv.count("--vram-reserve-gb") == 1
        assert float(argv[argv.index("--vram-reserve-gb") + 1]) == 2.0
    argv = compat.server.engine_args(dict(nano_cfg, user_args=["--overlap", "0", "--no-route-packet"]))
    assert "--split-early-cpu" not in argv and argv[-1] == "--no-route-packet"

    glimmer_root = tmp_path / "models/glimmer/gsq-rco-gguf"
    glimmer_root.mkdir(parents=True)
    (glimmer_root / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf").touch()
    (glimmer_root / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf").touch()
    glimmer_cfg = prepare.prepare("glimmer")
    glimmer_args = glimmer_cfg["args"]
    assert glimmer_args[glimmer_args.index("--kv-type") + 1] == "auto"


@pytest.mark.parametrize("name", ["qwen4", "ud", "flash"])
def test_speculative_options_reach_engine(tmp_path, monkeypatch, name):
    from configs import prepare

    root = tmp_path / "models" / name
    (root / "ngram").mkdir(parents=True)
    suffix = ".exe" if prepare.os.name == "nt" else ""
    (tmp_path / ("tundra" + suffix)).touch()
    for file in ("target-00001-of-00002.gguf", "ngram/ple.gguf" if name == "qwen4" else "target-00002-of-00002.gguf",
                 "expert-profile.bin", "dflash2.pack"):
        (root / file).touch()
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    with monkeypatch.context() as prep:
        prep.setattr(prepare.subprocess, "run", lambda *a, **kw: None)
        default = prepare.prepare(name)
        assert "--adaptive-draft" not in default["args"] and "--corpus-draft" not in default["args"]
        with pytest.raises(ValueError, match="need DFlash2"):
            prepare.prepare(name, drafting="off", corpus_draft=True)
        cfg = prepare.prepare(name, adaptive_draft=True, corpus_draft=True)
    monkeypatch.setattr(compat.drafting, "pack_ready", lambda *a: True)
    monkeypatch.setattr(compat.drafting, "hardware_of_config", lambda cfg: ("cuda", ["sm_86"]))
    monkeypatch.setattr(compat.server, "drafting_vram_mib", lambda *a: 24576)
    args = compat.server.engine_args(cfg, cfg["exe"])
    assert args.count("--adaptive-draft") == args.count("--corpus-draft") == 1
    assert args[args.index("--draft") + 1] == "dflash2"
    assert args.count("--spec") == 1 and args[args.index("--spec") + 1] == "8"
