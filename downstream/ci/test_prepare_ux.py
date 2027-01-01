"""Unit tests for configs/prepare.py qwen4 multi-GPU & host handling and serve --config CLI overrides (Issue #72)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[2]
TERMINAL = REPO / "terminal"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli import cli as strata_cli  # noqa: E402


def _load_prepare():
    spec = importlib.util.spec_from_file_location("tundra_test_prepare_ux", REPO / "configs/prepare.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_qwen4_tree(td: Path) -> Path:
    exe = td / ("tundra.exe" if os.name == "nt" else "tundra")
    exe.write_bytes(b"")
    root = td / "models/qwen4"
    (root / "ngram").mkdir(parents=True)
    (root / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf").write_bytes(b"shard1")
    (root / "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf").write_bytes(b"ple")
    (root / "dflash2-q4_0-sel4.pack").write_bytes(b"dflash")
    return root


def test_prepare_qwen4_single_gpu_and_default_host(tmp_path):
    mod = _load_prepare()
    _make_qwen4_tree(tmp_path)
    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run"):
        cfg = mod.prepare("qwen4")
    assert cfg["host"] == "127.0.0.1"
    assert cfg["port"] == 8080
    assert "gpu" not in cfg

    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run"):
        cfg_one = mod.prepare("qwen4", gpus=1)
    assert cfg_one == cfg


def test_prepare_qwen4_multi_gpu_variants_and_host_0000(tmp_path):
    mod = _load_prepare()
    _make_qwen4_tree(tmp_path)
    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run"):
        cfg_2 = mod.prepare("qwen4", gpus=2, host="0.0.0.0", port=9000)
        cfg_tp2 = mod.prepare("qwen4", tp=2, host="0.0.0.0")
        cfg_explicit = mod.prepare("qwen4", gpu="2,3")
        cfg_auto_2 = mod.prepare("qwen4", gpus="auto", detected_gpus=[0, 1])
        cfg_auto_1 = mod.prepare("qwen4", gpus="auto", detected_gpus=[0])

    assert cfg_2["gpu"] == [0, 1]
    assert cfg_2["host"] == "0.0.0.0"
    assert cfg_2["port"] == 9000
    assert cfg_tp2["gpu"] == [0, 1]
    assert cfg_tp2["host"] == "0.0.0.0"
    assert cfg_explicit["gpu"] == [2, 3]
    assert cfg_auto_2["gpu"] == [0, 1]
    assert "gpu" not in cfg_auto_1


def test_prepare_rejects_conflicting_gpu_or_bad_host(tmp_path):
    mod = _load_prepare()
    _make_qwen4_tree(tmp_path)
    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run"):
        with pytest.raises(ValueError, match="disagrees"):
            mod.prepare("qwen4", gpus=2, tp=4)
        with pytest.raises(ValueError, match="disagrees"):
            mod.prepare("qwen4", gpu="0,1", gpus=3)
        with pytest.raises(ValueError, match="duplicate"):
            mod.prepare("qwen4", gpu="0,0")
        with pytest.raises(ValueError, match="host"):
            mod.prepare("qwen4", host="bad host")
        with pytest.raises(ValueError, match="port"):
            mod.prepare("qwen4", port=70000)


def test_prepare_summary_hints_for_2x3090_and_lan(tmp_path):
    mod = _load_prepare()
    _make_qwen4_tree(tmp_path)
    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run"):
        cfg = mod.prepare("qwen4")
    lines = "\n".join(mod._format_summary("qwen4", cfg, detected=[0, 1], explicit_gpu=False))
    assert "Detected 2 NVIDIA GPUs (0,1)" in lines
    assert "--gpus 2" in lines
    assert "--gpu 0,1" in lines
    assert "--host 0.0.0.0" in lines

    cfg_2 = {**cfg, "gpu": [0, 1], "host": "0.0.0.0"}
    lines_2 = "\n".join(mod._format_summary("qwen4", cfg_2, detected=[0, 1], explicit_gpu=True))
    assert "host=0.0.0.0" in lines_2
    assert "gpu=0,1" in lines_2
    assert "Detected 2 NVIDIA GPUs" not in lines_2
    assert "Bound to loopback" not in lines_2


def test_serve_config_cli_override_precedence_and_layer_split(tmp_path):
    mod = _load_prepare()
    _make_qwen4_tree(tmp_path)
    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run"):
        cfg_1 = mod.prepare("qwen4")
        cfg_2 = mod.prepare("qwen4", gpus=2, host="0.0.0.0")

    path_1 = tmp_path / "qwen4.json"
    path_2 = tmp_path / "qwen4-2gpu.json"
    path_1.write_text(json.dumps(cfg_1, indent=2) + "\n", encoding="utf-8")
    path_2.write_text(json.dumps(cfg_2, indent=2) + "\n", encoding="utf-8")

    ap = strata_cli.parser()

    # 1. Config host=127.0.0.1 overridden by CLI --host 0.0.0.0 + CLI --gpu 0,1 enables layer split.
    ns = ap.parse_args(["serve", "--config", str(path_1), "--host", "0.0.0.0", "--gpu", "0,1"])
    plan, server_args = strata_cli._launch_plan(str(path_1), ns)
    assert plan["effective"]["host"] == "0.0.0.0"
    assert plan["origin"]["host"] == "command"
    assert "--host" in server_args and server_args[server_args.index("--host") + 1] == "0.0.0.0"
    assert "--gpu" in server_args and server_args[server_args.index("--gpu") + 1] == "0,1"
    assert "--layer-split" in plan["engine_argv"]
    assert plan["engine_argv"][plan["engine_argv"].index("--layer-split") + 1] == "auto"

    # 2. Config host=0.0.0.0 and gpu=[0, 1] honored when CLI omits overrides.
    ns2 = ap.parse_args(["serve", "--config", str(path_2)])
    plan2, server_args2 = strata_cli._launch_plan(str(path_2), ns2)
    assert plan2["effective"]["host"] == "0.0.0.0"
    assert plan2["origin"]["host"] == "run_config"
    assert "--host" in server_args2 and server_args2[server_args2.index("--host") + 1] == "0.0.0.0"
    assert "--layer-split" in plan2["engine_argv"]
    assert plan2["engine_argv"][plan2["engine_argv"].index("--layer-split") + 1] == "auto"

    # 3. Config host=0.0.0.0 overridden back to loopback by CLI --host 127.0.0.1.
    ns3 = ap.parse_args(["serve", "--config", str(path_2), "--host", "127.0.0.1"])
    plan3, _ = strata_cli._launch_plan(str(path_2), ns3)
    assert plan3["effective"]["host"] == "127.0.0.1"
    assert plan3["origin"]["host"] == "command"


def _make_glimmer_tree(td: Path, *, sm86: bool) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    if sm86:
        exe = td / "glimmer/sm86" / ("tundra-glimmer-sm86" + suffix)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"")
    else:
        (td / ("tundra-glimmer" + suffix)).write_bytes(b"")
    root = td / "models/glimmer"
    (root / "gsq-rco-gguf").mkdir(parents=True, exist_ok=True)
    (root / "packed-int4").mkdir(parents=True, exist_ok=True)
    (root / "gsq-rco-gguf/Muse-Glimmer.gguf").write_bytes(b"g")
    (root / "gsq-rco-gguf/dflash.gguf").write_bytes(b"d")
    (root / "gsq-rco-gguf/mmproj.gguf").write_bytes(b"m")
    return root


def _make_hy40_tree(td: Path) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    (td / ("tundra-hy4" + suffix)).write_bytes(b"")
    root = td / "models/hy40"
    root.mkdir(parents=True, exist_ok=True)
    (root / "hy4-00001-of-00002.gguf").write_bytes(b"h")
    (root / "mmproj.gguf").write_bytes(b"m")
    return root


def test_prepare_enforces_family_gpu_limits_and_auto_conflicts(tmp_path):
    mod = _load_prepare()

    # Portable Glimmer: supports only 1 or 2 GPUs.
    portable_root = tmp_path / "portable"
    portable_root.mkdir()
    _make_glimmer_tree(portable_root, sm86=False)
    with mock.patch.object(mod, "ROOT", portable_root):
        cfg_ok = mod.prepare("glimmer", gpus=2)
        assert cfg_ok["gpu"] == [0, 1]
        assert ["--gpus", "2"] == cfg_ok["args"][-2:]
        cfg_auto = mod.prepare("glimmer", gpus="auto", detected_gpus=[0, 1, 2, 3])
        assert cfg_auto["gpu"] == [0, 1]
        with pytest.raises(ValueError, match="1 or 2"):
            mod.prepare("glimmer", gpus=4)
        with pytest.raises(ValueError, match="1 or 2"):
            mod.prepare("glimmer", gpu="0,1,2")
        with pytest.raises(ValueError, match="--gpus auto cannot be combined"):
            mod.prepare("glimmer", gpus="auto", tp=2, detected_gpus=[0])

    # Hy4.1: supports only 1, 2 or 4 GPUs.
    hy_root = tmp_path / "hy40"
    hy_root.mkdir()
    _make_hy40_tree(hy_root)
    with mock.patch.object(mod, "ROOT", hy_root):
        cfg_tp2 = mod.prepare("hy40", tp=2)
        assert cfg_tp2["gpu"] == [0, 1]
        assert ["--tp", "2"] == cfg_tp2["args"][-2:]
        cfg_tp4 = mod.prepare("hy40", tp=4)
        assert cfg_tp4["gpu"] == [0, 1, 2, 3]
        cfg_auto3 = mod.prepare("hy40", gpus="auto", detected_gpus=[0, 1, 2])
        assert cfg_auto3["gpu"] == [0, 1]
        with pytest.raises(ValueError, match="1, 2 or 4"):
            mod.prepare("hy40", tp=3)
        with pytest.raises(ValueError, match="1, 2 or 4"):
            mod.prepare("hy40", gpu="0,1,2")
        with pytest.raises(ValueError, match="--gpus auto cannot be combined"):
            mod.prepare("hy40", gpus="auto", tp=4, detected_gpus=[0, 1])


def test_prepare_and_serve_glimmer_sm86_loopback_and_gpu_policy(tmp_path):
    mod = _load_prepare()
    _make_glimmer_tree(tmp_path, sm86=True)
    with mock.patch.object(mod, "ROOT", tmp_path):
        # Non-loopback host must be refused at preparation time.
        with pytest.raises(ValueError, match="loopback"):
            mod.prepare("glimmer", host="0.0.0.0")
        with pytest.raises(ValueError, match="1..4"):
            mod.prepare("glimmer", gpus=5)
        cfg_1 = mod.prepare("glimmer")
        cfg_2 = mod.prepare("glimmer", gpus=2)

    assert cfg_1["host"] == "127.0.0.1"
    assert "--tp" in cfg_2["args"] and cfg_2["args"][cfg_2["args"].index("--tp") + 1] == "2"

    # Family-specific hints for SM86 must NOT suggest --host 0.0.0.0 or serve --gpu.
    summary = "\n".join(mod._format_summary("glimmer", cfg_1, detected=[0, 1], explicit_gpu=False))
    assert "0.0.0.0" not in summary
    assert "serve --gpu" not in summary
    assert "--gpu 0,1" not in summary
    assert "prepare.py glimmer --gpus 2" in summary
    assert "loopback" in summary.lower()

    # serve --gpu on Glimmer SM86 must be refused cleanly instead of being a silent no-op.
    cfg_path = tmp_path / "glimmer.json"
    cfg_path.write_text(json.dumps(cfg_1, indent=2) + "\n", encoding="utf-8")
    ap = strata_cli.parser()
    ns = ap.parse_args(["serve", "--config", str(cfg_path), "--gpu", "0,1"])
    with pytest.raises(strata_cli.ProfileError, match="does not support serve --gpu"):
        strata_cli._launch_plan(str(cfg_path), ns)


def _make_nano_tree(td: Path, *, gguf: bool) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    if gguf:
        exe = td / "nemochonk" / ("tundra-nemochonk" + suffix)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"")
        root = td / "models/nano-gguf"
        (root / "UD-Q4_K_XL").mkdir(parents=True, exist_ok=True)
        (root / "UD-Q4_K_XL/Nano-00001-of-00002.gguf").write_bytes(b"n")
        (root / "mtp.gguf").write_bytes(b"mtp")
        (root / "mmproj.gguf").write_bytes(b"mm")
    else:
        exe = td / "nemochonk" / ("tundra-nemochonk-sm86" + suffix)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"")
        root = td / "models/nano"
        root.mkdir(parents=True, exist_ok=True)
    return root


def _make_inkling_tree(td: Path) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    exe = td / "src/inkling2" / ("tundra-inkling" + suffix)
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"")
    root = td / "models/inkling"
    root.mkdir(parents=True, exist_ok=True)
    (root / "Inkling-2-Mini.gguf").write_bytes(b"ink")
    (root / "mmproj.gguf").write_bytes(b"mm")
    (root / "dspark.gguf").write_bytes(b"ds")
    return root


@pytest.mark.parametrize("name,gguf", [("nano", False), ("nano-gguf", True)])
def test_prepare_and_launch_nano_multi_gpu_forwards_child_gpus_flag(tmp_path, name, gguf):
    mod = _load_prepare()
    _make_nano_tree(tmp_path, gguf=gguf)
    with mock.patch.object(mod, "ROOT", tmp_path):
        cfg_1 = mod.prepare(name)
        cfg_2 = mod.prepare(name, gpus=2)
        cfg_auto = mod.prepare(name, gpus="auto", detected_gpus=[0, 1])

    # prepare.py stores GPU selection only in cfg["gpu"] (no duplicated --gpus in saved args).
    assert "gpu" not in cfg_1 and "--gpus" not in cfg_1["args"]
    for cfg in (cfg_2, cfg_auto):
        assert cfg["gpu"] == [0, 1]
        assert "--gpus" not in cfg["args"]

    # Verify final child argv across all combinations: single, multi, reorder, narrow (2->1), and widen (2->3).
    ap = strata_cli.parser()
    for label, cfg, extra_cli, want_gpus in (
        ("single", cfg_1, [], None),
        ("two-from-config", cfg_2, [], "2"),
        ("two-from-auto", cfg_auto, [], "2"),
        ("widen-1-to-2", cfg_1, ["--gpu", "0,1"], "2"),
        ("reorder-2", cfg_2, ["--gpu", "1,0"], "2"),
        ("narrow-2-to-1", cfg_2, ["--gpu", "1"], None),
        ("widen-2-to-3", cfg_2, ["--gpu", "0,1,2"], "3"),
    ):
        cfg_path = tmp_path / f"{name}-{label}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        ns = ap.parse_args(["serve", "--config", str(cfg_path), *extra_cli])
        plan, _ = strata_cli._launch_plan(str(cfg_path), ns)
        argv = plan["engine_argv"]
        if want_gpus is None:
            assert "--gpus" not in argv, f"{name}/{label}: unexpected --gpus in {argv}"
        else:
            assert "--gpus" in argv, f"{name}/{label}: missing --gpus in {argv}"
            assert argv[argv.index("--gpus") + 1] == want_gpus

    # Hand-edited configs with incompatible explicit --gpus / --gpu-ids fail fast with ProfileError (exit 2).
    for bad_label, extra_arg in (("explicit-gpu-ids", ["--gpu-ids", "0,1"]), ("explicit-gpus", ["--gpus", "2"])):
        bad_cfg = {**cfg_2, "args": [*cfg_2["args"], *extra_arg]}
        bad_path = tmp_path / f"{name}-{bad_label}.json"
        bad_path.write_text(json.dumps(bad_cfg, indent=2) + "\n", encoding="utf-8")
        ns = ap.parse_args(["serve", "--config", str(bad_path), "--gpu", "1"])
        with pytest.raises(strata_cli.ProfileError) as exc_info:
            strata_cli._launch_plan(str(bad_path), ns)
        assert exc_info.value.exit_code == 2


def test_prepare_enforces_inkling_4_gpu_cap(tmp_path):
    mod = _load_prepare()
    _make_inkling_tree(tmp_path)
    with mock.patch.object(mod, "ROOT", tmp_path):
        cfg_4 = mod.prepare("inkling", gpus=4)
        assert cfg_4["gpu"] == [0, 1, 2, 3]
        cfg_auto = mod.prepare("inkling", gpus="auto", detected_gpus=[0, 1, 2, 3, 4, 5])
        assert cfg_auto["gpu"] == [0, 1, 2, 3]
        with pytest.raises(ValueError, match="1..4"):
            mod.prepare("inkling", gpus=5)
        with pytest.raises(ValueError, match="1..4"):
            mod.prepare("inkling", gpu="0,1,2,3,4")
        cfg_1 = mod.prepare("inkling")
    summary = "\n".join(mod._format_summary("inkling", cfg_1, detected=[0, 1, 2, 3, 4, 5], explicit_gpu=False))
    assert "--gpus 4" in summary
    assert "--gpu 0,1,2,3" in summary
    assert "--gpus 6" not in summary


@pytest.mark.parametrize("profile", ["frost3", "frost3.5", "frost4"])
def test_prepare_frost_native_pair(tmp_path, profile):
    mod = _load_prepare()
    root = _make_qwen4_tree(tmp_path)
    first = root / f"Qwen4-35B-A3B-{profile.upper()}-00001-of-00002.gguf"
    next(root.glob("*-00001-of-00002.gguf")).rename(first)
    (root / "mmproj-F16.gguf").touch()
    (tmp_path / ("tundra-vision.exe" if os.name == "nt" else "tundra-vision")).touch()
    with mock.patch.object(mod, "ROOT", tmp_path), mock.patch.object(mod.subprocess, "run") as run:
        cfg = mod.prepare("qwen4")
        assert run.call_count == 1
        cmd = run.call_args.args[0]
        assert cmd[1].name == "iq_pack.py" and cmd[-2:] == ["--frost", profile]
        args = cfg["args"]
        assert args[args.index("--native") + 1] == str(first)
        assert args[args.index("--pack") + 1] == str(root / f"pack-{profile}")
        peer = Path(args[args.index("--ple-gguf") + 1])
        assert peer.name == first.name.replace("00001", "00002")
        assert peer.samefile(next((root / "ngram").glob("*.gguf")))
        assert cfg["vision"]["gpu"] is False and "--vision" in args
        assert cfg["drafting"] == "dflash2" and cfg["draft_model"].endswith("dflash2-q4_0-sel4.pack")
        assert mod.prepare("qwen4", drafting="off")["drafting"] == "off"


def test_qwen4_linked_expert_profile(tmp_path, monkeypatch):
    from strata_control import qwen4_family as q4

    mod = _load_prepare()
    shared = tmp_path / "original.bin"
    link = tmp_path / q4.GGUF_PROFILE_FILE
    try:
        link.symlink_to(shared)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    stock = q4._layer_major_profile_bytes()
    shared.write_bytes(stock)
    monkeypatch.delenv("TUNDRA_QWEN4_STRP_PROFILE", raising=False)
    monkeypatch.delenv(q4.STRP_PROFILE_ENV, raising=False)
    assert Path(mod._ensure_qwen4_profile(tmp_path)) == q4.CALIBRATED_PROFILE_FILE
    assert link.is_symlink() and shared.read_bytes() == stock
    monkeypatch.setenv(q4.STRP_PROFILE_ENV, "0")
    assert Path(mod._ensure_qwen4_profile(tmp_path)) == shared.resolve()
    monkeypatch.delenv(q4.STRP_PROFILE_ENV)
    with mock.patch.object(q4, "load_calibrated_profile", return_value=None):
        assert Path(mod._ensure_qwen4_profile(tmp_path)) == shared.resolve()
    shared.write_bytes(b"custom")
    assert Path(mod._ensure_qwen4_profile(tmp_path)) == shared.resolve()


def test_frost_selection_and_conflicting_peer(tmp_path):
    mod = _load_prepare()
    root = _make_qwen4_tree(tmp_path)
    for name in mod.FROST_PROFILES:
        (root / f"Qwen4-{name}-00001-of-00002.gguf").touch()
    with pytest.raises(ValueError, match="Expected one"):
        mod._qwen4_files(root, None)
    next(root.glob("*GSQ*")).rename(root / "old.gguf")
    assert mod._qwen4_files(root, None)[2] == "frost3.5"
    peer = root / "Qwen4-frost4-00002-of-00002.gguf"
    peer.write_bytes(b"other model")
    with pytest.raises(ValueError, match="conflicts"):
        mod._qwen4_files(root, "frost4")
    assert peer.read_bytes() == b"other model"


def test_frost_quick_start_fetches_only_missing_files(tmp_path):
    mod = _load_prepare()
    hf = mock.Mock()
    (tmp_path / "mmproj-F16.gguf").touch()
    with mock.patch.dict(sys.modules, {"huggingface_hub": hf}):
        mod._fetch_frost(tmp_path, "frost3.5")
        args = hf.snapshot_download.call_args.kwargs
        assert args["local_dir"] == tmp_path
        assert len(args["allow_patterns"]) == 5
        assert "mmproj-F16.gguf" not in args["allow_patterns"]
        assert "Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf" in args["allow_patterns"]
        for name in args["allow_patterns"]:
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()
        mod._fetch_frost(tmp_path, "frost3.5")
        hf.snapshot_download.assert_called_once()


def test_frost_quick_start_uses_release_launcher(tmp_path):
    import runpy

    root = _make_qwen4_tree(tmp_path)
    next(root.glob("*-00001-of-00002.gguf")).rename(root / "Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf")
    (root / "mmproj-F16.gguf").touch()
    (root / "qwen4-35b-a3b-cvec-nht.gguf").touch()
    (root / "expert-profile-40x256.bin").touch()
    (tmp_path / ("tundra-vision.exe" if os.name == "nt" else "tundra-vision")).touch()
    launcher = tmp_path / "bin" / ("tundra.cmd" if os.name == "nt" else "tundra")
    launcher.parent.mkdir()
    launcher.touch()
    script = tmp_path / "configs/prepare.py"
    script.parent.mkdir()
    script.write_bytes((REPO / "configs/prepare.py").read_bytes())
    argv = [str(script), "qwen4", "--quick-start", "--cvec", "--gpu", "1"]
    with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "path", sys.path.copy()), \
            mock.patch("subprocess.run"), mock.patch("subprocess.call", return_value=0) as serve, \
            mock.patch("os.chdir") as chdir, mock.patch("os.execv", side_effect=SystemExit(0)) as launch, \
            mock.patch("strata_control.qwen4_family.ensure_gguf_profile"), pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 0
    assert json.loads((tmp_path / "qwen4.json").read_text())["gpu"] == [1]
    cmd = [str(launcher), "serve", "--config", "qwen4.json", "--cvec",
           "models/qwen4/qwen4-35b-a3b-cvec-nht.gguf:1.0", "--cvec-layers", "1:39"]
    if os.name == "nt":
        serve.assert_called_once_with(cmd, cwd=tmp_path)
    else:
        chdir.assert_called_once_with(tmp_path)
        launch.assert_called_once_with(str(launcher), cmd)
        serve.assert_not_called()
