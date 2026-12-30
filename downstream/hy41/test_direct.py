"""Host-only checks for direct Hy4.1 startup and projection inputs."""
import json
from pathlib import Path
import os
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("cards", (1, 2, 4))
def test_launch(tmp_path, cards):
    weights = tmp_path / "weights"
    for name in ("Maya-S/test-00001-of-00002.gguf", "Engram/test-00002-of-00002.gguf_file",
                 "Engram/scales.bf16", "mmproj-Hy4.1-flash-bf16.gguf", "Hy4.1-flash-DFly2.1-Q8_0.gguf"):
        file = weights / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.touch()
    (tmp_path / "direction.bin").touch()
    env = dict(os.environ, TUNDRA=str(tmp_path), CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(cards)))
    env.pop("ENGINE", None)
    for binary in ("strata", "tundra"):
        exe = tmp_path / (binary + ".exe" if os.name == "nt" else binary)
        exe.touch(mode=0o755)
        launcher, = (ROOT / "configs").glob(f"hy41-{cards}gpu-*.sh")
        command = [sys.executable, ROOT / "configs/launch.py", str(cards)] if os.name == "nt" else ["sh", launcher]
        cfg = json.loads(subprocess.check_output(
            [*command, "--print-config", "--weights", "weights", "--cvec", "direction.bin",
             "--cvec-scale", "0.85", "--cvec-layers", "2:40"], cwd=tmp_path, env=env))
        assert cfg["exe"] == str(exe)
        assert cfg["args"][-6:] == ["--cvec", str(tmp_path / "direction.bin"), "--cvec-scale", "0.85",
                                    "--cvec-layers", "2:40"]
        assert "--vision-shard" in cfg["args"] and cfg["args"][cfg["args"].index("--draft-max")+1] == "7"
        assert cfg["env"]["TUNDRA_HY4_FLASH_DFLY_GRAPH"] == "1"


@pytest.mark.parametrize("cards", (1, 2, 4))
@pytest.mark.parametrize("model", ("IQ2_XXS", "IQ2_S", "Q2_K_XL", "Q3_K_S"))
def test_launch_gsq_rco(tmp_path, cards, model):
    weights = tmp_path / "weights"
    for name in (f"Hy4.1-flash-GSQ-RCO-{model}.gguf", "Hy4.1-flash-Engram-BF16.gguf",
                 "dfly-Hy4.1-flash-Q8_0.gguf", "mmproj-Hy4.1-flash-Q8_0.gguf"):
        file = weights / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.touch()
    env = dict(os.environ, TUNDRA=str(tmp_path), CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(cards)))
    env.pop("ENGINE", None)
    exe = tmp_path / ("tundra.exe" if os.name == "nt" else "tundra")
    exe.touch(mode=0o755)
    cmd = [sys.executable, ROOT / "configs/launch.py", str(cards), "--print-config",
           "--weights", "weights", "--model", model]
    if cards == 1:
        cmd.extend(["--expert-vram", "4.0"])
    cfg = json.loads(subprocess.check_output(cmd, cwd=tmp_path, env=env))
    assert cfg["exe"] == str(exe)
    assert cfg["env"]["TUNDRA_HY41_ENGRAM_SHARD"].endswith("Hy4.1-flash-Engram-BF16.gguf")
    assert "--engram-shard" in cfg["args"]
    assert cfg["args"][cfg["args"].index("--native") + 1].endswith(f"Hy4.1-flash-GSQ-RCO-{model}.gguf")
    assert cfg["args"][cfg["args"].index("--draft-model") + 1].endswith("dfly-Hy4.1-flash-Q8_0.gguf")
    assert cfg["args"][cfg["args"].index("--vision-shard") + 1].endswith("mmproj-Hy4.1-flash-Q8_0.gguf")
    if cards == 1:
        assert cfg["args"][cfg["args"].index("--expert-vram") + 1] == "4.0"


def test_launch_engram_precedence_and_validation(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    model = weights / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"
    sibling = weights / "Hy4.1-flash-Engram-BF16.gguf"
    env_shard = tmp_path / "custom-engram.gguf"
    cli_shard = tmp_path / "cli-engram.gguf"
    mmproj = weights / "mmproj-Hy4.1-flash-Q8_0.gguf"
    for p in (model, sibling, env_shard, cli_shard, mmproj):
        p.touch()
    exe = tmp_path / ("tundra.exe" if os.name == "nt" else "tundra")
    exe.touch(mode=0o755)
    base_env = {k: v for k, v in os.environ.items()
                if k not in ("ENGINE", "TUNDRA_HY41_ENGRAM_SHARD", "STRATA_HY41_ENGRAM_SHARD")}
    base_env.update(TUNDRA=str(tmp_path), CUDA_VISIBLE_DEVICES="0")

    def run_launch(extra_args, extra_env=None):
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, str(ROOT / "configs/launch.py"), "1", "--print-config",
             "--weights", str(weights), *extra_args],
            cwd=tmp_path, env=env, capture_output=True, text=True,
        )

    # 1. CLI beats env and sibling.
    r = run_launch(["--model", "IQ2_XXS", "--engram-shard", str(cli_shard)],
                   {"TUNDRA_HY41_ENGRAM_SHARD": str(env_shard)})
    assert r.returncode == 0, r.stderr
    cfg = json.loads(r.stdout)
    assert cfg["env"]["TUNDRA_HY41_ENGRAM_SHARD"] == str(cli_shard.resolve())

    # 2. Missing env path fails even when sibling exists.
    r = run_launch(["--model", "IQ2_XXS"], {"TUNDRA_HY41_ENGRAM_SHARD": str(tmp_path / "missing.gguf")})
    assert r.returncode == 2

    # 3. Valid env path succeeds even without a sibling file.
    noeng = tmp_path / "noeng"
    noeng.mkdir()
    (noeng / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf").touch()
    r = subprocess.run(
        [sys.executable, str(ROOT / "configs/launch.py"), "1", "--print-config",
         "--weights", str(noeng), "--model", "IQ2_XXS"],
        cwd=tmp_path, env=dict(base_env, TUNDRA_HY41_ENGRAM_SHARD=str(env_shard)),
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["env"]["TUNDRA_HY41_ENGRAM_SHARD"] == str(env_shard.resolve())

    # 4. Directories are rejected for --engram-shard and TUNDRA_HY41_ENGRAM_SHARD.
    assert run_launch(["--model", "IQ2_XXS", "--engram-shard", str(weights)]).returncode == 2
    assert run_launch(["--model", "IQ2_XXS"], {"TUNDRA_HY41_ENGRAM_SHARD": str(weights)}).returncode == 2

    # 5. Companion or unrelated GGUF files are rejected as --model.
    assert run_launch(["--model", "mmproj-Hy4.1-flash-Q8_0.gguf"]).returncode == 2
    other = tmp_path / "random-other.gguf"
    other.touch()
    assert run_launch(["--model", str(other)]).returncode == 2

    # 6. Low-VRAM (< 4 GiB) single-card profile caps prefill chunk and staging ring.
    r = run_launch(["--model", "IQ2_XXS", "--expert-vram", "2.0"])
    assert r.returncode == 0, r.stderr
    low_cfg = json.loads(r.stdout)
    assert low_cfg["env"]["TUNDRA_HY4_FLASH_PREFILL_CHUNK"] == "512"
    assert low_cfg["env"]["TUNDRA_HY4_FLASH_PREFILL_SUPERCHUNK"] == "512"
    assert low_cfg["env"]["TUNDRA_HY4_FLASH_PREFILL_EXPERT_MAJOR"] == "0"
    assert low_cfg["env"]["TUNDRA_HY4_FLASH_PREFILL_OFFLOAD_MMQ"] == "32"


def test_ensure_shape_tokenizer_isolates_hy4_direct(tmp_path, monkeypatch):
    terminal_dir = str(ROOT / "terminal")
    if terminal_dir not in sys.path:
        sys.path.insert(0, terminal_dir)
    from serve import server as srv

    extracted = []
    exported = []

    class FakeST:
        @staticmethod
        def extract_dir(model_path, tpath):
            extracted.append(Path(model_path).name)
            Path(tpath).mkdir(parents=True, exist_ok=True)
            (Path(tpath) / "vocab.json").write_text("{}", encoding="utf-8")

        @staticmethod
        def extract_hf(*args, **kwargs):
            return None

    monkeypatch.setitem(sys.modules, "strata_tokenizer", FakeST)

    def fake_run(cmd, **kwargs):
        exported.append(cmd)
        out_dir = Path(cmd[3])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vocab.json").write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(srv.subprocess, "run", fake_run)

    fake_glimmer = tmp_path / "tundra-glimmer"
    fake_glimmer.touch(mode=0o755)
    fake_hy4 = tmp_path / "tundra-hy4"
    fake_hy4.touch(mode=0o755)
    fake_tundra = tmp_path / "tundra"
    fake_tundra.touch(mode=0o755)

    # Positive 1: explicit --hy41-direct extracts via ST.extract_dir.
    hy_gguf = tmp_path / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"
    hy_gguf.touch()
    t1 = tmp_path / "tok_hy_flag"
    assert srv._ensure_shape_tokenizer(
        {"exe": str(fake_tundra), "args": ["--native", str(hy_gguf), "--hy41-direct"]}, t1
    )
    assert extracted == [hy_gguf.name] and exported == []

    # Positive 2: tundra-hy4 with no arch and direct GGUF extracts via ST.extract_dir.
    extracted.clear()
    t2 = tmp_path / "tok_hy_exe"
    assert srv._ensure_shape_tokenizer(
        {"exe": str(fake_hy4), "args": ["--model", str(hy_gguf)]}, t2
    )
    assert extracted == [hy_gguf.name] and exported == []

    # Negative 1: Muse-Glimmer GGUF must use --export-tokenizer, NEVER ST.extract_dir.
    extracted.clear()
    muse_gguf = tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    muse_gguf.touch()
    t3 = tmp_path / "tok_muse"
    assert srv._ensure_shape_tokenizer(
        {"arch": "muse-glimmer", "exe": str(fake_glimmer), "args": ["--model", str(muse_gguf)]}, t3
    )
    assert extracted == [] and len(exported) == 1 and exported[0][1] == "--export-tokenizer"

    # Negative 2: Muse-Glimmer with no arch set also must NOT be intercepted by Hy4 direct.
    exported.clear()
    t4 = tmp_path / "tok_muse_noarch"
    assert srv._ensure_shape_tokenizer(
        {"exe": str(fake_glimmer), "args": ["--model", str(muse_gguf)]}, t4
    )
    assert extracted == [] and len(exported) == 1 and exported[0][1] == "--export-tokenizer"

    # Negative 3: Inkling and Qwen4 GGUFs with empty tokenizer dir must NOT trigger ST.extract_dir.
    for name, arch in (("Inkling-2-Mini-Q4_K.gguf", "inkling"), ("Qwen4-35B-A3B-Q4_K.gguf", "qwen4"),
                       ("Qwen4-35B-A3B-Q4_K.gguf", "")):
        f = tmp_path / name
        f.touch()
        extracted.clear()
        t_other = tmp_path / f"tok_{name}_{arch or 'none'}"
        cfg = {"exe": str(fake_tundra), "args": ["--model", str(f)]}
        if arch:
            cfg["arch"] = arch
        srv._ensure_shape_tokenizer(cfg, t_other)
        assert extracted == [], f"unexpected ST.extract_dir interception for {name} ({arch})"


@pytest.fixture(scope="module")
def loader(tmp_path_factory):
    out = tmp_path_factory.mktemp("direct") / "loader"
    source = r"""
#include "cvec_load.hpp"
int main(int argc, char** argv) {
    try {
        strata::hy41_flash::CvecFile f(argv[1], argv[2], argv[3]);
        for (auto& row : f.rows) printf("%zu ", row.size() / f.width);
        return 0;
    } catch (const std::exception&) { return 1; }
}
"""
    if os.name == "nt":
        cpp = out.with_suffix(".cpp")
        cpp.write_text(source, encoding="utf-8")
        subprocess.run(["cl", "/nologo", "/std:c++17", "/EHsc", "/I", ROOT / "engine/include",
                        "/I", ROOT / "downstream/hy41/include", "/I", ROOT / "downstream/hy41/src/hy4flash_gguf",
                        cpp], cwd=out.parent, check=True)
        return out.with_suffix(".exe")
    subprocess.run(["c++", "-std=c++17", "-I", ROOT / "engine/include", "-I", ROOT / "downstream/hy41/include",
                    "-I", ROOT / "downstream/hy41/src/hy4flash_gguf", "-x", "c++", "-", "-o", out],
                   input=source, text=True, check=True)
    return out


def string(value):
    return struct.pack("<Q", len(value)) + value.encode()


@pytest.mark.parametrize("rank", (1, 3))
def test_cvec(tmp_path, loader, rank):
    legacy = rank == 1
    path = tmp_path / ("direction.bin" if legacy else "direction.gguf")
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1 if legacy else 42, 2 if legacy else 1)
    header += string("general.architecture") + struct.pack("<I", 8) + string("controlvector")
    if legacy:
        header += string("maya.ablate.fit_layer") + struct.pack("<II", 4, 7)
    body = bytearray()
    for layer in ([1] if legacy else range(42)):
        header += string(f"direction.{layer}") + struct.pack("<IQQIQ", 2, 3072, rank, 0, len(body))
        for i in range(rank):
            row = bytearray(3072 * 4)
            struct.pack_into("<f", row, 4 * i, 2.0)
            body.extend(row)
    path.write_bytes(header + bytes(-len(header) % 32) + body)
    assert list(map(int, subprocess.check_output([loader, path, "1", "2:40"]).split())) == [0, 0]+[rank]*39+[0]
    for gain, span in [("nan", "1:41"), ("1", "0:42"), ("1", "3:1"), ("1", "0:1x")]:
        assert subprocess.call([loader, path, gain, span]) == 1
    path.write_bytes(path.read_bytes()[:-4])
    assert subprocess.call([loader, path, "1", "0:41"]) == 1
