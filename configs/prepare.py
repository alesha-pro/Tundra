"""Prepare one downloaded model from a Tundra release or an Ampere source build."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = ROOT / "terminal"
TOOLS = TERMINAL / "tools"
DEFAULT_CONTEXT = "262144"


def _ensure_qwen4_profile(root):
    if str(TERMINAL) not in sys.path:
        sys.path.insert(0, str(TERMINAL))
    from strata_control import brand_names, qwen4_family

    env = brand_names.internal_env(os.environ)
    profile = root / qwen4_family.GGUF_PROFILE_FILE
    if not profile.exists() and not profile.is_symlink():
        others = [p for p in root.glob("expert-profile*.bin") if p.is_file()]
        if len(others) > 1:
            raise ValueError(f"Multiple expert profiles under {root}; name the active one {profile.name}")
        # Keep a lone custom name, but never rewrite a backup of a stock file.
        if others and not (qwen4_family.strp_profile_on(env) and qwen4_family.is_uncalibrated_profile_file(others[0])):
            return str(others[0])
    if profile.is_symlink():
        return str(profile.resolve(strict=True))
    qwen4_family.ensure_gguf_profile(profile, backend="cuda", env=env)
    return str(profile)


def kv_type(text):
    """--kv-type: the canonical word of a KV format (terminal/modular_flags.py). A wrong one is refused with the list."""
    if text == "auto":                  # the default: nothing is read for it
        return text
    if str(TERMINAL) not in sys.path:
        sys.path.insert(0, str(TERMINAL))
    import modular_flags

    word = modular_flags.kv_type(text)
    if word is None:
        raise argparse.ArgumentTypeError(f"one of {modular_flags.kv_expected()} is expected, got '{text}'")
    return word


def build_root():
    if (ROOT / "tundra").is_file() or (ROOT / "tundra.exe").is_file():
        return ROOT
    builds = [p for p in (ROOT / "engine/build").glob("ampere-*")
              if (p / "tundra").is_file() or (p / "tundra.exe").is_file()]
    if len(builds) > 1:
        raise ValueError("Multiple Ampere builds found. Select one with --build engine/build/PRESET")
    return builds[0] if builds else ROOT


def program(build, name):
    folder = {"tundra-glimmer-sm86": "glimmer/sm86", "tundra-nemochonk": "nemochonk",
              "tundra-nemochonk-sm86": "nemochonk", "tundra-inkling": "src/inkling2",
              "tundra-vision": "bin"}.get(name, "")
    file = name + (".exe" if os.name == "nt" else "")
    return build / file if (build / file).is_file() else build / folder / file


def one(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        names = ", ".join(sorted(p.name for p in files))
        detail = f": {names}" if names else ""
        raise ValueError(f"Expected one {pattern} under {folder}, found {len(files)}{detail}")
    return str(files[0])


def _find_dflash(root, required=False):
    for pat in ("dflash*.pack", "dflash*.gguf", "MTP/dflash*.gguf"):
        files = sorted(root.glob(pat))
        if len(files) == 1:
            return str(files[0])
        if len(files) > 1:
            if required:
                raise ValueError(f"Expected one {pat} under {root}, found {len(files)}")
            q4 = [p for p in files if "Q4_K_M" in p.name or "q4_k_m" in p.name.lower()]
            return str(q4[0] if q4 else files[0])
    if required:
        raise ValueError(f"Expected one dflash*.pack or dflash*.gguf under {root}, found 0")
    return None




def tail_tokens(text):
    if str(TERMINAL) not in sys.path:
        sys.path.insert(0, str(TERMINAL))
    import modular_flags

    return modular_flags.kv_tail(text)


def prepare(name, build=None, kv="auto", drafting="auto", kv_tail: int = 0, k_type=None, v_type=None, *, adaptive_draft=False, corpus_draft=False):
    """The run config of one model. `kv` other than auto is written as "kv_type": the start puts it into the
    engine's arguments in place of the --kv below (terminal/serve/modular_env.py), or refuses it. Any spelling and
    any case is read (INT8 is q8, AUTO and None are auto); a word that is no format is a ValueError.
    `drafting`: "auto" (default, discovers dflash*.pack / dflash*.gguf / MTP/dflash*.gguf for qwen4/ud) or "off" (opt-out)."""
    try:
        kv = kv_type("auto" if kv is None else kv if isinstance(kv, str) else repr(kv))
        kt = kv_type(k_type) if k_type is not None else ""
        vt = kv_type(v_type) if v_type is not None else ""
    except argparse.ArgumentTypeError as exc:
        raise ValueError(f"kv: {exc}") from None
    drafting = "auto" if drafting is None else str(drafting).strip().lower()
    if drafting not in ("auto", "off"):
        raise ValueError(f"drafting: expected 'auto' or 'off', got '{drafting}'")
    if kt or vt:
        if str(TERMINAL) not in sys.path:
            sys.path.insert(0, str(TERMINAL))
        import modular_flags
        modular_flags.resolve_kv_pair(kv, kt, vt)
    if type(kv_tail) is not int:
        raise ValueError("kv_tail must be an integer")
    if kv_tail:
        tail_tokens(kv_tail)
        if kv in ("fp16", "bf16") and not (kt or vt):
            raise ValueError("--kv-tail requires a compressed KV format")
    build = build.resolve(strict=True) if build else build_root()

    def binary(name):
        return str(program(build, name).resolve(strict=True))

    root = ROOT / "models" / name
    tok = root / "tokenizer"
    if (adaptive_draft or corpus_draft) and (name not in ("qwen4", "ud", "flash") or drafting == "off"):
        raise ValueError("Adaptive and corpus drafts need DFlash2 on qwen4, ud or flash")
    extra = {}
    if name in ("qwen4", "ud", "flash", "coder"):
        exe = "tundra"
        lite = name in ("qwen4", "ud")
        model = one(root, "**/*-00001-of-00002.gguf")
        ple = one(root, "ngram/*.gguf" if name == "qwen4" else "**/*-00002-of-00002.gguf")
        if lite:
            trunk = root / "trunk40.gguf"
            subprocess.run([sys.executable, TOOLS / "qwen4_split_gguf.py", "--gguf", model, "--out", trunk], check=True)
            model = str(trunk)
        pack = root / "pack"
        subprocess.run([sys.executable, TOOLS / "iq_pack.py", "--gguf", model, "--out", pack, "--compat-bf16"], check=True)
        tok = pack / "tokenizer"
        args = ["--pack", str(pack), "--native", model, "--ple-gguf", ple, "--ple-io", "ram" if lite else "direct",
                "--max-context", DEFAULT_CONTEXT, "--kv", "int8", "--expert-cache", "auto",
                "--cvec-mode", "project", "--cvec-dir", "per-layer"]
        if name == "qwen4":
            if drafting == "off":
                extra["drafting"] = "off"
            else:
                extra.update(drafting="dflash2", draft_model=_find_dflash(root, required=True), draft_tap="block-input")
        elif name == "ud":
            df = None if drafting == "off" else _find_dflash(root, required=False)
            if df:
                extra.update(drafting="dflash2", draft_model=df, draft_tap="block-input")
            else:
                extra["drafting"] = "off"
        else:
            extra["drafting"] = "off"
        if adaptive_draft or corpus_draft:
            if extra.get("drafting") != "dflash2":
                extra.update(drafting="dflash2", draft_model=_find_dflash(root, required=True))
            if adaptive_draft:
                args.append("--adaptive-draft")
                # The launch planner replaces a generated width with its card default.
                extra["user_args"] = ["--spec", "8"]
            if corpus_draft:
                args.append("--corpus-draft")
        if lite:
            extra["arch"] = "qwen4exp_q4_lite"
            args += ["--expert-profile", _ensure_qwen4_profile(root), "--prefill", "auto"]
        if list(root.glob("mmproj*.gguf")):
            args += ["--vision"]
            extra["vision"] = dict(exe=binary("tundra-vision"), model=model, mmproj=one(root, "mmproj*.gguf"), gpu=False)
    elif name == "glimmer":
        extra["arch"] = "muse-glimmer"
        target = one(root, "gsq-rco-gguf/Muse*.gguf")
        draft = one(root, "gsq-rco-gguf/dflash*.gguf")
        if program(build, "tundra-glimmer-sm86").is_file():
            exe = "tundra-glimmer-sm86"
            tok = root / "packed-int4"
            # Omit --capacity so the runner may lower its 256K target to fit.
            args = ["--model-dir", str(root), "--gguf", target, "--draft-gguf", draft,
                    "--kv-type", "auto"]
        else:
            exe = "tundra-glimmer"
            proj = one(root, "gsq-rco-gguf/mmproj*.gguf")
            extra.update(glimmer_mmproj=proj, glimmer_vision_device="cpu")
            args = ["--model", target, "--draft", draft, "--ctx", DEFAULT_CONTEXT, "--mmproj", proj, "--vision-mode", "cpu"]
    elif name == "hy40":
        exe = "tundra-hy4"
        extra["arch"] = "hy4-flash"
        args = ["--native", one(root, "*00001*.gguf"), "--hy41-direct", "--context", DEFAULT_CONTEXT,
                "--expert-vram", "12.5", "--engram-mode", "nvme", "--vision-shard", one(root, "mmproj*.gguf")]
    elif name == "inkling":
        exe = "tundra-inkling"
        extra["arch"] = "inkling2_loop"
        args = ["--native", one(root, "Inkling*.gguf"), "--vision", one(root, "mmproj*.gguf"),
                "--dspark", one(root, "dspark*.gguf"), "--draft", "dspark", "--max-context", DEFAULT_CONTEXT]
    elif name in ("nano", "nano-gguf"):
        extra["arch"] = "nemochonk"
        if name == "nano":
            exe = "tundra-nemochonk-sm86"
            reserve = "1.0" if os.name == "nt" else "0.5"
            args = ["--model", str(root), "--ctx", DEFAULT_CONTEXT, "--placement", "split", "--dense-quant", "q6all",
                    "--split-fast", "--cpu-q8", "--mtp", "1", "--vram-reserve-gb", reserve,
                    "--route-packet", "--split-early-cpu", "--cache-budget", "4"]
        else:
            exe = "tundra-nemochonk"
            args = ["--model", one(root, "UD-Q4_K_XL/*00001*.gguf"), "--ctx", DEFAULT_CONTEXT,
                    "--elastic", "1", "--kv", "q8_0", "--mtp", "1",
                    "--mtp-gguf", one(root, "mtp*.gguf"), "--mmproj", one(root, "mmproj*.gguf")]
    else:
        exe = "tundra-dsv41"
        extra["arch"] = "deepseek41"
        args = ["--model", one(root, "*00001*.gguf"), "--engram", one(root, "*Engram*.gguf"),
                "--mmproj", one(root, "mmproj*.gguf"), "--max-context", DEFAULT_CONTEXT]
    if kv != "auto":
        extra["kv_type"] = kv
    if kt:
        extra["k_type"] = kt
    if vt:
        extra["v_type"] = vt
    if kv_tail:
        extra["kv_tail"] = kv_tail
    return dict(exe=binary(exe), cwd=str(ROOT), tokenizer=str(tok), backend="cuda", model_name=name,
                port=8080, args=args, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("qwen4", "ud", "flash", "coder", "glimmer", "inkling", "nano", "nano-gguf", "hy40", "dsv41"))
    parser.add_argument("--build", type=Path, help="CMake build directory, for example engine/build/ampere-80")
    parser.add_argument("--kv-type", "--kv", type=kv_type, default="auto", metavar="FORMAT",
                        help="how the KV cache is stored: auto (the default), fp16, bf16, fp8, q8 or q4")
    parser.add_argument("--drafting", choices=("auto", "off"), default="auto",
                        help="drafter discovery policy: auto (default) or off (explicit opt-out)")
    parser.add_argument("--adaptive-draft", action="store_true", help="choose how many DFlash2 drafts to verify")
    parser.add_argument("--corpus-draft", action="store_true", help="use recent replies for drafts in a single-user process")
    parser.add_argument("--k-type", "--k", dest="k_type", type=kv_type, default=None, metavar="FORMAT",
                        help="key KV cache format for asymmetric pairs")
    parser.add_argument("--v-type", "--v", dest="v_type", type=kv_type, default=None, metavar="FORMAT",
                        help="value KV cache format for asymmetric pairs")
    parser.add_argument("--kv-tail", type=tail_tokens, default=0, metavar="N")
    args = parser.parse_args()
    name = args.name
    try:
        cfg = prepare(name, args.build, args.kv_type, drafting=args.drafting,
                      kv_tail=args.kv_tail, k_type=args.k_type, v_type=args.v_type,
                      adaptive_draft=args.adaptive_draft, corpus_draft=args.corpus_draft)
        (ROOT / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
