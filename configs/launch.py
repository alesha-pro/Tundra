"""Run the Hy4.1 direct GGUF engine from a release or a source build."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("TUNDRA") or os.getenv("STRATA") or HERE.parent).resolve()


def setting(name):
    return os.getenv("TUNDRA_" + name, os.getenv("STRATA_" + name))


def flags_of(tree):
    """terminal/modular_flags.py of a tree, read from its own file, when it knows the KV formats. None for a tree
    that has no such file and for a release from before --kv-type."""
    path = Path(tree) / "terminal" / "modular_flags.py"
    if not path.is_file():
        return None
    name = "_tundra_flags_%x" % (hash(str(path)) & 0xFFFFFFFF)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module          # its dataclasses look the module up while it is read
    try:
        spec.loader.exec_module(module)
    except Exception:                   # noqa: BLE001 - a file that cannot be read is a tree without the formats
        return None
    finally:
        sys.modules.pop(name, None)
    return module if hasattr(module, "kv_type") and hasattr(module, "kv_expected") else None


def kv_type(text):
    """--kv-type: the canonical word of a KV format. A wrong one is refused with the list. The words are read from
    this script's own tree, then from the release that runs: an older release has no list of them."""
    if text == "auto":                  # nothing is read for it
        return text
    shared = flags_of(HERE.parent) or flags_of(ROOT)
    if shared is None:
        raise argparse.ArgumentTypeError("no terminal/modular_flags.py that lists the KV formats was found")
    word = shared.kv_type(text)
    if word is None:
        raise argparse.ArgumentTypeError(f"one of {shared.kv_expected()} is expected, got '{text}'")
    return word


def kv_refusal(word, start):
    """Why the release that runs cannot take a KV format that was named, or None. Its server reads the format with
    its own terminal/modular_flags.py: one from before --kv-type would drop it in silence. Without that file there
    is no server to start; a config that is only printed is then left to the server that reads it."""
    if word in (None, "auto") or flags_of(ROOT) is not None:
        return None
    if not start and not (ROOT / "terminal" / "modular_flags.py").is_file():
        return None
    return (f"--kv-type {word}: the release at {ROOT} does not take it (its terminal/modular_flags.py is from "
            "before the KV formats). Update the release, or leave --kv-type out")


def server_env(word, environ=None):
    """The environment of the server this script starts. A --kv-type that was typed, auto too, is handed on as
    `tundra serve` hands it on (terminal/modular_flags.py): it then wins over the config's "kv_type" and over a
    TUNDRA_KV_TYPE or STRATA_KV_TYPE of the person's. Not typed: the environment as it is."""
    env = dict(os.environ if environ is None else environ)
    if word is not None:
        for prefix in ("TUNDRA_", "STRATA_"):
            env[prefix + "KV_TYPE"], env[prefix + "KV_TYPE_FLAG"] = word, "1"
    return env


def require_file(raw, label):
    path = Path(raw).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return path


def engine():
    if os.getenv("ENGINE"):
        return require_file(os.environ["ENGINE"], "ENGINE")
    roots = (ROOT, ROOT / "engine/build/ampere-first", ROOT / "engine/build/ampere-86",
             ROOT / "engine/build/ampere-80", ROOT / "engine/build/ampere-pair", ROOT / "build")
    for name in ("tundra", "strata"):
        for directory in roots:
            exe = directory / (name + ".exe" if os.name == "nt" else name)
            if exe.is_file() and os.access(exe, os.X_OK):
                return exe.resolve()
    raise FileNotFoundError("Set ENGINE to the native tundra or strata executable")


def one(directory, pattern):
    paths = [p for p in directory.glob(pattern) if p.is_file() and p.suffix in (".gguf", ".gguf_file", ".bf16")]
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern} under {directory}, found {len(paths)}")
    return str(paths[0])


def first_file(directories, names):
    for directory in directories:
        for name in names:
            path = directory / name
            if path.is_file():
                return path
    return None


def _is_companion_gguf(name):
    low = name.lower()
    return (low.startswith(("mmproj-", "dfly-")) or "dfly" in low or
            "engram" in low or "refusal-direction" in low)


def resolve_gsq_rco(root, model_name):
    """Locate a standalone ISTA-DASLab Hy4.1-flash-GSQ-RCO-*.gguf file and its folder."""
    raw = Path(model_name)
    if raw.suffix == ".gguf":
        low = raw.name.lower()
        if "00001-of-00002" in low or "00002-of-00002" in low:
            return None
        if _is_companion_gguf(raw.name):
            raise ValueError(f"{raw.name} is a companion file, not a Hy4.1 model")
        if "gsq-rco" not in low:
            return None
        candidates = (raw,) if raw.is_absolute() else (root / raw, root / "ISTA-DASLab" / raw, raw)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"Expected {raw} under {root} or {root / 'ISTA-DASLab'}")
    stem = model_name
    if stem.startswith("GSQ-RCO-"):
        stem = "Hy4.1-flash-" + stem
    elif stem in ("IQ2_XXS", "IQ2_S", "Q2_K_XL", "Q3_K_S"):
        stem = "Hy4.1-flash-GSQ-RCO-" + stem
    if "GSQ-RCO" not in stem:
        return None
    filename = stem if stem.endswith(".gguf") else stem + ".gguf"
    for directory in (root, root / "ISTA-DASLab", root / model_name):
        candidate = directory / filename
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Expected {filename} under {root} or {root / 'ISTA-DASLab'}")


def resolve_engram_shard(cli_value, auto_fn):
    """Unified precedence: CLI --engram-shard > TUNDRA_/STRATA_HY41_ENGRAM_SHARD > auto-discovery."""
    if cli_value:
        return require_file(cli_value, "--engram-shard")
    env_value = setting("HY41_ENGRAM_SHARD")
    if env_value:
        return require_file(env_value, "TUNDRA_HY41_ENGRAM_SHARD")
    return auto_fn()


def configure(a):
    root = a.weights.expanduser().resolve(strict=True)
    n = a.cards
    env = json.loads((HERE / f"{n}gpu.json").read_text())["env"]
    devices = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(n)))
    ids = [v.strip() for v in devices.split(",")]
    if len(set(ids)) != n or len(ids) != n or "" in ids or "-1" in ids:
        raise ValueError(f"Select {n} distinct CUDA devices")
    env.update(CUDA_VISIBLE_DEVICES=devices, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    gsq_model = resolve_gsq_rco(root, a.model)
    maya = gsq_model is None and a.model.startswith("Maya-")
    if gsq_model is not None:
        if setting("HY41_ENGRAM_SCALES"):
            raise ValueError("GSQ-RCO uses BF16 Engram and does not use external Engram scales")
        search_dirs = [gsq_model.parent, root, root / "Engram", gsq_model.parent / "Engram"]
        def _auto_gsq_engram():
            found = first_file(search_dirs, ("Hy4.1-flash-Engram-BF16.gguf", "Hy4.1-Flash-Engram-BF16.gguf"))
            if found is None:
                raise FileNotFoundError(f"Expected Hy4.1-flash-Engram-BF16.gguf under {gsq_model.parent} or {root}")
            return found
        engram = resolve_engram_shard(a.engram_shard, _auto_gsq_engram)
        env["TUNDRA_HY41_ENGRAM_SHARD"] = str(engram)
        args = ["--native", str(gsq_model), "--engram-shard", str(engram), "--hy41-direct",
                "--context", str(a.context), "--engram-mode", a.engram_mode]
        name = gsq_model.name
        if "Q3_K" in name:
            overrides = {1: {"PREFILL_SUPERCHUNK": "14336"}, 2: {"EP_SLOTS": "56,112"},
                         4: {"PREFILL_CHUNK": "512", "PREFILL_SUPERCHUNK": "4096"}}
        elif "Q2_K_XL" in name:
            overrides = {1: {}, 2: {"EP_SLOTS": "72,152"}, 4: {}}
        elif "IQ2_S" in name:
            overrides = {1: {}, 2: {"EP_SLOTS": "96,204"}, 4: {}}
        else:
            overrides = {1: {}, 2: {"EP_SLOTS": "116,260"}, 4: {}}
        for key, value in overrides[n].items():
            env["TUNDRA_HY4_FLASH_" + key] = value
        companion_dirs = [gsq_model.parent, root]
    else:
        direct_split = Path(a.model).expanduser().resolve() if a.model.endswith(".gguf") and Path(a.model).expanduser().is_file() else None
        model = direct_split.parent if direct_split is not None else (root if maya else root / "AngelSlim") / a.model
        table = root / "Engram" if maya else model
        engram = resolve_engram_shard(a.engram_shard, lambda: Path(one(table, "*00002-of-00002.gguf*")))
        env["TUNDRA_HY41_ENGRAM_SHARD"] = str(engram)
        args = ["--native", str(direct_split) if direct_split is not None else one(model, "*00001-of-00002.gguf*"),
                "--hy41-direct", "--context", str(a.context), "--engram-mode", a.engram_mode]
        if a.engram_shard or setting("HY41_ENGRAM_SHARD"):
            args.extend(["--engram-shard", str(engram)])
        if maya:
            args.extend(["--hy41-scales", one(table, "*.bf16")])
        else:
            if setting("HY41_ENGRAM_SCALES"):
                raise ValueError("AngelSlim does not use external Engram scales")
            overrides = {1: {"PREFILL_SUPERCHUNK": "14336"}, 2: {"EP_SLOTS": "56,112"},
                         4: {"PREFILL_CHUNK": "512", "PREFILL_SUPERCHUNK": "4096"}}
            for key, value in overrides[n].items():
                env["TUNDRA_HY4_FLASH_" + key] = value
        companion_dirs = [root]
    if n == 1:
        expert_gib = a.expert_vram if a.expert_vram is not None else os.getenv("EXPERT_GIB", "12.5")
        args.extend(["--expert-vram", str(expert_gib)])
        try:
            expert_gib_f = float(expert_gib)
        except ValueError as exc:
            raise ValueError(f"--expert-vram must be numeric: {expert_gib}") from exc
        if expert_gib_f < 4.0:
            env.update(
                TUNDRA_HY4_FLASH_PREFILL_CHUNK="512",
                TUNDRA_HY4_FLASH_PREFILL_SUPERCHUNK="512",
                TUNDRA_HY4_FLASH_PREFILL_EXPERT_MAJOR="0",
                TUNDRA_HY4_FLASH_PREFILL_OFFLOAD_MMQ="32",
            )
    profile = root / "answer_counts.txt"
    if profile.is_file():
        env["TUNDRA_HY4_FLASH_" + ("SMART" if n == 1 else "EP") + "_PROFILE"] = str(profile)
    predictor = root / ("expertnet.bin" if n == 1 else "expertnet_variant_a.bin")
    if n < 4 and predictor.is_file() and setting("HY4_EXPERTNET_PATH") is None:
        env["TUNDRA_HY4_EXPERTNET_PATH"] = str(predictor)
    draft = first_file(companion_dirs, ("Hy4.1-flash-DFly2.1-Q8_0.gguf",
                                        "dfly-Hy4.1-flash-Q8_0.gguf",
                                        "dfly-Hy4.1-flash-BF16.gguf"))
    if draft is not None:
        args.extend(["--draft", "dfly", "--draft-model", str(draft), "--draft-max", "7"])
    proj = first_file(companion_dirs, ("mmproj-Hy4.1-flash-bf16.gguf",
                                       "mmproj-Hy4.1-flash-Q8_0.gguf",
                                       "mmproj-Hy4.1-flash-BF16.gguf"))
    if a.vision is True or (a.vision is None and proj is not None):
        if proj is None:
            raise FileNotFoundError(root / "mmproj-Hy4.1-flash-bf16.gguf")
        args.extend(["--vision-shard", str(proj), "--vision-mode", a.vision_mode])
    vector = a.cvec or setting("HY4_CVEC")
    if vector:
        args.extend(["--cvec", str(require_file(vector, "--cvec"))])
    for key, value in (("--cvec-scale", a.cvec_scale), ("--cvec-layers", a.cvec_layers)):
        if value is not None:
            if not vector:
                raise ValueError(f"{key} requires --cvec")
            args.extend([key, str(value)])
    # A format other than auto: the start replaces TUNDRA_HY4_FLASH_KV above with it (terminal/serve/modular_env.py).
    named = {"kv_type": a.kv_type} if a.kv_type not in (None, "auto") else {}
    return dict(arch="hy4-flash", backend="cuda", model_name="hy4-flash", port=8080, parallel=1,
                exe=str(engine()), cwd=str(root), tokenizer=str(root / "tokenizer"), args=args, env=env, **named)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("cards", type=int, choices=(1, 2, 4))
    p.add_argument("--weights", type=Path, default=setting("HY41_WEIGHTS") or HERE.parent)
    p.add_argument("--model", default="Maya-S")
    p.add_argument("--context", type=int, default=262400)
    p.add_argument("--engram-mode", default="nvme")
    p.add_argument("--engram-shard")
    p.add_argument("--expert-vram")
    p.add_argument("--vision", action=argparse.BooleanOptionalAction)
    p.add_argument("--vision-mode", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--cvec")
    p.add_argument("--cvec-scale", type=float)
    p.add_argument("--cvec-layers")
    p.add_argument("--kv-type", "--kv", type=kv_type, default=None, metavar="FORMAT",
                   help="how the KV cache is stored: auto (the default), fp16, bf16, fp8, q8 or q4. Typed, it wins "
                        "over TUNDRA_KV_TYPE; auto keeps the launcher's own choice")
    p.add_argument("--print-config", action="store_true")
    a, server = p.parse_known_args()
    refusal = kv_refusal(a.kv_type, not a.print_config)
    if refusal:
        p.error(refusal)
    try:
        cfg = configure(a)
    except (ValueError, OSError) as error:
        p.error(str(error))
    if a.print_config:
        print(json.dumps(cfg))
        return
    with tempfile.TemporaryDirectory() as work:
        config = Path(work).resolve() / "engine.json"
        config.write_text(json.dumps(cfg))
        sys.exit(subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata",
                                  "--config", str(config), *server], cwd=ROOT / "terminal", env=server_env(a.kv_type)))


if __name__ == "__main__":
    main()
