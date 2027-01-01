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
PLE_RAM_HEADROOM_GB = 16.0        # the RAM left besides the model and n-gram table for --ple-io ram (setup_config.py's SSD rule)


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
        # A shared model directory can link to the original layer-major file.
        # Use the same ranking as a fresh CUDA install without replacing a link
        # or writing to its target. Keep learned profiles and the opt-out.
        target = profile.resolve(strict=True)
        if (qwen4_family.strp_profile_on(env) and qwen4_family.is_uncalibrated_profile_file(target)
                and qwen4_family.load_calibrated_profile() is not None):
            return str(qwen4_family.CALIBRATED_PROFILE_FILE)
        return str(target)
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


FROST_PROFILES = ("frost3.5", "frost3", "frost4")


def _fetch_frost(root, frost):
    """Fetch only the selected head and the five files shared by the release profiles."""
    files = [f"Qwen4-35B-A3B-{frost.upper()}-00001-of-00002.gguf",
             "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", "dflash2-q4_0-sel4.pack",
             "mmproj-F16.gguf", "expert-profile-40x256.bin", "qwen4-35b-a3b-cvec-nht.gguf"]
    missing = [name for name in files if not (root / name).is_file()]
    if missing:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ValueError("Install the downloader with python -m pip install huggingface_hub") from None
        snapshot_download("alesha-pro/Qwen4-35B-A3B-FROST-Uncensored-GGUF",
                          local_dir=root, allow_patterns=missing)


def _qwen4_files(root, frost):
    """Select a native pair without duplicating the shared n-gram table."""
    suffix = "-00001-of-00002.gguf"
    heads = sorted(root.rglob("*" + suffix))
    profiles = {p: p.name[:-len(suffix)].rsplit("-", 1)[-1].lower() for p in heads}
    if frost is None and heads and all(key in FROST_PROFILES for key in profiles.values()):
        frost = next(key for key in FROST_PROFILES if key in profiles.values())
        if len(heads) > 1:
            print(f"Using {frost.upper()}. Select another profile with --frost.")
    if frost is None:
        return one(root, "**/*" + suffix), one(root, "ngram/*.gguf"), None
    matches = [p for p in heads if profiles[p] == frost]
    if frost not in FROST_PROFILES or len(matches) != 1:
        raise ValueError(f"Expected one {frost} first shard under {root}, found {len(matches)}")
    head = matches[0]
    peer = head.with_name(head.name[:-len(suffix)] + "-00002-of-00002.gguf")
    if any(root.glob("ngram/*.gguf")):
        ple = Path(one(root, "ngram/*.gguf"))
        if peer.is_symlink() or peer.exists():
            if not peer.is_file() or not peer.samefile(ple):
                raise ValueError(f"{peer} conflicts with {ple}")
        else:
            # The native loader resolves split files by name next to shard one.
            try:
                peer.symlink_to(os.path.relpath(ple, peer.parent))
            except OSError:
                os.link(ple, peer)  # Windows without symlink privileges
    elif not peer.is_file():
        raise ValueError(f"Missing {peer.name} or shared ngram/*.gguf under {root}")
    return str(head), str(peer), frost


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


def _validate_host(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError("host: expected a nonempty address without whitespace (for example 127.0.0.1 or 0.0.0.0)")
    return value


def _validate_port(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise ValueError(f"port: expected an integer in 1..65535, got {value!r}")
    return value


def _parse_gpu_list(value):
    if value is None:
        return None
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    ids = []
    for raw in items:
        part = str(raw).strip()
        if not part:
            continue
        if not part.isdigit():
            raise ValueError(f"gpu: expected comma-separated non-negative GPU indices (for example 0,1), got {value!r}")
        gid = int(part)
        if gid in ids:
            raise ValueError(f"gpu: duplicate GPU index {gid} in {value!r}")
        ids.append(gid)
    if not ids:
        raise ValueError("gpu: expected at least one GPU index (for example 0,1)")
    return ids


def _parse_gpu_count(value, label):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    try:
        if isinstance(value, bool):
            raise ValueError
        count = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: expected an integer in 1..8" + (" or 'auto'" if label == "gpus" else "")) from None
    if not 1 <= count <= 8:
        raise ValueError(f"{label}: expected an integer in 1..8, got {count}")
    return count


def detect_gpu_indices():
    """Return NVIDIA GPU indices detected on this host, or [] if unavailable."""
    try:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import hardware_probe
        hw = hardware_probe.probe()
        return [int(card["index"]) for card in hw.get("gpus") or [] if isinstance(card.get("index"), int)]
    except Exception:
        return []


def _allowed_gpu_counts(exe_name):
    if exe_name == "tundra-glimmer":
        return (1, 2)
    if exe_name in ("tundra-glimmer-sm86", "tundra-inkling"):
        return (1, 2, 3, 4)
    if exe_name == "tundra-hy4":
        return (1, 2, 4)
    return tuple(range(1, 9))


def _format_allowed_counts(allowed):
    if len(allowed) == 2:
        return f"{allowed[0]} or {allowed[1]}"
    if allowed == tuple(range(allowed[0], allowed[-1] + 1)):
        return f"{allowed[0]}..{allowed[-1]}"
    return ", ".join(str(x) for x in allowed[:-1]) + f" or {allowed[-1]}"


def _resolve_gpu_selection(*, exe_name, gpus=None, tp=None, gpu=None, detected_gpus=None):
    allowed = _allowed_gpu_counts(exe_name)
    gpu_ids = _parse_gpu_list(gpu)
    gpu_count = _parse_gpu_count(gpus, "gpus")
    tp_count = _parse_gpu_count(tp, "tp")
    if isinstance(tp_count, str):
        raise ValueError("tp: expected an integer in 1..8")
    if gpu_count == "auto" and (tp_count is not None or gpu_ids is not None):
        raise ValueError("--gpus auto cannot be combined with --tp or --gpu")
    if isinstance(gpu_count, int) and tp_count is not None and gpu_count != tp_count:
        raise ValueError(f"--tp ({tp_count}) disagrees with --gpus ({gpu_count})")
    explicit_count = tp_count if tp_count is not None else (gpu_count if isinstance(gpu_count, int) else None)
    if gpu_ids is not None:
        if explicit_count is not None and len(gpu_ids) != explicit_count:
            raise ValueError(f"--gpu ({','.join(str(i) for i in gpu_ids)}) count disagrees with --gpus/--tp ({explicit_count})")
        selected = gpu_ids
    elif gpu_count == "auto":
        found = list(detect_gpu_indices() if detected_gpus is None else detected_gpus)
        valid = [c for c in allowed if c <= len(found)]
        best = max(valid) if valid else 0
        selected = found[:best] if best > 1 else None
    elif explicit_count is not None:
        selected = list(range(explicit_count)) if explicit_count > 1 else None
    else:
        selected = None
    if selected is not None and len(selected) not in allowed:
        raise ValueError(
            f"{exe_name} supports GPU counts {_format_allowed_counts(allowed)}, got {len(selected)}"
        )
    return selected


def _host_ram_gb() -> float:
    if str(TERMINAL) not in sys.path:
        sys.path.insert(0, str(TERMINAL))
    from strata_control import split_engine
    return float(split_engine.ram_gib()[0])


def ple_io_for(ram_gb, model_bytes, table_bytes, *, lite=True) -> str:
    """`--ple-io`: keep the n-gram table in RAM only when host RAM holds the model, the table and 16 GB besides;
    otherwise read its rows from the SSD (`direct`, #36).  The same headroom as setup_config.py's SSD rule."""
    if not lite:
        return "direct"
    try:
        need = (float(model_bytes) + float(table_bytes)) / 1e9 + PLE_RAM_HEADROOM_GB
    except (TypeError, ValueError):
        return "direct"
    return "ram" if float(ram_gb or 0.0) >= need else "direct"


def _ple_io_for_files(model, ple, *, lite=True) -> str:
    if not lite:
        return "direct"
    try:
        model_bytes = Path(model).stat().st_size
        table_bytes = Path(ple).stat().st_size
        ram_gb = _host_ram_gb()
    except (OSError, ValueError, ImportError):
        return "direct"
    return ple_io_for(ram_gb, model_bytes, table_bytes, lite=True)


def prepare(name, build=None, kv="auto", drafting="auto", *, adaptive_draft=False, corpus_draft=False,
            host="127.0.0.1", port=8080, gpus=None, tp=None, gpu=None, detected_gpus=None, frost=None):
    """The run config of one model. `kv` other than auto is written as "kv_type": the start puts it into the
    engine's arguments in place of the --kv below (terminal/serve/modular_env.py), or refuses it. Any spelling and
    any case is read (INT8 is q8, AUTO and None are auto); a word that is no format is a ValueError.
    `drafting`: "auto" (default, discovers dflash*.pack / dflash*.gguf / MTP/dflash*.gguf for qwen4/ud) or "off" (opt-out)."""
    try:
        kv = kv_type("auto" if kv is None else kv if isinstance(kv, str) else repr(kv))
    except argparse.ArgumentTypeError as exc:
        raise ValueError(f"kv: {exc}") from None
    drafting = "auto" if drafting is None else str(drafting).strip().lower()
    if drafting not in ("auto", "off"):
        raise ValueError(f"drafting: expected 'auto' or 'off', got '{drafting}'")
    host = _validate_host(host)
    port = _validate_port(port)
    build = build.resolve(strict=True) if build else build_root()

    def binary(name):
        return str(program(build, name).resolve(strict=True))

    root = ROOT / "models" / name
    tok = root / "tokenizer"
    if (adaptive_draft or corpus_draft) and (name not in ("qwen4", "ud", "flash") or drafting == "off"):
        raise ValueError("Adaptive and corpus drafts need DFlash2 on qwen4, ud or flash")
    if frost is not None and name != "qwen4":
        raise ValueError("--frost requires qwen4")
    extra = {}
    if name in ("qwen4", "ud", "flash", "coder"):
        exe = "tundra"
        lite = name in ("qwen4", "ud")
        if name == "qwen4":
            model, ple, frost = _qwen4_files(root, frost)
        else:
            model = one(root, "**/*-00001-of-00002.gguf")
            ple = one(root, "**/*-00002-of-00002.gguf")
        ple_io = _ple_io_for_files(model, ple, lite=lite)
        if lite and not frost:
            trunk = root / "trunk40.gguf"
            subprocess.run([sys.executable, TOOLS / "qwen4_split_gguf.py", "--gguf", model, "--out", trunk], check=True)
            model = str(trunk)
        pack = root / (f"pack-{frost}" if frost else "pack")
        options = ["--frost", frost] if frost else []
        subprocess.run([sys.executable, TOOLS / "iq_pack.py", "--gguf", model, "--out", pack,
                        "--compat-bf16", *options], check=True)
        tok = pack / "tokenizer"
        args = ["--pack", str(pack), "--native", model, "--ple-gguf", ple, "--ple-io", ple_io,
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
    if exe == "tundra-glimmer-sm86" and host != "127.0.0.1":
        raise ValueError("Glimmer SM86 requires loopback --host 127.0.0.1 (non-loopback bind is not supported)")
    gpu_ids = _resolve_gpu_selection(exe_name=exe, gpus=gpus, tp=tp, gpu=gpu, detected_gpus=detected_gpus)
    if gpu_ids is not None:
        if exe == "tundra-glimmer-sm86":
            if len(gpu_ids) > 1:
                args += ["--tp", str(len(gpu_ids))]
                if gpu_ids != list(range(len(gpu_ids))):
                    args += ["--gpu-ids", ",".join(str(i) for i in gpu_ids)]
            elif gpu_ids != [0]:
                args += ["--gpu-ids", str(gpu_ids[0])]
        else:
            extra["gpu"] = list(gpu_ids)
            if len(gpu_ids) > 1:
                if exe == "tundra-glimmer":
                    args += ["--gpus", str(len(gpu_ids))]
                elif exe in ("tundra-hy4", "tundra-dsv41"):
                    args += ["--tp", str(len(gpu_ids))]
    return dict(exe=binary(exe), cwd=str(ROOT), tokenizer=str(tok), backend="cuda", model_name=name,
                host=host, port=port, args=args, **extra)


def _format_summary(name, cfg, *, detected=None, explicit_gpu=False):
    launcher = r"bin\tundra.cmd" if os.name == "nt" else "bin/tundra"
    exe_name = Path(str(cfg.get("exe", ""))).name
    if exe_name.endswith(".exe"):
        exe_name = exe_name[:-4]
    host = cfg.get("host", "127.0.0.1")
    port = cfg.get("port", 8080)
    gpu_val = cfg.get("gpu")
    if isinstance(gpu_val, list):
        gpu_desc = ",".join(str(i) for i in gpu_val)
    elif "--tp" in cfg.get("args", []):
        idx = cfg["args"].index("--tp")
        gpu_desc = f"tp={cfg['args'][idx + 1]}" if idx + 1 < len(cfg["args"]) else "single"
    else:
        gpu_desc = "single"
    lines = [f"Wrote {name}.json (host={host}, port={port}, gpu={gpu_desc})."]
    if not explicit_gpu and detected and len(detected) > 1:
        allowed = _allowed_gpu_counts(exe_name)
        valid = [c for c in allowed if c <= len(detected)]
        best = max(valid) if valid else 1
        ids = ",".join(str(i) for i in detected)
        if best > 1:
            selected_ids = ",".join(str(i) for i in detected[:best])
            if exe_name in ("tundra", "tundra-inkling", "tundra-nemochonk", "tundra-nemochonk-sm86"):
                lines.append(
                    f"Detected {len(detected)} NVIDIA GPUs ({ids}). To use multiple GPUs, re-run with "
                    f"`python configs/prepare.py {name} --gpus {best}` (or `--gpus auto`), "
                    f"or pass `--gpu {selected_ids}` to `{launcher} serve`."
                )
            else:
                lines.append(
                    f"Detected {len(detected)} NVIDIA GPUs ({ids}). To use multiple GPUs, re-run with "
                    f"`python configs/prepare.py {name} --gpus {best}` (or `--gpus auto`)."
                )
    if exe_name == "tundra-glimmer-sm86":
        lines.append("Bound to loopback (127.0.0.1; required by Glimmer SM86).")
    elif host in ("127.0.0.1", "localhost", "::1"):
        lines.append(
            f"Bound to loopback ({host}). For LAN/remote access, re-run with `--host 0.0.0.0` "
            f"or run `{launcher} serve --config {name}.json --host 0.0.0.0`."
        )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("qwen4", "ud", "flash", "coder", "glimmer", "inkling", "nano", "nano-gguf", "hy40", "dsv41"))
    parser.add_argument("--build", type=Path, help="CMake build directory, for example engine/build/ampere-80")
    parser.add_argument("--kv-type", "--kv", type=kv_type, default="auto", metavar="FORMAT",
                        help="how the KV cache is stored: auto (the default), fp16, bf16, fp8, q8 or q4")
    parser.add_argument("--drafting", choices=("auto", "off"), default="auto",
                        help="drafter discovery policy: auto (default) or off (explicit opt-out)")
    parser.add_argument("--quick-start", action="store_true",
                        help="download missing Qwen4 FROST files, prepare and serve (default FROST3.5)")
    parser.add_argument("--cvec", action="store_true", help="enable the supplied Qwen4 vector with --quick-start")
    parser.add_argument("--frost", type=str.lower, choices=FROST_PROFILES,
                        help="choose a Qwen4 FROST quant when several are installed")
    parser.add_argument("--adaptive-draft", action="store_true", help="choose how many DFlash2 drafts to verify")
    parser.add_argument("--corpus-draft", action="store_true", help="use recent replies for drafts in a single-user process")
    parser.add_argument("--host", default="127.0.0.1",
                        help="listen address written to the config (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8080, help="listen port written to the config (default: 8080)")
    parser.add_argument("--gpus", default=None, metavar="N|auto",
                        help="number of GPUs to use (within the runner limit, or 'auto' to pick up to the runner limit from detected NVIDIA GPUs)")
    parser.add_argument("--tp", type=int, default=None, metavar="N",
                        help="multi-GPU degree (layer split on qwen4/ud/flash/coder/inkling/nano/portable glimmer; TP on glimmer-sm86/hy40/dsv41)")
    parser.add_argument("--gpu", default=None, metavar="LIST",
                        help="explicit comma-separated GPU indices (for example 0,1 or 2,3; count must be supported by the runner)")
    args = parser.parse_args()
    name = args.name
    if args.cvec and not args.quick_start:
        parser.error("--cvec requires --quick-start")
    if args.quick_start and name != "qwen4":
        parser.error("--quick-start requires qwen4")
    try:
        if args.quick_start:
            args.frost = args.frost or FROST_PROFILES[0]
            _fetch_frost(ROOT / "models/qwen4", args.frost)
        explicit_gpu = any(v is not None for v in (args.gpus, args.tp, args.gpu))
        detected = detect_gpu_indices() if (not explicit_gpu or str(args.gpus).strip().lower() == "auto") else []
        cfg = prepare(name, args.build, args.kv_type, drafting=args.drafting,
                      adaptive_draft=args.adaptive_draft, corpus_draft=args.corpus_draft,
                      host=args.host, port=args.port, gpus=args.gpus, tp=args.tp, gpu=args.gpu,
                      detected_gpus=detected, frost=args.frost)
        (ROOT / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        for line in _format_summary(name, cfg, detected=detected, explicit_gpu=explicit_gpu):
            print(line)
        if args.quick_start:
            wrapper = ROOT / "bin" / ("tundra.cmd" if os.name == "nt" else "tundra")
            cmd = [str(wrapper)] if wrapper.is_file() else [sys.executable, str(TERMINAL / "strata.py")]
            cmd.extend(["serve", "--config", "qwen4.json"])
            if args.cvec:
                cmd.extend(["--cvec", "models/qwen4/qwen4-35b-a3b-cvec-nht.gguf:1.0", "--cvec-layers", "1:39"])
            if os.name == "nt":
                raise SystemExit(subprocess.call(cmd, cwd=ROOT))
            # Let the server handle signals and finish shutting down its workers.
            sys.stdout.flush()
            os.chdir(ROOT)
            os.execv(cmd[0], cmd)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
