"""The unified modular flags, as `serve` hands them to the engine it starts.

`bin/tundra serve` checks the flags (terminal/modular_flags.py) and writes what was settled to TUNDRA_<NAME> and
STRATA_<NAME>.  This module reads those variables back, checks them against the model family of the run config and
writes them into the run config the server starts from, in the words of that family's engine program.  A setting the
family's engine cannot take stops the start with a ModularFlagError (exit code 2): nothing is dropped in silence.

    family    --tp, --ep  --offload ram | nvme                         --specdec                          --cvec
    hy41      --tp N or   --engram-mode ram | nvme                     --draft dfly | --mtp | none        --cvec FILE --cvec-scale S --cvec-layers A:B
              --ep N                                                                                      (one group for each vector, in order)
    qwen4     -           --ple-io ram | --ple-io direct               "drafting": dflash2 | mtp | off    --control-vector-scaled FILE:S,...
                          --mmap-experts                                                                  --control-vector-layer-range A B
    glimmer   -           -                                            --draft FILE kept | left out       --cvec FILE (SM86)
    nano      -           ram is the engine's own rule                 --mtp 1 | --mtp 0                  --cvec FILE (SM86)
    inkling   -           --ssd-experts left out | added               --draft dspark | --draft off       --control-bank FILE or --cvec FILE
    dsv41     --tp N      --mmap-experts off | on                      "drafting": auto | off             -

    --looped-adapter FILE     qwen4: --loop-adapter FILE
    --max-context N           every family, under its engine's own flag: hy41 --context; nano and ling32 --ctx; the
                              others --max-context.  A profile that spells it another way its engine reads (--ctx on
                              glimmer) keeps that spelling
    --no-vision               every family: no picture reader and no picture flags ("ui_vision_enabled": false)
    --no-prompt-cache         hy41: STRATA_HY4_FLASH_NO_REUSE=1; qwen4: --prompt-cache 0; dsv41: STRATA_DS4_REUSE=0;
                              hy4 (.strata): --session-reuse 0; glimmer, nano and inkling: --no-prompt-cache
    --no-tools                every family: a request's tools are not shown to the model and no MCP server is started
    --no-thinking             every family: a request that names no thinking level runs without thinking ("reasoning_effort": "none")

    --kv-type FORMAT          a program that has the flag gets `--kv-type FORMAT`, the one spelling every engine
                              program takes.  An older program gets the format in its own words:
                              fp16      bf16      fp8       q8            q4            (auto: nothing is changed)
    qwen4                     --kv fp16 --kv bf16 --kv fp8  --kv int8     --kv q4_0     (its --kv, on every program)
    hy41                      STRATA_HY4_FLASH_KV=f16 for fp16 and =q8_0 for q8, in the engine's environment
    glimmer (SM86)            -         -         -         --kv-type int8  --kv-type q4
    glimmer                   --kv fp16 -         -         --kv q8_0     --kv q4_0
    inkling                   --kv fp16 -         --kv fp8  --kv k8v8     -
    nano (SM86)               -         its only format, no flag          -             -
    nano                      -         --kv bf16 -         --kv q8_0     --kv q4_0
    dsv41                     -         -         -         -             -
                              "-": the older program does not store the format, the start stops (exit code 2)
    One source names the format, the first of: the flag, the run config's "kv_type", TUNDRA_KV_TYPE, STRATA_KV_TYPE,
    the same two variables in the run config's "env", auto.  Only that source is checked.  A named format takes
    every other KV format word out of the arguments, the person's own too (--kv, --kv-type, --kv=..., --kv-type=...,
    --kv-dtype on Inkling), so one format reaches the program.  Glimmer SM86 is two programs, glimmer_serve.py and its
    runner: the new words go to it only when both take them.  Both Nano programs store fp16 as bf16: the report says so.
    The words are the contract's: q4_1, a format of its own on Glimmer, is read here as q4.

The command line wins over the run config: a flag replaces what the profile's arguments say.  What is not named stays
as the profile has it.  The variables are taken out of the engine's own environment, so one setting is applied once.
"""
from __future__ import annotations

import os
import re
import struct
import sys
from pathlib import Path

#: The key of a run config that holds what this module settled (never written to a file).
MARK = "_modular"
#: Hy4.1 has 42 blocks: the last layer a control vector can name (downstream/hy41/src/hy4flash_gguf/cvec_load.hpp).
HY41_LAST_LAYER = 41
#: The request keys that offer tools to the model, on the three APIs.
TOOL_KEYS = ("tools", "tool_choice", "functions", "function_call", "parallel_tool_calls", "tundra_mcp")


def flags():
    """terminal/modular_flags.py, or None in a bundle that ships without it (the flags are then not offered at all)."""
    try:
        import modular_flags
    except ImportError:
        root = str(Path(__file__).resolve().parents[1])
        if root in sys.path:
            return None
        sys.path.insert(0, root)
        try:
            import modular_flags
        except ImportError:
            return None
    return modular_flags


def settled(environ=None):
    """What the environment asks for (ModularConfig), or None when nothing is asked.  ModularFlagError names a wrong variable."""
    shared = flags()
    if shared is None:
        return None
    environ = os.environ if environ is None else environ
    if not any(environ.get(prefix + name) for name in shared.ENV_NAMES for prefix in (shared.ENV_PREFIX, shared.LEGACY_ENV_PREFIX)):
        return None
    config, _ = shared.parse([], environ, check_files=False)
    return config if config != shared.ModularConfig() else None


def apply_serve_options(cfg, args):
    """Apply the same choices to a CLI dry run and to the live server."""
    if getattr(args, "replicas", None) is not None:
        cfg["replicas"] = args.replicas
    if getattr(args, "split", None) == "mixed" or cfg.get("split") == "mixed":
        from serve.replicas import configure_mixed
        configure_mixed(cfg)
    gb = getattr(args, "kv_archive_gb", None)
    mode = getattr(args, "vision_mode", None)
    if gb is None and not mode:
        return
    if family_of(cfg) != "qwen4" or cfg.get("backend") not in (None, "cuda"):
        raise ValueError("pinned KV and vision require a CUDA Qwen4 or Flash-Next profile")
    if gb is not None:
        if not 0 <= gb < (1 << 33):
            raise ValueError("--kv-archive-gb needs a nonnegative integer within range")
        cfg["args"] = [*cfg.get("args", []), "--kv-archive-gb", str(gb)]
    if mode:
        if not isinstance(cfg.get("vision"), dict) or not cfg["vision"].get("mmproj"):
            raise ValueError("--vision-mode on-demand needs a vision reader and mmproj")
        cfg["vision"] = {**cfg["vision"], "gpu": True, "elastic": False, "mode": mode}


def family_of(cfg: dict) -> str:
    """The model family of a run config, a key of modular_flags.FAMILY_SUPPORT.  The order is the order serve picks the engine's arguments in."""
    from serve import dsv41_kind, hy4_kind, inkling_kind, ling32_kind, muse_kind, nemochonk_kind
    words = [str(a) for a in cfg.get("args") or []]
    if hy4_kind.DIRECT_FLAG in words:
        return "hy41"
    if cfg.get("arch") in ("hy4-flash", "hy4flash"):
        model = hy4_kind.model_path(cfg)
        return "hy4" if model and model.suffix.lower() == ".strata" else "hy41"
    # Other families also take GGUFs. Without an arch, check the program too.
    exe = cfg.get("exe")
    if hy4_kind.is_direct_gguf(words) and (exe == hy4_kind.REFERENCE or hy4_kind.is_hy4_exe(exe)):
        return "hy41"
    if hy4_kind.is_hy4(cfg):
        return "hy4"
    if inkling_kind.is_inkling(cfg):
        return "inkling"
    if ling32_kind.is_ling32(cfg):
        return "ling32"
    if nemochonk_kind.is_nemochonk(cfg):
        return "nano"
    if muse_kind.is_muse(cfg):
        return "glimmer"
    if dsv41_kind.is_dsv41(cfg):
        return "dsv41"
    return "qwen4"


class _Args:
    """The run config's arguments, edited in place: the generated list and the person's own ("user_args"), which is merged over it at every start."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        cfg["args"] = [str(a) for a in cfg.get("args") or []]
        if isinstance(cfg.get("user_args"), list):
            cfg["user_args"] = [str(a) for a in cfg["user_args"]]

    @property
    def words(self) -> list:
        return self.cfg["args"]

    def has(self, flag: str) -> bool:
        return flag in self.words or any(word.startswith(flag + "=") for word in self.words)

    def value(self, flag: str):
        """The value after the last `flag`, or None."""
        found = None
        for at, word in enumerate(self.words):
            if word == flag and at + 1 < len(self.words):
                found = self.words[at + 1]
            elif word.startswith(flag + "="):
                found = word[len(flag) + 1:]
        return found

    @staticmethod
    def _without(words: list, flag: str, values: int) -> list:
        out, at = [], 0
        while at < len(words):
            word = words[at]
            if word == flag:
                at += 1
                taken = 0
                while taken < values and at < len(words) and not words[at].startswith("--"):
                    at += 1
                    taken += 1
                continue
            if values and word.startswith(flag + "="):
                at += 1
                continue
            out.append(word)
            at += 1
        return out

    def drop(self, flag: str, values: int = 1) -> None:
        """Takes every `flag` out, with the `values` words after it."""
        self.cfg["args"] = self._without(self.words, flag, values)
        if isinstance(self.cfg.get("user_args"), list):
            self.cfg["user_args"] = self._without(self.cfg["user_args"], flag, values)

    def drop_pair(self, flag: str, value: str) -> None:
        """Takes `flag value` out, and `flag=value`: only with this value."""
        def without(words: list) -> list:
            out, at = [], 0
            while at < len(words):
                if words[at] == flag and at + 1 < len(words) and words[at + 1].lower() == value:
                    at += 2
                elif words[at].lower() == f"{flag}={value}":
                    at += 1
                else:
                    out.append(words[at])
                    at += 1
            return out
        self.cfg["args"] = without(self.words)
        if isinstance(self.cfg.get("user_args"), list):
            self.cfg["user_args"] = without(self.cfg["user_args"])

    def put(self, flag: str, *values: str) -> None:
        """`flag` with `values`, in place of what the profile said."""
        self.drop(flag, len(values))
        self.cfg["args"] += [flag, *values]


#: Hy4.1 reads its KV format from this variable of its environment. <KV_ENV>_F32=1 is its older switch for f32.
KV_ENV = "STRATA_HY4_FLASH_KV"
#: The flag every engine program takes the format under, with the canonical word after it.
KV_FLAG = "--kv-type"
#: The two spellings a program of the contract reads the format under, as `FLAG FORMAT` or `FLAG=FORMAT`.  The last
#: one on the line decides.
KV_FLAGS = (KV_FLAG, "--kv")
#: --kv-type for each engine program.  A program that has the flag gets `--kv-type FORMAT`.  A row says what an older
#: program gets: where its KV format is written (a flag, KV_ENV, or "" when it has no word for it), its word for
#: every format it stores ("" for a format it stores without being told), the other flags a profile may name the
#: format with, whether the program stops at a flag it does not know, and the text in its file that shows it has the
#: flag.  `tundra` runs Qwen4 and Hy4.1: Hy4.1 is known by the words of its own parser, and Qwen4 is not asked, its
#: --kv takes the five formats on every program.  The Glimmer SM86 runner had --kv-type before, for q4, int8 and
#: auto: the one that takes every format is known by the variable it reads.
_KV = {
    "qwen4": ("--kv", {"fp16": "fp16", "bf16": "bf16", "fp8": "fp8", "q8": "int8", "q4": "q4_0"}, (), True, None),
    "hy41": (KV_ENV, {"fp16": "f16", "q8": "q8_0"}, (), False, "Hy4.1 " + KV_FLAG),
    "glimmer-sm86": (KV_FLAG, {"q8": "int8", "q4": "q4"}, (), True, "TUNDRA_KV_TYPE"),
    "glimmer": ("--kv", {"fp16": "fp16", "q8": "q8_0", "q4": "q4_0"}, (), False, KV_FLAG),
    "inkling": ("--kv", {"fp16": "fp16", "fp8": "fp8", "q8": "k8v8"}, ("--kv-dtype",), True, KV_FLAG),
    "nano-sm86": ("", {"bf16": ""}, (), True, KV_FLAG),
    "nano": ("--kv", {"bf16": "bf16", "q8": "q8_0", "q4": "q4_0"}, (), True, KV_FLAG),
    "dsv41": ("", {}, (), True, KV_FLAG),
}
#: Words of the programs that are not a spelling modular_flags.kv_type reads.
_KV_WORDS = {"k8v8": "q8"}
#: The words the Glimmer SM86 pair of before takes after --kv-type (glimmer_serve.py and its runner alike).
KV_SM86_WORDS = ("q4", "int8", "auto")
#: What a program that has the flag stores for a format it has no layout for: both Nano programs keep fp16 as bf16
#: (the same 16 bits, another number format).
_KV_STORED = {"nano": {"fp16": "bf16"}, "nano-sm86": {"fp16": "bf16"}}
#: The words Hy4.1 reads from KV_ENV, as its program compares them: letter for letter, the case too (kv_cache.cu
#: kv_cache_format_default; a program that has --kv-type keeps the same list for this variable).  On any other text,
#: Q8, q4, fp8, bf16 or an empty one among them, the program says so and runs f16.  f32 is no format of --kv-type.
_KV_ENV_WORDS = {"q8_0": "q8", "q8": "q8", "Q8_0": "q8", "f16": "fp16", "fp16": "fp16", "F16": "fp16",
                 "f32": "f32", "fp32": "f32", "F32": "f32"}


class _Refused(Exception):
    pass


def _refuse(flag: str, label: str, why: str):
    raise _Refused(f"{flag}: {label}: {why}")


def _number(scale: float) -> str:
    return repr(float(scale))


def _hy41(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.split_named():                         # one rank is one GPU: `--tp 1` replaces the profile's own degree too
        for flag in ("--tp", "--ep"):
            args.drop(flag)
        for mode in ("tp", "ep", "hybrid"):          # the profile's own mode word; `--parallel 4` (requests at once) stays
            args.drop_pair("--parallel", mode)
        if config.ep > 1:                            # expert parallel: the engine's parser takes the mode from the degree
            args.cfg["args"] += ["--ep", str(config.ep)]
        else:
            args.cfg["args"] += ["--tp", str(config.tp)]
    if config.offload != "vram":
        args.put("--engram-mode", config.offload)
    if config.specdec in ("off", "mtp"):
        for flag in ("--draft", "--draft-model", "--draft-max", "--draft-window"):
            args.drop(flag)
        args.drop("--mtp", 0)
        if config.specdec == "mtp":
            args.put("--mtp")
    elif config.specdec == "dfly" and args.value("--draft") not in ("dfly", "dfly2.1"):
        if args.value("--draft-model") is None:
            _refuse("--specdec dfly", label, 'the profile names no drafter file: add "--draft-model", "DRAFTER.gguf" to its args')
        args.drop("--mtp", 0)
        args.put("--draft", "dfly")
    if config.cvec:
        for flag in ("--cvec", "--cvec-scale", "--cvec-layers"):
            args.drop(flag)
        for vec in config.cvec:                      # one group for each vector, in the order they were given
            args.cfg["args"] += ["--cvec", vec.path, "--cvec-scale", _number(vec.scale)]
            if vec.ranged():
                last = HY41_LAST_LAYER if vec.layer_end < 0 else vec.layer_end
                if vec.layer_begin > HY41_LAST_LAYER or last > HY41_LAST_LAYER:
                    _refuse("--cvec-layers", label, f"its layers are 0..{HY41_LAST_LAYER}")
                args.cfg["args"] += ["--cvec-layers", f"{vec.layer_begin}:{last}"]
    if config.lora:
        if any(item.scale != 0.0 for item in config.lora):
            if args.has("--pack") and not args.has("--hy41-direct"):
                _refuse("--lora", label, "legacy --pack mode does not take --lora; use direct GGUF (--hy41-direct)")
            for deg_flag in ("--tp", "--ep"):
                deg_val = args.value(deg_flag)
                if deg_val is not None:
                    try:
                        if int(deg_val) > 1:
                            _refuse("--lora", label, "multi-GPU TP/EP with active --lora is not supported yet (use --tp 1)")
                    except ValueError:
                        pass
        args.drop("--lora")
        for item in config.lora:
            spec = f"{item.path}:{_number(item.scale)}" if (item.scale_explicit or item.scale != 1.0) else item.path
            args.cfg["args"] += ["--lora", spec]
    if not config.prompt_cache:
        env["STRATA_HY4_FLASH_NO_REUSE"] = "1"


def _hy4(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.specdec != "auto":
        cfg["drafting"] = "off" if config.specdec == "off" else "dfly2"
        args.drop("--draft")
    if not config.prompt_cache:
        args.put("--session-reuse", "0")


def _peek_cvec_gguf(path: str) -> tuple[str, str]:
    """Read (general.architecture, tundra.cvec.scope) from a GGUF header without external deps."""
    def _skip(f, vtype: int, depth: int = 0) -> bool:
        if depth > 8:
            return False
        sizes = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
        if vtype in sizes:
            return len(f.read(sizes[vtype])) == sizes[vtype]
        if vtype == 8:
            raw = f.read(8)
            if len(raw) != 8:
                return False
            n = struct.unpack("<Q", raw)[0]
            if n > 16 * 1024 * 1024:
                return False
            return len(f.read(n)) == n
        if vtype == 9:
            raw = f.read(12)
            if len(raw) != 12:
                return False
            elem_type, count = struct.unpack("<IQ", raw)
            if count > 4 * 1024 * 1024:
                return False
            for _ in range(count):
                if not _skip(f, elem_type, depth + 1):
                    return False
            return True
        return False

    try:
        with open(path, "rb") as f:
            hdr = f.read(24)
            if len(hdr) != 24 or hdr[:4] != b"GGUF":
                return "", ""
            ver, _n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:])
            if ver not in (2, 3) or n_kv > 65536:
                return "", ""
            arch = ""
            scope = ""
            for _ in range(n_kv):
                klen_b = f.read(8)
                if len(klen_b) != 8:
                    break
                klen = struct.unpack("<Q", klen_b)[0]
                if klen > 4096:
                    break
                key = f.read(klen).decode("utf-8", "replace")
                vt_b = f.read(4)
                if len(vt_b) != 4:
                    break
                vt = struct.unpack("<I", vt_b)[0]
                if key in ("general.architecture", "tundra.cvec.scope") and vt == 8:
                    vlen_b = f.read(8)
                    if len(vlen_b) != 8:
                        break
                    vlen = struct.unpack("<Q", vlen_b)[0]
                    if vlen > 256:
                        break
                    val = f.read(vlen).decode("utf-8", "replace")
                    if key == "general.architecture":
                        arch = val
                    else:
                        scope = val.strip().lower()
                    if arch and (arch != "tundra.controlvector.add" or scope):
                        break
                elif not _skip(f, vt):
                    break
            return arch, scope
    except OSError:
        return "", ""


_QWEN4_LORA_ARCHS = frozenset({"qwen4exp", "qwen4exp_q4_lite", "qwen4_moe", "qwen4moe", "q4_lite", "flash_next"})


def _is_confirmed_qwen4_lora_profile(args: _Args, cfg: dict) -> bool:
    """True only when `cfg` is positively confirmed to be a Qwen4 or Flash-Next native run config (never by fallback)."""
    from serve import qwen4_kind
    if "arch" in cfg and cfg.get("arch") is not None:
        arch = str(cfg.get("arch")).strip().lower()
        if arch not in _QWEN4_LORA_ARCHS:
            return False
    else:
        arch = ""
    native = args.value("--native")
    if not native:
        return False
    native_path = Path(str(native))
    if native_path.is_file():
        gguf_arch, _ = _peek_cvec_gguf(str(native_path))
        return gguf_arch.strip().lower() in _QWEN4_LORA_ARCHS
    lower_name = native_path.name.lower()
    model_name = str(cfg.get("model_name") or "").strip().lower()
    if any(tag in lower_name or tag in model_name for tag in ("qwen3.6", "qwen35", "ornith", "ling")):
        return False
    if arch in _QWEN4_LORA_ARCHS or qwen4_kind.is_qwen4(cfg):
        return True
    return args.has("--pack")


def _qwen4(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.lora and not _is_confirmed_qwen4_lora_profile(args, cfg):
        shown = str(cfg.get("arch") or "").strip() or "this profile"
        _refuse("--lora", f"{shown} is not supported in Phase 1",
                "only confirmed Qwen4 / Flash-Next native GGUF profiles take --lora")
    if config.offload == "ram":
        args.drop("--mmap-experts", 0)
        args.put("--ple-io", "ram")
    elif config.offload == "nvme":
        args.put("--ple-io", "direct")
        args.put("--mmap-experts")
    if config.specdec != "auto":
        cfg["drafting"] = config.specdec             # strata_control/drafting.py writes the drafter's flags from it
        if config.specdec == "off":
            cfg["mtp"] = False
        elif cfg.get("mtp") is False:
            del cfg["mtp"]
    if config.cvec:
        for flag, values in (("--control-vector", 1), ("--control-vector-scaled", 1), ("--control-vector-layer-range", 2),
                             ("--cvec", 1), ("--cvec-scale", 1), ("--cvec-start", 1), ("--cvec-gate", 1), ("--cvec-deadline", 1)):
            args.drop(flag, values)
        first = config.cvec[0]
        arch0, _ = _peek_cvec_gguf(first.path) if len(config.cvec) == 1 else ("", "")
        if len(config.cvec) == 1 and (arch0 == "tundra.controlvector.add" or (not first.scale_explicit and first.scale == 1.0)):
            args.cfg["args"] += ["--cvec", first.path]
            if first.scale_explicit:
                args.cfg["args"] += ["--cvec-scale", _number(first.scale)]
        else:
            args.cfg["args"] += ["--control-vector-scaled", ",".join(f"{vec.path}:{_number(vec.scale)}" for vec in config.cvec)]
        if first.ranged():                           # the engine reads 0 as block zero and -1 as the model's last block
            args.cfg["args"] += ["--control-vector-layer-range", str(first.layer_begin), str(first.layer_end)]
        if first.start is not None:
            args.cfg["args"] += ["--cvec-start", str(first.start)]
        if first.gate is not None:
            args.cfg["args"] += ["--cvec-gate", first.gate]
        if first.deadline is not None:
            args.cfg["args"] += ["--cvec-deadline", str(first.deadline)]
    if config.lora:
        args.drop("--lora")
        for item in config.lora:
            spec = f"{item.path}:{_number(item.scale)}" if (item.scale_explicit or item.scale != 1.0) else item.path
            args.cfg["args"] += ["--lora", spec]
    if config.looped_adapter:
        args.put("--loop-adapter", config.looped_adapter)
    if not config.prompt_cache:
        args.put("--prompt-cache", "0")


def _native_vector(args, config, label, last, runner=None):
    if not config.cvec:
        return
    vec = config.cvec[0]
    arch, scope = _peek_cvec_gguf(vec.path)
    is_additive = (arch == "tundra.controlvector.add")
    exe = str(args.cfg.get("exe", "")).replace("\\", "/").split("/")[-1].lower().removesuffix(".exe")
    if runner and exe != runner and not (is_additive and exe == runner.removesuffix("-sm86")):
        _refuse("--cvec", label + " does not take it", "use " + runner)
    if not runner and is_additive and scope != "layer":
        last = 47
    if vec.layer_begin > last or vec.layer_end > last:
        _refuse("--cvec-layers", label, f"last layer is {last}")
    for flag in ("--control-bank", "--cvec", "--cvec-scale", "--cvec-layers",
                 "--cvec-start", "--cvec-gate", "--cvec-deadline"):
        args.drop(flag, 2 if flag == "--cvec-layers" else 1)
    has_extra = (vec.start is not None or vec.gate is not None or vec.deadline is not None)
    if not runner and not is_additive and not vec.ranged() and not vec.scale_explicit and not has_extra:
        args.put("--control-bank", vec.path)
        return
    args.put("--cvec", vec.path)
    if vec.scale_explicit:
        args.put("--cvec-scale", _number(vec.scale))
    if vec.ranged():
        args.put("--cvec-layers", f"{vec.layer_begin}:{last if vec.layer_end < 0 else vec.layer_end}")
    if vec.start is not None:
        args.put("--cvec-start", str(vec.start))
    if vec.gate is not None:
        args.put("--cvec-gate", vec.gate)
    if vec.deadline is not None:
        args.put("--cvec-deadline", str(vec.deadline))


def _glimmer(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    _native_vector(args, config, label, 51, "tundra-glimmer-sm86")
    if config.lora:
        if any(item.scale != 0.0 for item in config.lora):
            gpus_val = args.value("--gpus")
            if gpus_val is not None:
                try:
                    if int(gpus_val) > 1:
                        _refuse("--lora", label, "multi-GPU (--gpus > 1) does not support active --lora yet")
                except ValueError:
                    pass
        args.drop("--lora")
        for item in config.lora:
            spec = f"{item.path}:{_number(item.scale)}" if (item.scale_explicit or item.scale != 1.0) else item.path
            args.cfg["args"] += ["--lora", spec]
    if args.has("--model-dir"):
        if config.specdec == "off":
            args.drop("--draft-gguf")
            args.put("--no-draft")
        if config.specdec == "dflash2" and args.has("--gguf") and not args.has("--draft-gguf"):
            _refuse("--specdec dflash2", label, "set --draft-gguf in the profile")
        if not config.prompt_cache:
            args.put("--no-prompt-cache")
        return
    if not config.prompt_cache:
        args.put("--no-prompt-cache")
    if config.specdec == "off":
        args.drop("--draft")
    elif config.specdec == "dflash2" and args.value("--draft") is None:
        _refuse("--specdec dflash2", label, 'the profile names no drafter file: add "--draft", "DRAFTER.gguf" to its args')


def _nano(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    _native_vector(args, config, label, 39, "tundra-nemochonk-sm86")
    if config.specdec == "off":
        cfg.pop("nemochonk_dmtp5", None)             # the drafter's key: a key that is gone means off (serve/nemochonk_kind.py)
        for flag in ("--dmtp5", "--spec-pack", "--mtp-dir", "--mtp-gguf"):
            args.drop(flag)
        args.put("--mtp", "0")
    elif config.specdec == "mtp" and not (cfg.get("nemochonk_dmtp5") or args.has("--dmtp5")):
        args.put("--mtp", "1")
    if not config.prompt_cache:
        args.put("--no-prompt-cache")


def _inkling(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.offload == "ram":
        args.drop("--ssd-experts", 0)
    elif config.offload == "nvme":
        args.put("--ssd-experts")
    if config.specdec == "off":
        cfg["drafting"] = "off"
        args.put("--draft", "off")
    elif config.specdec == "dspark":
        cfg["drafting"] = "dspark"
        args.put("--draft", "dspark")
    _native_vector(args, config, label, 23)
    if not config.prompt_cache:
        args.put("--no-prompt-cache")


def _dsv41(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.split_named():                         # one rank is one GPU: `--tp 1` replaces the profile's own degree too
        args.put("--tp", str(config.tp))
    if config.offload != "vram":
        args.put("--mmap-experts", "on" if config.offload == "nvme" else "off")
    if config.specdec == "off":
        cfg["drafting"] = "off"                      # serve/dsv41_kind.py turns it into --dspark off
    elif config.specdec != "auto":
        if cfg.get("drafting") == "off":
            cfg["drafting"] = "auto"
        if cfg.get("mtp") is False:
            del cfg["mtp"]
        if args.value("--dspark") in ("off", "none"):
            args.drop("--dspark")
    if not config.prompt_cache:
        env["STRATA_DS4_REUSE"] = "0"


def _nothing(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    pass


def _program(cfg: dict) -> str:
    """The engine program's file name as the packages spell it: no folder, no .exe, tundra for strata."""
    name = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")
    return "tundra" + name[len("strata"):] if name.startswith("strata") else name


def kv_runner(family: str, cfg: dict):
    """The row of _KV a run config starts, or None for an engine outside the table.  Glimmer and Nano have two programs."""
    words = [str(a) for a in cfg.get("args") or []]
    if family == "glimmer" and (_program(cfg) == "tundra-glimmer-sm86" or "--model-dir" in words):
        return "glimmer-sm86"
    if family == "nano" and _program(cfg) == "tundra-nemochonk-sm86":
        return "nano-sm86"
    return family if family in _KV else None


def _kv_flags(row: str) -> tuple:
    """Every flag an argument list may name the KV format with on a row's program: --kv-type, --kv, then its own."""
    return tuple(dict.fromkeys((*KV_FLAGS, *_KV[row][2])))


def _kv_read(row: str, words: list) -> list:
    """The KV formats an argument list names, in its order: [flag, word] for `FLAG WORD` and for `FLAG=WORD`."""
    names, found = _kv_flags(row), []
    for at, word in enumerate(words):
        flag, eq, inline = word.partition("=")
        if flag not in names:
            continue
        if eq:
            found.append([flag, inline])
        elif at + 1 < len(words) and not words[at + 1].startswith("--"):
            found.append([flag, words[at + 1]])
    return found


def glimmer_frontend() -> Path:
    """glimmer_serve.py, the program that drives the Glimmer SM86 runner: beside a package's programs, or in the source tree."""
    root = Path(__file__).resolve().parents[2]
    beside = root / "glimmer_serve.py"
    return beside if beside.exists() else root / "engine/src/glimmer/sm86/glimmer_serve.py"


def glimmer_frontend_words():
    """The words glimmer_serve.py takes after --kv-type, read from the `choices` of its own parser: a tuple of them,
    () when it lists none (every word goes on to the runner), False when it has no such flag, None when the file
    cannot be read."""
    import ast
    try:
        tree = ast.parse(glimmer_frontend().read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" \
                and any(isinstance(arg, ast.Constant) and arg.value == KV_FLAG for arg in node.args):
            for key in node.keywords:
                if key.arg == "choices":
                    try:
                        return tuple(str(word) for word in ast.literal_eval(key.value))
                    except (ValueError, TypeError, SyntaxError):
                        return None
            return ()
    return False


def _program_file(cfg: dict, row: str) -> Path:
    """The engine program's file, for a check that reads it.  A Glimmer profile that names --model-dir under the
    portable program starts the SM86 runner of the same build (strata_cli/cli.py _glimmer_runner)."""
    from serve.server_parts.engines import engine_binary
    exe = Path(engine_binary(str(cfg.get("exe") or ""), cfg))
    if not exe.is_absolute() and cfg.get("cwd"):
        exe = Path(str(cfg["cwd"])) / exe
    if row == "glimmer-sm86" and _program(cfg) != "tundra-glimmer-sm86":
        name = "tundra-glimmer-sm86" + exe.suffix.lower()
        return next((folder / name for folder in (exe.parent, exe.parent / "glimmer/sm86") if (folder / name).is_file()),
                    exe.parent / name)
    return exe


def _takes_kv_type(cfg: dict, row: str, word: str):
    """Does the row's program take `--kv-type WORD`?  The row's text is looked for in the program's file, as serve
    does for every option an older engine lacks.  Glimmer SM86 is two programs: the runner has to read the format,
    and glimmer_serve.py has to list the word.  None when a file cannot be read and for a program that is not
    asked: its own word is used then, or its own parser decides."""
    from serve.server_parts.engines import engine_has_text
    text = _KV[row][4]
    if text is None:
        return None
    program = engine_has_text(str(_program_file(cfg, row)), text.encode())
    if row != "glimmer-sm86":
        return program
    listed = glimmer_frontend_words()
    script = None if listed is None else listed is not False and (not listed or word in listed)
    if program is False or script is False:
        return False
    return True if program and script else None


def kv_sm86_words(cfg: dict) -> tuple:
    """The words a Glimmer SM86 profile's own arguments may name after --kv-type on this build, in lower case: what
    glimmer_serve.py lists (every word of the contract when it lists none) when its runner reads every format, else
    q4, int8 and auto, the words of the pair before."""
    listed, shared = glimmer_frontend_words(), flags()
    if listed is None or listed is False or shared is None \
            or _takes_kv_type(cfg, "glimmer-sm86", listed[0] if listed else "auto") is not True:
        return KV_SM86_WORDS
    return tuple(dict.fromkeys(word.lower() for word in (listed or (*shared.KV_TYPES, *shared.KV_ALIASES))))


def _kv(args: _Args, word: str, asked: str, family: str, cfg: dict, env: dict, label: str) -> tuple:
    """The format for the family's engine program, in place of what the profile said: `--kv-type FORMAT` for a
    program that has the flag, its own word for an older one.  Every other word that names a format is taken out
    first, the person's own too.  Returns what the program is given (the flag's words, or NAME=VALUE for the variable
    an older Hy4.1 reads), the format it then stores, and whether it was given under the contract's flag."""
    row = kv_runner(family, cfg)
    if row is None:
        _refuse(asked, label + " does not take it", "name the KV format in the profile's arguments")
    where, words, _, strict, _ = _KV[row]
    native = words.get(word)                         # the older program's word; "" for its only format; None: it does not store the format
    takes = _takes_kv_type(cfg, row, word)
    # KVarN has no legacy spelling. Only the opted-in families can reach this path.
    if word in flags().KVARN_BITS and takes is None:
        takes = True
    if takes is not True and native is None and (takes is False or not strict):
        program = _program(cfg) or "its engine"
        stored = ", ".join(words) or "one format of its own"
        _refuse(asked, label, f"{program} stores the KV cache as {stored} and does not take {KV_FLAG} {word} yet"
                if takes is False else f"{program} could not be read to see that it takes {KV_FLAG} {word}")
    for flag in _kv_flags(row):
        args.drop(flag)                              # the profile's own word gives way, under every spelling: one format reaches the program
    if where == KV_ENV:                              # the profile's variables and the person's own give way too
        gone = [prefix + name[len("STRATA_"):] for name in (KV_ENV, KV_ENV + "_F32") for prefix in ("STRATA_", "TUNDRA_")]
        if isinstance(cfg.get("env"), dict):
            cfg["env"] = {key: value for key, value in cfg["env"].items() if str(key) not in gone}
        env.update({KV_ENV: None, KV_ENV + "_F32": None})
    contract = takes is True or native is None       # the program has the flag, or its own parser decides
    if contract:
        given = [KV_FLAG, word]
        word = _KV_STORED.get(row, {}).get(word, word)
    elif not native:
        return [], word, False                       # nothing to hand over: the program stores this format by itself
    elif where == KV_ENV:
        env[KV_ENV] = native
        return [f"{KV_ENV}={native}"], word, False
    else:
        given = [where, native]
    args.cfg["args"] += given
    return given, word, contract


def _kv_asked(shared, cfg: dict, config):
    """(format, origin, the name that decided, the words that asked).  One source decides, the first that names a
    format: the flag, the run config's "kv_type", TUNDRA_KV_TYPE, STRATA_KV_TYPE, the same two variables in the run
    config's "env", auto.  Only that source is checked: a wrong word below it is not read."""
    def wrong(name: str, text) -> None:
        raise shared.ModularFlagError([f"{name}: one of {shared.kv_expected()} is expected, got {text!r}"])
    if config is not None and config.kv_type_flag:
        return config.kv_type, "command", KV_FLAG, f"{KV_FLAG} {config.kv_type}"
    named = cfg.get(shared.KV_KEY)
    if named is not None:
        word = shared.kv_type(named)
        if word is None:
            wrong(f'"{shared.KV_KEY}"', named)
        return word, "run_config", shared.KV_KEY, f'"{shared.KV_KEY}": "{word}"'
    if config is not None and config.kv_type_wrong:
        wrong(config.kv_type_origin, config.kv_type_wrong)
    if config is not None and config.kv_type_origin:
        return config.kv_type, "environment", config.kv_type_origin, f"{config.kv_type_origin}={config.kv_type}"
    block = cfg.get("env")
    found = shared.kv_variable({str(key): value for key, value in block.items()}) if isinstance(block, dict) else None
    if found:
        word = shared.kv_type(found[1])
        if word is None:
            wrong(f'"env": {found[0]}', found[1])
        return word, "profile_env", found[0], f'"env": {found[0]}={word}'
    return "auto", "default", "", ""


TAIL_FLAGS = ("--kv-tail",)
SIDE_FLAGS = ("--k-type", "--k", "--v-type", "--v")


def _side_asked(shared, cfg, config, words, side: str):
    flag_attr = f"{side}_type_flag"
    attr = f"{side}_type"
    origin_attr = f"{side}_type_origin"
    key = f"{side}_type"
    env_names = (f"TUNDRA_{side.upper()}_TYPE", f"STRATA_{side.upper()}_TYPE")
    spellings = (f"--{side}-type", f"--{side}")
    if config and getattr(config, flag_attr, False):
        return getattr(config, attr)
    if key in cfg and cfg[key] not in (None, ""):
        word = shared.kv_type(cfg[key])
        if word is None or word == "auto":
            raise shared.ModularFlagError([f'"{key}": one of {shared.kv_expected()} (excluding auto) is expected, got {cfg[key]!r}'])
        return word
    if config and getattr(config, origin_attr, ""):
        return getattr(config, attr)
    block = cfg.get("env")
    if isinstance(block, dict):
        for name in env_names:
            if block.get(name) not in (None, ""):
                word = shared.kv_type(block[name])
                if word is None or word == "auto":
                    raise shared.ModularFlagError([f'"env": {name}: one of {shared.kv_expected()} (excluding auto) is expected, got {block[name]!r}'])
                return word
    found = ""
    for i, word in enumerate(words):
        name, eq, value = word.partition("=")
        if name in spellings:
            if not eq:
                value = words[i + 1] if i + 1 < len(words) else ""
            parsed = shared.kv_type(value)
            if parsed is None or parsed == "auto":
                raise shared.ModularFlagError([f"{name}: one of {shared.kv_expected()} (excluding auto) is expected, got {value!r}"])
            found = parsed
    return found


def _tail_asked(shared, cfg, config, words):
    """Like the codec, an explicit zero overrides lower-priority sources."""
    if config and config.kv_tail_flag:
        return config.kv_tail
    try:
        if "kv_tail" in cfg:
            if type(cfg["kv_tail"]) is not int:
                raise ValueError("expected an integer")
            return shared.kv_tail(cfg["kv_tail"])
        if config and config.kv_tail_origin:
            return config.kv_tail
        block = cfg.get("env")
        if isinstance(block, dict):
            for name in ("TUNDRA_KV_TAIL", "STRATA_KV_TAIL"):
                if block.get(name) not in (None, ""):
                    return shared.kv_tail(block[name])
        tail = None
        for i, word in enumerate(words):
            name, eq, value = word.partition("=")
            if name in TAIL_FLAGS:
                if not eq:
                    value = words[i + 1] if i + 1 < len(words) else ""
                tail = shared.kv_tail(value)
        return tail
    except ValueError as exc:
        raise shared.ModularFlagError([f"--kv-tail: {exc}"]) from None


_TRANSLATE = {"hy41": _hy41, "hy4": _hy4, "qwen4": _qwen4, "glimmer": _glimmer, "nano": _nano, "inkling": _inkling,
              "dsv41": _dsv41, "ling32": _nothing}


def _context(args: _Args, tokens: int, spellings: tuple) -> None:
    """--max-context N: the context in the engine's arguments, in place of what the profile said.  `spellings` are the
    flags the family's engine reads it under, its own first; a profile that uses another of them keeps that one."""
    flag = next((name for name in spellings if args.has(name)), spellings[0])
    for name in spellings:
        args.drop(name)
    args.cfg["args"] += [flag, str(tokens)]


def _without_vision(args: _Args, cfg: dict) -> None:
    """No picture reader, whatever the profile says: the same rule as the Models page's Read pictures box (server_parts/http_api.py vision_policy)."""
    from serve.server_parts.http_api import strip_vision_flags
    cfg["ui_vision_enabled"] = False
    cfg.pop("vision", None)
    cfg.pop("nemochonk_vision", None)                # Nano: the Vision shard's key; a key that is gone means off
    cfg["args"] = strip_vision_flags(cfg["args"])
    if isinstance(cfg.get("user_args"), list):
        cfg["user_args"] = strip_vision_flags(cfg["user_args"])
    for flag in ("--vision-shard", "--vision-mode", "--vision-reader"):
        args.drop(flag)
    for flag in ("--vision-resident", "--vision-lazy"):
        args.drop(flag, 0)


def apply(cfg: dict, environ=None, *, engine: bool = True) -> dict:
    """The run config with the settled flags written in, for the engine and for the server.  `cfg` itself is not
    changed; a config that asks for nothing comes back as it is.  `engine=False` (the mock engine) keeps the engine's
    arguments and takes only the four capability switches.  ModularFlagError: a wrong variable, or a setting the
    family's engine cannot take."""
    shared = flags()
    if shared is None or not isinstance(cfg, dict):
        return cfg
    config = settled(environ)
    kv, origin, source, asked = _kv_asked(shared, cfg, config)
    words = [str(a) for key in ("args", "user_args") for a in (cfg.get(key) or [])]
    tail = _tail_asked(shared, cfg, config, words)
    k_side = _side_asked(shared, cfg, config, words, "k")
    v_side = _side_asked(shared, cfg, config, words, "v")
    # Profile arguments can also select an extended format under auto.
    profile = _kv_read("qwen4", words) if kv == "auto" else []
    effective = shared.kv_type(profile[-1][1]) if profile else kv
    if profile and profile[-1][1].lower().startswith("kvarn") and effective is None:
        raise shared.ModularFlagError([f"Invalid KVarN format: {profile[-1][1]}"])
    if profile and profile[-1][0] == "--kv" and profile[-1][1].lower() == "k8v8" and family_of(cfg) == "inkling":
        effective = "q8"
    asymmetric = bool(k_side or v_side)
    pair_k, pair_v = effective, effective
    if asymmetric:
        try:
            pair_k, pair_v = shared.resolve_kv_pair(effective or kv, k_side, v_side)
        except ValueError as exc:
            raise shared.ModularFlagError([f"--k-type/--v-type: {exc}"]) from None
    extended = (effective in shared.KVARN_BITS) or (pair_k in shared.KVARN_BITS) or asymmetric or tail is not None
    if engine and extended and not isinstance(cfg.get("args"), list):
        raise shared.ModularFlagError(["KVarN, --k-type/--v-type, and --kv-tail require an engine argument list"])
    if config is None and origin == "default" and not extended:
        return cfg
    config = config or shared.ModularConfig()
    config.kv_type = kv
    if asymmetric:
        config.k_type, config.v_type = pair_k, pair_v
    if tail is not None:
        config.kv_tail, config.kv_tail_flag = tail, True
    out = dict(cfg)
    typed = config.to_argv()
    if KV_FLAG in typed:                             # the KV format has a line of its own: the key of the run config can name it too
        del typed[typed.index(KV_FLAG):typed.index(KV_FLAG) + 2]
    mark = {"family": None, "disable": [name.replace("_", "-") for name in config.disabled()], "env": {}, "flags": typed,
            "kv": {"type": kv, "origin": origin, "source": source, "engine": [], "stored": kv, "flag": False}}
    if config.agent():                               # for the server, not for the engine (serve/agent_template.py)
        mark["agent"] = config.agent()
    if engine and isinstance(cfg.get("args"), list):
        family = family_of(cfg)
        rules = shared.FAMILY_SUPPORT[family]
        if extended:
            from serve import qwen4_kind
            if family == "qwen4" and not (qwen4_kind.is_qwen4(cfg) or _program(cfg) in ("tundra", "tundra-flash-next")):
                raise shared.ModularFlagError(["KVarN, --k-type/--v-type, and --kv-tail require a supported engine"])
            config.kv_type = effective or kv
        errors = shared.family_errors(family, config)
        args = _Args(out)
        if not errors:
            try:
                _TRANSLATE[family](args, config, out, mark["env"], rules.label)
                if asymmetric and pair_k != pair_v:
                    row = kv_runner(family, out)
                    for flag in (*(_kv_flags(row) if row else ()), *SIDE_FLAGS):
                        args.drop(flag)
                    given_args = ["--k-type", pair_k, "--v-type", pair_v]
                    out["args"] += given_args
                    label = shared.kv_pair_label(pair_k, pair_v)
                    mark["kv"]["type"] = label
                    mark["kv"]["engine"], mark["kv"]["stored"], mark["kv"]["flag"] = given_args, label, True
                elif asymmetric or kv != "auto" or effective in shared.KVARN_BITS:
                    for flag in SIDE_FLAGS:
                        args.drop(flag)
                    target = pair_k if asymmetric else effective
                    given = _kv(args, target, asked or KV_FLAG, family, out, mark["env"], rules.label)
                    mark["kv"]["engine"], mark["kv"]["stored"], mark["kv"]["flag"] = given
                if tail is not None:
                    for flag in TAIL_FLAGS:
                        args.drop(flag)
                    out["args"] += ["--kv-tail", str(tail)]
                    mark["kv"]["tail_tokens"] = tail
            except _Refused as exc:
                errors = [str(exc)]
        if errors:
            raise shared.ModularFlagError(errors)
        if config.max_context:
            _context(args, config.max_context, rules.context)
        if not config.vision:
            _without_vision(args, out)
        mark["family"] = family
    elif config.lora:
        raise shared.ModularFlagError(["--lora: requires a supported native engine run config"])
    if not config.thinking:
        out["reasoning_effort"] = "none"             # the thinking level of a request that names none (#1641)
        if mark["family"] == "ling32":
            out["thinking"] = "off"
    if not config.tools:
        out.pop("mcp_servers", None)
    out[MARK] = mark
    return out


def agent_settings(cfg: dict):
    """--agent-template, --clock-inject and --reasoning-effort of this start (agent_template.Settings; all off by default)."""
    from serve import agent_template
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    return agent_template.Settings(**(mark.get("agent") or {})) if isinstance(mark, dict) else agent_template.OFF


def agent_argv(cfg: dict) -> list:
    """The same three settings as flags, for the frontend that serves the Glimmer SM86 runner."""
    given = agent_settings(cfg)
    argv = ["--agent-template", "on"] if given.template else []
    if given.clock is not None:
        argv += ["--clock-inject", "on" if given.clock else "off"]
    return argv + (["--reasoning-effort", given.effort] if given.effort else [])


def disabled(cfg: dict, name: str) -> bool:
    """Is `name` (vision, prompt-cache, tools or thinking) switched off for this run config?"""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    return isinstance(mark, dict) and name in mark.get("disable", ())


def lines(cfg: dict) -> list:
    """What was applied, for the server's log: a line for the flags and a line for a named KV format, or none."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    if not isinstance(mark, dict):
        return []
    family = f" ({mark['family']})" if mark.get("family") else ""
    out = [f"[strata] modular flags{family}: " + " ".join(mark["flags"])] if mark.get("flags") else []
    kv = mark.get("kv") or {}
    if kv.get("origin", "default") != "default":
        name = kv.get("source") or "TUNDRA_KV_TYPE"
        source = {"command": KV_FLAG, "run_config": 'the run config\'s "kv_type"', "environment": name,
                  "profile_env": f'{name} in the run config\'s "env"'}[kv["origin"]]
        if kv["type"] == "auto":
            out.append(f"[strata] KV cache{family}: auto ({source}); the profile's arguments and the engine's rule stay")
        else:
            given = "; the engine gets " + " ".join(kv["engine"]) if kv["engine"] else ""
            stored = kv.get("stored") or kv["type"]
            kept = f", stored as {stored}" if stored != kv["type"] else ""
            out.append(f"[strata] KV cache{family}: {kv['type']}{kept}, {kv_bits(stored)} bits a value ({source}){given}")
    return out


def kv_bits(word):
    """Bits one stored K or V value takes in a canonical format (or 'k/v' pair); None for auto and unknown."""
    shared = flags()
    if shared is None or not isinstance(word, str):
        return None
    if "/" in word:
        k_part, _, v_part = word.partition("/")
        return shared.kv_pair_bits(shared.kv_type(k_part) or "", shared.kv_type(v_part) or "")
    return shared.KV_BITS.get(shared.kv_type(word) or "")


def kv_word_unified(text):
    shared = flags()
    return shared.kv_type(text) if shared is not None else None


def kv_word(text):
    """The canonical format of a word an engine program uses (int8, q8_0, k8v8, f16, ...); None when it is not one of them."""
    low = str(text or "").strip().lower()
    return kv_word_unified(_KV_WORDS.get(low, low))


def kv_named(cfg: dict):
    """The format a start was told to store its KV cache in, as its program stores it, for a memory estimate that
    then counts its bytes; None for auto: the estimate is the one of before."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    kv = mark.get("kv") if isinstance(mark, dict) else None
    word = (kv.get("stored") or kv.get("type")) if isinstance(kv, dict) and kv.get("type") != "auto" else None
    return word if isinstance(word, str) and word != "auto" else None


def kv_given(cfg: dict):
    """How a start that named a format hands it to its program, for a memory estimate that counts the program's own
    row: (True, the format as the program stores it) when the program got `--kv-type FORMAT`; (False, its own word)
    for a program before the flag, which got that word, or the format's name when it was told nothing and stores the
    format by itself.  None for auto: the estimate is the one of before."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    kv = mark.get("kv") if isinstance(mark, dict) else None
    stored = kv_named(cfg)
    if stored is None:
        return None
    given = [str(word) for word in kv.get("engine") or []]
    if kv.get("flag"):
        return True, stored
    if len(given) == 2:
        return False, given[1]                       # the older program's own flag and word
    if len(given) == 1 and "=" in given[0]:
        return False, given[0].split("=", 1)[1]      # the variable an older Hy4.1 reads
    return False, stored


def kv_report(cfg: dict, argv=None, environ=None) -> dict:
    """The KV format of a start, for a plan and for /v1/status.

    `type`, `origin`, `source`: the format that was asked for, by what (command, run_config, environment, profile_env
    or default) and under which name.  `engine`: every word of `argv`, the engine's arguments as they will run, that
    names a format, in the line's order (NAME=VALUE for the variable Hy4.1 reads).  `effective`, `bits`: the format
    those words then give, read as the program reads them: the last one decides.  It stays auto when none names one:
    the engine's own rule decides.  `note`: said when the program stores another format than the one asked for, or
    when its arguments name another.  `layout` is "legacy" for Hy4.1's q8 under its own variable, whose row is wider.
    This is what the arguments say; the engine's own start line is the proof of what it stores."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    kv = mark.get("kv") if isinstance(mark, dict) else None
    kv = kv if isinstance(kv, dict) else {}
    out = {"type": kv.get("type") or "auto", "origin": kv.get("origin") or "default", "source": kv.get("source") or "",
           "engine": list(kv.get("engine") or [])}
    if "tail_tokens" in kv:
        out["tail_tokens"] = kv["tail_tokens"]
    stored = kv.get("stored") or out["type"]
    out["effective"] = stored
    row = kv_runner(family_of(cfg), cfg) if isinstance(cfg, dict) and isinstance(cfg.get("args"), list) else None
    if row:
        found = _kv_read(row, [str(a) for a in (cfg["args"] if argv is None else argv)])
        legacy = None                                # Hy4.1's own variable: (the format, NAME=VALUE, is it the older q8 row)
        unread = None                                # ... and what to say when its word is none the program reads
        if _KV[row][0] == KV_ENV:                    # the engine's environment as serve builds it: the person's own, then the profile's, then this start's
            from strata_control import brand_names as brand
            env = engine_env(brand.merge_config(dict(os.environ if environ is None else environ), cfg.get("env") or {}), cfg)
            new = _takes_kv_type(cfg, row, "") is not False
            if not new:
                found = []                           # an older Hy4.1 reads its variable alone
            text, wide = env.get(KV_ENV), re.match(r"[+-]?\d+", str(env.get(KV_ENV + "_F32") or "").strip())
            if text is not None:                     # set, to nothing too: the program reads it
                text = str(text)
                word = _KV_ENV_WORDS.get(text)       # the program's own list, on every program: no other spelling, no word of --kv-type
                legacy = (word or "fp16", f"{KV_ENV}={text}", word == "q8")
                if word is None:
                    unread = f"{KV_ENV}={text} is not q8_0, f16 or f32: the program runs f16"
            elif wide and int(wide.group()):
                legacy = ("f32", f"{KV_ENV}_F32={env[KV_ENV + '_F32']}", False)
        pairs = [text for pair in found for text in pair]
        last = "auto"
        if found:
            flag, text = found[-1]
            # Inkling's native --kv k8v8 predates the unified KVarN alias.
            parsed = kv_word(text) if row == "inkling" and flag != KV_FLAG else kv_word_unified(text)
            last = parsed or text.strip().lower()
        if last != "auto":                           # the last word on the line decides
            out["engine"], out["effective"] = pairs, _KV_STORED.get(row, {}).get(last, last)
        elif legacy:
            out["engine"], out["effective"] = [*pairs, legacy[1]], legacy[0]
            if legacy[2]:
                out["layout"] = "legacy"
            if unread:
                out["note"] = unread
        elif found or out["type"] == "auto":
            out["engine"], out["effective"] = pairs, "auto"
        if out["type"] != "auto" and out["effective"] != stored:
            out["note"] = f"asked for {out['type']}, the engine's arguments name {out['effective']}"
        elif out["type"] != "auto" and stored != out["type"]:
            out["note"] = f"{out['type']} is stored as {stored} by this program"
    out["bits"] = kv_bits(out["effective"])
    return out


def kv_mismatch(report: dict):
    """A line for a start whose arguments name another format than the one asked for, or None: the start then stops."""
    note = report.get("note") if isinstance(report, dict) else None
    return note if note and note.startswith("asked for ") else None


def scrub(env: dict) -> dict:
    """The engine's environment without the variables this module owns: they were written into the arguments, and an
    engine that also read them would apply a setting twice."""
    shared = flags()
    if shared is not None:
        for name in shared.ENV_NAMES:
            for prefix in (shared.ENV_PREFIX, shared.LEGACY_ENV_PREFIX):
                env.pop(prefix + name, None)
    return env


def scrub_kv(env: dict) -> dict:
    """The engine's environment without TUNDRA_KV_TYPE and STRATA_KV_TYPE, after the run config's "env" was merged in:
    the format a profile names there was read as a source and went into the arguments.  The family's own variables
    stay (STRATA_HY4_FLASH_KV, GLIMMER_KV)."""
    shared = flags()
    if shared is not None:
        for name in ("KV_TYPE", "KV_TYPE_FLAG", "KV_TAIL", "KV_TAIL_FLAG"):
            for prefix in (shared.ENV_PREFIX, shared.LEGACY_ENV_PREFIX):
                env.pop(prefix + name, None)
    return env


def engine_env(env: dict, cfg: dict) -> dict:
    """The switches a family's engine takes from its environment (--no-prompt-cache on Hy4.1 and DeepSeek V4.1, the KV
    format on Hy4.1).  A name with no value is taken out: the engine got the setting as a flag."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    if isinstance(mark, dict):
        for name, value in (mark.get("env") or {}).items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = value
    return env


def without_tools(req: dict) -> dict:
    """The request without the keys that offer tools to the model.  Earlier tool calls in the conversation stay: they are history."""
    if not isinstance(req, dict) or not any(key in req for key in TOOL_KEYS):
        return req
    return {key: value for key, value in req.items() if key not in TOOL_KEYS}
