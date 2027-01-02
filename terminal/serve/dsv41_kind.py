"""DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) engine kind adapter for `terminal/serve/`.

Supports direct GGUF loading (`--model`), automatic 3-format Engram resolution (`--engram`: IQ4_NL GGUF default ->
Q8_0 GGUF -> official 1214 MXFP8 safetensors model-00047/00048), DSpark-3 MoE drafter (`--dspark-gguf` / `--dspark`),
and Vision (`--mmproj` + `--vision-mode cpu|gpu`, CPU default on < 22 GB discrete cards, GPU on >= 24 GB / UMA),
and `--parallel N` (1..8 conversations at once: READY ... multi=N, GEN rid=<id>).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from strata_control import dsv41_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-dsv41"
REFERENCE = f"component:{fam.COMPONENT}"
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (
    "deepseek41",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1214",
    *(f"deepseek-v4.1-flash-{b.lower()}" for b in fam.BUILDS),
    *(f"deepseek-v4.1-flash-1214-{b.lower()}" for b in fam.BUILDS),
)
READY_WINDOW_S = 1800.0
REFUSED = {
    "logprobs": "logprobs: not supported by the DeepSeek-V4.1-Flash-1214 engine",
    "logit_bias": "logit_bias: not supported by the DeepSeek-V4.1-Flash-1214 engine",
}
NO_IMAGES_REPLY = "this DeepSeek-V4.1-Flash-1214 server was started without --mmproj, so it cannot read images"

_DSV41_MODEL_RE = re.compile(r"(?:deepseek[-_]?v4[._]?1[-_]?flash.*)\.gguf$", re.I)


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower().replace("tundra-", "strata-", 1)


def is_dsv41(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    arch = str(cfg.get("arch") or "").strip().lower()
    if arch in ("deepseek41", "deepseek4", "deepseek-v4.1-flash"):
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_dsv41_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_dsv41_model_path(path) -> bool:
    name = _base(path)
    if fam.is_companion_path(name):
        return False
    if _DSV41_MODEL_RE.fullmatch(name):
        return True
    if name in fam.SHORT_GSQ_FILENAMES:
        parent = Path(str(path or "")).parent.name.lower()
        return any(tok in parent for tok in ("deepseek", "dsv41", "ds4"))
    return False


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--pack"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def _strip_flag_pair(args: list[str], *flags: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in flags:
            i += 2 if (i + 1 < len(args) and not str(args[i + 1]).startswith("--")) else 1
            continue
        out.append(args[i])
        i += 1
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Build the clean CLI argument list for `strata-dsv41` from a run config + user overrides."""
    from strata_control import user_args

    args = [str(x) for x in (cfg.get("args") or [])]
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)

    mpath = model_path(cfg)

    # Auto-wire --engram if config specifies dsv41_engram or a local Engram sidecar sits beside --model
    if "--engram" not in args:
        eg = cfg.get(fam.ENGRAM_CONFIG_KEY)
        if not eg and mpath is not None:
            found, _fmt = fam.engram_sidecar(mpath)
            eg = str(found) if found else None
        if eg:
            args += ["--engram", str(eg)]

    # DSpark-3 MoE drafter: honor explicit off, else wire dsv41_dspark / auto-discovered dspark.gguf
    if cfg.get("mtp") is False or cfg.get("drafting") == "off":
        args = _strip_flag_pair(args, "--dspark-gguf", "--dspark")
        args += ["--dspark", "off"]
    elif "--dspark-gguf" not in args and "--dspark" not in args:
        ds = cfg.get(fam.DSPARK_CONFIG_KEY)
        if not ds and mpath is not None:
            found_ds = fam.dspark_sidecar(mpath)
            ds = str(found_ds) if found_ds else None
        if ds:
            args += ["--dspark-gguf", str(ds)]

    # --parallel <n>: several requests at once (READY ... multi=<n>): the engine takes 1..8 conversations
    par = cfg.get("parallel")
    if isinstance(par, int) and not isinstance(par, bool) and par > 1 and "--parallel" not in args:
        args += ["--parallel", str(min(par, fam.PARALLEL_MAX))]
    # Vision: honor explicit off, else wire --mmproj + --vision-mode cpu|gpu
    if cfg.get("ui_vision_enabled") is False:
        args = _strip_flag_pair(args, "--mmproj", "--vision-mode", "--vision")
        args = [a for a in args if a not in ("--vision-resident", "--vision-lazy")]
        args += ["--vision", "off"]
    else:
        mm = cfg.get(fam.VISION_CONFIG_KEY)
        if mm and "--mmproj" not in args:
            args += ["--mmproj", str(mm)]
        elif "--mmproj" not in args and mpath is not None:
            found_mm = fam.mmproj_sidecar(mpath)
            if found_mm:
                args += ["--mmproj", str(found_mm)]
        vdev = cfg.get(fam.VISION_DEVICE_KEY)
        if vdev in ("cpu", "gpu") and "--mmproj" in args and "--vision-mode" not in args:
            args += ["--vision-mode", vdev]
            if vdev == "gpu" and "--vision-resident" not in args:
                args += ["--vision-resident"]

    # #11095 / #11110: strata-dsv41 rejects --prompt-cache-spread as an unknown option; strip it from saved configs too.
    args = [a for a in args if a != "--prompt-cache-spread"]

    return args


def refuse(engine, req: dict) -> None:
    if getattr(engine, "dsv41_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids = {fam.EOS_ID}
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def default_effort(cfg: dict | None) -> str:
    word = (cfg or {}).get("reasoning_effort")
    return fam.reasoning_level(word)


# Restore-point hints for strata-dsv41 (matching engine/src/dsv41/ds4_marks.hpp and ds4_main.cpp).
RESTORE_LEAST = 1024
RESTORE_POINTS_DEFAULT = 4
RESTORE_TAIL_DEFAULT = 512
RESTORE_POINTS_MAX = 16
USER_TURN_TEXT = "<｜User｜>"
SYSTEM_TURN_TEXT = "<｜System｜>"


def _read_whole_env(env, names: tuple[str, ...], default: int) -> int:
    for name in names:
        if name in env:
            try:
                return max(0, int(str(env[name]).strip()))
            except ValueError:
                return default
    return default


def restore_point_settings(env=None) -> tuple[bool, int, int]:
    """Return (enabled, tail, cap) from STRATA_DS4_RESTORE_POINTS / STRATA_DS4_RESTORE_TAIL.

    Falls back to DS4_RESTORE_POINTS / DS4_RESTORE_TAIL. Cap is clamped to RESTORE_POINTS_MAX (16).
    """
    env = os.environ if env is None else env
    cap = _read_whole_env(env, ("STRATA_DS4_RESTORE_POINTS", "DS4_RESTORE_POINTS"), RESTORE_POINTS_DEFAULT)
    tail = _read_whole_env(env, ("STRATA_DS4_RESTORE_TAIL", "DS4_RESTORE_TAIL"), RESTORE_TAIL_DEFAULT)
    return cap > 0, tail, min(cap, RESTORE_POINTS_MAX)


def special_ids(tokenizer) -> tuple[int | None, int | None]:
    """Return (user_id, system_id) for DeepSeek turn boundary markers, or None when absent."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return None, None
    out: list[int | None] = []
    for text in (USER_TURN_TEXT, SYSTEM_TURN_TEXT):
        try:
            got = tokenizer.encode(text, parse_special=True)
        except Exception:
            got = []
        out.append(int(got[0]) if len(got) == 1 else None)
    return out[0], out[1]


def restore_points(
    ids,
    user_id: int | None,
    system_id: int | None = None,
    tail: int = RESTORE_TAIL_DEFAULT,
    least: int = RESTORE_LEAST,
    cap: int = RESTORE_POINTS_DEFAULT,
) -> dict:
    """Compute DeepSeek restore points -> {"marks": [pos, ...], "tail": pos, "shared": pos}.

    Any key may be omitted; returns {} when no points apply.
    """
    if user_id is None or len(ids) < 2:
        return {}
    cap = min(max(0, int(cap)), RESTORE_POINTS_MAX)
    if cap <= 0:
        return {}
    n = len(ids)
    limit = n - 1
    first = last = None
    for i, t in enumerate(ids):
        if i >= limit:
            break
        if t == user_id:
            first = i if first is None else first
            last = i
        elif system_id is not None and t == system_id and first is not None:
            last = i
    marks: list[int] = []
    out: dict = {}
    if first is not None and least <= first < limit:
        out["shared"] = first
    if last is not None and least <= last < limit and last != first:
        marks.append(last)
    t_pos = n - tail
    if tail > 0 and least <= t_pos < limit and (last is None or t_pos > last):
        out["tail"] = t_pos
    end = n - tail if tail > 0 else n
    used = len(marks) + (1 if "tail" in out else 0) + (1 if "shared" in out else 0)
    spread = max(0, cap - used)
    if spread > 0 and end - least >= 2 * least:
        for j in range(1, spread + 1):
            q = least + (end - least) * j // (spread + 1)
            if least <= q < min(end, limit) and q not in marks and q != out.get("shared"):
                marks.append(q)
    if marks:
        out["marks"] = sorted(marks)
    return out


def _pos_int(v) -> int | None:
    if isinstance(v, int) and not isinstance(v, bool) and v > 0:
        return v
    return None


def has_explicit_pin(sampling: dict | None) -> bool:
    """True when the request carries an explicit strata_prefix token count (emits pin=N)."""
    if not isinstance(sampling, dict):
        return False
    prefix = sampling.get("strata_prefix")
    return isinstance(prefix, dict) and _pos_int(prefix.get("tokens")) is not None


def with_restore_points(
    ids,
    sampling: dict | None,
    turn_ids: tuple[int | None, int | None] | None,
    env=None,
) -> dict:
    """Return a sampling dict stripped of untrusted _dsv41_restore and populated for dsv41.

    Omits inferred shared when an explicit strata_prefix (pin=N) is present so explicit flags win.
    """
    base = {k: v for k, v in (sampling or {}).items() if k != "_dsv41_restore"}
    if not isinstance(ids, list) or not turn_ids:
        return base
    user_id, system_id = turn_ids
    r_on, r_tail, r_cap = restore_point_settings(env)
    if not r_on:
        return base
    pts = restore_points(ids, user_id, system_id, r_tail, RESTORE_LEAST, r_cap)
    if has_explicit_pin(base):
        pts.pop("shared", None)
    if pts:
        base["_dsv41_restore"] = pts
    return base


def restore_keys(pts: dict | None, *, has_pin: bool = False) -> str:
    """Format restore-point dict as GEN key fragments (marks=, tail=, shared=).

    When has_pin is True, omits shared= so an explicit pin=N is never overridden.
    """
    if not isinstance(pts, dict) or not pts:
        return ""
    keys = ""
    raw_marks = pts.get("marks")
    if isinstance(raw_marks, (list, tuple)):
        seen: set[int] = set()
        clean: list[int] = []
        for item in raw_marks:
            n = _pos_int(item)
            if n is not None and n not in seen:
                seen.add(n)
                clean.append(n)
        if clean:
            clean.sort()
            keys += " marks=" + ",".join(str(n) for n in clean[:RESTORE_POINTS_MAX])
    tail = _pos_int(pts.get("tail"))
    if tail is not None:
        keys += f" tail={tail}"
    shared = None if has_pin else _pos_int(pts.get("shared"))
    if shared is not None:
        keys += f" shared={shared}"
    return keys
