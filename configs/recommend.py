# SPDX-License-Identifier: MIT
"""Pick models and settings that fit a computer. Standard library only.

    python configs/recommend.py                          advice for this computer
    python configs/recommend.py --mock-hardware FILE     advice for the computer in FILE.json
    python configs/recommend.py --json                   the same advice for a script or a GUI

The models, their weights, commands and measured speeds are data: configs/catalog.json. This
file only decides what fits and in which order to offer it.

Rules it keeps:
  - When several packs of one model fit, ISTA-DASLab comes first, then Unsloth, then Gyro.
  - Every download asks for the image file too, so the model can always read pictures.
  - A speed is shown as measured only when the docs measured this very setup on this kind of
    card. Everything else is labelled "estimated / not measured" and names the nearest run.

The ranked tiers (best overall, fastest for code, and so on) follow the idea of ODS by
Osmantic (Apache-2.0) and QEngine by Krzysztof Jagus (MIT). This file uses no code of either.
Their terms are in notices/ODS-OSMANTIC-APACHE-2.0.txt and notices/QENGINE-BPX03-MIT.txt.
"""
import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hardware_probe  # noqa: E402

CATALOG = HERE / "catalog.json"
NOT_MEASURED = "estimated / not measured"
MEASURED = "measured"
GB_PER_GIB = 1.073741824
#: A card with this much VRAM counts as a 24 GB card (an RTX 3090 reports 24,576 MiB).
BIG_CARD_MIB = 24000
#: Free VRAM kept on top of a setup's measured peak before it counts as fitting next to a desktop.
DESKTOP_MARGIN_MIB = 256
#: Under this much RAM the wizard warns whatever the model.
LOW_RAM_GIB = 24
TIERS = (
    ("best_overall", "Best overall", "The fastest general chat that fits, with the weights the docs recommend."),
    ("fastest_coding", "Fastest for code", "The highest measured speed on code."),
    ("biggest_model", "Biggest model", "The largest weights this computer can run."),
    ("longest_context", "Longest context", "The best speed after a filled prompt of 200,000 tokens or more."),
    ("multi_agent", "Several chats at once", "For agents and helpers that talk to the model at the same time."),
    ("desktop_friendly", "Fits next to your desktop", "The 12 GiB setups that fit into the VRAM that is free right now."),
)


def load_catalog(path=None):
    with open(path or CATALOG, encoding="utf-8") as file:
        return json.load(file)


def gib(gb):
    return gb / GB_PER_GIB


def _mib_text(mib):
    return "{:,} MiB".format(int(mib))


def usable_cards(hw, only=None):
    """The cards Tundra can use, best first: not driving a display, most free VRAM, lowest number.
    Cards of one CUDA target only, the target with the most cards."""
    cards = [c for c in hw["gpus"] if c.get("arch") in hardware_probe.SUPPORTED_ARCHS]
    if only is not None:
        cards = [c for c in cards if c["index"] in only]
    groups = {}
    for card in cards:
        groups.setdefault(card["arch"], []).append(card)
    if not groups:
        return []
    arch = max(groups, key=lambda a: (len(groups[a]), a == "sm_86"))
    return sorted(groups[arch], key=lambda c: (bool(c.get("display")), -c["free_mib"], c["index"]))


def pick_cards(option, cards, count):
    """`count` cards that can hold the option, as a list sorted by number, or None."""
    low, high = option["min_vram_mib"], option.get("max_vram_mib")
    fit = [c for c in cards if c["total_mib"] >= low and (high is None or c["total_mib"] <= high)]
    if len(fit) < count:
        return None
    return sorted(fit[:count], key=lambda c: c["index"])


def ram_need(option, chosen):
    """(GiB of RAM the setup wants, "measured" or "estimated")."""
    ram = option.get("ram") or {}
    if ram.get("measured_gib") is not None:
        return ram["measured_gib"], MEASURED
    resident = gib(ram.get("fixed_gb", 0))
    beyond = gib(ram.get("offload_gb", 0) or 0)
    if beyond:
        room = ram.get("vram_for_weights_gib")
        if room is None:        # what the cards hold after the chat memory, the drafter and the image reader
            room = sum(max(0.0, c["total_mib"] / 1024 - 3.0) for c in chosen)
        beyond = max(0.0, beyond - room)
    return int(math.ceil(resident + beyond + 6)), "estimated"


def _metrics(option, rows):
    """The numbers the tiers sort by, from the measurement rows that match the chosen cards."""
    best = {"general": 0.0, "code": 0.0, "long": 0.0, "filled": 0}
    for row in rows:
        for key in best:
            best[key] = max(best[key], row.get(key) or 0)
    return best


def speed(option, hw, chosen, changed=()):
    """How far the published numbers apply to this computer."""
    count = len(chosen)
    kind = "24g" if min(c["total_mib"] for c in chosen) >= BIG_CARD_MIB else "12g-budget"
    rows = [r for r in option.get("measured") or [] if r["cards"] == count]
    rows = [r for r in rows if r["class"] == kind] or rows
    if not rows:
        return {"status": NOT_MEASURED, "why": ["this setup has no published measurement"],
                "runs": [], "reference": option.get("reference", ""), "metrics": _metrics(option, [])}
    why = []
    names = sorted({c["name"] for c in chosen})
    is_3090 = all("RTX 3090" in name and "Ti" not in name for name in names)
    budget = all(r["class"] == "12g-budget" for r in rows)
    if budget and kind != "24g":
        why.append("measured on an RTX 3090 held to a 12 GiB budget, a physical 12 GB card has not been tested")
    elif not is_3090:
        why.append("measured on RTX 3090 cards, not on " + " or ".join(names))
    if hw["os"]["name"] != "Linux":
        why.append("measured on Linux, not on " + hw["os"]["name"])
    elif hw["os"].get("wsl"):
        why.append("measured on native Linux, not inside WSL")
    if option.get("parallel") == "tp" and hw["p2p"]["status"] != "yes":
        why.append("direct card-to-card access could not be confirmed, and tensor parallel uses it")
    why.extend(changed)
    return {"status": NOT_MEASURED if why else MEASURED, "why": why,
            "runs": [{"text": r["text"], "where": r["where"],
                      "note": "on a 24 GB card held to a 12 GiB budget" if r["class"] == "12g-budget" else ""} for r in rows],
            "reference": option.get("reference", ""), "metrics": _metrics(option, rows)}


def _quote(word, windows):
    if windows:
        return '"%s"' % word if (" " in word or "*" in word) else word
    return shlex.quote(word) if not word.replace("/", "").replace("-", "").replace(".", "").replace("_", "").replace(
        ":", "").replace("=", "").replace(",", "").isalnum() else word


def download_commands(option):
    """The exact `hf download` lines, as lists of words."""
    lines = []
    for part in option["download"]:
        words = ["hf", "download", part["repo"], *part.get("files", [])]
        for pattern in part.get("include", []):
            words += ["--include", pattern]
        lines.append(words + ["--local-dir", part["local_dir"]])
    return lines


def show(words, windows=False):
    """One command line as text. Patterns are quoted as the README quotes them."""
    out = []
    for position, word in enumerate(words):
        if position and words[position - 1] == "--include":
            out.append('"%s"' % word)
        elif word == ">":
            out.append(word)
        else:
            out.append(_quote(word, windows))
    return " ".join(out)


def build_commands(option, chosen, hw, serve_flags):
    """Everything to type, in order, plus the edits the wizard makes to the profile."""
    windows = hw["os"]["name"] == "Windows"
    sep = "\\" if windows else "/"
    indices = [c["index"] for c in chosen]
    several = len([c for c in hw["gpus"]]) > 1
    default_order = indices == list(range(len(indices)))
    setup = option["setup"]
    edits = dict(option.get("profile_edits") or {})
    prefix = []
    if setup["tool"] == "prepare":
        words = ["python", "configs" + sep + "prepare.py", setup["name"], *setup.get("args", [])]
        if several and (len(indices) > 1 or not default_order or option.get("layer_split")):
            edits["set"] = dict(edits.get("set") or {}, gpu=indices)
    else:
        words = ["python", "configs" + sep + "launch.py", str(len(indices)), *setup.get("args", []),
                 "--print-config", ">", option["profile"]]
        if not default_order:
            prefix = ["CUDA_VISIBLE_DEVICES=" + ",".join(str(i) for i in indices)]
    setup_text = show(words, windows)
    if prefix:
        setup_text = ("set %s && %s" if windows else "%s %s") % (prefix[0], setup_text)
    edit_text = []
    if edits.get("set"):
        for key, value in edits["set"].items():
            edit_text.append('set "%s": %s in %s' % (key, json.dumps(value), option["profile"]))
    if edits.get("args_append"):
        edit_text.append('add %s to "args" in %s' % (", ".join('"%s"' % w for w in edits["args_append"]), option["profile"]))
    for flag, value in (edits.get("args_set") or {}).items():
        edit_text.append('set "%s" to "%s" in "args" in %s' % (flag, value, option["profile"]))
    serve = ["bin" + sep + ("tundra.cmd" if windows else "tundra"), "serve", "--config", option["profile"], *serve_flags]
    system = hw["os"]["name"]
    return {
        "pre": list((option.get("pre") or {}).get(system, [])),
        "download": [show(line, windows) for line in download_commands(option)],
        "download_argv": download_commands(option),
        "setup": setup_text,
        "setup_argv": [w for w in words if w != ">"][:-1] if setup["tool"] == "launch" else words,
        "setup_env": {"CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in indices)} if prefix else {},
        "setup_tool": setup["tool"],
        "profile_edits": edits, "profile_edit_text": edit_text,
        "serve": show(serve, windows), "serve_argv": serve,
    }


def apply_profile_edits(config, edits):
    """The profile after the wizard's edits. `config` itself is not changed."""
    out = dict(config)
    args = list(out.get("args") or [])
    for key, value in (edits.get("set") or {}).items():
        out[key] = value
    for flag, value in (edits.get("args_set") or {}).items():
        if flag in args and args.index(flag) + 1 < len(args):
            args[args.index(flag) + 1] = value
        else:
            args += [flag, value]
    extra = list(edits.get("args_append") or [])
    if extra and extra[0] in args:
        position = args.index(extra[0])
        args[position:position + len(extra)] = extra
    else:
        args += extra
    out["args"] = args
    return out


def _with_flag(flags, name, value):
    """`flags` with `name value` set once."""
    out = list(flags)
    if name in out:
        out[out.index(name) + 1] = value
    else:
        out += [name, value]
    return out


def evaluate(family, option, hw, cards, sources, context=None, kv=None, extra_serve=()):
    """One option on this computer: a plan, or a reason why it is not offered."""
    def no(reason):
        return {"id": option["id"], "family": family["id"], "offered": False, "reason": reason}

    system = hw["os"]["name"]
    if system in family.get("blocked_os", []):
        return no(family["requires"][system])
    if system not in option.get("os", ["Linux", "Windows"]):
        return no("Measured and supported on %s only." % " and ".join(option["os"]))
    if cards and cards[0]["arch"] not in option.get("archs", list(hardware_probe.SUPPORTED_ARCHS)):
        return no("Its fast runner is built for sm_86 cards only.")
    counts = [n for n in option["cards"] if n <= len(cards)]
    chosen = None
    for count in sorted(counts, reverse=True):
        chosen = pick_cards(option, cards, count)
        if chosen:
            break
    if not chosen:
        need = min(option["cards"])
        size = "%d GB" % round(option["min_vram_mib"] / 1000) if option["min_vram_mib"] >= BIG_CARD_MIB \
            else _mib_text(option["min_vram_mib"])
        if option.get("max_vram_mib") and any(c["total_mib"] > option["max_vram_mib"] for c in cards):
            return no("Meant for cards under 12 GB. A measured setup fits this card.")
        return no("Needs %s with at least %s of VRAM." % ("one card" if need == 1 else "%d cards" % need, size))
    if option.get("parallel") == "tp" and hw["p2p"]["status"] in ("no", "some"):
        pairs = hw["p2p"].get("pairs") or {}
        idx = [c["index"] for c in chosen]
        blocked = [k for k, ok in pairs.items() if not ok and all(int(i) in idx for i in k.split("-"))]
        if blocked or not pairs:
            return no("Tensor parallel copies data straight from card to card, and nvidia-smi says your cards "
                      "cannot do that (P2P is off). Read from the source, not tested.")
    warnings = []
    need_mib = option["min_vram_mib"]
    peak = option.get("peak_mib")
    # A measured peak is compared with the free VRAM. Without one, 2 GiB in use is worth a word.
    tight = [c for c in chosen if (c["free_mib"] < peak if peak else c["total_mib"] - c["free_mib"] > 2048)]
    for card in tight:
        warnings.append("GPU %d has %s free right now. %s Close other GPU programs first."
                        % (card["index"], _mib_text(card["free_mib"]),
                           "This setup peaked at %s." % _mib_text(peak) if peak
                           else "The peak VRAM of this setup was not recorded."))
    need_ram, basis = ram_need(option, chosen)
    total_ram = hw["ram"].get("total_gib")
    ram_status = "unknown"
    if total_ram is not None:
        ram_status = "ok"
        if total_ram < need_ram:
            if basis == MEASURED or total_ram < 0.6 * need_ram:
                return no("Needs about %d GiB of RAM (%s). This computer has %.0f GiB." % (need_ram, basis, total_ram))
            ram_status = "short"
            warnings.append("RAM is short: about %d GiB wanted (estimated), %.0f GiB installed. Weights that do not fit "
                            "are read from the drive, so expect it to be slower than the published speed."
                            % (need_ram, total_ram))
        elif (hw["ram"].get("available_gib") or total_ram) < need_ram:
            warnings.append("Only %.0f GiB of RAM is available right now, and this setup wants about %d GiB (%s). "
                            "Close other programs first." % (hw["ram"]["available_gib"], need_ram, basis))
    disk = option.get("disk") or {}
    need_disk = gib(option["download_gb"] + disk.get("setup_extra_gb", 0))
    free_disk = hw["disk"].get("free_gib")
    disk_status = "unknown" if free_disk is None else "ok" if free_disk >= need_disk else "short"
    if disk_status == "short":
        warnings.append("Not enough free disk space: about %.0f GiB needed, %.0f GiB free in %s."
                        % (need_disk, free_disk, hw["disk"]["path"]))
    kind = hw["disk"]["type"]
    if kind == "hdd":
        warnings.append("The models folder is on a hard disk. Loading will be slow%s. Use an SSD or NVMe drive."
                        % (", and this model reads weights from the drive while it writes" if disk.get("fast") else ""))
    elif disk.get("fast") == "nvme" and kind == "sata-ssd":
        warnings.append("This model reads weights from the drive while it writes. Your models folder is on a SATA SSD, "
                        "so expect lower speed than on NVMe.")
    elif disk.get("fast") and kind == "unknown":
        warnings.append("This model reads weights from the drive while it writes. The drive type could not be read. "
                        "Use an SSD or NVMe drive.")
    serve = list(option.get("serve") or []) + list(extra_serve)
    changed = []
    if context:
        serve = _with_flag(serve, "--max-context", str(context))
        changed.append("you changed the context window")
    if kv:
        serve = _with_flag(serve, "--kv-type", kv)
        changed.append("you changed the KV format")
    if extra_serve:
        changed.append("multi-chat speeds are not published")
    if ram_status == "short":
        changed.append("this computer has less RAM than the setup wants")
    if disk.get("fast") == "nvme" and kind in ("sata-ssd", "hdd"):
        changed.append("the weights sit on a slower drive than NVMe")
    result = speed(option, hw, chosen, changed)
    if option.get("experimental"):
        warnings.append("Experimental: nothing was measured on a card this small.")
    system_note = (family.get("requires") or {}).get(system) or (family.get("os_notes") or {}).get(system)
    source = sources[option["source"]]
    return {
        "id": option["id"], "family": family["id"], "family_name": family["name"], "offered": True,
        "label": option["label"], "summary": family["summary"], "card": family["card"],
        "source": option["source"], "source_label": source["label"], "source_rank": source["rank"],
        "quant": option["quant"], "experimental": bool(option.get("experimental")),
        "gpus": [c["index"] for c in chosen], "fit": "tight" if tight else "fits",
        "vram": {"need_mib_per_card": need_mib, "peak_mib": peak, "card_mib": min(c["total_mib"] for c in chosen),
                 "free_mib": min(c["free_mib"] for c in chosen)},
        "ram": {"need_gib": need_ram, "basis": basis, "status": ram_status, "text": (option.get("ram") or {}).get("text", "")},
        "disk": {"download_gb": option["download_gb"], "need_gib": round(need_disk, 1), "free_gib": free_disk,
                 "status": disk_status, "text": disk.get("text", ""),
                 "extra": "estimated" if disk.get("setup_extra_gb") else ""},
        "weights_gb": option["weights_gb"], "context": context or option["context"], "kv": kv or option["kv"],
        "drafter": option["drafter"], "vision": option["vision"], "vision_files": option["vision_files"],
        "offload": option["offload"], "parallel": option["parallel"],
        "flags": " ".join(serve) if serve else "none, the profile's defaults",
        "speed": result, "commands": build_commands(option, chosen, hw, serve), "profile": option["profile"],
        "batching": family["batching"], "system_note": system_note or "",
        "warnings": warnings, "notes": list(option.get("notes") or []),
    }


def _status_rank(plan):
    result = plan["speed"]
    return 0 if result["status"] == MEASURED else 1 if result["runs"] else 2


def _family_best(plans, key):
    best = {}
    for plan in plans:
        current = best.get(plan["family"])
        if current is None or key(plan) < key(current):
            best[plan["family"]] = plan
    return list(best.values())


def _overall_key(plan):
    return (plan["experimental"], plan["source_rank"], -plan["vram"]["need_mib_per_card"], -len(plan["gpus"]), plan["order"])


def rank_tiers(plans, hw, catalog, evaluate_extra):
    """The named tiers. Each holds the best family's setup and up to two other families."""
    metric = lambda plan, name: plan["speed"]["metrics"][name]     # noqa: E731
    tiers = []
    solid = [p for p in plans if not p["experimental"]] or plans

    def add(name, title, why, ranked, empty=""):
        ranked = list(ranked)
        tiers.append({"tier": name, "title": title, "why": why, "pick": ranked[0] if ranked else None,
                      "alternatives": [p["id"] for p in ranked[1:3]], "empty": "" if ranked else empty})

    for name, title, why in TIERS:
        if name == "best_overall":
            picks = _family_best(solid, _overall_key)
            add(name, title, why, sorted(picks, key=lambda p: (_status_rank(p), -metric(p, "general"), p["order"])))
        elif name == "fastest_coding":
            picks = _family_best(solid, lambda p: (-metric(p, "code"), p["source_rank"], p["order"]))
            picks = [p for p in picks if metric(p, "code")]
            add(name, title, why, sorted(picks, key=lambda p: (_status_rank(p), -metric(p, "code"), p["order"])),
                "No setup that fits has a published code speed.")
        elif name == "biggest_model":
            picks = _family_best(solid, lambda p: (_status_rank(p) == 2, -p["weights_gb"], p["source_rank"], -len(p["gpus"]), p["order"]))
            add(name, title, why, sorted(picks, key=lambda p: (_status_rank(p) == 2, -p["weights_gb"], p["order"])))
        elif name == "longest_context":
            picks = [p for p in solid if metric(p, "filled") >= 200000]
            picks = _family_best(picks, lambda p: (-metric(p, "long"), p["source_rank"], p["order"]))
            add(name, title, why, sorted(picks, key=lambda p: (_status_rank(p), -metric(p, "long"), p["order"])),
                "No setup that fits was measured with a filled prompt of 200,000 tokens or more.")
        elif name == "multi_agent":
            states = {"verified": 0, "unmeasured": 1}
            picks = [p for p in _family_best(solid, _overall_key) if p["batching"]["state"] in states]
            picks = sorted(picks, key=lambda p: (states[p["batching"]["state"]], -metric(p, "general"), p["order"]))
            add(name, title, why, [evaluate_extra(p) for p in picks],
                "No model that fits this computer serves several chats at once yet.")
        elif name == "desktop_friendly":
            picks = [p for p in solid if p["vram"]["need_mib_per_card"] < BIG_CARD_MIB and len(p["gpus"]) == 1
                     and p["vram"]["free_mib"] >= (p["vram"]["peak_mib"] or p["vram"]["need_mib_per_card"]) + DESKTOP_MARGIN_MIB]
            picks = _family_best(picks, lambda p: (-metric(p, "general"), p["source_rank"], p["order"]))
            free = max((c["free_mib"] for c in hw["gpus"]), default=0)
            add(name, title, why, sorted(picks, key=lambda p: (_status_rank(p), -metric(p, "general"), p["order"])),
                "No measured setup fits into the %s that are free right now with room to spare. Close GPU programs, "
                "or plug the display into another card or the motherboard." % _mib_text(free))
    return tiers


def general_warnings(hw, cards):
    notes = list(hw.get("warnings") or [])
    total = hw["ram"].get("total_gib")
    if total is not None and total < LOW_RAM_GIB:
        notes.append("This computer has %.0f GiB of RAM. Tundra's measurements were made with 512 GiB. Models that "
                     "keep weights in RAM will be slow or will not start." % total)
    kind = hw["disk"]["type"]
    if kind == "sata-ssd":
        notes.append("The models folder is on a SATA SSD. That is fine for models that sit in VRAM. Models that read "
                     "weights from the drive while they write are faster on NVMe.")
    for card in cards:
        if card.get("display") and (card.get("desktop_mib") or 0) > 0:
            notes.append("GPU %d drives your display and the desktop holds %s of its VRAM. The 12 GiB setups were "
                         "measured with all of the memory free." % (card["index"], _mib_text(card["desktop_mib"])))
    if len(cards) > 1 and hw["p2p"]["status"] in ("no", "some"):
        notes.append("Your cards cannot exchange data directly (P2P is off). Tensor parallel setups are left out. "
                     "Expert parallel and layer splits are offered where a model has them.")
    if len(cards) > 1 and hw["p2p"]["status"] == "unknown":
        notes.append("Could not read whether your cards can exchange data directly (P2P). Tensor parallel uses it.")
    if len(cards) == 3:
        notes.append("Tensor and expert parallel run on one, two or four cards. With three cards those setups use two.")
    if cards and len({c["total_mib"] for c in cards}) > 1:
        notes.append("Your cards have different amounts of VRAM. Multi-card setups are not measured on mixed cards.")
    return notes


def plan(hw, catalog=None, model=None, option=None, gpus=None, context=None, kv=None):
    """Everything the wizard shows: the usable cards, the tiers, every setup that fits and what does not.
    `model` keeps one family (its id or name), `option` one setup id. ValueError names a wrong one."""
    catalog = catalog or load_catalog()
    sources = catalog["sources"]
    cards = usable_cards(hw, gpus)
    families = catalog["families"]
    if model:
        key = model.lower().replace("_", "-")
        families = [f for f in families if key in (f["id"], f["name"].lower()) or key in f["name"].lower()]
        if not families:
            raise ValueError("unknown model '%s'. Known models: %s" % (model, ", ".join(
                "%s (%s)" % (f["name"], f["id"]) for f in catalog["families"])))
    known = [o["id"] for f in catalog["families"] for o in f["options"]]
    if option and option not in known:
        raise ValueError("unknown setup '%s'. Known setups: %s" % (option, ", ".join(known)))
    plans, refused, order = [], [], 0
    by_id = {}
    for family in families:
        for item in family["options"]:
            order += 1
            by_id[item["id"]] = (family, item)
            if option and item["id"] != option:
                continue
            if not cards:
                refused.append({"id": item["id"], "family": family["id"], "offered": False,
                                "reason": "No supported NVIDIA card was found."})
                continue
            result = evaluate(family, item, hw, cards, sources, context, kv)
            result["order"] = order
            (plans if result["offered"] else refused).append(result)

    def with_slots(found):
        family, item = by_id[found["id"]]
        more = evaluate(family, item, hw, cards, sources, context, kv, extra_serve=family["batching"].get("serve", ()))
        more["order"] = found["order"]
        return more

    tiers = rank_tiers(plans, hw, catalog, with_slots) if plans else []
    names = {f["id"]: f["name"] for f in catalog["families"]}
    offered = {p["family"] for p in plans}
    missing = []
    for family in families:
        if family["id"] not in offered:
            reasons = [r["reason"] for r in refused if r["family"] == family["id"]]
            missing.append({"family": family["id"], "name": names[family["id"]], "reason": reasons[0] if reasons else ""})
    top = next((t["pick"] for t in tiers if t["pick"]), None)
    if top is None and plans:
        top = sorted(plans, key=_overall_key)[0]
    return {
        "schema": 1, "catalog_checked": catalog["checked"],
        "cards": [c["index"] for c in sorted(cards, key=lambda c: c["index"])],
        "warnings": general_warnings(hw, cards),
        "recommended": top["id"] if top else None,
        "recommended_experimental": bool(top and top["experimental"]),
        "tiers": tiers, "options": sorted(plans, key=lambda p: p["order"]), "not_offered": missing,
        "refused": refused,
        "source_order": [sources[k]["label"] for k in sorted(sources, key=lambda k: sources[k]["rank"])],
    }


def find(result, option_id):
    """The plan of one setup from plan()'s result, with its multi-chat form when a tier holds it."""
    for tier in result["tiers"]:
        if tier["pick"] and tier["pick"]["id"] == option_id and tier["tier"] != "multi_agent":
            return tier["pick"]
    return next((p for p in result["options"] if p["id"] == option_id), None)


def _wrap(text, indent, width=96):
    words, lines, line = text.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width - indent:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        lines.append(line)
    return [" " * indent + chunk for chunk in lines]


def describe(found, number=None, brief=False):
    """One setup in plain lines."""
    head = "%s%s: %s" % ("%d. " % number if number else "", found["family_name"], found["label"])
    lines = [head]
    result = found["speed"]
    lines.append("     Speed    %s" % result["status"])
    if result["why"]:
        lines += _wrap("Why: " + "; ".join(result["why"]) + ".", 14)
    for run in result["runs"][:1 if brief else None]:
        note = (" (" + run["note"] + ")") if run["note"] else ""
        lines += _wrap(("Published run%s: " % note if result["status"] == MEASURED else "Nearest published run%s: " % note)
                       + run["text"] + " [" + run["where"] + "]", 14)
    if not result["runs"] and result["reference"]:
        lines += _wrap(result["reference"], 14)
    vram = found["vram"]
    lines.append("     Weights  %s, %s, on GPU %s" % (found["source_label"], found["quant"],
                                                       ", ".join(str(i) for i in found["gpus"])))
    need = "a 24 GB card" if vram["need_mib_per_card"] >= BIG_CARD_MIB else \
        "a 12 GB card" if vram["need_mib_per_card"] > 11000 else "a card under 12 GB"
    if len(found["gpus"]) > 1:
        need = "%d cards with 24 GB each" % len(found["gpus"])
    need += ", measured peak %s" % _mib_text(vram["peak_mib"]) if vram["peak_mib"] else ", peak not recorded"
    lines.append("     VRAM     %s. Yours: %s, %s free" % (need, _mib_text(vram["card_mib"]), _mib_text(vram["free_mib"])))
    ram = found["ram"]
    lines.append("     RAM      about %d GiB (%s)" % (ram["need_gib"], ram["basis"]))
    disk = found["disk"]
    lines.append("     Disk     %.1f GB download%s" % (disk["download_gb"], (
        ", about %.0f GiB with what setup writes (estimated)" % disk["need_gib"]) if disk["extra"] else ""))
    lines.append("     Window   {:,} tokens, KV {}, drafter {}".format(found["context"], found["kv"], found["drafter"]))
    lines.append("     Vision   %s" % found["vision"])
    count = len(found["gpus"])
    cards = {"tp": "tensor parallel (TP) on %d cards" % count, "ep": "expert parallel (EP) on %d cards" % count,
             "layer split": "layers split across %d cards" % count if count > 1 else "one card"}
    lines.append("     Cards    %s. Offload: %s" % (cards.get(found["parallel"], found["parallel"]), found["offload"]))
    lines.append("     Flags    %s" % found["flags"])
    if brief:
        return lines
    if found["system_note"]:
        lines += _wrap("Note: " + found["system_note"], 5)
    for note in found["notes"]:
        lines += _wrap("Note: " + note, 5)
    for text in (ram["text"], disk["text"]):
        if text:
            lines += _wrap("Note: " + text, 5)
    for warning in found["warnings"]:
        lines += _wrap("Warning: " + warning, 5)
    commands = found["commands"]
    lines.append("     Commands")
    for line in commands["pre"] + commands["download"] + [commands["setup"]]:
        lines.append("       " + line)
    for edit in commands["profile_edit_text"]:
        lines.append("       (the wizard then edits the profile: %s)" % edit)
    lines.append("       " + commands["serve"])
    lines.append("     Guide    " + found["card"])
    return lines


def report(result, hw):
    """The whole advice as text."""
    lines = []
    for note in result["warnings"]:
        lines += _wrap("Warning: " + note, 0)
    if result["warnings"]:
        lines.append("")
    if not result["options"]:
        lines.append("Nothing can be recommended for this computer.")
    seen = {}
    number = 0
    for tier in result["tiers"]:
        lines.append("== %s ==" % tier["title"])
        lines += _wrap(tier["why"], 3)
        found = tier["pick"]
        if not found:
            lines += _wrap(tier["empty"], 3)
            lines.append("")
            continue
        key = (found["id"], found["flags"])
        if key in seen:
            lines.append("   Same as option %d: %s, %s." % (seen[key], found["family_name"], found["label"]))
        else:
            number += 1
            seen[key] = number
            lines += describe(found, number)
        if tier["tier"] == "multi_agent":
            lines += _wrap("Note: " + found["batching"]["text"], 5)
        names = {p["id"]: p for p in result["options"]}
        others = ["%s (%s)" % (names[i]["family_name"], i) for i in tier["alternatives"] if i in names]
        if others:
            lines += _wrap("Also good here: " + ", ".join(others) + ".", 3)
        lines.append("")
    for missing in result["not_offered"]:
        lines += _wrap("Not on this computer: %s. %s" % (missing["name"], missing["reason"]), 0)
    if result["options"]:
        if result["not_offered"]:
            lines.append("")
        lines += _wrap("All %d setups that fit: %s." % (len(result["options"]),
                                                       ", ".join(p["id"] for p in result["options"])), 0)
        lines += _wrap("Weights order when several packs of one model fit: " + ", then ".join(result["source_order"]) + ".", 0)
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recommend Tundra models and settings for a computer. Nothing is changed.")
    parser.add_argument("--json", action="store_true", help="print the advice as JSON")
    parser.add_argument("--mock-hardware", metavar="FILE", help="advise for the computer in FILE.json, not this one")
    parser.add_argument("--model", help="one model only, for example qwen4 or Hy4.1-Flash")
    parser.add_argument("--models-dir", default="models", help="the folder the models go to (default: models)")
    args = parser.parse_args(argv)
    try:
        hw = hardware_probe.load(args.mock_hardware) if args.mock_hardware else hardware_probe.probe(models_dir=args.models_dir)
        result = plan(hw, model=args.model)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps({"hardware": hw, "plan": result}, indent=2))
    else:
        print("\n".join(hardware_probe.summary(hw) + [""] + report(result, hw)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
