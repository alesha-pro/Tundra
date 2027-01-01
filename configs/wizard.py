# SPDX-License-Identifier: MIT
"""Set up and start a model on this computer, with questions or without.

    python configs/wizard.py                 look at the computer, offer models, ask, download, start
    python configs/wizard.py --plan          show the computer and the offers, change nothing
    python configs/wizard.py --json          the same as --plan for a script or a GUI
    python configs/wizard.py --yes           take the first offer and go, without questions
    python configs/wizard.py --model qwen4   offers for one model only
    python configs/wizard.py --dry-run       go through the steps and print them, run nothing
    python configs/wizard.py --mock-hardware FILE.json
                                             plan for another computer (nothing is ever run)

On Linux `./start.sh` and on Windows `.\\start.ps1` find Python and run this file.

It uses three things that already exist: the `hf` downloader, configs/prepare.py or
configs/launch.py to write the profile, and `bin/tundra serve` to start it. Press Enter at
any question to take the marked answer. Standard library only.

The flow (show the computer, offer what fits, Enter takes the recommended answer) follows
QEngine by Krzysztof Jagus (MIT) and ODS by Osmantic (Apache-2.0). This file uses no code of either.
Their terms are in notices/ODS-OSMANTIC-APACHE-2.0.txt and notices/QENGINE-BPX03-MIT.txt.
"""
import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hardware_probe  # noqa: E402
import recommend  # noqa: E402

#: The KV formats `bin/tundra serve --kv-type` takes (terminal/modular_flags.py), without auto.
KV_FORMATS = ("fp16", "bf16", "fp8", "q8", "q4")
CONTEXTS = (32768, 65536, 131072, 262144)
OK, USAGE, NOTHING_FITS, MISSING_TOOL, STEP_FAILED = 0, 2, 3, 4, 5


class Quit(Exception):
    """The person typed q."""


def run_command(argv, cwd, env=None, stdout_path=None):
    """Run one step in the foreground. Its exit code."""
    full = dict(os.environ, **(env or {}))
    try:
        if stdout_path:
            with open(stdout_path, "w", encoding="utf-8") as file:
                return subprocess.call(argv, cwd=cwd, env=full, stdout=file)
        return subprocess.call(argv, cwd=cwd, env=full)
    except OSError as error:
        print("Could not start %s: %s" % (argv[0], error), file=sys.stderr)
        return 127


def context_size(text):
    """--context: 32k, 64K, 131072 and the like, in tokens."""
    word = str(text).strip().lower()
    scale = 1024 if word.endswith("k") else 1
    try:
        value = int(float(word.rstrip("k")) * scale)
    except ValueError:
        raise argparse.ArgumentTypeError("a number of tokens is expected, for example 32k or 131072")
    if value < 1024:
        raise argparse.ArgumentTypeError("the context is at least 1024 tokens")
    return value


def gpu_list(text):
    try:
        cards = [int(part) for part in str(text).split(",") if part.strip() != ""]
    except ValueError:
        raise argparse.ArgumentTypeError("card numbers are expected, for example 0 or 0,1")
    if not cards or len(set(cards)) != len(cards):
        raise argparse.ArgumentTypeError("name each card once, for example 0,1")
    return cards


def parser():
    p = argparse.ArgumentParser(prog="wizard", description="Set up and start a Tundra model on this computer.")
    p.add_argument("--plan", action="store_true", help="show the computer and the offers, download and start nothing")
    p.add_argument("--json", action="store_true", help="print the plan as JSON, download and start nothing")
    p.add_argument("--yes", action="store_true", help="take the recommended offer without questions")
    p.add_argument("--dry-run", action="store_true", help="print each step, run nothing")
    p.add_argument("--model", metavar="NAME", help="one model only: qwen4, glimmer, flash, hy41, inkling, nano or dsv41")
    p.add_argument("--option", metavar="ID", help="one setup by its id, as --plan lists them")
    p.add_argument("--kv-type", choices=KV_FORMATS, help="store the chat memory in this format")
    p.add_argument("--context", type=context_size, metavar="TOKENS", help="the window in tokens, for example 64k")
    p.add_argument("--gpus", type=gpu_list, metavar="LIST", help="use only these cards, for example 0,1")
    p.add_argument("--no-serve", action="store_true", help="download and write the profile, do not start the server")
    p.add_argument("--mock-hardware", metavar="FILE", help="plan for the computer in FILE.json. Nothing is run")
    return p


def choose(ask, out, question, rows, default=1, extra=""):
    """Ask for one of `rows` by number. Enter takes `default`. Returns the index, or a letter from `extra`."""
    out(question)
    for number, row in enumerate(rows, 1):
        out("  %s %d. %s" % (">" if number == default else " ", number, row))
    hint = "Choice [Enter = %d%s, q = quit]: " % (default, extra)
    while True:
        answer = ask(hint).strip().lower()
        if answer == "q":
            raise Quit
        if answer == "":
            return default - 1
        if answer.isdigit() and 1 <= int(answer) <= len(rows):
            return int(answer) - 1
        if len(answer) == 1 and answer in extra:
            return answer
        out("Type a number from 1 to %d." % len(rows))


def yes_no(ask, question, default=True):
    answer = ask("%s [%s]: " % (question, "Y/n" if default else "y/N")).strip().lower()
    if answer == "q":
        raise Quit
    return default if answer == "" else answer in ("y", "yes")


def distinct_picks(result):
    """The tier picks, each setup once, with the tiers that chose it."""
    picks = []
    for tier in result["tiers"]:
        found = tier["pick"]
        if not found:
            continue
        for item in picks:
            if item["plan"]["id"] == found["id"] and item["plan"]["flags"] == found["flags"]:
                item["tiers"].append(tier["title"])
                break
        else:
            picks.append({"plan": found, "tiers": [tier["title"]]})
    return picks


def custom(ask, out, hw, args):
    """Choose the model, the setup, the KV format, the window and the cards one by one."""
    result = recommend.plan(hw, gpus=args.gpus)
    families = []
    for found in result["options"]:
        if found["family_name"] not in families:
            families.append(found["family_name"])
    for missing in result["not_offered"]:
        out("  Not on this computer: %s. %s" % (missing["name"], missing["reason"]))
    name = families[choose(ask, out, "Which model?", families)]
    options = [p for p in result["options"] if p["family_name"] == name]
    rows = ["%s  (%s, %.1f GB download, speed %s)" % (p["label"], p["source_label"], p["disk"]["download_gb"],
                                                         p["speed"]["status"]) for p in options]
    picked = options[choose(ask, out, "Which setup?", rows)]
    kv = [None, *KV_FORMATS][choose(ask, out, "How should the chat memory be stored?",
                                    ["as the setup has it (%s)" % picked["kv"], *KV_FORMATS])]
    sizes = [None, *CONTEXTS]
    context = sizes[choose(ask, out, "How long may one conversation get?",
                           ["as the setup has it ({:,} tokens)".format(picked["context"]),
                            *("{:,} tokens".format(size) for size in CONTEXTS)])]
    gpus = args.gpus
    if len(result["cards"]) > 1 and gpus is None:
        typed = ask("Which cards? [Enter = let the wizard choose from %s, or type numbers like 0,1]: "
                    % ",".join(str(i) for i in result["cards"])).strip()
        if typed.lower() == "q":
            raise Quit
        if typed:
            try:
                gpus = gpu_list(typed)
            except argparse.ArgumentTypeError as error:
                out("Keeping the wizard's choice: %s." % error)
    final = recommend.plan(hw, option=picked["id"], gpus=gpus, context=context, kv=kv)
    if not final["options"]:
        reason = final["refused"][0]["reason"] if final["refused"] else "it does not fit"
        out("That choice does not work on these cards: %s" % reason)
        return picked
    return final["options"][0]


def downloader(which):
    """The `hf` program: on the PATH, or next to the Python that runs the wizard (an unactivated venv)."""
    found = which("hf")
    if found:
        return found
    for name in ("hf.exe", "hf"):
        beside = Path(sys.executable).parent / name
        if beside.is_file():
            return str(beside)
    return None


def launcher(root):
    """The words that start `tundra`: the release's bin/tundra, or the source checkout's terminal/strata.py."""
    name = root / "bin" / ("tundra.cmd" if os.name == "nt" else "tundra")
    if name.is_file():
        return [str(name)]
    return [sys.executable, str(root / "terminal" / "strata.py")]


def foreign_files(root, found):
    """Model files already in the setup's folder that this setup does not download.
    configs/prepare.py expects one quant per folder."""
    extra = []
    for words in found["commands"]["download_argv"]:
        folder = root / words[words.index("--local-dir") + 1]
        patterns = [w for i, w in enumerate(words) if i and words[i - 1] == "--include"]
        patterns += [w for w in words[3:words.index("--include") if "--include" in words else words.index("--local-dir")]]
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*.gguf")):
            name = path.relative_to(folder).as_posix()
            made = name in ("trunk40.gguf",) or name.startswith("pack/")
            if not made and not any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
                extra.append(name)
    return sorted(set(extra))


def steps(found, root, hf="hf"):
    """The steps of one setup as (title, text, action). An action is a dict the runner understands."""
    commands = found["commands"]
    plan = []
    for line in commands["pre"]:
        words = line.split()
        argv = [sys.executable, *words[1:]] if words[0] == "python" else words
        plan.append(("Install what this model's runner needs", line, {"argv": argv}))
    for text, argv in zip(commands["download"], commands["download_argv"]):
        plan.append(("Download the weights", text, {"argv": [hf, *argv[1:]]}))
    argv = [sys.executable, *commands["setup_argv"][1:]]
    if commands["setup_tool"] == "launch":
        plan.append(("Write the profile", commands["setup"],
                     {"argv": argv, "env": commands["setup_env"], "stdout": str(root / found["profile"])}))
    else:
        plan.append(("Write the profile", commands["setup"], {"argv": argv}))
    if commands["profile_edit_text"]:
        plan.append(("Edit the profile", "; ".join(commands["profile_edit_text"]),
                     {"edit": str(root / found["profile"]), "edits": commands["profile_edits"]}))
    return plan


def execute(found, root, run, out, dry_run, serve=True, hf="hf"):
    """Run the steps in order. The exit code of the first one that fails, or 0."""
    for title, text, action in steps(found, root, hf):
        out("")
        out("%s:" % title)
        out("  " + text)
        if dry_run:
            continue
        if "edit" in action:
            path = Path(action["edit"])
            config = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps(recommend.apply_profile_edits(config, action["edits"]), indent=2) + "\n",
                            encoding="utf-8")
            continue
        code = run(action["argv"], str(root), action.get("env"), action.get("stdout"))
        if code:
            out("That step ended with exit code %d. Fix it and run the wizard again: finished downloads are kept." % code)
            return STEP_FAILED
    out("")
    out("Start the server:" if serve else "Ready. Start the server with:")
    out("  " + found["commands"]["serve"])
    if dry_run:
        out("")
        out("Dry run: nothing was downloaded or started.")
        return OK
    if not serve:
        return OK
    out("Open http://127.0.0.1:8080/ when it is ready. Stop it with Ctrl+C.")
    return STEP_FAILED if run(launcher(root) + found["commands"]["serve_argv"][1:], str(root), None, None) else OK


def preflight(found, root, out, which):
    """What stops a real run before the first download. An exit code, or 0."""
    if downloader(which) is None:
        out("The `hf` downloader was not found. Install it with: python -m pip install huggingface_hub")
        return MISSING_TOOL
    extra = foreign_files(root, found)
    if extra:
        out("The model folder already holds other model files: %s." % ", ".join(extra[:4]))
        out("Setup expects one quant per folder. Move them away, then run the wizard again.")
        return STEP_FAILED
    if found["disk"]["status"] == "short":
        out("Not enough free disk space: about %.0f GiB needed, %.0f GiB free."
            % (found["disk"]["need_gib"], found["disk"]["free_gib"]))
        return STEP_FAILED
    return OK


def main(argv=None, system=None, run=run_command, ask=input, out=print, root=None, which=shutil.which):
    args = parser().parse_args(argv)
    root = Path(root) if root else ROOT
    try:
        if args.mock_hardware:
            hw = hardware_probe.load(args.mock_hardware)
        else:
            hw = hardware_probe.probe(system, models_dir=str(root / "models"))
        result = recommend.plan(hw, model=args.model, option=args.option, gpus=args.gpus,
                                context=args.context, kv=args.kv_type)
    except (OSError, ValueError) as error:
        print("wizard: %s" % error, file=sys.stderr)
        return USAGE
    selected = recommend.find(result, result["recommended"]) if result["recommended"] else None
    if args.json:
        out(json.dumps({"schema": 1, "mode": "plan", "hardware": hw, "plan": result,
                        "selected": selected["id"] if selected else None}, indent=2))
        return OK
    out("\n".join(hardware_probe.summary(hw)))
    out("")
    if args.plan:
        out("\n".join(recommend.report(result, hw)))
        out("")
        out("Nothing was downloaded or started." + (" Run without --plan to set one up." if result["options"] else ""))
        return OK
    for note in result["warnings"]:
        out("Warning: " + note)
    if not result["options"]:
        out("Nothing can be set up on this computer.")
        for missing in result["not_offered"]:
            out("  %s: %s" % (missing["name"], missing["reason"]))
        return NOTHING_FITS
    mock = bool(args.mock_hardware)
    dry_run = args.dry_run or mock
    try:
        if args.yes:
            if selected["experimental"] and not args.option:
                out("No measured setup fits this computer. The closest one is experimental:")
                out("\n".join(recommend.describe(selected, brief=True)))
                out("Name it yourself to try it: --option %s" % selected["id"])
                return NOTHING_FITS
        else:
            picks = distinct_picks(result)
            out("")
            for number, item in enumerate(picks, 1):
                out("\n".join(recommend.describe(item["plan"], number, brief=True)))
                out("     Chosen as: " + ", ".join(item["tiers"]))
                out("")
            rows = ["%s, %s" % (item["plan"]["family_name"], item["plan"]["label"]) for item in picks]
            answer = choose(ask, out, "Which one? The first is the recommended one.", rows, 1, ", c = choose every setting myself")
            selected = custom(ask, out, hw, args) if answer == "c" else picks[answer]["plan"]
        out("")
        out("\n".join(recommend.describe(selected)))
        if mock:
            out("")
            out("This plan is for the computer in %s, so nothing is downloaded or started." % args.mock_hardware)
        if not dry_run:
            code = preflight(selected, root, out, which)
            if code:
                return code
            if not args.yes and not yes_no(ask, "Download %.1f GB and set it up now?" % selected["disk"]["download_gb"]):
                out("Nothing was changed.")
                return OK
        serve = not args.no_serve
        if serve and not dry_run and not args.yes:
            serve = yes_no(ask, "Start the server when setup is done?")
        return execute(selected, root, run, out, dry_run, serve, hf="hf" if dry_run else downloader(which))
    except Quit:
        out("Nothing was changed.")
        return OK
    except (EOFError, KeyboardInterrupt):
        out("")
        out("Stopped. Finished downloads are kept.")
        return OK


if __name__ == "__main__":
    sys.exit(main())
