"""--kv-type: one flag that names how the KV cache is stored, for every model family.

    --kv-type auto|fp16|bf16|fp8|q8|q4      --kv FORMAT is the same word on serve
    the run config's "kv_type"              TUNDRA_KV_TYPE, then STRATA_KV_TYPE

One source names the format, the first of: the flag, the run config's "kv_type", TUNDRA_KV_TYPE, STRATA_KV_TYPE, the
same two variables in the run config's "env", auto. Only that source is checked. auto, the default, changes nothing.
Seven families, six formats: an engine program that has the flag gets `--kv-type FORMAT`, an older one gets the format
in its own words, or the start stops with exit code 2. A format is never dropped in silence. No GPU, no model, no
network.

The engine programs here are files this test writes. One kind has the flag, the other does not, each with the text
the real program of that kind carries. The engines' sources are not read, so the test holds before and after an engine
learns a format.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
TERMINAL = REPO / "terminal"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tests/terminal") not in sys.path:                         # launch_support.py: the home and the computer of a launch test
    sys.path.insert(0, str(TERMINAL / "tests/terminal"))

import modular_flags as mf  # noqa: E402
from serve import modular_env  # noqa: E402

SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")
HAVE_SERVER = all(importlib.util.find_spec(name) is not None for name in SERVER_PACKAGES)
#: The caller's folder where no file is looked at: absolute on every system.
WORK = Path(os.path.abspath(os.sep)) / "work"

FORMATS = ("auto", "fp16", "bf16", "fp8", "q8", "q4")
LISTED = "auto, fp16, bf16, fp8, q8, q4, kvarn2..kvarn8"
KVARNS = {b: f"kvarn{b}" for b in range(2, 9)}
KVARNS_BITS = {word: b + 0.375 for b, word in KVARNS.items()}
BITS = {"auto": None, "fp16": 16, "bf16": 16, "fp8": 8, "q8": 8, "q4": 4}
ALIASES = {"f16": "fp16", "fp8_e4m3": "fp8", "e4m3": "fp8", "int8": "q8", "q8_0": "q8", "i8": "q8",
           "int4": "q4", "q4_0": "q4", "q4_1": "q4", "i4": "q4"}
#: Not one of the six: words of single engines (k8v4, q5_0, nvfp4, f32) and plain mistakes.
WRONG = ("q5", "fp32", "f32", "k9v8", "k8v4", "k6v4", "k4v4", "k1v2", "kvarn9", "kvarn_k6v4", "kvarn_k2v1", "q5_0", "nvfp4", "int16", "16", "none", "off")
KV_FLAGS = ("--kv", "--kv-type", "--kv-dtype")
VARIABLES = ("TUNDRA_KV_TYPE", "STRATA_KV_TYPE")

FAMILIES = ("Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Hy4.1-Flash", "Muse-Glimmer-1.5-30B", "Inkling-2-Mini",
            "Mistral-5-Nano-95B", "DeepSeek-V4.1-Flash")
#: An engine program of each family: (the family serve sees, the program's row in serve/modular_env.py, the program).
#: Glimmer and Nano have two programs each. Flash-Next runs on Qwen4's program and names no "arch".
RUNNERS = {
    "Qwen4-35B-A3B": ("qwen4", "qwen4", "tundra"),
    "Qwen3.8-Flash-Next": ("qwen4", "qwen4", "tundra"),
    "Hy4.1-Flash": ("hy41", "hy41", "tundra"),
    "Muse-Glimmer-1.5-30B (SM86)": ("glimmer", "glimmer-sm86", "tundra-glimmer-sm86"),
    "Muse-Glimmer-1.5-30B": ("glimmer", "glimmer", "tundra-glimmer"),
    "Inkling-2-Mini": ("inkling", "inkling", "tundra-inkling"),
    "Mistral-5-Nano-95B (SM86)": ("nano", "nano-sm86", "tundra-nemochonk-sm86"),
    "Mistral-5-Nano-95B": ("nano", "nano", "tundra-nemochonk"),
    "DeepSeek-V4.1-Flash": ("dsv41", "dsv41", "tundra-dsv41"),
}
#: What an older program, one without --kv-type, is given for a format, in its own words: a flag with its value, or
#: NAME=VALUE for the variable Hy4.1 reads. [] is a format the program stores without being told. A format with no
#: entry is one the older program does not store: the start stops there.
NATIVE = {
    "qwen4": {"fp16": ["--kv", "fp16"], "bf16": ["--kv", "bf16"], "fp8": ["--kv", "fp8"], "q8": ["--kv", "int8"],
              "q4": ["--kv", "q4_0"]},
    "hy41": {"fp16": ["STRATA_HY4_FLASH_KV=f16"], "q8": ["STRATA_HY4_FLASH_KV=q8_0"]},
    "glimmer-sm86": {"q8": ["--kv-type", "int8"], "q4": ["--kv-type", "q4"]},
    "glimmer": {"fp16": ["--kv", "fp16"], "q8": ["--kv", "q8_0"], "q4": ["--kv", "q4_0"]},
    "inkling": {"fp16": ["--kv", "fp16"], "fp8": ["--kv", "fp8"], "q8": ["--kv", "k8v8"]},
    "nano-sm86": {"bf16": []},
    "nano": {"bf16": ["--kv", "bf16"], "q8": ["--kv", "q8_0"], "q4": ["--kv", "q4_0"]},
    "dsv41": {},
}
#: What a program that has the flag stores for a format it has no layout of its own for. Both Nano programs keep
#: fp16 as bf16: the same 16 bits, another number format. The report says so.
STORED = {"nano": {"fp16": "bf16"}, "nano-sm86": {"fp16": "bf16"}}
#: The programs that skip a flag they do not know. A flag is handed to them only when their file shows it.
SKIPS_UNKNOWN_FLAGS = ("hy41", "glimmer")
#: Qwen4's --kv takes the five formats on every program, and `tundra` also runs Hy4.1: the flag in its file may be
#: Hy4.1's. So Qwen4 always gets its own words.
OWN_WORDS_ALWAYS = ("qwen4",)
#: The text in a program's file that shows it has the flag, as the usage of a real one says it. `tundra` runs Qwen4
#: and Hy4.1, so Hy4.1 is known by the words of its own parser. The Glimmer SM86 runner had --kv-type before, for q4,
#: int8 and auto: the one that takes every format is known by the variable it reads.
HAS_FLAG = b"usage: --max-context N [--kv-type F | --kv F] auto, fp16, bf16, fp8, q8, q4\n"
HAS_HY41_FLAG = b"Hy4.1 --kv-type/--kv: invalid KV format\n"
READS_VARIABLE = b"TUNDRA_KV_TYPE\0STRATA_KV_TYPE\0GLIMMER_KV\n"
NO_FLAG = b"usage: --max-context N --kv FORMAT\n"
SM86_NO_FLAG = b"GGUF: --gguf FILE [--kv-type q4|int8|auto] [--vram-budget 12G]\n"
#: The words glimmer_serve.py lists after --kv-type: the frontend that takes every format, and the one before it.
SERVE_NEW = ("auto", "fp16", "f16", "bf16", "fp8", "fp8_e4m3", "e4m3", "q8", "int8", "q8_0", "i8", "q4", "int4", "q4_0", "q4_1", "i4")
SERVE_OLD = ("q4", "int8", "auto")


def frontend_text(words, also_kv: bool = True, comment: str = "") -> str:
    """A glimmer_serve.py: Python whose parser lists `words` for --kv-type, as the real one does."""
    names = '"--kv-type", "--kv", dest="kv_type"' if also_kv else '"--kv-type"'
    listed = ", ".join(f'"{word}"' for word in words)
    return (f'"""Drives the Glimmer SM86 runner. {comment}"""\nimport argparse\n\n\ndef main():\n'
            "    parser = argparse.ArgumentParser()\n"
            '    parser.add_argument("--gguf", help="Target GGUF")\n'
            f"    parser.add_argument({names},\n                        choices=({listed}),\n"
            '                        help="Global KV cache format")\n    return parser.parse_args()\n')


def asked(*words, env=None) -> dict:
    """The environment `bin/tundra serve` leaves for the server once it has read the command line."""
    env = dict(env or {})
    mf.apply(["serve", "--config", "run.json", *words], env, check_files=False, cwd=WORK)
    return env


def parse(words, env=None):
    return mf.parse(words, {} if env is None else env, check_files=False, cwd=WORK)[0]


def errors_of(call, *args, **kw) -> list:
    """The errors of a call that must be refused with exit code 2."""
    try:
        call(*args, **kw)
    except mf.ModularFlagError as exc:
        assert exc.exit_code == 2, exc.exit_code
        return exc.errors
    raise AssertionError("the call was not refused")


def without_kv(words: list) -> list:
    """The arguments without a KV format and its value, written `FLAG WORD` or `FLAG=WORD`."""
    out, at = [], 0
    while at < len(words):
        if words[at] in KV_FLAGS:
            at += 2
        elif words[at].partition("=")[0] in KV_FLAGS:
            at += 1
        else:
            out.append(words[at])
            at += 1
    return out


def kv_words(words: list) -> list:
    """Every KV format of the arguments with its value, in order: `FLAG WORD` and `FLAG=WORD` alike."""
    out = []
    for at, word in enumerate(words):
        flag, eq, inline = str(word).partition("=")
        if flag not in KV_FLAGS:
            continue
        if eq:
            out.append([flag, inline])
        elif at + 1 < len(words):
            out.append([flag, words[at + 1]])
    return out


def given_for(row: str, word: str, takes: bool):
    """What the row's program is given for a format: `--kv-type FORMAT` when it has the flag, else its own words.
    None for a refusal."""
    if takes and row not in OWN_WORDS_ALWAYS:
        return ["--kv-type", word]
    return NATIVE[row].get(word)


def stored_for(row: str, word: str, given) -> str:
    """The format the row's program then stores: its own layout for a format it took under --kv-type."""
    return STORED.get(row, {}).get(word, word) if given[:1] == ["--kv-type"] else word


def mark_of(word: str, origin: str, source: str, given, stored=None, flag=None) -> dict:
    """What the start writes down for a format: who named it, what the program got, what it stores, and whether the
    program got it as the contract spells it, `--kv-type FORMAT`."""
    return {"type": word, "origin": origin, "source": source, "engine": given, "stored": stored or word,
            "flag": given[:2] == ["--kv-type", word] if flag is None else flag}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def forget() -> None:
    """The variables of the unified flags, out of this process: a test names the ones it wants."""
    for name in mf.ENV_NAMES:
        for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
            os.environ.pop(prefix + name, None)


class Words(unittest.TestCase):
    """The grammar: six words, their other spellings, any case. Anything else is refused with the list."""

    def test_the_six_formats_and_their_bits(self):
        self.assertEqual(mf.KV_TYPES, (*FORMATS, *KVARNS.values()))
        self.assertEqual(mf.kv_expected(), LISTED)
        self.assertEqual(mf.KV_KEY, "kv_type")
        self.assertEqual(mf.KV_BITS, {word: bits for word, bits in BITS.items() if bits} | KVARNS_BITS)
        for word in FORMATS:
            self.assertEqual(mf.kv_type(word), word)
            self.assertEqual(modular_env.kv_bits(word), BITS[word], word)
        self.assertEqual(parse([]).kv_type, "auto")                              # the default
        self.assertEqual(modular_env.KV_FLAGS, ("--kv-type", "--kv"))            # the two spellings a program of the contract reads

    def test_other_spellings_and_any_case(self):
        self.assertEqual(mf.KV_ALIASES, ALIASES)
        for word in KVARNS.values():
            self.assertEqual(parse(["--kv-type", word.upper()]).kv_type, word)
            self.assertEqual(modular_env.kv_bits(word), KVARNS_BITS[word])
        asym = parse(["--k", "KVARN6", "--v=kvarn4"])
        self.assertEqual((asym.k_type, asym.v_type), ("kvarn6", "kvarn4"))
        self.assertEqual(modular_env.kv_bits("kvarn6/kvarn4"), 5.375)
        for text, word in {**ALIASES, **{name: name for name in FORMATS}}.items():
            for spelled in (text, text.upper(), text.capitalize(), f" {text}\t"):
                self.assertEqual(mf.kv_type(spelled), word, spelled)
            for words in (["--kv-type", text.upper()], ["--kv", text], [f"--kv-type={text}"], [f"--kv={text.upper()}"]):
                config = parse(words)
                self.assertEqual((config.kv_type, config.kv_type_flag, config.kv_type_origin), (word, True, ""), words)
            for name in VARIABLES:
                config = parse([], {name: text.upper()})
                self.assertEqual((config.kv_type, config.kv_type_flag, config.kv_type_origin), (word, False, name), (name, text))
        for text in (None, 8, True, ["q4"], ""):
            self.assertIsNone(mf.kv_type(text), text)

    def test_the_flag_is_taken_out_of_the_line_and_written_for_the_server(self):
        for words in (["--kv-type", "q8"], ["--kv", "q8"], ["--kv-type=q8"], ["--kv=INT8"], ["--kv", "fp16", "--kv-type", "q8_0"]):
            env = {"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q4"}                # the flag wins over the variable
            rest = mf.apply(["serve", "--config", "run.json", *words, "--port", "8090"], env, check_files=False, cwd=WORK)
            self.assertEqual(rest, ["serve", "--config", "run.json", "--port", "8090"], words)
            self.assertEqual(env, {"TUNDRA_KV_TYPE": "q8", "STRATA_KV_TYPE": "q8",
                                   "TUNDRA_KV_TYPE_FLAG": "1", "STRATA_KV_TYPE_FLAG": "1"}, words)
        env = {"TUNDRA_KV_TYPE": "q4"}
        mf.apply(["serve", "--kv-type", "auto"], env, check_files=False, cwd=WORK)       # auto that was typed also wins
        self.assertEqual((env["TUNDRA_KV_TYPE"], env["TUNDRA_KV_TYPE_FLAG"]), ("auto", "1"))
        self.assertEqual(parse(["--kv-type", "q4"]).to_argv(), ["--kv-type", "q4"])
        self.assertEqual(parse(["--kv-type", "auto"]).to_argv(), ["--kv-type", "auto"])
        self.assertIn("--kv-type auto|fp16|bf16|fp8|q8|q4", mf.HELP)
        self.assertIn("TUNDRA_KV_TYPE", mf.HELP)
        self.assertIn("STRATA_KV_TYPE", mf.HELP)

    def test_a_variable_stays_under_its_own_name(self):
        """The server names the source of a format: TUNDRA_KV_TYPE or STRATA_KV_TYPE, whichever was set."""
        for before, after in (({"STRATA_KV_TYPE": "Q4_0"}, {"STRATA_KV_TYPE": "q4"}),               # the older name
                              ({"TUNDRA_KV_TYPE": "int8"}, {"TUNDRA_KV_TYPE": "q8"}),
                              ({"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q8"}, {"TUNDRA_KV_TYPE": "q4"}),   # the new name first
                              ({"TUNDRA_KV_TYPE": "auto", "STRATA_KV_TYPE": "q4"}, {"TUNDRA_KV_TYPE": "auto"})):   # auto is a word too
            self.assertEqual(asked(env=before), after, before)
        self.assertEqual(parse([], {"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q8"}).kv_type, "q4")
        self.assertEqual(mf.kv_variable({"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q8"}), ("TUNDRA_KV_TYPE", "q4"))
        self.assertEqual(mf.kv_variable({"TUNDRA_KV_TYPE": " ", "STRATA_KV_TYPE": " Q8 "}), ("STRATA_KV_TYPE", "Q8"))
        self.assertIsNone(mf.kv_variable({"TUNDRA_KV_TYPE": "", "PATH": "/bin"}))
        every = {"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q4", "TUNDRA_KV_TYPE_FLAG": "1", "STRATA_KV_TYPE_FLAG": "1"}
        self.assertEqual(modular_env.scrub({**every, "PATH": "/bin"}), {"PATH": "/bin"})   # the engine does not see these names

    def test_an_empty_variable_is_not_set(self):
        """An empty TUNDRA_KV_TYPE does not hide a STRATA_KV_TYPE that names a format: not when the flags
        are read, and not when the two names of a setting are folded into one as a program starts."""
        from strata_control import brand_names
        for empty in ("", " ", "\t "):
            config = parse([], {"TUNDRA_KV_TYPE": empty, "STRATA_KV_TYPE": "q4"})
            self.assertEqual((config.kv_type, config.kv_type_origin), ("q4", "STRATA_KV_TYPE"), repr(empty))
            self.assertEqual(asked(env={"TUNDRA_KV_TYPE": empty, "STRATA_KV_TYPE": "q4"}), {"STRATA_KV_TYPE": "q4"}, repr(empty))
            folded = brand_names.internal_env({"TUNDRA_KV_TYPE": empty, "STRATA_KV_TYPE": "q4", "PATH": "/bin"})
            self.assertEqual(folded["STRATA_KV_TYPE"], "q4", repr(empty))
        self.assertEqual(brand_names.internal_env({"TUNDRA_KV_TYPE": "fp8", "STRATA_KV_TYPE": "q4"})["STRATA_KV_TYPE"], "fp8")   # a word still wins
        self.assertEqual(brand_names.internal_env({"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": " "})["STRATA_KV_TYPE"], "")
        self.assertEqual(brand_names.internal_env({"TUNDRA_KV_TYPE": ""}), {"STRATA_KV_TYPE": ""})
        # every other name keeps the rule it had: the new spelling replaces the older one, empty or not
        self.assertEqual(brand_names.internal_env({"TUNDRA_OFFLOAD": "", "STRATA_OFFLOAD": "ram"})["STRATA_OFFLOAD"], "")
        self.assertEqual(brand_names.internal_env({"TUNDRA_KV_TYPE_FLAG": "", "STRATA_KV_TYPE_FLAG": "1"})["STRATA_KV_TYPE_FLAG"], "")

    def test_nothing_asked_leaves_nothing(self):
        for variables in ({}, {"TUNDRA_KV_TYPE": ""}, {"TUNDRA_KV_TYPE": " ", "STRATA_KV_TYPE": ""}):
            self.assertEqual(parse([], variables), mf.ModularConfig(), variables)
            self.assertIsNone(modular_env.settled(variables), variables)
            self.assertEqual(asked(env=variables), {}, variables)
        env = {}
        self.assertEqual(mf.apply(["serve", "--config", "run.json"], env, check_files=False, cwd=WORK),
                         ["serve", "--config", "run.json"])
        self.assertEqual(env, {})
        self.assertEqual(parse([]).to_argv(), [])
        self.assertEqual(mf.ModularConfig().to_env(), {})
        self.assertEqual(mf.apply(["status", "--kv-type", "q4"], env), ["status", "--kv-type", "q4"])   # serve's flag only
        self.assertEqual(env, {})

    def test_the_mark_of_a_flag_is_read_as_a_switch(self):
        """TUNDRA_KV_TYPE_FLAG says the format came from the command line. 0, false, no and off do not."""
        for mark, flagged in (("1", True), ("yes", True), ("true", True), ("0", False), ("false", False), ("no", False),
                              ("OFF", False), ("", False), (" ", False)):
            for name in ("TUNDRA_KV_TYPE_FLAG", "STRATA_KV_TYPE_FLAG"):
                config = parse([], {"TUNDRA_KV_TYPE": "q4", name: mark})
                self.assertEqual((config.kv_type, config.kv_type_flag), ("q4", flagged), (name, mark))
                self.assertEqual(config.kv_type_origin, "" if flagged else "TUNDRA_KV_TYPE", (name, mark))
        self.assertEqual(parse([], {"TUNDRA_KV_TYPE_FLAG": "1"}), mf.ModularConfig())      # a mark with no format marks nothing

    def test_a_wrong_word_is_refused_with_the_list(self):
        for text in WRONG:
            for words, origin in ((["--kv-type", text], "--kv-type"), (["--kv", text], "--kv"),
                                  ([f"--kv-type={text}"], "--kv-type"), ([f"--kv={text}"], "--kv")):
                self.assertEqual(errors_of(mf.apply, ["serve", *words], {}, check_files=False, cwd=WORK),
                                 [f"{origin}: one of {LISTED} is expected, got '{text}'"])
        for words in (["--kv-type"], ["--kv"], ["--kv-type", "--port", "1"], ["--kv-type="], ["--kv="]):
            self.assertEqual(errors_of(mf.apply, ["serve", *words], {}, check_files=False, cwd=WORK),
                             [words[0].rstrip("=") + ": a value is expected"])

    def test_every_flag_on_the_line_is_checked_and_the_last_one_decides(self):
        """`--kv=bad --kv-type=q4` is refused as configs/launch.py and configs/prepare.py refuse it:
        a wrong word is not hidden by a right one after it."""
        for words in (["--kv=bad", "--kv-type=q4"], ["--kv-type", "q4", "--kv", "bad"], ["--kv", "bad", "--kv", "q4"]):
            self.assertEqual(errors_of(mf.apply, ["serve", *words], {}, check_files=False, cwd=WORK),
                             [f"--kv: one of {LISTED} is expected, got 'bad'"], words)
        self.assertEqual(errors_of(mf.apply, ["serve", "--kv", "bad", "--kv-type", "worse"], {}, check_files=False, cwd=WORK),
                         [f"--kv: one of {LISTED} is expected, got 'bad'", f"--kv-type: one of {LISTED} is expected, got 'worse'"])
        for words, word in ((["--kv", "fp16", "--kv-type", "q8_0"], "q8"), (["--kv-type=q4", "--kv=FP8"], "fp8"),
                            (["--kv-type", "q4", "--kv-type", "auto"], "auto")):
            self.assertEqual(parse(words).kv_type, word, words)
            self.assertTrue(parse(words).kv_type_flag, words)

    def test_a_wrong_variable_waits_for_the_start(self):
        """A variable is the third source. Its word is checked when it is the one that decides, which the
        start knows: the run config's "kv_type" is read there. A flag's own mark still checks it at once."""
        for name in VARIABLES:
            for text in WRONG:
                config = parse([], {name: text})
                self.assertEqual((config.kv_type, config.kv_type_origin, config.kv_type_wrong), ("auto", name, text), (name, text))
                self.assertEqual(asked(env={name: text}), {name: text}, (name, text))          # handed on as it is, under its own name
                self.assertEqual(errors_of(modular_env.apply, {"args": []}, {name: text}),
                                 [f"{name}: one of {LISTED} is expected, got '{text}'"])
            self.assertEqual(errors_of(mf.apply, ["serve"], {name: "q5", "TUNDRA_KV_TYPE_FLAG": "1"}, check_files=False, cwd=WORK),
                             [f"{name}: one of {LISTED} is expected, got 'q5'"])
        self.assertEqual(parse(["--kv-type", "q4"], {"TUNDRA_KV_TYPE": "q5"}).kv_type, "q4")   # the flag decides: the variable is not read
        self.assertEqual(parse(["--kv-type", "q4"], {"TUNDRA_KV_TYPE": "q5"}).kv_type_wrong, "")


class Programs(unittest.TestCase):
    """Engine programs as files of the test. `new` holds programs that have --kv-type, `old` programs that do not.
    The Glimmer SM86 runner is driven by glimmer_serve.py, which stands beside it: `new` has the pair that takes
    every format, `old` the pair of before, for q4, int8 and auto."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "model.gguf").write_bytes(b"model placeholder")
        (self.root / "pack").mkdir()
        for age in ("new", "old"):
            folder = self.root / age
            folder.mkdir()
            for program in sorted({runner[2] for runner in RUNNERS.values()}):
                (folder / program).write_bytes(self.program_text(age, program))
                (folder / program).chmod(0o700)
            (folder / "glimmer_serve.py").write_text(frontend_text(SERVE_NEW if age == "new" else SERVE_OLD, age == "new"),
                                                     encoding="utf-8")

    @staticmethod
    def program_text(age: str, program: str) -> bytes:
        """What a program's file says about the flag."""
        if age == "old":
            return SM86_NO_FLAG if program == "tundra-glimmer-sm86" else NO_FLAG
        return HAS_FLAG + (HAS_HY41_FLAG if program == "tundra" else READS_VARIABLE if program == "tundra-glimmer-sm86" else b"")

    def configs(self, age: str) -> dict:
        """A run config for every engine program, as configs/prepare.py writes it: with the KV word the profile names."""
        from serve import dsv41_kind, glimmer_kind, inkling_kind, nemochonk_kind, qwen4_kind
        model, pack, folder = str(self.root / "model.gguf"), str(self.root / "pack"), str(self.root)
        shapes = {
            "Qwen4-35B-A3B": (qwen4_kind.ARCH, ["--pack", pack, "--native", model, "--max-context", "262144", "--kv", "int8",
                                               "--expert-cache", "auto"]),
            "Qwen3.8-Flash-Next": (None, ["--pack", pack, "--native", model, "--max-context", "262144", "--kv", "int8"]),
            "Hy4.1-Flash": ("hy4-flash", ["--native", model, "--hy41-direct", "--context", "262144", "--engram-mode", "nvme"]),
            "Muse-Glimmer-1.5-30B (SM86)": (glimmer_kind.ARCH, ["--model-dir", folder, "--gguf", model, "--kv-type", "auto"]),
            "Muse-Glimmer-1.5-30B": (glimmer_kind.ARCH, ["--model", model, "--kv", "q8_0", "--ctx", "262144"]),
            "Inkling-2-Mini": (inkling_kind.ARCH, ["--native", model, "--kv-dtype", "fp8", "--draft", "dspark",
                                                   "--max-context", "262144"]),
            "Mistral-5-Nano-95B (SM86)": (nemochonk_kind.ARCH, ["--model", folder, "--ctx", "262144", "--placement", "split"]),
            "Mistral-5-Nano-95B": (nemochonk_kind.ARCH, ["--model", model, "--ctx", "262144", "--kv", "q8_0", "--mtp", "1"]),
            "DeepSeek-V4.1-Flash": (dsv41_kind.ARCH, ["--model", model, "--max-context", "262144"]),
        }
        self.assertEqual(set(shapes), set(RUNNERS))
        out = {}
        for name, (arch, args) in shapes.items():
            cfg = {"exe": str(self.root / age / RUNNERS[name][2]), "args": args, "cwd": folder, "model_name": name, "port": 8095}
            if arch:
                cfg["arch"] = arch
            if name == "Hy4.1-Flash":                                             # configs/1gpu.json names the format this way
                cfg["env"] = {"TUNDRA_HY4_FLASH_KV": "q8_0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            out[name] = cfg
        return out

    def frontend(self, cfg: dict):
        """The Glimmer SM86 frontend that stands beside the config's program."""
        return mock.patch.object(modular_env, "glimmer_frontend", return_value=Path(cfg["exe"]).parent / "glimmer_serve.py")

    def start(self, cfg: dict, *words, env=None) -> dict:
        """The run config as the server starts the engine from it, after `serve *words` with `env` set."""
        with self.frontend(cfg):
            return modular_env.apply(cfg, asked(*words, env=env))

    def refused(self, cfg: dict, *words, env=None) -> str:
        errors = errors_of(self.start, cfg, *words, env=env)
        self.assertEqual(len(errors), 1, errors)
        return errors[0]

    def report(self, cfg: dict, argv=None, environ=None) -> dict:
        with self.frontend(cfg):
            return modular_env.kv_report(cfg, argv, {} if environ is None else environ)


class Matrix(Programs):
    """7 families x 6 formats, on programs that have --kv-type and on programs that do not."""

    def test_the_seven_families_are_all_here(self):
        self.assertEqual({name.split(" (")[0] for name in RUNNERS}, set(FAMILIES))
        self.assertEqual({runner[1] for runner in RUNNERS.values()}, set(NATIVE))
        self.assertEqual(set(modular_env._KV), set(NATIVE))                     # every program of the table is checked below
        for age in ("new", "old"):
            for name, cfg in self.configs(age).items():
                family, row, program = RUNNERS[name]
                self.assertEqual(modular_env.family_of(cfg), family, name)
                self.assertEqual(modular_env.kv_runner(family, cfg), row, name)
                self.assertEqual(Path(cfg["exe"]).name, program, name)

    def test_every_family_gets_every_format_in_its_engines_words(self):
        cells = 0
        for age in ("new", "old"):
            for name, cfg in self.configs(age).items():
                row = RUNNERS[name][1]
                for word in FORMATS:
                    cells += 1
                    with self.subTest(family=name, program=age, kv=word):
                        self.cell(cfg, row, word, given_for(row, word, age == "new"), age == "new" and row not in OWN_WORDS_ALWAYS)
        self.assertEqual(cells, 2 * len(RUNNERS) * len(FORMATS))

    def cell(self, cfg: dict, row: str, word: str, given, flag: bool):
        before = copy.deepcopy(cfg)
        if word == "auto":                                                         # typed or not: the profile stays as it is
            out = self.start(cfg, "--kv-type", "auto")
            self.assertEqual({key: value for key, value in out.items() if key != modular_env.MARK}, before)
            self.assertEqual(out[modular_env.MARK]["kv"], mark_of("auto", "command", "--kv-type", []))
            self.assertEqual(out[modular_env.MARK]["env"], {})
            self.assertIs(self.start(cfg), cfg)
            self.assertIsNone(modular_env.kv_named(out))
            self.assertIsNone(modular_env.kv_given(out))
            return
        if given is None:                                                          # the program does not store it: exit code 2
            error = self.refused(cfg, "--kv-type", word)
            program, stored = RUNNERS[cfg["model_name"]][2], ", ".join(NATIVE[row]) or "one format of its own"
            self.assertTrue(error.startswith(f"--kv-type {word}: "), error)
            self.assertTrue(error.endswith(f": {program} stores the KV cache as {stored} and does not take --kv-type {word} yet"), error)
            self.assertEqual(cfg, before)
            return
        out = self.start(cfg, "--kv-type", word)
        self.assertEqual(cfg, before)                                              # the config that was given is not changed
        flags = given if given[:1] and given[0].startswith("--") else []
        stored = stored_for(row, word, given)
        self.assertEqual(out["args"], without_kv(before["args"]) + flags)        # the profile's own word gave way
        self.assertEqual(kv_words(out["args"]), [flags] if flags else [])        # one format reaches the program, once
        mark = out[modular_env.MARK]
        self.assertEqual(mark["kv"], mark_of(word, "command", "--kv-type", given, stored, flag))
        self.assertNotIn("--kv-type", mark["flags"])
        if row == "hy41":                                                          # the variable Hy4.1 reads: set, or out of the way of the flag
            native = None if flags else given[0].partition("=")[2]
            self.assertEqual(mark["env"], {"STRATA_HY4_FLASH_KV": native, "STRATA_HY4_FLASH_KV_F32": None})
            self.assertEqual(out["env"], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
            engine = modular_env.engine_env({"STRATA_HY4_FLASH_KV": "f32", "STRATA_HY4_FLASH_KV_F32": "1", "PATH": "/bin"}, out)
            self.assertEqual(engine, {"PATH": "/bin", **({"STRATA_HY4_FLASH_KV": native} if native else {})})
        else:
            self.assertEqual(mark["env"], {})
            self.assertEqual(out.get("env"), before.get("env"))
        expect = {"type": word, "origin": "command", "source": "--kv-type", "engine": given, "effective": stored, "bits": BITS[stored]}
        if stored != word:                                                         # the report names the format that is stored
            expect["note"] = f"{word} is stored as {stored} by this program"
        if given == ["STRATA_HY4_FLASH_KV=q8_0"]:                                  # the wider row of the program before the flag
            expect["layout"] = "legacy"
        self.assertEqual(self.report(out), expect)
        self.assertIsNone(modular_env.kv_mismatch(self.report(out)))
        self.assertEqual(modular_env.kv_named(out), stored)
        self.assertEqual(modular_env.kv_given(out), (True, stored) if flag                 # the flag, or the older program's own word
                         else (False, given[-1].partition("=")[2] or given[-1]) if given else (False, stored))
        line = [text for text in modular_env.lines(out) if text.startswith("[strata] KV cache")]
        kept = f", stored as {stored}" if stored != word else ""
        self.assertEqual(line, [f"[strata] KV cache ({RUNNERS[cfg['model_name']][0]}): {word}{kept}, {BITS[stored]} bits a value (--kv-type)"
                                + ("; the engine gets " + " ".join(given) if given else "")])

    def test_the_table_of_the_translator_is_the_one_checked_here(self):
        for row, (where, words, others, strict, shown) in modular_env._KV.items():
            for word in FORMATS[1:]:
                native = words.get(word)
                expect = None if native is None else [] if native == "" else \
                    [f"{where}={native}"] if where == modular_env.KV_ENV else [where, native]
                self.assertEqual(expect, NATIVE[row].get(word), (row, word))
            self.assertEqual(strict, row not in SKIPS_UNKNOWN_FLAGS, row)
            self.assertEqual(shown, None if row in OWN_WORDS_ALWAYS else "Hy4.1 --kv-type" if row == "hy41"
                             else "TUNDRA_KV_TYPE" if row == "glimmer-sm86" else "--kv-type", row)
            for flag in (where, *others):
                self.assertTrue(flag in ("", modular_env.KV_ENV) or flag in KV_FLAGS, (row, flag))
            for flag in ("--kv-type", "--kv", *others):                            # every spelling gives way on every program
                self.assertIn(flag, modular_env._kv_flags(row), row)
        self.assertEqual(modular_env._KV_STORED, STORED)
        for name, (_, row, program) in RUNNERS.items():                            # the programs of this test show the flag as the table reads it
            shown = modular_env._KV[row][4]
            if shown:
                self.assertIn(shown.encode(), self.program_text("new", program), name)
                self.assertNotIn(shown.encode(), self.program_text("old", program), name)


class Precedence(Programs):
    """The flag, then the run config's "kv_type", then TUNDRA_KV_TYPE, then STRATA_KV_TYPE, then the same two names in
    the run config's "env", then auto: the same for every engine program. One source decides, and only it is checked."""

    def test_flag_then_run_config_then_variable_then_auto(self):
        for name, cfg in self.configs("new").items():
            row, named = RUNNERS[name][1], {**cfg, "kv_type": "q8"}
            block = dict(cfg.get("env") or {})
            cases = (                                    # the run config, the line's words, the variables: what wins, by what, under which name
                (cfg, (), {"TUNDRA_KV_TYPE": "q4"}, "q4", "environment", "TUNDRA_KV_TYPE"),
                (cfg, (), {"STRATA_KV_TYPE": "Q4_0"}, "q4", "environment", "STRATA_KV_TYPE"),
                (cfg, (), {"TUNDRA_KV_TYPE": "fp8", "STRATA_KV_TYPE": "q4"}, "fp8", "environment", "TUNDRA_KV_TYPE"),
                (cfg, (), {"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": "q4"}, "q4", "environment", "STRATA_KV_TYPE"),
                (cfg, (), {"TUNDRA_KV_TYPE": "auto", "STRATA_KV_TYPE": "q4"}, "auto", "environment", "TUNDRA_KV_TYPE"),
                (named, (), {}, "q8", "run_config", "kv_type"),
                ({**cfg, "kv_type": "INT8"}, (), {}, "q8", "run_config", "kv_type"),
                (named, (), {"TUNDRA_KV_TYPE": "q4"}, "q8", "run_config", "kv_type"),
                (named, ("--kv-type", "fp16"), {"TUNDRA_KV_TYPE": "q4"}, "fp16", "command", "--kv-type"),
                (cfg, ("--kv", "F16"), {"TUNDRA_KV_TYPE": "q4"}, "fp16", "command", "--kv-type"),
                (named, ("--kv-type", "auto"), {"TUNDRA_KV_TYPE": "q4"}, "auto", "command", "--kv-type"),
                ({**cfg, "kv_type": "auto"}, (), {"TUNDRA_KV_TYPE": "q4"}, "auto", "run_config", "kv_type"),
                ({**cfg, "kv_type": "auto"}, (), {}, "auto", "run_config", "kv_type"),              # the key decided, whatever the variables say
                ({**cfg, "kv_type": None}, (), {"TUNDRA_KV_TYPE": "q4"}, "q4", "environment", "TUNDRA_KV_TYPE"),   # null is no key
                ({**cfg, "env": {**block, "TUNDRA_KV_TYPE": "q4"}}, (), {}, "q4", "profile_env", "TUNDRA_KV_TYPE"),
                ({**cfg, "env": {**block, "STRATA_KV_TYPE": "Q4"}}, (), {}, "q4", "profile_env", "STRATA_KV_TYPE"),
                ({**cfg, "env": {**block, "TUNDRA_KV_TYPE": "q4"}}, (), {"STRATA_KV_TYPE": "fp8"}, "fp8", "environment", "STRATA_KV_TYPE"),
                ({**cfg, "env": {**block, "TUNDRA_KV_TYPE": "q4"}, "kv_type": "q8"}, (), {}, "q8", "run_config", "kv_type"),
                ({**cfg, "env": {**block, "TUNDRA_KV_TYPE": "q4"}}, ("--kv", "auto"), {}, "auto", "command", "--kv-type"),
            )
            for config, words, variables, word, origin, source in cases:
                with self.subTest(family=name, words=words, variables=variables, key=config.get("kv_type"), block=config.get("env")):
                    before = copy.deepcopy(config)
                    out = self.start(config, *words, env=variables)
                    self.assertEqual(config, before)
                    given = [] if word == "auto" else given_for(row, word, True)
                    self.assertEqual(out[modular_env.MARK]["kv"], mark_of(word, origin, source, given, stored_for(row, word, given)))
                    if word == "auto":
                        self.assertEqual(out["args"], config["args"])
                        self.assertEqual(out.get("env"), config.get("env"))
                    else:
                        self.assertEqual(kv_words(out["args"]), [given] if given[0].startswith("--") else [])
            for config in (cfg, {**cfg, "kv_type": None}):                         # nothing asked: nothing changed
                self.assertIs(self.start(config), config, name)
                self.assertEqual(modular_env.lines(config), [], name)

    def test_the_server_reads_the_variable_and_the_key_by_itself(self):
        """configs/launch.py starts the server without `bin/tundra serve`: the variable and the key are read all the same."""
        for name, cfg in self.configs("new").items():
            row = RUNNERS[name][1]
            given = given_for(row, "q4", True)
            with self.frontend(cfg):
                out = modular_env.apply(cfg, {"TUNDRA_KV_TYPE": "q4"})
                self.assertEqual(out[modular_env.MARK]["kv"], mark_of("q4", "environment", "TUNDRA_KV_TYPE", given), name)
                out = modular_env.apply(cfg, {"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": "q4"})
                self.assertEqual(out[modular_env.MARK]["kv"], mark_of("q4", "environment", "STRATA_KV_TYPE", given), name)
                out = modular_env.apply({**cfg, "kv_type": "fp8"}, {"STRATA_KV_TYPE": "q4"})
                self.assertEqual(out[modular_env.MARK]["kv"], mark_of("fp8", "run_config", "kv_type", given_for(row, "fp8", True)), name)
                self.assertIs(modular_env.apply(cfg, {}), cfg)

    def test_only_the_source_that_decides_is_checked(self):
        """A wrong word stops the start with exit code 2 where it is the word that would be used. Below
        the source that decides nothing is read: a flag stands over a wrong key, a key over a wrong variable."""
        for name, cfg in self.configs("new").items():
            block = dict(cfg.get("env") or {})
            for value in ("q5", "", "k9v8", 8, True, ["q4"], {"type": "q4"}):
                wrong = {**cfg, "kv_type": value}
                for variables in ({}, {"TUNDRA_KV_TYPE": "q4"}, {"TUNDRA_KV_TYPE": "q5"}):         # the key decides: it is the one refused
                    self.assertEqual(self.refused(wrong, env=variables),
                                     f'"kv_type": one of {LISTED} is expected, got {value!r}', (name, value, variables))
                for words, word in ((("--kv-type", "q4"), "q4"), (("--kv-type", "auto"), "auto")):   # a flag decides: the key is not read
                    out = self.start(wrong, *words, env={"STRATA_KV_TYPE": "q5"})
                    self.assertEqual((out[modular_env.MARK]["kv"]["type"], out[modular_env.MARK]["kv"]["origin"]), (word, "command"), (name, value))
            for variable in VARIABLES:
                self.assertEqual(self.refused(cfg, env={variable: "q5"}),
                                 f"{variable}: one of {LISTED} is expected, got 'q5'", name)            # the variable decides
                for config, words, origin in (({**cfg, "kv_type": "q4"}, (), "run_config"), ({**cfg, "kv_type": "auto"}, (), "run_config"),
                                              (cfg, ("--kv", "q4"), "command"), (cfg, ("--kv-type", "auto"), "command")):
                    out = self.start(config, *words, env={variable: "q5"})                            # ... and is not read under a key or a flag
                    self.assertEqual(out[modular_env.MARK]["kv"]["origin"], origin, (name, variable, origin))
                with self.frontend(cfg):                                                              # the server's own reading, without `tundra serve`
                    self.assertEqual(errors_of(modular_env.apply, cfg, {variable: "q5"}),
                                     [f"{variable}: one of {LISTED} is expected, got 'q5'"], name)
                    out = modular_env.apply({**cfg, "kv_type": "q4"}, {variable: "q5"})
                    self.assertEqual(out[modular_env.MARK]["kv"]["origin"], "run_config", name)
            out = self.start(cfg, env={"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q5"})               # the older name is not read under the new one
            self.assertEqual(out[modular_env.MARK]["kv"]["source"], "TUNDRA_KV_TYPE", name)
            typo = {**cfg, "env": {**block, "TUNDRA_KV_TYPE": "q5"}}                                  # the profile's own variables come last
            self.assertEqual(self.refused(typo), f'"env": TUNDRA_KV_TYPE: one of {LISTED} is expected, got \'q5\'', name)
            for config, words, variables in (({**typo, "kv_type": "q4"}, (), {}), (typo, ("--kv", "auto"), {}), (typo, (), {"STRATA_KV_TYPE": "q4"})):
                self.assertNotEqual(self.start(config, *words, env=variables)[modular_env.MARK]["kv"]["origin"], "profile_env", name)

    def test_a_family_outside_the_table_refuses_a_format(self):
        hy4 = {"exe": str(self.root / "old" / "tundra"), "arch": "hy4-flash", "args": ["--model", str(self.root / "hy4.strata")]}
        self.assertEqual(modular_env.family_of(hy4), "hy4")
        self.assertIsNone(modular_env.kv_runner("hy4", hy4))
        for word in FORMATS[1:]:
            error = self.refused(hy4, "--kv-type", word)
            self.assertTrue(error.startswith(f"--kv-type {word}: "), error)
            self.assertTrue(error.endswith(" does not take it: name the KV format in the profile's arguments"), error)
            error = self.refused({**hy4, "kv_type": word})
            self.assertTrue(error.startswith(f'"kv_type": "{word}": '), error)
            error = self.refused(hy4, env={"STRATA_KV_TYPE": word})
            self.assertTrue(error.startswith(f"STRATA_KV_TYPE={word}: "), error)
            error = self.refused({**hy4, "env": {"TUNDRA_KV_TYPE": word}})
            self.assertTrue(error.startswith(f'"env": TUNDRA_KV_TYPE={word}: '), error)
        self.assertEqual(self.start(hy4, "--kv-type", "auto")["args"], hy4["args"])
        self.assertIs(self.start(hy4), hy4)

    def test_the_mock_engine_keeps_its_arguments(self):
        cfg = self.configs("old")["DeepSeek-V4.1-Flash"]
        out = modular_env.apply(cfg, asked("--kv-type", "q4"), engine=False)        # no engine program is started: nothing to refuse
        self.assertEqual(out["args"], cfg["args"])
        self.assertEqual(out[modular_env.MARK]["kv"], mark_of("q4", "command", "--kv-type", []))


class OwnWords(Programs):
    """What the profile and the person wrote give way to the format that was asked: one KV word reaches the program."""

    #: Flags that begin like a KV format's and are not one: they stay.
    NOT_A_FORMAT = ["--kv-resident", "4096", "--kv-grow", "--kv-swa=ring"]

    def test_the_kv_alias_gives_way_on_every_program(self):
        """A program of the contract reads --kv as --kv-type, and the last one on its line decides. The
        person's own `--kv bf16` stayed behind the format that was asked for, so Hy4.1 stored bf16 for q4. Every
        spelling gives way on every program, in the profile's arguments and in the person's own."""
        spellings = (["--kv", "bf16"], ["--kv=bf16"], ["--kv-type", "bf16"], ["--kv-type=bf16"], ["--kv", "fp8", "--kv-type=bf16"])
        checked = 0
        for age in ("new", "old"):
            for name, cfg in self.configs(age).items():
                row = RUNNERS[name][1]
                for word in ("q4", "q8"):
                    given = given_for(row, word, age == "new")
                    if given is None:                    # the older program does not store it: the Matrix checks the refusal
                        continue
                    flags = [given] if given[:1] and given[0].startswith("--") else []
                    for spelled in spellings:
                        for where in ("args", "user_args"):
                            with self.subTest(family=name, program=age, kv=word, spelled=spelled, where=where):
                                own = {**cfg, "args": list(cfg["args"]), "user_args": ["--seed", "7"]}
                                own[where] = [*own[where], *spelled, *self.NOT_A_FORMAT]
                                before = copy.deepcopy(own)
                                out = self.start(own, "--kv-type", word)
                                self.assertEqual(own, before)
                                line = out["args"] + out["user_args"]                 # the engine's line: the person's words come last
                                self.assertEqual(kv_words(line), flags)             # one format, the one that was asked for
                                self.assertEqual(out["user_args"], [word for word in own["user_args"] if word not in ("--kv", "--kv-type")
                                                                    and not word.startswith(("--kv=", "--kv-type=")) and word not in ("bf16", "fp8")])
                                for kept in self.NOT_A_FORMAT:
                                    self.assertIn(kept, out[where])
                                report = self.report(out, line)
                                self.assertEqual((report["type"], report["effective"], report["bits"]), (word, word, BITS[word]))
                                self.assertNotIn("note", report)
                                kept = self.start(own, "--kv-type", "auto")          # auto keeps every word of the profile
                                self.assertEqual((kept["args"], kept["user_args"]), (own["args"], own["user_args"]))
                                checked += 1
        older = sum(word in NATIVE[runner[1]] for runner in RUNNERS.values() for word in ("q4", "q8"))
        self.assertEqual(checked, (2 * len(RUNNERS) + older) * len(spellings) * 2)   # every program that has the flag, every older one that stores the format

    def test_hy41_keeps_the_format_against_the_persons_kv(self):
        """A Hy4.1 that has the flag reads `--kv` as `--kv-type`. The person's arguments name bf16, the start asks for
        q4: the program gets q4 alone, whichever source asked."""
        cfg = {**self.configs("new")["Hy4.1-Flash"], "user_args": ["--kv", "bf16"]}
        for words, variables, source in ((("--kv-type", "q4"), {}, "--kv-type"), ((), {"TUNDRA_KV_TYPE": "q4"}, "TUNDRA_KV_TYPE"),
                                         ((), {"STRATA_KV_TYPE": "q4"}, "STRATA_KV_TYPE")):
            out = self.start(cfg, *words, env=variables)
            self.assertEqual(out["user_args"], [], source)
            self.assertEqual(kv_words(out["args"] + out["user_args"]), [["--kv-type", "q4"]], source)
            self.assertEqual(out[modular_env.MARK]["kv"]["source"], source)
            self.assertEqual(self.report(out, out["args"] + out["user_args"])["effective"], "q4", source)
        out = self.start({**cfg, "kv_type": "q4"})
        self.assertEqual(kv_words(out["args"] + out["user_args"]), [["--kv-type", "q4"]])
        kept = self.start(cfg)                                                       # nothing asked: the person's word runs
        self.assertIs(kept, cfg)
        self.assertEqual(self.report(cfg, cfg["args"] + cfg["user_args"])["effective"], "bf16")

    def test_every_spelling_gives_way_and_nothing_is_written_twice(self):
        cases = {                                        # more words of the profile, the person's own words, the format asked
            "Qwen4-35B-A3B": (["--kv=fp16", "--kv", "k8v4", "--kv-type", "q4"], ["--kv", "k8v4", "--temp", "0.7"], "bf16"),
            "Qwen3.8-Flash-Next": (["--kv-type=fp16"], ["--kv=q4_0"], "fp8"),
            "Muse-Glimmer-1.5-30B (SM86)": (["--kv-type", "q4", "--kv-type=int8"], ["--kv", "q4"], "q8"),
            "Muse-Glimmer-1.5-30B": (["--kv", "q5_0", "--kv-type", "fp8"], ["--kv", "nvfp4"], "q4"),
            "Inkling-2-Mini": (["--kv", "k8v4", "--kv-dtype=fp16", "--kv-type", "q4"], ["--kv-dtype", "k8v4"], "q8"),
            "Mistral-5-Nano-95B (SM86)": (["--kv-type", "q4"], ["--kv", "q8"], "bf16"),
            "Mistral-5-Nano-95B": (["--kv", "q4_0", "--kv=bf16"], ["--kv-type", "q4_0"], "q8"),
            "DeepSeek-V4.1-Flash": (["--kv-type", "q8"], ["--kv=q8"], "q4"),
        }
        seen = set()
        for age in ("new", "old"):
            configs = self.configs(age)
            for name, (more, person, word) in cases.items():
                cfg, given = configs[name], given_for(RUNNERS[name][1], word, age == "new")
                if given is None:                        # the older program does not store it: the Matrix checks the refusal
                    continue
                seen.add(tuple(given))
                own = {**cfg, "args": [*more, *cfg["args"]], "user_args": [*person, "--seed", "7"]}
                before = copy.deepcopy(own)
                out = self.start(own, "--kv-type", word)
                self.assertEqual(own, before, (name, age))
                self.assertEqual(out["args"], without_kv(cfg["args"]) + given, (name, age))
                self.assertEqual(out["user_args"], ["--temp", "0.7", "--seed", "7"] if "--temp" in person else ["--seed", "7"], (name, age))
                self.assertEqual(kv_words(out["args"] + out["user_args"]), [given] if given else [], (name, age))
                kept = self.start(own, "--kv-type", "auto")                         # auto keeps every word of the profile
                self.assertEqual((kept["args"], kept["user_args"]), (own["args"], own["user_args"]), (name, age))
        for given in (("--kv", "bf16"), ("--kv", "fp8"), ("--kv-type", "q8"), ("--kv-type", "int8"), ("--kv-type", "q4"), ("--kv", "q4_0"),
                      ("--kv", "k8v8"), ("--kv-type", "bf16"), ("--kv", "q8_0"), ()):
            self.assertIn(given, seen)                   # the flag on the programs that have it, their own words on the older ones

    def test_the_only_format_of_a_program_needs_no_flag(self):
        """Nano SM86 stores bf16 and has no flag for it. Its own word is still taken out: one format, as asked."""
        for age, given in (("old", []), ("new", ["--kv-type", "bf16"])):
            cfg = self.configs(age)["Mistral-5-Nano-95B (SM86)"]
            own = {**cfg, "args": [*cfg["args"], "--kv-type", "q4"], "user_args": ["--kv", "q8"]}
            out = self.start(own, "--kv-type", "bf16")
            self.assertEqual((out["args"], out["user_args"]), (cfg["args"] + given, []), age)
            self.assertEqual(self.report(out), {"type": "bf16", "origin": "command", "source": "--kv-type", "engine": given,
                                                "effective": "bf16", "bits": 16}, age)

    def test_hy41_takes_the_format_from_one_place(self):
        """The older Hy4.1 reads a variable, the one with the flag reads the flag. Whichever it is, the other is out
        of the way: the profile's variables and the person's own, and a flag the profile wrote."""
        person = {"STRATA_HY4_FLASH_KV": "f32", "STRATA_HY4_FLASH_KV_F32": "1", "HOME": "/home/me"}
        for age in ("old", "new"):
            cfg = self.configs(age)["Hy4.1-Flash"]
            own = {**cfg, "env": {"STRATA_HY4_FLASH_KV": "f32", "TUNDRA_HY4_FLASH_KV": "q8", "TUNDRA_HY4_FLASH_KV_F32": "1",
                                  "STRATA_HY4_FLASH_NO_REUSE": "1"},
                   "args": [*cfg["args"], "--kv-type", "q4"]}
            for word in ("q8", "fp16"):
                out = self.start(own, "--kv-type", word)
                self.assertEqual(out["env"], {"STRATA_HY4_FLASH_NO_REUSE": "1"}, (age, word))
                if age == "new":                                                   # the flag: no variable says otherwise
                    self.assertEqual(out["args"], cfg["args"] + ["--kv-type", word], word)
                    self.assertEqual(modular_env.engine_env(dict(person), out), {"HOME": "/home/me"}, word)
                    self.assertNotIn("layout", self.report(out), word)             # the flag's q8 is the narrow row
                else:                                                              # the variable, in the older program's word
                    self.assertEqual(out["args"], cfg["args"], word)
                    self.assertEqual(modular_env.engine_env(dict(person), out),
                                     {"STRATA_HY4_FLASH_KV": {"q8": "q8_0", "fp16": "f16"}[word], "HOME": "/home/me"}, word)
                    self.assertEqual(self.report(out).get("layout"), "legacy" if word == "q8" else None, word)
            kept = self.start(own, "--kv-type", "auto")
            self.assertEqual((kept["env"], kept["args"]), (own["env"], own["args"]), age)
            self.assertEqual(modular_env.engine_env(dict(person), kept), person, age)
        out = self.start(own, "--kv-type", "fp8")                                  # a format only the flag names
        self.assertEqual(out["args"], cfg["args"] + ["--kv-type", "fp8"])
        self.assertEqual(modular_env.engine_env(dict(person), out), {"HOME": "/home/me"})

    def test_the_flag_of_another_family_in_the_same_program_does_not_count(self):
        """`tundra` runs Qwen4 and Hy4.1. A `tundra` whose Qwen4 parser has --kv-type and whose Hy4.1 does not would
        skip the flag in silence on a Hy4.1 start: Hy4.1 is asked by the words of its own parser."""
        mixed = self.root / "mixed"
        mixed.mkdir()
        (mixed / "tundra").write_bytes(HAS_FLAG)
        cfg = {**self.configs("old")["Hy4.1-Flash"], "exe": str(mixed / "tundra")}
        for word in FORMATS[1:]:
            given = given_for("hy41", word, False)
            if given is None:
                error = self.refused(cfg, "--kv-type", word)
                self.assertTrue(error.endswith(f": tundra stores the KV cache as fp16, q8 and does not take --kv-type {word} yet"), error)
            else:
                self.assertEqual(self.start(cfg, "--kv-type", word)[modular_env.MARK]["kv"]["engine"], given, word)
        qwen4 = {**self.configs("old")["Qwen4-35B-A3B"], "exe": str(mixed / "tundra")}
        for word in FORMATS[1:]:                                                   # Qwen4 keeps its own words on every program
            self.assertEqual(self.start(qwen4, "--kv-type", word)[modular_env.MARK]["kv"]["engine"], NATIVE["qwen4"][word], word)


class GlimmerPair(Programs):
    """Glimmer SM86 is two programs: glimmer_serve.py lists the words after --kv-type, the runner stores
    the format. A format goes out as `--kv-type FORMAT` only when both take it. Any other pair gets the words of
    before: q4, int8 for q8, and a refusal for fp16, bf16 and fp8."""

    NAME = "Muse-Glimmer-1.5-30B (SM86)"

    def pair(self, script: str, runner: str):
        """(the run config, the frontend) of a `script` glimmer_serve.py beside a `runner` program."""
        return self.configs(runner)[self.NAME], self.root / script / "glimmer_serve.py"

    def start_pair(self, cfg: dict, frontend: Path, word: str) -> dict:
        with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
            return modular_env.apply(cfg, asked("--kv-type", word))

    def test_both_programs_have_to_take_the_format(self):
        for script, runner in (("new", "new"), ("new", "old"), ("old", "new"), ("old", "old")):
            cfg, frontend = self.pair(script, runner)
            both = (script, runner) == ("new", "new")
            with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
                self.assertEqual(modular_env.kv_sm86_words(cfg), SERVE_NEW if both else SERVE_OLD, (script, runner))
            for word in FORMATS[1:]:
                with self.subTest(script=script, runner=runner, kv=word):
                    given = ["--kv-type", word] if both else NATIVE["glimmer-sm86"].get(word)
                    if given is None:
                        with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
                            error = errors_of(modular_env.apply, cfg, asked("--kv-type", word))[0]
                        self.assertEqual(error, f"--kv-type {word}: Glimmer: tundra-glimmer-sm86 stores the KV cache as q8, q4 "
                                                f"and does not take --kv-type {word} yet")
                        continue
                    out = self.start_pair(cfg, frontend, word)
                    self.assertEqual(kv_words(out["args"]), [given])
                    self.assertEqual(out[modular_env.MARK]["kv"]["engine"], given)
                    self.assertEqual(out[modular_env.MARK]["kv"]["stored"], word)

    def test_the_words_are_read_from_the_parser_and_not_from_the_text(self):
        """A frontend of before whose text only mentions the new words, in its docstring and in a comment, lists
        q4, int8 and auto: the list is read from the `choices` of its parser."""
        folder = self.root / "talks"
        folder.mkdir()
        text = frontend_text(SERVE_OLD, False, "Later: --kv-type fp16, bf16, fp8, q8.") + '# "--kv-type", choices=("fp16", "bf16", "fp8", "q8")\n'
        (folder / "glimmer_serve.py").write_text(text, encoding="utf-8")
        cfg = self.configs("new")[self.NAME]
        frontend = folder / "glimmer_serve.py"
        with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
            self.assertEqual(modular_env.glimmer_frontend_words(), SERVE_OLD)
            self.assertEqual(modular_env.kv_sm86_words(cfg), SERVE_OLD)
            self.assertTrue(errors_of(modular_env.apply, cfg, asked("--kv-type", "fp8"))[0].endswith("does not take --kv-type fp8 yet"))
        self.assertEqual(kv_words(self.start_pair(cfg, frontend, "q8")["args"]), [["--kv-type", "int8"]])

    def test_a_frontend_that_lists_no_words_passes_every_word_on(self):
        folder = self.root / "open"
        folder.mkdir()
        (folder / "glimmer_serve.py").write_text(
            'import argparse\nparser = argparse.ArgumentParser()\nparser.add_argument("--kv-type", "--kv", dest="kv_type")\n', encoding="utf-8")
        cfg, frontend = self.configs("new")[self.NAME], folder / "glimmer_serve.py"
        with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
            self.assertEqual(modular_env.glimmer_frontend_words(), ())
            self.assertEqual(modular_env.kv_sm86_words(cfg), (*mf.KV_TYPES, *mf.KV_ALIASES))
        for word in FORMATS[1:]:
            self.assertEqual(kv_words(self.start_pair(cfg, frontend, word)["args"]), [["--kv-type", word]], word)
        (folder / "glimmer_serve.py").write_text("import argparse\nparser = argparse.ArgumentParser()\n", encoding="utf-8")
        with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):   # no such flag at all: nothing is handed over
            self.assertIs(modular_env.glimmer_frontend_words(), False)
            self.assertEqual(modular_env.kv_sm86_words(cfg), SERVE_OLD)
            self.assertTrue(errors_of(modular_env.apply, cfg, asked("--kv-type", "fp16"))[0].endswith("does not take --kv-type fp16 yet"))

    def test_a_frontend_that_cannot_be_read(self):
        """The frontend's own parser then decides: a format of before goes in the word of before."""
        cfg = self.configs("new")[self.NAME]
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "glimmer_serve.py").write_text("def main(:\n", encoding="utf-8")
        for frontend in (self.root / "missing" / "glimmer_serve.py", broken / "glimmer_serve.py"):
            with mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
                self.assertIsNone(modular_env.glimmer_frontend_words())
                self.assertEqual(modular_env.kv_sm86_words(cfg), SERVE_OLD)
            for word, given in (("fp16", ["--kv-type", "fp16"]), ("fp8", ["--kv-type", "fp8"]), ("q8", ["--kv-type", "int8"]),
                                ("q4", ["--kv-type", "q4"])):
                self.assertEqual(kv_words(self.start_pair(cfg, frontend, word)["args"]), [given], word)

    def test_the_frontend_is_the_one_beside_the_programs(self):
        frontend = modular_env.glimmer_frontend()
        self.assertEqual(frontend.name, "glimmer_serve.py")
        self.assertIn(frontend.parent, (REPO, REPO / "engine/src/glimmer/sm86"))

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_model_dir_with_the_bundled_sm86_frontend(self):
        from strata_cli import cli
        cfg = self.configs("new")[self.NAME]
        self.assertIn("--model-dir", cfg["args"])
        formats = modular_env.kv_sm86_words(cfg)
        for word in ("auto", "fp16", "bf16", "fp8", "q8", "int8", "q4"):
            words = ["--model-dir", "/m", "--kv-type", word]
            cli._validate_glimmer_sm86_args(words, None, formats)
            self.assertEqual(words[-1], word)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_the_profiles_own_word_is_checked_in_any_case(self):
        """serve checks the arguments it hands to glimmer_serve.py: the words of this build, in any case,
        forwarded in lower case, and --kv as --kv-type, the spelling every frontend has."""
        from strata_cli import cli
        self.assertEqual(cli._GLIMMER_SM86_KV, SERVE_OLD)
        base = ["--model-dir", "/m"]
        for flag in ("--kv-type", "--kv"):
            for word in ("q4", "Q4", "INT8", "Auto"):
                words = [*base, flag, word]
                cli._validate_glimmer_sm86_args(words)
                self.assertEqual(words, [*base, "--kv-type", word.lower()], (flag, word))
            for word in ("fp16", "BF16", "q8", "q4_0", "nvfp4"):                  # the pair of before takes its three words
                with self.assertRaises(cli.ProfileError) as refused:
                    cli._validate_glimmer_sm86_args([*base, flag, word])
                self.assertEqual((str(refused.exception), refused.exception.exit_code),
                                 ("Glimmer SM86 --kv-type takes q4, int8, auto in this build", 2), (flag, word))
            for word in ("fp16", "BF16", "Q8_0", "e4m3", "int8"):                 # a pair that takes every format lists its own
                words = [*base, flag, word]
                cli._validate_glimmer_sm86_args(words, None, SERVE_NEW)
                self.assertEqual(words, [*base, "--kv-type", word.lower()], (flag, word))
            with self.assertRaises(cli.ProfileError):
                cli._validate_glimmer_sm86_args([*base, flag, "nvfp4"], None, SERVE_NEW)
        words = [*base, "--kv-type", "fp8"]                                        # the format --kv-type settled was checked already
        cli._validate_glimmer_sm86_args(words, "fp8")
        self.assertEqual(words, [*base, "--kv-type", "fp8"])
        with self.assertRaises(cli.ProfileError) as twice:                         # --kv and --kv-type are one option
            cli._validate_glimmer_sm86_args([*base, "--kv", "q4", "--kv-type", "q4"])
        self.assertEqual(str(twice.exception), "Duplicate Glimmer SM86 option: --kv-type")
        for flag in ("--kv-type", "--kv"):                                         # `FLAG=WORD`, as the command line takes it: the same option, two words for the frontend
            for word, takes in (("q4", SERVE_OLD), ("INT8", SERVE_OLD), ("fp8", SERVE_NEW), ("Q8", SERVE_NEW), ("bf16", SERVE_NEW)):
                words = [*base, f"{flag}={word}", "--capacity", "4096"]
                cli._validate_glimmer_sm86_args(words, None, takes)
                self.assertEqual(words, [*base, "--kv-type", word.lower(), "--capacity", "4096"], (flag, word))
            with self.assertRaises(cli.ProfileError) as refused:                   # a word the build does not take: refused by name, as in two words
                cli._validate_glimmer_sm86_args([*base, f"{flag}=fp8"])
            self.assertEqual(str(refused.exception), "Glimmer SM86 --kv-type takes q4, int8, auto in this build", flag)
            for words, message in (([*base, f"{flag}="], "Check Glimmer SM86 frontend arguments"),
                                   ([*base, f"{flag}=q4", "--kv-type", "q4"], "Duplicate Glimmer SM86 option: --kv-type"),
                                   ([*base, "--kv", "q4", f"{flag}=q4"], "Duplicate Glimmer SM86 option: --kv-type")):
                with self.assertRaises(cli.ProfileError) as refused:
                    cli._validate_glimmer_sm86_args(words)
                self.assertEqual((str(refused.exception), refused.exception.exit_code), (message, 2), words)
        with self.assertRaises(cli.ProfileError) as other:                         # the other options keep their two words
            cli._validate_glimmer_sm86_args([*base, "--capacity=4096"])
        self.assertEqual(str(other.exception), "Check Glimmer SM86 frontend arguments")


class Unreadable(Programs):
    """A program whose file cannot be read: not on this disk, or empty. Its own parser then decides, when it stops at
    a flag it does not know. Hy4.1 and the portable Glimmer program skip such a flag, so there the start stops."""

    def test_a_program_that_cannot_be_read(self):
        for name, cfg in self.configs("old").items():
            row, program = RUNNERS[name][1], RUNNERS[name][2]
            for gone in ("missing", "empty"):
                exe = self.root / gone / program
                exe.parent.mkdir(exist_ok=True)
                if gone == "empty":
                    exe.write_bytes(b"")
                config = {**cfg, "exe": str(exe)}
                for word in FORMATS[1:]:
                    native = NATIVE[row].get(word)
                    with self.subTest(family=name, program=gone, kv=word):
                        if native is None and row in SKIPS_UNKNOWN_FLAGS:
                            error = self.refused(config, "--kv-type", word)
                            self.assertTrue(error.startswith(f"--kv-type {word}: "), error)
                            self.assertTrue(error.endswith(f": {program} could not be read to see that it takes --kv-type {word}"), error)
                            continue
                        out = self.start(config, "--kv-type", word)
                        given = ["--kv-type", word] if native is None else native
                        stored = stored_for(row, word, given) if native is None else word
                        self.assertEqual(out[modular_env.MARK]["kv"], mark_of(word, "command", "--kv-type", given, stored, native is None))


class Shown(Programs):
    """The format is named where a person looks: the server's first lines, the plan, /v1/status."""

    def test_the_lines_of_the_start(self):
        cfg = self.configs("new")["Qwen4-35B-A3B"]
        self.assertEqual(modular_env.lines(self.start(cfg)), [])
        self.assertEqual(modular_env.lines(self.start(cfg, "--kv-type", "q4")),
                         ["[strata] KV cache (qwen4): q4, 4 bits a value (--kv-type); the engine gets --kv q4_0"])
        self.assertEqual(modular_env.lines(self.start({**cfg, "kv_type": "fp8"})),
                         ['[strata] KV cache (qwen4): fp8, 8 bits a value (the run config\'s "kv_type"); the engine gets --kv fp8'])
        self.assertEqual(modular_env.lines(self.start(cfg, env={"TUNDRA_KV_TYPE": "bf16"})),
                         ["[strata] KV cache (qwen4): bf16, 16 bits a value (TUNDRA_KV_TYPE); the engine gets --kv bf16"])
        self.assertEqual(modular_env.lines(self.start(cfg, env={"STRATA_KV_TYPE": "bf16"})),      # the name that was set, not another
                         ["[strata] KV cache (qwen4): bf16, 16 bits a value (STRATA_KV_TYPE); the engine gets --kv bf16"])
        self.assertEqual(modular_env.lines(self.start({**cfg, "env": {"TUNDRA_KV_TYPE": "q4"}})),
                         ['[strata] KV cache (qwen4): q4, 4 bits a value (TUNDRA_KV_TYPE in the run config\'s "env"); the engine gets --kv q4_0'])
        self.assertEqual(modular_env.lines(self.start({**cfg, "kv_type": "q4"}, "--kv-type", "auto")),
                         ["[strata] KV cache (qwen4): auto (--kv-type); the profile's arguments and the engine's rule stay"])
        self.assertEqual(modular_env.lines(self.start({**cfg, "kv_type": "auto"})),
                         ['[strata] KV cache (qwen4): auto (the run config\'s "kv_type"); the profile\'s arguments and the engine\'s rule stay'])
        self.assertEqual(modular_env.lines(self.start(cfg, env={"TUNDRA_KV_TYPE": "auto"})),
                         ["[strata] KV cache (qwen4): auto (TUNDRA_KV_TYPE); the profile's arguments and the engine's rule stay"])
        both = modular_env.lines(self.start(cfg, "--kv-type", "q8", "--no-tools"))   # the other flags keep their own line
        self.assertEqual(both, ["[strata] modular flags (qwen4): --no-tools",
                                "[strata] KV cache (qwen4): q8, 8 bits a value (--kv-type); the engine gets --kv int8"])
        for age, given in (("new", "--kv-type fp16"), ("old", "STRATA_HY4_FLASH_KV=f16")):
            hy41 = self.configs(age)["Hy4.1-Flash"]
            self.assertEqual(modular_env.lines(self.start(hy41, "--kv", "fp16")),
                             [f"[strata] KV cache (hy41): fp16, 16 bits a value (--kv-type); the engine gets {given}"])
        nano = self.configs("new")["Mistral-5-Nano-95B"]                            # the line names the format that is stored
        self.assertEqual(modular_env.lines(self.start(nano, "--kv-type", "fp16")),
                         ["[strata] KV cache (nano): fp16, stored as bf16, 16 bits a value (--kv-type); the engine gets --kv-type fp16"])

    def test_nano_says_that_fp16_is_stored_as_bf16(self):
        """Both Nano programs of the contract keep fp16 as bf16. The report says what is stored, and an
        older Nano, which has no fp16, refuses it."""
        for name in ("Mistral-5-Nano-95B", "Mistral-5-Nano-95B (SM86)"):
            row = RUNNERS[name][1]
            out = self.start(self.configs("new")[name], "--kv-type", "fp16")
            self.assertEqual(out[modular_env.MARK]["kv"], mark_of("fp16", "command", "--kv-type", ["--kv-type", "fp16"], "bf16"), name)
            self.assertEqual(self.report(out), {"type": "fp16", "origin": "command", "source": "--kv-type", "engine": ["--kv-type", "fp16"],
                                                "effective": "bf16", "bits": 16, "note": "fp16 is stored as bf16 by this program"}, name)
            self.assertIsNone(modular_env.kv_mismatch(self.report(out)), name)       # a note, not a refusal
            self.assertEqual(modular_env.kv_named(out), "bf16", name)                # the estimate counts bf16
            self.assertEqual(modular_env.kv_given(out), (True, "bf16"), name)
            error = self.refused(self.configs("old")[name], "--kv-type", "fp16")
            self.assertTrue(error.endswith(f"stores the KV cache as {', '.join(NATIVE[row])} and does not take --kv-type fp16 yet"), error)
            same = self.start(self.configs("new")[name], "--kv-type", "bf16")
            self.assertNotIn("note", self.report(same), name)

    def test_auto_reports_the_word_the_profile_names(self):
        """With auto the profile's own word runs: the report reads it from the engine's arguments, for the bits."""
        own = {"Qwen4-35B-A3B": (["--kv", "int8"], "q8"), "Qwen3.8-Flash-Next": (["--kv", "int8"], "q8"),
               "Hy4.1-Flash": (["STRATA_HY4_FLASH_KV=q8_0"], "q8"), "Muse-Glimmer-1.5-30B (SM86)": (["--kv-type", "auto"], "auto"),
               "Muse-Glimmer-1.5-30B": (["--kv", "q8_0"], "q8"), "Inkling-2-Mini": (["--kv-dtype", "fp8"], "fp8"),
               "Mistral-5-Nano-95B (SM86)": ([], "auto"), "Mistral-5-Nano-95B": (["--kv", "q8_0"], "q8"),
               "DeepSeek-V4.1-Flash": ([], "auto")}
        for age in ("new", "old"):
            for name, cfg in self.configs(age).items():
                engine, word = own[name]
                for out, origin, source in ((cfg, "default", ""), (self.start(cfg, "--kv-type", "auto"), "command", "--kv-type"),
                                            (self.start({**cfg, "kv_type": "auto"}), "run_config", "kv_type"),
                                            (self.start(cfg, env={"STRATA_KV_TYPE": "auto"}), "environment", "STRATA_KV_TYPE")):
                    expect = {"type": "auto", "origin": origin, "source": source, "engine": engine, "effective": word, "bits": BITS[word]}
                    if name == "Hy4.1-Flash":                                       # q8 under the variable is the wider row
                        expect["layout"] = "legacy"
                    self.assertEqual(self.report(out), expect, (name, age, origin))
        configs = self.configs("old")
        qwen4 = configs["Qwen4-35B-A3B"]                                            # the arguments as they will run win over the config's
        self.assertEqual(modular_env.kv_report(qwen4, [*qwen4["args"], "--kv", "k8v4"], {})["effective"], "k8v4")
        self.assertIsNone(modular_env.kv_report(qwen4, [*qwen4["args"], "--kv", "k8v4"], {})["bits"])
        self.assertEqual(modular_env.kv_report(qwen4, ["--native", "m.gguf"], {})["effective"], "auto")
        inkling = configs["Inkling-2-Mini"]
        self.assertEqual(modular_env.kv_report(inkling, ["--native", "m.gguf", "--kv", "k8v8"], {})["effective"], "q8")
        hy41 = configs["Hy4.1-Flash"]                                               # the person's own variable wins over the profile's
        self.assertEqual(modular_env.kv_report(hy41, None, {"TUNDRA_HY4_FLASH_KV": "f16"})["effective"], "fp16")
        self.assertEqual(modular_env.kv_report({**hy41, "env": {}}, None, {})["effective"], "auto")
        self.assertEqual(modular_env.kv_report({}, None, {}),
                         {"type": "auto", "origin": "default", "source": "", "engine": [], "effective": "auto", "bits": None})
        for native, word in (("int8", "q8"), ("q8_0", "q8"), ("k8v8", "q8"), ("f16", "fp16"), ("Q4_0", "q4"), ("fp8_e4m3", "fp8")):
            self.assertEqual(modular_env.kv_word(native), word)
        for native in ("k8v4", "q5_0", "nvfp4", "f32", "", None):
            self.assertIsNone(modular_env.kv_word(native), native)

    def test_the_report_reads_the_line_as_the_program_reads_it(self):
        """The last word on the line decides, whichever flag it is under, and `FLAG=WORD` is
        read like `FLAG WORD`. Inkling's --kv-dtype was read before --kv, and --kv-type=FMT was not read at all."""
        configs = self.configs("new")
        cases = (                                        # the program, its line, the words that name a format, the format then stored
            ("Inkling-2-Mini", ["--kv-dtype", "fp8", "--kv", "fp16"], ["--kv-dtype", "fp8", "--kv", "fp16"], "fp16"),
            ("Inkling-2-Mini", ["--kv", "fp16", "--kv-dtype", "fp8"], ["--kv", "fp16", "--kv-dtype", "fp8"], "fp8"),
            ("Inkling-2-Mini", ["--kv-dtype=fp8", "--kv-type=q4"], ["--kv-dtype", "fp8", "--kv-type", "q4"], "q4"),
            ("Inkling-2-Mini", ["--kv-type", "q4", "--kv=k8v8"], ["--kv-type", "q4", "--kv", "k8v8"], "q8"),
            ("Qwen4-35B-A3B", ["--kv=q4_0"], ["--kv", "q4_0"], "q4"),
            ("Qwen4-35B-A3B", ["--kv", "int8", "--kv=fp16"], ["--kv", "int8", "--kv", "fp16"], "fp16"),
            ("Qwen3.8-Flash-Next", ["--kv=INT8"], ["--kv", "INT8"], "q8"),
            ("Hy4.1-Flash", ["--kv-type=fp8"], ["--kv-type", "fp8"], "fp8"),
            ("Hy4.1-Flash", ["--kv-type", "q4", "--kv", "bf16"], ["--kv-type", "q4", "--kv", "bf16"], "bf16"),
            ("Muse-Glimmer-1.5-30B (SM86)", ["--kv-type=INT8"], ["--kv-type", "INT8"], "q8"),
            ("Muse-Glimmer-1.5-30B", ["--kv", "q8_0", "--kv-type=fp8"], ["--kv", "q8_0", "--kv-type", "fp8"], "fp8"),
            ("Mistral-5-Nano-95B (SM86)", ["--kv-type=fp16"], ["--kv-type", "fp16"], "bf16"),
            ("Mistral-5-Nano-95B", ["--kv=q4_0", "--kv-type", "fp16"], ["--kv", "q4_0", "--kv-type", "fp16"], "bf16"),
            ("DeepSeek-V4.1-Flash", ["--kv-type=q8"], ["--kv-type", "q8"], "q8"),
        )
        for name, line, engine, word in cases:
            cfg = {**configs[name], "env": {}}
            argv = [*without_kv(cfg["args"]), *line, "--kv-resident", "4096"]
            report = self.report(cfg, argv)
            self.assertEqual(report, {"type": "auto", "origin": "default", "source": "", "engine": engine, "effective": word,
                                      "bits": BITS[word]}, (name, line))
        hy41 = configs["Hy4.1-Flash"]                    # the flag of a Hy4.1 that has it wins over its variable; an older one reads the variable alone
        self.assertEqual(self.report(hy41, [*hy41["args"], "--kv-type", "q4"])["effective"], "q4")
        older = self.configs("old")["Hy4.1-Flash"]
        self.assertEqual(self.report(older, [*older["args"], "--kv-type", "q4"])["effective"], "q8")
        self.assertEqual(self.report(older, [*older["args"], "--kv-type", "q4"])["engine"], ["STRATA_HY4_FLASH_KV=q8_0"])

    def test_hy41_reads_its_own_variable_letter_for_letter(self):
        """Hy4.1 compares STRATA_HY4_FLASH_KV with its own words letter for letter: q8_0, q8, Q8_0, f16, fp16, F16,
        f32, fp32, F32 (kv_cache.cu). On any other text it says so and runs f16. The report read the variable in
        lower case and with the words of --kv-type: it said q8 for Q8, and q4, fp8 and bf16 for words the program
        does not read. It reads the text as the program does, on a program with --kv-type and on one before it."""
        name = modular_env.KV_ENV
        self.assertEqual(name, "STRATA_HY4_FLASH_KV")
        plain = {"type": "auto", "origin": "default", "source": ""}
        for age in ("new", "old"):
            hy41 = {**self.configs(age)["Hy4.1-Flash"], "env": {}}
            for text in ("Q8", "q4", "fp8", "bf16", "Q4", "int8", "fp8_e4m3", "Fp16", "q8_0 ", " f16", "nope", "", " "):   # set to nothing: read too
                report = modular_env.kv_report(hy41, None, {name: text})
                self.assertEqual(report, {**plain, "engine": [f"{name}={text}"], "effective": "fp16", "bits": 16,
                                          "note": f"{name}={text} is not q8_0, f16 or f32: the program runs f16"}, (age, text))
                self.assertIsNone(modular_env.kv_mismatch(report), (age, text))    # said, not refused: with auto the program decides
            for text in ("q8_0", "q8", "Q8_0"):                                    # the program's own q8: the wider row of before
                self.assertEqual(modular_env.kv_report(hy41, None, {name: text}),
                                 {**plain, "engine": [f"{name}={text}"], "effective": "q8", "bits": 8, "layout": "legacy"}, (age, text))
            for text in ("f16", "fp16", "F16"):
                self.assertEqual(modular_env.kv_report(hy41, None, {name: text}),
                                 {**plain, "engine": [f"{name}={text}"], "effective": "fp16", "bits": 16}, (age, text))
            for text in ("f32", "fp32", "F32"):                                    # no format of --kv-type: named as the program names it
                self.assertEqual(modular_env.kv_report(hy41, None, {name: text}),
                                 {**plain, "engine": [f"{name}={text}"], "effective": "f32", "bits": None}, (age, text))
            for own in ({"TUNDRA_HY4_FLASH_KV": "Q8"}, {name: "Q8", name + "_F32": "1"}):   # the brand's other name, and the text wins over _F32 as in the program
                self.assertEqual(modular_env.kv_report(hy41, None, own)["note"], f"{name}=Q8 is not q8_0, f16 or f32: the program runs f16", (age, own))
            self.assertEqual(modular_env.kv_report(hy41, None, {name: "", name + "_F32": "1"})["effective"], "fp16", age)   # an empty text is read before _F32 too
            profile = modular_env.kv_report({**hy41, "env": {"TUNDRA_HY4_FLASH_KV": "bf16"}}, None, {})   # the profile's "env": the same reading
            self.assertEqual((profile["effective"], profile["bits"]), ("fp16", 16), age)
            self.assertEqual(modular_env.kv_report(hy41, None, {name + "_F32": "1"})["effective"], "f32", age)
            self.assertEqual(modular_env.kv_report(hy41, None, {})["effective"], "auto", age)
        new, old = (self.configs(age)["Hy4.1-Flash"] for age in ("new", "old"))
        flag = modular_env.kv_report({**new, "env": {}}, [*new["args"], "--kv-type", "q4"], {name: "Q8"})   # the flag of a program that has it decides
        self.assertEqual((flag["effective"], flag["engine"]), ("q4", ["--kv-type", "q4"]))
        self.assertNotIn("note", flag)
        for cfg, given in ((new, ["--kv-type", "q8"]), (old, [f"{name}=q8_0"])):   # a format that was asked for: the server names it, the person's text does not run
            report = self.report(self.start(cfg, "--kv-type", "q8", env={name: "Q8"}), None, {name: "Q8"})
            self.assertEqual((report["type"], report["effective"], report["engine"]), ("q8", "q8", given))
            self.assertNotIn("note", report)

    def test_a_line_that_names_another_format_stops_the_start(self):
        """The report is read from the arguments as they will run. When they name another format than the
        one that was asked for, the report says so and the start stops: it does not print the format that was asked."""
        for name, cfg in self.configs("new").items():
            row = RUNNERS[name][1]
            out = self.start(cfg, "--kv-type", "q4")
            self.assertIsNone(modular_env.kv_mismatch(self.report(out)), name)
            line = [*out["args"], "--kv=bf16" if row != "inkling" else "--kv-dtype=fp16"]       # a word that came in after the start settled
            report = self.report(out, line)
            other = "bf16" if row != "inkling" else "fp16"
            self.assertEqual((report["type"], report["effective"], report["bits"]), ("q4", other, 16), name)
            self.assertEqual(report["note"], f"asked for q4, the engine's arguments name {other}", name)
            self.assertEqual(modular_env.kv_mismatch(report), report["note"], name)
        self.assertIsNone(modular_env.kv_mismatch({}))
        self.assertIsNone(modular_env.kv_mismatch({"note": "fp16 is stored as bf16 by this program"}))


@unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
class Cli(Programs):
    """Through the real command line: `strata_cli.cli.main`, the way bin/tundra starts it."""

    def setUp(self):
        super().setUp()
        self.env = mock.patch.dict(os.environ, {"STRATA_PROFILE_DIR": str(self.root / "profiles"),
                                                "STRATA_RUNTIME_DIR": str(self.root / "runtime"), "STRATA_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in ("HY4_FLASH_KV", "HY4_FLASH_KV_F32"):
            for prefix in ("TUNDRA_", "STRATA_"):
                os.environ.pop(prefix + name, None)
        forget()
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json"):
            (tokenizer / name).write_text("{}", encoding="utf-8")

    def saved(self, age: str, change=None, tag: str = "") -> dict:
        """name -> (the run config, its file). `change(name, cfg)` gives the config that is written."""
        out = {}
        for at, (name, cfg) in enumerate(self.configs(age).items()):
            cfg["tokenizer"] = str(self.root / "tokenizer")
            if change is not None:
                cfg = change(name, cfg)
            path = self.root / f"{age}-{tag}{at}.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            out[name] = (cfg, path)
        return out

    def run_cli(self, *words, env=None, frontend=None):
        """(exit code, stdout, stderr) of one command line: a process of its own, with `env` set."""
        from strata_cli.cli import main
        forget()
        out, err = io.StringIO(), io.StringIO()
        beside = mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend) if frontend else contextlib.nullcontext()
        with mock.patch.dict(os.environ, env or {}), beside, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch("serve.server.main", side_effect=AssertionError("server started")):
            try:
                code = main(list(words))
            except SystemExit as exc:
                code = exc.code
        forget()
        return code, out.getvalue(), err.getvalue()

    def frontend_of(self, path: Path) -> Path:
        return path.parent / path.name.split("-")[0] / "glimmer_serve.py"

    def plan(self, path: Path, *words, env=None) -> dict:
        code, out, err = self.run_cli("serve", "--config", str(path), "--plan", "--output", "json", *words, env=env,
                                      frontend=self.frontend_of(path))
        self.assertEqual(code, 0, out + err)
        return json.loads(out)["plan"]

    def stopped(self, path: Path, *words, env=None) -> str:
        """The message of a plan that is refused with exit code 2, as a JSON answer."""
        code, out, err = self.run_cli("serve", "--config", str(path), "--plan", "--output", "json", *words, env=env,
                                      frontend=self.frontend_of(path))
        self.assertEqual(code, 2, out + err)
        self.assertNotIn("Traceback", out + err)
        body = json.loads(out)
        self.assertEqual((body["ok"], body["error"]["code"]), (False, 2))
        return body["error"]["message"]

    def test_a_glimmer_profile_names_the_format_with_an_equals_sign(self):
        """`"args": ["--kv-type=fp8"]` in a Glimmer SM86 profile stopped `serve --plan` with "Check Glimmer SM86
        frontend arguments"; the same words apart, `--kv-type fp8`, passed. Both are one option: the frontend gets
        --kv-type FORMAT in two words, and a word the pair does not take is refused by name either way."""
        name = "Muse-Glimmer-1.5-30B (SM86)"

        def profile(age: str, own: list, tag: str) -> Path:
            def change(model, cfg):
                return {**cfg, "args": [*without_kv(cfg["args"]), *own]} if model == name else cfg
            return self.saved(age, change, tag)[name][1]

        for at, (age, own, given, stored) in enumerate((
                ("new", ["--kv-type=fp8"], ["--kv-type", "fp8"], "fp8"), ("new", ["--kv-type", "fp8"], ["--kv-type", "fp8"], "fp8"),
                ("new", ["--kv=q8"], ["--kv-type", "q8"], "q8"), ("new", ["--kv", "q8"], ["--kv-type", "q8"], "q8"),
                ("new", ["--kv-type=FP8"], ["--kv-type", "fp8"], "fp8"), ("new", ["--kv=INT8"], ["--kv-type", "int8"], "q8"),
                ("old", ["--kv-type=q4"], ["--kv-type", "q4"], "q4"), ("old", ["--kv=INT8"], ["--kv-type", "int8"], "q8"))):
            plan = self.plan(profile(age, own, f"eq{at}-"))
            self.assertEqual(kv_words(plan["server_argv"]), [given], (age, own))    # what glimmer_serve.py is started with
            self.assertEqual((plan["kv_type"], plan["kv"]["effective"]), ("auto", stored), (age, own))
        every = "Glimmer SM86 --kv-type takes " + ", ".join(SERVE_NEW) + " in this build"
        before = "Glimmer SM86 --kv-type takes q4, int8, auto in this build"
        for at, (age, own, message) in enumerate((
                ("old", ["--kv-type=fp8"], before), ("old", ["--kv-type", "fp8"], before), ("old", ["--kv=q8"], before),
                ("new", ["--kv-type=nvfp4"], every), ("new", ["--kv-type="], "Check Glimmer SM86 frontend arguments"),
                ("new", ["--kv=q4", "--kv-type=q4"], "Duplicate Glimmer SM86 option: --kv-type"),
                ("new", ["--capacity=4096"], "Check Glimmer SM86 frontend arguments"))):
            self.assertEqual(self.stopped(profile(age, own, f"no{at}-")), message, (age, own))

    def test_the_plan_names_the_format_for_every_family(self):
        for name, (cfg, path) in self.saved("new").items():
            family, row, _ = RUNNERS[name]
            plain = self.plan(path)
            self.assertEqual((plain["kv_type"], plain["kv"]["origin"], plain["kv"]["source"]), ("auto", "default", ""), name)
            self.assertLessEqual({"origin", "source", "engine", "effective", "bits"}, set(plain["kv"]), name)
            self.assertFalse([line for line in plain["notes"] if "KV cache" in line], name)
            auto = self.plan(path, "--kv-type", "auto")                             # auto that was typed: the same engine line
            self.assertEqual((auto["engine_argv"], auto["server_argv"]), (plain["engine_argv"], plain["server_argv"]), name)
            self.assertEqual((auto["kv_type"], auto["kv"]["origin"], auto["kv"]["source"], auto["kv"]["effective"]),
                             ("auto", "command", "--kv-type", plain["kv"]["effective"]), name)
            self.assertIn(f"[strata] KV cache ({family}): auto (--kv-type); the profile's arguments and the engine's rule stay", auto["notes"])
            for word in FORMATS[1:]:
                with self.subTest(family=name, kv=word):
                    given = given_for(row, word, True)
                    stored = stored_for(row, word, given)
                    plan = self.plan(path, "--kv-type", word)
                    self.assertEqual(plan["kv_type"], word)
                    expect = {"origin": "command", "source": "--kv-type", "engine": given, "effective": stored, "bits": BITS[stored]}
                    if stored != word:
                        expect["note"] = f"{word} is stored as {stored} by this program"
                    self.assertEqual(plan["kv"], expect)
                    self.assertEqual(kv_words(plan["engine_argv"]), [given])       # once, in the words the program takes
                    self.assertEqual(without_kv(plan["engine_argv"]), without_kv(plain["engine_argv"]))
                    kept = f", stored as {stored}" if stored != word else ""
                    self.assertIn(f"[strata] KV cache ({family}): {word}{kept}, {BITS[stored]} bits a value (--kv-type); the engine gets "
                                  + " ".join(given), plan["notes"])
                    if row == "glimmer-sm86":                                      # the frontend's own line carries it too
                        self.assertEqual(kv_words(plan["server_argv"]), [given])
                    else:
                        self.assertEqual(plan["server_argv"], plain["server_argv"])

    def test_the_run_config_and_the_variable_reach_the_plan(self):
        for name, (cfg, path) in self.saved("new").items():
            row = RUNNERS[name][1]
            named = self.root / f"new-named-{path.name}"
            named.write_text(json.dumps({**cfg, "kv_type": "Q8_0"}), encoding="utf-8")
            kept = self.root / f"new-kept-{path.name}"
            kept.write_text(json.dumps({**cfg, "kv_type": "auto"}), encoding="utf-8")
            block = self.root / f"new-block-{path.name}"
            block.write_text(json.dumps({**cfg, "env": {**(cfg.get("env") or {}), "TUNDRA_KV_TYPE": "fp8"}}), encoding="utf-8")
            for target, words, variables, word, origin, source in (
                    (path, (), {"TUNDRA_KV_TYPE": "q4"}, "q4", "environment", "TUNDRA_KV_TYPE"),
                    (path, (), {"STRATA_KV_TYPE": "int4"}, "q4", "environment", "STRATA_KV_TYPE"),
                    (path, (), {"TUNDRA_KV_TYPE": "auto", "STRATA_KV_TYPE": "q4"}, "auto", "environment", "TUNDRA_KV_TYPE"),
                    (named, (), {}, "q8", "run_config", "kv_type"),
                    (named, (), {"TUNDRA_KV_TYPE": "q4"}, "q8", "run_config", "kv_type"),
                    (named, ("--kv", "fp16"), {"TUNDRA_KV_TYPE": "q4"}, "fp16", "command", "--kv-type"),
                    (named, ("--kv-type=auto",), {"TUNDRA_KV_TYPE": "q4"}, "auto", "command", "--kv-type"),
                    (kept, (), {"TUNDRA_KV_TYPE": "q4"}, "auto", "run_config", "kv_type"),
                    (block, (), {}, "fp8", "profile_env", "TUNDRA_KV_TYPE"),
                    (block, (), {"STRATA_KV_TYPE": "q4"}, "q4", "environment", "STRATA_KV_TYPE")):
                with self.subTest(family=name, words=words, variables=variables, config=target.name):
                    plan = self.plan(target, *words, env=variables)
                    self.assertEqual((plan["kv_type"], plan["kv"]["origin"], plan["kv"]["source"]), (word, origin, source))
                    if word != "auto":
                        given = given_for(row, word, True)
                        self.assertEqual(plan["kv"]["engine"], given)
                        self.assertEqual(kv_words(plan["engine_argv"]), [given])
                        self.assertEqual(plan["kv"]["bits"], BITS[stored_for(row, word, given)])
                    else:                                                          # the profile's own word runs
                        self.assertEqual(kv_words(plan["engine_argv"]), kv_words(self.plan(path)["engine_argv"]))

    def test_the_persons_kv_gives_way_in_the_engine_line(self):
        """Through the command line, on every program that has the flag. The person's own `--kv bf16`
        and the profile's `--kv=bf16` are behind the format that was asked for on the engine's line. The program
        reads --kv as --kv-type and the last one decides: it stored bf16 for q4."""
        def person(name, cfg):
            return {**cfg, "user_args": ["--kv", "bf16"]}

        def inline(name, cfg):
            return {**cfg, "args": [*cfg["args"], "--kv=bf16"]}

        for tag, change in (("person", person), ("inline", inline)):
            for name, (cfg, path) in self.saved("new", change, tag).items():
                given = given_for(RUNNERS[name][1], "q4", True)
                for words, variables, origin in ((("--kv-type=q4",), {}, "command"), ((), {"TUNDRA_KV_TYPE": "q4"}, "environment"),
                                                 ((), {"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": "q4"}, "environment")):
                    with self.subTest(family=name, config=tag, words=words, variables=variables):
                        plan = self.plan(path, *words, env=variables)
                        self.assertEqual(kv_words(plan["engine_argv"]), [given])
                        self.assertEqual(plan["kv"], {"origin": origin, "source": "--kv-type" if words else next(
                            name for name, text in variables.items() if text), "engine": given, "effective": "q4", "bits": 4})
        cfg, path = self.saved("new", person, "own")["Hy4.1-Flash"]                 # nothing asked: the person's word runs, and the plan says so
        plan = self.plan(path)
        self.assertEqual(kv_words(plan["engine_argv"]), [["--kv", "bf16"]])
        self.assertEqual((plan["kv_type"], plan["kv"]["engine"], plan["kv"]["effective"], plan["kv"]["bits"]),
                         ("auto", ["--kv", "bf16"], "bf16", 16))

    def test_flags_that_only_begin_like_a_format_stay(self):
        """--kv-resident, --kv-swa, --kv-grow and --kv-offload are not a KV format: they stay on the engine's line."""
        other = ["--kv-resident", "4096", "--kv-swa", "ring", "--kv-grow", "--kv-offload=ram"]

        def change(name, cfg):
            return {**cfg, "args": [*cfg["args"], *other]} if RUNNERS[name][1] != "glimmer-sm86" else cfg   # its frontend takes a closed list

        for name, (cfg, path) in self.saved("new", change, "other").items():
            if RUNNERS[name][1] == "glimmer-sm86":
                continue
            plan = self.plan(path, "--kv-type", "q4")
            for word in other:
                self.assertIn(word, plan["engine_argv"], name)
            self.assertEqual(kv_words(plan["engine_argv"]), [given_for(RUNNERS[name][1], "q4", True)], name)

    def test_an_empty_variable_does_not_hide_the_older_name(self):
        """In a process of its own, the way bin/tundra starts: terminal/strata.py folds TUNDRA_ names
        into STRATA_ names first, and an empty TUNDRA_KV_TYPE wiped STRATA_KV_TYPE=q4 there."""
        cfg, path = self.saved("new")["Qwen4-35B-A3B"]
        env = {key: value for key, value in os.environ.items() if not key.startswith(("TUNDRA_", "STRATA_"))}
        env.update(STRATA_PROFILE_DIR=str(self.root / "profiles"), STRATA_RUNTIME_DIR=str(self.root / "runtime"), STRATA_API_KEY="",
                   PYTHONDONTWRITEBYTECODE="1", STRATA_KV_TYPE="q4")
        for empty in ("", "  "):
            done = subprocess.run([sys.executable, str(TERMINAL / "strata.py"), "serve", "--config", str(path), "--plan", "--output", "json"],
                                  env={**env, "TUNDRA_KV_TYPE": empty}, cwd=str(self.root), capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            plan = json.loads(done.stdout)["plan"]
            self.assertEqual((plan["kv_type"], plan["kv"]["origin"], plan["kv"]["source"]), ("q4", "environment", "STRATA_KV_TYPE"), repr(empty))
            self.assertEqual(kv_words(plan["engine_argv"]), [["--kv", "q4_0"]], repr(empty))

    def test_a_wrong_format_stops_with_exit_code_2_and_the_list(self):
        """The word of the source that decides is checked, in the plan and at a real start alike."""
        cfg, path = self.saved("new")["Qwen4-35B-A3B"]
        wrong = self.root / "new-wrong.json"
        wrong.write_text(json.dumps({**cfg, "kv_type": "q5"}), encoding="utf-8")
        for target, words, variables, start, got in (
                (path, ("--kv-type", "q5"), {}, "--kv-type: ", "q5"), (path, ("--kv", "q5"), {}, "--kv: ", "q5"),
                (path, ("--kv=bad", "--kv-type=q4"), {}, "--kv: ", "bad"),                         # every flag on the line is checked
                (path, (), {"TUNDRA_KV_TYPE": "q5"}, "TUNDRA_KV_TYPE: ", "q5"),
                (path, (), {"STRATA_KV_TYPE": "q5"}, "STRATA_KV_TYPE: ", "q5"),
                (path, (), {"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": "q5"}, "STRATA_KV_TYPE: ", "q5"),
                (wrong, (), {}, '"kv_type": ', "q5"), (wrong, (), {"TUNDRA_KV_TYPE": "q4"}, '"kv_type": ', "q5")):
            message = start + f"one of {LISTED} is expected, got '{got}'"
            for output in ((), ("--output", "json")):
                code, out, err = self.run_cli("serve", "--config", str(target), "--plan", *output, *words, env=variables)
                self.assertEqual(code, 2, (words, variables, out, err))
                said = json.loads(out)["error"]["message"] if out.startswith("{") else out + err   # a JSON answer, or plain words
                self.assertIn(message, said, (words, variables))
                self.assertNotIn("Traceback", out + err)
            code, out, err = self.run_cli("serve", "--config", str(target), *words, env=variables)   # a real start stops the same way
            self.assertEqual(code, 2, (words, variables, out, err))
            self.assertIn(message, out + err, (words, variables))
        for target, words, variables, word in ((wrong, ("--kv-type", "q4"), {}, "q4"), (wrong, ("--kv-type", "auto"), {}, "auto"),
                                               (path, ("--kv-type", "q4"), {"TUNDRA_KV_TYPE": "q5"}, "q4"),
                                               (path, (), {"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q5"}, "q4")):
            self.assertEqual(self.plan(target, *words, env=variables)["kv_type"], word, (words, variables))   # below the source that decides nothing is read
        code, out, err = self.run_cli("serve", "--config", str(path), "--plan", "--kv-type")
        self.assertEqual(code, 2)
        self.assertIn("--kv-type: a value is expected", err)
        code, out, err = self.run_cli("status", "--kv-type", "q4")                  # serve's flag: other commands do not take it
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --kv-type q4", err)

    def test_a_format_the_program_does_not_store_stops_with_exit_code_2(self):
        for name, (cfg, path) in self.saved("old").items():
            row, program = RUNNERS[name][1], RUNNERS[name][2]
            named = self.root / f"old-named-{path.name}"
            for word in FORMATS[1:]:
                if given_for(row, word, False) is not None:
                    continue
                with self.subTest(family=name, kv=word):
                    message = f"{program} stores the KV cache as {', '.join(NATIVE[row]) or 'one format of its own'} and does not take --kv-type {word} yet"
                    code, out, err = self.run_cli("serve", "--config", str(path), "--plan", "--kv-type", word, frontend=self.frontend_of(path))
                    self.assertEqual(code, 2, (out, err))
                    self.assertIn(message, out + err)
                    for words, variables, start in ((("--kv", word), {}, f"--kv-type {word}: "), ((), {"TUNDRA_KV_TYPE": word}, f"TUNDRA_KV_TYPE={word}: "),
                                                    ((), {"STRATA_KV_TYPE": word}, f"STRATA_KV_TYPE={word}: ")):
                        said = self.stopped(path, *words, env=variables)
                        self.assertTrue(said.startswith(start) and said.endswith(message), said)
                    named.write_text(json.dumps({**cfg, "kv_type": word}), encoding="utf-8")
                    said = self.stopped(named)
                    self.assertTrue(said.startswith(f'"kv_type": "{word}": ') and said.endswith(message), said)

    def test_a_line_that_names_another_format_is_refused(self):
        """The plan reads the engine's arguments as they will run. When they name another format than the
        one that was asked for, the plan stops with exit code 2: it does not say that the format asked for runs."""
        from serve import server
        cfg, path = self.saved("new")["Hy4.1-Flash"]
        real = server.engine_args
        with mock.patch.object(server, "engine_args", side_effect=lambda cfg, **kw: [*real(cfg, **kw), "--kv", "bf16"]):
            self.assertEqual(self.stopped(path, "--kv-type", "q4"), "--kv-type: asked for q4, the engine's arguments name bf16")
            code, out, err = self.run_cli("serve", "--config", str(path), "--plan", "--kv-type", "q4", frontend=self.frontend_of(path))
            self.assertEqual(code, 2, out + err)
            self.assertIn("--kv-type: asked for q4, the engine's arguments name bf16", out + err)
            kept = self.plan(path)                                                  # auto asks for nothing: the line is reported as it is
            self.assertEqual((kept["kv_type"], kept["kv"]["engine"], kept["kv"]["effective"]), ("auto", ["--kv", "bf16"], "bf16"))

    def test_glimmer_sm86_reads_the_profiles_word_in_any_case(self):
        """Through the command line. The profile's own word goes to glimmer_serve.py in lower case and
        under --kv-type. A pair of before takes its three words, a pair of the contract every word it lists."""
        name = "Muse-Glimmer-1.5-30B (SM86)"

        def own(flag: str, word: str):
            def change(family, cfg):
                if family != name:
                    return cfg
                args = list(cfg["args"])
                at = args.index("--kv-type")
                args[at:at + 2] = [flag, word]
                return {**cfg, "args": args}
            return change

        for age, taken, refused in (("new", ("INT8", "Q4", "FP16", "bf16", "q8", "Auto", "E4M3"), ("nvfp4",)),
                                    ("old", ("INT8", "Q4", "Auto"), ("FP16", "bf16", "q8", "fp8"))):
            listed = ", ".join(SERVE_NEW if age == "new" else SERVE_OLD)
            for flag in ("--kv-type", "--kv"):
                for word in taken:
                    cfg, path = self.saved(age, own(flag, word), f"own{flag.strip('-')}{word}")[name]
                    plan = self.plan(path)
                    self.assertEqual(kv_words(plan["server_argv"]), [["--kv-type", word.lower()]], (age, flag, word))
                    self.assertEqual((plan["kv_type"], plan["kv"]["engine"]), ("auto", [flag, word]), (age, flag, word))
                    self.assertEqual(plan["kv"]["effective"], mf.kv_type(word), (age, flag, word))
                for word in refused:
                    cfg, path = self.saved(age, own(flag, word), f"no{flag.strip('-')}{word}")[name]
                    self.assertEqual(self.stopped(path), f"Glimmer SM86 --kv-type takes {listed} in this build", (age, flag, word))
        cfg, path = self.saved("old", own("--kv", "Q4"), "asked")[name]             # a format that is asked for replaces the profile's word
        for word, given in (("q4", ["--kv-type", "q4"]), ("q8", ["--kv-type", "int8"])):
            plan = self.plan(path, "--kv-type", word)
            self.assertEqual((kv_words(plan["engine_argv"]), kv_words(plan["server_argv"])), ([given], [given]), word)
        self.assertEqual(self.stopped(path, "--kv-type", "fp16"),
                         "--kv-type fp16: Glimmer: tundra-glimmer-sm86 stores the KV cache as q8, q4 and does not take --kv-type fp16 yet")

    def test_serve_help_names_the_flag(self):
        code, out, err = self.run_cli("serve", "--help")
        self.assertEqual(code, 0, err)
        self.assertIn("--kv-type auto|fp16|bf16|fp8|q8|q4", out)
        for name in VARIABLES:
            self.assertIn(name, out)
        self.assertIn('"kv_type"', out)


@unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
class Server(Programs):
    """The API server by itself: its own flag, /v1/status, and the environment it gives the engine."""

    def test_the_status_carries_the_format(self):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, parse_config_text
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        self.assertNotIn("kv_type", svc.v1_status())                               # a service that was not told: the keys are absent
        self.assertNotIn("kv", svc.v1_status())
        text = json.dumps({"exe": "/b/tundra", "arch": "qwen4exp_q4_lite", "args": ["--native", "/m/q4.gguf", "--kv", "int8"],
                           "kv_type": "q4"})
        cfg = modular_env.apply(parse_config_text(text, "run.json"), {})            # the server's own reading keeps the key
        svc.kv = modular_env.kv_report(cfg, None, {})
        status = svc.v1_status()
        self.assertEqual(status["kv_type"], "q4")
        self.assertEqual(status["kv"], {"origin": "run_config", "source": "kv_type", "engine": ["--kv", "q4_0"], "effective": "q4", "bits": 4})
        svc.kv = modular_env.kv_report({"exe": "/b/tundra", "args": ["--native", "/m/q4.gguf", "--kv", "int8"]}, None, {})
        status = svc.v1_status()
        self.assertEqual((status["kv_type"], status["kv"]),
                         ("auto", {"origin": "default", "source": "", "engine": ["--kv", "int8"], "effective": "q8", "bits": 8}))
        nano = self.start(self.configs("new")["Mistral-5-Nano-95B"], "--kv-type", "fp16")      # the status says what is stored
        svc.kv = self.report(nano)
        status = svc.v1_status()
        self.assertEqual((status["kv_type"], status["kv"]["effective"], status["kv"]["note"]),
                         ("fp16", "bf16", "fp16 is stored as bf16 by this program"))

    def test_the_engine_does_not_get_the_variables_of_the_format(self):
        """A run config whose "env" names TUNDRA_KV_TYPE: the name was merged back into the
        engine's environment after the person's own was scrubbed. An engine that reads the variable (the Glimmer SM86
        runner does) then took a format the start had settled otherwise."""
        from serve import server
        with mock.patch.dict(os.environ, {"TUNDRA_KV_TAIL": "32"}), mock.patch.object(server, "rttime_limit_note", side_effect=Parsed):
            with self.assertRaises(Parsed):
                server._main(["--engine", "strata", "--config", str(self.root / "run.json"), "--kv-tail=0"])
            settled = modular_env.settled(os.environ)
            self.assertEqual((settled.kv_tail, settled.kv_tail_flag), (0, True))
        names = [prefix + name for prefix in ("TUNDRA_", "STRATA_") for name in ("KV_TYPE", "KV_TYPE_FLAG")]
        person = {"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "q4", "TUNDRA_KV_TYPE_FLAG": "1", "STRATA_KV_TYPE_FLAG": "1"}
        for name, cfg in self.configs("new").items():
            row = RUNNERS[name][1]
            block = {**(cfg.get("env") or {}), "TUNDRA_KV_TYPE": "q8", "STRATA_KV_TYPE": "q8", "TUNDRA_KV_TYPE_FLAG": "1",
                     "GLIMMER_KV": "int8", "STRATA_TEST_KEEP": "1"}
            own = {**cfg, "env": block}
            for words, word, origin in ((("--kv-type", "fp8"), "fp8", "command"), ((), "q8", "profile_env"), (("--kv-type", "auto"), "auto", "command")):
                with self.subTest(family=name, words=words):
                    started = self.start(own, *words)
                    self.assertEqual((started[modular_env.MARK]["kv"]["type"], started[modular_env.MARK]["kv"]["origin"]), (word, origin))
                    with mock.patch.dict(os.environ, person):
                        env = server.child_env(started)
                    for gone in names:
                        self.assertNotIn(gone, env)
                    self.assertEqual((env.get("GLIMMER_KV"), env.get("STRATA_TEST_KEEP")), ("int8", "1"))   # a family's own variable stays
                    if row == "hy41":                                              # Hy4.1's own variable: kept for auto, out of the flag's way otherwise
                        self.assertEqual(env.get("STRATA_HY4_FLASH_KV"), "q8_0" if word == "auto" else None)
            with mock.patch.dict(os.environ, person):                              # a start that was told nothing: the names are still not handed on
                env = server.child_env(own)
            for gone in names:
                self.assertNotIn(gone, env, name)
        self.assertEqual(modular_env.scrub_kv({**person, "GLIMMER_KV": "q4", "STRATA_HY4_FLASH_KV": "q8_0", "PATH": "/bin"}),
                         {"GLIMMER_KV": "q4", "STRATA_HY4_FLASH_KV": "q8_0", "PATH": "/bin"})

    def test_the_servers_own_flag_is_handed_on_as_a_flag(self):
        """serve/server.py started by itself has the flag too. What was typed, auto too, is marked as a flag: it then
        wins over the config's "kv_type" and over the person's variables, as it does through `tundra serve`."""
        from serve import server

        class Parsed(Exception):
            """The command line was read: nothing more of the server runs."""

        names = [prefix + name for prefix in ("TUNDRA_", "STRATA_") for name in ("KV_TYPE", "KV_TYPE_FLAG")]
        config = str(self.root / "run.json")
        for words, word in ((["--kv-type", "INT8"], "q8"), (["--kv=auto"], "auto"), (["--kv", "fp16", "--kv-type=q4"], "q4")):
            with mock.patch.dict(os.environ, {"TUNDRA_KV_TYPE": "fp8", "STRATA_KV_TYPE": "fp8"}), \
                    mock.patch.object(server, "rttime_limit_note", side_effect=Parsed):
                with self.assertRaises(Parsed):
                    server._main(["--engine", "strata", "--config", config, *words])
                self.assertEqual([os.environ.get(name) for name in names], [word, "1", word, "1"], words)
                settled = modular_env.settled(os.environ)
                self.assertEqual((settled.kv_type, settled.kv_type_flag), (word, True), words)
        with mock.patch.dict(os.environ, {"TUNDRA_KV_TYPE": "fp8"}), mock.patch.object(server, "rttime_limit_note", side_effect=Parsed):
            for name in names[1:]:
                os.environ.pop(name, None)
            with self.assertRaises(Parsed):
                server._main(["--engine", "strata", "--config", config])           # nothing typed: the person's variable stays as it is
            self.assertEqual([os.environ.get(name) for name in names], ["fp8", None, None, None])

    def test_the_servers_own_flag_is_checked(self):
        """A wrong word stops serve/server.py with exit code 2, before anything starts. Every one on the line is checked."""
        env = {key: value for key, value in os.environ.items() if not key.startswith(("TUNDRA_", "STRATA_"))}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for words in (["--kv-type", "q5"], ["--kv=q5"], ["--kv=bad", "--kv-type", "q4"]):
            done = subprocess.run([sys.executable, str(TERMINAL / "serve/server.py"), "--engine", "mock", *words], env=env,
                                  cwd=str(self.root), capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 2, (words, done.stdout, done.stderr))
            self.assertIn(f"argument --kv-type/--kv: one of {LISTED} is expected, got '{words[-1].split('=')[-1] if words[0] != '--kv=bad' else 'bad'}'",
                          done.stderr, words)
            self.assertNotIn("Traceback", done.stderr)


class Prepare(Programs):
    """configs/prepare.py and configs/launch.py: a named format is written as the run config's "kv_type". auto writes
    no key, and auto that was typed is still handed to the server as a flag."""

    NAMES = ("qwen4", "flash", "hy40", "glimmer", "inkling", "nano", "nano-gguf", "dsv41")
    KV_NAMES = ("TUNDRA_KV_TYPE", "TUNDRA_KV_TYPE_FLAG", "STRATA_KV_TYPE", "STRATA_KV_TYPE_FLAG")

    def tree(self) -> Path:
        """Models and programs as prepare.py looks for them. The programs have --kv-type."""
        root = self.root / "tree"
        build = root / "build"
        build.mkdir(parents=True)
        for name in ("tundra", "tundra-vision", "tundra-hy4", "tundra-glimmer", "tundra-glimmer-sm86", "tundra-inkling",
                     "tundra-nemochonk", "tundra-nemochonk-sm86", "tundra-dsv41"):
            for file in (name, name + ".exe"):
                (build / file).write_bytes(HAS_FLAG + (HAS_HY41_FLAG if name in ("tundra", "tundra-hy4")
                                                       else READS_VARIABLE if name == "tundra-glimmer-sm86" else b""))
        files = {
            "qwen4": ("Qwen4-35B-A3B-00001-of-00002.gguf", "ngram/ple.gguf", "dflash2-q4_0-sel4.pack"),
            "flash": ("Flash-Next-00001-of-00002.gguf", "Flash-Next-00002-of-00002.gguf"),
            "hy40": ("Hy4-00001-of-00002.gguf", "mmproj-hy4.gguf"),
            "glimmer": ("gsq-rco-gguf/Muse-Glimmer.gguf", "gsq-rco-gguf/dflash-Muse.gguf"),
            "inkling": ("Inkling-2-Mini.gguf", "mmproj-Inkling.gguf", "dspark-Inkling.gguf"),
            "nano": ("UD-Q4_K_XL/Nano-00001.gguf",),
            "nano-gguf": ("UD-Q4_K_XL/Nano-00001.gguf", "mtp-nano.gguf", "mmproj-nano.gguf"),
            "dsv41": ("DS4-00001.gguf", "DS4-Engram.gguf", "mmproj-ds4.gguf"),
        }
        self.assertEqual(set(files), set(self.NAMES))
        for name, names in files.items():
            for file in names:
                path = root / "models" / name / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")
        return root

    def test_prepare_writes_the_key_only_for_a_named_format(self):
        prepare = load("tundra_prepare_kv_test", REPO / "configs/prepare.py")
        root = self.tree()
        frontend = self.root / "new" / "glimmer_serve.py"
        expect = {"qwen4": ["--kv", "q4_0"], "flash": ["--kv", "q4_0"], "hy40": ["--kv-type", "q4"], "glimmer": ["--kv-type", "q4"],
                  "inkling": ["--kv-type", "q4"], "nano": ["--kv-type", "q4"], "nano-gguf": ["--kv-type", "q4"],
                  "dsv41": ["--kv-type", "q4"]}
        with mock.patch.object(prepare, "ROOT", root), mock.patch.object(prepare.subprocess, "run"), \
                mock.patch.object(modular_env, "glimmer_frontend", return_value=frontend):
            for name in self.NAMES:
                plain = prepare.prepare(name, root / "build")
                self.assertNotIn("kv_tail", plain)
                self.assertEqual(json.dumps(prepare.prepare(name, root / "build", "auto", kv_tail=0)), json.dumps(plain))
                self.assertEqual(prepare.prepare(name, root / "build", "auto", kv_tail=128, k_type="kvarn6", v_type="kvarn4"),
                                 {**plain, "k_type": "kvarn6", "v_type": "kvarn4", "kv_tail": 128})
                self.assertNotIn("kv_type", plain, name)                           # the default: the run config of before
                for word in ("auto", "AUTO", " Auto ", None):                      # auto in any case, and no word at all
                    self.assertEqual(prepare.prepare(name, root / "build", word), plain, (name, word))
                for word in FORMATS[1:]:
                    self.assertEqual(prepare.prepare(name, root / "build", word), {**plain, "kv_type": word}, (name, word))
                for text, word in (("INT8", "q8"), ("Q4_0", "q4"), ("fp8_e4m3", "fp8"), (" F16 ", "fp16"), ("BF16", "bf16")):
                    self.assertEqual(prepare.prepare(name, root / "build", text)["kv_type"], word, (name, text))   # the canonical word is written
                self.assertIs(modular_env.apply(plain, {}), plain, name)           # ... and a start that changes nothing in it
                out = modular_env.apply(prepare.prepare(name, root / "build", "q4"), {})     # the start then puts the format in
                self.assertEqual(out[modular_env.MARK]["kv"], mark_of("q4", "run_config", "kv_type", expect[name]), name)
                self.assertEqual(out["args"], without_kv(plain["args"]) + expect[name], name)
                self.assertEqual(kv_words(out["args"]), [expect[name]], name)
            for wrong in ("q5", "k9v8", "", 8, True, ["q4"]):                      # a word that is no format is not written
                with self.assertRaises(ValueError) as refused:
                    prepare.prepare("qwen4", root / "build", wrong)
                self.assertTrue(str(refused.exception).startswith(f"kv: one of {LISTED} is expected, got "), refused.exception)
        self.assertEqual(prepare.kv_type("INT8"), "q8")

    def test_the_scripts_refuse_a_wrong_format_with_exit_code_2(self):
        env = {key: value for key, value in os.environ.items() if not key.startswith(("TUNDRA", "STRATA"))}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for script, first in (("prepare.py", "qwen4"), ("launch.py", "1")):
            for words in (["--kv-type", "q5"], ["--kv", "q5"], ["--kv-type=q5"], ["--kv=q5", "--kv-type", "q4"]):   # each one is checked
                done = subprocess.run([sys.executable, str(REPO / "configs" / script), first, *words], env=env, cwd=str(self.root),
                                      capture_output=True, text=True, timeout=120)
                self.assertEqual(done.returncode, 2, (script, words, done.stderr))
                self.assertIn(f"one of {LISTED} is expected, got 'q5'", done.stderr, (script, words))
                self.assertEqual(done.stdout, "", (script, words))
            done = subprocess.run([sys.executable, str(REPO / "configs" / script), "--help"], env=env, cwd=str(self.root),
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            for part in ("--kv-type", "--kv FORMAT", "how the KV cache is stored"):
                self.assertIn(part, done.stdout, script)
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["model.gguf", "new", "old", "pack"])   # nothing was written

    def weights(self) -> Path:
        """Hy4.1 weights as configs/launch.py looks for them."""
        weights = self.root / "weights"
        for file in ("Maya-S/Hy4.1-flash-00001-of-00002.gguf", "Engram/Hy4.1-flash-00002-of-00002.gguf", "Engram/scales.bf16"):
            (weights / file).parent.mkdir(parents=True, exist_ok=True)
            (weights / file).write_bytes(b"")
        return weights

    def launched(self, launch, *words, env=None, printed: bool = False):
        """(the run config, the server's environment) of `launch.py 1 *words` with `env` set. The server's start is
        caught: its config file is read and its environment kept. `printed`: --print-config, no start, no environment."""
        seen, out = {}, io.StringIO()

        def call(argv, **kw):
            seen["cfg"] = json.loads(Path(argv[argv.index("--config") + 1]).read_text(encoding="utf-8"))
            seen["env"], seen["argv"] = kw.get("env"), list(argv)
            return 0

        line = ["launch.py", "1", "--weights", str(self.weights()), "--no-vision", *(["--print-config"] if printed else []), *words]
        with mock.patch.object(sys, "argv", line), mock.patch.object(launch.subprocess, "call", side_effect=call), \
                mock.patch.dict(os.environ, {"ENGINE": str(self.root / "new" / "tundra"), "CUDA_VISIBLE_DEVICES": "0"}), \
                contextlib.redirect_stdout(out):
            for name in ("TUNDRA_HY4_CVEC", "STRATA_HY4_CVEC", "EXPERT_GIB"):         # the person's own settings stay out of it
                os.environ.pop(name, None)
            forget()
            os.environ.update(env or {})
            if printed:
                launch.main()
                return json.loads(out.getvalue()), None
            with self.assertRaises(SystemExit) as done:
                launch.main()
        self.assertEqual(done.exception.code, 0)
        self.assertEqual(seen["argv"][1:5], ["-m", "serve.server", "--engine", "strata"])
        return seen["cfg"], seen["env"]

    def test_auto_that_was_typed_wins_over_the_persons_variable(self):
        """`launch.py 1 --kv-type auto` wrote no key and started the server with the person's
        environment as it was: TUNDRA_KV_TYPE=q4 then decided a start that asked for auto. What is typed, auto too, is
        handed on as `tundra serve` hands a flag on, and the server reads it as one."""
        launch = load("tundra_launch_kv_test", REPO / "configs/launch.py")
        marks = {"TUNDRA_KV_TYPE_FLAG": "1", "STRATA_KV_TYPE_FLAG": "1"}
        for person in ({"TUNDRA_KV_TYPE": "q4"}, {"STRATA_KV_TYPE": "fp8"}, {"TUNDRA_KV_TYPE": "q4", "STRATA_KV_TYPE": "fp8"}, {}):
            for words in (("--kv-type", "auto"), ("--kv=auto",), ("--kv-type", "q4", "--kv-type", "auto")):
                with self.subTest(person=person, words=words):
                    cfg, env = self.launched(launch, *words, env=person)
                    self.assertNotIn("kv_type", cfg)
                    self.assertEqual({name: env.get(name) for name in self.KV_NAMES},
                                     {"TUNDRA_KV_TYPE": "auto", "STRATA_KV_TYPE": "auto", **marks})
                    out = modular_env.apply(cfg, env)                                # the server's own reading of what it was given
                    self.assertEqual(out[modular_env.MARK]["kv"], mark_of("auto", "command", "--kv-type", []))
                    self.assertEqual((out["args"], out["env"]), (cfg["args"], cfg["env"]))
                    self.assertEqual(self.report(out)["effective"], "q8")           # the launcher's own choice runs
                    self.assertEqual(modular_env.lines(out),
                                     ["[strata] KV cache (hy41): auto (--kv-type); the profile's arguments and the engine's rule stay"])
            with self.subTest(person=person, words=()):                              # nothing typed: the person's variable decides, as before
                cfg, env = self.launched(launch, env=person)
                self.assertNotIn("kv_type", cfg)
                self.assertEqual({name: env.get(name) for name in self.KV_NAMES}, {**dict.fromkeys(self.KV_NAMES), **person})
                out = modular_env.apply(cfg, env)
                if person:
                    name = "TUNDRA_KV_TYPE" if "TUNDRA_KV_TYPE" in person else "STRATA_KV_TYPE"
                    self.assertEqual(out[modular_env.MARK]["kv"], mark_of(person[name], "environment", name, ["--kv-type", person[name]]))
                else:
                    self.assertIs(out, cfg)
            for words, word in ((("--kv-type", "fp16"), "fp16"), (("--kv", "Q4_0"), "q4"), (("--kv-type=e4m3",), "fp8")):
                with self.subTest(person=person, words=words):                       # a named format: the key, and the flag's mark
                    cfg, env = self.launched(launch, *words, env=person)
                    self.assertEqual(cfg["kv_type"], word)
                    self.assertEqual({name: env.get(name) for name in self.KV_NAMES}, {"TUNDRA_KV_TYPE": word, "STRATA_KV_TYPE": word, **marks})
                    out = modular_env.apply(cfg, env)
                    self.assertEqual(out[modular_env.MARK]["kv"], mark_of(word, "command", "--kv-type", ["--kv-type", word]))
                    self.assertEqual(kv_words(out["args"]), [["--kv-type", word]])
                    self.assertNotIn("TUNDRA_HY4_FLASH_KV", out["env"])             # the launcher's own choice gave way
        self.assertEqual(launch.server_env(None, {"PATH": "/bin", "TUNDRA_KV_TYPE": "q4"}), {"PATH": "/bin", "TUNDRA_KV_TYPE": "q4"})
        self.assertEqual(launch.server_env("auto", {"PATH": "/bin", "TUNDRA_KV_TYPE": "q4"}),
                         {"PATH": "/bin", "TUNDRA_KV_TYPE": "auto", "STRATA_KV_TYPE": "auto", **marks})

    def test_a_printed_config_names_only_a_named_format(self):
        launch = load("tundra_launch_kv_print_test", REPO / "configs/launch.py")
        configs = {words: self.launched(launch, *words, printed=True)[0]
                   for words in ((), ("--kv-type", "auto"), ("--kv-type", "fp16"), ("--kv", "Q4_0"), ("--kv-type=e4m3",))}
        plain = configs[()]
        self.assertNotIn("kv_type", plain)
        self.assertEqual(configs[("--kv-type", "auto")], plain)
        for words, word in ((("--kv-type", "fp16"), "fp16"), (("--kv", "Q4_0"), "q4"), (("--kv-type=e4m3",), "fp8")):
            self.assertEqual(configs[words], {**plain, "kv_type": word})
        self.assertEqual(plain["env"]["TUNDRA_HY4_FLASH_KV"], "q8_0")               # the launcher's own choice, kept with auto
        self.assertEqual(modular_env.kv_report(plain, None, {})["effective"], "q8")
        for word, words in (("fp16", ("--kv-type", "fp16")), ("fp8", ("--kv-type=e4m3",))):
            out = modular_env.apply(configs[words], {})                             # the start replaces it with the format that was named
            self.assertNotIn("TUNDRA_HY4_FLASH_KV", out["env"])
            self.assertEqual(kv_words(out["args"]), [["--kv-type", word]])
            self.assertNotIn("STRATA_HY4_FLASH_KV", modular_env.engine_env({"STRATA_HY4_FLASH_KV": "q8_0"}, out))
        older = {**configs[("--kv-type", "fp16")], "exe": str(self.root / "old" / "tundra")}
        out = modular_env.apply(older, {})                                          # the older program reads the variable
        self.assertNotIn("TUNDRA_HY4_FLASH_KV", out["env"])
        self.assertEqual(kv_words(out["args"]), [])
        self.assertEqual(modular_env.engine_env({"STRATA_HY4_FLASH_KV": "q8_0"}, out)["STRATA_HY4_FLASH_KV"], "f16")

    def release(self, name: str, flags) -> Path:
        """A release folder with the engine program, and terminal/modular_flags.py with the text `flags` (None: no terminal folder)."""
        release = self.root / name
        release.mkdir()
        engine = release / ("tundra.exe" if os.name == "nt" else "tundra")
        engine.write_bytes(b"")
        engine.chmod(0o755)
        if flags is not None:
            (release / "terminal").mkdir()
            (release / "terminal" / "modular_flags.py").write_text(flags, encoding="utf-8")
        return release

    def run_launch(self, release: Path, *words):
        env = {key: value for key, value in os.environ.items() if not key.startswith(("TUNDRA", "STRATA")) and key != "ENGINE"}
        env.update(TUNDRA=str(release), CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, str(REPO / "configs/launch.py"), "1", "--no-vision", "--weights", str(self.weights()), *words],
                              env=env, cwd=str(self.root), capture_output=True, text=True, timeout=120)

    def test_the_launcher_reads_nothing_more_for_auto(self):
        """A release folder that holds only the programs (TUNDRA=...): the default needs no terminal folder there.
        A format that is named is read from the tree of the script."""
        release = self.release("release", None)
        engine = release / ("tundra.exe" if os.name == "nt" else "tundra")
        for words, word in (((), None), (("--kv-type", "auto"), None), (("--kv-type", "q4"), "q4"), (("--kv", "FP8_E4M3"), "fp8")):
            done = self.run_launch(release, "--print-config", *words)
            self.assertEqual(done.returncode, 0, (words, done.stderr))
            cfg = json.loads(done.stdout)
            self.assertEqual((cfg.get("kv_type"), cfg["exe"]), (word, str(engine.resolve())), words)

    def test_a_release_from_before_the_formats_refuses_a_named_one(self):
        """The server of the release reads the format with its own terminal/modular_flags.py. One from
        before --kv-type has no word for it and would drop it in silence: the launcher stops with exit code 2."""
        older = self.release("older", '"""The unified flags, before the KV formats."""\nENV_NAMES = ("TP", "EP")\n')
        broken = self.release("broken", "def (:\n")
        for release in (older, broken):
            for words in (("--kv-type", "q4"), ("--kv=FP16",), ("--print-config", "--kv-type", "q4")):
                done = self.run_launch(release, *words)
                self.assertEqual(done.returncode, 2, (release.name, words, done.stdout, done.stderr))
                self.assertIn(f"the release at {release.resolve()} does not take it (its terminal/modular_flags.py is from before the KV "
                              "formats). Update the release, or leave --kv-type out", done.stderr, (release.name, words))
                self.assertEqual(done.stdout, "", (release.name, words))
            for words in ((), ("--kv-type", "auto")):                               # nothing is asked of the older release
                done = self.run_launch(release, "--print-config", *words)
                self.assertEqual(done.returncode, 0, (release.name, words, done.stderr))
                self.assertNotIn("kv_type", json.loads(done.stdout))
        launch = load("tundra_launch_kv_release_test", REPO / "configs/launch.py")
        bare = self.release("bare", None)                                           # only the programs: no server to start there
        current = self.release("current", (TERMINAL / "modular_flags.py").read_text(encoding="utf-8"))
        for release, start, refused in ((older, True, True), (older, False, True), (bare, True, True), (bare, False, False),
                                        (current, True, False), (current, False, False)):
            with mock.patch.object(launch, "ROOT", release):
                for word in ("q4", "fp16"):
                    self.assertEqual(launch.kv_refusal(word, start) is not None, refused, (release.name, start, word))
                for word in (None, "auto"):
                    self.assertIsNone(launch.kv_refusal(word, start), (release.name, start, word))
        self.assertIsNone(launch.flags_of(older))
        self.assertIsNone(launch.flags_of(bare))
        self.assertEqual(launch.flags_of(current).kv_type("INT8"), "q8")
        self.assertEqual(launch.flags_of(REPO).kv_expected(), LISTED)


@unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
class Launch(Programs):
    """`tundra launch` takes the flag too. --kv-type is the contract's path: the plans of the launch
    count the format with the family's own word, and the run config gets "kv_type", which the server stores or
    refuses. --kv with a family's own word stays the family's path of before, and says "kv_type": "auto" so the
    choice of the launch stands against a TUNDRA_KV_TYPE of the environment. Mistral 5 Nano is the one family whose
    --kv goes the contract's path too: its engine picks the format by the context when no word reaches it, so a word
    that was typed is named to the engine at every start, or refused."""

    #: The launch family of each engine program, and a word its own --kv takes.
    FAMILY = {"Qwen4-35B-A3B": ("qwen", "q4_0"), "Qwen3.8-Flash-Next": ("qwen", "k8v4"), "Hy4.1-Flash": ("hy4-flash", "int8"),
              "Muse-Glimmer-1.5-30B (SM86)": ("glimmer", "q4_0"), "Muse-Glimmer-1.5-30B": ("glimmer", "q8_0"),
              "Inkling-2-Mini": ("inkling-2-mini", "k8v4"), "Mistral-5-Nano-95B (SM86)": ("nemochonk", "bf16"),
              "Mistral-5-Nano-95B": ("nemochonk", "q4_0"), "DeepSeek-V4.1-Flash": ("deepseek41", "fp16")}
    #: The family's own word the plans count each format with: the same bits, else the next larger. None: no K/V choice.
    PLAN = {
        ("qwen", None): {"fp16": "fp16", "bf16": "fp16", "fp8": "fp8", "q8": "int8", "q4": "q4_0"},
        ("glimmer", None): {"fp16": "fp16", "bf16": "fp16", "fp8": "q8_0", "q8": "q8_0", "q4": "q4_0"},
        ("nemochonk", None): {"fp16": "bf16", "bf16": "bf16", "fp8": "q8_0", "q8": "q8_0", "q4": "q4_0"},
        ("inkling-2-mini", None): {"fp16": "fp16", "bf16": "fp16", "fp8": "fp8", "q8": "k8v8", "q4": "k8v4"},
        ("inkling-2-mini", "hip"): {"fp16": "fp16", "bf16": "fp16", "fp8": "fp8", "q8": "fp8", "q4": "fp8"},
        ("hy4-flash", None): {"fp16": "fp16", "bf16": "fp16", "fp8": "int8", "q8": "int8", "q4": "int8"},
        ("deepseek41", None): dict.fromkeys(FORMATS[1:]),
        ("ling-3.2-air", None): dict.fromkeys(FORMATS[1:]),
    }
    #: The longest context of the Nano, in tokens.
    FULL = 262144

    @staticmethod
    def chosen(family, word=None, kv_type=None, backend=None):
        """The settings of `launch --family FAMILY [--kv WORD] [--kv-type FORMAT]`, with its notice."""
        from strata_cli.launch import settings as S
        s = S.LaunchSettings(family=family, model="x")
        if word or kv_type:
            S.ask_kv(s, word, kv_type)
        return s, S.settle_kv(s, backend)

    def test_the_flag_and_the_familys_own_word(self):
        from strata_cli.launch import cmd, settings as S
        for word, kv_type, kv, named, written, flags in (
                (None, "q4", "q4_0", "q4", "q4", "--kv-type q4"),              # the contract's path
                (None, "bf16", "fp16", "bf16", "bf16", "--kv-type bf16"),
                (None, "auto", None, None, "auto", "--kv-type auto"),          # auto that was typed is written: it stands against the variable
                ("q4", None, "q4_0", "q4", "q4", "--kv-type q4"),              # --kv with a word only the contract has
                ("q8", None, "int8", "q8", "q8", "--kv-type q8"),
                ("q4_0", None, "q4_0", None, "auto", "--kv q4_0"),             # --kv with the family's own word: the path of before
                ("fp8", None, "fp8", None, "auto", "--kv fp8"),
                ("k8v4", None, "k8v4", None, "auto", "--kv k8v4"),
                ("auto", None, "auto", None, "auto", "--kv auto"),
                (None, None, None, None, None, None)):                         # nothing typed: nothing written
            s, notice = self.chosen("qwen", word, kv_type)
            self.assertEqual((s.kv, S.kv_format(s), S.kv_run_config(s)), (kv, named, written), (word, kv_type))
            self.assertIsNone(notice, (word, kv_type))
            text = S.flags_text(s)
            if flags:
                self.assertIn(f" {flags} ", text, (word, kv_type))
            else:
                self.assertNotIn("--kv", text)
        with self.assertRaises(ValueError) as both:
            S.ask_kv(S.LaunchSettings(), "q4_0", "q4")
        self.assertEqual(str(both.exception), "--kv and --kv-type name the same setting: use one of them.")
        for text, word in {**ALIASES, **{name: name for name in FORMATS}}.items():
            self.assertEqual(cmd._kv_type(text.upper()), word, text)
            self.assertEqual(S.kv_type_word(f" {text} "), word, text)
        self.assertEqual(S.kv_type_words(), (*mf.KV_TYPES, *mf.KV_ALIASES))
        for text in WRONG:
            with self.assertRaises(argparse.ArgumentTypeError) as refused:
                cmd._kv_type(text)
            self.assertEqual(str(refused.exception), f"'{text}' is not a KV format. Choose one of: {', '.join(FORMATS)}.")
        self.assertEqual((cmd._kv_word("Q4"), cmd._kv_word("K8V4"), cmd._kv_word("int8")), ("q4", "k8v4", "int8"))
        with self.assertRaises(argparse.ArgumentTypeError):
            cmd._kv_word("nope")

    def test_the_plans_count_a_format_with_the_familys_word(self):
        from strata_cli.launch import settings as S
        for (family, backend), words in self.PLAN.items():
            for word in FORMATS[1:]:
                with self.subTest(family=family, backend=backend, kv=word):
                    self.assertEqual(S.kv_plan_word(family, word, backend), words[word])
                    s, notice = self.chosen(family, None, word, backend)
                    self.assertEqual((s.kv, s.kv_type), (words[word], word))
                    if words[word] is None or family == "glimmer":                 # the family's engine sizes the cache: said, not hidden.  Glimmer's plan has a word for the engine and counts no K/V bytes
                        self.assertEqual((notice.level, notice.text),
                                         ("warn", f"--kv-type {word}: the memory plan of this launch does not count the KV format of "
                                                  "this model family; its engine sizes the cache."))
                    elif family in ("inkling-2-mini", "nemochonk"):                # these plans get the format itself and count its own row
                        self.assertIsNone(notice)
                    elif S.KV_WORD_BITS[words[word]] != BITS[word] or (family == "hy4-flash" and BITS[word] != 16):
                        self.assertEqual((notice.level, notice.text),              # Hy4.1's plan has one 8-bit row, the wider one of its older q8_0
                                         ("warn", f"--kv-type {word}: the memory plan of this launch counts it as {words[word]}, the "
                                                  "nearest format this model family's plan has."))
                    else:                                                          # the row of the format itself
                        self.assertIsNone(notice)
            s, notice = self.chosen(family, None, "auto", backend)
            self.assertEqual((s.kv, s.kv_type, notice), (None, "auto", None), family)
        self.assertEqual(S.kv_plan_word("qwen", "auto"), None)
        self.assertEqual(S.kv_plan_word(None, "q8"), "int8")                         # no family yet: the Qwen words

    def test_a_variable_the_plan_did_not_count_is_said(self):
        """The plans of a launch that names no format do not read TUNDRA_KV_TYPE. The server does, so one line says it."""
        from strata_cli.launch import settings as S
        for variables, name, word in (({"TUNDRA_KV_TYPE": "q4"}, "TUNDRA_KV_TYPE", "q4"), ({"STRATA_KV_TYPE": "FP8"}, "STRATA_KV_TYPE", "fp8"),
                                      ({"TUNDRA_KV_TYPE": " ", "STRATA_KV_TYPE": "int4"}, "STRATA_KV_TYPE", "q4")):
            notice = S.kv_env_note(S.LaunchSettings(), variables)
            self.assertEqual((notice.level, notice.text, notice.next),
                             ("warn", f"{name}={word} is set: the server stores the KV cache as {word}, and the memory plan of this launch "
                                      "did not count it.", f"To plan with it, add --kv-type {word}."))
            for kv_type in ("auto", "q8"):                                           # a launch that names a format decides: nothing to say
                self.assertIsNone(S.kv_env_note(S.LaunchSettings(kv_type=kv_type), variables))
        for variables in ({}, {"TUNDRA_KV_TYPE": "auto"}, {"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": " "}):
            self.assertIsNone(S.kv_env_note(S.LaunchSettings(), variables), variables)
        notice = S.kv_env_note(S.LaunchSettings(), {"TUNDRA_KV_TYPE": "q5"})
        self.assertEqual((notice.text, notice.next),
                         (f"TUNDRA_KV_TYPE=q5 is not a KV format ({LISTED}): the server stops at its start with exit code 2, unless the "
                          "model's run config names a format.", "Unset TUNDRA_KV_TYPE, or name the format with --kv-type."))

    def launch_plan(self, *words, env=None):
        """(exit code, the plan or None, the error's words) of `tundra launch --plan *words` on a PC with one 24 GB card."""
        from launch_support import HW_24, Home, run_cli
        from strata_cli.launch.catalog import Catalog
        with Home(), mock.patch.dict(os.environ, {}), mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW_24, disk_free_gb=500.0)):
            forget()
            os.environ.update(env or {})
            code, out, err = run_cli(["launch", "--plan", "--output", "json", *words])
        try:
            body = json.loads(out)
        except ValueError:
            return code, None, out + err
        return code, body.get("plan"), (body.get("error") or {}).get("message", "") + err

    def test_the_plan_of_a_launch(self):
        qwen = ("--model", "iq3_xxs")
        for words, variables, kv, kv_type, flags, notes in (
                (qwen, {}, None, None, None, []),
                ((*qwen, "--kv-type", "q4"), {}, "q4_0", "q4", "--kv-type q4", []),
                ((*qwen, "--kv=q4"), {}, "q4_0", "q4", "--kv-type q4", []),
                ((*qwen, "--kv-type", "INT8"), {"TUNDRA_KV_TYPE": "q4"}, "int8", "q8", "--kv-type q8", []),
                ((*qwen, "--kv-type=auto"), {"TUNDRA_KV_TYPE": "q4"}, None, "auto", "--kv-type auto", []),
                ((*qwen, "--kv", "q4_0"), {"TUNDRA_KV_TYPE": "q8"}, "q4_0", "auto", "--kv q4_0", []),
                (qwen, {"TUNDRA_KV_TYPE": "q4"}, None, None, None,
                 ["TUNDRA_KV_TYPE=q4 is set: the server stores the KV cache as q4, and the memory plan of this launch did not count it. "
                  "To plan with it, add --kv-type q4."]),
                (qwen, {"TUNDRA_KV_TYPE": "", "STRATA_KV_TYPE": "q5"}, None, None, None,
                 [f"STRATA_KV_TYPE=q5 is not a KV format ({LISTED}): the server stops at its start with exit code 2, unless the model's "
                  "run config names a format. Unset STRATA_KV_TYPE, or name the format with --kv-type."]),
                (("--family", "inkling-2-mini", "--model", "SQ-10", "--kv-type", "q4"), {}, "k8v4", "q4", "--kv-type q4", []),
                (("--family", "nemochonk", "--model", "Ultra", "--kv-type", "fp8"), {}, "q8_0", "fp8", "--kv-type fp8", []),
                (("--family", "nemochonk", "--model", "Ultra", "--context", "256k", "--kv", "bf16"), {"TUNDRA_KV_TYPE": "q4"}, "bf16", "bf16", "--kv-type bf16", []),
                (("--family", "nemochonk", "--model", "Ultra", "--kv", "fp8"), {}, "q8_0", "fp8", "--kv-type fp8", []),
                (("--family", "nemochonk", "--model", "Ultra", "--kv=Q8_0"), {}, "q8_0", "q8", "--kv-type q8", []),
                (("--family", "nemochonk", "--model", "Ultra", "--kv", "auto"), {"TUNDRA_KV_TYPE": "q4"}, "auto", "auto", "--kv auto", []),
                (("--family", "glimmer", "--kv-type", "bf16"), {}, "fp16", "bf16", "--kv-type bf16",
                 ["--kv-type bf16: the memory plan of this launch does not count the KV format of this model family; its engine sizes the cache."]),
                (("--family", "glimmer", "--kv-type", "q4"), {}, "q4_0", "q4", "--kv-type q4",
                 ["--kv-type q4: the memory plan of this launch does not count the KV format of this model family; its engine sizes the cache."]),
                (("--family", "deepseek41", "--kv-type", "q4"), {}, None, "q4", "--kv-type q4",
                 ["--kv-type q4: the memory plan of this launch does not count the KV format of this model family; its engine sizes the cache."])):
            with self.subTest(words=words, variables=variables):
                code, plan, said = self.launch_plan(*words, env=variables)
                self.assertEqual(code, 0, said)
                self.assertEqual((plan["settings"]["kv"], plan["settings"]["kv_type"]), (kv, kv_type))
                if flags:
                    self.assertIn(f" {flags} ", plan["flags"])
                else:
                    self.assertNotIn("--kv", plan["flags"])
                self.assertEqual([str(line) for line in plan["warnings"] if "kv" in str(line).lower()], notes)
        code, plan, said = self.launch_plan(*qwen, "--kv", "q4_0", "--kv-type", "q4")
        self.assertEqual((code, plan), (2, None), said)
        self.assertIn("--kv and --kv-type name the same setting: use one of them.", said)
        for words, message in ((("--kv-type", "q5"), f"argument --kv-type: 'q5' is not a KV format. Choose one of: {', '.join(FORMATS)}."),
                               (("--kv", "nope"), "argument --kv: 'nope' is not a memory format. Choose one of: ")):
            code, plan, said = self.launch_plan(*qwen, *words)
            self.assertEqual((code, plan), (2, None), said)
            self.assertIn(message, said)
        code, plan, said = self.launch_plan("--family", "nemochonk", "--model", "Ultra", "--kv", "k8v8")
        self.assertEqual(code, 0, said)
        self.assertEqual(plan["settings"]["kv_type"], "kvarn8")
        for word in ("k8v4", "q5_0", "nvfp4"):                              # another family's word: Nano has no such format, and the launch says so
            code, plan, said = self.launch_plan("--family", "nemochonk", "--model", "Ultra", "--kv", word)
            self.assertEqual((code, plan), (2, None), (word, said))
            self.assertIn(f"--kv {word}: NemoChonk-Nano-95B-A7B does not store its KV cache as {word}. Its formats: --kv bf16, q8_0 or q4_0, "
                          "or --kv-type auto, fp16, bf16, fp8, q8 or q4.", said)

    def test_the_run_config_of_a_launch_names_the_format(self):
        """The key is written on every family's branch of the launch's run config, and the server reads it before the
        person's variable: the choice of the launch is the one that starts."""
        from strata_cli.launch import runner as R, settings as S
        person = {"TUNDRA_KV_TYPE": "fp8"}
        for name, cfg in self.configs("new").items():
            (family, own), row = self.FAMILY[name], RUNNERS[name][1]
            with self.subTest(family=name):
                plain = R.apply_choices(cfg, S.LaunchSettings(family=family, model="x"))
                self.assertNotIn("kv_type", plain)                                   # a launch that says nothing writes nothing
                self.assertEqual(self.start(plain, env=person)[modular_env.MARK]["kv"]["origin"], "environment")
                out = R.apply_choices(cfg, self.chosen(family, None, "q4")[0])
                self.assertEqual(out["kv_type"], "q4")
                started, given = self.start(out, env=person), given_for(row, "q4", True)
                self.assertEqual(started[modular_env.MARK]["kv"], mark_of("q4", "run_config", "kv_type", given))
                self.assertEqual(kv_words(started["args"]), [given])
                nano = family == "nemochonk"
                for s in (self.chosen(family, None, "auto")[0], *([] if nano else [self.chosen(family, own)[0]])):   # --kv-type auto, and --kv with the family's own word
                    for installed in ({}, {"kv_type": "q8"}):                        # ... over a key the installed config has
                        out = R.apply_choices({**cfg, **installed}, s)
                        self.assertEqual(out["kv_type"], "auto")
                        started = self.start(out, env=person)
                        self.assertEqual(started[modular_env.MARK]["kv"], mark_of("auto", "run_config", "kv_type", []))
                        self.assertEqual(started["args"], out["args"])
                if nano:                                                             # Nano's own word is named to the engine by the server, as --kv-type's is
                    named = mf.kv_type(own)
                    out = R.apply_choices({**cfg, "kv_type": "q8"}, self.chosen(family, own)[0])
                    self.assertEqual(out["kv_type"], named)
                    started, given = self.start(out, env=person), given_for(row, named, True)
                    self.assertEqual(started[modular_env.MARK]["kv"], mark_of(named, "run_config", "kv_type", given))
                    self.assertEqual(kv_words(started["args"]), [given])
        for arch, family in (("ling32", "ling-3.2-air"), ("qwen35moe", "qwen"), (None, "qwen")):   # the branches no engine program above takes
            base = {"exe": "/b/tundra", "args": ["--native", "/m/a.gguf"], **({"arch": arch} if arch else {})}
            self.assertEqual(R.apply_choices(base, self.chosen(family, None, "q8")[0])["kv_type"], "q8", arch)
            self.assertEqual(R.apply_choices(base, self.chosen(family, "fp16")[0])["kv_type"], "auto", arch)
            self.assertNotIn("kv_type", R.apply_choices(base, S.LaunchSettings(family=family)), arch)

    def test_the_saved_launch_names_the_format(self):
        from launch_support import HW_24, Home, catalog, not_intel
        from strata_cli.launch import settings as S
        from strata_cli.launch.runner import Runner
        not_intel(self)
        base = {"exe": "/b/tundra", "arch": "qwen4exp_q4_lite", "model_name": "Qwen4-35B-A3B",
                "args": ["--native", "/m/q4.gguf", "--kv", "int8", "--max-context", "32768"]}
        with Home() as home:
            installed = home.base / "strata-iq3_xxs.json"
            installed.write_text(json.dumps(base), encoding="utf-8")
            for name, chosen, written in (("a", dict(kv="fp16", kv_type="auto"), "auto"), ("b", dict(kv="q4_0", kv_type="q4"), "q4"),
                                          ("c", {}, None), ("b", {}, None), ("a", dict(kv_type="q8", kv="int8"), "q8")):
                runner = Runner(S.LaunchSettings(family="qwen", model="IQ3_XXS", name=name, **chosen), catalog=catalog(HW_24),
                                emit=lambda *args, **kw: None)
                saved = json.loads(runner.build_config(installed).read_text(encoding="utf-8"))
                self.assertEqual(saved.get("kv_type"), written, (name, chosen))    # a later launch that says nothing writes no key
            self.assertNotIn("kv_type", json.loads(installed.read_text(encoding="utf-8")))   # the installed config is not changed

    def test_setup_is_told_the_format(self):
        """The install's plan counts the format: the family's own word under --kv, and the planners of Inkling and Nano
        the format itself."""
        from launch_support import HW_24, Home, catalog, not_intel
        from strata_cli.launch import runner as R, settings as S
        not_intel(self)

        def setup(family, model, **chosen):
            with Home(), mock.patch.object(R.sys, "platform", "linux"), mock.patch("strata_control.engine_component.detect_backend", return_value="cuda"):
                args = R.Runner(S.LaunchSettings(family=family, model=model, context=32768, vision="off", **chosen), catalog=catalog(HW_24)).setup_args()
            return kv_words(args)

        self.assertEqual(setup("qwen", "IQ3_XXS", kv="q4_0", kv_type="q4"), [["--kv", "q4_0"]])
        self.assertEqual(setup("qwen", "IQ3_XXS", kv="q4_0", kv_type="auto"), [["--kv", "q4_0"]])
        self.assertEqual(setup("qwen", "IQ3_XXS"), [])
        self.assertEqual(setup("nemochonk", "Ultra", kv="q8_0", kv_type="fp8"), [["--kv", "q8_0"], ["--kv-type", "fp8"]])
        self.assertEqual(setup("nemochonk", "Ultra", kv="bf16", kv_type="bf16"), [["--kv", "bf16"], ["--kv-type", "bf16"]])
        self.assertEqual(setup("nemochonk", "Ultra", kv="q4_0"), [["--kv", "q4_0"]])            # the menu's choice, no format named: the word alone, as before
        self.assertEqual(setup("nemochonk", "Ultra", kv="auto", kv_type="auto"), [])
        self.assertEqual(setup("nemochonk", "Ultra"), [])
        self.assertEqual(setup("glimmer", None, kv="q4_0", kv_type="q4"), [["--kv", "q4_0"]])
        self.assertEqual(setup("deepseek41", None, kv_type="q4"), [])
        self.assertEqual(setup("inkling-2-mini", "SQ-10", kv="k8v4", kv_type="q4"), [["--kv", "k8v4"], ["--kv-type", "q4"]])
        self.assertEqual(setup("inkling-2-mini", "SQ-10", kv="k8v4", kv_type="auto"), [["--kv", "k8v4"]])
        self.assertEqual(setup("inkling-2-mini", "SQ-10", kv_type="auto"), [])
        self.assertEqual(setup("inkling-2-mini", "SQ-10"), [])

    #: The portable Nano program with no word on its line that names a format: q8_0 above this many tokens, bf16 up to
    #: it (nc_main.cpp). The reason a launch that names bf16 has to leave a word on the line.
    NANO_OWN_Q8_ABOVE = 32768

    @classmethod
    def nano_stores(cls, words: list, ctx: int) -> str:
        """The format the portable Nano program stores for its arguments: the last word that names one, and with none
        its own rule by the context."""
        named = kv_words(words)
        if not named:
            return "q8" if ctx > cls.NANO_OWN_Q8_ABOVE else "bf16"
        word = mf.kv_type(named[-1][1])
        return STORED["nano"].get(word, word)

    def nano_saved(self, settings, age: str, pack: bool, ctx: int) -> dict:
        """The launch of `settings`, saved over an installed Nano profile whose program is `age`: a community GGUF with
        the line configs/prepare.py writes (--kv q8_0), or one of our packs."""
        from launch_support import HW_24, Home, catalog
        from strata_cli.launch.runner import Runner
        cfg = copy.deepcopy(self.configs(age)["Mistral-5-Nano-95B"])
        args = cfg["args"]
        if pack:
            args[args.index("--model") + 1] = str(self.root / "NemoChonk-Nano-95B-A7B-Ultra.strata")
        args[args.index("--ctx") + 1] = str(ctx)
        with Home() as home:
            installed = home.base / "installed.json"
            installed.write_text(json.dumps(cfg), encoding="utf-8")
            runner = Runner(settings, catalog=catalog(HW_24), emit=lambda *args, **kw: None)
            return json.loads(runner.build_config(installed).read_text(encoding="utf-8"))

    def nano_engine(self, saved: dict, env=None) -> tuple:
        """(the engine's arguments, the engine's environment) of a saved launch as the server starts it, with `env` the
        person's own variables."""
        from serve import nemochonk_kind as kind, server
        started = self.start(saved, env=env)
        card = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 4090"}
        with mock.patch.object(kind, "_lead_card", return_value=card), mock.patch.object(kind, "_card_gib", return_value=24.0), \
                mock.patch.object(kind, "_ram_now", return_value=(0.0, 0.0)), mock.patch("builtins.print"), mock.patch.dict(os.environ, env or {}):
            return server.engine_args(started), server.child_env(started)

    def test_a_nano_format_named_with_kv_reaches_the_engine(self):
        """`launch --kv bf16` saved "kv_type": "auto" and took --kv off the engine's line as "the engine's default".
        The engine's default follows the context: with no word it stores q8_0 above 32768 tokens. So on a long
        context the format that was named was lost, and --kv fp8, a word of another family, was not written at all.
        The saved launch names the format now, and the server hands it to the engine at every start, at 32768 and
        at 32769 tokens alike, or refuses the start with exit code 2. Followed the whole way: the command line, the
        saved launch, the server's reading with the person's TUNDRA_KV_TYPE set, the engine's line and environment."""
        from launch_support import not_intel
        from strata_cli.launch import settings as S
        from strata_control import nemochonk_fit
        not_intel(self)
        self.assertEqual((self.nano_stores([], 32768), self.nano_stores([], 32769)), ("bf16", "q8"))   # the engine's own rule: no word, no bf16 on a long context
        person = {"TUNDRA_KV_TYPE": "q4"}
        names = [prefix + name for prefix in ("TUNDRA_", "STRATA_") for name in ("KV_TYPE", "KV_TYPE_FLAG")]
        rows = {"bf16": 1280, "fp8": 768, "q8": 800, "q4": 544}
        for ctx, words, named, own, programs in (
                (32768, ("--kv", "bf16"), "bf16", "bf16", (False, True)),
                (32769, ("--kv", "bf16"), "bf16", "bf16", (False, True)),
                (262144, ("--kv", "bf16"), "bf16", "bf16", (False, True)),
                (32769, ("--kv", "q4_0"), "q4", "q4_0", (False,)),
                (262144, ("--kv", "fp8"), "fp8", None, (False,))):                  # no word of the Nano before the flag
            code, plan, said = self.launch_plan("--family", "nemochonk", "--model", "Ultra", "--context", str(ctx), *words, env=person)
            self.assertEqual(code, 0, said)
            self.assertEqual([str(line) for line in plan["warnings"] if "kv" in str(line).lower()], [], words)
            settings = S.LaunchSettings.from_dict(plan["settings"])
            self.assertEqual((settings.context, settings.kv, settings.kv_type), (ctx, S.kv_plan_word("nemochonk", named), named))
            stored = STORED["nano"].get(named, named)
            for age in ("new", "old"):
                for pack in programs:
                    with self.subTest(ctx=ctx, words=words, age=age, pack=pack):
                        saved = self.nano_saved(settings, age, pack, ctx)
                        self.assertEqual(saved["kv_type"], named)                    # the saved launch names the format ...
                        self.assertEqual(kv_words(saved["args"]), [] if pack else [["--kv", settings.kv]])   # ... a GGUF's own line too; ncx takes its line from the server
                        if age == "old" and own is None:                             # refused at the start, with a reason: not run as another format
                            self.assertEqual(self.refused(saved, env=person),
                                             f'"kv_type": "{named}": Nano: tundra-nemochonk stores the KV cache as bf16, q8, q4 and does '
                                             f"not take --kv-type {named} yet")
                            continue
                        args, env = self.nano_engine(saved, person)
                        self.assertEqual(kv_words(args), [["--kv-type", named] if age == "new" else ["--kv", own]])   # one word, the one that was named
                        self.assertEqual(args[args.index("--ctx") + 1], str(ctx))
                        self.assertEqual(self.nano_stores(args, ctx), stored)        # what the program then stores: bf16 at 32769 too
                        self.assertEqual(nemochonk_fit.kv_layer_bytes(kv_type=self.nano_stores(args, ctx)), rows[stored])
                        for name in names:                                           # the person's q4 does not reach the engine beside it
                            self.assertNotIn(name, env)
        saved = self.nano_saved(S.LaunchSettings(family="nemochonk", model="Ultra", context=32769), "new", False, 32769)
        self.assertNotIn("kv_type", saved)                                           # a launch that names nothing: the profile's own word, and the person's variable decides
        self.assertEqual(kv_words(self.nano_engine(saved, person)[0]), [["--kv-type", "q4"]])
        self.assertEqual(kv_words(self.nano_engine(saved)[0]), [["--kv", "q8_0"]])

    def test_a_nano_word_is_written_on_the_engines_line(self):
        """The engine's line of a community GGUF names the format that was chosen, bf16 too: "bf16 is the engine's
        default" holds up to 32768 tokens only. A launch saved before "kv_type" (the word alone) is read the same
        way. strata-nemochonk-sm86 stores bf16 when nothing is said, at every context, and one before --kv-type has
        no --kv: its line stays without the word."""
        from strata_cli.launch import runner as R, settings as S
        from strata_control import nemochonk_fit
        gguf = self.configs("new")["Mistral-5-Nano-95B"]
        for ctx in (8192, 32768, 32769, 262144):
            for word in ("bf16", "q8_0", "q4_0"):
                out = R.apply_choices(gguf, S.LaunchSettings(family="nemochonk", context=ctx, kv=word))
                self.assertEqual(kv_words(out["args"]), [["--kv", word]], (ctx, word))
                self.assertNotIn("kv_type", out)
                self.assertEqual(self.nano_stores(out["args"], ctx), mf.kv_type(word), (ctx, word))
            self.assertEqual(kv_words(R.apply_choices(gguf, S.LaunchSettings(family="nemochonk", context=ctx))["args"]), [["--kv", "q8_0"]])   # nothing chosen: the profile's word stays
        sm86 = self.configs("new")["Mistral-5-Nano-95B (SM86)"]
        for args in (sm86["args"], [*sm86["args"], "--kv", "q8_0"]):
            out = R.apply_choices({**sm86, "args": args}, S.LaunchSettings(family="nemochonk", context=262144, kv="bf16"))
            self.assertEqual(kv_words(out["args"]), [], args)
        card = [{"index": 0, "vram_gb": 24.0}]
        for word in ("bf16", "q8_0", "q4_0"):                                        # the plan of a community GGUF start: a word that is given is written
            self.assertEqual(kv_words(nemochonk_fit.plan_nemochonk(card, 64.0, ctx=262144, kv=word)["args"]), [["--kv", word]], word)
        for word in (None, "", "int8", "fp8"):                                       # none, or another family's: the engine's own rule
            self.assertEqual(kv_words(nemochonk_fit.plan_nemochonk(card, 64.0, ctx=262144, kv=word)["args"]), [], word)

    def test_an_adopted_nano_pack_is_planned_with_the_format(self):
        """A pack in the person's own folder gets its run config from adopt.plan, which plans the start too. It was
        given the nearest --kv word alone. It hands the format on: the engine's line stays the pack's, the server
        names the format at the start."""
        from sparse_sized import sparse_sized
        from strata_cli.launch import adopt
        from strata_control import nemochonk_family as family, nemochonk_fit
        folder = self.root / "own"
        (folder / "tokenizer").mkdir(parents=True)
        for name in family.TOKENIZER_NEEDED:
            (folder / "tokenizer" / name).write_text("{}", encoding="utf-8")
        pack = family.MODEL_FILES["Compact"]
        with open(folder / pack, "wb") as file:
            sparse_sized(file, family.FILES[pack][0])
        real, calls = nemochonk_fit.plan, []

        def plan(*args, **kw):
            calls.append((kw.get("kv"), kw.get("kv_type")))
            return real(*args, **kw)

        def adopted(**named) -> tuple:
            del calls[:]
            with mock.patch.object(nemochonk_fit, "plan", plan):
                cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=folder, data_dir=folder / "data", src=folder, context=65536,
                                           model_name="nemochonk-compact", family_def={}, log=folder / "x.log", backend="cuda", vram_gb=24.0,
                                           ram_gb=64.0, **named)
            self.assertEqual(problems, [])
            return cfg["args"], list(calls)

        line = ["--model", str(folder / pack), "--ctx", "65536"]
        for named, counted in (({"kv": "q8_0", "kv_type": "fp8"}, [("q8_0", "fp8")]), ({"kv": "bf16", "kv_type": "bf16"}, [("bf16", "bf16")]),
                               ({"kv": "q4_0", "kv_type": "q4"}, [("q4_0", "q4")]), ({"kv": "q8_0"}, [("q8_0", None)]),
                               ({"kv": None}, [("bf16", None)]), ({"kv": "int8"}, [("bf16", None)])):      # nothing named: the plan of before
            self.assertEqual(adopted(**named), (line, counted), named)

    def test_a_nano_launch_plans_with_the_row_of_the_format(self):
        """The plan of the launch counted a format of --kv-type with the nearest word of --kv, in its row: fp8 as
        q8_0, and q8_0 and q4_0 128 bytes a layer and token short. The plan is given the format itself and counts
        the row the engine stores, as the server's plan does; `--kv WORD` names the same format and gets the same
        row. Nothing named is the plan of before."""
        from strata_cli.launch import settings as S
        from strata_control import nemochonk_fit
        real, calls = nemochonk_fit.plan, []

        def plan(*args, **kw):
            calls.append(kw)
            return real(*args, **kw)

        def counted(kw: dict) -> float:
            """MiB of K/V the plan counts at 262144 tokens with the drafter's layer."""
            return nemochonk_fit.kv_gib(self.FULL, kw.get("kv") or "bf16", True, kw.get("kv_type"), kw.get("program")) * 1024

        mib = {"bf16": 2880.0, "fp16": 2880.0, "fp8": 1728.0, "q8": 1800.0, "q4": 1224.0}
        card = [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia"}]
        typed = [(None, word, word) for word in FORMATS[1:]] + [("bf16", None, "bf16"), ("q8_0", None, "q8"), ("q4_0", None, "q4"), ("fp8", None, "fp8"),
                                                              ("fp16", None, "fp16"), ("int8", None, "q8"), ("Q4", None, "q4")]
        with mock.patch.object(nemochonk_fit, "plan", plan):
            for word, kv_type, named in typed:
                del calls[:]
                s, notice = self.chosen("nemochonk", word.lower() if word else None, kv_type)
                self.assertIsNone(notice, (word, kv_type))
                s.context, s.model = self.FULL, "Ultra"
                S.check_nemochonk(s, vram_gb=24.0, ram_gb=64.0, vendor="nvidia", cards=card)
                self.assertEqual({call.get("kv_type") for call in calls}, {named}, (word, kv_type))     # the plan is given the format ...
                self.assertEqual({counted(call) for call in calls}, {mib[named]}, (word, kv_type))      # ... and counts the row the engine stores
            for chosen, own, row in (({}, "bf16", 2880.0), ({"kv": "q4_0"}, "q4_0", 1224.0), ({"kv": "int8"}, "int8", 2880.0),      # the menu's words, nothing named: as before
                                     ({"kv": "auto", "kv_type": "auto"}, "auto", 2880.0)):
                del calls[:]
                S.check_nemochonk(S.LaunchSettings(family="nemochonk", model="Ultra", context=self.FULL, **chosen), vram_gb=24.0, ram_gb=64.0,
                                  vendor="nvidia", cards=card)
                self.assertEqual({(call.get("kv"), call.get("kv_type"), counted(call)) for call in calls}, {(own, None, row)}, chosen)
            for words, named in ((("--kv-type", "fp8"), "fp8"), (("--kv", "q8_0"), "q8"), ((), None)):   # the command line itself
                del calls[:]
                code, _, said = self.launch_plan("--family", "nemochonk", "--model", "Ultra", "--context", "256k", "--mtp", "on", "--vision", "off", *words)
                self.assertEqual(code, 0, said)
                own = [call for call in calls if call.get("ctx") == self.FULL]      # the plan of this launch.  The catalogue's table of models plans every build at its default context, with no settings
                self.assertEqual([call.get("kv_type") for call in own], [named], words)
                self.assertEqual(counted(own[0]), mib[named or "bf16"], words)


class Estimators(Programs):
    """The memory estimates count the row of the format that was named. A program that has --kv-type stores a format in
    rows of its own: they are not the rows of the family's older --kv words, and a plan that took one for the other
    was off by more than the room it was deciding about. auto and no word are the estimate of before."""

    CTX = 131072
    FULL = 262144

    def test_nano_counts_the_row_of_a_named_format(self):
        """fp8 was not a word of the Nano plan and was counted as bf16: twice its bytes, 1.9 GiB of a 32 GB card given
        away. q8_0 and q4_0 were counted 128 bytes short, with an index of half its size. A row is the K and the V
        in the format with their scales, and the index: bf16 in strata-nemochonk and ncx, in the format too in
        strata-nemochonk-sm86. It is the row of the format and of the program, whatever flag or spelling named it."""
        from strata_control import nemochonk_fit as fit
        half = {"bf16": 512, "fp16": 512, "fp8": 256, "q8": 272, "q4": 144}        # one K or V row of 256 values: 32 a block with a 16-bit scale in q8 and q4
        index = {"bf16": 256, "fp16": 256, "fp8": 128, "q8": 136, "q4": 72}        # the index, 128 values, in the format
        self.assertEqual(fit.KV_TYPE_LAYER_BYTES, {word: 2 * half[word] + index["bf16"] for word in FORMATS[1:]})
        self.assertEqual(fit.KV_TYPE_LAYER_BYTES_SM86, {word: 2 * half[word] + index[word] for word in FORMATS[1:]})
        self.assertEqual(fit.KV_TYPE_LAYER_BYTES, {"bf16": 1280, "fp16": 1280, "fp8": 768, "q8": 800, "q4": 544})
        self.assertEqual(fit.KV_TYPE_LAYER_BYTES_SM86, {"bf16": 1280, "fp16": 1280, "fp8": 640, "q8": 680, "q4": 360})
        self.assertEqual(fit.KV_TYPE_PROGRAM_BYTES, {"portable": fit.KV_TYPE_LAYER_BYTES, "sm86": fit.KV_TYPE_LAYER_BYTES_SM86})
        self.assertEqual({word: fit.KV_LAYER_BYTES[word] for word in ("bf16", "q8_0", "q4_0")}, {"bf16": 1280, "q8_0": 800, "q4_0": 544})
        mib = {word: fit.kv_gib(self.FULL, kv_type=word) * 1024 for word in FORMATS[1:]}
        self.assertEqual(mib, {"fp16": 2880.0, "bf16": 2880.0, "fp8": 1728.0, "q8": 1800.0, "q4": 1224.0})   # 9 layers at 256K, in MiB
        self.assertEqual({word: fit.kv_gib(self.FULL, kv_type=word, program="portable") * 1024 for word in FORMATS[1:]}, mib)
        self.assertEqual({word: fit.kv_gib(self.FULL, kv_type=word, program="sm86") * 1024 for word in FORMATS[1:]},
                         {"fp16": 2880.0, "bf16": 2880.0, "fp8": 1440.0, "q8": 1530.0, "q4": 810.0})
        self.assertEqual({word: fit.kv_gib(self.FULL, word) * 1024 for word in ("bf16", "q8_0", "q4_0")},
                         {"bf16": 2880.0, "q8_0": 1800.0, "q4_0": 1224.0})         # --kv's words: the same rows, not 1512 and 936
        for own, word in (("bf16", "bf16"), ("q8_0", "q8"), ("q4_0", "q4")):      # one format, one row: the flag that named it does not change it
            self.assertEqual(fit.kv_gib(self.FULL, own), fit.kv_gib(self.FULL, kv_type=word), own)
            self.assertEqual(fit.kv_layer_bytes(own), fit.kv_layer_bytes(kv_type=word), own)
        self.assertEqual(fit.kv_gib(self.FULL, dmtp5=False, kv_type="q4") * 1024, 1088.0)   # 8 layers without the drafter's
        self.assertEqual(fit.KV_TYPE_WORDS, {**{word: word for word in FORMATS[1:]}, **ALIASES})
        for text, word in {**ALIASES, **{name: name for name in FORMATS[1:]}}.items():
            stored = STORED["nano"].get(word, word)                                # fp16 is stored as bf16
            for spelled in (text, text.upper(), f" {text} "):                      # any case and spelling
                self.assertEqual(fit.kv_type_word(spelled), stored, spelled)
                self.assertEqual(fit.kv_gib(self.FULL, "q4_0", kv_type=spelled), fit.kv_gib(self.FULL, kv_type=word), spelled)   # a named format decides
        for text in (None, "", "auto", "AUTO", "k8v4", "k8v8", "q5_0", "nope", 8):  # not a format: the plan of `kv`
            self.assertIsNone(fit.kv_type_word(text), text)
            self.assertEqual(fit.kv_gib(self.FULL, "q4_0", kv_type=text), fit.kv_gib(self.FULL, "q4_0"), text)
        for exe, program in (("/b/tundra-nemochonk-sm86", "sm86"), ("C:\\Tundra\\strata-nemochonk-sm86.exe", "sm86"), ("tundra-nemochonk-sm86.EXE", "sm86"),
                             ("/b/tundra-nemochonk", "portable"), ("component:strata-nemochonk", "portable"), ("/b/ncx", "portable"), (None, "portable"), ("", "portable")):
            self.assertEqual(fit.kv_program(exe), program, exe)

        def planned(**named) -> dict:
            return fit.plan("Ultra", [29.5], 64.0, ctx=self.CTX, vision=True, vision_device_choice="gpu", dmtp5="off", backend="cuda", **named)

        before = planned()
        self.assertEqual((before["vram_hold_gib"], before["kv"]), (0.0, "bf16"))
        self.assertNotIn("kv_type", before)
        for word in (None, "auto", "nope"):
            self.assertEqual(planned(kv_type=word), before, word)
        for word, stored, hold in (("fp16", "bf16", 0.0), ("bf16", "bf16", 0.0), ("fp8", "fp8", 1.9), ("FP8", "fp8", 1.9),
                                   ("q8", "q8", 1.9), ("q4", "q4", 1.9), ("Q8_0", "q8", 1.9), ("int4", "q4", 1.9)):
            plan = planned(kv_type=word)
            self.assertEqual((plan["kv_type"], plan["vram_hold_gib"]), (stored, hold), word)   # fp8 holds the reader's room, as q8 does
            self.assertEqual({key: value for key, value in plan.items() if key != "kv_type"},
                             {key: value for key, value in planned(kv_type=stored).items() if key != "kv_type"}, word)
        self.assertEqual({key: value for key, value in planned(kv_type="bf16").items() if key != "kv_type"}, before)

    def test_a_nano_plan_is_the_same_for_a_format_whoever_named_it(self):
        """The reader's room is decided by a few hundred MiB of K/V. With q8_0 counted 128 bytes a layer and token
        short, a 29.3 GiB card was planned to draft and lost 1.9 GiB of its budget; q4_0 the same on 29.0 GiB. The
        row is the one the program stores: --kv's word and the format of --kv-type give one plan, and the SM86
        program, whose index is smaller, another."""
        from strata_control import nemochonk_fit as fit

        def planned(card: float, **named) -> dict:
            return fit.plan("Ultra", [card], 64.0, ctx=self.CTX, vision=True, vision_device_choice="gpu", dmtp5="off", backend="cuda", **named)

        def same(left: dict, right: dict) -> bool:
            return all(left[key] == right[key] for key in left if key not in ("kv", "kv_type"))

        for card, own, word, hold in ((29.3, "q8_0", "q8", 0.0), (29.0, "q4_0", "q4", 0.0), (29.5, "q8_0", "q8", 1.9), (29.3, "q4_0", "q4", 1.9),
                                      (29.5, "bf16", "bf16", 0.0)):
            with self.subTest(card=card, kv=word):
                by_word, by_type = planned(card, kv=own), planned(card, kv_type=word)
                self.assertEqual((by_word["vram_hold_gib"], by_type["vram_hold_gib"]), (hold, hold))
                self.assertTrue(same(by_word, by_type))
                self.assertTrue(same(by_type, planned(card, kv=own, kv_type=word.upper(), program="portable")))
        self.assertEqual([planned(29.3, kv_type="q8", program=program)["vram_hold_gib"] for program in ("portable", "sm86")], [0.0, 1.9])
        self.assertEqual([planned(29.0, kv_type="q4", program=program)["vram_hold_gib"] for program in ("portable", "sm86")], [0.0, 1.9])
        self.assertEqual(planned(29.5, kv="fp8")["kv"], "bf16")                    # another family's word under `kv`: the default, as before.  kv_type is how fp8 is named

        def whole(**named) -> dict:                                                # the whole plan of a start (setup's) hands the format on
            return fit.launch_plan("Ultra", [{"index": 0, "vram_gb": 29.3}], 64.0, ctx=self.CTX, vision=True, vision_device_choice="gpu", dmtp5="off",
                                   kv="q8_0", **named)

        self.assertEqual((whole(kv_type="fp8")["kv_type"], whole(kv_type="fp8")["kv"]), ("fp8", "q8_0"))
        self.assertNotIn("kv_type", whole())
        self.assertEqual([whole(**named)["resident_pct"] for named in ({"kv_type": "fp8"}, {}, {"kv_type": "q8"}, {"kv_type": "bf16"})],
                         [47.0, 46.9, 46.9, 45.8])                                 # 768, 800, 800 and 1280 bytes a layer and token: a smaller K/V leaves more of the card to the experts
        self.assertEqual(whole(kv_type="q8", program="sm86")["vram_hold_gib"], 1.9)

    def nano_start(self, age: str, *words, env=None, own=(), model="C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata", program="tundra-nemochonk", gib=29.5):
        """(the engine's KV words, its --vram-gib or None for the whole card, how the format was handed over) of a Nano
        start on a card of `gib` GiB with the picture reader on the GPU."""
        from serve import nemochonk_kind as kind
        card = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090"}
        cfg = {"exe": str(self.root / age / program), "arch": kind.ARCH, "model_name": "Mistral-5-Nano-95B",
               "nemochonk_vision": "C:/m/V.strata", "nemochonk_vision_device": "gpu", "args": ["--model", model, "--ctx", str(self.CTX), *own]}
        started = modular_env.apply(cfg, asked(*words, env=env))
        with mock.patch.object(kind, "_lead_card", return_value=card), mock.patch.object(kind, "_card_gib", return_value=gib), \
                mock.patch.object(kind, "_ram_now", return_value=(0.0, 0.0)), mock.patch("builtins.print"):
            args = kind.engine_args(started)
        return kv_words(args), (args[args.index("--vram-gib") + 1] if "--vram-gib" in args else None), modular_env.kv_given(started)

    def test_a_nano_start_counts_the_format_that_was_named(self):
        """At a start. serve/nemochonk_kind.py keeps the GPU picture reader's room out of the
        engine's budget (--vram-gib) when its plan says the engine will draft. The plan counts the row the program
        stores: a program with the flag got `--kv-type FORMAT`, an older one its own --kv word."""
        for age in ("new", "old"):                                                 # auto: the plan of before, which does not read the profile's word
            self.assertEqual(self.nano_start(age), ([], None, None), age)
            self.assertEqual(self.nano_start(age, "--kv-type", "auto"), ([], None, None), age)
            self.assertEqual(self.nano_start(age, own=("--kv", "q4_0")), ([["--kv", "q4_0"]], None, None), age)
            self.assertEqual(self.nano_start(age, "--kv-type", "auto", own=("--kv", "q4_0")), ([["--kv", "q4_0"]], None, None), age)
        for word, stored, budget in (("fp16", "bf16", None), ("bf16", "bf16", None), ("fp8", "fp8", "27.6"), ("q8", "q8", "27.6"), ("q4", "q4", "27.6")):
            self.assertEqual(self.nano_start("new", "--kv-type", word, own=("--kv", "q4_0")),
                             ([["--kv-type", word]], budget, (True, stored)), word)   # fp8: the reader's 1.9 GiB are kept, not given to a bf16 that is not there
        self.assertEqual(self.nano_start("new", env={"TUNDRA_KV_TYPE": "FP8"}), ([["--kv-type", "fp8"]], "27.6", (True, "fp8")))
        for word, native, budget in (("bf16", "bf16", None), ("q8", "q8_0", "27.6"), ("q4", "q4_0", "27.6")):
            self.assertEqual(self.nano_start("old", "--kv-type", word), ([["--kv", native]], budget, (False, native)), word)
        for gib, word, native, budget in ((29.3, "q8", "q8_0", None), (29.0, "q4", "q4_0", None),      # the program before the flag stores the same rows: 800 and 544 bytes,
                                          (29.3, "q4", "q4_0", "27.4"), (29.0, "q8", "q8_0", None)):   # not 672 and 416, which took 1.9 GiB off these two cards (27.4 and 27.1)
            with self.subTest(gib=gib, kv=word):
                self.assertEqual(self.nano_start("old", "--kv-type", word, gib=gib), ([["--kv", native]], budget, (False, native)))
                self.assertEqual(self.nano_start("new", "--kv-type", word, gib=gib), ([["--kv-type", word]], budget, (True, word)))
                self.assertEqual(self.nano_start("old", env={"TUNDRA_KV_TYPE": word.upper()}, gib=gib)[:2], ([["--kv", native]], budget))
        for word in ("fp16", "fp8"):                                               # an older Nano has neither: refused, not counted as something else
            error = errors_of(self.nano_start, "old", "--kv-type", word)[0]
            self.assertTrue(error.endswith(f"tundra-nemochonk stores the KV cache as bf16, q8, q4 and does not take --kv-type {word} yet"), error)
        for word in FORMATS[1:]:                                                   # a GGUF: the engine's own planner sizes the memory, serve adds no budget
            self.assertEqual(self.nano_start("new", "--kv-type", word, model=str(self.root / "model.gguf"))[:2], ([["--kv-type", word]], None), word)
            self.assertEqual(self.nano_start("new", "--kv-type", word, model=str(self.root), program="tundra-nemochonk-sm86")[:2],
                             ([["--kv-type", word]], None), word)                  # the SM86 program and its folder: the same

    def test_hy41_counts_the_row_of_the_flag(self):
        """q8 under --kv-type is 592 bytes a slot on a Hy4.1 that has the flag. It was counted
        as the Q8_0 of STRATA_HY4_FLASH_KV, 672 bytes, the row of the program before it."""
        from strata_control import hy4_fit, hy4_flash, hy4_gguf
        rows = {"fp16": 1152, "bf16": 1152, "fp8": 576, "q8": 592, "q4": 304}
        self.assertEqual((hy4_fit.SWA_KV_TYPE_B_PER_SLOT, hy4_flash.KV_TYPE_ROW_BYTES, hy4_gguf.KV_TYPE_BYTES_PER_SLOT), (rows, rows, rows))
        self.assertEqual((hy4_fit.SWA_KV_Q8_B_PER_SLOT, hy4_flash.KV_ROW_BYTES["int8"], hy4_gguf.KV_BYTES_PER_SLOT["int8"]), (672, 672, 672))
        sizes = {self.CTX: {"fp16": 1.704, "bf16": 1.704, "fp8": 0.852, "q8": 0.876, "q4": 0.45},
                 self.FULL: {"fp16": 3.391, "bf16": 3.391, "fp8": 1.696, "q8": 1.743, "q4": 0.895}}
        for size in (hy4_fit.swa_ring_kv_gib, hy4_gguf.swa_kv_gib, hy4_flash.swa_kv_gib):
            name = f"{size.__module__}.{size.__name__}"
            for ctx, expect in sizes.items():
                self.assertEqual({word: size(ctx, kv_type=word) for word in FORMATS[1:]}, expect, name)
                for word in ("q8", "q8_0", "int8"):                                # the words of before keep the measured row of before
                    self.assertEqual(size(ctx, word), {self.CTX: 0.994, self.FULL: 1.978}[ctx], (name, word))
                self.assertEqual(size(ctx, "fp16"), expect["fp16"], name)
                self.assertEqual(size(ctx, "q8_0", kv_type="q8"), expect["q8"], name)      # a named format decides over the word of `kv`
                self.assertEqual(size(ctx, "fp16", kv_type="Q4"), expect["q4"], name)      # in any case
                for word in (None, "", "auto", "nope"):
                    self.assertEqual(size(ctx, "q8_0", kv_type=word), size(ctx, "q8_0"), (name, word))
        for word in FORMATS[1:]:
            self.assertEqual((hy4_flash.kv_row_bytes("int8", word), hy4_flash.kv_row_bytes("fp16", word.upper())), (rows[word], rows[word]), word)
        self.assertEqual((hy4_flash.kv_row_bytes("int8"), hy4_flash.kv_row_bytes("q8_0", "auto"), hy4_flash.kv_row_bytes("fp16")), (672, 672, 1152))
        reserve = {word: round(hy4_flash.trunk_reserve_gib(self.CTX, "int8", kv_type=word), 3) for word in (None, "auto", *FORMATS[1:])}
        self.assertEqual(reserve, {None: 11.58, "auto": 11.58, "fp16": 12.29, "bf16": 12.29, "fp8": 11.438, "q8": 11.461, "q4": 11.035})
        self.assertEqual(hy4_flash.trunk_reserve_gib(self.CTX, "fp16", kv_type="fp16"), hy4_flash.trunk_reserve_gib(self.CTX, "fp16"))

    def test_inkling_counts_the_bytes_of_a_named_format(self):
        """Every spelling of --kv-type is a word of the Inkling plan (int4, i8, e4m3 were not), every format has the
        row the engine stores it in, and every helper of the plan takes the format: the context, the slots and the
        K/V that stays on the card are counted with it. The rows are the engine's own, a visit and a token: fp16 and
        bf16 4096 and 32768 bytes, fp8 2112 and 16896, q8 2176 and 17408, q4 1152 and 9216. Equal bits are not equal
        rows: fp8 and q8 differ by their scales."""
        import inspect
        from strata_control import inkling_fit as fit
        gib = 2 ** 30
        self.assertEqual(fit.KV_WORD_FORMAT, {**{word: word for word in FORMATS[1:]}, **ALIASES})
        self.assertEqual(fit.KV_FORMAT_BITS, {word: bits for word, bits in mf.KV_BITS.items() if word not in KVARNS_BITS})
        for text, word in {**ALIASES, **{name: name for name in FORMATS[1:]}}.items():
            for spelled in (text, text.upper(), f" {text} "):
                self.assertEqual((fit.kv_format(spelled), fit.kv_bits(spelled)), (word, BITS[word]), spelled)
        for text in ("auto", "", None, "k8v8", "k8v4", "nvfp4", "q5_0"):            # k8v8 and k8v4 are the engine's own layouts, words of --kv
            self.assertEqual((fit.kv_format(text), fit.kv_bits(text), fit.kv_bytes_per_token(text)), (None, None, None), text)
        visit = {"fp16": 4096, "bf16": 4096, "fp8": 2112, "q8": 2176, "q4": 1152}   # K and V of 8 heads x 128 values, with their scales
        self.assertEqual(set(fit.KV_FORMAT_ROWS), set(FORMATS[1:]))
        self.assertEqual({word: fit.kv_bytes_per_token(word) for word in FORMATS[1:]}, {word: 8 * size for word, size in visit.items()})   # 8 global visits
        self.assertEqual({word: fit.kv_bytes_per_token(word) for word in FORMATS[1:]},
                         {"fp16": 32768, "bf16": 32768, "fp8": 16896, "q8": 17408, "q4": 9216})
        self.assertEqual({word: fit.kv_bytes_per_token(word) * self.FULL / gib for word in FORMATS[1:]},
                         {"fp16": 8.0, "bf16": 8.0, "fp8": 4.125, "q8": 4.25, "q4": 2.25})          # GiB of global K/V at 262144 tokens
        self.assertEqual({word: fit.KV_FORMAT_ROWS[word][1] for word in FORMATS[1:]},               # 40 SWA-1024 visits of the same bytes + 3.83 MB ShortConv, in GB
                         {word: round((40 * 1024 * size + 3.83e6) / 1e9, 3) for word, size in visit.items()})
        named = ("fp16", "bf16", "fp8", "q8", "q4")
        self.assertEqual([fit.global_kv_gb(self.FULL, 1, kv_type=word) for word in named], [8.59, 8.59, 4.429, 4.563, 2.416])
        self.assertEqual([fit.global_kv_total_gb(self.FULL, 1, kv_type=word) for word in named], [8.59, 8.59, 4.429, 4.563, 2.416])
        self.assertEqual([fit.swa_sconv_gb(1, kv_type=word) for word in named], [0.172, 0.172, 0.09, 0.093, 0.051])
        self.assertEqual([fit.kv_cache_gb(self.FULL, 1, kv_type=word) for word in named], [8.762, 8.762, 4.519, 4.656, 2.467])
        for word in named:                                                          # the GB of the plan are the engine's bytes
            self.assertEqual(fit.global_kv_gb(self.FULL, 1, kv_type=word), round(fit.kv_bytes_per_token(word) * self.FULL / 1e9, 3), word)
        self.assertGreater(fit.global_kv_gb(self.FULL, 1, kv_type="q4"), fit.global_kv_gb(self.FULL, 1, kv_type="q8") / 2)   # 4.5 bits a value with the scales
        self.assertGreater(fit.global_kv_gb(self.FULL, 1, kv_type="q8"), fit.global_kv_gb(self.FULL, 1, kv_type="fp8"))      # the same bits, more scales
        for call in (fit.kv_cache_gb, fit.global_kv_gb, fit.global_kv_total_gb):
            self.assertEqual(call(self.CTX, 1), call(self.CTX, 1, kv_type="fp16"), call.__name__)     # no format named: the rule of before, FP16 ...
            self.assertEqual(call(self.CTX, 1, fp8_kv=True, kv_type="bf16"), call(self.CTX, 1), call.__name__)   # a named format decides
            self.assertEqual(call(self.CTX, 1, kv_type="Q4_0"), call(self.CTX, 1, kv_type="q4"), call.__name__)  # in any spelling
            for word in (None, "", "auto", "k8v4", "nope"):
                self.assertEqual(call(self.CTX, 1, fp8_kv=True, kv_type=word), call(self.CTX, 1, fp8_kv=True), (call.__name__, word))
        self.assertEqual((fit.global_kv_gb(self.FULL, 1, fp8_kv=True), fit.swa_sconv_gb(1, fp8_kv=True)), (4.295, 0.088))   # ... or the FP8 row of before, which no format names
        self.assertEqual((fit.GLOBAL_KV_BYTES_PER_TOK_FP16, fit.GLOBAL_KV_BYTES_PER_TOK_FP8), (32768, 16384))
        for name in ("compute", "compute_unified", "place", "fits", "recommend", "rows", "max_context", "default_context", "context_check",
                     "parallel_fits", "max_parallel", "resident_parallel", "launch_parallel",
                     "kv_cache_gb", "global_kv_gb", "global_kv_total_gb", "swa_sconv_gb", "non_expert_gb", "elastic_plan"):
            self.assertIn("kv_type", inspect.signature(getattr(fit, name)).parameters, name)
        build = next(iter(fit.BUILDS))
        for backend in ("cuda", "hip", "metal", "sycl"):
            before = fit.place(build, 24.0, 64.0, ctx=self.CTX, backend=backend)
            for word in (None, "auto", "k8v4", "k8v8", ""):                         # nothing named: the plan of before, to the last key
                self.assertEqual(fit.place(build, 24.0, 64.0, ctx=self.CTX, backend=backend, kv_type=word), before, (backend, word))
            for text, word in (("fp16", "fp16"), ("bf16", "bf16"), ("fp8", "fp8"), ("q8", "q8"), ("q4", "q4"), ("Q8_0", "q8"), ("INT4", "q4")):
                placed = fit.place(build, 24.0, 64.0, ctx=self.CTX, backend=backend, kv_type=text)
                self.assertEqual(placed["kv_dtype"], "fp16" if backend == "sycl" else word, (backend, text))   # SYCL stores FP16 whatever is asked
        for backend in (None, "metal"):
            unified = {word: fit.place(build, None, 64.0, True, self.CTX, backend=backend, kv_type=word)["kv_dtype"] for word in FORMATS[1:]}
            self.assertEqual(unified, {word: word for word in FORMATS[1:]}, backend)
        small = dict(backend="cuda")                                                # a 12 GB card: the format decides what fits
        self.assertGreater(fit.max_context(build, 12.0, 32.0, kv_type="q4", **small), fit.max_context(build, 12.0, 32.0, kv_type="fp16", **small))
        self.assertTrue(fit.parallel_fits(build, 12.0, 32.0, False, self.CTX, 8, kv_type="fp8", **small))
        self.assertFalse(fit.parallel_fits(build, 12.0, 32.0, False, self.CTX, 8, kv_type="fp16", **small))   # a named format is the one stored: no fall to FP8
        self.assertTrue(fit.parallel_fits(build, 12.0, 32.0, False, self.CTX, 8, **small))                    # not named: the engine picks FP8, as before

    def test_setup_hands_inkling_the_format(self):
        """`tundra launch --kv-type` reaches the plans of the install: setup.py has the flag and gives
        Inkling's planner the format."""
        try:
            import setup
        except ImportError as exc:                                                  # setup.py needs the installer's packages
            self.skipTest(f"setup.py cannot be imported here: {exc}")
        for text, named in ((None, {}), ("auto", {}), ("k8v4", {}), ("q4", {"kv_type": "q4"}), ("FP8", {"kv_type": "fp8"}),
                            ("fp16", {"kv_type": "fp16"}), ("bf16", {"kv_type": "bf16"}), ("q8", {"kv_type": "q8"})):
            self.assertEqual(setup.inkling_named_kv(argparse.Namespace(kv_type=text)), named, text)
        self.assertEqual(setup.inkling_named_kv(argparse.Namespace()), {})
        for text, word in {**ALIASES, **{name: name for name in FORMATS}}.items():
            self.assertEqual(setup.kv_type_word(text.upper()), word, text)
        with self.assertRaises(argparse.ArgumentTypeError) as refused:
            setup.kv_type_word("q5")
        self.assertEqual(str(refused.exception), f"'q5' is not a KV format. Choose one of: {', '.join(FORMATS)}.")
        from strata_control import vram_fit
        self.assertEqual(vram_fit.KV_BYTES, setup.UD_FIT_KV_BYTES)                   # one table in two files, with the same words

    def test_setup_hands_nano_the_format(self):
        """`tundra launch --kv-type` and Nano's `--kv` reach the plan of the install: setup gives Nano's planner the
        format, and the plan counts its row, not the row of the --kv word beside it."""
        try:
            import setup
        except ImportError as exc:                                                  # setup.py needs the installer's packages
            self.skipTest(f"setup.py cannot be imported here: {exc}")
        cards = [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 29.3, "vendor": "nvidia"}]

        def planned(**typed) -> dict:
            return setup.nemochonk_plan(argparse.Namespace(vision_mode="gpu", mtp="off", **typed), "Ultra", cards, 64.0, False, False, self.CTX, True)

        before = planned(kv="q8_0")
        self.assertNotIn("kv_type", before)
        for word in (None, "auto"):
            self.assertEqual(planned(kv="q8_0", kv_type=word), before, word)
        self.assertEqual({key: value for key, value in planned(kv="q8_0", kv_type="q8").items() if key != "kv_type"}, before)   # one format, one plan
        for word, share in (("fp8", 47.0), ("q8", 46.9), ("q4", 43.0), ("bf16", 45.8), ("fp16", 45.8)):
            plan = planned(kv="q8_0", kv_type=word)
            self.assertEqual((plan["kv_type"], plan["kv"], plan["resident_pct"]), (STORED["nano"].get(word, word), "q8_0", share), word)

    def test_ds4_keeps_more_for_a_wider_format(self):
        """The DeepSeek V4.1 plan kept the K/V reserve of the layout before the flag for every format.
        A named format scales it by its rows; auto, q4 (the same rows) and no word are the plan of before."""
        from strata_control import dsv41_fit as fit
        self.assertEqual(set(fit.KV_TYPE_ROW_BYTES), set(FORMATS))
        self.assertEqual({word: round(fit.kv_reserve_scale(word), 3) for word in (None, *FORMATS, "FP16", "nope")},
                         {None: 1.0, "auto": 1.0, "fp16": 3.478, "bf16": 3.478, "fp8": 1.826, "q8": 1.87, "q4": 1.0, "FP16": 3.478, "nope": 1.0})
        self.assertEqual([fit.kv_reserve_gib(self.FULL, False, word) for word in (None, "q4", "q8", "fp16")], [2.5, 2.5, 4.674, 8.696])
        self.assertEqual([fit.kv_reserve_gib(self.CTX, False, word) for word in (None, "q4", "q8", "fp16")], [1.0, 1.0, 1.87, 3.478])
        self.assertEqual([fit.kv_reserve_gib(self.FULL, True, word) for word in (None, "q4", "q8", "fp16")], [0.25, 0.25, 0.467, 0.87])
        before = fit.fit_row("GSQ-RCO-IQ1_S", 24.0, 64.0)
        for word in (None, "auto", "q4"):
            self.assertEqual(fit.fit_row("GSQ-RCO-IQ1_S", 24.0, 64.0, kv_type=word), before, word)
        for word in ("fp16", "bf16", "fp8", "q8"):
            row = fit.fit_row("GSQ-RCO-IQ1_S", 24.0, 64.0, kv_type=word)
            self.assertEqual(set(row), set(before), word)
            self.assertNotEqual(row, before, word)                                   # the wider K/V takes room from the rest of the plan
        self.assertEqual(fit.plan(24.0, 64.0, kv_type="auto"), fit.plan(24.0, 64.0))
        self.assertNotEqual(fit.plan(24.0, 64.0, kv_type="fp16"), fit.plan(24.0, 64.0))

    def test_bf16_is_sixteen_bits_on_a_small_card(self):
        """bf16 was not a word of the Flash-Next tables: it was counted as int8, half its bytes, and four
        slots on a 12 GB card kept a 32K window on the card where fp16 keeps 16K."""
        from strata_control import gpu_fit
        table = gpu_fit.UNSLOTH_KV_BYTES_PER_TOK
        self.assertEqual((table["bf16"], table["fp8"], table["q8"], table["q4"]), (table["fp16"], table["int8"], table["int8"], table["q4_0"]))
        self.assertEqual((table["fp16"], table["int8"], table["q4_0"], table["k8v4"]), (2112, 1056, 576, 816))   # the rows of before
        window = {word: gpu_fit.unsloth_kv_resident_default(12.0, 64.0, self.CTX, kv=word, parallel=4)
                  for word in ("fp16", "bf16", "BF16", "int8", "q8", "fp8", "q4_0", "q4", "k8v4", None)}
        self.assertEqual(window, {"fp16": 16384, "bf16": 16384, "BF16": 16384, "int8": 32768, "q8": 32768, "fp8": 32768, "q4_0": 32768,
                                  "q4": 32768, "k8v4": 32768, None: 32768})
        for word, same in (("bf16", "fp16"), ("q8", "int8"), ("fp8", "int8"), ("q4", "q4_0")):      # --kv-type's words give the family's own answer
            for vram in (8.0, 12.0, 16.0, 24.0):
                for slots in (1, 2, 4, 8):
                    for ctx in (32768, self.CTX, self.FULL):
                        self.assertEqual(gpu_fit.unsloth_kv_resident_default(vram, 64.0, ctx, kv=word, parallel=slots),
                                         gpu_fit.unsloth_kv_resident_default(vram, 64.0, ctx, kv=same, parallel=slots), (word, vram, slots, ctx))

    def test_qwen4_and_flash_next_read_the_words_of_the_flag(self):
        """q4, q8, bf16 and fp8 have a row in every Qwen4 and Flash-Next table, and the K/V word of a start
        is read as the program reads it: the last one on the line, `--kv=WORD` too."""
        from strata_control import qwen4_fit, vram_fit
        size = qwen4_fit.kv_bytes_per_token
        self.assertEqual((size("bf16"), size("q8"), size("q4"), size("fp8")), (size("fp16"), size("int8"), size("q4_0"), size("int8")))
        self.assertEqual((size("BF16"), size("Q8"), size("Q4")), (size("fp16"), size("int8"), size("q4_0")))
        self.assertEqual((size("fp16"), size("int8"), size("q4_0"), size("k8v4")), (20480, 10560, 5760, 8160))   # the rows of before
        self.assertEqual((size(None), size("nope")), (size("fp16"), size("fp16")))
        self.assertTrue(qwen4_fit.kv_gib(self.CTX, 1, "fp16") > qwen4_fit.kv_gib(self.CTX, 1, "q8") > qwen4_fit.kv_gib(self.CTX, 1, "q4"))
        self.assertEqual(qwen4_fit.kv_gib(self.CTX, 1, "bf16"), qwen4_fit.kv_gib(self.CTX, 1, "fp16"))
        table = vram_fit.KV_BYTES
        self.assertEqual((table["bf16"], table["fp8"], table["q8"], table["q4"]), (table["fp16"], table["int8"], table["int8"], table["q4_0"]))
        self.assertEqual((table["fp16"], table["int8"], table["q4_0"], table["k8v4"]), (2112, 1056, 576, 816))
        for word in FORMATS[1:]:                                                    # a row under the word serve gives the engine, and under the flag's
            self.assertIn(NATIVE["qwen4"][word][1], table, word)
            self.assertIn(word, table, word)
        self.assertEqual(vram_fit.session_mib(self.FULL, "q4"), vram_fit.session_mib(self.FULL, "q4_0"))
        self.assertEqual(vram_fit.session_mib(self.FULL, "q8"), vram_fit.session_mib(self.FULL, "int8"))
        self.assertEqual(vram_fit.session_mib(self.FULL, "bf16"), vram_fit.session_mib(self.FULL, "fp16"))
        self.assertLess(vram_fit.session_mib(self.FULL, "q4"), vram_fit.session_mib(self.FULL, "q8"))
        plans = {word: vram_fit.plan("Qwen3.8-Flash-Next", 12.0, self.FULL, word, vendor="cuda")
                 for word in ("q4", "q4_0", "q8", "int8", "fp8", "bf16", "fp16")}
        self.assertEqual((plans["q4"], plans["q8"], plans["fp8"], plans["bf16"]), (plans["q4_0"], plans["int8"], plans["int8"], plans["fp16"]))
        self.assertEqual((round(plans["q4"].slack_mib, 1), round(plans["q8"].slack_mib, 1)), (3022.2, 1378.0))   # q4 was counted as int8: 1.6 GiB off on 12 GB
        for line, word in ((["--kv", "int8"], "int8"), (["--kv=Q4_0"], "q4_0"), (["--kv", "int8", "--kv=fp16"], "fp16"),
                           (["--kv=fp16", "--kv", "Q4"], "q4"), (["--kv-resident", "1"], None), ([], None), (["--kv"], None)):
            self.assertEqual(vram_fit.kv_of(line), word, line)

        class Planned(Exception):
            """The plan of the start was asked for: its K/V word is all this test reads."""

        seen = []

        def plan(model, vram_gb, ctx, kv, *rest, **kw):
            seen.append(kv)
            raise Planned

        with mock.patch.object(vram_fit, "plan", side_effect=plan):
            for line in (["--kv=q4_0"], ["--kv", "int8", "--kv=fp16"], ["--kv", "Q4"], []):
                with self.assertRaises(Planned):
                    vram_fit.fit_start({"model_name": "Qwen3.8-Flash-Next"}, ["--native", "/m/a.gguf", "--max-context", "131072", *line], 12288.0, "cuda")
        self.assertEqual(seen, ["q4_0", "fp16", "q4", "int8"])                       # `--kv=q4_0` was read as no word: the plan counted int8


class WindowsPaths(Programs):
    """A run config of Windows: the program is found by its file name, and the paths stay as they are written."""

    def test_the_program_is_known_by_its_file_name(self):
        for exe, row, family, arch, args in (
                ("C:\\Program Files\\Tundra\\tundra-nemochonk-sm86.exe", "nano-sm86", "nano", "nemochonk", ["--model", "D:\\models\\nano"]),
                ("C:\\Tundra\\bin\\TUNDRA-NEMOCHONK.EXE", "nano", "nano", "nemochonk", ["--model", "D:\\models\\nano.gguf"]),
                ("c:/tundra/strata-nemochonk-sm86.exe", "nano-sm86", "nano", "nemochonk", ["--model", "D:/models/nano"]),
                ("bin\\tundra-nemochonk.exe", "nano", "nano", "nemochonk", ["--model", "nano.gguf"]),
                ("C:\\Tundra\\tundra-glimmer-sm86.exe", "glimmer-sm86", "glimmer", "muse-glimmer", ["--gguf", "D:\\m\\g.gguf"]),
                ("C:\\Tundra\\strata-glimmer-sm86.exe", "glimmer-sm86", "glimmer", "muse-glimmer", ["--gguf", "D:\\m\\g.gguf"]),
                ("C:\\Tundra\\Tundra-Glimmer-SM86.Exe", "glimmer-sm86", "glimmer", "muse-glimmer", ["--gguf", "D:\\m\\g.gguf"]),
                ("C:\\Tundra\\tundra-glimmer.exe", "glimmer-sm86", "glimmer", "muse-glimmer", ["--model-dir", "D:\\m"]),
                ("C:\\Tundra\\tundra-glimmer.exe", "glimmer", "glimmer", "muse-glimmer", ["--model", "D:\\m\\g.gguf"]),
                ("C:\\Программы\\Тундра\\tundra-inkling.exe", "inkling", "inkling", "inkling2_loop", ["--native", "D:\\модели\\i.gguf"]),
                ("\\\\server\\share\\Tundra 0.1\\tundra-dsv41.exe", "dsv41", "dsv41", "deepseek41", ["--model", "\\\\server\\share\\m\\d.gguf"]),
                ("C:\\Tundra\\tundra.exe", "qwen4", "qwen4", "qwen4exp_q4_lite", ["--native", "D:\\m\\q.gguf"]),
                ("C:\\Tundra\\TUNDRA.EXE", "hy41", "hy41", "hy4-flash", ["--native", "D:\\m\\h.gguf", "--hy41-direct"])):
            cfg = {"exe": exe, "arch": arch, "args": args}
            self.assertEqual(modular_env.family_of(cfg), family, exe)
            self.assertEqual(modular_env.kv_runner(family, cfg), row, (exe, args))

    def test_the_paths_stay_as_written(self):
        model = "C:\\Users\\Ivan Petrov\\models\\Nano 95B\\model.gguf"
        cfg = {"exe": "C:\\Program Files\\Tundra\\tundra-nemochonk.exe", "arch": "nemochonk", "cwd": "C:\\Program Files\\Tundra",
               "args": ["--model", model, "--kv", "q8_0", "--ctx", "262144"], "user_args": ["--kv=bf16", "--mmproj", "D:\\mm proj.gguf"]}
        for word, given in (("q4", ["--kv", "q4_0"]), ("bf16", ["--kv", "bf16"]), ("q8", ["--kv", "q8_0"]), ("fp8", ["--kv-type", "fp8"])):
            out = modular_env.apply(cfg, asked("--kv-type", word))                   # a file that is not on this disk: the program's own words, else its parser decides
            self.assertEqual(out["args"], ["--model", model, "--ctx", "262144", *given])
            self.assertEqual(out["user_args"], ["--mmproj", "D:\\mm proj.gguf"])
            self.assertEqual((out["exe"], out["cwd"]), (cfg["exe"], cfg["cwd"]))

    def test_the_program_file_is_the_one_that_is_read(self):
        """A format with no word of the program's own: the file of the config's program says whether it has the flag."""
        cfg = {"exe": "C:\\Program Files\\Tundra\\tundra-dsv41.exe", "arch": "deepseek41", "cwd": "C:\\Program Files\\Tundra",
               "args": ["--model", "D:\\models\\ds4.gguf", "--max-context", "262144"]}
        for takes, given in ((True, ["--kv-type", "q4"]), (None, ["--kv-type", "q4"]), (False, None)):
            with mock.patch("serve.server_parts.engines.engine_has_text", return_value=takes) as probe:
                if given is None:
                    error = errors_of(modular_env.apply, cfg, asked("--kv-type", "q4"))[0]
                    self.assertTrue(error.endswith("tundra-dsv41 stores the KV cache as one format of its own and does not take --kv-type q4 yet"), error)
                else:
                    self.assertEqual(modular_env.apply(cfg, asked("--kv-type", "q4"))["args"], [*cfg["args"], *given])
            path, needle = probe.call_args.args
            self.assertTrue(str(path).endswith("tundra-dsv41.exe"), path)
            self.assertEqual(needle, b"--kv-type")
        hy41 = {"exe": "C:\\Tundra\\tundra.exe", "arch": "hy4-flash", "args": ["--native", "D:\\m\\h.gguf", "--hy41-direct"]}
        with mock.patch("serve.server_parts.engines.engine_has_text", return_value=None) as probe:   # Hy4.1 skips a flag it does not know
            error = errors_of(modular_env.apply, hy41, asked("--kv-type", "q4"))[0]
        self.assertTrue(error.endswith("tundra could not be read to see that it takes --kv-type q4"), error)
        self.assertEqual(probe.call_args.args[1], b"Hy4.1 --kv-type")                # the words of Hy4.1's own parser
        qwen4 = {"exe": "C:\\Tundra\\tundra.exe", "arch": "qwen4exp_q4_lite", "args": ["--native", "D:\\m\\q.gguf"]}
        with mock.patch("serve.server_parts.engines.engine_has_text", return_value=True) as probe:   # Qwen4 is not asked
            self.assertEqual(modular_env.apply(qwen4, asked("--kv-type", "q4"))["args"], [*qwen4["args"], "--kv", "q4_0"])
        probe.assert_not_called()

    def test_the_glimmer_runner_is_found_beside_the_portable_program(self):
        """A Glimmer profile that names --model-dir under tundra-glimmer.exe starts tundra-glimmer-sm86.exe of the same
        build: beside it, or in glimmer/sm86. That runner's file is the one read for the flag."""
        for folder in ("", "glimmer/sm86"):
            build = self.root / ("win" + folder.replace("/", "-"))
            (build / folder).mkdir(parents=True)
            (build / "tundra-glimmer.exe").write_bytes(NO_FLAG)                      # the portable program itself has no say here
            runner = build / folder / "tundra-glimmer-sm86.exe"
            cfg = {"exe": str(build / "tundra-glimmer.exe"), "arch": "muse-glimmer", "cwd": str(build),
                   "args": ["--model-dir", str(self.root), "--gguf", str(self.root / "model.gguf"), "--kv-type", "auto"]}
            self.assertEqual(modular_env._program_file(cfg, "glimmer-sm86"), build / "tundra-glimmer-sm86.exe")   # no runner yet: the name beside
            runner.write_bytes(self.program_text("new", "tundra-glimmer-sm86"))
            self.assertEqual(modular_env._program_file(cfg, "glimmer-sm86"), runner)
            with mock.patch.object(modular_env, "glimmer_frontend", return_value=self.root / "new" / "glimmer_serve.py"):
                self.assertEqual(kv_words(modular_env.apply(cfg, asked("--kv-type", "fp8"))["args"]), [["--kv-type", "fp8"]], folder)
                self.assertEqual(modular_env.kv_sm86_words(cfg), SERVE_NEW, folder)
                runner.write_bytes(SM86_NO_FLAG)                                     # the runner of before under the same name
                self.assertEqual(kv_words(modular_env.apply(cfg, asked("--kv-type", "q8"))["args"]), [["--kv-type", "int8"]], folder)
                self.assertTrue(errors_of(modular_env.apply, cfg, asked("--kv-type", "fp8"))[0].endswith("does not take --kv-type fp8 yet"), folder)
                self.assertEqual(modular_env.kv_sm86_words(cfg), SERVE_OLD, folder)
        relative = {"exe": "tundra-glimmer.exe", "cwd": str(build), "arch": "muse-glimmer", "args": ["--model-dir", "m"]}
        self.assertEqual(modular_env._program_file(relative, "glimmer-sm86"), runner)   # a program named without its folder: the config's cwd


if __name__ == "__main__":
    unittest.main()
