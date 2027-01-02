"""The unified modular flags as serve applies them (serve/modular_env.py): what the environment asks for is written into
the engine's arguments in the words of each model family, a setting the family's engine cannot take stops the start, and
TUNDRA_DISABLE switches Vision, Prompt Cache, Tools and Thinking off.  No GPU, no model, no network.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

import modular_flags as mf
from serve import dsv41_kind, hy4_kind, inkling_kind, modular_env, muse_kind, nemochonk_kind
from strata_control import user_args

WORK = Path(os.path.abspath(os.sep)) / "work"


def at(name: str) -> str:
    return str(WORK / name)


def asked(*words) -> dict:
    """The environment `bin/tundra serve <words>` leaves for the server."""
    env = {}
    mf.apply(["serve", "--config", "run.json", *words], env, check_files=False, cwd=WORK)
    return env


def pair(args: list, flag: str, count: int = 1) -> list:
    """`flag` and the `count` words after it, as the engine reads them."""
    where = args.index(flag)
    return args[where:where + 1 + count]


HY41 = {"exe": "/opt/tundra/tundra", "arch": "hy4-flash",
        "args": ["--native", "/m/Maya-S-00001-of-00002.gguf", "--hy41-direct", "--context", "16384", "--engram-mode", "ram",
                 "--draft", "dfly", "--draft-model", "/m/dfly.gguf", "--draft-max", "7", "--vision-shard", "/m/mmproj.gguf", "--tp", "4"]}
QWEN4 = {"exe": "/opt/tundra/tundra", "args": ["--pack", "/m/pack", "--native", "/m/qwen4.gguf", "--vision"],
         "vision": {"exe": "/opt/tundra/tundra-vision", "mmproj": "/m/mmproj.gguf"}, "mcp_servers": {"files": {"command": "x"}}}
GLIMMER = {"exe": "/opt/tundra/tundra-glimmer", "arch": muse_kind.ARCH,
           "args": ["--model", "/m/glimmer.gguf", "--draft", "/m/dflash.gguf", "--mmproj", "/m/mmproj.gguf"]}
NANO = {"exe": "/opt/tundra/tundra-nemochonk", "arch": nemochonk_kind.ARCH,
        "args": ["--model", "/m/nano.gguf", "--mmproj", "/m/pixtral.gguf", "--mtp", "1"]}
NANO_SM86 = {"exe": "/opt/tundra/tundra-nemochonk-sm86", "arch": nemochonk_kind.ARCH,              # as configs/prepare.py writes it, for one card
             "args": ["--model", "/m/nano", "--ctx", "262144", "--placement", "split", "--dense-quant", "q6all", "--split-fast", "--cpu-q8", "--mtp", "1",
                      "--vram-reserve-gb", "0.5", "--route-packet", "--split-early-cpu", "--cache-budget", "4"]}
INKLING = {"exe": "/opt/tundra/tundra-inkling", "arch": inkling_kind.ARCH,
           "args": ["--model", "/m/inkling.gguf", "--dspark", "/m/dspark.gguf", "--vision", "/m/mmproj.gguf", "--ssd-experts"]}
DSV41 = {"exe": "/opt/tundra/tundra-dsv41", "arch": dsv41_kind.ARCH,
         "args": ["--model", "/m/dsv41.gguf", "--mmproj", "/m/mmproj.gguf", "--mmap-experts", "auto"]}


def refused(cfg: dict, *words) -> list:
    try:
        modular_env.apply(cfg, asked(*words))
    except mf.ModularFlagError as exc:
        assert exc.exit_code == 2
        return exc.errors
    return []


class Families(unittest.TestCase):
    def test_hy41_gguf_without_direct_flag(self):
        for arch in ("hy4-flash", "hy4flash"):
            self.assertEqual(modular_env.family_of({"arch": arch}), "hy41")
            for flag in ("--native", "--model"):
                cfg = {"arch": arch, "args": [flag, "foo.gguf"]}
                self.assertEqual(modular_env.family_of(cfg), "hy41")
                out = modular_env.apply(cfg, asked("--tp", "4"))
                self.assertEqual(pair(out["args"], "--tp"), ["--tp", "4"])
                self.assertEqual(modular_env.family_of({"arch": arch, "args": [flag, "m.strata"]}), "hy4")
        for exe in ("tundra-hy4", "component:strata-hy4"):
            self.assertEqual(modular_env.family_of({"exe": exe, "args": ["--native", "m.GGUF"]}), "hy41")
        self.assertEqual(modular_env.family_of({"exe": "tundra", "args": ["--native", "m.gguf"]}), "qwen4")

    def test_each_config_is_its_family(self):
        for cfg, family in ((HY41, "hy41"), (QWEN4, "qwen4"), (GLIMMER, "glimmer"), (NANO, "nano"), (INKLING, "inkling"), (DSV41, "dsv41"),
                            ({"exe": "strata-hy4", "args": ["--native", "m.strata", "--engram", "e.strata"]}, "hy4"),
                            ({"exe": "tundra-hy4", "args": ["--native", "m.gguf", "--hy41-direct"]}, "hy41")):
            self.assertEqual(modular_env.family_of(cfg), family)
            self.assertIn(family, mf.FAMILY_SUPPORT)

    def test_nothing_asked_changes_nothing(self):
        for cfg in (HY41, QWEN4, GLIMMER, NANO, INKLING, DSV41):
            self.assertIs(modular_env.apply(cfg, {}), cfg)
            self.assertIs(modular_env.apply(cfg, {"PATH": "/bin", "STRATA_TOOLS": "/opt/tools"}), cfg)
            self.assertEqual(modular_env.lines(cfg), [])
        self.assertIsNone(modular_env.settled({}))

    def test_the_config_given_is_never_changed(self):
        before = json.dumps(HY41, sort_keys=True)
        out = modular_env.apply(HY41, asked("--tp", "2", "--cvec", "vec.gguf", "--no-vision", "--no-thinking"))
        self.assertEqual(json.dumps(HY41, sort_keys=True), before)
        self.assertIsNot(out["args"], HY41["args"])

    def test_a_wrong_variable_stops_the_start(self):
        with self.assertRaises(mf.ModularFlagError) as caught:
            modular_env.apply(HY41, {"TUNDRA_TP": "5"})
        self.assertEqual(caught.exception.exit_code, 2)
        self.assertIn("TUNDRA_TP: 1, 2, 3 or 4 is expected", caught.exception.errors[0])


class Hy41(unittest.TestCase):
    def test_the_line_of_the_audit_reaches_the_engine(self):
        # bin/tundra serve --profile maya_s_4gpu.json --parallel tp --tp 4 --cvec vec.gguf:1.0 --specdec dfly
        out = modular_env.apply(HY41, asked("--parallel", "tp", "--tp", "4", "--cvec", "vec.gguf:1.0", "--specdec", "dfly"))
        args = out["args"]
        self.assertEqual(pair(args, "--tp"), ["--tp", "4"])
        self.assertEqual(pair(args, "--cvec"), ["--cvec", at("vec.gguf")])              # the engine's own spelling of vec.gguf:1.0
        self.assertEqual(pair(args, "--cvec-scale"), ["--cvec-scale", "1.0"])
        self.assertEqual(pair(args, "--draft"), ["--draft", "dfly"])
        self.assertEqual(pair(args, "--draft-model"), ["--draft-model", "/m/dfly.gguf"])
        self.assertEqual(args.count("--tp"), 1)
        self.assertEqual(modular_env.lines(out), [f"[strata] modular flags (hy41): --parallel tp --tp 4 --cvec {at('vec.gguf')}:1.0 --specdec dfly"])

    def test_the_variables_alone_do_the_same(self):
        env = {"TUNDRA_PARALLEL": "tp", "TUNDRA_TP": "2", "TUNDRA_CVEC": "/v/steer.gguf:-0.75", "TUNDRA_CVEC_LAYERS": "1:41",
               "TUNDRA_OFFLOAD": "nvme", "TUNDRA_SPECDEC": "off", "TUNDRA_DISABLE": "prompt-cache"}
        for prefix in ("TUNDRA_", "STRATA_"):
            out = modular_env.apply(HY41, {prefix + key[len("TUNDRA_"):]: value for key, value in env.items()})
            args = out["args"]
            self.assertEqual(pair(args, "--tp"), ["--tp", "2"])
            self.assertEqual(pair(args, "--engram-mode"), ["--engram-mode", "nvme"])
            self.assertEqual(pair(args, "--cvec"), ["--cvec", "/v/steer.gguf"])
            self.assertEqual(pair(args, "--cvec-scale"), ["--cvec-scale", "-0.75"])      # a negative scale reaches the engine as it is
            self.assertEqual(pair(args, "--cvec-layers"), ["--cvec-layers", "1:41"])
            for gone in ("--draft", "--draft-model", "--draft-max", "--mtp"):
                self.assertNotIn(gone, args)
            self.assertEqual(out[modular_env.MARK]["env"], {"STRATA_HY4_FLASH_NO_REUSE": "1"})

    def test_one_rank_replaces_the_degree_of_the_profile(self):
        for words in (("--parallel", "tp", "--tp", "1"), ("--tp", "1"), ("--parallel", "tp")):
            args = modular_env.apply(HY41, asked(*words))["args"]
            self.assertEqual(pair(args, "--tp"), ["--tp", "1"], words)
            self.assertEqual(args.count("--tp"), 1)
        untouched = modular_env.apply(HY41, asked("--cvec", "vec.gguf"))["args"]         # the split was not named: the profile's own stays
        self.assertEqual(pair(untouched, "--tp"), ["--tp", "4"])

    def test_drafters(self):
        mtp = modular_env.apply(HY41, asked("--specdec", "mtp"))["args"]
        self.assertIn("--mtp", mtp)
        self.assertNotIn("--draft", mtp)
        no_file = {**HY41, "args": ["--native", "/m/a.gguf", "--hy41-direct", "--mtp"]}
        self.assertIn("--specdec dfly: Hy4.1: the profile names no drafter file", refused(no_file, "--specdec", "dfly")[0])
        named = {**HY41, "args": ["--native", "/m/a.gguf", "--hy41-direct", "--mtp", "--draft-model", "/m/dfly.gguf"]}
        args = modular_env.apply(named, asked("--specdec", "dfly"))["args"]
        self.assertEqual((pair(args, "--draft"), "--mtp" in args), (["--draft", "dfly"], False))
        kept = {**HY41, "args": ["--native", "/m/a.gguf", "--hy41-direct", "--draft", "dfly2.1", "--draft-model", "/m/d.gguf"]}
        self.assertEqual(pair(modular_env.apply(kept, asked("--specdec", "dfly"))["args"], "--draft"), ["--draft", "dfly2.1"])

    def test_the_last_layer_and_the_layer_count(self):
        args = modular_env.apply(HY41, asked("--cvec", "vec.gguf", "--cvec-layers", "8:-1"))["args"]
        self.assertEqual(pair(args, "--cvec-layers"), ["--cvec-layers", "8:41"])
        self.assertIn("--cvec-layers: Hy4.1: its layers are 0..41", refused(HY41, "--cvec", "vec.gguf", "--cvec-layers", "8:64")[0])
        replaced = {**HY41, "args": [*HY41["args"], "--cvec", "/old.gguf", "--cvec-scale", "3", "--cvec-layers", "1:2"]}
        args = modular_env.apply(replaced, asked("--cvec", "new.gguf:-2"))["args"]       # the command line replaces the profile's vector
        self.assertEqual((args.count("--cvec"), pair(args, "--cvec"), pair(args, "--cvec-scale")), (1, ["--cvec", at("new.gguf")], ["--cvec-scale", "-2.0"]))
        self.assertNotIn("--cvec-layers", args)

    def test_expert_parallel_reaches_the_engine(self):
        for words, degree in ((("--parallel", "ep", "--ep", "2"), "2"), (("--ep", "4"), "4"), (("--ep", "2"), "2")):
            args = modular_env.apply(HY41, asked(*words))["args"]
            self.assertEqual(pair(args, "--ep"), ["--ep", degree], words)
            self.assertEqual((args.count("--ep"), "--tp" in args, "--parallel" in args), (1, False, False), words)   # the profile's --tp 4 gives way
        one = modular_env.apply(HY41, asked("--parallel", "ep", "--ep", "1"))["args"]    # one rank is one GPU
        self.assertEqual((pair(one, "--tp"), "--ep" in one), (["--tp", "1"], False))
        # the profile's own mode word gives way; its `--parallel 4` (requests at once) is not a mode and stays
        mixed = {**HY41, "args": [*HY41["args"], "--parallel", "tp", "--ep", "1", "--parallel", "4"], "user_args": ["--parallel=ep", "--ep", "2"]}
        out = modular_env.apply(mixed, asked("--tp", "2"))
        self.assertEqual((pair(out["args"], "--tp"), pair(out["args"], "--parallel"), out["args"].count("--parallel"), "--ep" in out["args"]),
                         (["--tp", "2"], ["--parallel", "4"], 1, False))
        self.assertEqual(out["user_args"], [])

    def test_every_control_vector_reaches_the_engine(self):
        out = modular_env.apply(HY41, asked("--cvec", "calm.gguf:0.8", "--cvec", "formal.gguf:-0.4", "--cvec-layers", "8:24",
                                            "--cvec", "plain.gguf", "--cvec-layers", "30:-1"))
        args = out["args"]
        groups = args[args.index("--cvec"):]
        self.assertEqual(groups, ["--cvec", at("calm.gguf"), "--cvec-scale", "0.8",
                                  "--cvec", at("formal.gguf"), "--cvec-scale", "-0.4", "--cvec-layers", "8:24",
                                  "--cvec", at("plain.gguf"), "--cvec-scale", "1.0", "--cvec-layers", "30:41"])
        self.assertIn("--cvec-layers: Hy4.1: its layers are 0..41", refused(HY41, "--cvec", "a.gguf", "--cvec", "b.gguf", "--cvec-layers", "8:64")[0])
        env = modular_env.apply(HY41, {"TUNDRA_CVEC": "/v/a.gguf:2;/v/b.gguf:-1", "TUNDRA_CVEC_LAYERS": ";3:9"})["args"]
        self.assertEqual(env[env.index("--cvec"):], ["--cvec", "/v/a.gguf", "--cvec-scale", "2.0", "--cvec", "/v/b.gguf", "--cvec-scale", "-1.0", "--cvec-layers", "3:9"])

    def test_what_the_engine_cannot_take_is_refused(self):
        for words, part in ((("--parallel", "hybrid", "--tp", "2", "--ep", "2"), "--parallel hybrid: Hy4.1 does not take it: it shares the model by tensor parallel or by expert parallel"),
                            (("--tp", "2", "--ep", "2"), "--parallel hybrid: Hy4.1 does not take it"),
                            (("--expert-predictor", "net.gguf"), "--expert-predictor: Hy4.1 does not take it"),
                            (("--router-plugin", "topk:8"), "--router-plugin: Hy4.1 does not take it"),
                            (("--looped-adapter", "loop.gguf"), "--looped-adapter: Hy4.1 does not take it"),
                            (("--specdec", "dflash2"), "--specdec dflash2: Hy4.1 does not take it")):
            errors = refused(HY41, *words)
            self.assertTrue(errors and errors[0].startswith(part), (words, errors))
        both = refused(HY41, "--expert-predictor", "net.gguf", "--specdec", "dspark")   # every problem at once
        self.assertEqual(len(both), 2, both)


class OtherFamilies(unittest.TestCase):
    def test_qwen4(self):
        self.assertEqual(refused(QWEN4, "--cvec", "a.gguf", "--cvec-layers", "2:30", "--cvec", "b.gguf")[0].split(":")[0], "--cvec-layers")
        shared = modular_env.apply(QWEN4, asked("--cvec", "calm.gguf:0.8", "--cvec-layers", "2:30", "--cvec", "formal.gguf:-0.4", "--cvec-layers", "2:30",
                                                "--offload", "nvme", "--specdec", "dflash2", "--looped-adapter", "loop.gguf"))
        args = shared["args"]
        self.assertEqual(pair(args, "--control-vector-scaled"), ["--control-vector-scaled", f"{at('calm.gguf')}:0.8,{at('formal.gguf')}:-0.4"])
        self.assertEqual(pair(args, "--control-vector-layer-range", 2), ["--control-vector-layer-range", "2", "30"])
        # the engine reads 0 as block zero and -1 as the model's last block: both reach it as they were given
        for layers, words in (("2:-1", ["2", "-1"]), ("0:0", ["0", "0"]), ("5:5", ["5", "5"])):
            ranged = modular_env.apply(QWEN4, asked("--cvec", "calm.gguf", "--cvec-layers", layers))["args"]
            self.assertEqual(pair(ranged, "--control-vector-layer-range", 2), ["--control-vector-layer-range", *words], layers)
        self.assertNotIn("--control-vector-layer-range", modular_env.apply(QWEN4, asked("--cvec", "calm.gguf"))["args"])
        replaced = {**QWEN4, "args": [*QWEN4["args"], "--control-vector-layer-range", "1", "-1", "--control-vector", "/old.gguf"]}
        again = modular_env.apply(replaced, asked("--cvec", "calm.gguf", "--cvec-layers", "4:-1"))["args"]
        self.assertEqual((again.count("--control-vector-layer-range"), pair(again, "--control-vector-layer-range", 2), "--control-vector" in again),
                         (1, ["--control-vector-layer-range", "4", "-1"], False))
        self.assertEqual((pair(args, "--ple-io"), "--mmap-experts" in args), (["--ple-io", "direct"], True))
        self.assertEqual(pair(args, "--loop-adapter"), ["--loop-adapter", at("loop.gguf")])
        self.assertEqual(shared["drafting"], "dflash2")
        self.assertTrue(refused(QWEN4, "--cvec", "a.gguf", "--cvec-layers", "2:30", "--cvec", "b.gguf", "--cvec-layers", "3:30"))
        ram = modular_env.apply({**QWEN4, "args": [*QWEN4["args"], "--mmap-experts", "--ple-io", "mmap"]}, asked("--offload", "ram", "--specdec", "off"))
        self.assertEqual((pair(ram["args"], "--ple-io"), "--mmap-experts" in ram["args"], ram["drafting"], ram["mtp"]), (["--ple-io", "ram"], False, "off", False))
        self.assertEqual(pair(modular_env.apply(QWEN4, asked("--no-prompt-cache"))["args"], "--prompt-cache"), ["--prompt-cache", "0"])
        # the single-GPU serve path: more than one rank, the predictor and the router are refused, not dropped
        for words in (("--tp", "2"), ("--parallel", "tp", "--tp", "4"), ("--ep", "2"), ("--expert-predictor", "net.gguf"),
                      ("--router-plugin", "topk:8"), ("--specdec", "dfly"), ("--specdec", "dspark")):
            errors = refused(QWEN4, *words)
            self.assertTrue(errors and "Qwen4 does not take it" in errors[0], (words, errors))
        self.assertEqual(refused(QWEN4, "--parallel", "tp", "--tp", "1"), [])            # one rank is one GPU
        # Qwen4 runtime GGUF LoRA adapters (single, stacked, zero-scale, explicit 1.0, and replacement).
        lora_cfg = {**QWEN4, "args": [*QWEN4["args"], "--lora", "/old/prev.lora.gguf"]}
        lora_out = modular_env.apply(lora_cfg, asked("--lora", "a.lora.gguf", "--lora", "b.lora.gguf:0.5",
                                                     "--lora", "c.lora.gguf:0", "--lora", "d.lora.gguf:1.0"))["args"]
        self.assertNotIn("/old/prev.lora.gguf", lora_out)
        lora_tail = lora_out[lora_out.index("--lora"):]
        self.assertEqual(lora_tail, ["--lora", at("a.lora.gguf"), "--lora", f"{at('b.lora.gguf')}:0.5",
                                     "--lora", f"{at('c.lora.gguf')}:0.0", "--lora", f"{at('d.lora.gguf')}:1.0"])
        for unsupported, label in ((NANO, "Nano"), (INKLING, "Inkling")):
            errs = refused(unsupported, "--lora", "fix.lora.gguf")
            self.assertTrue(errs and f"--lora: {label} does not take it" in errs[0], (label, errs))

    def test_lora_on_nano_sm86_and_dsv41(self):
        # Nano SM86 (1x and multi-GPU TP2/TP3/TP4) forwards stacked --lora flags and replaces stale profile entries.
        for gpus in ("1", "2", "3", "4"):
            nano_sm86 = {"exe": "/opt/tundra/tundra-nemochonk-sm86", "arch": nemochonk_kind.ARCH,
                         "args": ["--model", "/m/nano", "--gpus", gpus, "--lora", "/old/prev.lora.gguf"]}
            out = modular_env.apply(nano_sm86, asked("--lora", "a.lora.gguf", "--lora", "b.lora.gguf:0.5",
                                                     "--lora", "c.lora.gguf:0"))["args"]
            self.assertNotIn("/old/prev.lora.gguf", out)
            self.assertEqual(out[out.index("--lora"):],
                             ["--lora", at("a.lora.gguf"), "--lora", f"{at('b.lora.gguf')}:0.5",
                              "--lora", f"{at('c.lora.gguf')}:0.0"])
        # Legacy portable Nano binary refuses --lora cleanly pointing to tundra-nemochonk-sm86.
        legacy_err = refused(NANO, "--lora", "fix.lora.gguf")
        self.assertTrue(legacy_err and "tundra-nemochonk-sm86" in legacy_err[0], legacy_err)

        # DeepSeek-V4.1-Flash forwards stacked --lora on 1x and multi-GPU TP2/TP4.
        for tp in ("1", "2", "4"):
            dsv_prev = {**DSV41, "args": [*DSV41["args"], "--lora", "/old/prev.lora.gguf"]}
            dsv_out = modular_env.apply(dsv_prev, asked("--tp", tp, "--lora", "a.lora.gguf",
                                                        "--lora", "b.lora.gguf:0.25",
                                                        "--lora", "c.lora.gguf:0"))["args"]
            self.assertNotIn("/old/prev.lora.gguf", dsv_out)
            self.assertEqual(pair(dsv_out, "--tp"), ["--tp", tp])
            self.assertEqual(dsv_out[dsv_out.index("--lora"):],
                             ["--lora", at("a.lora.gguf"), "--lora", f"{at('b.lora.gguf')}:0.25",
                              "--lora", f"{at('c.lora.gguf')}:0.0"])

        # TUNDRA_LORA_SCALE applies to unscaled entries in TUNDRA_LORA.
        env_scaled = {"TUNDRA_LORA": "a.lora.gguf;b.lora.gguf:0.25", "TUNDRA_LORA_SCALE": "0.5;0.75"}
        scaled_args = modular_env.apply(DSV41, env_scaled)["args"]
        self.assertEqual(scaled_args[scaled_args.index("--lora"):],
                         ["--lora", f"{Path('a.lora.gguf').resolve()}:0.5",
                          "--lora", f"{Path('b.lora.gguf').resolve()}:0.25"])

    def test_lora_on_hy41_and_glimmer(self):
        # HY41 fixture defaults to --tp 4: active LoRA is refused on multi-GPU TP/EP, while :0 no-op is allowed.
        tp_err = refused(HY41, "--lora", "fix.lora.gguf")
        self.assertTrue(tp_err and "multi-GPU" in tp_err[0], tp_err)
        zero_tp4 = modular_env.apply(HY41, asked("--lora", "fix.lora.gguf:0"))["args"]
        self.assertEqual(pair(zero_tp4, "--lora"), ["--lora", f"{at('fix.lora.gguf')}:0.0"])

        # Single-GPU Hy4.1 forwards stacked --lora flags and replaces stale profile --lora entries.
        hy_prev = {**HY41, "args": [*HY41["args"], "--lora", "/old/prev.lora.gguf"]}
        hy_out = modular_env.apply(hy_prev, asked("--tp", "1", "--lora", "a.lora.gguf", "--lora", "b.lora.gguf:0.5"))["args"]
        self.assertNotIn("/old/prev.lora.gguf", hy_out)
        self.assertEqual(pair(hy_out, "--tp"), ["--tp", "1"])
        self.assertEqual(hy_out[hy_out.index("--lora"):],
                         ["--lora", at("a.lora.gguf"), "--lora", f"{at('b.lora.gguf')}:0.5"])

        # Legacy --pack Hy4 profile refuses active --lora.
        hy_pack = {"exe": "/opt/tundra/tundra-hy4", "arch": "hy4-flash",
                   "args": ["--native", "/m/hy41.gguf", "--pack", "/m/pack"]}
        pack_err = refused(hy_pack, "--lora", "fix.lora.gguf")
        self.assertTrue(pack_err and "direct GGUF" in pack_err[0], pack_err)

        # Glimmer portable (--model) and SM86 (--model-dir) forward stacked --lora and refuse --gpus > 1 with active --lora.
        for g_cfg in (GLIMMER,
                      {"exe": "/opt/tundra/tundra-glimmer-sm86", "arch": muse_kind.ARCH,
                       "args": ["--model-dir", "/m", "--gguf", "glimmer.gguf", "--lora", "/old/g.lora.gguf"]}):
            g_out = modular_env.apply(g_cfg, asked("--lora", "a.lora.gguf", "--lora", "b.lora.gguf:0.25",
                                                   "--lora", "c.lora.gguf:0"))["args"]
            self.assertNotIn("/old/g.lora.gguf", g_out)
            self.assertEqual(g_out[g_out.index("--lora"):],
                             ["--lora", at("a.lora.gguf"), "--lora", f"{at('b.lora.gguf')}:0.25",
                              "--lora", f"{at('c.lora.gguf')}:0.0"])
        g_tp2 = {"exe": "/opt/tundra/tundra-glimmer-sm86", "arch": muse_kind.ARCH,
                 "args": ["--model-dir", "/m", "--gpus", "2"]}
        g_err = refused(g_tp2, "--lora", "fix.lora.gguf")
        self.assertTrue(g_err and "multi-GPU" in g_err[0], g_err)
        g_zero = modular_env.apply(g_tp2, asked("--lora", "fix.lora.gguf:0"))["args"]
        self.assertEqual(pair(g_zero, "--lora"), ["--lora", f"{at('fix.lora.gguf')}:0.0"])

        # Glimmer SM86 supports --tp 1/2/3/4, replacing saved --gpus, and refuses --tp > 1 with active --lora.
        g_sm86 = {"exe": "/opt/tundra/tundra-glimmer-sm86", "arch": muse_kind.ARCH,
                  "args": ["--model-dir", "/m", "--gpus", "4"]}
        for deg in ("1", "2", "3", "4"):
            tp_out = modular_env.apply(g_sm86, asked("--tp", deg))["args"]
            self.assertNotIn("--gpus", tp_out)
            self.assertEqual(pair(tp_out, "--tp"), ["--tp", deg])
        tp3_lora_err = refused(g_sm86, "--tp", "3", "--lora", "fix.lora.gguf")
        self.assertTrue(tp3_lora_err and "multi-GPU" in tp3_lora_err[0], tp3_lora_err)
        g_prof_lora = {"exe": "/opt/tundra/tundra-glimmer-sm86", "arch": muse_kind.ARCH,
                       "args": ["--model-dir", "/m", "--lora", "/m/fix.lora.gguf"]}
        prof_lora_err = refused(g_prof_lora, "--tp", "2")
        self.assertTrue(prof_lora_err and "multi-GPU" in prof_lora_err[0], prof_lora_err)

    def test_glimmer_is_dense(self):
        for words in (("--offload", "ram"), ("--offload", "nvme"), ("--expert-predictor", "net.gguf"), ("--tp", "2"), ("--cvec", "a.gguf"),
                      ("--specdec", "mtp"), ("--looped-adapter", "loop.gguf")):
            errors = refused(GLIMMER, *words)
            self.assertTrue(errors and "Glimmer does not take it" in errors[0], (words, errors))
        self.assertEqual(modular_env.apply(GLIMMER, asked("--specdec", "dflash2"))["args"], GLIMMER["args"])
        self.assertNotIn("--draft", modular_env.apply(GLIMMER, asked("--specdec", "off"))["args"])
        bare = {**GLIMMER, "args": ["--model", "/m/glimmer.gguf"]}
        self.assertIn("the profile names no drafter file", refused(bare, "--specdec", "dflash2")[0])
        self.assertEqual(modular_env.apply(GLIMMER, asked("--no-prompt-cache"))["args"], GLIMMER["args"] + ["--no-prompt-cache"])

    def test_nano(self):
        self.assertEqual(modular_env.apply(NANO, asked("--offload", "ram", "--specdec", "mtp"))["args"], NANO["args"])
        self.assertEqual(pair(modular_env.apply(NANO, asked("--specdec", "off"))["args"], "--mtp"), ["--mtp", "0"])
        self.assertIn("--no-prompt-cache", modular_env.apply(NANO, asked("--no-prompt-cache"))["args"])
        for words in (("--offload", "nvme"), ("--tp", "2"), ("--cvec", "a.gguf"), ("--specdec", "dflash2")):
            errors = refused(NANO, *words)
            self.assertTrue(errors and "Nano does not take it" in errors[0], (words, errors))

    def test_nano_on_four_cards(self):
        # the profile configs/prepare.py writes is for one card: its split options stop the engine's four-card mode
        sm86, written = NANO_SM86, NANO_SM86["args"]
        four = ["--model", "/m/nano", "--ctx", "262144", "--dense-quant", "q6all", "--mtp", "1", "--vram-reserve-gb", "0.5"]
        self.assertEqual(modular_env.apply(sm86, asked("--tp", "4"))["args"],
                         four + ["--gpus", "4", "--placement", "tp4", "--graphs", "--chunk", "2048", "--tp-rsag", "1", "--tp-pp-bf16", "1", "--tp-stripes", "16"])
        three = [*written, "--gpus", "3", "--graphs", "--split-pipe", "--chunk", "1024", "--tp-pp-bf16", "0"]     # a layer split gives way, the user's choices stay
        self.assertEqual(modular_env.apply({**sm86, "args": three}, asked("--tp", "4", "--specdec", "off"))["args"],
                         [*(w for w in four if w not in ("--mtp", "1")), "--chunk", "1024", "--tp-pp-bf16", "0", "--gpus", "4", "--placement", "tp4", "--graphs",
                          "--tp-rsag", "1", "--tp-stripes", "16", "--mtp", "0"])
        self.assertEqual(modular_env.apply(sm86, asked("--tp", "1"))["args"], written)
        self.assertIn("use tundra-nemochonk-sm86", refused(NANO, "--tp", "4")[0])                 # the GGUF engine has no such mode
        self.assertIn("--gpus 2", refused(sm86, "--tp", "2")[0])

    def test_nano_on_four_cards_keeps_what_the_person_set(self):
        cards4 = {**NANO_SM86, "user_args": ["--chunk", "1024", "--tp-pp-bf16", "0", "--tp-rsag", "0", "--tp-stripes", "64"]}
        started = nemochonk_kind.engine_args(modular_env.apply(cards4, asked("--tp", "4")), announce=False)
        for flag, value in (("--chunk", "1024"), ("--tp-pp-bf16", "0"), ("--tp-rsag", "0"), ("--tp-stripes", "64"), ("--gpus", "4"), ("--placement", "tp4")):
            self.assertEqual((started.count(flag), pair(started, flag)), (1, [flag, value]))
        # --gpus N would make the engine take cards 0 to N-1, whatever --gpu-ids says
        for where in ("args", "user_args"):
            named = {**NANO_SM86, where: [*NANO_SM86.get(where, []), "--gpu-ids", "4,5,6,7"]}
            started = nemochonk_kind.engine_args(modular_env.apply(named, asked("--tp", "4")), announce=False)
            self.assertEqual((pair(started, "--gpu-ids"), "--gpus" in started), (["--gpu-ids", "4,5,6,7"], False), where)
            named[where] = [*NANO_SM86.get(where, []), "--gpu-ids", "0,1,2"]
            self.assertIn("--gpu-ids 0,1,2 does not name four cards", refused(named, "--tp", "4")[0])

    def test_nano_on_four_cards_over_the_engine_s_own_tp(self):
        # the runner stops when its own --tp N names another count than --placement tp4
        for where in ("args", "user_args"):
            two = {**NANO_SM86, where: [*NANO_SM86.get(where, []), "--tp", "2"]}
            started = nemochonk_kind.engine_args(modular_env.apply(two, asked("--tp", "4")), announce=False)
            self.assertEqual(("--tp" in started, pair(started, "--placement"), pair(started, "--gpus")), (False, ["--placement", "tp4"], ["--gpus", "4"]))

    def test_nano_on_four_cards_has_no_layer_split_left(self):
        # each of these stops the engine's four-card mode, --stage-warm also when --stage-min alone was taken out
        tuning = (["--split-fast"], ["--split-pipe"], ["--split-early-cpu"], ["--split-segments"], ["--split-profile"], ["--split", "21"], ["--route-packet"], ["--cpu-q8"],
                  ["--cache-budget", "4"], ["--cache-warm", "4"], ["--stage-min", "128"], ["--stage-warm", "2"], ["--expert-profile", "/m/hot.txt"], ["--fixed-slots", "442"],
                  ["--last-slots", "456"], ["--draft-slots", "512"], ["--reclaim-prefill"], ["--peer-device", "1"])
        plain = modular_env.apply(NANO_SM86, asked("--tp", "4"))["args"]
        for where in ("args", "user_args"):
            for words in tuning:
                out = modular_env.apply({**NANO_SM86, where: [*NANO_SM86.get(where, []), *words]}, asked("--tp", "4"))
                self.assertEqual((out["args"], out.get("user_args") or []), (plain, []), (where, words))
                self.assertIn(" ".join(words), modular_env.lines(out)[1])                          # and the log says so
            # a file and a memory limit the person asked for do not go away in silence
            for words in (["--route-trace", "/m/routes.txt"], ["--vram-experts-gb", "8"]):
                errors = refused({**NANO_SM86, where: [*NANO_SM86.get(where, []), *words]}, "--tp", "4")
                self.assertTrue(errors and errors[0].startswith("--tp 4: Nano: " + words[0]), (where, words, errors))
        automatic = modular_env.apply({**NANO_SM86, "args": [*NANO_SM86["args"], "--vram-experts-gb", "-1"]}, asked("--tp", "4"))
        self.assertIn("tp4", automatic["args"])                                                     # -1 is no limit

    def test_nano_back_on_one_card(self):
        def parts(args): return sorted(user_args.groups(args))
        four = [word if word != "split" else "tp4" for word in NANO_SM86["args"]]                   # what the guide says to write
        self.assertEqual(parts(modular_env.apply({**NANO_SM86, "args": four}, asked("--tp", "1"))["args"]), parts(NANO_SM86["args"]))
        # a profile that starts on four cards has none of the split options: they come back, as configs/prepare.py writes them
        runs = modular_env.apply(NANO_SM86, asked("--tp", "4"))["args"]
        chosen = [word for word in runs if word not in ("--placement", "tp4")]                      # four cards and no placement: the engine takes tp4
        for cfg in ({**NANO_SM86, "args": runs}, {**NANO_SM86, "args": chosen}, {**NANO_SM86, "user_args": ["--placement", "tp4", "--gpus", "4"]}):
            started = nemochonk_kind.engine_args(modular_env.apply(cfg, asked("--tp", "1")), announce=False)
            missing = [group for group in user_args.groups(NANO_SM86["args"]) if group not in user_args.groups(started)]
            self.assertIn(missing, ([], [["--route-packet"]]))                                      # the engine's default
            self.assertEqual([word for word in ("--gpus", "tp4", "--graphs") if word in started], [])
        mine = {**NANO_SM86, "args": [*runs, "--gpu-ids", "4,5,6,7"], "user_args": ["--cache-budget", "8"]}
        started = nemochonk_kind.engine_args(modular_env.apply(mine, asked("--tp", "1")), announce=False)
        self.assertEqual((pair(started, "--gpu-ids"), pair(started, "--cache-budget"), started.count("--cache-budget")), (["--gpu-ids", "4"], ["--cache-budget", "8"], 1))
        # the engine's own --tp N, --placement tp2 | tp3 and --weights fast on two or three cards share every layer too
        one = parts(NANO_SM86["args"])
        plain = [word for word in NANO_SM86["args"] if word not in ("--placement", "split")]
        for words in ([*four, "--tp", "4"], [*plain, "--tp", "2"], [*plain, "--placement", "tp3"], [*plain, "--gpus", "2", "--weights", "fast"]):
            started = modular_env.apply({**NANO_SM86, "args": words}, asked("--tp", "1"))["args"]
            self.assertEqual(parts([word for word in started if word not in ("--weights", "fast")]), one, words)
        # without --tp the profile stays as it is, and a layer split on two cards is no tensor parallel
        self.assertEqual(modular_env.apply({**NANO_SM86, "args": runs}, asked("--no-tools"))["args"], runs)
        two = [*NANO_SM86["args"], "--gpus", "2"]
        self.assertEqual(modular_env.apply({**NANO_SM86, "args": two}, asked("--tp", "1"))["args"], two)

    def test_inkling(self):
        out = modular_env.apply(INKLING, asked("--offload", "ram", "--specdec", "dspark", "--cvec", "bank.gguf"))
        self.assertEqual((pair(out["args"], "--draft"), pair(out["args"], "--control-bank"), "--ssd-experts" in out["args"]),
                         (["--draft", "dspark"], ["--control-bank", at("bank.gguf")], False))
        off = modular_env.apply({**INKLING, "args": INKLING["args"][:-1]}, asked("--offload", "nvme", "--specdec", "off"))
        self.assertEqual((pair(off["args"], "--draft"), "--ssd-experts" in off["args"], off["drafting"]), (["--draft", "off"], True, "off"))
        self.assertIn("--no-prompt-cache", modular_env.apply(INKLING, asked("--no-prompt-cache"))["args"])
        for words in (("--tp", "2"), ("--cvec", "a.gguf", "--cvec", "b.gguf"),
                      ("--specdec", "mtp"), ("--expert-predictor", "net.gguf")):
            errors = refused(INKLING, *words)
            self.assertTrue(errors and "Inkling does not take it" in errors[0], (words, errors))

    def test_native_projection_ranges(self):
        for base, exe in ((GLIMMER, "tundra-glimmer-sm86"), (NANO, "tundra-nemochonk-sm86.exe"),
                          (INKLING, "tundra-inkling")):
            cfg = dict(base, exe=exe)
            args = modular_env.apply(cfg, asked("--cvec", "a.gguf:0.7", "--cvec-layers", "1:9"))["args"]
            self.assertEqual(args[-6:], ["--cvec", at("a.gguf"), "--cvec-scale", "0.7", "--cvec-layers", "1:9"])

    def test_additive_cvec_flags_forwarded_across_four_families(self):
        env = asked("--cvec", "add.gguf", "--cvec-scale", "2.5", "--cvec-start", "1024",
                    "--cvec-gate", "think", "--cvec-deadline", "16")
        q_args = modular_env.apply(QWEN4, env)["args"]
        self.assertEqual(pair(q_args, "--cvec-start"), ["--cvec-start", "1024"])
        self.assertEqual(pair(q_args, "--cvec-gate"), ["--cvec-gate", "think"])
        self.assertEqual(pair(q_args, "--cvec-deadline"), ["--cvec-deadline", "16"])
        for base, exe in ((GLIMMER, "tundra-glimmer-sm86"), (NANO, "tundra-nemochonk-sm86"), (INKLING, "tundra-inkling")):
            args = modular_env.apply(dict(base, exe=exe), env)["args"]
            self.assertEqual(pair(args, "--cvec"), ["--cvec", at("add.gguf")])
            self.assertEqual(pair(args, "--cvec-scale"), ["--cvec-scale", "2.5"])
            self.assertEqual(pair(args, "--cvec-start"), ["--cvec-start", "1024"])
            self.assertEqual(pair(args, "--cvec-gate"), ["--cvec-gate", "think"])
            self.assertEqual(pair(args, "--cvec-deadline"), ["--cvec-deadline", "16"])
        # Plain --cvec without explicit scale lets additive GGUF metadata default apply.
        plain_env = asked("--cvec", "add.gguf", "--cvec-start", "512")
        for base, exe in ((GLIMMER, "tundra-glimmer-sm86"), (NANO, "tundra-nemochonk-sm86"), (INKLING, "tundra-inkling")):
            args = modular_env.apply(dict(base, exe=exe), plain_env)["args"]
            self.assertEqual(pair(args, "--cvec"), ["--cvec", at("add.gguf")])
            self.assertNotIn("--cvec-scale", args)
            self.assertEqual(pair(args, "--cvec-start"), ["--cvec-start", "512"])

    @staticmethod
    def _write_additive_cvec(path: Path, scope: str = "layer") -> None:
        import struct
        kvs = [
            ("general.architecture", "tundra.controlvector.add"),
            ("tundra.cvec.mode", "add"),
            ("tundra.cvec.scope", scope),
        ]
        buf = bytearray(b"GGUF")
        buf += struct.pack("<IQQ", 3, 0, len(kvs) + 1)
        for k, v in kvs:
            kb, vb = k.encode(), v.encode()
            buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb
        sk = b"tundra.cvec.scale"
        buf += struct.pack("<Q", len(sk)) + sk + struct.pack("<If", 6, 2.5)
        path.write_bytes(bytes(buf))

    def test_additive_cvec_routing_scale_explicit_and_inkling_visit_layers(self):
        with tempfile.TemporaryDirectory() as folder:
            p_layer = Path(folder) / "add_layer.gguf"
            p_visit = Path(folder) / "add_visit.gguf"
            self._write_additive_cvec(p_layer, scope="layer")
            self._write_additive_cvec(p_visit, scope="visit")

            # Qwen4 single additive GGUF uses --cvec (NOT --control-vector-scaled / --control-bank)
            # and omits --cvec-scale when not explicitly supplied.
            q_omitted = modular_env.apply(QWEN4, asked("--cvec", str(p_layer)))["args"]
            self.assertEqual(pair(q_omitted, "--cvec"), ["--cvec", str(p_layer)])
            self.assertNotIn("--cvec-scale", q_omitted)
            self.assertNotIn("--control-vector-scaled", q_omitted)
            self.assertNotIn("--control-bank", q_omitted)

            # Explicit --cvec-scale 1.0 round-trips via CVEC_SCALE_FLAG and emits --cvec-scale 1.0.
            q_unity = modular_env.apply(QWEN4, asked("--cvec", str(p_layer), "--cvec-scale", "1.0"))["args"]
            self.assertEqual(pair(q_unity, "--cvec"), ["--cvec", str(p_layer)])
            self.assertEqual(pair(q_unity, "--cvec-scale"), ["--cvec-scale", "1.0"])

            # Explicit 0 emits --cvec-scale 0.0 (or 0).
            q_zero = modular_env.apply(QWEN4, asked("--cvec", str(p_layer), "--cvec-scale", "0"))["args"]
            self.assertEqual(pair(q_zero, "--cvec"), ["--cvec", str(p_layer)])
            self.assertEqual(float(pair(q_zero, "--cvec-scale")[1]), 0.0)

            # Muse/Nano omit --cvec-scale when not explicit, emit --cvec-scale 1.0 when explicit.
            for base in (GLIMMER, NANO):
                a_om = modular_env.apply(base, asked("--cvec", str(p_layer)))["args"]
                self.assertEqual(pair(a_om, "--cvec"), ["--cvec", str(p_layer)])
                self.assertNotIn("--cvec-scale", a_om)
                a_un = modular_env.apply(base, asked("--cvec", str(p_layer), "--cvec-scale", "1.0"))["args"]
                self.assertEqual(pair(a_un, "--cvec"), ["--cvec", str(p_layer)])
                self.assertEqual(pair(a_un, "--cvec-scale"), ["--cvec-scale", "1.0"])

            # Inkling visit scope accepts layers 1:47 and never builds --control-bank for additive GGUF.
            ink_visit = modular_env.apply(
                INKLING, asked("--cvec", str(p_visit), "--cvec-layers", "1:47")
            )["args"]
            self.assertEqual(pair(ink_visit, "--cvec"), ["--cvec", str(p_visit)])
            self.assertEqual(pair(ink_visit, "--cvec-layers"), ["--cvec-layers", "1:47"])
            self.assertNotIn("--control-bank", ink_visit)
            self.assertNotIn("--cvec-scale", ink_visit)

            # Inkling layer scope still enforces upper bound 23.
            errs = refused(INKLING, "--cvec", str(p_layer), "--cvec-layers", "1:47")
            self.assertTrue(errs and "23" in errs[0], errs)

    def test_dsv41(self):
        out = modular_env.apply(DSV41, asked("--tp", "2", "--offload", "nvme", "--specdec", "off", "--no-prompt-cache"))
        self.assertEqual((pair(out["args"], "--tp"), pair(out["args"], "--mmap-experts"), out["drafting"]), (["--tp", "2"], ["--mmap-experts", "on"], "off"))
        self.assertEqual(out[modular_env.MARK]["env"], {"STRATA_DS4_REUSE": "0"})
        on = modular_env.apply({**DSV41, "drafting": "off", "mtp": False, "args": [*DSV41["args"], "--dspark", "off"]}, asked("--offload", "ram", "--specdec", "dspark"))
        self.assertEqual((pair(on["args"], "--mmap-experts"), on["drafting"], "mtp" in on, "--dspark" in on["args"]), (["--mmap-experts", "off"], "auto", False, False))
        for words in (("--ep", "2"), ("--cvec", "a.gguf"), ("--specdec", "mtp"), ("--router-plugin", "topk")):
            errors = refused(DSV41, *words)
            self.assertTrue(errors and "DeepSeek V4.1 does not take it" in errors[0], (words, errors))


class Context(unittest.TestCase):
    """--max-context N (and --context N): the context in the engine's arguments, under the flag that family's engine reads."""

    HY4 = {"exe": "strata-hy4", "args": ["--native", "m.strata", "--engram", "e.strata", "--max-context", "32768"]}
    LING = {"exe": "strata-ling32", "arch": "ling32", "args": ["--model", "/m/ling.gguf", "--ctx", "8192"]}

    def test_each_family_takes_it_under_its_own_flag(self):
        for cfg, flag in ((HY41, "--context"), (QWEN4, "--max-context"), (GLIMMER, "--max-context"), (NANO, "--ctx"), (INKLING, "--max-context"),
                          (DSV41, "--max-context"), (self.HY4, "--max-context"), (self.LING, "--ctx")):
            for words in (("--max-context", "4096"), ("--context", "4096"), ("--context=4096",)):
                out = modular_env.apply(cfg, asked(*words))
                args = out["args"]
                self.assertEqual((pair(args, flag), args.count(flag)), ([flag, "4096"], 1), (cfg["exe"], words))
                self.assertEqual(modular_env.lines(out)[0].split(": ")[1], "--max-context 4096")
            self.assertEqual(mf.FAMILY_SUPPORT[modular_env.family_of(cfg)].context[0], flag)

    def test_the_profiles_own_spelling_stays_and_its_value_goes(self):
        for cfg, spelled in (({**GLIMMER, "args": [*GLIMMER["args"], "--ctx", "32768"]}, "--ctx"),
                             ({**GLIMMER, "args": [*GLIMMER["args"], "--capacity", "12288"]}, "--capacity"),
                             ({**QWEN4, "args": [*QWEN4["args"], "--max-ctx", "8192"]}, "--max-ctx"),
                             ({**INKLING, "args": [*INKLING["args"], "--ctx", "8192"]}, "--ctx"),
                             ({**HY41, "args": [word.replace("--context", "--max-context") for word in HY41["args"]]}, "--max-context")):
            args = modular_env.apply(cfg, asked("--max-context", "4096"))["args"]
            self.assertEqual((pair(args, spelled), args.count(spelled)), ([spelled, "4096"], 1), spelled)
            self.assertEqual(sum(args.count(name) for name in ("--context", "--max-context", "--ctx", "--capacity", "--max-ctx")), 1, args)
        own = {**HY41, "user_args": ["--context", "999", "--expert-vram", "9"]}          # the person's own value gives way too
        out = modular_env.apply(own, asked("--max-context", "4096"))
        self.assertEqual((pair(out["args"], "--context"), out["user_args"]), (["--context", "4096"], ["--expert-vram", "9"]))

    def test_the_variable_alone_and_zero(self):
        for name in ("TUNDRA_MAX_CONTEXT", "STRATA_MAX_CONTEXT"):
            self.assertEqual(pair(modular_env.apply(HY41, {name: "65536"})["args"], "--context"), ["--context", "65536"])
        self.assertIs(modular_env.apply(HY41, asked("--max-context", "0")), HY41)        # 0: the profile's own context stays
        self.assertEqual(asked("--max-context", "0"), {})
        both = modular_env.apply(DSV41, asked("--tp", "2", "--max-context", "131072"))["args"]
        self.assertEqual((pair(both, "--tp"), pair(both, "--max-context")), (["--tp", "2"], ["--max-context", "131072"]))
        mock_engine = modular_env.apply(QWEN4, asked("--max-context", "4096"), engine=False)
        self.assertEqual(mock_engine["args"], QWEN4["args"])                             # the mock engine keeps its arguments

    def test_a_wrong_value_stops_the_start(self):
        for env, part in (({"TUNDRA_MAX_CONTEXT": "32k"}, "TUNDRA_MAX_CONTEXT: a number of tokens, 0 or more, is expected, got '32k'"),
                          ({"STRATA_MAX_CONTEXT": "-1"}, "STRATA_MAX_CONTEXT: a number of tokens")):
            with self.assertRaises(mf.ModularFlagError) as caught:
                modular_env.apply(HY41, env)
            self.assertEqual(caught.exception.exit_code, 2)
            self.assertIn(part, caught.exception.errors[0])
        for words in (("--max-context", "-1"), ("--context", "many"), ("--max-context",), ("--max-context", str(2**31))):
            with self.assertRaises(mf.ModularFlagError):
                asked(*words)

    def test_the_engine_does_not_read_the_variable_twice(self):
        env = {"PATH": "/bin", **asked("--max-context", "4096")}
        self.assertEqual({"TUNDRA_MAX_CONTEXT", "STRATA_MAX_CONTEXT"} & set(env), {"TUNDRA_MAX_CONTEXT", "STRATA_MAX_CONTEXT"})
        self.assertEqual(modular_env.scrub(env), {"PATH": "/bin"})


class Disable(unittest.TestCase):
    """TUNDRA_DISABLE / STRATA_DISABLE = vision, prompt-cache, tools, thinking."""

    def test_vision_off_starts_no_picture_reader(self):
        for cfg, gone in ((HY41, ("--vision-shard",)), (QWEN4, ("--vision",)), (GLIMMER, ("--mmproj",)), (NANO, ("--mmproj",)),
                          (INKLING, ("--vision",)), (DSV41, ("--mmproj",))):
            for env in (asked("--no-vision"), {"TUNDRA_DISABLE": "vision"}, {"STRATA_DISABLE": "vision"}):
                out = modular_env.apply(cfg, env)
                self.assertIs(out["ui_vision_enabled"], False)
                self.assertNotIn("vision", out)
                for flag in gone:
                    self.assertNotIn(flag, out["args"], (cfg["exe"], flag))
                self.assertTrue(modular_env.disabled(out, "vision"))
                self.assertFalse(modular_env.disabled(out, "tools"))
        self.assertIn("--vision-shard", modular_env.apply(HY41, asked("--no-tools"))["args"])      # on until switched off

    def test_dsv41_vision_off_is_the_engines_own_word(self):
        cfg = modular_env.apply(DSV41, {"TUNDRA_DISABLE": "vision"})
        args = dsv41_kind.engine_args(cfg, None, announce=False)
        self.assertEqual(pair(args, "--vision"), ["--vision", "off"])
        self.assertNotIn("--mmproj", args)

    def test_prompt_cache_off_by_family(self):
        self.assertEqual(modular_env.apply(HY41, {"TUNDRA_DISABLE": "prompt-cache"})[modular_env.MARK]["env"], {"STRATA_HY4_FLASH_NO_REUSE": "1"})
        self.assertEqual(pair(modular_env.apply(QWEN4, {"STRATA_DISABLE": "prompt_cache"})["args"], "--prompt-cache"), ["--prompt-cache", "0"])
        legacy = {"exe": "strata-hy4", "arch": "hy4flash", "args": ["--native", "m.strata", "--session-reuse", "1"]}
        self.assertEqual(pair(modular_env.apply(legacy, {"TUNDRA_DISABLE": "prompt-cache"})["args"], "--session-reuse"), ["--session-reuse", "0"])
        env = modular_env.engine_env({"KEEP": "1"}, modular_env.apply(DSV41, {"TUNDRA_DISABLE": "prompt-cache"}))
        self.assertEqual(env, {"KEEP": "1", "STRATA_DS4_REUSE": "0"})
        self.assertEqual(modular_env.engine_env({"KEEP": "1"}, DSV41), {"KEEP": "1"})

    def test_tools_and_thinking(self):
        out = modular_env.apply(QWEN4, {"TUNDRA_DISABLE": "tools,thinking"})
        self.assertNotIn("mcp_servers", out)                                              # no MCP server is started: nothing injects tools
        self.assertEqual(out["reasoning_effort"], "none")                                 # a request that names no level runs without thinking
        self.assertTrue(modular_env.disabled(out, "tools") and modular_env.disabled(out, "thinking"))
        self.assertEqual(out["args"], QWEN4["args"])                                      # the engine's own line is the profile's
        self.assertEqual(modular_env.lines(out), ["[strata] modular flags (qwen4): --no-tools --no-thinking"])
        req = {"model": "m", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": [{"id": "1"}]}],
               "tools": [{"type": "function"}], "tool_choice": "auto", "parallel_tool_calls": True, "functions": [], "tundra_mcp": True}
        self.assertEqual(modular_env.without_tools(req), {"model": "m", "messages": req["messages"]})
        plain = {"model": "m", "messages": []}
        self.assertIs(modular_env.without_tools(plain), plain)
        self.assertFalse(modular_env.disabled(QWEN4, "tools"))

    def test_the_mock_engine_takes_only_the_switches(self):
        out = modular_env.apply(QWEN4, asked("--tp", "4", "--expert-predictor", "net.gguf", "--no-thinking"), engine=False)
        self.assertEqual((out["args"], out["reasoning_effort"], out[modular_env.MARK]["family"]), (QWEN4["args"], "none", None))

    def test_the_engines_environment_has_each_setting_once(self):
        env = {"PATH": "/bin", **asked("--tp", "2", "--cvec", "a.gguf", "--cvec-layers", "1:2", "--offload", "ram", "--specdec", "off",
                                       "--no-vision"), "STRATA_HY4_FLASH_EP": "4", "TUNDRA_HY41_TP_HEAD": "1"}
        self.assertEqual(modular_env.scrub(env), {"PATH": "/bin", "STRATA_HY4_FLASH_EP": "4", "TUNDRA_HY41_TP_HEAD": "1"})


class Hy41Kind(unittest.TestCase):
    """The packaged `tundra-hy4` starts the direct Hy4.1 GGUF engine too: its arguments say so before its name does."""

    def test_the_arguments_are_asked_before_the_name(self):
        direct = ["--native", "/m/Maya-S-00001-of-00002.gguf", "--hy41-direct", "--vision-shard", "/m/mmproj.gguf"]
        for exe in ("/opt/tundra/tundra-hy4", "strata-hy4", r"C:\\x\\tundra-hy4.exe", "component:strata-hy4"):
            self.assertFalse(hy4_kind.is_hy4({"exe": exe, "arch": "hy4-flash", "args": direct}), exe)
            self.assertFalse(hy4_kind.is_hy4({"exe": exe, "args": direct}), exe)
            self.assertFalse(hy4_kind.is_hy4({"exe": exe, "arch": "hy4flash", "args": direct}), exe)       # --hy41-direct is only the direct engine's
            self.assertFalse(hy4_kind.is_hy4({"exe": exe, "args": ["--native", "/m/Hy4.1.GGUF"]}), exe)
            self.assertFalse(hy4_kind.is_hy4({"exe": exe, "args": ["--model", "/m/hy41.gguf"]}), exe)
        self.assertFalse(hy4_kind.is_hy4_exe("/opt/tundra/tundra-hy4", direct))
        self.assertTrue(hy4_kind.is_direct_gguf(direct))
        self.assertTrue(hy4_kind.is_direct_gguf(["--hy41-direct"]))
        self.assertFalse(hy4_kind.is_direct_gguf(["--native", "m.strata"]))
        self.assertFalse(hy4_kind.is_direct_gguf(None))
        self.assertFalse(hy4_kind.is_direct_gguf(["--native"]))

    def test_direct_gguf_overrides_legacy_arch_without_direct_flag(self):
        for flag in ("--native", "--model"):
            cfg = {"exe": "strata-hy4", "arch": "hy4flash", "args": [flag, "foo.gguf"]}
            self.assertTrue(hy4_kind.is_direct_gguf(cfg["args"]), flag)
            self.assertFalse(hy4_kind.is_hy4(cfg), flag)

    def test_the_strata_program_is_still_itself(self):
        legacy = ["--native", "/m/hy4-flash-sq-64.strata", "--engram", "/m/e.strata", "--max-context", "131072"]
        for cfg in ({"arch": "hy4flash"}, {"exe": "component:strata-hy4"}, {"exe": r"C:\\x\\strata-hy4.exe"},
                    {"exe": "/opt/tundra/tundra-hy4", "args": legacy}, {"exe": "strata-hy4", "arch": "hy4flash", "args": ["--model", "m.strata"]}):
            self.assertTrue(hy4_kind.is_hy4(cfg), cfg)
        self.assertTrue(hy4_kind.is_hy4_exe("/opt/tundra/tundra-hy4"))
        self.assertTrue(hy4_kind.is_hy4_exe("/opt/tundra/tundra-hy4", legacy))
        self.assertFalse(hy4_kind.is_hy4({"exe": "/opt/tundra/tundra", "args": legacy}))
        self.assertFalse(hy4_kind.is_hy4(None))

    def test_cvec_takes_the_products_engine_names(self):
        from strata_control import hy41_cvec
        self.assertEqual([hy41_cvec.engine_name(name) for name in ("strata", "tundra", "tundra-hy4", "mock")], ["strata", "strata", "strata", "mock"])
        with tempfile.TemporaryDirectory() as folder:
            vec = Path(folder) / "vec.gguf"
            vec.write_bytes(b"x")
            for engine in hy41_cvec.ENGINES:
                parser = argparse.ArgumentParser()
                cfg = {"arch": "hy4-flash", "args": ["--native", "m.gguf", "--hy41-direct"]}
                hy41_cvec.apply(parser, argparse.Namespace(engine=engine, cvec=vec, cvec_scale=-0.5, cvec_layers="1:41"), cfg)
                self.assertEqual(cfg["args"][:6], ["--cvec", str(vec.resolve()), "--cvec-scale", "-0.5", "--cvec-layers", "1:41"], engine)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                hy41_cvec.apply(argparse.ArgumentParser(), argparse.Namespace(engine="mock", cvec=vec, cvec_scale=None, cvec_layers=None),
                                {"arch": "hy4-flash", "args": ["--hy41-direct"]})


SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")


def have_server() -> bool:
    import importlib.util
    return all(importlib.util.find_spec(name) is not None for name in SERVER_PACKAGES)


@unittest.skipUnless(have_server(), "the API server's packages are not installed")
class Server(unittest.TestCase):
    """The same settings through serve.server: the engine's arguments and environment, the request defaults, and exit code 2."""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {})
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in mf.ENV_NAMES:
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                os.environ.pop(prefix + name, None)

    def test_engine_args_and_child_env(self):
        from serve import server
        os.environ.update(asked("--parallel", "tp", "--tp", "4", "--cvec", "vec.gguf:1.0", "--specdec", "dfly", "--no-prompt-cache"))
        cfg = modular_env.apply(HY41)
        args = server.engine_args(cfg, None, announce=False)
        for words in (["--tp", "4"], ["--cvec", at("vec.gguf")], ["--cvec-scale", "1.0"], ["--draft", "dfly"]):
            self.assertEqual(pair(args, words[0]), words, args)
        env = server.child_env(cfg)
        self.assertEqual(env.get("STRATA_HY4_FLASH_NO_REUSE"), "1")
        for name in mf.ENV_NAMES:
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                self.assertNotIn(prefix + name, env)

    def test_the_direct_engine_under_the_hy4_name_keeps_its_pictures(self):
        from serve import server
        cfg = {"exe": "/opt/tundra/tundra-hy4", "args": list(HY41["args"])}
        server._autocorrect_shape_config(cfg)
        self.assertEqual(cfg["arch"], "hy4-flash")                                        # the generic start: Hy4FlashPictures reads its images
        self.assertEqual(cfg["exe"], "/opt/tundra/tundra-hy4")
        self.assertEqual(server.engine_args(cfg, None, announce=False)[:len(HY41["args"])], HY41["args"])
        wrong = {"exe": "/opt/tundra/tundra-hy4", "arch": "hy4flash", "args": list(HY41["args"])}
        server._autocorrect_shape_config(wrong)
        self.assertEqual(wrong["arch"], "hy4-flash")
        legacy = {"exe": "/opt/tundra/tundra-hy4", "args": ["--native", "/m/hy4-flash-sq-64.strata"]}
        server._autocorrect_shape_config(legacy)
        self.assertEqual(legacy["arch"], hy4_kind.ARCH)

    def test_glimmer_sends_its_cache_key_with_every_request(self):
        from serve import server
        self.addCleanup(setattr, server.StrataEngine, "prefix_cache_off", False)
        self.assertNotIn("cache_prompt", server.StrataEngine.sampling_keys({"temperature": 0.7}, muse=True))
        server.StrataEngine.prefix_cache_off = True
        self.assertTrue(server.StrataEngine.sampling_keys({"temperature": 0.7}, muse=True).endswith(" cache_prompt=0"))
        self.assertNotIn("cache_prompt", server.StrataEngine.sampling_keys({"temperature": 0.7}))            # only the engine that has the key

    def test_requests_lose_their_tools_and_think_only_when_asked(self):
        from serve import server
        svc = server.Service.__new__(server.Service)
        svc.shared, svc.config_effort = {"reasoning_effort": "high"}, "medium"
        svc.tools_off = svc.thinking_off = False
        req = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "auto"}
        with mock.patch.object(server.Service, "default_output_cap", lambda self: None):
            kept = svc.with_shared(dict(req), "openai")
            self.assertEqual((kept["tools"], kept["reasoning_effort"]), (req["tools"], "high"))
            svc.tools_off = svc.thinking_off = True
            self.assertEqual(svc.effort_default(), "none")                                # whatever the Chat settings saved
            off = svc.with_shared(dict(req), "openai")
            self.assertEqual(off, {"model": "m", "messages": req["messages"], "reasoning_effort": "none"})
            self.assertEqual(svc.with_shared({**req, "reasoning_effort": "high"}, "openai")["reasoning_effort"], "high")   # a request's own word wins
            other = svc.with_shared({"model": "m", "messages": req["messages"], "tools": [{"name": "f"}]}, "anthropic")
            self.assertEqual(other, {"model": "m", "messages": req["messages"], "thinking": {"type": "disabled"}})

    def test_main_stops_with_exit_code_2(self):
        from serve import server, test_q36_config
        with tempfile.TemporaryDirectory() as folder:
            lora_file = Path(folder) / "fix.lora.gguf"
            lora_file.write_bytes(b"GGUF")
            path = Path(folder) / "qwen4.json"
            path.write_text(json.dumps({"exe": str(Path(folder) / "tundra"), "arch": "qwen4exp_q4_lite",
                                        "args": ["--native", str(Path(folder) / "q.gguf"), "--serve"],
                                        "cwd": folder, "model_name": "qwen4"}), encoding="utf-8")
            q36_path = Path(folder) / "q36.json"
            q36_path.write_text(json.dumps(test_q36_config.cfg()), encoding="utf-8")
            for env, part in (({"TUNDRA_TP": "2"}, "--tp 2: Qwen4 does not take it"),
                              ({"STRATA_EXPERT_PREDICTOR": "/n/net.gguf"}, "--expert-predictor: Qwen4 does not take it"),
                              ({"TUNDRA_OFFLOAD": "disk"}, "TUNDRA_OFFLOAD: vram, ram or nvme is expected")):
                err = io.StringIO()
                with mock.patch.dict(os.environ, env), contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        server.main(["--engine", "strata", "--config", str(path), "--port", "0"])
                self.assertEqual(caught.exception.code, 2, env)
                self.assertIn(part, err.getvalue(), env)

            # P1-B: Qwen3.6 (arch qwen35moe) must stop with exit code 2 before starting any worker on --lora or TUNDRA_LORA.
            self.assertTrue(refused(test_q36_config.cfg(), "--lora", str(lora_file)))
            self.assertTrue(refused({"exe": "tundra", "args": ["--native", "/m/unknown.gguf"]}, "--lora", str(lora_file)))
            self.assertTrue(refused({"exe": "tundra", "arch": "", "args": ["--pack", "/m/pack", "--native", "/m/q.gguf"]},
                                    "--lora", str(lora_file)))
            for argv_extra, env in ((["--lora", str(lora_file)], {}),
                                    ([], {"TUNDRA_LORA": str(lora_file)}),
                                    ([], {"STRATA_LORA": str(lora_file)})):
                err = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        server.main(["--engine", "strata", "--config", str(q36_path), "--port", "0", *argv_extra])
                self.assertEqual(caught.exception.code, 2, (argv_extra, env))
                self.assertIn("--lora", err.getvalue())

            # P1-B: server.py without modular_flags must ap.error (exit code 2) on --lora instead of ignoring it.
            err = io.StringIO()
            with mock.patch("serve.modular_env.flags", return_value=None), contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    server.main(["--engine", "strata", "--config", str(path), "--port", "0", "--lora", str(lora_file)])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("--lora is not supported in this server build", err.getvalue())

    def test_sampling_keys_forwards_cvec_overrides_for_all_four_families(self):
        from serve import server
        req = {
            "temperature": 0.7,
            "cvec": False,
            "cvec_scale": 1.25,
            "cvec_start": 32,
            "cvec_gate": "always",
            "cvec_deadline": 16,
        }
        expected_tokens = ["cvec=0", "cvec_scale=1.25", "cvec_start=32", "cvec_gate=always", "cvec_deadline=16"]
        for kw in ({}, {"muse": True}, {"nemochonk": True}, {"inkling": True}):
            out = server.StrataEngine.sampling_keys(req, **kw).split()
            for tok in expected_tokens:
                self.assertIn(tok, out, (kw, out))
        # Hy4 receives none of the cvec keys; split accepts cvec=0 toggle but must NOT receive additive keys.
        hy4_out = server.StrataEngine.sampling_keys(req, hy4=True).split()
        for tok in expected_tokens:
            self.assertNotIn(tok, hy4_out, ("hy4", hy4_out))
        split_out = server.StrataEngine.sampling_keys(req, split=True).split()
        for tok in expected_tokens[1:]:
            self.assertNotIn(tok, split_out, ("split", split_out))


if __name__ == "__main__":
    unittest.main()
