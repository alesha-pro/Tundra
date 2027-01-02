"""The unified modular flags of `serve` (terminal/modular_flags.py): the grammar, the checks, the environment
handed to the engine, and the same result for every model family. No GPU, no model, no network.

The engine reads the same grammar (engine/tests/modular/core_cli_test.cpp checks that side): a case added here
belongs there too.
"""
import contextlib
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

import modular_flags as mf

TERMINAL = Path(__file__).resolve().parents[1]
SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")
HAVE_SERVER = all(importlib.util.find_spec(name) is not None for name in SERVER_PACKAGES)
#: The caller's folder in these tests: absolute on every system, and never looked at on disk.
WORK = Path(os.path.abspath(os.sep)) / "work"


def at(name: str) -> str:
    return str(WORK / name)


def parse(words, env=None, **kw):
    kw.setdefault("check_files", False)
    kw.setdefault("cwd", WORK)
    return mf.parse(words, {} if env is None else env, **kw)


def errors_of(words, env=None, **kw):
    try:
        parse(words, env, **kw)
    except mf.ModularFlagError as exc:
        return exc.errors
    return []


class GrammarTests(unittest.TestCase):
    def assertRefused(self, words, part, env=None, **kw):
        errors = errors_of(words, env, **kw)
        self.assertTrue(any(part in line for line in errors), f"{words} {env}: {errors!r} lacks {part!r}")

    def test_nothing_asked_is_the_defaults_with_every_capability_on(self):
        config, rest = parse([])
        self.assertEqual(rest, [])
        self.assertEqual(config, mf.ModularConfig())
        self.assertEqual((config.parallel, config.tp, config.ep, config.offload, config.specdec),
                         ("single", 1, 1, "vram", "auto"))
        self.assertTrue(config.vision and config.prompt_cache and config.tools and config.thinking)
        self.assertEqual(config.to_env(), {})
        self.assertEqual(config.to_argv(), [])

    def test_every_flag_in_both_spellings(self):
        spaced = ["--parallel", "hybrid", "--tp", "2", "--ep", "4", "--offload", "nvme", "--expert-predictor",
                  "net.gguf", "--cvec", "a.gguf:0.75", "--cvec", "b.gguf", "--specdec", "dfly",
                  "--router-plugin", "topk:8", "--looped-adapter", "loop.gguf"]
        equals = ["--looped-adapter=loop.gguf", "--router-plugin=topk:8", "--specdec=DFLY", "--cvec=a.gguf:0.75",
                  "--cvec=b.gguf", "--expert-predictor=net.gguf", "--offload=NVME", "--ep=4", "--tp=2",
                  "--parallel=HYBRID"]
        config, rest = parse(spaced)
        self.assertEqual(rest, [])
        self.assertEqual((config.parallel, config.parallel_explicit, config.tp, config.ep), ("hybrid", True, 2, 4))
        self.assertEqual((config.offload, config.specdec, config.router_plugin), ("nvme", "dfly", "topk:8"))
        self.assertEqual(config.expert_predictor, at("net.gguf"))
        self.assertEqual(config.looped_adapter, at("loop.gguf"))
        self.assertEqual(config.cvec, [mf.ControlVec(at("a.gguf"), 0.75), mf.ControlVec(at("b.gguf"), 1.0)])
        self.assertEqual(parse(equals)[0], config)
        # the last word wins for a setting that holds one value
        last = parse(["--tp", "2", "--tp", "4", "--offload", "ram", "--offload", "vram"])[0]
        self.assertEqual((last.tp, last.offload), (4, "vram"))

    def test_the_mode_follows_the_degrees(self):
        self.assertEqual(mf.derive_parallel(1, 1), "single")
        for words, mode in ((["--tp", "4"], "tp"), (["--ep", "2"], "ep"), (["--tp", "2", "--ep", "2"], "hybrid"),
                            (["--tp", "1", "--ep", "1"], "single")):
            config = parse(words)[0]
            self.assertEqual((config.parallel, config.parallel_explicit), (mode, False), words)
            self.assertNotIn("TUNDRA_PARALLEL", config.to_env())     # the engine derives it the same way
        self.assertEqual(parse(["--parallel", "tp", "--tp", "2"])[0].parallel, "tp")
        self.assertEqual(parse(["--parallel", "ep", "--ep", "4"])[0].to_env()["TUNDRA_PARALLEL"], "ep")

    def test_one_rank_is_a_valid_degree_of_a_named_mode(self):
        # one rank is one GPU: `--parallel tp --tp 1` and `--parallel ep --ep 1` start, as the engine's parser has it
        for words, mode in ((["--parallel", "tp", "--tp", "1"], "tp"), (["--parallel", "ep", "--ep", "1"], "ep"),
                            (["--parallel", "tp"], "tp"), (["--parallel", "ep"], "ep")):
            config = parse(words)[0]
            self.assertEqual((config.parallel, config.parallel_explicit, config.tp, config.ep), (mode, True, 1, 1), words)
            self.assertEqual(config.ranks(), 1)
            self.assertEqual(config.to_env(legacy=False)["TUNDRA_PARALLEL"], mode)
            self.assertEqual(parse(config.to_argv())[0], config)
            self.assertEqual(parse([], config.to_env())[0], config)
        self.assertEqual(parse([], {"TUNDRA_PARALLEL": "tp", "TUNDRA_TP": "1"})[0].parallel, "tp")
        # a degree that was named is kept, so `--tp 1` can replace a profile's own `--tp 4`
        named = parse(["--tp", "1"])[0]
        self.assertTrue(named.tp_named and named.split_named())
        self.assertEqual(named.to_env(legacy=False), {"TUNDRA_TP": "1"})
        self.assertEqual(named.to_argv(), ["--tp", "1"])
        self.assertFalse(parse([])[0].split_named())
        self.assertEqual((parse(["--tp", "4"])[0].ranks(), parse(["--tp", "2", "--ep", "2"])[0].ranks()), (4, 4))

    def test_a_mode_that_contradicts_the_degrees_is_refused(self):
        self.assertRefused(["--parallel", "hybrid", "--tp", "2"], "--parallel hybrid needs both")
        self.assertRefused(["--parallel", "hybrid"], "--parallel hybrid needs both")
        self.assertRefused(["--parallel", "tp", "--ep", "2"], "use --parallel hybrid")
        self.assertRefused(["--parallel", "ep", "--tp", "4"], "use --parallel hybrid")
        self.assertRefused(["--parallel", "tp", "--tp", "2", "--ep", "2"], "use --parallel hybrid")
        self.assertRefused(["--parallel", "ep", "--tp", "4", "--ep", "2"], "use --parallel hybrid")
        self.assertRefused(["--parallel", "mesh"], "--parallel: tp, ep or hybrid is expected, got 'mesh'")
        self.assertRefused(["--parallel"], "--parallel: a value is expected")
        self.assertRefused(["--parallel", "--plan"], "--parallel: a value is expected")

    def test_a_number_after_parallel_is_still_the_request_count(self):
        config, rest = parse(["--config", "run.json", "--parallel", "8", "--tp", "2", "--port", "8080",
                              "--parallel=16", "--plan"])
        self.assertEqual(rest, ["--config", "run.json", "--parallel", "8", "--port", "8080", "--parallel=16", "--plan"])
        self.assertEqual((config.tp, config.parallel, config.parallel_explicit), (2, "tp", False))
        config, rest = parse(["--parallel", "4", "--parallel", "ep", "--ep", "2"])     # both meanings on one line
        self.assertEqual(rest, ["--parallel", "4"])
        self.assertEqual((config.parallel, config.parallel_explicit), ("ep", True))

    def test_what_is_not_a_modular_flag_is_left_in_order(self):
        words = ["--profile", "x", "--host", "0.0.0.0", "--offline", "--batch-groups", "auto", "--output", "jsonl"]
        self.assertEqual(parse(words)[1], words)
        config, rest = parse(["--tp", "2", "--", "--tp", "9", "--no-vision"])            # after "--" nothing is ours
        self.assertEqual(rest, ["--", "--tp", "9", "--no-vision"])
        self.assertEqual((config.tp, config.vision), (2, True))

    def test_degrees_are_one_two_or_four(self):
        for bad in ("0", "5", "8", "-2", "two", "2.0"):
            self.assertRefused(["--tp", bad], f"--tp: 1, 2, 3 or 4 is expected, got '{bad}'")
            self.assertRefused([f"--ep={bad}"], f"--ep: 1, 2 or 4 is expected, got '{bad}'")
        self.assertRefused(["--ep=3"], "--ep: 1, 2 or 4 is expected, got '3'")
        for good in ("1", "2", "3", "4", "+4"):
            self.assertEqual(parse(["--tp", good])[0].tp, int(good))
        for good in ("1", "2", "4", "+4"):
            self.assertEqual(parse(["--ep", good])[0].ep, int(good))

    def test_control_vectors(self):
        for text, path, scale in (("vec.gguf", "vec.gguf", 1.0), ("/m/a.b/vec.gguf:2", "/m/a.b/vec.gguf", 2.0),
                                  ("vec.gguf:0", "vec.gguf", 0.0), ("vec.gguf:.5", "vec.gguf", 0.5),
                                  ("vec.gguf:2e-1", "vec.gguf", 0.2), ("vec.gguf:-0", "vec.gguf", 0.0),
                                  ("C:\\vec\\steer.gguf", "C:\\vec\\steer.gguf", 1.0),
                                  ("C:\\vec\\steer.gguf:0.5", "C:\\vec\\steer.gguf", 0.5),
                                  ("C:steer.gguf", "C:steer.gguf", 1.0), ("dir:2/steer.gguf", "dir:2/steer.gguf", 1.0),
                                  ("a:0.5", "a", 0.5),
                                  # a negative scale steers away from the direction: any finite number is a scale
                                  ("vec.gguf:-0.5", "vec.gguf", -0.5), ("a:-1", "a", -1.0),
                                  ("/m/vec.gguf:-2e-1", "/m/vec.gguf", -0.2), ("C:\\vec\\steer.gguf:-3", "C:\\vec\\steer.gguf", -3.0)):
            vec = mf.parse_cvec(text)
            self.assertEqual((vec.path, vec.scale), (path, scale), text)
        for text, part in (("vec.gguf:-inf", "must be a number"), ("vec.gguf:-nan", "must be a number"),
                           ("vec.gguf:-1e99", "finite"),
                           ("vec.gguf:", "must be a number"), ("vec.gguf:big", "must be a number"),
                           ("vec.gguf:nan", "must be a number"), ("vec.gguf:inf", "must be a number"),
                           ("vec.gguf:0x10", "must be a number"), ("vec.gguf:1e99", "finite"),
                           (":0.5", "a file is expected"), ("", "a file is expected"), ("a;b.gguf", "';'")):
            with self.assertRaises(ValueError, msg=text) as caught:
                mf.parse_cvec(text)
            self.assertIn(part, str(caught.exception), text)
        negative = parse(["--cvec", "a.gguf:-1", "--cvec", "b.gguf:-0.25"])[0]
        self.assertEqual([vec.scale for vec in negative.cvec], [-1.0, -0.25])
        self.assertEqual(negative.to_env(legacy=False)["TUNDRA_CVEC"], f"{at('a.gguf')}:-1.0;{at('b.gguf')}:-0.25")
        self.assertEqual(parse([], negative.to_env())[0], negative)
        self.assertEqual(parse([], {"STRATA_CVEC": "a.gguf:-2"})[0].cvec[0].scale, -2.0)
        self.assertRefused(["--cvec", "a.gguf:nan"], "--cvec: the scale after ':' must be a number, got 'nan'")
        self.assertRefused(["--cvec"], "--cvec: a value is expected")
        self.assertRefused(["--cvec", "--plan"], "--cvec: a value is expected")
        self.assertEqual(mf.ControlVec("a.gguf", 0.8).spec(), "a.gguf:0.8")
        self.assertEqual(mf.ControlVec("a.gguf", -0.8).spec(), "a.gguf:-0.8")

    def test_lora_adapters(self):
        for text, path, scale, explicit in (
            ("fix.lora.gguf", "fix.lora.gguf", 1.0, False),
            ("fix.lora.gguf:1.0", "fix.lora.gguf", 1.0, True),
            ("fix.lora.gguf:0", "fix.lora.gguf", 0.0, True),
            ("fix.lora.gguf:-0", "fix.lora.gguf", 0.0, True),
            ("fix.lora.gguf:-0.5", "fix.lora.gguf", -0.5, True),
            ("C:\\lora\\fix.lora.gguf", "C:\\lora\\fix.lora.gguf", 1.0, False),
            ("C:\\lora\\fix.lora.gguf:0.25", "C:\\lora\\fix.lora.gguf", 0.25, True),
            ("C:fix.lora.gguf", "C:fix.lora.gguf", 1.0, False),
        ):
            item = mf.parse_lora(text)
            self.assertEqual((item.path, item.scale, item.scale_explicit), (path, scale, explicit), text)
        for bad in ("", ":0.5", "a.gguf:", "a.gguf:nan", "a.gguf:inf", "a.gguf:1e99", "a;b.gguf"):
            with self.assertRaises(ValueError, msg=bad):
                mf.parse_lora(bad)
        cfg = parse(["--lora", "a.gguf", "--lora=b.gguf:0.5", "--lora", "c.gguf:0", "--lora", "d.gguf:1.0"])[0]
        self.assertEqual([(x.path, x.scale, x.scale_explicit) for x in cfg.lora],
                         [(at("a.gguf"), 1.0, False), (at("b.gguf"), 0.5, True),
                          (at("c.gguf"), 0.0, True), (at("d.gguf"), 1.0, True)])
        self.assertEqual(cfg.to_argv(),
                         ["--lora", at("a.gguf"), "--lora", f"{at('b.gguf')}:0.5",
                          "--lora", f"{at('c.gguf')}:0.0", "--lora", f"{at('d.gguf')}:1.0"])
        env = cfg.to_env(legacy=False)
        self.assertEqual(env["TUNDRA_LORA_SCALE_FLAG"], "0;1;1;1")
        rt = parse([], env)[0]
        self.assertEqual(rt.to_argv(), cfg.to_argv())
        self.assertEqual(parse(["--lora", "cli.gguf"], env)[0].to_argv(), ["--lora", at("cli.gguf")])
        self.assertRefused(["--lora", "bad.safetensors"], "--lora: a .gguf file is expected")
        self.assertRefused(["--lora"], "--lora: a value is expected")
        self.assertRefused(["--lora", "a.gguf:nan"], "--lora: the scale after ':' must be a number")

    def test_the_scale_and_the_layers_of_a_control_vector(self):
        config = parse(["--cvec", "a.gguf", "--cvec-scale", "-0.5", "--cvec-layers", "4:20", "--cvec", "b.gguf:2",
                        "--cvec", "c.gguf", "--cvec-layers=8:-1"])[0]
        self.assertEqual([(vec.scale, vec.layer_begin, vec.layer_end) for vec in config.cvec],
                         [(-0.5, 4, 20), (2.0, 0, -1), (1.0, 8, -1)])
        self.assertEqual([vec.layers() for vec in config.cvec], ["4:20", "", "8:-1"])
        env = config.to_env(legacy=False)
        self.assertEqual(env["TUNDRA_CVEC"], f"{at('a.gguf')}:-0.5;{at('b.gguf')}:2.0;{at('c.gguf')}:1.0")
        self.assertEqual(env["TUNDRA_CVEC_LAYERS"], "4:20;;8:-1")          # one entry for each vector, an empty one is every layer
        self.assertEqual(parse([], env)[0], config)                          # the ranges survive the environment
        self.assertEqual(parse([], config.to_env())[0], config)
        self.assertEqual(parse(config.to_argv())[0], config)
        self.assertEqual(config.to_env()["STRATA_CVEC_LAYERS"], "4:20;;8:-1")
        self.assertNotIn("TUNDRA_CVEC_LAYERS", parse(["--cvec", "a.gguf"])[0].to_env())
        # the two-word form of the engines: --cvec-layers FIRST LAST
        self.assertEqual(parse(["--cvec", "a.gguf", "--cvec-layers", "3", "12", "--plan"]),
                         (parse(["--cvec", "a.gguf", "--cvec-layers", "3:12"])[0], ["--plan"]))
        self.assertEqual(parse(["--cvec", "a.gguf:0.5", "--cvec-scale", "2"])[0].cvec[0].scale, 2.0)      # the later word wins
        self.assertEqual(mf.parse_layers(" 0:41 "), (0, 41))
        self.assertEqual(mf.parse_scale("-1.5"), -1.5)
        # the command line replaces the vectors of the environment together with their layers
        replaced = parse(["--cvec", "cli.gguf"], {"TUNDRA_CVEC": "env.gguf", "TUNDRA_CVEC_LAYERS": "1:2"})[0]
        self.assertEqual([(vec.path, vec.layers()) for vec in replaced.cvec], [(at("cli.gguf"), "")])
        for words, part in ((["--cvec-scale", "2"], "--cvec-scale: it follows the --cvec it belongs to"),
                            (["--cvec-layers", "1:2"], "--cvec-layers: it follows the --cvec it belongs to"),
                            (["--cvec", "a.gguf", "--cvec-scale", "nan"], "--cvec-scale: a finite number is expected"),
                            (["--cvec", "a.gguf", "--cvec-scale", "inf"], "--cvec-scale: a finite number is expected"),
                            (["--cvec", "a.gguf", "--cvec-scale", "1e99"], "--cvec-scale: a finite number is expected"),
                            (["--cvec", "a.gguf", "--cvec-layers", "9:3"], "--cvec-layers: FIRST:LAST"),
                            (["--cvec", "a.gguf", "--cvec-layers", "-1:3"], "--cvec-layers: FIRST:LAST"),
                            (["--cvec", "a.gguf", "--cvec-layers", "3"], "--cvec-layers: FIRST:LAST"),
                            (["--cvec", "a.gguf", "--cvec-layers", "a:b"], "--cvec-layers: FIRST:LAST")):
            self.assertRefused(words, part)
        for env, part in (({"TUNDRA_CVEC_LAYERS": "1:2"}, "TUNDRA_CVEC_LAYERS: it names layers of TUNDRA_CVEC, which is not set"),
                          ({"TUNDRA_CVEC": "a.gguf", "TUNDRA_CVEC_LAYERS": "1:2;3:4"},
                           "TUNDRA_CVEC_LAYERS: more layer ranges than control vectors"),
                          ({"TUNDRA_CVEC": "a.gguf", "STRATA_CVEC_LAYERS": "5:1"}, "STRATA_CVEC_LAYERS: FIRST:LAST")):
            self.assertRefused([], part, env=env)

    def test_illegal_values_are_named(self):
        self.assertRefused(["--offload", "disk"], "--offload: vram, ram or nvme is expected, got 'disk'")
        self.assertRefused(["--specdec", "dflash"], "--specdec: auto, dflash2, dfly, dspark, mtp or off is expected")
        self.assertRefused(["--expert-predictor", "net.bin"], "--expert-predictor: a .gguf file is expected")
        self.assertEqual(parse(["--looped-adapter", "loop.safetensors"])[0].looped_adapter, at("loop.safetensors"))
        self.assertEqual(parse(["--expert-predictor", "NET.GGUF"])[0].expert_predictor, at("NET.GGUF"))
        for flag in ("--tp", "--ep", "--offload", "--specdec", "--expert-predictor", "--cvec", "--cvec-scale", "--cvec-layers",
                     "--router-plugin", "--looped-adapter"):
            for words in ([flag], [flag + "="], [flag, "--plan"]):
                self.assertRefused(words, f"{flag}: a value is expected")
        for bad in (":arg", "name:", "bad name", "-lead", "a/b"):
            self.assertRefused(["--router-plugin", bad], "--router-plugin: name or name:arg is expected")
        for good in ("topk", "topk:8", "my_router.v2:a:b", "r-1"):
            self.assertEqual(parse(["--router-plugin", good])[0].router_plugin, good)

    def test_every_problem_is_reported_at_once(self):
        errors = errors_of(["--tp", "5", "--offload", "disk", "--cvec", "a.gguf:nan", "--parallel", "x"])
        self.assertEqual(len(errors), 4, errors)
        with self.assertRaises(mf.ModularFlagError) as caught:
            parse(["--tp", "5"])
        self.assertEqual(caught.exception.exit_code, 2)
        self.assertIsInstance(caught.exception, ValueError)

    def test_a_named_file_must_be_there_and_paths_become_absolute(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ("net.gguf", "loop.gguf", "steer.gguf", "steer.bin"):
                (root / name).write_bytes(b"x")
            (root / "folder.gguf").mkdir()
            config, _ = mf.parse(["--expert-predictor", "net.gguf", "--looped-adapter", str(root / "loop.gguf"),
                                  "--cvec", "steer.gguf:0.5", "--cvec", "steer.bin"], {}, cwd=root)
            # the engine runs in its own folder: what it gets is absolute
            self.assertEqual(config.expert_predictor, str(root / "net.gguf"))
            self.assertEqual(config.looped_adapter, str(root / "loop.gguf"))
            self.assertEqual(config.cvec, [mf.ControlVec(str(root / "steer.gguf"), 0.5),
                                           mf.ControlVec(str(root / "steer.bin"), 1.0)])
            self.assertEqual(config.to_env()["TUNDRA_CVEC"], f"{root / 'steer.gguf'}:0.5;{root / 'steer.bin'}:1.0")
            for words, part in ((["--expert-predictor", "gone.gguf"], "--expert-predictor: file not found"),
                                (["--looped-adapter", "gone.gguf"], "--looped-adapter: file not found"),
                                (["--cvec", "gone.gguf:0.5"], "--cvec: file not found"),
                                (["--expert-predictor", "folder.gguf"], "--expert-predictor: file not found")):
                self.assertRefused(words, part, check_files=True, cwd=root)
            self.assertRefused([], "TUNDRA_EXPERT_PREDICTOR: file not found",
                               env={"TUNDRA_EXPERT_PREDICTOR": "gone.gguf"}, check_files=True, cwd=root)
            self.assertEqual(mf.parse(["--cvec", "gone.gguf"], {}, check_files=False, cwd=root)[0].cvec[0].path,
                             str(root / "gone.gguf"))

    def test_the_environment_fills_what_the_command_line_does_not_name(self):
        env = {"TUNDRA_PARALLEL": "hybrid", "TUNDRA_TP": "2", "TUNDRA_EP": "4", "TUNDRA_OFFLOAD": "ram",
               "TUNDRA_EXPERT_PREDICTOR": at("net.gguf"),
               "TUNDRA_CVEC": f"{at('a.gguf')}:0.5; b.gguf ;C:\\v\\c.gguf:2",
               "TUNDRA_SPECDEC": "mtp", "TUNDRA_ROUTER_PLUGIN": "topk:8", "TUNDRA_LOOPED_ADAPTER": at("loop.gguf")}
        config, rest = parse(["--plan"], env)
        self.assertEqual(rest, ["--plan"])
        self.assertEqual((config.parallel, config.parallel_explicit, config.tp, config.ep, config.offload),
                         ("hybrid", True, 2, 4, "ram"))
        self.assertEqual((config.expert_predictor, config.specdec, config.router_plugin, config.looped_adapter),
                         (at("net.gguf"), "mtp", "topk:8", at("loop.gguf")))
        self.assertEqual([vec.scale for vec in config.cvec], [0.5, 1.0, 2.0])
        self.assertEqual([vec.path for vec in config.cvec[:2]], [at("a.gguf"), at("b.gguf")])

    def test_a_flag_wins_over_tundra_which_wins_over_strata(self):
        self.assertEqual(parse([], {"STRATA_TP": "4"})[0].tp, 4)
        self.assertEqual(parse([], {"STRATA_EP": "2"})[0].parallel, "ep")
        self.assertEqual(parse([], {"STRATA_TP": "4", "TUNDRA_TP": "2"})[0].tp, 2)
        self.assertEqual(parse(["--tp", "1"], {"STRATA_TP": "4", "TUNDRA_TP": "2"})[0].tp, 1)
        self.assertEqual(parse([], {"STRATA_OFFLOAD": "nvme"})[0].offload, "nvme")
        self.assertEqual(parse(["--offload", "ram"], {"TUNDRA_OFFLOAD": "nvme"})[0].offload, "ram")
        self.assertEqual(parse(["--specdec", "off"], {"TUNDRA_SPECDEC": "mtp"})[0].specdec, "off")
        self.assertEqual([vec.path for vec in parse(["--cvec", "cli.gguf"], {"TUNDRA_CVEC": "env.gguf"})[0].cvec],
                         [at("cli.gguf")])
        self.assertEqual(parse(["--parallel", "tp", "--tp", "2"], {"TUNDRA_PARALLEL": "ep"})[0].parallel, "tp")
        self.assertEqual(parse([], {"TUNDRA_TP": "", "STRATA_TP": "2"})[0].tp, 2)      # empty is not set

    def test_a_wrong_variable_is_named(self):
        for env, part in (({"TUNDRA_TP": "5"}, "TUNDRA_TP: 1, 2, 3 or 4 is expected"),
                          ({"STRATA_EP": "8"}, "STRATA_EP: 1, 2 or 4 is expected"),
                          ({"TUNDRA_PARALLEL": "4"}, "TUNDRA_PARALLEL: tp, ep or hybrid is expected"),
                          ({"TUNDRA_OFFLOAD": "disk"}, "TUNDRA_OFFLOAD"),
                          ({"TUNDRA_SPECDEC": "fast"}, "TUNDRA_SPECDEC"),
                          ({"TUNDRA_CVEC": "a.gguf:inf"}, "TUNDRA_CVEC: the scale after ':' must be a number"),
                          ({"TUNDRA_DISABLE": "vision,audio"},
                           "TUNDRA_DISABLE: vision, prompt-cache, tools or thinking is expected, got 'audio'")):
            self.assertRefused([], part, env=env)

    def test_the_context_in_tokens(self):
        config, rest = parse(["--config", "run.json", "--max-context", "4096", "--port", "8080"])
        self.assertEqual((config.max_context, rest), (4096, ["--config", "run.json", "--port", "8080"]))
        self.assertEqual((config.to_argv(), config.to_env(legacy=False)), (["--max-context", "4096"], {"TUNDRA_MAX_CONTEXT": "4096"}))
        for words in (["--context", "4096"], ["--context=4096"], ["--max-context=4096"], ["--max-context", "+4096"],
                      ["--context", "8192", "--max-context", "4096"], ["--max-context", "8192", "--context", "4096"]):   # one flag, two spellings: the last wins
            self.assertEqual(parse(words)[0], config, words)
        self.assertEqual(parse(["--max-context", "0"])[0], mf.ModularConfig())      # 0 keeps what the profile sets
        self.assertEqual(parse(["--max-context", str(2**31 - 1)])[0].max_context, 2**31 - 1)
        # the environment, and a flag over it, also when the flag says 0
        self.assertEqual(parse([], {"TUNDRA_MAX_CONTEXT": "32768"})[0].max_context, 32768)
        self.assertEqual(parse([], {"STRATA_MAX_CONTEXT": "8192"})[0].max_context, 8192)
        self.assertEqual(parse([], {"TUNDRA_MAX_CONTEXT": "32768", "STRATA_MAX_CONTEXT": "8192"})[0].max_context, 32768)
        self.assertEqual(parse(["--context", "4096"], {"TUNDRA_MAX_CONTEXT": "32768"})[0].max_context, 4096)
        self.assertEqual(parse(["--max-context", "0"], {"TUNDRA_MAX_CONTEXT": "32768"})[0].max_context, 0)
        # a wrong value names what was typed
        self.assertRefused(["--max-context", "-1"], "--max-context: a number of tokens, 0 or more, is expected, got '-1'")
        self.assertRefused(["--context", "32k"], "--context: a number of tokens, 0 or more, is expected, got '32k'")
        self.assertRefused(["--max-context", "4096.5"], "got '4096.5'")
        self.assertRefused(["--max-context", str(2**31)], "--max-context: a number of tokens")
        self.assertRefused(["--max-context"], "--max-context: a value is expected")
        self.assertRefused(["--context", "--plan"], "--context: a value is expected")
        self.assertRefused([], "TUNDRA_MAX_CONTEXT: a number of tokens, 0 or more, is expected, got 'many'", env={"TUNDRA_MAX_CONTEXT": "many"})
        # flags -> variables -> flags
        both = parse(["--ep", "2", "--max-context", "131072", "--no-tools"])[0]
        self.assertEqual(parse(both.to_argv())[0], both)
        self.assertEqual(parse([], both.to_env(legacy=False))[0], both)
        self.assertIn("--max-context N", mf.HELP)
        self.assertIn("MAX_CONTEXT", mf.ENV_NAMES)

    def test_capabilities_are_on_until_switched_off(self):
        config, rest = parse(["--no-vision", "--no-prompt-cache", "--no-tools", "--no-thinking", "--plan"])
        self.assertEqual(rest, ["--plan"])
        self.assertEqual((config.vision, config.prompt_cache, config.tools, config.thinking), (False,) * 4)
        self.assertEqual(config.to_env(legacy=False), {"TUNDRA_DISABLE": "vision,prompt-cache,tools,thinking"})
        one = parse(["--no-tools"])[0]
        self.assertEqual((one.vision, one.prompt_cache, one.tools, one.thinking), (True, True, False, True))
        env = parse([], {"TUNDRA_DISABLE": "vision, Prompt-Cache,tools ,thinking,"})[0]
        self.assertEqual((env.vision, env.prompt_cache, env.tools, env.thinking), (False,) * 4)
        self.assertFalse(parse([], {"STRATA_DISABLE": "prompt_cache"})[0].prompt_cache)
        both = parse(["--no-vision"], {"TUNDRA_DISABLE": "tools"})[0]                # they add up
        self.assertEqual((both.vision, both.tools, both.thinking), (False, False, True))
        # a name that meant something else before is not ours: it changes nothing and breaks nothing
        untouched = parse([], {"STRATA_TOOLS": "/opt/tools", "STRATA_VISION": "0"})[0]
        self.assertTrue(untouched.tools and untouched.vision)

    def test_flags_and_variables_read_back_to_the_same_config(self):
        config = parse(["--parallel", "hybrid", "--tp", "4", "--ep", "2", "--offload", "ram", "--expert-predictor",
                        "net.gguf", "--cvec", "a.gguf:-0.8", "--cvec-layers", "2:30", "--cvec", "b.gguf", "--specdec", "dspark",
                        "--router-plugin", "topk:8", "--looped-adapter", "loop.gguf", "--no-vision",
                        "--no-thinking"])[0]
        self.assertEqual(parse(config.to_argv())[0], config)
        self.assertEqual(parse([], config.to_env(legacy=False))[0], config)
        legacy_only = {key: value for key, value in config.to_env().items() if key.startswith("STRATA_")}
        self.assertEqual(len(legacy_only), len(config.to_env(legacy=False)))
        self.assertEqual(parse([], legacy_only)[0], config)


class ApplyTests(unittest.TestCase):
    def test_only_serve_takes_the_flags(self):
        for words in (["launch", "--tp", "3"], ["status", "--cvec", "x"], ["runtime", "start", "--profile", "p", "--tp", "2"],
                      ["--version"], [], ["bench", "run", "--parallel", "tp"]):
            env = {"TUNDRA_TP": "9"}                     # not looked at either: the command is not serve
            self.assertEqual(mf.apply(words, env), words)
            self.assertEqual(env, {"TUNDRA_TP": "9"})

    def test_serve_hands_the_settings_to_the_engine_under_both_names(self):
        env = {"PATH": "/bin"}
        rest = mf.apply(["serve", "--config", "run.json", "--tp", "2", "--parallel", "8", "--offload", "ram",
                         "--cvec", "a.gguf:0.5", "--no-vision", "--port", "8080"], env, check_files=False, cwd=WORK)
        self.assertEqual(rest, ["serve", "--config", "run.json", "--parallel", "8", "--port", "8080"])
        self.assertEqual(env, {"PATH": "/bin", "TUNDRA_TP": "2", "STRATA_TP": "2", "TUNDRA_OFFLOAD": "ram",
                               "STRATA_OFFLOAD": "ram", "TUNDRA_CVEC": at("a.gguf") + ":0.5",
                               "STRATA_CVEC": at("a.gguf") + ":0.5", "TUNDRA_DISABLE": "vision",
                               "STRATA_DISABLE": "vision"})

    def test_a_flag_at_its_default_beats_a_variable(self):
        env = {"TUNDRA_TP": "4", "STRATA_TP": "4", "STRATA_OFFLOAD": "nvme", "TUNDRA_SPECDEC": "mtp", "KEEP": "1"}
        mf.apply(["serve", "--config", "x", "--tp", "1", "--offload", "vram"], env, check_files=False)
        # `--tp 1` was named: it is handed on, so it also replaces a `--tp 4` of the profile
        self.assertEqual(env, {"KEEP": "1", "TUNDRA_TP": "1", "STRATA_TP": "1", "TUNDRA_SPECDEC": "mtp", "STRATA_SPECDEC": "mtp"})

    def test_variables_alone_are_checked_and_normalised(self):
        env = {"STRATA_TP": "2", "TUNDRA_CVEC": "rel.gguf"}
        self.assertEqual(mf.apply(["serve", "--config", "x"], env, check_files=False, cwd=WORK),
                         ["serve", "--config", "x"])
        self.assertEqual(env, {"TUNDRA_TP": "2", "STRATA_TP": "2", "TUNDRA_CVEC": at("rel.gguf") + ":1.0",
                               "STRATA_CVEC": at("rel.gguf") + ":1.0"})

    def test_a_refused_line_changes_nothing(self):
        env = {"TUNDRA_TP": "4"}
        with self.assertRaises(mf.ModularFlagError):
            mf.apply(["serve", "--config", "x", "--ep", "3"], env, check_files=False)
        self.assertEqual(env, {"TUNDRA_TP": "4"})

    def test_the_command_word_is_the_first_that_is_not_an_option(self):
        self.assertEqual(mf.command_index(["serve", "--tp", "2"]), 0)
        self.assertEqual(mf.command_index(["--version"]), None)
        self.assertEqual(mf.command_index([]), None)


def family_configs(root: Path) -> dict:
    """A run config for each of the six families, as serve recognises them (serve/modular_env.py family_of)."""
    from serve import dsv41_kind, glimmer_kind, inkling_kind, modular_env, nemochonk_kind, qwen4_kind
    shapes = {"hy41": ("hy4-flash", "tundra", ["--native", str(root / "hy41.gguf"), "--hy41-direct", "--context", "16384",
                                                  "--engram-mode", "ram", "--draft", "dfly", "--draft-model",
                                                  str(root / "dfly.gguf"), "--draft-max", "7", "--vision-shard",
                                                  str(root / "vision.gguf"), "--tp", "4"]),
              "qwen4": (qwen4_kind.ARCH, "tundra", ["--native", str(root / "qwen4.gguf"), "--pack", str(root / "pack"), "--vision"]),
              "glimmer": (glimmer_kind.ARCH, "tundra-glimmer", ["--model", str(root / "glimmer.gguf"), "--draft",
                                                                  str(root / "dflash.gguf"), "--mmproj", str(root / "mm.gguf")]),
              "nano": (nemochonk_kind.ARCH, "tundra-nemochonk", ["--model", str(root / "nano.gguf"), "--mmproj", str(root / "mm.gguf")]),
              "inkling": (inkling_kind.ARCH, "tundra-inkling", ["--model", str(root / "inkling.gguf"), "--dspark",
                                                                  str(root / "dspark.gguf")]),
              "dsv41": (dsv41_kind.ARCH, "tundra-dsv41", ["--model", str(root / "dsv41.gguf"), "--mmproj", str(root / "mm.gguf")])}
    configs = {}
    for family, (arch, exe, args) in shapes.items():
        cfg = {"exe": str(root / exe), "arch": arch, "args": args, "cwd": str(root), "model_name": family}
        assert modular_env.family_of(cfg) == family, family
        path = root / f"{family}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        configs[family] = path
    return configs


class FamilyTests(unittest.TestCase):
    """The grammar is the same for every family: one line, one result. What a family's engine cannot take is refused when
    the profile is known (serve/modular_env.py; terminal/serve/test_modular_env.py has the engine side)."""

    FLAGS = ["--parallel", "hybrid", "--tp", "2", "--ep", "2", "--offload", "nvme", "--expert-predictor", "net.gguf",
             "--cvec", "a.gguf:0.5", "--cvec", "b.gguf", "--specdec", "dspark", "--router-plugin", "topk:8",
             "--looped-adapter", "loop.gguf"]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for name in ("net.gguf", "a.gguf", "b.gguf", "loop.gguf"):
            (self.root / name).write_bytes(b"x")
        self.configs = family_configs(self.root)

    def test_the_six_families_are_the_engines(self):
        self.assertEqual(tuple(self.configs), mf.FAMILIES)
        self.assertLessEqual(set(mf.FAMILIES), set(mf.FAMILY_SUPPORT))

    def test_one_line_gives_one_result_for_every_family(self):
        results = {}
        for family, path in self.configs.items():
            env = {}
            rest = mf.apply(["serve", "--config", str(path), *self.FLAGS, "--parallel", "4"], env, cwd=self.root)
            self.assertEqual(rest, ["serve", "--config", str(path), "--parallel", "4"], family)
            results[family] = env
        first = results["hy41"]
        self.assertEqual(first["TUNDRA_PARALLEL"], "hybrid")
        self.assertEqual((first["TUNDRA_TP"], first["TUNDRA_EP"], first["TUNDRA_OFFLOAD"]), ("2", "2", "nvme"))
        self.assertEqual(first["TUNDRA_EXPERT_PREDICTOR"], str(self.root / "net.gguf"))
        self.assertEqual(first["TUNDRA_CVEC"], f"{self.root / 'a.gguf'}:0.5;{self.root / 'b.gguf'}:1.0")
        self.assertEqual((first["TUNDRA_SPECDEC"], first["TUNDRA_ROUTER_PLUGIN"]), ("dspark", "topk:8"))
        self.assertEqual(first["TUNDRA_LOOPED_ADAPTER"], str(self.root / "loop.gguf"))
        self.assertEqual({key[len("STRATA_"):]: value for key, value in first.items() if key.startswith("STRATA_")},
                         {key[len("TUNDRA_"):]: value for key, value in first.items() if key.startswith("TUNDRA_")})
        for family, env in results.items():
            self.assertEqual(env, first, family)

    def test_capabilities_stay_on_for_every_family_until_switched_off(self):
        for family, path in self.configs.items():
            env = {}
            mf.apply(["serve", "--config", str(path)], env, cwd=self.root)
            self.assertEqual(env, {}, family)                          # nothing is switched off by default
            mf.apply(["serve", "--config", str(path), "--no-vision", "--no-prompt-cache"], env, cwd=self.root)
            self.assertEqual(env, {"TUNDRA_DISABLE": "vision,prompt-cache", "STRATA_DISABLE": "vision,prompt-cache"},
                             family)

    def test_a_wrong_line_is_refused_the_same_way_for_every_family(self):
        for family, path in self.configs.items():
            with self.assertRaises(mf.ModularFlagError, msg=family) as caught:
                mf.apply(["serve", "--config", str(path), "--tp", "5", "--cvec", "a.gguf:nan",
                          "--expert-predictor", "gone.gguf"], {}, cwd=self.root)
            self.assertEqual(len(caught.exception.errors), 3, family)

    def test_the_support_table_names_what_each_engine_takes(self):
        table = mf.FAMILY_SUPPORT
        self.assertEqual({name: rules.tp for name, rules in table.items() if rules.tp != (1,)},
                         {"hy41": (1, 2, 4), "glimmer": (1, 2, 3, 4), "dsv41": (1, 2, 4), "nano": (1, 4)})
        self.assertEqual({name: rules.ep for name, rules in table.items() if rules.ep != (1,)},
                         {"hy41": (1, 2, 4)})                                     # expert parallel: Hy4.1
        self.assertTrue(all(rules.context and rules.context[0].startswith("--") for rules in table.values()))   # every engine has a context flag
        self.assertEqual({name: rules.context[0] for name, rules in table.items() if rules.context[0] != "--max-context"},
                         {"hy41": "--context", "nano": "--ctx", "ling32": "--ctx"})
        self.assertEqual({name for name, rules in table.items() if rules.cvec}, {"hy41", "qwen4", "inkling", "glimmer", "nano"})
        self.assertEqual({name: rules.lora for name, rules in table.items() if rules.lora},
                         {"hy41": mf.MANY, "qwen4": mf.MANY, "glimmer": mf.MANY, "nano": mf.MANY, "dsv41": mf.MANY})
        self.assertEqual({name for name, rules in table.items() if rules.looped_adapter}, {"qwen4"})
        self.assertFalse(any(rules.expert_predictor or rules.router_plugin for rules in table.values()))
        for name, rules in table.items():
            self.assertEqual((rules.specdec[0], rules.specdec[-1]), ("auto", "off"), name)
            self.assertIn("vram", rules.offload, name)
        ask = parse(["--ep", "2", "--offload", "ram", "--expert-predictor", "net.gguf"])[0]
        self.assertEqual(mf.family_errors("hy41", parse(["--parallel", "tp", "--tp", "4", "--cvec", "v.gguf:-1", "--specdec", "dfly",
                                                         "--offload", "nvme", "--no-prompt-cache"])[0]), [])
        self.assertEqual(mf.family_errors("glimmer", parse(["--tp", "3"])[0]), [])
        self.assertTrue(mf.family_errors("hy41", parse(["--tp", "3"])[0])[0].startswith("--tp 3: Hy4.1 does not take it"))
        dense = mf.family_errors("glimmer", ask)
        self.assertEqual(len(dense), 3, dense)
        self.assertTrue(dense[0].startswith("--ep 2: Glimmer does not take it"), dense)
        self.assertTrue(dense[1].startswith("--offload ram: Glimmer does not take it"), dense)
        self.assertTrue(dense[2].startswith("--expert-predictor: Glimmer does not take it"), dense)
        self.assertTrue(mf.family_errors("qwen4", parse(["--tp", "2"])[0])[0].startswith("--tp 2: Qwen4 does not take it"))
        self.assertEqual(mf.family_errors("qwen4", parse(["--parallel", "tp", "--tp", "1"])[0]), [])   # one rank is one GPU
        # Hy4.1: several vectors, each with its own scale and layers, and tensor or expert parallel, not both
        self.assertEqual(mf.family_errors("hy41", parse(["--cvec", "a.gguf", "--cvec", "b.gguf:-2", "--cvec-layers", "2:9"])[0]), [])
        self.assertEqual(mf.family_errors("hy41", parse(["--parallel", "ep", "--ep", "2"])[0]), [])
        self.assertEqual(mf.family_errors("hy41", parse(["--ep", "4", "--max-context", "4096"])[0]), [])
        hybrid = mf.family_errors("hy41", parse(["--tp", "2", "--ep", "2"])[0])
        self.assertTrue(hybrid[0].startswith("--parallel hybrid: Hy4.1 does not take it: it shares the model by tensor parallel or by expert parallel"), hybrid)
        self.assertTrue(mf.family_errors("dsv41", parse(["--ep", "2"])[0])[0].startswith("--ep 2: DeepSeek V4.1 does not take it"))
        self.assertTrue(mf.family_errors("inkling", parse(["--cvec", "a.gguf", "--cvec", "b.gguf"])[0])[0].startswith("--cvec: Inkling"))
        self.assertEqual(mf.family_errors("hy41", parse(["--tp", "1", "--lora", "a.gguf", "--lora", "b.gguf:0.5"])[0]), [])
        self.assertEqual(mf.family_errors("hy41", parse(["--tp", "4", "--lora", "a.gguf:0"])[0]), [])
        self.assertTrue(any("multi-GPU" in e for e in mf.family_errors("hy41", parse(["--tp", "4", "--lora", "a.gguf"])[0])))
        self.assertTrue(any("multi-GPU" in e for e in mf.family_errors("hy41", parse(["--ep", "2", "--lora", "a.gguf"])[0])))
        self.assertEqual(mf.family_errors("glimmer", parse(["--lora", "a.gguf", "--lora", "b.gguf:0.5"])[0]), [])
        self.assertEqual(mf.family_errors("nano", parse(["--lora", "a.gguf", "--lora", "b.gguf:0.5"])[0]), [])
        self.assertEqual(mf.family_errors("dsv41", parse(["--tp", "2", "--lora", "a.gguf", "--lora", "b.gguf:0.5"])[0]), [])
        self.assertEqual(mf.family_errors("dsv41", parse(["--tp", "4", "--lora", "a.gguf:0"])[0]), [])
        self.assertTrue(mf.family_errors("inkling", parse(["--lora", "a.gguf"])[0])[0].startswith("--lora: Inkling"))
        for family in mf.FAMILIES:                                                # all four switches and 256K start everywhere
            self.assertEqual(mf.family_errors(family, parse(["--no-vision", "--no-prompt-cache", "--no-tools", "--no-thinking", "--max-context", "262144"])[0]), [], family)
            self.assertTrue(mf.family_errors(family, parse(["--parallel", "hybrid", "--tp", "2", "--ep", "2"])[0]), family)


class CliTests(unittest.TestCase):
    """Through the real command line: `strata_cli.cli.main`, the way bin/tundra starts it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.env = mock.patch.dict(os.environ, {"STRATA_PROFILE_DIR": str(self.root / "profiles"),
                                                "STRATA_RUNTIME_DIR": str(self.root / "runtime"),
                                                "STRATA_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.forget()
        engine = self.root / "engine"
        engine.write_text("engine placeholder", encoding="utf-8")
        engine.chmod(0o700)
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json"):
            (tokenizer / name).write_text("{}", encoding="utf-8")
        (self.root / "pack").mkdir()
        (self.root / "model.gguf").write_bytes(b"model placeholder")
        for name in ("net.gguf", "steer.gguf"):
            (self.root / name).write_bytes(b"x")
        self.config = self.root / "run.json"
        self.config.write_text(json.dumps({
            "exe": str(engine), "args": ["--pack", str(self.root / "pack"), "--native", str(self.root / "model.gguf")],
            "cwd": str(self.root), "tokenizer": str(tokenizer), "model_name": "test-model", "port": 8095}),
            encoding="utf-8")

    @staticmethod
    def forget():
        for name in mf.ENV_NAMES:
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                os.environ.pop(prefix + name, None)

    def run_cli(self, *words):
        from strata_cli.cli import main
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(words))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_glimmer_sm86_uses_the_dedicated_frontend(self):
        cfg = json.loads(self.config.read_text())
        runner = self.root / "tundra-glimmer-sm86"
        Path(cfg["exe"]).rename(runner)
        cfg.update(exe=str(runner), arch="muse-glimmer", args=["--model-dir", str(self.root)])
        self.config.write_text(json.dumps(cfg))
        vec = str(self.root / "steer.gguf")
        words = ["serve", "--config", str(self.config), "--cvec", vec]
        code, out, err = self.run_cli(*words, "--plan", "--output", "json")
        self.assertEqual(code, 0, err)
        cmd = json.loads(out)["plan"]["server_argv"]
        self.assertEqual(Path(cmd[0]).name, "glimmer_serve.py")
        self.assertEqual(cmd[cmd.index("--cvec") + 1], vec)
        self.assertEqual(self.run_cli(*words, "--plan", "--host", "0.0.0.0")[0], 2)
        with mock.patch("subprocess.call", return_value=0) as start:
            self.assertEqual(self.run_cli(*words)[0], 0)
            self.assertEqual(start.call_args.args[0][1:], cmd)
            self.assertNotIn("TUNDRA_CVEC", start.call_args.kwargs["env"])

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_the_agent_flags_reach_the_server_and_never_the_engine(self):
        words = ["serve", "--config", str(self.config), "--plan", "--output", "json"]
        agent = ["--agent-template", "on", "--clock-inject", "off", "--reasoning-effort", "brainstorm"]

        def plan(*extra):
            with mock.patch.dict(os.environ):                              # `serve` writes what it settled to the environment
                return json.loads(self.run_cli(*words, *extra)[1])["plan"]
        plans = [plan(), plan(*agent)]
        self.assertEqual(plans[0]["engine_argv"], plans[1]["engine_argv"])
        self.assertEqual(plans[0]["server_argv"], plans[1]["server_argv"])
        self.assertEqual(self.run_cli(*words, "--reasoning-effort", "chat")[0], 2)
        cfg = json.loads(self.config.read_text())
        runner = self.root / "tundra-glimmer-sm86"
        Path(cfg["exe"]).rename(runner)
        cfg.update(exe=str(runner), arch="muse-glimmer", args=["--model-dir", str(self.root)])
        self.config.write_text(json.dumps(cfg))
        plans = [plan(), plan(*agent)]
        self.assertEqual(plans[1]["server_argv"], plans[0]["server_argv"] + agent)
        self.assertEqual(plans[0]["engine_argv"], plans[1]["engine_argv"])

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_glimmer_packed_profile_selects_only_its_own_build(self):
        cfg = json.loads(self.config.read_text())
        for preset in ("ampere-80", "ampere-86", "ampere-first", "ampere-pair"):
            build = self.root / preset
            runner = build / "glimmer/sm86/tundra-glimmer-sm86"
            runner.parent.mkdir(parents=True)
            fallback = build / "tundra-glimmer"
            fallback.touch()
            words = ["serve", "--config", str(self.config), "--specdec", "dflash2",
                     "--cvec", str(self.root / "steer.gguf"), "--plan", "--output", "json"]
            for quant in ("IQ3_XXS", "Q8_0"):
                target = str(self.root / (quant + ".gguf"))
                cfg.update(exe=str(fallback), arch="muse-glimmer",
                           args=["--model-dir", str(self.root), "--gguf", target, "--draft-gguf", "dflash.gguf"])
                self.config.write_text(json.dumps(cfg))
                if not runner.exists():
                    self.assertEqual(self.run_cli(*words)[0], 2)
                    runner.touch()
                code, out, err = self.run_cli(*words)
                self.assertEqual(code, 0, err)
                plan = json.loads(out)["plan"]
                self.assertEqual(plan["engine_exe"], str(runner))
                cmd = plan["server_argv"]
                self.assertEqual(Path(cmd[0]).name, "glimmer_serve.py")
                for flag, value in (("--runner", str(runner)), ("--gguf", target),
                                    ("--draft-gguf", "dflash.gguf"), ("--cvec", str(self.root / "steer.gguf"))):
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_glimmer_sm86_accepts_memory_and_draft_flags(self):
        cfg = json.loads(self.config.read_text())
        runner = self.root / "tundra-glimmer-sm86.exe"
        Path(cfg["exe"]).rename(runner)
        cfg.update(
            exe=str(runner), arch="muse-glimmer",
            args=[
                "--model-dir", str(self.root),
                "--gguf", "model.gguf",
                "--kv-type", "auto",
                "--vram-budget", "12G",
                "--ubatch", "128",
                "--no-draft",
                "--gpu-embed",
                "--gpus", "1",
                "--max-context", "16384",
                "--cvec", str(self.root / "steer.gguf"),
                "--cvec-scale", "-0.5",
                "--cvec-layers", "0:51",
            ],
        )
        self.config.write_text(json.dumps(cfg))
        code, out, err = self.run_cli("serve", "--config", str(self.config), "--plan", "--output", "json")
        self.assertEqual(code, 0, err)
        cmd = json.loads(out)["plan"]["server_argv"]
        self.assertEqual(Path(cmd[0]).name, "glimmer_serve.py")
        self.assertIn("--no-draft", cmd)
        self.assertIn("--gpu-embed", cmd)
        for flag, value in (("--kv-type", "auto"), ("--vram-budget", "12G"), ("--ubatch", "128"),
                            ("--gpus", "1"), ("--max-context", "16384"), ("--cvec-scale", "-0.5")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)

        # Exercise the actual frontend parser and Runner up to the native process boundary.
        frontend = Path(cmd[0])
        with mock.patch.object(sys, "path", [str(frontend.parent), *sys.path]):
            import glimmer_serve as gs
        with mock.patch.object(sys, "argv", cmd), mock.patch.object(gs, "ChatFormat"), \
                mock.patch.object(gs.signal, "signal"), mock.patch.object(gs.subprocess, "Popen", side_effect=InterruptedError) as start:
            with self.assertRaises(InterruptedError):
                gs.main()
        native = start.call_args.args[0]
        self.assertEqual(native[0], str(runner.resolve()))
        for flag in ("--no-draft", "--gpu-embed", "--serve-stdio"):
            self.assertEqual(native.count(flag), 1)
        for flag, value in (("--kv-type", "auto"), ("--vram-budget", "12G"), ("--ubatch", "128"), ("--gpus", "1"),
                            ("--capacity", "16384"), ("--cvec-layers", "1:51"), ("--cvec-scale", "-0.5")):
            self.assertEqual(native[native.index(flag) + 1], value)
        with mock.patch("subprocess.call", return_value=0) as start:
            self.assertEqual(self.run_cli("serve", "--config", str(self.config))[0], 0)
            self.assertEqual(start.call_args.args[0][1:], cmd)

        # Single boolean switch (odd argv length) and CLI --max-context / --ubatch overrides must work.
        cfg["args"] = ["--model-dir", str(self.root), "--gguf", "model.gguf", "--kv-type", "q4",
                       "--vram-budget", "11800M", "--ubatch", "512", "--no-draft"]
        self.config.write_text(json.dumps(cfg))
        code, out, err = self.run_cli("serve", "--config", str(self.config), "--max-context", "8192",
                                      "--ubatch", "128", "--plan", "--output", "json")
        self.assertEqual(code, 0, err)
        cmd = json.loads(out)["plan"]["server_argv"]
        self.assertIn("--no-draft", cmd)
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "8192")
        self.assertEqual(cmd[cmd.index("--vram-budget") + 1], "11800M")
        self.assertEqual(cmd.count("--ubatch"), 1)
        self.assertEqual(cmd[cmd.index("--ubatch") + 1], "128")

        # Direct CLI --ubatch on portable tundra-glimmer must validate and forward to both engine_argv and server_argv.
        portable_exe = self.root / "tundra-glimmer"
        portable_exe.write_bytes(b"")
        (self.root / "glimmer.gguf").write_bytes(b"x")
        portable_cfg = {
            **cfg,
            "exe": str(portable_exe),
            "args": ["--model", str(self.root / "glimmer.gguf"), "--ubatch", "512"],
        }
        portable_path = self.root / "portable-glimmer.json"
        portable_path.write_text(json.dumps(portable_cfg))
        code, out, err = self.run_cli("serve", "--config", str(portable_path), "--ubatch", "128",
                                      "--plan", "--output", "json")
        self.assertEqual(code, 0, out + err)
        pplan = json.loads(out)["plan"]
        self.assertEqual(pplan["engine_argv"].count("--ubatch"), 1)
        self.assertEqual(pplan["engine_argv"][pplan["engine_argv"].index("--ubatch") + 1], "128")
        self.assertEqual(pplan["server_argv"][pplan["server_argv"].index("--ubatch") + 1], "128")
        for bad_u in ("0", "65", "127", "129", "4160", "abc"):
            with self.subTest(portable_ubatch=bad_u):
                code, _out, _err = self.run_cli("serve", "--config", str(portable_path), "--ubatch", bad_u,
                                                "--plan", "--output", "json")
                self.assertEqual(code, 2, bad_u)

        # Direct CLI --ubatch must be rejected on non-Glimmer profiles and invalid values on SM86.
        for bad_u in ("0", "65", "129", "1024", "abc"):
            with self.subTest(sm86_cli_ubatch=bad_u):
                code, _out, _err = self.run_cli("serve", "--config", str(self.config), "--ubatch", bad_u,
                                                "--plan", "--output", "json")
                self.assertEqual(code, 2, bad_u)
        qwen_cfg = {**cfg, "exe": str(self.root / "tundra"), "arch": "qwen4", "args": ["--native", str(self.root / "q.gguf")]}
        (self.root / "tundra").write_bytes(b"")
        qwen_path = self.root / "qwen-direct-ubatch.json"
        qwen_path.write_text(json.dumps(qwen_cfg))
        code, out, _err = self.run_cli("serve", "--config", str(qwen_path), "--ubatch", "128",
                                       "--plan", "--output", "json")
        self.assertEqual(code, 2, out)
        self.assertIn("--ubatch is only supported by Glimmer profiles", json.loads(out)["error"]["message"])

        # Direct CLI --draft-tree on SM86 forwards cleanly to both frontend and runner, and rejects invalid/non-SM86.
        for mode_in, mode_norm in (("pastree", "pastree"), ("CHAIN", "chain")):
            code, out, _err = self.run_cli("serve", "--config", str(self.config), "--draft-tree", mode_in,
                                           "--plan", "--output", "json")
            self.assertEqual(code, 0, out)
            cmd = json.loads(out)["plan"]["server_argv"]
            self.assertEqual(cmd.count("--draft-tree"), 1)
            self.assertEqual(cmd[cmd.index("--draft-tree") + 1], mode_norm)
            with mock.patch.object(sys, "argv", cmd), mock.patch.object(gs, "ChatFormat"), \
                    mock.patch.object(gs.signal, "signal"), mock.patch.object(gs.subprocess, "Popen", side_effect=InterruptedError) as start:
                with self.assertRaises(InterruptedError):
                    gs.main()
            native = start.call_args.args[0]
            self.assertEqual(native.count("--draft-tree"), 1)
            self.assertEqual(native[native.index("--draft-tree") + 1], mode_norm)
        code, _out, _err = self.run_cli("serve", "--config", str(self.config), "--draft-tree", "invalid",
                                        "--plan", "--output", "json")
        self.assertEqual(code, 2)
        code, out, _err = self.run_cli("serve", "--config", str(qwen_path), "--draft-tree", "pastree",
                                       "--plan", "--output", "json")
        self.assertEqual(code, 2, out)
        self.assertIn("--draft-tree is only supported by Glimmer SM86 profiles", json.loads(out)["error"]["message"])

        # Explicit CLI --draft-tree must override user_args (both split and inline '=' forms, with or without args_written).
        base_sm86 = {
            **cfg,
            "args": ["--model-dir", str(self.root), "--gguf", "model.gguf", "--draft-gguf", "dflash.gguf"],
        }
        base_sm86.pop("user_args", None)
        base_sm86.pop("args_written", None)
        for extra in (
            {},
            {"user_args": ["--draft-tree", "pastree"]},
            {"user_args": ["--draft-tree=chain"]},
            {"user_args": ["--draft-tree=pastree"]},
            {"user_args": ["--draft-tree", "pastree"], "args_written": list(base_sm86["args"])},
        ):
            with self.subTest(cli_draft_tree_override=extra):
                self.config.write_text(json.dumps({**base_sm86, **extra}))
                code, out, err = self.run_cli("serve", "--config", str(self.config), "--draft-tree", "chain",
                                              "--plan", "--output", "json")
                self.assertEqual(code, 0, out + err)
                plan = json.loads(out)["plan"]
                for key in ("engine_argv", "server_argv"):
                    argv = plan[key]
                    self.assertEqual(argv.count("--draft-tree"), 1, (key, argv))
                    self.assertEqual(argv[argv.index("--draft-tree") + 1], "chain", (key, argv))
                    self.assertFalse(any(a.startswith("--draft-tree=") for a in argv), (key, argv))

        # Inline user_args --draft-tree=pastree without CLI flag merges cleanly over args --draft-tree chain.
        self.config.write_text(json.dumps({
            **base_sm86,
            "args": [*base_sm86["args"], "--draft-tree", "chain"],
            "user_args": ["--draft-tree=pastree"],
        }))
        code, out, err = self.run_cli("serve", "--config", str(self.config), "--plan", "--output", "json")
        self.assertEqual(code, 0, out + err)
        plan = json.loads(out)["plan"]
        for key in ("engine_argv", "server_argv"):
            argv = plan[key]
            self.assertEqual(argv.count("--draft-tree"), 1, (key, argv))
            self.assertEqual(argv[argv.index("--draft-tree") + 1], "pastree", (key, argv))

        # Glimmer SM86 supports --tp 2, --tp 3, --gpu-ids, --parallel 4, and --fast-prefill,
        # and CLI --parallel 4 / --parallel 1 cleanly overrides user_args: ["--parallel=8"].
        for tp_deg, ids_csv in (("2", "3,2"), ("3", "2,1,0")):
            self.config.write_text(json.dumps({
                **base_sm86,
                "args": [*base_sm86["args"], "--gpus", "4", "--gpu-ids", ids_csv],
                "user_args": ["--parallel=8"],
            }))
            code, out, err = self.run_cli("serve", "--config", str(self.config), "--tp", tp_deg,
                                          "--parallel", "4", "--fast-prefill", "--plan", "--output", "json")
            self.assertEqual(code, 0, out + err)
            plan = json.loads(out)["plan"]
            self.assertEqual(plan["effective"]["parallel"], 4)
            cmd = plan["server_argv"]
            self.assertIn("--fast-prefill", cmd)
            self.assertNotIn("--gpus", cmd)
            self.assertEqual(cmd.count("--parallel"), 1, cmd)
            self.assertEqual(cmd[cmd.index("--tp") + 1], tp_deg)
            self.assertEqual(cmd[cmd.index("--gpu-ids") + 1], ids_csv)
            self.assertEqual(cmd[cmd.index("--parallel") + 1], "4")
            with mock.patch.object(sys, "argv", cmd), mock.patch.object(gs, "ChatFormat"), \
                    mock.patch.object(gs.signal, "signal"), mock.patch.object(gs.subprocess, "Popen", side_effect=InterruptedError) as start:
                with self.assertRaises(InterruptedError):
                    gs.main()
            native = start.call_args.args[0]
            self.assertIn("--fast-prefill", native)
            self.assertNotIn("--gpus", native)
            self.assertEqual(native[native.index("--tp") + 1], tp_deg)
            self.assertEqual(native[native.index("--gpu-ids") + 1], ids_csv)
            self.assertEqual(native[native.index("--parallel") + 1], "4")

        # CLI --parallel 1 strips saved user_args: ["--parallel=8"] so single-slot mode runs.
        self.config.write_text(json.dumps({**base_sm86, "user_args": ["--parallel=8"]}))
        code, out, err = self.run_cli("serve", "--config", str(self.config), "--parallel", "1",
                                      "--plan", "--output", "json")
        self.assertEqual(code, 0, out + err)
        plan1 = json.loads(out)["plan"]
        self.assertEqual(plan1["effective"]["parallel"], 1)
        self.assertNotIn("--parallel", plan1["server_argv"])
        self.assertFalse(any(str(x).startswith("--parallel") for x in plan1["server_argv"]))

        code, out, _err = self.run_cli("serve", "--config", str(qwen_path), "--fast-prefill",
                                       "--plan", "--output", "json")
        self.assertEqual(code, 2, out)
        self.assertIn("--fast-prefill is only supported by Glimmer SM86 profiles", json.loads(out)["error"]["message"])

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_glimmer_sm86_rejects_invalid_frontend_args(self):
        cfg = json.loads(self.config.read_text())
        runner = self.root / "tundra-glimmer-sm86"
        Path(cfg["exe"]).rename(runner)
        bad_cases = (
            ["--no-draft"],
            ["--model-dir", str(self.root), "--no-draft", "--no-draft"],
            ["--model-dir", str(self.root), "--capacity", "32", "--max-context", "33"],
            ["--model-dir", str(self.root), "--kv-type", "q4", "--kv-type", "int8"],
            ["--model-dir", str(self.root), "--cvec-layers", "0:51"],
            ["--model-dir", str(self.root), "--cvec-scale", "-0.5"],
            *[["--model-dir", str(self.root), "--cvec", "vec.gguf", "--cvec-scale", x] for x in ("nan", "inf", "-inf", "1e100", "1e-100")],
            *[["--model-dir", str(self.root), "--cvec", "vec.gguf", "--cvec-layers", x] for x in ("0:0", "5:2", "0:99")],
            *[["--model-dir", str(self.root), "--vram-budget", x] for x in ("0.0M", "-12G", "9" * 400 + "G")],
            *[["--model-dir", str(self.root), "--capacity", x] for x in ("31", "262145")],
            ["--model-dir", str(self.root), "--gpus", "0"],
            ["--model-dir", str(self.root), "--kv-type", "fp16"],
            ["--model-dir", str(self.root), "--kv-type"],
            ["--model-dir", str(self.root), "--vram-budget", "0G"],
            ["--model-dir", str(self.root), "--vram-budget", "12g"],
            ["--model-dir", str(self.root), "--vram-budget", "--host"],
            *[["--model-dir", str(self.root), "--ubatch", x] for x in ("0", "32", "300", "1024", "abc")],
            ["--model-dir", str(self.root), "--ubatch"],
            ["--model-dir", str(self.root), "--ubatch", "128", "--ubatch", "256"],
            *[["--model-dir", str(self.root), "--draft-tree", x] for x in ("arbora", "beam", "tree", "1")],
            ["--model-dir", str(self.root), "--draft-tree"],
            ["--model-dir", str(self.root), "--draft-tree", "pastree", "--draft-tree", "chain"],
            ["--model-dir", str(self.root), "--gpus", "5"],
            ["--model-dir", str(self.root), "--tp", "5"],
            ["--model-dir", str(self.root), "--tp", "2", "--gpus", "3"],
            ["--model-dir", str(self.root), "--tp", "3", "--gpu-ids", "1,1,1"],
            ["--model-dir", str(self.root), "--tp", "3", "--gpu-ids", "0,1"],
            ["--model-dir", str(self.root), "--tp", "4", "--parallel", "4"],
            ["--model-dir", str(self.root), "--parallel", "0"],
            ["--model-dir", str(self.root), "--parallel", "65"],
            ["--model-dir", str(self.root), "--max-context", "16"],
            ["--model-dir", str(self.root), "--max-context", "abc"],
            ["--model-dir", str(self.root), "--prompt", "hi"],
            ["--model-dir", str(self.root), "--gguf", "--host"],
        )
        for bad in bad_cases:
            with self.subTest(bad=bad):
                cfg.update(exe=str(runner), arch="muse-glimmer", args=bad)
                self.config.write_text(json.dumps(cfg))
                code, _out, _err = self.run_cli("serve", "--config", str(self.config), "--plan", "--output", "json")
                self.assertEqual(code, 2, bad)

    def test_serve_help_lists_the_flags(self):
        code, out, _ = self.run_cli("serve", "--help")
        self.assertEqual(code, 0)
        for flag in ("--parallel tp|ep|hybrid", "--tp 1|2|3|4", "--ep 1|2|4", "--offload vram|ram|nvme",
                     "--expert-predictor FILE.gguf", "--cvec FILE.gguf[:SCALE]", "--cvec-scale SCALE", "--cvec-layers FIRST:LAST",
                     "--lora FILE.gguf[:SCALE]",
                     "--specdec auto|dflash2|dfly|dspark|mtp|off", "--router-plugin NAME[:ARG]",
                     "--looped-adapter FILE.gguf", "--max-context N", "--no-vision --no-prompt-cache --no-tools --no-thinking"):
            self.assertIn(flag, out)
        self.assertIn("requested concurrent engine slots", out)            # the request count is still there

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_mixed_native_plan_is_not_a_tensor_parallel_request(self):
        code, out, err = self.run_cli("serve", "--config", str(self.config), "--gpu", "0,1,2", "--plan",
                                      "--output", "json", "--replicas", "2", "--split", "mixed",
                                      "--kv-archive-gb", "2")
        self.assertEqual(code, 0, err)
        engines = json.loads(out)["plan"]["replicas"]
        self.assertEqual([r["gpu"] for r in engines], [[0, 1], [2]])
        for i, engine in enumerate(engines):
            args = engine["engine_argv"]
            self.assertEqual("--mixed-replica-pair" in args, i == 0)
            self.assertNotIn("--tp", args)
            self.assertNotIn("--layer-split", args)
            self.assertEqual(args[args.index("--kv-archive-gb") + 1], "2")

    def test_a_wrong_flag_stops_before_anything_starts(self):
        with mock.patch("strata_cli.cli._serve", side_effect=AssertionError("serve ran")):
            code, out, err = self.run_cli("serve", "--profile", str(self.config), "--tp", "5", "--cvec", "x.gguf:nan")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--tp: 1, 2, 3 or 4 is expected, got '5'", err)
        self.assertIn("--cvec: the scale after ':' must be a number", err)
        self.assertNotIn("TUNDRA_TP", os.environ)

    def test_other_commands_do_not_take_the_flags(self):
        code, _, err = self.run_cli("status", "--tp", "2")
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --tp 2", err)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_serve_plan_writes_the_flags_into_the_engine_line(self):
        plain = ("serve", "--profile", str(self.config), "--plan", "--output", "json", "--parallel", "8")
        home = os.getcwd()
        with mock.patch("serve.server.main", side_effect=AssertionError("server started")):
            code, out, err = self.run_cli(*plain)
            self.assertEqual(code, 0, err)
            before = json.loads(out)["plan"]
            try:
                os.chdir(self.root)                                        # relative paths are the caller's
                code, out, err = self.run_cli(
                    *plain, "--parallel", "tp", "--tp", "1", "--offload", "ram", "--cvec", "steer.gguf:-0.5",
                    "--cvec-layers", "4:20", "--specdec", "off", "--context", "4096", "--no-prompt-cache", "--no-thinking")
            finally:
                os.chdir(home)
        self.assertEqual(code, 0, err)
        plan = json.loads(out)["plan"]
        self.assertEqual(plan["effective"]["parallel"], 8)                 # --parallel 8 is the request count, as before
        self.assertEqual(plan["origin"]["parallel"], "command")
        self.assertEqual(plan["server_argv"], before["server_argv"])       # the server's own line is untouched: it reads the environment
        engine = plan["engine_argv"]
        # ... and writes every setting into the engine's line, in the engine's own words: nothing is dropped
        for words in (["--ple-io", "ram"], ["--control-vector-scaled", f"{self.root / 'steer.gguf'}:-0.5"],
                      ["--control-vector-layer-range", "4", "20"], ["--prompt-cache", "0"], ["--max-context", "4096"]):
            at_word = engine.index(words[0])
            self.assertEqual(engine[at_word:at_word + len(words)], words, engine)
        self.assertNotIn("--control-vector-scaled", before["engine_argv"])
        self.assertNotIn("--max-context", before["engine_argv"])
        self.assertNotIn("--context", engine)                              # the engine's own word, not the one that was typed
        self.assertTrue(any(line.startswith("[strata] modular flags (qwen4): --parallel tp --tp 1 --offload ram")
                            for line in plan["notes"]), plan["notes"])
        expect = {"PARALLEL": "tp", "TP": "1", "OFFLOAD": "ram", "CVEC": f"{self.root / 'steer.gguf'}:-0.5",
                  "CVEC_LAYERS": "4:20", "SPECDEC": "off", "MAX_CONTEXT": "4096", "DISABLE": "prompt-cache,thinking"}
        for name in mf.ENV_NAMES:
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                self.assertEqual(os.environ.get(prefix + name), expect.get(name), prefix + name)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_a_flag_the_family_cannot_take_stops_the_plan_with_exit_code_2(self):
        with mock.patch("serve.server.main", side_effect=AssertionError("server started")):
            for words, part in ((("--tp", "2"), "--tp 2: Qwen4 does not take it"),
                                (("--parallel", "ep", "--ep", "4"), "--ep 4: Qwen4 does not take it"),
                                (("--expert-predictor", str(self.root / "net.gguf")), "--expert-predictor: Qwen4 does not take it"),
                                (("--router-plugin", "topk:8"), "--router-plugin: Qwen4 does not take it"),
                                (("--specdec", "dfly"), "--specdec dfly: Qwen4 does not take it")):
                self.forget()                                              # every line is a process of its own
                code, out, err = self.run_cli("serve", "--profile", str(self.config), "--plan", *words)
                self.assertEqual(code, 2, (words, out, err))
                self.assertIn(part, out + err, words)
                self.forget()
                code, out, err = self.run_cli("serve", "--profile", str(self.config), "--plan", "--output", "json", *words)
                self.assertEqual(code, 2, (words, out, err))
                self.assertIn(part, json.loads(out)["error"]["message"], words)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_the_engine_gets_the_settings_in_its_arguments_and_once(self):
        from serve import modular_env, server
        self.run_cli("serve", "--profile", str(self.config), "--plan", "--cvec", str(self.root / "steer.gguf") + ":2", "--no-vision")
        self.assertEqual((os.environ["TUNDRA_CVEC"], os.environ["STRATA_DISABLE"]), (f"{self.root / 'steer.gguf'}:2.0", "vision"))
        cfg = modular_env.apply(json.loads(self.config.read_text(encoding="utf-8")))
        self.assertIn("--control-vector-scaled", cfg["args"])
        self.assertIs(cfg["ui_vision_enabled"], False)
        env = server.child_env(cfg)
        for name in mf.ENV_NAMES:                                          # written into the arguments: not read a second time from the environment
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                self.assertNotIn(prefix + name, env)
        seen = {}

        def fake_popen(args, role, **kw):
            seen.update(kw["env"])
            raise OSError("not started in a test")

        with mock.patch.object(server.lifeline, "popen", fake_popen):
            with self.assertRaises(OSError):
                server.popen("the engine", ["engine"], env=env)
        self.assertNotIn("TUNDRA_CVEC", seen)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_a_missing_file_is_refused_by_serve(self):
        code, _, err = self.run_cli("serve", "--profile", str(self.config), "--plan", "--looped-adapter",
                                    str(self.root / "gone.gguf"))
        self.assertEqual(code, 2)
        self.assertIn("--looped-adapter: file not found", err)

    def test_a_bundle_without_the_module_serves_as_before(self):
        from strata_cli import cli
        with mock.patch.object(cli, "_modular_flags", return_value=None):
            code, out, _ = self.run_cli("serve", "--help")
            self.assertEqual(code, 0)
            self.assertNotIn("--expert-predictor", out)
            code, _, err = self.run_cli("serve", "--profile", str(self.config), "--tp", "2", "--plan")
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --tp 2", err)

    def test_the_module_is_loaded_when_a_command_runs_not_with_the_cli(self):
        # tests/terminal/test_no_acquisition.py: importing the CLI and building its grammar loads the three packages only
        script = ("import sys, os\n"
                  "sys.path.insert(0, os.getcwd())\n"
                  "import strata_cli.cli as c\n"
                  "c.parser()\n"
                  "print('modular_flags' in sys.modules)\n")
        r = subprocess.run([sys.executable, "-c", script], cwd=TERMINAL, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1000:])
        self.assertEqual(r.stdout.strip().splitlines()[-1], "False")


    def test_additive_cvec_gate_start_deadline_flags_and_env(self):
        cfg, rest = parse(["--cvec", "add.gguf", "--cvec-scale", "2.5", "--cvec-start", "1024",
                           "--cvec-gate", "think", "--cvec-deadline", "24", "--plan"])
        self.assertEqual(rest, ["--plan"])
        self.assertEqual(len(cfg.cvec), 1)
        vec = cfg.cvec[0]
        self.assertEqual((vec.scale, vec.start, vec.gate, vec.deadline), (2.5, 1024, "think", 24))
        env = cfg.to_env()
        self.assertEqual((env["TUNDRA_CVEC_START"], env["TUNDRA_CVEC_GATE"], env["TUNDRA_CVEC_DEADLINE"]),
                         ("1024", "think", "24"))
        round_trip = parse([], env)[0].cvec[0]
        self.assertEqual((round_trip.scale, round_trip.start, round_trip.gate, round_trip.deadline),
                         (2.5, 1024, "think", 24))
        self.assertEqual(parse(["--cvec", "add.gguf", "--cvec-gate", "always"])[0].cvec[0].gate, "always")
        self.assertEqual(parse(["--cvec", "add.gguf", "--cvec-gate", "to=self"])[0].cvec[0].gate, "think")
        self.assertEqual(parse(["--cvec", "add.gguf", "--cvec-gate", "content_thinking"])[0].cvec[0].gate, "think")
        for bad, part in ((["--cvec-start", "16"], "--cvec-start: it follows the --cvec it belongs to"),
                          (["--cvec-gate", "think"], "--cvec-gate: it follows the --cvec it belongs to"),
                          (["--cvec-deadline", "12"], "--cvec-deadline: it follows the --cvec it belongs to"),
                          (["--cvec", "add.gguf", "--cvec-start", "-1"], "--cvec-start: a non-negative integer"),
                          (["--cvec", "add.gguf", "--cvec-gate", "never"], "--cvec-gate: one of think or always"),
                          (["--cvec", "add.gguf", "--cvec-deadline", "abc"], "--cvec-deadline: a non-negative integer")):
            with self.assertRaises(mf.ModularFlagError) as ctx:
                parse(bad)
            self.assertIn(part, str(ctx.exception), bad)

    def test_glimmer_sm86_validates_additive_cvec_flags(self):
        from strata_cli import cli
        words = ["--model-dir", str(self.root), "--cvec", "add.gguf", "--cvec-scale", "2.5",
                 "--cvec-start", "1024", "--cvec-gate", "THINK", "--cvec-deadline", "24",
                 "--lora", "a.lora.gguf", "--lora=b.lora.gguf:0.5"]
        cli._validate_glimmer_sm86_args(words)
        self.assertEqual(words[words.index("--cvec-gate") + 1], "think")
        cli._validate_glimmer_sm86_args(["--model-dir", str(self.root), "--gpus", "2", "--lora", "a.lora.gguf:0"])
        for bad in (["--model-dir", str(self.root), "--cvec-start", "16"],
                    ["--model-dir", str(self.root), "--cvec", "add.gguf", "--cvec-start", "-4"],
                    ["--model-dir", str(self.root), "--cvec", "add.gguf", "--cvec-gate", "bogus"],
                    ["--model-dir", str(self.root), "--cvec", "add.gguf", "--cvec-deadline", "xyz"],
                    ["--model-dir", str(self.root), "--lora"],
                    ["--model-dir", str(self.root), "--lora", "a.lora.gguf:1e-400"],
                    ["--model-dir", str(self.root), "--gpus", "2", "--lora", "a.lora.gguf"]):
            with self.assertRaises(cli.ProfileError) as ctx:
                cli._validate_glimmer_sm86_args(list(bad))
            self.assertEqual(ctx.exception.exit_code, 2, bad)

    def test_cvec_scale_explicit_roundtrip_and_zero_and_unity(self):
        omitted = parse(["--cvec", "a.gguf"])[0]
        self.assertFalse(omitted.cvec[0].scale_explicit)
        self.assertEqual(omitted.to_argv(), ["--cvec", at("a.gguf")])
        env_omitted = omitted.to_env(legacy=False)
        self.assertNotIn("TUNDRA_CVEC_SCALE_FLAG", env_omitted)
        self.assertFalse(parse([], env_omitted)[0].cvec[0].scale_explicit)

        unity = parse(["--cvec", "a.gguf", "--cvec-scale", "1.0"])[0]
        self.assertTrue(unity.cvec[0].scale_explicit)
        self.assertEqual(unity.cvec[0].scale, 1.0)
        self.assertEqual(unity.to_argv(), ["--cvec", f"{at('a.gguf')}:1.0"])
        env_unity = unity.to_env(legacy=False)
        self.assertEqual(env_unity.get("TUNDRA_CVEC_SCALE_FLAG"), "1")
        rt_unity = parse([], env_unity)[0]
        self.assertTrue(rt_unity.cvec[0].scale_explicit)
        self.assertEqual(rt_unity.cvec[0].scale, 1.0)

        zero = parse(["--cvec", "a.gguf", "--cvec-scale", "0"])[0]
        self.assertTrue(zero.cvec[0].scale_explicit)
        self.assertEqual(zero.cvec[0].scale, 0.0)
        self.assertEqual(zero.to_argv(), ["--cvec", f"{at('a.gguf')}:0.0"])
        rt_zero = parse([], zero.to_env(legacy=False))[0]
        self.assertTrue(rt_zero.cvec[0].scale_explicit)
        self.assertEqual(rt_zero.cvec[0].scale, 0.0)

        suf = parse(["--cvec", "a.gguf:1.0"])[0]
        self.assertTrue(suf.cvec[0].scale_explicit)
        self.assertTrue(parse([], suf.to_env(legacy=False))[0].cvec[0].scale_explicit)

    def test_lora_scale_underflow_rejected_while_explicit_zero_works(self):
        for zero_spec in ("a.gguf:0", "a.gguf:0.0", "a.gguf:-0.0", "a.gguf:0e-400"):
            z = parse(["--lora", zero_spec])[0]
            self.assertEqual(z.lora[0].scale, 0.0, zero_spec)
            self.assertTrue(z.lora[0].scale_explicit, zero_spec)
        for bad in ("a.gguf:1e-50", "a.gguf:-1e-50", "a.gguf:1e-400", "a.gguf:-1e-400"):
            with self.assertRaises(mf.ModularFlagError) as ctx:
                parse(["--lora", bad])
            self.assertEqual(ctx.exception.exit_code, 2, bad)
            self.assertIn("underflows 32-bit float", str(ctx.exception), bad)

    def test_lora_stale_scale_flag_preserves_scales_and_cli_priority(self):
        for mask in ("0", "0;1", "0;0;0"):
            for lvar, fvar in (("TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG"),
                               ("STRATA_LORA", "STRATA_LORA_SCALE_FLAG"),
                               ("TUNDRA_LORA", "STRATA_LORA_SCALE_FLAG")):
                env = {lvar: "z.gguf:0;h.gguf:0.5;n.gguf:-1;u.gguf:1.0", fvar: mask}
                cfg = parse([], env)[0]
                av = cfg.to_argv()
                lora_args = [av[i + 1] for i in range(0, len(av), 2) if av[i] == "--lora"]
                second = [mf.parse_lora(x) for x in lora_args]
                self.assertEqual([(s.path, s.scale) for s in second[:3]],
                                 [(at("z.gguf"), 0.0), (at("h.gguf"), 0.5), (at("n.gguf"), -1.0)])
                self.assertEqual(second[3].scale, 1.0)

                cli_cfg = parse(["--lora", "override.gguf:0"], env)[0]
                cli_av = cli_cfg.to_argv()
                self.assertEqual(cli_av, ["--lora", f"{at('override.gguf')}:0.0"])
                reparsed = mf.parse_lora(cli_av[1])
                self.assertEqual((reparsed.path, reparsed.scale, reparsed.scale_explicit),
                                 (at("override.gguf"), 0.0, True))

    def test_lora_non_ascii_scale_digits_rejected_while_unicode_paths_work(self):
        # Unicode characters (including fullwidth digits) in the file path itself remain allowed.
        for uni_path, suffix, exp_scale, exp_explicit in (
            ("модель_日本語_１.lora.gguf", "", 1.0, False),
            ("модель_日本語_１.lora.gguf", ":0.5", 0.5, True),
            ("модель_日本語_１.lora.gguf", ":0", 0.0, True),
            ("модель_日本語_１.lora.gguf", ":-0.0", 0.0, True),
            ("модель_日本語_１.lora.gguf", ":0e-400", 0.0, True),
        ):
            direct = mf.parse_lora(uni_path + suffix)
            self.assertEqual((direct.path, direct.scale, direct.scale_explicit),
                             (uni_path, exp_scale, exp_explicit))
            via_cli = parse(["--lora", uni_path + suffix])[0].lora[0]
            self.assertEqual((via_cli.scale, via_cli.scale_explicit), (exp_scale, exp_explicit))
            via_env = parse([], {"TUNDRA_LORA": uni_path + suffix})[0].lora[0]
            self.assertEqual((via_env.scale, via_env.scale_explicit), (exp_scale, exp_explicit))

        # Fullwidth and Arabic-Indic digits in the numeric scale suffix must fail closed on both CLI and env.
        for bad_scale in ("１.５", "０", "١", "-١.٥", "١e-400", "1e-٤٠٠"):
            spec = f"x.lora.gguf:{bad_scale}"
            with self.assertRaises(ValueError, msg=spec):
                mf.parse_lora(spec)
            with self.assertRaises(mf.ModularFlagError, msg=spec) as cli_exc:
                parse(["--lora", spec])
            self.assertEqual(cli_exc.exception.exit_code, 2)
            for env_key in ("TUNDRA_LORA", "STRATA_LORA"):
                with self.assertRaises(mf.ModularFlagError, msg=f"{env_key}={spec}") as env_exc:
                    parse([], {env_key: spec})
                self.assertEqual(env_exc.exception.exit_code, 2)


if __name__ == "__main__":
    unittest.main()
