# SPDX-License-Identifier: MIT
"""Unit and mock-engine HTTP tests for per-request `lora_scales` and KV/prefix-cache isolation.

    python -m pytest terminal/serve/test_lora_scales.py -v
"""
from __future__ import annotations

import http.client
import io
import json
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import ChatTemplate
from serve.replicas import ReplicaEngine
from serve.server import (
    LORA_EXPLICIT_KEY,
    LORA_FORCE_SEND_KEY,
    LORA_RESOLVED_KEY,
    LORA_SIGNATURE_KEY,
    ByteTokenizer,
    LoraCompatibilityError,
    MockEngine,
    Service,
    StrataEngine,
    canonical_lora_adapter_name,
    check_request_sampling,
    effective_lora_key,
    engine_dynamic_lora_adapters,
    lora_adapter_signature,
    parse_lora_adapters_info,
    resolve_lora_scales,
    serve,
)

ROOT = Path(__file__).resolve().parent.parent


class LoraScalesUnitTests(unittest.TestCase):
    def test_canonical_name_and_info_parsing(self):
        self.assertEqual(canonical_lora_adapter_name("/tmp/style.lora.gguf"), "style")
        self.assertEqual(canonical_lora_adapter_name("C:\\adapters\\code.GGUF"), "code")
        self.assertEqual(canonical_lora_adapter_name("plain"), "plain")

        parsed = parse_lora_adapters_info("alpha:1,beta%20two:0.5,gamma:0")
        self.assertEqual(
            [(a["name"], a["default_scale"]) for a in parsed],
            [("alpha", 1.0), ("beta two", 0.5), ("gamma", 0.0)],
        )

    def test_check_request_sampling_strict_ascii_validation(self):
        req_list = {"lora_scales": [1, "0.5", "-0.25", "0", "-0.0", "1e-3"]}
        check_request_sampling(req_list)
        self.assertEqual(req_list["lora_scales"], [1.0, 0.5, -0.25, 0.0, 0.0, 0.001])

        req_dict = {"lora_scales": {"alpha": "0.75", "1": 0}}
        check_request_sampling(req_dict)
        self.assertEqual(req_dict["lora_scales"], {"alpha": 0.75, "1": 0.0})

        # Absent / None has zero effect.
        req_none = {"temperature": 0.7}
        check_request_sampling(req_none)
        self.assertNotIn("lora_scales", req_none)

        bad_inputs = [
            1.0,
            "1.0",
            True,
            [True],
            [False],
            [float("nan")],
            [float("inf")],
            [float("-inf")],
            [1e39],
            [1e-50],
            [10**400],
            [-(10**400)],
            ["1e400"],
            ["-1e400"],
            ["nan"],
            ["inf"],
            ["-inf"],
            ["1e-50"],
            ["1_0"],
            ["\uff11.0"],          # fullwidth Unicode digit
            ["\u0661"],            # Arabic-Indic digit
            [""],
            ["abc"],
            {"": 1.0},
            {"  ": 1.0},
            {"bad\nkey": 1.0},
            {"alpha": True},
            {"alpha": "nan"},
            {"alpha": "\uff10"},
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    check_request_sampling({"lora_scales": bad})
                self.assertIn("lora_scales", str(ctx.exception))

    def test_resolve_lora_scales_names_indices_and_ambiguity(self):
        adapters = [
            {"name": "alpha", "default_scale": 1.0, "aliases": ("alpha", "alpha.lora.gguf")},
            {"name": "beta", "default_scale": 0.5, "aliases": ("beta", "beta.lora.gguf")},
        ]
        # Omitted -> defaults, explicit=False.
        self.assertEqual(resolve_lora_scales(None, adapters), ((1.0, 0.5), False))
        self.assertEqual(resolve_lora_scales(None, []), (None, False))

        # List override.
        self.assertEqual(resolve_lora_scales([0.0, 1.25], adapters), ((0.0, 1.25), True))
        # Dict partial override keeps defaults for unspecified adapters.
        self.assertEqual(resolve_lora_scales({"beta": 0.0}, adapters), ((1.0, 0.0), True))
        self.assertEqual(resolve_lora_scales({"alpha.lora.gguf": 0.25, "1": -0.5}, adapters), ((0.25, -0.5), True))
        self.assertEqual(resolve_lora_scales({}, adapters), ((1.0, 0.5), True))

        # Error cases -> ValueError starting with lora_scales:.
        for raw in (
            [1.0],
            [1.0, 0.5, 0.25],
            [],
            {"unknown": 1.0},
            {"2": 1.0},
            {"-1": 1.0},
            {"\uff10": 1.0},           # non-ASCII index rejected as unknown
            {"alpha": 0.5, "0": 1.0},  # duplicate override for slot 0
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    resolve_lora_scales(raw, adapters)
                self.assertTrue(str(ctx.exception).startswith("lora_scales:"), str(ctx.exception))

        # No adapters loaded refuses any lora_scales.
        with self.assertRaises(ValueError) as ctx:
            resolve_lora_scales([1.0], [])
        self.assertTrue(str(ctx.exception).startswith("lora_scales:"))

        # Ambiguous adapter basenames require positional index or list.
        dup = [
            {"name": "same", "default_scale": 1.0, "aliases": ("same",)},
            {"name": "same", "default_scale": 0.5, "aliases": ("same",)},
        ]
        with self.assertRaises(ValueError) as ctx:
            resolve_lora_scales({"same": 0.25}, dup)
        self.assertIn("ambiguous", str(ctx.exception))
        self.assertEqual(resolve_lora_scales({"0": 0.0, "1": 0.75}, dup), ((0.0, 0.75), True))
        self.assertEqual(resolve_lora_scales([0.0, 0.75], dup), ((0.0, 0.75), True))

    def test_sampling_keys_emission_by_engine(self):
        # Default (not explicit, not force-sent) emits nothing.
        base = {LORA_RESOLVED_KEY: (1.0, 0.5)}
        self.assertEqual(StrataEngine.sampling_keys(base), "")
        self.assertEqual(StrataEngine.sampling_keys(base, nemochonk=True), "")
        self.assertEqual(StrataEngine.sampling_keys(base, muse=True), "")

        explicit = {LORA_RESOLVED_KEY: (0.0, 0.75), LORA_EXPLICIT_KEY: True}
        for kw in ({}, {"nemochonk": True}, {"muse": True}, {"hy4": True}):
            with self.subTest(kw=kw):
                keys = StrataEngine.sampling_keys(explicit, **kw)
                self.assertIn("lora_scales=0.0,0.75", keys)

        # Split and Ling32 must never receive unfamiliar lora_scales GEN keys.
        for kw in ({"split": True}, {"ling32": True}):
            with self.subTest(stripped=kw):
                self.assertNotIn("lora_scales", StrataEngine.sampling_keys(explicit, **kw))

        # Force-send restores defaults on GEN line when switching back from an override.
        restored = {LORA_RESOLVED_KEY: (1.0, 0.5), LORA_FORCE_SEND_KEY: True}
        self.assertIn("lora_scales=1.0,0.5", StrataEngine.sampling_keys(restored, nemochonk=True))


class StrataEngineLoraCacheIsolationTests(unittest.TestCase):
    def _make_stub_engine(self, *, batch: int = 0):
        eng = object.__new__(StrataEngine)
        eng.gen = 1
        eng.batch = batch
        eng.dsv41_multi = 0
        eng.dsv41_engine = False
        eng.hy4_engine = False
        eng.inkling_engine = False
        eng.ling32_engine = False
        eng.nemochonk_engine = True
        eng.muse_engine = False
        eng.split_engine = False
        eng.ended = False
        eng.closing = False
        eng.unloaded = False
        eng.silence_s = 0.0
        eng.picture_allow_s = 0.0
        eng.info = {
            "lora_count": 2,
            "lora_adapters": "alpha:1,beta:0.5",
            "lora_dynamic_scales": 1,
        }
        eng.last = {}
        eng._last_solo_lora_key = None
        eng._last_dsv41_lora_key = None
        eng.wlock = threading.Lock()
        eng.lines = queue.Queue()
        eng.sent: list[str] = []

        class FakeStdin:
            def write(self, data):
                eng.sent.append(data.strip())
                eng.lines.put("T 7")
                eng.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0")

            def flush(self):
                pass

        class FakeProc:
            stdin = FakeStdin()

            def poll(self):
                return None

        eng.proc = FakeProc()
        eng.alive = lambda: True
        if batch:
            eng.slot_held = [[] for _ in range(batch)]
            eng.slot_lora_key = [None] * batch
            eng.slot_hold_token = [0] * batch
            eng.slot_prompt = [[] for _ in range(batch)]
            eng.slot_busy = [False] * batch
            eng.slot_used = [0.0] * batch
            eng.slot_order = list(range(batch))
            eng.slot_group = [0] * batch
            eng.slot_groups = 1
            eng.slot_gs = 0
        return eng

    def test_solo_lora_scale_switch_forces_cache_prompt_0_and_restores_defaults(self):
        eng = self._make_stub_engine()
        cancel = threading.Event()
        prompt = [1, 2, 3]

        # 1) Default scale: clean GEN without cache_prompt=0 or lora_scales=.
        list(eng.generate(prompt, 4, {LORA_RESOLVED_KEY: (1.0, 0.5)}, cancel))
        self.assertNotIn("cache_prompt=0", eng.sent[-1])
        self.assertNotIn("lora_scales=", eng.sent[-1])

        # 2) Same default scale again: still allows prefix reuse.
        list(eng.generate(prompt, 4, {LORA_RESOLVED_KEY: (1.0, 0.5)}, cancel))
        self.assertNotIn("cache_prompt=0", eng.sent[-1])
        self.assertNotIn("lora_scales=", eng.sent[-1])

        # 3) Switch to zero-scale override: forces cache_prompt=0 and sends lora_scales=0.0,0.0.
        list(eng.generate(prompt, 4, {LORA_RESOLVED_KEY: (0.0, 0.0), LORA_EXPLICIT_KEY: True}, cancel))
        self.assertIn("cache_prompt=0", eng.sent[-1])
        self.assertIn("lora_scales=0.0,0.0", eng.sent[-1])

        # 4) Repeat same zero-scale override: prefix reuse allowed within matching scale key.
        list(eng.generate(prompt, 4, {LORA_RESOLVED_KEY: (0.0, 0.0), LORA_EXPLICIT_KEY: True}, cancel))
        self.assertNotIn("cache_prompt=0", eng.sent[-1])
        self.assertIn("lora_scales=0.0,0.0", eng.sent[-1])

        # 5) Omit lora_scales -> restores startup defaults (1.0, 0.5) AND forces cache_prompt=0.
        list(eng.generate(prompt, 4, {LORA_RESOLVED_KEY: (1.0, 0.5)}, cancel))
        self.assertIn("cache_prompt=0", eng.sent[-1])
        self.assertIn("lora_scales=1.0,0.5", eng.sent[-1])

    def test_strata_engine_rejects_mismatched_or_static_lora_before_stdin_write(self):
        eng = self._make_stub_engine()
        cancel = threading.Event()
        sig = (("alpha", 1.0), ("beta", 0.5))
        req = {
            LORA_RESOLVED_KEY: (0.25, 0.5),
            LORA_EXPLICIT_KEY: True,
            LORA_SIGNATURE_KEY: sig,
        }
        # Reversed order on worker must fail before any GEN line is written.
        eng.info["lora_adapters"] = "beta:0.5,alpha:1"
        with self.assertRaises(LoraCompatibilityError):
            list(eng.generate([1, 2, 3], 4, req, cancel))
        self.assertEqual(eng.sent, [])

        # Missing dynamic capability bit must fail before any GEN line is written.
        eng.info = {"lora_count": 2, "lora_adapters": "alpha:1,beta:0.5"}
        with self.assertRaises(LoraCompatibilityError):
            list(eng.generate([1, 2, 3], 4, req, cancel))
        self.assertEqual(eng.sent, [])

    def test_strata_engine_restart_drops_stale_lora_capability_metadata(self):
        eng = self._make_stub_engine()
        eng.spawn = ()
        eng.starting = False
        eng.close = lambda: None

        def fake_init(*_args):
            eng.info = {"engine_kind": "qwen4"}
            eng.ended = False

        with mock.patch.object(StrataEngine, "__init__", side_effect=fake_init):
            eng.restart(tries=1)
        self.assertNotIn("lora_dynamic_scales", eng.info)
        self.assertNotIn("lora_adapters", eng.info)
        self.assertNotIn("lora_adapters_list", eng.info)
        self.assertNotIn("lora_count", eng.info)
        self.assertEqual(engine_dynamic_lora_adapters(eng), ([], False))

    def test_batched_slot_prefix_isolated_by_lora_key(self):
        eng = self._make_stub_engine(batch=2)
        eng.slot_held[0] = [10, 20, 30, 40]
        eng.slot_lora_key[0] = (1.0, 0.5)
        eng.slot_held[1] = [10, 20, 30, 40]
        eng.slot_lora_key[1] = (0.0, 0.0)
        prompt = [10, 20, 30, 40, 50]

        self.assertEqual(eng._slot_prefix(0, prompt, {}, lora_key=(1.0, 0.5)), 4)
        self.assertEqual(eng._slot_prefix(0, prompt, {}, lora_key=(0.0, 0.0)), 0)
        self.assertEqual(eng._slot_prefix(1, prompt, {}, lora_key=(0.0, 0.0)), 4)
        self.assertEqual(eng._slot_prefix(1, prompt, {}, lora_key=(1.0, 0.5)), 0)
        self.assertEqual(eng.pick_slot(prompt, lora_key=(1.0, 0.5)), 0)
        self.assertEqual(eng.pick_slot(prompt, lora_key=(0.0, 0.0)), 1)


class LoraScalesHttpIntegration(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(
            self.tok,
            "Hello.",
            max_context=4096,
            lora_adapters=[("alpha", 1.0), ("beta", 0.5)],
        )
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_defaults_and_overrides_on_all_routes(self):
        # 1) Omitted lora_scales uses startup defaults (1.0, 0.5) with explicit flag unset.
        code, out = self.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        self.assertEqual(code, 200, out)
        seen0 = self.engine.seen_sampling[-1]
        self.assertEqual(effective_lora_key(seen0), (1.0, 0.5))
        self.assertFalse(seen0.get(LORA_EXPLICIT_KEY, False))

        # 2) Per-request overrides across all 4 routes (dict and list, zero-scale parity included).
        cases = (
            (
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "lora_scales": {"alpha": 0.0}},
                (0.0, 0.5),
            ),
            (
                "/v1/completions",
                {"prompt": "hi", "max_tokens": 8, "lora_scales": [0.0, 0.0]},
                (0.0, 0.0),
            ),
            (
                "/v1/responses",
                {"model": "m", "input": "hi", "store": False, "max_output_tokens": 8, "lora_scales": {"1": 1.25}},
                (1.0, 1.25),
            ),
            (
                "/v1/messages",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "lora_scales": [0.25, "0"]},
                (0.25, 0.0),
            ),
        )
        for path, body, expected in cases:
            with self.subTest(path=path):
                code, out = self.post(path, body)
                self.assertEqual(code, 200, out)
                seen = self.engine.seen_sampling[-1]
                self.assertEqual(effective_lora_key(seen), expected)
                self.assertTrue(seen.get(LORA_EXPLICIT_KEY))

    def test_prefix_cache_isolation_across_lora_scales(self):
        base_req = {"messages": [{"role": "user", "content": "same prompt for cache test"}], "max_tokens": 8}

        # First call with default scales (1.0, 0.5) -> cache miss.
        code, _ = self.post("/v1/chat/completions", base_req)
        self.assertEqual(code, 200)
        self.assertFalse(self.engine.last_prefix_hit)
        key_default = self.engine.last_prefix_cache_key

        # Second call with identical prompt & default scales -> cache hit.
        code, _ = self.post("/v1/chat/completions", base_req)
        self.assertEqual(code, 200)
        self.assertTrue(self.engine.last_prefix_hit)
        self.assertEqual(self.engine.last_prefix_cache_key, key_default)

        # Third call with zero scales [0.0, 0.0] -> MUST NOT reuse default cache (miss!).
        code, _ = self.post("/v1/chat/completions", {**base_req, "lora_scales": [0.0, 0.0]})
        self.assertEqual(code, 200)
        self.assertFalse(self.engine.last_prefix_hit)
        key_zero = self.engine.last_prefix_cache_key
        self.assertNotEqual(key_zero, key_default)

        # Fourth call with identical zero scales {"alpha": 0, "beta": 0} -> cache hit on zero-scale entry.
        code, _ = self.post("/v1/chat/completions", {**base_req, "lora_scales": {"alpha": 0, "beta": 0}})
        self.assertEqual(code, 200)
        self.assertTrue(self.engine.last_prefix_hit)
        self.assertEqual(self.engine.last_prefix_cache_key, key_zero)

        # Fifth call with partial override {"alpha": 0.25} -> isolated miss!
        code, _ = self.post("/v1/chat/completions", {**base_req, "lora_scales": {"alpha": 0.25}})
        self.assertEqual(code, 200)
        self.assertFalse(self.engine.last_prefix_hit)
        self.assertNotIn(self.engine.last_prefix_cache_key, (key_default, key_zero))

        # Sixth call omitting lora_scales -> hits default cache again, NOT the 0.25 or zero cache.
        code, _ = self.post("/v1/chat/completions", base_req)
        self.assertEqual(code, 200)
        self.assertTrue(self.engine.last_prefix_hit)
        self.assertEqual(self.engine.last_prefix_cache_key, key_default)

    def test_invalid_lora_scales_return_http_400_across_routes(self):
        invalid_payloads = [
            {"unknown_adapter": 1.0},
            {"5": 1.0},
            {"-1": 1.0},
            [1.0],
            [1.0, 0.5, 0.25],
            [],
            "1.0",
            {"alpha": True},
            {"alpha": "nan"},
            {"alpha": "inf"},
            {"alpha": "1e-50"},
            {"alpha": "\uff11.0"},
            {"alpha": 0.5, "0": 1.0},
            [10**400, 0.5],
            [-(10**400), 0.5],
            {"alpha": 10**400},
        ]
        routes = (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ("/v1/completions", {"prompt": "hi", "max_tokens": 8}),
            ("/v1/responses", {"model": "m", "input": "hi", "store": False, "max_output_tokens": 8}),
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
        )
        with mock.patch("builtins.print"):
            for path, base in routes:
                for bad in invalid_payloads:
                    with self.subTest(path=path, bad=bad):
                        code, out = self.post(path, {**base, "lora_scales": bad})
                        self.assertEqual(code, 400, (path, bad, out))
                        self.assertIn("lora_scales", json.dumps(out))

    def test_spoofed_internal_lora_keys_are_ignored(self):
        code, out = self.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                LORA_RESOLVED_KEY: [99.0, 99.0],
                LORA_EXPLICIT_KEY: True,
                LORA_FORCE_SEND_KEY: True,
                LORA_SIGNATURE_KEY: [["spoof", 9.0]],
            },
        )
        self.assertEqual(code, 200, out)
        seen = self.engine.seen_sampling[-1]
        self.assertEqual(effective_lora_key(seen), (1.0, 0.5))
        self.assertEqual(seen.get(LORA_SIGNATURE_KEY), (("alpha", 1.0), ("beta", 0.5)))
        self.assertFalse(seen.get(LORA_EXPLICIT_KEY, False))
        self.assertFalse(seen.get(LORA_FORCE_SEND_KEY, False))

    def test_no_loaded_adapters_omitted_succeeds_and_override_returns_400(self):
        self.engine.info.clear()
        code, out = self.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        self.assertEqual(code, 200, out)
        self.assertIsNone(effective_lora_key(self.engine.seen_sampling[-1]))

        with mock.patch("builtins.print"):
            code2, out2 = self.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "lora_scales": [1.0]},
            )
        self.assertEqual(code2, 400, out2)
        self.assertIn("lora_scales", json.dumps(out2))

    def test_real_info_handshake_roundtrip_nano_and_dsv41(self):
        cases = (
            (
                "dsv41",
                "INFO lora_count=2 lora_adapters=dsdense:0,dsmoe:0.25 lora_dynamic_scales=1",
                "dsdense",
                (0.0, 0.25),
                (1.0, 0.25),
            ),
            (
                "nemochonk",
                "INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=2 blocks=40 "
                "vocab=262144 chunk=256 vram_experts=4096/14336 expert_slots=4096 experts=14336 "
                "expert_cache_mib=1024 mtp=0 images=0 lora_count=2 "
                "lora_adapters=ncdense:0,ncmoe:0.25 lora_dynamic_scales=1",
                "ncdense",
                (0.0, 0.25),
                (1.0, 0.25),
            ),
        )
        for kind, info_line, first_name, def_scales, one_scales in cases:
            with self.subTest(kind=kind):
                stub = object.__new__(StrataEngine)
                stub.info = {}
                stub._update_info(info_line)
                adapters, dyn_ok = engine_dynamic_lora_adapters(stub)
                self.assertTrue(dyn_ok)
                self.assertEqual(
                    [(a["name"], a["default_scale"]) for a in adapters],
                    [(first_name, def_scales[0]), (adapters[1]["name"], def_scales[1])],
                )
                # Replay the exact parsed INFO dict into the HTTP service fixture across /v1/messages & /v1/chat/completions.
                self.engine.info.clear()
                self.engine.info.update(stub.info)
                for path, base in (
                    ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                ):
                    code, out = self.post(path, {**base, "lora_scales": {first_name: 1}})
                    self.assertEqual(code, 200, out)
                    self.assertEqual(effective_lora_key(self.engine.seen_sampling[-1]), one_scales)

                    code, out = self.post(path, {**base, "lora_scales": {"0": 1}})
                    self.assertEqual(code, 200, out)
                    self.assertEqual(effective_lora_key(self.engine.seen_sampling[-1]), one_scales)

                    code, out = self.post(path, {**base, "lora_scales": [0.2, 0.5]})
                    self.assertEqual(code, 200, out)
                    self.assertEqual(effective_lora_key(self.engine.seen_sampling[-1]), (0.2, 0.5))

                    # Omission restores exact advertised defaults (0.0, 0.25), NOT (1.0, 1.0).
                    code, out = self.post(path, base)
                    self.assertEqual(code, 200, out)
                    self.assertEqual(effective_lora_key(self.engine.seen_sampling[-1]), def_scales)
                    self.assertFalse(self.engine.seen_sampling[-1].get(LORA_EXPLICIT_KEY, False))

    def test_static_lora_argv_without_info_capability_rejects_dynamic_scales(self):
        # Simulate a static-only worker (e.g. Qwen4/Flash-Next launched with --lora) whose INFO lacks lora_dynamic_scales=1.
        static_worker = StrataEngine.__new__(StrataEngine)
        static_worker.args = ["--lora", "/tmp/a.gguf:0.5", "--lora", "/tmp/b.gguf:0.25"]
        static_worker.info = {"engine_kind": "qwen4"}
        static_worker.alive = lambda: True
        adapters, dyn_ok = engine_dynamic_lora_adapters(static_worker)
        self.assertFalse(dyn_ok)
        self.assertEqual(adapters, [])

        # Also test via HTTP with MockEngine explicitly cleared of INFO + given static --lora args.
        self.engine.info.clear()
        self.engine.args = ["--lora", "/tmp/a.gguf:0.5", "--lora", "/tmp/b.gguf:0.25"]
        # Omission continues working normally with zero lora_scales key.
        code, out = self.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        self.assertEqual(code, 200, out)
        self.assertIsNone(effective_lora_key(self.engine.seen_sampling[-1]))

        # Explicit lora_scales MUST return HTTP 400 (never silently accepted/ignored).
        with mock.patch("builtins.print"):
            code2, out2 = self.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "lora_scales": [0.2, 0.5]},
            )
        self.assertEqual(code2, 400, out2)
        self.assertIn("lora_scales", json.dumps(out2))

    def test_mixed_replica_pool_requires_dynamic_capability_on_all_living_replicas(self):
        dyn_worker = MockEngine(self.tok, "ok", lora_adapters=[("alpha", 1.0), ("beta", 0.5)])
        dyn_worker.alive = lambda: True
        static_worker = StrataEngine.__new__(StrataEngine)
        static_worker.args = ["--lora", "/tmp/alpha.gguf:1.0", "--lora", "/tmp/beta.gguf:0.5"]
        static_worker.info = {"engine_kind": "qwen4"}
        static_worker.alive = lambda: True

        mixed_pool = ReplicaEngine.__new__(ReplicaEngine)
        mixed_pool.engines = [dyn_worker, static_worker]
        adapters, dyn_ok = engine_dynamic_lora_adapters(mixed_pool)
        self.assertFalse(dyn_ok)
        self.assertEqual(adapters, [])
        self.assertEqual(mixed_pool.info.get("lora_dynamic_scales"), 0)

        # Homogeneous pool with all living replicas advertising identical dynamic adapters succeeds.
        dyn_worker2 = MockEngine(self.tok, "ok", lora_adapters=[("alpha", 1.0), ("beta", 0.5)])
        dyn_worker2.alive = lambda: True
        homog_pool = ReplicaEngine.__new__(ReplicaEngine)
        homog_pool.engines = [dyn_worker, dyn_worker2]
        adapters2, dyn_ok2 = engine_dynamic_lora_adapters(homog_pool)
        self.assertTrue(dyn_ok2)
        self.assertEqual([a["name"] for a in adapters2], ["alpha", "beta"])
        self.assertEqual(homog_pool.info.get("lora_dynamic_scales"), 1)

        # Mismatched adapter defaults across replicas must fail closed and align ReplicaEngine.info.
        dyn_worker_diff = MockEngine(self.tok, "ok", lora_adapters=[("alpha", 0.0), ("beta", 0.5)])
        dyn_worker_diff.alive = lambda: True
        mismatch_pool = ReplicaEngine.__new__(ReplicaEngine)
        mismatch_pool.engines = [dyn_worker, dyn_worker_diff]
        adapters3, dyn_ok3 = engine_dynamic_lora_adapters(mismatch_pool)
        self.assertFalse(dyn_ok3)
        self.assertEqual(adapters3, [])
        self.assertEqual(mismatch_pool.info.get("lora_dynamic_scales"), 0)
        self.assertNotIn("lora_adapters", mismatch_pool.info)
        self.assertNotIn("lora_adapters_list", mismatch_pool.info)
        self.assertNotIn("lora_count", mismatch_pool.info)

        # Mismatched adapter order across replicas must also report lora_dynamic_scales=0 in info.
        dyn_worker_rev = MockEngine(self.tok, "ok", lora_adapters=[("beta", 0.5), ("alpha", 1.0)])
        dyn_worker_rev.alive = lambda: True
        rev_pool = ReplicaEngine.__new__(ReplicaEngine)
        rev_pool.engines = [dyn_worker, dyn_worker_rev]
        self.assertEqual(engine_dynamic_lora_adapters(rev_pool), ([], False))
        self.assertEqual(rev_pool.info.get("lora_dynamic_scales"), 0)
        self.assertNotIn("lora_adapters", rev_pool.info)
        self.assertNotIn("lora_adapters_list", rev_pool.info)

        # Dead replica 0 + living dynamic replica 1 advertises living replica 1's metadata cleanly.
        dead_worker = MockEngine(self.tok, "ok")
        dead_worker.alive = lambda: False
        partial_pool = ReplicaEngine.__new__(ReplicaEngine)
        partial_pool.engines = [dead_worker, dyn_worker]
        self.assertEqual(partial_pool.info.get("lora_dynamic_scales"), 1)
        self.assertEqual(partial_pool.info.get("lora_count"), 2)
        self.assertEqual(
            lora_adapter_signature(partial_pool.info.get("lora_adapters_list")),
            (("alpha", 1.0), ("beta", 0.5)),
        )

    def test_mock_engine_without_dynamic_capability_bit_matches_strata_engine(self):
        # Removing lora_dynamic_scales while keeping adapter metadata must reject dynamic lora_scales on MockEngine too.
        self.engine.info.pop("lora_dynamic_scales", None)
        self.assertEqual(engine_dynamic_lora_adapters(self.engine), ([], False))
        with mock.patch("builtins.print"):
            code, out = self.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "lora_scales": {"alpha": 0.25}},
            )
        self.assertEqual(code, 400, out)
        self.assertIn("lora_scales", json.dumps(out))


class ReplicaLoraRecoveryTests(unittest.TestCase):
    def _make_worker(self, text: str, *, lora_adapters: list | None = None, alive: bool = True, dynamic: bool = True):
        eng = MockEngine(self.tok, text, max_context=4096, lora_adapters=lora_adapters)
        if not dynamic:
            eng.info.pop("lora_dynamic_scales", None)
        eng.last = {}
        eng.gen = 1
        eng.batch = 0
        eng.can_hold_token = False
        eng._is_alive = alive
        eng.alive = lambda: eng._is_alive
        eng.restart = lambda tries=1: None
        eng.close = lambda: None
        return eng

    def setUp(self):
        self.tok = ByteTokenizer()

    def _serve_pool(self, pool):
        svc = Service(pool, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]

        def post(path, body):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            try:
                c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, json.loads(r.read() or b"{}")
            finally:
                c.close()

        return svc, httpd, post

    def test_recovery_excludes_mismatched_order_and_static_worker_on_http_routes(self):
        route_cases = (
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
        )
        for kind in ("reversed_order", "static_worker"):
            for path, base in route_cases:
                with self.subTest(kind=kind, path=path):
                    worker_a = self._make_worker("from-a", lora_adapters=[("alpha", 1.0), ("beta", 0.5)], alive=True)
                    if kind == "reversed_order":
                        worker_b = self._make_worker("from-b", lora_adapters=[("beta", 0.5), ("alpha", 1.0)], alive=False)
                    else:
                        worker_b = self._make_worker("from-b", lora_adapters=None, alive=False, dynamic=False)
                        worker_b.args = ["--lora", "/tmp/alpha.gguf:1.0", "--lora", "/tmp/beta.gguf:0.5"]
                        worker_b.info = {"engine_kind": "qwen4"}
                    pool = ReplicaEngine([worker_a, worker_b])
                    pool.heal = lambda: None
                    # Make compatible worker_a look busier so ordinary cost routing would pick newly-ready worker_b.
                    pool.inflight[0] = 1
                    orig_route = pool.route
                    flipped = {"done": False}

                    def route_with_recovery(ids, *, lora_sampling=None):
                        if not flipped["done"]:
                            flipped["done"] = True
                            worker_b._is_alive = True
                        return orig_route(ids, lora_sampling=lora_sampling)

                    pool.route = route_with_recovery
                    _svc, httpd, post = self._serve_pool(pool)
                    try:
                        code, out = post(path, {**base, "lora_scales": {"alpha": 0.25}})
                        self.assertEqual(code, 200, out)
                        self.assertEqual(len(worker_b.seen_sampling), 0)
                        self.assertEqual(len(worker_a.seen_sampling), 1)
                        self.assertEqual(effective_lora_key(worker_a.seen_sampling[0]), (0.25, 0.5))

                        # Next identical request sees mismatched/static living pool at validation and returns 400.
                        with mock.patch("builtins.print"):
                            code2, out2 = post(path, {**base, "lora_scales": {"alpha": 0.25}})
                        self.assertEqual(code2, 400, out2)
                        self.assertIn("lora_scales", json.dumps(out2))
                        self.assertEqual(len(worker_b.seen_sampling), 0)
                    finally:
                        httpd.shutdown()
                        httpd.server_close()

    def test_recovery_rejects_with_http_400_when_only_incompatible_worker_remains(self):
        routes = (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ("/v1/completions", {"prompt": "hi", "max_tokens": 8}),
            ("/v1/responses", {"model": "m", "input": "hi", "store": False, "max_output_tokens": 8}),
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
        )
        for path, base in routes:
            with self.subTest(path=path):
                worker_a = self._make_worker("from-a", lora_adapters=[("alpha", 1.0), ("beta", 0.5)], alive=True)
                worker_b = self._make_worker("from-b", lora_adapters=[("beta", 0.5), ("alpha", 1.0)], alive=False)
                pool = ReplicaEngine([worker_a, worker_b])
                pool.heal = lambda: None
                orig_route = pool.route

                def swap_before_route(ids, *, lora_sampling=None):
                    worker_a._is_alive = False
                    worker_b._is_alive = True
                    return orig_route(ids, lora_sampling=lora_sampling)

                pool.route = swap_before_route
                _svc, httpd, post = self._serve_pool(pool)
                try:
                    with mock.patch("builtins.print"):
                        code, out = post(path, {**base, "lora_scales": {"alpha": 0.25}})
                    self.assertEqual(code, 400, (path, out))
                    self.assertIn("lora_scales", json.dumps(out))
                    self.assertEqual(worker_a.seen_sampling, [])
                    self.assertEqual(worker_b.seen_sampling, [])
                    self.assertEqual(pool.inflight, [0, 0])
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_in_place_restart_while_waiting_on_run_lock_rejects_before_gen(self):
        worker_a = self._make_worker("from-a", lora_adapters=[("alpha", 1.0), ("beta", 0.5)], alive=True)
        worker_b = self._make_worker("from-b", lora_adapters=[("alpha", 1.0), ("beta", 0.5)], alive=False)
        pool = ReplicaEngine([worker_a, worker_b])
        pool.heal = lambda: None
        # Hold worker_a's run_lock so the request blocks right after route() selects replica 0.
        pool.run_locks[0].acquire()
        released = threading.Event()

        def mutate_and_release():
            while pool.inflight[0] == 0:
                threading.Event().wait(0.005)
            # Simulate worker_a restarting in-place with reversed adapter order before lock handoff.
            worker_a.gen += 1
            worker_a.info["lora_adapters"] = "beta:0.5,alpha:1"
            worker_a.info["lora_adapters_list"] = [
                {"name": "beta", "default_scale": 0.5, "aliases": ("beta",)},
                {"name": "alpha", "default_scale": 1.0, "aliases": ("alpha",)},
            ]
            pool.run_locks[0].release()
            released.set()

        t = threading.Thread(target=mutate_and_release, daemon=True)
        t.start()
        _svc, httpd, post = self._serve_pool(pool)
        try:
            with mock.patch("builtins.print"):
                code, out = post(
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "lora_scales": {"alpha": 0.25}},
                )
            t.join(timeout=5)
            self.assertTrue(released.is_set())
            self.assertEqual(code, 400, out)
            self.assertIn("lora_scales", json.dumps(out))
            self.assertEqual(worker_a.seen_sampling, [])
            self.assertEqual(pool.inflight, [0, 0])
            self.assertTrue(pool.run_locks[0].acquire(blocking=False))
            pool.run_locks[0].release()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_native_b_before_a_pool_excludes_newly_started_reversed_b(self):
        # Exact Astra [B, A] layout: B is dead during validation and comes up reversed before pool.generate().
        worker_b = self._make_worker("moe-only", lora_adapters=[("dsmoe", 0.0), ("dsdense", 0.0)], alive=False)
        worker_a = self._make_worker("dense-only", lora_adapters=[("dsdense", 0.0), ("dsmoe", 0.0)], alive=True)
        pool = ReplicaEngine([worker_b, worker_a])
        pool.heal = lambda: None
        svc = Service(pool, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

        req = {"lora_scales": {"dsdense": 1}}
        svc.validate_lora_request(req)
        self.assertEqual(effective_lora_key(req), (1.0, 0.0))
        self.assertEqual(req.get(LORA_SIGNATURE_KEY), (("dsdense", 0.0), ("dsmoe", 0.0)))

        # B becomes alive with reverse order before dispatch.
        worker_b._is_alive = True
        self.assertEqual(engine_dynamic_lora_adapters(pool), ([], False))
        self.assertEqual(pool.info.get("lora_dynamic_scales"), 0)

        toks = list(pool.generate([2, 39, 15, 8], 4, req, threading.Event()))
        self.assertTrue(toks)
        self.assertEqual(len(worker_b.seen_sampling), 0)
        self.assertEqual(len(worker_a.seen_sampling), 1)
        self.assertEqual(effective_lora_key(worker_a.seen_sampling[0]), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
