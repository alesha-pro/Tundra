"""Unit tests for Qwen4 GGUF expert-profile preparation in configs/prepare.py."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
TERMINAL = REPO / "terminal"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_family as F


def _load_prepare():
    spec = importlib.util.spec_from_file_location("tundra_configs_prepare", REPO / "configs" / "prepare.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class PrepareQwen4ProfileTests(unittest.TestCase):
    def _make_tree(self, td: Path, name: str, *, profile_bytes: bytes | None = None):
        (td / ("tundra.exe" if os.name == "nt" else "tundra")).write_bytes(b"")
        root = td / "models" / name
        root.mkdir(parents=True)
        (root / "Qwen4-35B-A3B-00001-of-00002.gguf").write_bytes(b"shard1")
        if name == "qwen4":
            (root / "ngram").mkdir()
            (root / "ngram" / "ple.gguf").write_bytes(b"ple")
            (root / "dflash2-q4_0-sel4.pack").write_bytes(b"dflash")
        else:
            (root / "Qwen4-35B-A3B-00002-of-00002.gguf").write_bytes(b"ple")
        if profile_bytes is not None:
            (root / F.GGUF_PROFILE_FILE).write_bytes(profile_bytes)
        return root

    def test_qwen4_migrates_layer_major_profile_and_sets_arch(self):
        mod = _load_prepare()
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str).resolve()
            root = self._make_tree(td, "qwen4", profile_bytes=F._layer_major_profile_bytes())
            with mock.patch.object(mod, "ROOT", td), mock.patch.object(mod.subprocess, "run"):
                cfg = mod.prepare("qwen4")
            self.assertEqual(cfg["arch"], F.ARCH)
            prof = root / F.GGUF_PROFILE_FILE
            self.assertEqual(prof.read_bytes(), bundled)
            idx = cfg["args"].index("--expert-profile")
            self.assertEqual(Path(cfg["args"][idx + 1]), prof)
            self.assertIn("--prefill", cfg["args"])

    def test_qwen4_publishes_calibrated_profile_when_absent(self):
        mod = _load_prepare()
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str).resolve()
            root = self._make_tree(td, "qwen4", profile_bytes=None)
            with mock.patch.object(mod, "ROOT", td), mock.patch.object(mod.subprocess, "run"):
                cfg = mod.prepare("qwen4")
            prof = root / F.GGUF_PROFILE_FILE
            self.assertTrue(prof.is_file())
            self.assertEqual(prof.read_bytes(), bundled)
            self.assertEqual(cfg["arch"], F.ARCH)

    def test_qwen4_preserves_custom_profile(self):
        mod = _load_prepare()
        custom = bytearray(F._uniform_profile_bytes())
        custom[-1] ^= 0x01
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str).resolve()
            root = self._make_tree(td, "qwen4", profile_bytes=bytes(custom))
            with mock.patch.object(mod, "ROOT", td), mock.patch.object(mod.subprocess, "run"):
                mod.prepare("qwen4")
            self.assertEqual((root / F.GGUF_PROFILE_FILE).read_bytes(), bytes(custom))

    def test_ud_sets_arch_and_publishes_calibrated_profile(self):
        mod = _load_prepare()
        bundled = F.CALIBRATED_PROFILE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str).resolve()
            root = self._make_tree(td, "ud", profile_bytes=None)
            with mock.patch.object(mod, "ROOT", td), mock.patch.object(mod.subprocess, "run"):
                cfg = mod.prepare("ud")
            self.assertEqual(cfg["arch"], F.ARCH)
            prof = root / F.GGUF_PROFILE_FILE
            self.assertEqual(prof.read_bytes(), bundled)
            self.assertIn("--expert-profile", cfg["args"])
            self.assertIn("--prefill", cfg["args"])

    def test_canonical_file_wins_over_a_backup(self):
        mod = _load_prepare()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            backup = root / "expert-profile-backup.bin"
            backup.write_bytes(b"my backup")
            prof = root / F.GGUF_PROFILE_FILE
            prof.write_bytes(F._layer_major_profile_bytes())
            self.assertEqual(mod._ensure_qwen4_profile(root), str(prof))
            self.assertEqual(prof.read_bytes(), F.load_calibrated_profile())
            self.assertEqual(backup.read_bytes(), b"my backup")

    def test_alternate_profiles_are_not_overwritten_or_silently_ignored(self):
        mod = _load_prepare()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            one = root / "expert-profile-custom.bin"
            one.write_bytes(b"my ranks")
            self.assertEqual(mod._ensure_qwen4_profile(root), str(one))
            two = root / "expert-profile-backup.bin"
            two.write_bytes(b"other ranks")
            with self.assertRaisesRegex(ValueError, "Multiple expert profiles"):
                mod._ensure_qwen4_profile(root)
            self.assertFalse((root / F.GGUF_PROFILE_FILE).exists())

    def test_release_off_switch_preserves_stock_file(self):
        mod = _load_prepare()
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"TUNDRA_QWEN4_STRP_PROFILE": "0"}):
            root = Path(td)
            prof = root / F.GGUF_PROFILE_FILE
            raw = F._layer_major_profile_bytes()
            prof.write_bytes(raw)
            self.assertEqual(mod._ensure_qwen4_profile(root), str(prof))
            self.assertEqual(prof.read_bytes(), raw)

    def test_ple_io_uses_ram_only_with_room_for_model_table_and_headroom(self):
        mod = _load_prepare()
        model_bytes, table_bytes = 17_214_963_808, 11_520_226_288       # UD-IQ3_XXS shard 1 + IQ4_NL n-gram table
        self.assertEqual(mod.ple_io_for(32, model_bytes, table_bytes), "direct")
        self.assertEqual(mod.ple_io_for(64, model_bytes, table_bytes), "ram")
        self.assertEqual(mod.ple_io_for(32, model_bytes, table_bytes, lite=False), "direct")
        self.assertEqual(mod.ple_io_for(0, 0, 0), "direct")
        self.assertEqual(mod.ple_io_for(32, 0, 0), "ram")

    def test_prepare_writes_ple_io_from_host_ram(self):
        mod = _load_prepare()
        for host_ram, want in ((15.0, "direct"), (20.0, "ram")):
            with self.subTest(host_ram=host_ram), tempfile.TemporaryDirectory() as td_str:
                td = Path(td_str).resolve()
                self._make_tree(td, "qwen4")
                with mock.patch.object(mod, "ROOT", td), mock.patch.object(mod.subprocess, "run"), \
                        mock.patch.object(mod, "_host_ram_gb", lambda: host_ram):
                    cfg = mod.prepare("qwen4")
                self.assertEqual(cfg["args"][cfg["args"].index("--ple-io") + 1], want)

    def test_flash_next_and_coder_do_not_get_qwen4_args_or_files(self):
        mod = _load_prepare()
        for name in ("flash", "coder"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td_str:
                td = Path(td_str).resolve()
                root = self._make_tree(td, name)
                with mock.patch.object(mod, "ROOT", td), mock.patch.object(mod.subprocess, "run") as run:
                    cfg = mod.prepare(name)
                self.assertNotIn("arch", cfg)
                self.assertNotIn("--expert-profile", cfg["args"])
                self.assertNotIn("--prefill", cfg["args"])
                self.assertEqual(cfg["args"][cfg["args"].index("--ple-io") + 1], "direct")
                self.assertFalse((root / F.GGUF_PROFILE_FILE).exists())
                self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
