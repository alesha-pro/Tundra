# SPDX-License-Identifier: MIT
"""Unit tests for dense Muse-Glimmer FROST validator and Full-K CD-GPTAQ scaffold."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools import tundra_frost_glimmer as fg

try:
    import torch as t
except ModuleNotFoundError:
    t = None


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_gguf(
    path: Path,
    *,
    arch: str = "muse-glimmer",
    alignment: int = 32,
    frost_version: int = 1,
    profile: str = "frost3.5",
    method: str = "full_k_cd_gptaq",
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    bad_cb3: bool = False,
) -> None:
    if tensors is None:
        tensors = [
            ("blk.0.ffn_gate.weight", (6656, 19968), fg.FROST3, 0),
            ("blk.0.ffn_up.weight", (6656, 19968), fg.FROST3, 0),
            ("blk.0.ffn_down.weight", (19968, 6656), fg.FROST4, 0),
        ]
    cb3 = np.asarray(fg.ZERO, dtype=np.int8).reshape(-1).copy()
    if bad_cb3:
        cb3[0] = np.int8(-128)
    cb4 = np.asarray(fg.MAG, dtype=np.int8).reshape(-1).copy()

    kvs = [
        _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str(arch),
        _pack_str("general.alignment") + struct.pack("<II", 4, alignment),
        _pack_str("tundra.frost.version") + struct.pack("<II", 4, frost_version),
        _pack_str("tundra.frost.profile") + struct.pack("<I", 8) + _pack_str(profile),
        _pack_str("tundra.frost.method") + struct.pack("<I", 8) + _pack_str(method),
        _pack_str("tundra.frost.codebook3") + struct.pack("<IIQ", 9, 1, 512) + cb3.tobytes(),
        _pack_str("tundra.frost.codebook4") + struct.pack("<IIQ", 9, 1, 256) + cb4.tobytes(),
    ]

    with path.open("wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
        for kv in kvs:
            out.write(kv)
        cur_off = 0
        for name, dims, qtype, extra_off in tensors:
            out.write(_pack_str(name))
            out.write(struct.pack("<I" + "Q" * len(dims) + "I", len(dims), *dims, qtype))
            off = cur_off + extra_off
            out.write(struct.pack("<Q", off))
            sz = fg.frost_dense_bytes(qtype, dims[1], dims[0]) if qtype in (160, 161) and len(dims) >= 2 and dims[0] % 128 == 0 and dims[1] % 16 == 0 else 1024
            cur_off = off + sz
            if alignment > 1:
                cur_off = ((cur_off + alignment - 1) // alignment) * alignment
        pos = out.tell()
        start = ((pos + alignment - 1) // alignment) * alignment if alignment > 1 else pos
        out.seek(start + cur_off - 1)
        out.write(b"\x00")


class DenseFrostValidatorTests(unittest.TestCase):
    def test_pack_decode_roundtrip_boundaries(self):
        rng = np.random.default_rng(1234)
        for bits, zero in [(3, False), (3, True), (4, False)]:
            book = fg.codebook_table(bits, zero=zero)
            n_out, k_in = 32, 256
            max_c = 8 if bits == 3 else 16
            max_t = 32 if bits == 3 else 16
            codes = rng.integers(0, max_c, size=(n_out, k_in), dtype=np.uint8)
            tids = rng.integers(0, max_t, size=(n_out, k_in // 8), dtype=np.uint8)
            # Boundary indices + negative codes
            for col in (0, 7, 8, 31, 32, 63, 64, 127, 128, 255):
                codes[:, col] = np.uint8(max_c - 1 if col % 2 else 0)
            mags = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float16)
            scales = np.empty((n_out, k_in // 128), dtype=np.uint16)
            for r in range(n_out):
                for kt in range(k_in // 128):
                    bits16 = int(mags[(r + kt) % 4].view(np.uint16))
                    if (r + kt) % 2:
                        bits16 |= 0x8000
                    scales[r, kt] = np.uint16(bits16)
            packed = fg.pack_dense_tiles(bits, codes, tids, scales)
            dec_lv, dec_sc = fg.decode_dense_tiles(packed, bits, n_out, k_in, book)

            bank = (scales >> np.uint16(15)).astype(np.int32)
            row_t = tids.astype(np.int32) + np.repeat(bank, 16, axis=1) * max_t
            exp_lv = book.astype(np.int32)[np.repeat(row_t, 8, axis=1), codes.astype(np.int32) & 7]
            if bits == 4:
                exp_lv = np.where((codes & 8) != 0, -exp_lv, exp_lv)
            exp_sc = (scales & np.uint16(0x7FFF)).view(np.float16).astype(np.float32)

            self.assertEqual(int(np.max(np.abs(dec_lv - exp_lv))), 0)
            self.assertTrue(np.array_equal(dec_sc, exp_sc))

    def test_memory_budget_19968(self):
        plan = fg.estimate_full_k_memory(hidden=6656, ffn=19968, chunk_tokens=2048, vram_budget_gib=24.0)
        dn = plan["down"]
        gu = plan["gate_up"]
        # Exact 19968^2 Hessian bytes: 1.4854 GiB FP32, 2.9707 GiB FP64
        self.assertAlmostEqual(dn.hessian_fp32_gib, 19968 * 19968 * 4 / (1 << 30), places=3)
        self.assertAlmostEqual(dn.hessian_fp64_gib, 19968 * 19968 * 8 / (1 << 30), places=3)
        self.assertGreater(dn.saved_by_streaming_c_gib, 0.98)
        self.assertTrue(dn.fits_fp32_on_vram)
        self.assertTrue(dn.fits_fp64_on_vram)
        self.assertEqual(dn.recommended_chol_device, "cuda")
        self.assertLess(gu.stage2_chol_fp32_peak_gib, 4.0)

        # Tight 10 GiB card recommends CPU Cholesky fallback automatically.
        tight = fg.estimate_full_k_memory(hidden=6656, ffn=19968, chunk_tokens=2048, vram_budget_gib=10.0)
        self.assertFalse(tight["down"].fits_fp64_on_vram)
        self.assertEqual(tight["down"].recommended_chol_device, "cpu")

    def test_validate_dense_frost_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.gguf"
            _write_gguf(good)
            info = fg.validate_dense_frost_gguf(good)
            self.assertEqual(info["architecture"], "muse-glimmer")
            self.assertEqual(info["profile"], "frost3.5")
            self.assertEqual(info["frost_tensor_count"], 3)
            self.assertEqual(
                info["frost_bytes"],
                2 * fg.frost_dense_bytes(160, 19968, 6656) + fg.frost_dense_bytes(161, 6656, 19968),
            )

            # Reject Qwen4 MoE expert tensor inside dense Glimmer container.
            bad_moe = root / "bad_moe.gguf"
            _write_gguf(bad_moe, tensors=[("blk.0.ffn_gate_exps.weight", (6656, 19968), 160, 0)])
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_moe)

            # Reject misaligned tensor offset.
            bad_align = root / "bad_align.gguf"
            _write_gguf(bad_align, tensors=[("blk.0.ffn_gate.weight", (128, 16), 160, 8)])
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_align)

            # Reject invalid codebook3 entry (-128).
            bad_cb = root / "bad_cb.gguf"
            _write_gguf(bad_cb, bad_cb3=True)
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_cb)

            # Reject profile/type mismatch (down=160 under frost3.5).
            bad_prof = root / "bad_prof.gguf"
            _write_gguf(bad_prof, profile="frost3.5", tensors=[("blk.0.ffn_down.weight", (19968, 6656), 160, 0)])
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_prof)


@unittest.skipUnless(t is not None, "PyTorch required for Full-K CD-GPTAQ tests")
class DenseFullKCalibratorTests(unittest.TestCase):
    def test_hierarchical_actorder_preserves_128_and_8_boundaries(self):
        rng = t.Generator().manual_seed(99)
        diag = t.rand(512, generator=rng) + 0.01
        perm, inv_perm, p128, p8, p1 = fg.build_hierarchical_actorder(diag)
        self.assertTrue(t.equal(perm[inv_perm], t.arange(512)))
        # Every K128 block in perm comes from a single original K128 block,
        # and every K8 subgroup comes from a single original K8 subgroup.
        for b in range(4):
            orig_k128 = (perm[b * 128 : (b + 1) * 128] // 128).unique()
            self.assertEqual(orig_k128.numel(), 1)
            for g in range(16):
                orig_k8 = (perm[b * 128 + g * 8 : b * 128 + (g + 1) * 8] // 8).unique()
                self.assertEqual(orig_k8.numel(), 1)

    def test_synthetic_layer_full_k_cd_gptaq_cpu(self):
        res = fg.run_synthetic_layer_dry_run(
            hidden=128,
            ffn=256,
            profile="frost3.5",
            tokens=64,
            chunk_tokens=32,
            cd_passes=2,
            device_str="cpu",
            chol_device="cpu",
        )
        for role in ("gate", "up", "down"):
            st = res[role]
            self.assertEqual(st["decode_max_diff"], 0)
            self.assertLess(st["dequant_max_diff"], 1e-5)
            self.assertTrue(st["cd_improved"])
            self.assertLessEqual(st["loss_after_cd"], st["loss_after_gptq"] + 1e-5)


if __name__ == "__main__":
    unittest.main()
