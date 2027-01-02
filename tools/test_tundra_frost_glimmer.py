# SPDX-License-Identifier: MIT
"""Unit tests for dense Muse-Glimmer FROST validator, Full-K CD-GPTAQ calibrator,
BF16 layer-stream loader, and 32-byte aligned GGUF exporter."""

import json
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
    omit_cb3: bool = False,
    omit_cb4: bool = False,
    include_frost_meta: bool = True,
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
    ]
    if include_frost_meta:
        kvs.extend([
            _pack_str("tundra.frost.version") + struct.pack("<II", 4, frost_version),
            _pack_str("tundra.frost.profile") + struct.pack("<I", 8) + _pack_str(profile),
            _pack_str("tundra.frost.method") + struct.pack("<I", 8) + _pack_str(method),
        ])
        if not omit_cb3:
            kvs.append(_pack_str("tundra.frost.codebook3") + struct.pack("<IIQ", 9, 1, 512) + cb3.tobytes())
        if not omit_cb4:
            kvs.append(_pack_str("tundra.frost.codebook4") + struct.pack("<IIQ", 9, 1, 256) + cb4.tobytes())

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
            if qtype in (160, 161) and len(dims) >= 2 and dims[0] % 128 == 0 and dims[1] % 16 == 0:
                sz = fg.frost_dense_bytes(qtype, dims[1], dims[0])
            else:
                sz = 1024
            cur_off = off + sz
            if alignment > 1:
                cur_off = ((cur_off + alignment - 1) // alignment) * alignment
        pos = out.tell()
        start = ((pos + alignment - 1) // alignment) * alignment if alignment > 1 else pos
        out.seek(start + cur_off - 1)
        out.write(b"\x00")


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, object] = {}
    body = bytearray()
    for name, (dtype_str, shape, raw) in tensors.items():
        b0 = len(body)
        body.extend(raw)
        b1 = len(body)
        hdr[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [b0, b1]}
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)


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
        self.assertAlmostEqual(dn.hessian_fp32_gib, 19968 * 19968 * 4 / (1 << 30), places=3)
        self.assertAlmostEqual(dn.hessian_fp64_gib, 19968 * 19968 * 8 / (1 << 30), places=3)
        self.assertGreater(dn.saved_by_streaming_c_gib, 0.98)
        self.assertTrue(dn.fits_fp32_on_vram)
        self.assertTrue(dn.fits_fp64_on_vram)
        self.assertEqual(dn.recommended_chol_device, "cuda")
        self.assertLess(gu.stage2_chol_fp32_peak_gib, 4.0)

        tight = fg.estimate_full_k_memory(hidden=6656, ffn=19968, chunk_tokens=2048, vram_budget_gib=10.0)
        self.assertFalse(tight["down"].fits_fp64_on_vram)
        self.assertEqual(tight["down"].recommended_chol_device, "cpu")

    def test_validate_dense_frost_gguf_32b_alignment_and_explicit_codebooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.gguf"
            _write_gguf(good)
            info = fg.validate_dense_frost_gguf(good)
            self.assertEqual(info["architecture"], "muse-glimmer")
            self.assertEqual(info["profile"], "frost3.5")
            self.assertEqual(info["alignment"], 32)
            self.assertTrue(info["codebook3_zero_match"])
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

            # Reject 16-byte alignment (gguf.cpp requires 32-byte alignment!).
            bad_align16 = root / "bad_align16.gguf"
            _write_gguf(bad_align16, alignment=16)
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_align16)

            bad_off16 = root / "bad_off16.gguf"
            _write_gguf(bad_off16, tensors=[("blk.0.ffn_gate.weight", (128, 16), 160, 16)])
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_off16)

            # Reject missing explicit codebook3 / codebook4 (no silent fallback!).
            no_cb3 = root / "no_cb3.gguf"
            _write_gguf(no_cb3, omit_cb3=True)
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(no_cb3)

            no_cb4 = root / "no_cb4.gguf"
            _write_gguf(no_cb4, omit_cb4=True)
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(no_cb4)

            # Reject invalid codebook3 entry (-128).
            bad_cb = root / "bad_cb.gguf"
            _write_gguf(bad_cb, bad_cb3=True)
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(bad_cb)

            # Reject mixed FROST / non-FROST within the same layer.
            mixed = root / "mixed.gguf"
            _write_gguf(
                mixed,
                tensors=[
                    ("blk.0.ffn_gate.weight", (128, 16), fg.FROST3, 0),
                    ("blk.0.ffn_up.weight", (128, 16), 12, 0),
                    ("blk.0.ffn_down.weight", (128, 16), fg.FROST4, 0),
                ],
            )
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(mixed)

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
        for b in range(4):
            orig_k128 = (perm[b * 128 : (b + 1) * 128] // 128).unique()
            self.assertEqual(orig_k128.numel(), 1)
            for g in range(16):
                orig_k8 = (perm[b * 128 + g * 8 : b * 128 + (g + 1) * 8] // 8).unique()
                self.assertEqual(orig_k8.numel(), 1)

    def test_synthetic_layer_all_8_fixes_cpu(self):
        # Test decoupled --zero with frost3 (so frost3 and frost3.5 share identical ZERO GU books!)
        res = fg.run_synthetic_layer_dry_run(
            hidden=128,
            ffn=256,
            profile="frost3",
            zero=True,
            tokens=64,
            chunk_tokens=32,
            swi_power=0.45,
            down_local_aq=0.25,
            cd_passes=3,
            ridge=0.02,
            shrink=0.01,
            max_shift=0.10,
            device_str="cpu",
            chol_device="cpu",
        )
        self.assertTrue(res["zero"])
        self.assertAlmostEqual(res["down_local_aq"], 0.25, places=6)
        # Fix 2: Verify no double-division by alpha -> hq_raw_rms tracks h_local_rms closely (~1.0)!
        self.assertGreater(res["hq_to_hlocal_rms_ratio"], 0.75)
        self.assertLess(res["hq_to_hlocal_rms_ratio"], 1.35)

        for role, k_in in [("gate", 128), ("up", 128), ("down", 256)]:
            st = res[role]
            # Fix 5: Exact zero roundtrip on both integer levels AND FP32 dequant!
            self.assertEqual(st["decode_max_diff"], 0)
            self.assertEqual(st["dequant_max_diff"], 0.0)
            self.assertEqual(st["cd_skipped_blocks"], 0)
            # Fix 4: L_bb precomputed ONCE per K128 block (not multiplied by cd_passes=3)!
            self.assertEqual(st["cd_chol_calls"], k_in // 128)
            # Fix 1: Shift clamp telemetry present and bounded by max_shift!
            self.assertLessEqual(st["shift_ratio_applied"], 0.10 + 1e-9)
            # Fix 7: Separated shrink, ridge, cond_est, rel_residual <= 1e-4!
            self.assertAlmostEqual(st["shrink"], 0.01, places=6)
            self.assertLessEqual(st["rel_residual"], 1e-4)
            self.assertGreater(st["cond_est"], 0.0)
            # Fix 3: zero flag respected even on frost3 profile!
            self.assertTrue(st["zero"])
            self.assertTrue(st["cd_improved"])
            self.assertLessEqual(st["loss_after_cd"], st["loss_after_gptq"] + 1e-5)

    def test_max_shift_clamp_triggers_on_large_delta(self):
        gen = t.Generator().manual_seed(7)
        w = t.randn((32, 128), generator=gen) * 0.1
        # Inject large artificial delta to trigger max_shift=0.10 clamp.
        ac = t.randn((64, 128), generator=gen)
        big_delta = ac * 5.0
        _, st = fg.quantize_matrix_full_k_cd_gptaq(
            w,
            [(ac, big_delta)],
            bits=3,
            zero=True,
            act_mode="a32",
            max_shift=0.10,
            cd_passes=1,
            chol_device="cpu",
        )
        self.assertTrue(st["shift_clipped"])
        self.assertGreater(st["shift_ratio_raw"], 0.10)
        self.assertAlmostEqual(st["shift_ratio_applied"], 0.10, places=6)
        self.assertEqual(st["dequant_max_diff"], 0.0)

    def test_no_double_alpha_division_under_strong_channel_imbalance(self):
        # Construct strongly imbalanced channels so alpha hits [0.25, 4.0] bounds.
        # Double-dividing W_hat_up by alpha would skew hq_raw vs h_local by up to 4x!
        gen = t.Generator().manual_seed(2027)
        hidden, ffn = 128, 256
        w_gate = t.randn((ffn, hidden), generator=gen) * 0.1
        w_up = t.randn((ffn, hidden), generator=gen) * 0.1
        # Boost first 64 channels by 16x and shrink next 64 by 0.05x so alpha reaches extremes.
        w_up[:64] *= 16.0
        w_up[64:128] *= 0.05
        w_down = t.randn((hidden, ffn), generator=gen) * 0.05
        x_cpu = (t.randn((64, hidden), generator=gen) * 0.5).bfloat16()
        _, summary = fg.calibrate_layer_ffn(
            w_gate, w_up, w_down, x_cpu,
            profile="frost3.5",
            zero=True,
            chunk_tokens=32,
            swi_power=0.45,
            down_local_aq=0.20,
            cd_passes=1,
            device_str="cpu",
            chol_device="cpu",
        )
        self.assertGreater(summary["alpha_min_mean_max"][2], 2.0)
        self.assertLess(summary["alpha_min_mean_max"][0], 0.5)
        # Without double-division, hq_raw_rms / h_local_rms stays tightly around 1.0!
        self.assertGreater(summary["hq_to_hlocal_rms_ratio"], 0.85)
        self.assertLess(summary["hq_to_hlocal_rms_ratio"], 1.15)
        self.assertLess(summary["hq_rel_err"], 0.35)

    def test_bf16_layer_stream_and_32b_gguf_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bf16_dir = root / "bf16"
            bf16_dir.mkdir()
            hidden, ffn = 128, 256
            (bf16_dir / "config.json").write_text(
                json.dumps({
                    "text_config": {
                        "hidden_size": hidden,
                        "intermediate_size": ffn,
                        "num_hidden_layers": 2,
                        "head_dim": 128,
                    }
                }),
                encoding="utf-8",
            )
            gen = t.Generator().manual_seed(11)
            def bf16_bytes(tensor):
                return tensor.bfloat16().view(t.uint16).numpy().tobytes()

            shard_tensors = {}
            for layer_idx in (0, 1):
                pref = f"model.language_model.layers.{layer_idx}."
                wg = t.randn((ffn, hidden), generator=gen) * 0.1
                wu = t.randn((ffn, hidden), generator=gen) * 0.1
                wd = t.randn((hidden, ffn), generator=gen) * 0.1
                qn = t.full((128,), 3.87)
                kn = t.full((128,), 1.00)
                shard_tensors[pref + "mlp.gate_proj.weight"] = ("BF16", (ffn, hidden), bf16_bytes(wg))
                shard_tensors[pref + "mlp.up_proj.weight"] = ("BF16", (ffn, hidden), bf16_bytes(wu))
                shard_tensors[pref + "mlp.down_proj.weight"] = ("BF16", (hidden, ffn), bf16_bytes(wd))
                shard_tensors[pref + "self_attn.q_norm.weight"] = ("BF16", (128,), bf16_bytes(qn))
                shard_tensors[pref + "self_attn.k_norm.weight"] = ("BF16", (128,), bf16_bytes(kn))

            shard_name = "model-00001-of-00001.safetensors"
            _write_safetensors(bf16_dir / shard_name, shard_tensors)
            (bf16_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard_name for k in shard_tensors}}),
                encoding="utf-8",
            )

            # Build template GGUF with non-FROST placeholder FFN weights + another preserved tensor.
            tpl_gguf = root / "template.gguf"
            out_gguf = root / "out_frost.gguf"
            _write_gguf(
                tpl_gguf,
                alignment=32,
                include_frost_meta=False,
                tensors=[
                    ("token_embd.weight", (128, 32), 30, 0),
                    ("blk.0.ffn_gate.weight", (hidden, ffn), 12, 0),
                    ("blk.0.ffn_up.weight", (hidden, ffn), 12, 0),
                    ("blk.0.ffn_down.weight", (ffn, hidden), 12, 0),
                    ("blk.1.ffn_gate.weight", (hidden, ffn), 12, 0),
                    ("blk.1.ffn_up.weight", (hidden, ffn), 12, 0),
                    ("blk.1.ffn_down.weight", (ffn, hidden), 12, 0),
                ],
            )

            res = fg.run_bf16_layer_stream(
                bf16_dir=bf16_dir,
                layer_indices=[0, 1],
                profile="frost3.5",
                zero=True,
                tokens=64,
                chunk_tokens=32,
                cd_passes=1,
                device_str="cpu",
                chol_device="cpu",
                template_gguf=tpl_gguf,
                output_gguf=out_gguf,
            )
            val = res["export_validation"]
            self.assertIsNotNone(val)
            self.assertEqual(val["alignment"], 32)
            self.assertEqual(val["frost_tensor_count"], 6)
            self.assertTrue(val["codebook3_zero_match"])
            self.assertTrue(res["layer_reports"][0]["audit"]["qk_norm"]["q_norm_present"])
            self.assertLess(res["layer_reports"][0]["audit"]["qk_norm"]["q_norm_max_diff_from_3_87"], 0.02)
            self.assertLess(res["layer_reports"][0]["audit"]["qk_norm"]["k_norm_max_diff_from_1_00"], 0.01)


if __name__ == "__main__":
    unittest.main()
