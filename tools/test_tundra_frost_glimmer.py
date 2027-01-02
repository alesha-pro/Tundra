# SPDX-License-Identifier: MIT
"""Unit tests for dense Muse-Glimmer FROST validator, Full-K CD-GPTAQ calibrator,
BF16 layer-stream loader, and 32-byte aligned GGUF exporter."""

import gc
import inspect
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import weakref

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
    override_sizes: dict[str, int] | None = None,
    truncate_bytes: int = 0,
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
            if override_sizes is not None and name in override_sizes:
                sz = override_sizes[name]
            else:
                try:
                    sz = fg.gguf_tensor_payload_bytes(qtype, dims, name)
                except ValueError:
                    sz = 1024
            cur_off = off + sz
            if alignment > 1:
                cur_off = ((cur_off + alignment - 1) // alignment) * alignment
        pos = out.tell()
        start = ((pos + alignment - 1) // alignment) * alignment if alignment > 1 else pos
        total_len = max(start, start + cur_off - truncate_bytes)
        if total_len > out.tell():
            out.seek(total_len - 1)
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
                    ("blk.0.ffn_up.weight", (128, 16), 8, 0),
                    ("blk.0.ffn_down.weight", (128, 16), fg.FROST4, 0),
                ],
            )
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(mixed)

            # P1-1: Reject preserved non-FROST tensor whose type+shape payload overlaps the next tensor
            # (aux.weight F32 shape=(1024,) needs 4096 B, next tensor starts at offset 1024).
            overlap_aux = root / "overlap_aux.gguf"
            _write_gguf(
                overlap_aux,
                tensors=[
                    ("aux.weight", (1024,), 0, 0),
                    ("blk.0.ffn_gate.weight", (128, 128), fg.FROST3, 0),
                    ("blk.0.ffn_up.weight", (128, 128), fg.FROST3, 0),
                    ("blk.0.ffn_down.weight", (128, 128), fg.FROST4, 0),
                ],
                override_sizes={"aux.weight": 1024},
            )
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(overlap_aux)

            # P1-1: Reject truncated final non-FROST tensor and unknown GGUF tensor type.
            trunc_last = root / "trunc_last.gguf"
            _write_gguf(
                trunc_last,
                tensors=[
                    ("blk.0.ffn_gate.weight", (128, 128), fg.FROST3, 0),
                    ("blk.0.ffn_up.weight", (128, 128), fg.FROST3, 0),
                    ("blk.0.ffn_down.weight", (128, 128), fg.FROST4, 0),
                    ("tail.weight", (1024,), 0, 0),
                ],
                truncate_bytes=64,
            )
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(trunc_last)

            unknown_qt = root / "unknown_qt.gguf"
            _write_gguf(
                unknown_qt,
                tensors=[
                    ("mystery.weight", (128,), 999, 0),
                    ("blk.0.ffn_gate.weight", (128, 128), fg.FROST3, 0),
                    ("blk.0.ffn_up.weight", (128, 128), fg.FROST3, 0),
                    ("blk.0.ffn_down.weight", (128, 128), fg.FROST4, 0),
                ],
                override_sizes={"mystery.weight": 1024},
            )
            with self.assertRaises(ValueError):
                fg.validate_dense_frost_gguf(unknown_qt)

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
            # Fix 7 / P1-3: Separated shrink, ridge, l_diag_ratio_sq, cond_h_inf, rel_residual <= 1e-4!
            self.assertAlmostEqual(st["shrink"], 0.01, places=6)
            self.assertLessEqual(st["rel_residual"], 1e-4)
            self.assertGreaterEqual(st["l_diag_ratio_sq"], 1.0 - 1e-6)
            self.assertGreaterEqual(st["cond_h_inf"], 1.0 - 1e-6)
            self.assertEqual(st["verify_decode_status"], "passed")
            # Fix 3: zero flag respected even on frost3 profile!
            self.assertTrue(st["zero"])
            self.assertTrue(st["cd_improved"])
            self.assertLessEqual(st["loss_after_cd"], st["loss_after_gptq"] + 1e-5)
        self.assertEqual(res["hq_eval_precision"], "fp32_proxy")
        self.assertEqual(res["activation_source"], "synthetic_randn_0.5_bf16")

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

            # Build template GGUF with non-FROST placeholder FFN weights (Q8_0, block=32) + preserved BF16 tensor.
            tpl_gguf = root / "template.gguf"
            out_gguf = root / "out_frost.gguf"
            _write_gguf(
                tpl_gguf,
                alignment=32,
                include_frost_meta=False,
                tensors=[
                    ("token_embd.weight", (128, 32), 30, 0),
                    ("blk.0.ffn_gate.weight", (hidden, ffn), 8, 0),
                    ("blk.0.ffn_up.weight", (hidden, ffn), 8, 0),
                    ("blk.0.ffn_down.weight", (ffn, hidden), 8, 0),
                    ("blk.1.ffn_gate.weight", (hidden, ffn), 8, 0),
                    ("blk.1.ffn_up.weight", (hidden, ffn), 8, 0),
                    ("blk.1.ffn_down.weight", (ffn, hidden), 8, 0),
                ],
            )

            # P1-9: Omitting BOTH activations_dir and synthetic_activations MUST fail (no silent randn).
            with self.assertRaises(ValueError):
                fg.run_bf16_layer_stream(
                    bf16_dir=bf16_dir,
                    layer_indices=[0, 1],
                    profile="frost3.5",
                    zero=True,
                    tokens=64,
                    chunk_tokens=32,
                    cd_passes=1,
                    device_str="cpu",
                    chol_device="cpu",
                )

            # P1-9: Real activations_dir path with saved layer_i.pt files + bad tensor rejection.
            act_dir = root / "acts"
            act_dir.mkdir()
            for layer_idx in (0, 1):
                x_saved = (t.randn((32, hidden), generator=gen) * 0.5).bfloat16()
                t.save(x_saved, act_dir / f"layer_{layer_idx}.pt")

            res_file = fg.run_bf16_layer_stream(
                bf16_dir=bf16_dir,
                layer_indices=[0, 1],
                profile="frost3.5",
                zero=True,
                chunk_tokens=16,
                cd_passes=1,
                device_str="cpu",
                chol_device="cpu",
                activations_dir=act_dir,
                template_gguf=tpl_gguf,
                output_gguf=out_gguf,
            )
            val = res_file["export_validation"]
            self.assertIsNotNone(val)
            self.assertEqual(val["alignment"], 32)
            self.assertEqual(val["frost_tensor_count"], 6)
            self.assertTrue(val["codebook3_zero_match"])
            self.assertEqual(res_file["activation_mode"], "file")
            self.assertTrue(res_file["layer_reports"][0]["activation_source"].startswith("file:"))
            self.assertEqual(res_file["layer_reports"][0]["activation_tokens"], 32)
            self.assertIsNone(res_file["layer_reports"][0]["activation_seed"])
            self.assertEqual(res_file["layer_reports"][0]["hq_eval_precision"], "fp32_proxy")
            self.assertTrue(res_file["layer_reports"][0]["audit"]["qk_norm"]["q_norm_present"])
            self.assertLess(res_file["layer_reports"][0]["audit"]["qk_norm"]["q_norm_max_diff_from_3_87"], 0.02)
            self.assertLess(res_file["layer_reports"][0]["audit"]["qk_norm"]["k_norm_max_diff_from_1_00"], 0.01)

            # Reject non-finite activations file.
            bad_act_dir = root / "bad_acts"
            bad_act_dir.mkdir()
            x_bad = t.zeros((16, hidden), dtype=t.float32)
            x_bad[0, 0] = float("nan")
            t.save(x_bad, bad_act_dir / "layer_0.pt")
            with self.assertRaises(ValueError):
                fg.run_bf16_layer_stream(
                    bf16_dir=bf16_dir,
                    layer_indices=[0],
                    profile="frost3.5",
                    zero=True,
                    chunk_tokens=16,
                    cd_passes=1,
                    device_str="cpu",
                    chol_device="cpu",
                    activations_dir=bad_act_dir,
                )

            # Explicit synthetic_activations=True succeeds and logs source/T/seed/layer.
            res_syn = fg.run_bf16_layer_stream(
                bf16_dir=bf16_dir,
                layer_indices=[0],
                profile="frost3.5",
                zero=True,
                tokens=32,
                chunk_tokens=16,
                cd_passes=1,
                device_str="cpu",
                chol_device="cpu",
                synthetic_activations=True,
                seed=777,
            )
            self.assertEqual(res_syn["activation_mode"], "synthetic_explicit")
            self.assertEqual(res_syn["layer_reports"][0]["activation_source"], "synthetic_randn_0.5_bf16")
            self.assertEqual(res_syn["layer_reports"][0]["activation_tokens"], 32)
            self.assertEqual(res_syn["layer_reports"][0]["activation_seed"], 777)

            # Reject bad q_norm shape in audit_layer_tensors.
            bad_bf16 = root / "bad_bf16"
            bad_bf16.mkdir()
            (bad_bf16 / "config.json").write_text((bf16_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            bad_tensors = dict(shard_tensors)
            bad_tensors["model.language_model.layers.0.self_attn.q_norm.weight"] = (
                "BF16",
                (64,),
                bf16_bytes(t.full((64,), 3.87)),
            )
            _write_safetensors(bad_bf16 / shard_name, bad_tensors)
            (bad_bf16 / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard_name for k in bad_tensors}}),
                encoding="utf-8",
            )
            bad_loader = fg.MuseGlimmerBF16Loader(bad_bf16)
            bad_audit = bad_loader.audit_layer_tensors(0)
            self.assertFalse(bad_audit["audit_ok"])
            self.assertTrue(bad_audit["shape_errors"])
            self.assertFalse(bad_audit["qk_norm"]["qk_norm_ok"])
            with self.assertRaises(ValueError):
                bad_loader.load_layer_ffn(0)

            # P1-9: Separate FFN and norm shards where the declared norm shard is missing on disk
            # MUST fail audit and load_layer_ffn (never misclassified as absent_in_hf_inherited_from_gguf_template).
            lost_norm_dir = root / "lost_norm_bf16"
            lost_norm_dir.mkdir()
            (lost_norm_dir / "config.json").write_text((bf16_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            ffn_only = {k: v for k, v in shard_tensors.items() if ".mlp." in k}
            _write_safetensors(lost_norm_dir / "ffn.safetensors", ffn_only)
            wmap_lost = {k: "ffn.safetensors" for k in ffn_only}
            wmap_lost["model.language_model.layers.0.self_attn.q_norm.weight"] = "lost_norms.safetensors"
            wmap_lost["model.language_model.layers.0.self_attn.k_norm.weight"] = "lost_norms.safetensors"
            (lost_norm_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": wmap_lost}), encoding="utf-8"
            )
            lost_loader = fg.MuseGlimmerBF16Loader(lost_norm_dir)
            lost_audit = lost_loader.audit_layer_tensors(0)
            self.assertFalse(lost_audit["audit_ok"])
            self.assertFalse(lost_audit["qk_norm"]["qk_norm_ok"])
            self.assertNotIn("note", lost_audit["qk_norm"])
            self.assertIn("model.language_model.layers.0.self_attn.q_norm.weight", lost_audit["missing"])
            self.assertIn("model.language_model.layers.0.self_attn.k_norm.weight", lost_audit["missing"])
            with self.assertRaises(FileNotFoundError):
                lost_loader.load_layer_ffn(0)

            # Also verify a declared norm tensor missing inside an existing norm shard fails.
            _write_safetensors(lost_norm_dir / "lost_norms.safetensors", {})
            empty_norm_audit = lost_loader.audit_layer_tensors(0)
            self.assertFalse(empty_norm_audit["audit_ok"])
            self.assertFalse(empty_norm_audit["qk_norm"]["qk_norm_ok"])
            self.assertIn("model.language_model.layers.0.self_attn.q_norm.weight", empty_norm_audit["missing"])
            with self.assertRaises(FileNotFoundError):
                lost_loader.load_layer_ffn(0)

            # Truly undeclared q_norm/k_norm (absent from weight_map) remains allowed as template-inherited.
            (lost_norm_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: "ffn.safetensors" for k in ffn_only}}), encoding="utf-8"
            )
            inh_loader = fg.MuseGlimmerBF16Loader(lost_norm_dir)
            inh_audit = inh_loader.audit_layer_tensors(0)
            self.assertTrue(inh_audit["audit_ok"])
            self.assertTrue(inh_audit["qk_norm"]["qk_norm_ok"])
            self.assertEqual(inh_audit["qk_norm"]["note"], "absent_in_hf_inherited_from_gguf_template")

    def test_p0_1_and_p1_1_export_safety_codebooks_and_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl = root / "tpl.gguf"
            _write_gguf(
                tpl,
                alignment=32,
                include_frost_meta=False,
                tensors=[
                    ("token_embd.weight", (128, 32), 30, 0),
                    ("blk.0.ffn_gate.weight", (128, 128), 8, 0),
                    ("blk.0.ffn_up.weight", (128, 128), 8, 0),
                    ("blk.0.ffn_down.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_gate.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_up.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_down.weight", (128, 128), 8, 0),
                ],
            )
            codes3 = np.full((128, 128), 3, dtype=np.uint8)
            tids3 = np.zeros((128, 16), dtype=np.uint8)
            scales3 = np.full((128, 1), np.uint16(0x3C00), dtype=np.uint16)
            p3 = fg.pack_dense_tiles(3, codes3, tids3, scales3)
            codes4 = np.zeros((128, 128), dtype=np.uint8)
            tids4 = np.zeros((128, 16), dtype=np.uint8)
            scales4 = np.full((128, 1), np.uint16(0x3C00), dtype=np.uint16)
            p4 = fg.pack_dense_tiles(4, codes4, tids4, scales4)

            rep_both = {
                "blk.0.ffn_gate.weight": (fg.FROST3, (128, 128), p3),
                "blk.0.ffn_up.weight": (fg.FROST3, (128, 128), p3),
                "blk.0.ffn_down.weight": (fg.FROST4, (128, 128), p4),
                "blk.1.ffn_gate.weight": (fg.FROST3, (128, 128), p3),
                "blk.1.ffn_up.weight": (fg.FROST3, (128, 128), p3),
                "blk.1.ffn_down.weight": (fg.FROST4, (128, 128), p4),
            }
            rep_l1 = {k: v for k, v in rep_both.items() if k.startswith("blk.1.")}

            # Initial valid export of both layers with zero=True.
            frost_z = root / "frost_zero.gguf"
            fg.export_dense_frost_gguf(tpl, frost_z, rep_both, profile="frost3.5", zero=True)
            orig_frost_bytes = frost_z.read_bytes()

            # P0-1a: Refuses samefile (in-place) BEFORE opening output; preserves file byte-for-byte.
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(frost_z, frost_z, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(frost_z.read_bytes(), orig_frost_bytes)

            # P0-1b: Refuses symlink pointing to template; preserves target byte-for-byte.
            sym = root / "frost_link.gguf"
            os.symlink(frost_z, sym)
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(frost_z, sym, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(frost_z.read_bytes(), orig_frost_bytes)

            # P0-1c: Copy/validation error preserves BOTH template AND pre-existing output, cleaning temp files.
            preexisting = root / "existing_out.gguf"
            preexisting_bytes = b"EXISTING_GOOD_PAYLOAD_SENTINEL_12345"
            preexisting.write_bytes(preexisting_bytes)
            with mock.patch.object(fg, "validate_dense_frost_gguf", side_effect=ValueError("simulated copy failure")):
                with self.assertRaises(ValueError):
                    fg.export_dense_frost_gguf(frost_z, preexisting, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(frost_z.read_bytes(), orig_frost_bytes)
            self.assertEqual(preexisting.read_bytes(), preexisting_bytes)
            self.assertEqual(list(root.glob(".*.tmp")), [])

            # P1-1a: Partial export changing codebook3 (zero=True -> zero=False) MUST fail.
            out_bad_cb = root / "bad_cb_partial.gguf"
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(frost_z, out_bad_cb, rep_l1, profile="frost3.5", zero=False)
            self.assertFalse(out_bad_cb.exists())

            # P1-1b: Partial export keeping identical codebook3 (zero=True) succeeds cleanly.
            out_good_partial = root / "good_partial.gguf"
            info = fg.export_dense_frost_gguf(frost_z, out_good_partial, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(info["frost_tensor_count"], 6)
            self.assertTrue(info["codebook3_zero_match"])

            # P1-1c: Missing tensor (blk.99) rejected.
            rep_missing = {
                "blk.99.ffn_gate.weight": (fg.FROST3, (128, 128), p3),
                "blk.99.ffn_up.weight": (fg.FROST3, (128, 128), p3),
                "blk.99.ffn_down.weight": (fg.FROST4, (128, 128), p4),
            }
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(tpl, root / "miss.gguf", rep_missing, profile="frost3.5", zero=True)

            # P1-1d: Partial layer (only 1 of 3 FFN tensors) rejected.
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(
                    tpl,
                    root / "partial_one.gguf",
                    {"blk.0.ffn_gate.weight": (fg.FROST3, (128, 128), p3)},
                    profile="frost3.5",
                    zero=True,
                )

            # P1-1e: Shape mismatch rejected.
            p3_wide = fg.pack_dense_tiles(
                3,
                np.zeros((128, 256), dtype=np.uint8),
                np.zeros((128, 32), dtype=np.uint8),
                np.full((128, 2), np.uint16(0x3C00), dtype=np.uint16),
            )
            p4_tall = fg.pack_dense_tiles(
                4,
                np.zeros((256, 128), dtype=np.uint8),
                np.zeros((256, 16), dtype=np.uint8),
                np.full((256, 1), np.uint16(0x3C00), dtype=np.uint16),
            )
            rep_shape = {
                "blk.0.ffn_gate.weight": (fg.FROST3, (256, 128), p3_wide),
                "blk.0.ffn_up.weight": (fg.FROST3, (256, 128), p3_wide),
                "blk.0.ffn_down.weight": (fg.FROST4, (128, 256), p4_tall),
            }
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(tpl, root / "shape.gguf", rep_shape, profile="frost3.5", zero=True)

            # P1-1f: Unpaired CLI --template-gguf / --output-gguf rejected.
            with self.assertRaises(SystemExit):
                fg.main(["--template-gguf", str(tpl), "--memory-plan"])
            with self.assertRaises(SystemExit):
                fg.main(["--output-gguf", str(root / "only_out.gguf"), "--memory-plan"])

            # P1-1g: Corrupt template with overlapping aux.weight (F32 (1024,) = 4096 B at offset 0,
            # next tensor at 1024) AND truncated final tensor MUST fail export & preserve old output!
            tpl_overlap = root / "tpl_overlap.gguf"
            _write_gguf(
                tpl_overlap,
                alignment=32,
                include_frost_meta=False,
                tensors=[
                    ("aux.weight", (1024,), 0, 0),
                    ("blk.1.ffn_gate.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_up.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_down.weight", (128, 128), 8, 0),
                ],
                override_sizes={"aux.weight": 1024},
            )
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(tpl_overlap, preexisting, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(preexisting.read_bytes(), preexisting_bytes)

            tpl_trunc = root / "tpl_trunc.gguf"
            _write_gguf(
                tpl_trunc,
                alignment=32,
                include_frost_meta=False,
                tensors=[
                    ("blk.1.ffn_gate.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_up.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_down.weight", (128, 128), 8, 0),
                    ("tail.weight", (1024,), 0, 0),
                ],
                truncate_bytes=128,
            )
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(tpl_trunc, preexisting, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(preexisting.read_bytes(), preexisting_bytes)

            tpl_unk = root / "tpl_unk.gguf"
            _write_gguf(
                tpl_unk,
                alignment=32,
                include_frost_meta=False,
                tensors=[
                    ("unknown.weight", (128,), 999, 0),
                    ("blk.1.ffn_gate.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_up.weight", (128, 128), 8, 0),
                    ("blk.1.ffn_down.weight", (128, 128), 8, 0),
                ],
                override_sizes={"unknown.weight": 1024},
            )
            with self.assertRaises(ValueError):
                fg.export_dense_frost_gguf(tpl_unk, preexisting, rep_l1, profile="frost3.5", zero=True)
            self.assertEqual(preexisting.read_bytes(), preexisting_bytes)

    def test_p1_2_and_p1_3_validation_cond_h_inf_fp64_retry_and_verify_skipped(self):
        # P1-3a: H=[[1,10],[10,101]] has L diag = [1, 1] -> l_diag_ratio_sq == 1.0,
        # while true condition number cond_h_inf = ||H||_inf * ||H^-1||_inf = 111 * 111 = 12321!
        h_ill = t.tensor([[1.0, 10.0], [10.0, 101.0]], dtype=t.float32)
        wct_id = t.eye(2, dtype=t.float32)
        _, _, _, meta = fg.safe_cholesky_gptq(h_ill, wct_id, ridge=0.0, shrink=0.0, chol_device="cpu")
        self.assertLess(meta["l_diag_ratio_sq"], 1.05)
        self.assertGreater(meta["cond_h_inf"], 10000.0)

        # P1-3b: max_shift=0.0 zeroes w_corr cleanly; out-of-range / NaN parameters rejected.
        gen = t.Generator().manual_seed(7)
        w = t.randn((32, 128), generator=gen) * 0.1
        ac = t.randn((64, 128), generator=gen)
        big_delta = ac * 5.0
        _, st0 = fg.quantize_matrix_full_k_cd_gptaq(
            w, [(ac, big_delta)], bits=3, zero=True, act_mode="a32",
            max_shift=0.0, cd_passes=1, chol_device="cpu",
        )
        self.assertTrue(st0["shift_clipped"])
        self.assertEqual(st0["shift_ratio_applied"], 0.0)

        for bad_kwargs in (
            {"max_shift": 0.5},
            {"max_shift": -0.01},
            {"max_shift": float("nan")},
            {"max_rel_residual": float("nan")},
            {"max_rel_residual": 0.0},
            {"max_rel_residual": 0.01},
            {"max_rel_residual": 0.5},
            {"down_local_aq": float("nan")},
            {"down_local_aq": 0.0},
            {"down_local_aq": 0.49},
            {"down_local_aq": 0.75},
            {"down_local_aq": -0.1},
            {"fit_backend": "bogus"},
        ):
            with self.assertRaises(ValueError):
                fg._validate_calibration_params(**bad_kwargs)

        # P1-3: Real ill-conditioned counterexample [[1,100],[100,10001]] with max_rel_residual=0.01
        # MUST be rejected in acceptance mode (and CLI must reject 0.01 and down_local_aq=0.49).
        h_ce = t.tensor([[1.0, 100.0], [100.0, 10001.0]], dtype=t.float32)
        wct_ce = t.tensor([[0.1234, 0.789]], dtype=t.float32)
        with self.assertRaises(ValueError):
            fg.safe_cholesky_gptq(h_ce, wct_ce, ridge=0.0, shrink=0.0, max_rel_residual=0.01, chol_device="cpu")
        with self.assertRaises(SystemExit):
            fg.main(["--synthetic-layer", "--hidden", "128", "--ffn", "256", "--max-rel-residual", "0.01"])
        with self.assertRaises(SystemExit):
            fg.main(["--synthetic-layer", "--hidden", "128", "--ffn", "256", "--down-local-aq", "0.49"])

        # Explicit research override allows ablations, marks acceptance_eligible=False, and forbids GGUF export.
        res_ov = fg.run_synthetic_layer_dry_run(
            hidden=128, ffn=256, tokens=32, chunk_tokens=16,
            down_local_aq=0.0, max_rel_residual=0.01, cd_passes=0,
            device_str="cpu", chol_device="cpu", allow_research_overrides=True,
        )
        self.assertFalse(res_ov["acceptance_eligible"])
        self.assertTrue(res_ov["allow_research_overrides"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                fg.run_bf16_layer_stream(
                    bf16_dir=root,
                    layer_indices=[0],
                    template_gguf=root / "t.gguf",
                    output_gguf=root / "o.gguf",
                    synthetic_activations=True,
                    allow_research_overrides=True,
                )
            with self.assertRaises(SystemExit):
                fg.main([
                    "--layer-stream", "--bf16-dir", str(root),
                    "--template-gguf", str(root / "t.gguf"),
                    "--output-gguf", str(root / "o.gguf"),
                    "--synthetic-activations", "--allow-research-overrides",
                ])

        # P1-2: Verify BOTH:
        #   (1) safe_cholesky_gptq deletes H_perm/WCt_perm from its own frame locals before calling
        #       safe_cholesky_gptq_from_cpu; and
        #   (2) the two-phase GPU/CPU API releases both input tensors completely (weakrefs dead)
        #       BEFORE entering safe_cholesky_gptq_from_cpu (no aliasing because copy=True).
        observed_wrapper_locals: list[tuple[bool, bool]] = []
        orig_from_cpu = fg.safe_cholesky_gptq_from_cpu

        def spy_wrapper(*args, **kwargs):
            frame = inspect.currentframe().f_back
            while frame is not None and frame.f_code.co_name != "safe_cholesky_gptq":
                frame = frame.f_back
            assert frame is not None
            observed_wrapper_locals.append(("H_perm" in frame.f_locals, "WCt_perm" in frame.f_locals))
            return orig_from_cpu(*args, **kwargs)

        with mock.patch.object(fg, "safe_cholesky_gptq_from_cpu", side_effect=spy_wrapper):
            fg.safe_cholesky_gptq(
                t.eye(4, dtype=t.float32),
                t.eye(4, dtype=t.float32),
                ridge=0.0,
                shrink=0.0,
                chol_device="cpu",
                force_dtype="float64",
            )
        self.assertEqual(observed_wrapper_locals, [(False, False)])

        refs: list[weakref.ref] = []
        observed_alive: list[tuple[bool, bool]] = []

        def spy_two_phase(*args, **kwargs):
            gc.collect()
            observed_alive.append((refs[0]() is not None, refs[1]() is not None))
            return orig_from_cpu(*args, **kwargs)

        a_in = t.eye(4, dtype=t.float32)
        b_in = t.eye(4, dtype=t.float32)
        refs.append(weakref.ref(a_in))
        refs.append(weakref.ref(b_in))
        h_cpu, wct_cpu, dmean = fg.prepare_regularized_hessian_cpu(a_in, b_in, ridge=0.0, shrink=0.0)
        del a_in, b_in
        with mock.patch.object(fg, "safe_cholesky_gptq_from_cpu", side_effect=spy_two_phase):
            fg.safe_cholesky_gptq_from_cpu(
                h_cpu, wct_cpu, dmean, t.device("cpu"),
                ridge=0.0, shrink=0.0, chol_device="cpu", force_dtype="float64",
            )
        self.assertEqual(observed_alive, [(False, False)])

        # P1-2: safe_cholesky_gptq rejects non-CPU tensors to prevent silent GPU coexistence.
        fake_cuda = mock.MagicMock()
        fake_cuda.device = t.device("cuda", 0)
        with self.assertRaises(ValueError):
            fg.safe_cholesky_gptq(fake_cuda, t.eye(2, dtype=t.float32), ridge=0.0, shrink=0.0)

        # P1-3c: verify_decode=False returns explicit skipped status and None (not fake 0.0).
        _, st_skip = fg.quantize_matrix_full_k_cd_gptaq(
            w, [(ac, t.zeros_like(ac))], bits=3, zero=True, act_mode="a32",
            cd_passes=0, chol_device="cpu", verify_decode=False,
        )
        self.assertEqual(st_skip["verify_decode_status"], "skipped")
        self.assertIsNone(st_skip["decode_max_diff"])
        self.assertIsNone(st_skip["dequant_max_diff"])

        # P1-2: Forced FP64 retry path uses float64 solver cleanly via CPU-staged inputs and logs attempts.
        _, st_fp64 = fg.quantize_matrix_full_k_cd_gptaq(
            w, [(ac, big_delta)], bits=3, zero=True, act_mode="a32",
            cd_passes=1, chol_device="cpu", force_chol_dtype="float64",
        )
        self.assertIn("float64", st_fp64["chol_solver"])
        self.assertTrue(len(st_fp64["chol_attempts"]) >= 1)
        self.assertEqual(st_fp64["chol_attempts"][-1]["status"], "passed")
        self.assertEqual(st_fp64["fit_backend_effective"], "torch")
        self.assertEqual(st_fp64["dequant_max_diff"], 0.0)
        self.assertLessEqual(st_fp64["rel_residual"], 1e-4)

        # fit_backend='cuda' rejected cleanly on CPU target device.
        with self.assertRaises(RuntimeError):
            fg.quantize_matrix_full_k_cd_gptaq(
                w, [(ac, t.zeros_like(ac))], bits=3, zero=True, act_mode="a32",
                cd_passes=0, chol_device="cpu", device="cpu", fit_backend="cuda",
            )

    def test_cuda_k128_fitter_parity_if_available(self):
        if not t.cuda.is_available() or fg._get_cuda_fitter() is None:
            self.skipTest("CUDA GPU + libtundra_frost_fit_dense.so required")
        device = t.device("cuda", t.cuda.current_device())
        gen = t.Generator(device="cpu").manual_seed(2027)
        for bits, zero in ((3, False), (3, True), (4, False)):
            book = t.tensor(fg.codebook_table(bits, zero=zero), device=device, dtype=t.int8)
            w_blk = (t.randn((64, 128), generator=gen) * 0.2).to(device)
            wt = (t.rand((128,), generator=gen) + 0.1).to(device)
            q_ref, c_ref, tid_ref, s_ref = fg._fit_k128_block(w_blk, bits, book, diag_weights=wt, fit_backend="torch")
            q_cu, c_cu, tid_cu, s_cu = fg._fit_k128_block(w_blk, bits, book, diag_weights=wt, fit_backend="cuda")
            # Compare weighted least-squares objective and exact decode consistency.
            loss_ref = (((w_blk - q_ref) ** 2) * wt[None, :]).sum(dim=1)
            loss_cu = (((w_blk - q_cu) ** 2) * wt[None, :]).sum(dim=1)
            rel_gap = float(((loss_cu - loss_ref).abs() / loss_ref.clamp_min(1e-12)).max().item())
            self.assertLess(rel_gap, 1e-4)
            packed = fg.pack_dense_tiles(bits, c_cu.cpu().numpy(), tid_cu.cpu().numpy(), s_cu.cpu().numpy()[:, None])
            dec_w = fg.decode_dense_matrix_f32(packed, bits, 64, 128, fg.codebook_table(bits, zero=zero))
            self.assertEqual(float(np.max(np.abs(dec_w - q_cu.cpu().numpy()))), 0.0)

    def test_calibrate_layer_ffn_inits_cuda_before_peak_reset(self):
        import os
        import subprocess
        import sys

        class _AfterReset(Exception):
            pass

        events: list[str] = []

        class _FakeCudaDevice:
            def __init__(self, dev):
                self.dev = dev

            def __enter__(self):
                events.append(f"enter:{self.dev}")
                return self

            def __exit__(self, exc_type, exc, tb):
                events.append(f"exit:{self.dev}")
                return False

        def _fake_init():
            events.append("init")

        def _fake_reset(dev):
            if "init" not in events:
                raise RuntimeError("Invalid device argument")
            events.append(f"reset:{dev}")
            raise _AfterReset()

        gen = t.Generator(device="cpu").manual_seed(11)
        w_g = t.randn((128, 128), generator=gen, dtype=t.float32) * 0.05
        w_u = t.randn((128, 128), generator=gen, dtype=t.float32) * 0.05
        w_d = t.randn((128, 128), generator=gen, dtype=t.float32) * 0.05
        x_c = t.randn((16, 128), generator=gen, dtype=t.float32) * 0.5

        with (
            mock.patch.object(fg, "_resolve_indexed_device", return_value=t.device("cuda", 0)),
            mock.patch.object(t.cuda, "device", side_effect=_FakeCudaDevice),
            mock.patch.object(t.cuda, "init", side_effect=_fake_init),
            mock.patch.object(t.cuda, "reset_peak_memory_stats", side_effect=_fake_reset),
        ):
            with self.assertRaises(_AfterReset):
                fg.calibrate_layer_ffn(
                    w_g, w_u, w_d, x_c,
                    profile="frost3.5",
                    device_str="cuda:0",
                    fit_backend="torch",
                    cd_passes=0,
                    chunk_tokens=16,
                )
        self.assertEqual(events, ["enter:cuda:0", "init", "reset:cuda:0", "exit:cuda:0"])

        # Live fresh-process regression check when a CUDA GPU is available:
        # P2-B: Pass explicit indexed 'cuda:0' (and 'cuda:1' when >=2 GPUs visible) so
        # current_device() cannot trigger _lazy_init() before calibrate_layer_ffn.
        if t.cuda.is_available():
            repo_root = str(Path(__file__).resolve().parent.parent)
            env = dict(os.environ)
            env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            target_devs = ["cuda:0"]
            if t.cuda.device_count() >= 2:
                target_devs.append("cuda:1")
            for target_dev in target_devs:
                other_idx = 1 if target_dev == "cuda:0" else 0
                check_other = (
                    f"assert t.cuda.max_memory_allocated({other_idx}) == 0, "
                    f"f'other device cuda:{other_idx} allocated {{t.cuda.max_memory_allocated({other_idx})}}'; "
                    if len(target_devs) >= 2
                    else ""
                )
                snippet = (
                    "import torch as t; "
                    "from tools import tundra_frost_glimmer as fg; "
                    "assert not t.cuda.is_initialized(), 'CUDA unexpectedly initialized before calibrate_layer_ffn'; "
                    "gen = t.Generator(device='cpu').manual_seed(12); "
                    "w_g = t.randn((128, 128), generator=gen) * 0.05; "
                    "w_u = t.randn((128, 128), generator=gen) * 0.05; "
                    "w_d = t.randn((128, 128), generator=gen) * 0.05; "
                    "x_c = t.randn((16, 128), generator=gen) * 0.5; "
                    f"_, st = fg.calibrate_layer_ffn(w_g, w_u, w_d, x_c, profile='frost3.5', "
                    f"device_str={target_dev!r}, fit_backend='torch', cd_passes=0, chunk_tokens=16); "
                    f"assert t.cuda.is_initialized() and st['device'] == {target_dev!r} and st['peak_vram_gib'] > 0.0; "
                    + check_other
                    + "print('FRESH_CUDA_INIT_OK', st['device'], st['peak_vram_gib'])"
                )
                proc = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, env=env, check=False)
                self.assertEqual(proc.returncode, 0, msg=f"target={target_dev}\nstdout={proc.stdout}\nstderr={proc.stderr}")
                self.assertIn(f"FRESH_CUDA_INIT_OK {target_dev}", proc.stdout)

    def test_p2_a_cuda_fitter_input_shapes_and_alignment(self):
        # P2-A: Verify shape rejection and automatic aligned cloning for unaligned contiguous views.
        gen = t.Generator(device="cpu").manual_seed(2028)
        raw_w = t.randn((17 * 128 + 1,), generator=gen, dtype=t.float32) * 0.1
        unaligned_w = raw_w[1:].view(17, 128)
        self.assertTrue(unaligned_w.is_contiguous())
        self.assertNotEqual(int(unaligned_w.data_ptr()) % 16, 0)

        book3_np = fg.codebook_table(3, zero=True)
        raw_b3 = t.zeros((64 * 8 + 1,), dtype=t.int8)
        raw_b3[1:] = t.tensor(book3_np, dtype=t.int8).reshape(-1)
        unaligned_b3 = raw_b3[1:].view(64, 8)
        self.assertTrue(unaligned_b3.is_contiguous())
        self.assertNotEqual(int(unaligned_b3.data_ptr()) % 8, 0)

        book4_np = fg.codebook_table(4, zero=False)
        raw_b4 = t.zeros((32 * 8 + 1,), dtype=t.int8)
        raw_b4[1:] = t.tensor(book4_np, dtype=t.int8).reshape(-1)
        unaligned_b4 = raw_b4[1:].view(32, 8)
        self.assertTrue(unaligned_b4.is_contiguous())
        self.assertNotEqual(int(unaligned_b4.data_ptr()) % 8, 0)

        diag_ok = t.ones((128,), dtype=t.float32)

        # Shape validation must reject malformed inputs (incl. bits=3 vs bits=4 book mismatch) before FFI.
        with self.assertRaises(ValueError):
            fg._prepare_cuda_fitter_inputs(t.zeros((17, 64)), 3, unaligned_b3, diag_ok)
        with self.assertRaises(ValueError):
            fg._prepare_cuda_fitter_inputs(unaligned_w, 3, t.zeros((64, 7), dtype=t.int8), diag_ok)
        with self.assertRaises(ValueError):
            fg._prepare_cuda_fitter_inputs(unaligned_w, 3, unaligned_b4, diag_ok)
        with self.assertRaises(ValueError):
            fg._prepare_cuda_fitter_inputs(unaligned_w, 4, unaligned_b3, diag_ok)
        with self.assertRaises(ValueError):
            fg._prepare_cuda_fitter_inputs(unaligned_w, 3, unaligned_b3, t.ones((64,)))
        with self.assertRaises(ValueError):
            fg._prepare_cuda_fitter_inputs(unaligned_w, 5, unaligned_b3, diag_ok)

        w_c, b3_c, d_c = fg._prepare_cuda_fitter_inputs(unaligned_w, 3, unaligned_b3, diag_ok)
        self.assertEqual(int(w_c.data_ptr()) % 16, 0)
        self.assertEqual(int(b3_c.data_ptr()) % 8, 0)
        self.assertEqual(int(d_c.data_ptr()) % 4, 0)
        self.assertTrue(t.equal(w_c, unaligned_w))
        self.assertTrue(t.equal(b3_c, unaligned_b3))

        w4_c, b4_c, _ = fg._prepare_cuda_fitter_inputs(unaligned_w, 4, unaligned_b4, diag_ok)
        self.assertEqual(int(w4_c.data_ptr()) % 16, 0)
        self.assertEqual(int(b4_c.data_ptr()) % 8, 0)
        self.assertTrue(t.equal(b4_c, unaligned_b4))

        # Live CUDA GPU execution on genuinely unaligned GPU views (17x128 float + 64x8 / 32x8 int8).
        if t.cuda.is_available() and fg._get_cuda_fitter() is not None:
            dev = t.device("cuda", t.cuda.current_device())
            gpu_raw_w = raw_w.to(dev)
            gpu_unaligned_w = gpu_raw_w[1:].view(17, 128)
            self.assertNotEqual(int(gpu_unaligned_w.data_ptr()) % 16, 0)
            gpu_diag = diag_ok.to(dev)
            for bits_val, raw_b, b_shape in ((3, raw_b3, (64, 8)), (4, raw_b4, (32, 8))):
                gpu_raw_b = raw_b.to(dev)
                gpu_unaligned_b = gpu_raw_b[1:].view(b_shape)
                self.assertNotEqual(int(gpu_unaligned_b.data_ptr()) % 8, 0)
                q_u, c_u, tid_u, s_u = fg._fit_k128_block_cuda(gpu_unaligned_w, bits_val, gpu_unaligned_b, gpu_diag)
                q_a, c_a, tid_a, s_a = fg._fit_k128_block_cuda(
                    gpu_unaligned_w.clone(), bits_val, gpu_unaligned_b.clone(), gpu_diag
                )
                self.assertTrue(t.equal(q_u, q_a))
                self.assertTrue(t.equal(c_u, c_a))
                self.assertTrue(t.equal(tid_u, tid_a))
                self.assertTrue(t.equal(s_u, s_a))


if __name__ == "__main__":
    unittest.main()
