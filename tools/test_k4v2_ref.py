# SPDX-License-Identifier: MIT
"""Unit tests for the cleanroom K4V2 (D=128) reference codec."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k4v2_ref as ref


class K4V2RefTest(unittest.TestCase):
    def test_f32_to_f16_bits_rounding_and_overflow_bounds(self):
        self.assertEqual(ref.f32_to_f16_bits(65505.0), 0x7BFF)
        self.assertEqual(ref.f32_to_f16_bits(-65505.0), 0xFBFF)
        self.assertEqual(ref.f32_to_f16_bits(65520.0), 0x7C00)
        self.assertEqual(ref.f32_to_f16_bits(-65520.0), 0xFC00)
        self.assertEqual(ref.f32_to_f16_bits(float("inf")), 0x7C00)
        self.assertEqual(ref.f32_to_f16_bits(float("-inf")), 0xFC00)
        self.assertEqual(ref.f32_to_f16_bits(float("nan")), 0x7E00)
        with self.assertRaisesRegex(ValueError, "out of range"):
            ref.f16_bits_to_f32(0x10000)

    def test_round_trip_error_zero_vectors(self):
        self.assertEqual(ref.round_trip_error([0.0, 0.0], [0.0, 0.0])["cosine_sim"], 1.0)
        self.assertEqual(ref.round_trip_error([1.0, 2.0], [0.0, 0.0])["cosine_sim"], 0.0)
        self.assertEqual(ref.round_trip_error([0.0, 0.0], [1.0, 2.0])["cosine_sim"], 0.0)
        with self.assertRaises(ValueError):
            ref.round_trip_error([], [])
        with self.assertRaises(ValueError):
            ref.round_trip_error([1.0], [1.0, 2.0])

    def test_fwht128_involution_and_orthogonality(self):
        q = [math.sin(i * 0.17) + 0.3 * math.cos(i * 0.43) for i in range(128)]
        k = [math.cos(i * 0.11) - 0.5 * math.sin(i * 0.29) for i in range(128)]
        self.assertLess(ref.round_trip_error(q, ref.fwht128(ref.fwht128(q)))["max_abs"], 1e-6)
        raw_dot = sum(a * b for a, b in zip(q, k))
        rot_dot = sum(a * b for a, b in zip(ref.fwht128(q), ref.fwht128(k)))
        self.assertAlmostEqual(raw_dot, rot_dot, places=6)
        with self.assertRaisesRegex(ValueError, "expects 128"):
            ref.fwht128([1.0, 2.0, 3.0])

    def test_k4v2_pack_unpack_and_rotated_dot_equivalence(self):
        key = [math.sin(i * 0.13) * 2.0 + (5.0 if i == 17 else 0.0) for i in range(128)]
        query = [math.cos(i * 0.19) * 1.5 + (0.8 if i == 17 else 0.0) for i in range(128)]
        k_bytes, k_scale = ref.pack_k4_head(key)
        self.assertEqual(len(k_bytes), 64)
        k_hat = ref.unpack_k4_head(k_bytes, k_scale)
        self.assertGreater(ref.round_trip_error(key, k_hat)["cosine_sim"], 0.96)
        dot_rot = ref.k4_dot_score(query, k_bytes, k_scale)
        dot_dec = sum(a * b for a, b in zip(query, k_hat))
        self.assertAlmostEqual(dot_rot, dot_dec, places=6)

        val = [math.cos(i * 0.09) * 1.5 + 0.25 for i in range(128)]
        v_bytes, v_step, v_min = ref.pack_v2_head(val)
        self.assertEqual(len(v_bytes), 32)
        self.assertGreater(ref.round_trip_error(val, ref.unpack_v2_head(v_bytes, v_step, v_min))["cosine_sim"], 0.90)

        zeros = [0.0] * 128
        zk_b, zk_s = ref.pack_k4_head(zeros)
        zv_b, zv_st, zv_mn = ref.pack_v2_head(zeros)
        self.assertEqual(ref.unpack_k4_head(zk_b, zk_s), zeros)
        self.assertEqual(ref.unpack_v2_head(zv_b, zv_st, zv_mn), zeros)

        const = [2.5] * 128
        cv_b, cv_st, cv_mn = ref.pack_v2_head(const)
        self.assertEqual(ref.unpack_v2_head(cv_b, cv_st, cv_mn), const)

        with self.assertRaisesRegex(ValueError, "64 bytes"):
            ref.unpack_k4_head(b"\x00" * 16, zk_s)
        with self.assertRaisesRegex(ValueError, "32 bytes"):
            ref.unpack_v2_head(b"\x00" * 16, zv_st, zv_mn)
        with self.assertRaisesRegex(ValueError, "expects 128"):
            ref.pack_v2_head([1.0, 2.0])

    def test_k4v2_byte_accounting(self):
        stats = ref.k4v2_bytes_per_token(n_kv_heads=8, head_dim=128, n_global_layers=8)
        self.assertEqual(stats["k_bytes_per_layer"], 528)
        self.assertEqual(stats["v_bytes_per_layer"], 288)
        self.assertEqual(stats["bytes_per_layer"], 816)
        self.assertEqual(stats["bytes_per_tok"], 6528)
        self.assertAlmostEqual(float(stats["kib_per_tok"]), 6.375, places=9)
        self.assertEqual(stats["fp16_bytes_per_tok"], 32768)
        self.assertAlmostEqual(float(stats["ratio_vs_fp16"]), 32768 / 6528, places=9)
        self.assertEqual(round(float(stats["ratio_vs_fp16"]), 1), 5.0)
        with self.assertRaises(ValueError):
            ref.k4v2_bytes_per_token(n_kv_heads=8, head_dim=126, n_global_layers=8)


if __name__ == "__main__":
    unittest.main()
