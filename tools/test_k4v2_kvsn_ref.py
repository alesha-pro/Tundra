# SPDX-License-Identifier: MIT
"""Unit tests for the cleanroom K4V2 & KVSN v2 reference codec."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k4v2_kvsn_ref as ref


class K4V2KvsnRefTest(unittest.TestCase):
    def test_fwht128_is_involutive_and_checks_length(self):
        vec = [math.sin(i * 0.17) + 0.3 * math.cos(i * 0.43) for i in range(128)]
        self.assertLess(ref.round_trip_error(vec, ref.fwht128(ref.fwht128(vec)))["max_abs"], 1e-6)
        with self.assertRaisesRegex(ValueError, "expects 128"):
            ref.fwht128([1.0, 2.0, 3.0])

    def test_k4v2_pack_unpack_roundtrip_and_zero_head(self):
        key = [math.sin(i * 0.13) * 2.0 + (5.0 if i == 17 else 0.0) for i in range(128)]
        k_bytes, k_scale = ref.pack_k4_head(key)
        self.assertEqual(len(k_bytes), 64)
        self.assertGreater(ref.round_trip_error(key, ref.unpack_k4_head(k_bytes, k_scale))["cosine_sim"], 0.96)

        val = [math.cos(i * 0.09) * 1.5 + 0.25 for i in range(128)]
        v_bytes, v_step, v_min = ref.pack_v2_head(val)
        self.assertEqual(len(v_bytes), 32)
        self.assertGreater(ref.round_trip_error(val, ref.unpack_v2_head(v_bytes, v_step, v_min))["cosine_sim"], 0.90)

        zeros = [0.0] * 128
        zk_b, zk_s = ref.pack_k4_head(zeros)
        zv_b, zv_st, zv_mn = ref.pack_v2_head(zeros)
        self.assertEqual(ref.unpack_k4_head(zk_b, zk_s), zeros)
        self.assertEqual(ref.unpack_v2_head(zv_b, zv_st, zv_mn), zeros)
        with self.assertRaisesRegex(ValueError, "64 bytes"):
            ref.unpack_k4_head(b"\x00" * 16, zk_s)
        with self.assertRaisesRegex(ValueError, "32 bytes"):
            ref.unpack_v2_head(b"\x00" * 16, zv_st, zv_mn)

    def test_k4v2_byte_accounting(self):
        stats = ref.k4v2_bytes_per_token(n_kv_heads=8, head_dim=128, n_global_layers=8)
        self.assertEqual(stats["k_bytes_per_layer"], 528)
        self.assertEqual(stats["v_bytes_per_layer"], 288)
        self.assertEqual(stats["bytes_per_layer"], 816)
        self.assertEqual(stats["bytes_per_tok"], 6528)
        self.assertAlmostEqual(float(stats["kib_per_tok"]), 6.375, places=9)
        self.assertEqual(stats["fp16_bytes_per_tok"], 32768)
        self.assertAlmostEqual(float(stats["ratio_vs_fp16"]), 32768 / 6528, places=9)
        with self.assertRaises(ValueError):
            ref.k4v2_bytes_per_token(n_kv_heads=8, head_dim=126, n_global_layers=8)

    def test_snapshot_header_roundtrip_and_errors(self):
        hdr = ref.SnapshotHeader(
            version=ref.KVSN_VERSION_V2,
            flags=ref.KVSN_FLAG_AV1 | ref.KVSN_FLAG_DSPARK,
            pos=191,
            n_tokens=191,
            swa_window=191,
            ds_swa_window=191,
            fingerprint=0x0123456789ABCDEF,
            tokens_hash=0xFEDCBA9876543210,
            payload_bytes=12 * 1024 * 1024,
        )
        raw = hdr.encode()
        self.assertEqual(len(raw), 64)
        self.assertEqual(raw[52:64], b"\x00" * 12)
        self.assertEqual(ref.SnapshotHeader.decode(raw), hdr)
        with self.assertRaisesRegex(ValueError, "truncated"):
            ref.SnapshotHeader.decode(raw[:63])
        with self.assertRaisesRegex(ValueError, "magic"):
            ref.SnapshotHeader.decode(b"BAD!" + raw[4:])
        with self.assertRaisesRegex(ValueError, "version"):
            ref.SnapshotHeader.decode(raw[:4] + (99).to_bytes(4, "little") + raw[8:])
        with self.assertRaisesRegex(ValueError, "token counts"):
            ref.SnapshotHeader.decode(raw[:16] + (192).to_bytes(4, "little") + raw[20:])

    def test_greedy_corr_perm_bijection_and_edge_cases(self):
        rows = [
            [ref.f32_to_f16_bits(v) for v in (math.sin(t * 0.4), math.cos(t * 0.7), 2.0 * math.cos(t * 0.7), 1.5 * math.sin(t * 0.4), 3.0)]
            for t in range(12)
        ]
        perm = ref.greedy_corr_perm(rows)
        self.assertEqual(sorted(perm), [0, 1, 2, 3, 4])
        self.assertEqual((perm[0], perm[1]), (0, 3))
        self.assertEqual(ref.greedy_corr_perm([[ref.f32_to_f16_bits(1.0)] * 4]), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            ref.greedy_corr_perm([])
        with self.assertRaises(ValueError):
            ref.greedy_corr_perm([[1, 2], [1]])

    def test_kvsn_v2_tile_sink_exact_and_edge_replication(self):
        n_ch, t_total = 16, 10
        rows = [
            [0x7C00 if (c == 0 and t == 0) else (0x0001 if c == 1 else ref.f32_to_f16_bits(12.0 * (t + 1) + c * 0.25)) for c in range(n_ch)]
            if t < 4
            else [ref.f32_to_f16_bits(math.sin(t * 0.3 + (c // 4) * 0.5) * 2.0) for c in range(n_ch)]
            for t in range(t_total)
        ]
        packed = ref.pack_kvsn_v2_tile(rows, n_sink=4, tile_h=8)
        self.assertEqual((packed.n_chunks, len(packed.tiles)), (1, 8 * n_ch))
        last_ns = packed.tiles[5 * n_ch : 6 * n_ch]
        self.assertEqual(packed.tiles[6 * n_ch : 7 * n_ch], last_ns)
        self.assertEqual(packed.tiles[7 * n_ch : 8 * n_ch], last_ns)

        restored = ref.unpack_kvsn_v2_tile(packed)
        self.assertEqual(len(restored), t_total)
        self.assertEqual(restored[:4], rows[:4])
        orig_ns = [ref.f16_bits_to_f32(b) for r in rows[4:] for b in r]
        rec_ns = [ref.f16_bits_to_f32(b) for r in restored[4:] for b in r]
        self.assertGreater(ref.round_trip_error(orig_ns, rec_ns)["cosine_sim"], 0.999)

        sink_only = ref.pack_kvsn_v2_tile(rows[:4], n_sink=4, tile_h=8)
        self.assertEqual(sink_only.n_chunks, 0)
        self.assertEqual(ref.unpack_kvsn_v2_tile(sink_only), rows[:4])

        const_rows = [[ref.f32_to_f16_bits(2.5)] * 4 for _ in range(6)]
        self.assertEqual(ref.unpack_kvsn_v2_tile(ref.pack_kvsn_v2_tile(const_rows, n_sink=2, tile_h=4)), const_rows)

        with self.assertRaisesRegex(ValueError, "n_sink"):
            ref.pack_kvsn_v2_tile(rows[:2], n_sink=4, tile_h=8)
        with self.assertRaisesRegex(ValueError, "truncated tile"):
            ref.unpack_kvsn_v2_tile(ref.PackedKvsnTile(10, 4, n_ch, 8, 1, packed.sinks_f16_bits, packed.perm, packed.lo_f16_bits, packed.hi_f16_bits, b""))
        with self.assertRaisesRegex(ValueError, "bijection"):
            ref.unpack_kvsn_v2_tile(ref.PackedKvsnTile(10, 4, n_ch, 8, 1, packed.sinks_f16_bits, [0] * n_ch, packed.lo_f16_bits, packed.hi_f16_bits, packed.tiles))

    def test_av1_record_framing_roundtrip_and_errors(self):
        pkts = [b"obu-seq", b"", b"\x01\x02\x03\x04\x05"]
        self.assertEqual(ref.decode_av1_records(ref.encode_av1_records(pkts)), pkts)
        with self.assertRaisesRegex(ValueError, "length prefix"):
            ref.decode_av1_records(b"\x01\x02")
        with self.assertRaisesRegex(ValueError, "payload"):
            ref.decode_av1_records(b"\x10\x00\x00\x00abc")

    def test_round_trip_error_zero_vectors(self):
        self.assertEqual(ref.round_trip_error([0.0, 0.0], [0.0, 0.0])["cosine_sim"], 1.0)
        self.assertEqual(ref.round_trip_error([1.0, 2.0], [0.0, 0.0])["cosine_sim"], 0.0)
        self.assertEqual(ref.round_trip_error([0.0, 0.0], [1.0, 2.0])["cosine_sim"], 0.0)

    def test_f32_to_f16_bits_rounding_and_overflow_bounds(self):
        self.assertEqual(ref.f32_to_f16_bits(65505.0), 0x7BFF)
        self.assertEqual(ref.f32_to_f16_bits(-65505.0), 0xFBFF)
        self.assertEqual(ref.f32_to_f16_bits(65520.0), 0x7C00)
        self.assertEqual(ref.f32_to_f16_bits(-65520.0), 0xFC00)


if __name__ == "__main__":
    unittest.main()
