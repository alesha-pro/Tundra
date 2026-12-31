# SPDX-License-Identifier: MIT
"""Cleanroom stdlib reference codec for K4V2 KV compression and KVSN v2 snapshots."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Sequence

K4V2_HEAD_DIM = 128
K4V2_DEFAULT_KV_HEADS = 8
K4V2_DEFAULT_GLOBAL_LAYERS = 8

KVSN_MAGIC = b"KVSN"
KVSN_HEADER_SIZE = 64
KVSN_VERSION_V1 = 1
KVSN_VERSION_V2 = 2
KVSN_FLAG_Q8, KVSN_FLAG_DSPARK, KVSN_FLAG_Q4, KVSN_FLAG_AV1 = 1, 2, 4, 8
KVSN_N_SINK, KVSN_TILE_H, KVSN_BLOCK_TILE_H, KVSN_SUB_ROWS = 4, 256, 64, 64
KVSN_DEFAULT_QINDEX, KVSN_DEFAULT_KEYINT = 170, 8
_HDR_FMT = "<4sIIIIIIQQQ"


def f32_to_f16_bits(x: float) -> int:
    """Convert float to IEEE 754 binary16 bit pattern (uint16)."""
    if math.isnan(x):
        return 0x7E00
    if math.isinf(x):
        return 0x7C00 if x > 0.0 else 0xFC00
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except OverflowError:
        return 0x7C00 if x > 0.0 else 0xFC00


def f16_bits_to_f32(bits: int) -> float:
    """Convert IEEE 754 binary16 bit pattern (uint16) to float."""
    if not (0 <= bits <= 0xFFFF):
        raise ValueError(f"f16 bits out of range: {bits}")
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def fwht128(vec: Sequence[float]) -> list[float]:
    """Normalized 128-point Fast Walsh-Hadamard Transform (H / sqrt(128))."""
    if len(vec) != K4V2_HEAD_DIM:
        raise ValueError(f"fwht128 expects {K4V2_HEAD_DIM} values, got {len(vec)}")
    a = [float(v) for v in vec]
    step = 1
    while step < K4V2_HEAD_DIM:
        stride = step * 2
        for i in range(0, K4V2_HEAD_DIM, stride):
            for j in range(step):
                x, y = a[i + j], a[i + j + step]
                a[i + j], a[i + j + step] = x + y, x - y
        step = stride
    inv_sqrt = 1.0 / math.sqrt(float(K4V2_HEAD_DIM))
    return [v * inv_sqrt for v in a]


def pack_k4_head(key: Sequence[float]) -> tuple[bytes, int]:
    """Quantize one D=128 key head via FWHT-128 + symmetric INT4 (bias +8)."""
    rot = fwht128(key)
    amax = max(abs(v) for v in rot)
    sc = (amax / 7.0) if amax > 0.0 else 1.0
    inv_sc = (7.0 / amax) if amax > 0.0 else 0.0
    out = bytearray(K4V2_HEAD_DIM // 2)
    for i in range(0, K4V2_HEAD_DIM, 2):
        q0 = max(-7, min(7, int(round(rot[i] * inv_sc)))) + 8
        q1 = max(-7, min(7, int(round(rot[i + 1] * inv_sc)))) + 8
        out[i // 2] = (q0 & 0xF) | ((q1 & 0xF) << 4)
    return bytes(out), f32_to_f16_bits(sc)


def unpack_k4_head(packed: bytes, scale_f16_bits: int, inverse_fwht: bool = True) -> list[float]:
    """Dequantize one packed K4 key head (64 bytes + FP16 scale)."""
    if len(packed) != K4V2_HEAD_DIM // 2:
        raise ValueError(f"K4 head expects {K4V2_HEAD_DIM // 2} bytes, got {len(packed)}")
    sc = f16_bits_to_f32(scale_f16_bits)
    rot = [float(q - 8) * sc for b in packed for q in (b & 0xF, b >> 4)]
    return fwht128(rot) if inverse_fwht else rot


def pack_v2_head(val: Sequence[float]) -> tuple[bytes, int, int]:
    """Quantize one D=128 value head via unrotated affine 2-bit [0..3]."""
    if len(val) != K4V2_HEAD_DIM:
        raise ValueError(f"V2 head expects {K4V2_HEAD_DIM} values, got {len(val)}")
    vmin, vmax = float(min(val)), float(max(val))
    span = vmax - vmin
    step = (span / 3.0) if span > 0.0 else 1.0
    inv_step = (3.0 / span) if span > 0.0 else 0.0
    out = bytearray(K4V2_HEAD_DIM // 4)
    for i in range(0, K4V2_HEAD_DIM, 4):
        qs = [max(0, min(3, int(round((float(val[i + k]) - vmin) * inv_step)))) for k in range(4)]
        out[i // 4] = qs[0] | (qs[1] << 2) | (qs[2] << 4) | (qs[3] << 6)
    return bytes(out), f32_to_f16_bits(step), f32_to_f16_bits(vmin)


def unpack_v2_head(packed: bytes, step_f16_bits: int, vmin_f16_bits: int) -> list[float]:
    """Dequantize one packed V2 value head (32 bytes + FP16 step + FP16 vmin)."""
    if len(packed) != K4V2_HEAD_DIM // 4:
        raise ValueError(f"V2 head expects {K4V2_HEAD_DIM // 4} bytes, got {len(packed)}")
    step, vmin = f16_bits_to_f32(step_f16_bits), f16_bits_to_f32(vmin_f16_bits)
    return [vmin + float((b >> s) & 3) * step for b in packed for s in (0, 2, 4, 6)]


def k4v2_bytes_per_token(
    n_kv_heads: int = K4V2_DEFAULT_KV_HEADS,
    head_dim: int = K4V2_HEAD_DIM,
    n_global_layers: int = K4V2_DEFAULT_GLOBAL_LAYERS,
) -> dict[str, int | float]:
    """Return exact per-token K4V2 vs FP16 byte accounting."""
    if n_kv_heads <= 0 or head_dim <= 0 or head_dim % 4 != 0 or n_global_layers <= 0:
        raise ValueError("invalid KV geometry")
    k_b = n_kv_heads * (head_dim // 2 + 2)
    v_b = n_kv_heads * (head_dim // 4 + 4)
    layer_b = k_b + v_b
    total_b = layer_b * n_global_layers
    fp16_b = n_global_layers * n_kv_heads * head_dim * 4
    return {
        "k_bytes_per_layer": k_b,
        "v_bytes_per_layer": v_b,
        "bytes_per_layer": layer_b,
        "bytes_per_tok": total_b,
        "kib_per_tok": total_b / 1024.0,
        "fp16_bytes_per_tok": fp16_b,
        "ratio_vs_fp16": fp16_b / total_b,
    }


def round_trip_error(orig: Sequence[float], recon: Sequence[float]) -> dict[str, float]:
    """Compute max_abs, rmse, and cosine similarity between equal-length vectors."""
    if len(orig) != len(recon) or not orig:
        raise ValueError("vectors must be non-empty and equal length")
    max_abs = sq_err = dot = na = nb = 0.0
    for a, b in zip(orig, recon):
        fa, fb = float(a), float(b)
        d = abs(fa - fb)
        if d > max_abs:
            max_abs = d
        sq_err += d * d
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    if na == 0.0 and nb == 0.0:
        cosine_sim = 1.0
    elif na == 0.0 or nb == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = dot / (math.sqrt(na) * math.sqrt(nb))
    return {"max_abs": max_abs, "rmse": math.sqrt(sq_err / len(orig)), "cosine_sim": cosine_sim}


@dataclass(frozen=True)
class SnapshotHeader:
    magic: bytes = KVSN_MAGIC
    version: int = KVSN_VERSION_V2
    flags: int = KVSN_FLAG_AV1
    pos: int = 0
    n_tokens: int = 0
    swa_window: int = 0
    ds_swa_window: int = 0
    fingerprint: int = 0
    tokens_hash: int = 0
    payload_bytes: int = 0

    def encode(self) -> bytes:
        if len(self.magic) != 4:
            raise ValueError("magic must be 4 bytes")
        if self.version not in (KVSN_VERSION_V1, KVSN_VERSION_V2):
            raise ValueError(f"unsupported version: {self.version}")
        raw = bytearray(KVSN_HEADER_SIZE)
        struct.pack_into(
            _HDR_FMT, raw, 0, self.magic, self.version, self.flags, self.pos,
            self.n_tokens, self.swa_window, self.ds_swa_window,
            self.fingerprint, self.tokens_hash, self.payload_bytes,
        )
        return bytes(raw)

    @classmethod
    def decode(cls, raw: bytes) -> "SnapshotHeader":
        if len(raw) < KVSN_HEADER_SIZE:
            raise ValueError(f"truncated KVSN header: {len(raw)} < {KVSN_HEADER_SIZE}")
        magic, ver, flags, pos, n_tok, swa_w, ds_w, fp, th, pb = struct.unpack_from(_HDR_FMT, raw, 0)
        if magic != KVSN_MAGIC:
            raise ValueError(f"invalid KVSN magic: {magic!r}")
        if ver not in (KVSN_VERSION_V1, KVSN_VERSION_V2):
            raise ValueError(f"unsupported KVSN version: {ver}")
        if pos == 0 or n_tok != pos:
            raise ValueError(f"invalid token counts: pos={pos}, n_tokens={n_tok}")
        return cls(magic, ver, flags, pos, n_tok, swa_w, ds_w, fp, th, pb)


def greedy_corr_perm(rows_f16_bits: Sequence[Sequence[int]], sub_rows: int = KVSN_SUB_ROWS) -> list[int]:
    """Compute greedy channel permutation using pairwise Pearson correlation."""
    t_ns = len(rows_f16_bits)
    if t_ns == 0:
        raise ValueError("rows_f16_bits must be non-empty")
    n_ch = len(rows_f16_bits[0])
    if n_ch == 0 or any(len(r) != n_ch for r in rows_f16_bits):
        raise ValueError("inconsistent or empty channel dimensions")
    if t_ns <= 1:
        return list(range(n_ch))
    m = min(t_ns, max(1, sub_rows))
    sample_idx = [0 if m == 1 else (si * (t_ns - 1)) // (m - 1) for si in range(m)]
    cols: list[list[float]] = []
    for c in range(n_ch):
        vals = [f16_bits_to_f32(rows_f16_bits[idx][c]) for idx in sample_idx]
        mean = sum(vals) / float(m)
        centered = [v - mean for v in vals]
        norm_sq = sum(d * d for d in centered)
        inv_norm = (1.0 / math.sqrt(norm_sq)) if norm_sq > 1e-12 else 0.0
        cols.append([d * inv_norm for d in centered])
    corr = [[-2.0] * n_ch for _ in range(n_ch)]
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            dot = sum(x * y for x, y in zip(cols[i], cols[j]))
            corr[i][j] = corr[j][i] = dot
    used = [False] * n_ch
    perm, used[0], cur = [0], True, 0
    for _ in range(1, n_ch):
        row = corr[cur]
        best_idx = max((c for c in range(n_ch) if not used[c]), key=lambda c: row[c])
        perm.append(best_idx)
        used[best_idx] = True
        cur = best_idx
    return perm


@dataclass(frozen=True)
class PackedKvsnTile:
    t_total: int
    n_sink: int
    n_ch: int
    tile_h: int
    n_chunks: int
    sinks_f16_bits: list[list[int]]
    perm: list[int]
    lo_f16_bits: list[int]
    hi_f16_bits: list[int]
    tiles: bytes


def pack_kvsn_v2_tile(
    rows_f16_bits: Sequence[Sequence[int]],
    n_sink: int = KVSN_N_SINK,
    tile_h: int = KVSN_TILE_H,
) -> PackedKvsnTile:
    """Pack [t_total, n_ch] FP16 bit rows into verbatim sinks + permuted u8 tiles."""
    t_total = len(rows_f16_bits)
    if t_total == 0 or tile_h <= 0:
        raise ValueError("invalid t_total or tile_h")
    n_ch = len(rows_f16_bits[0])
    if n_ch == 0 or any(len(r) != n_ch for r in rows_f16_bits):
        raise ValueError("inconsistent or empty channel dimensions")
    if n_sink < 0 or n_sink > KVSN_N_SINK or n_sink > t_total:
        raise ValueError(f"invalid n_sink={n_sink} for t_total={t_total}")
    sinks = [list(rows_f16_bits[i]) for i in range(n_sink)]
    ns_rows = rows_f16_bits[n_sink:]
    t_ns = len(ns_rows)
    if t_ns == 0:
        return PackedKvsnTile(t_total, n_sink, n_ch, tile_h, 0, sinks, [], [], [], b"")
    perm = greedy_corr_perm(ns_rows)
    n_chunks = (t_ns + tile_h - 1) // tile_h
    padded_rows = n_chunks * tile_h
    buf = bytearray(padded_rows * n_ch)
    lo_bits: list[int] = []
    hi_bits: list[int] = []
    for c, orig_c in enumerate(perm):
        vals = [f16_bits_to_f32(ns_rows[t][orig_c]) for t in range(t_ns)]
        lo_b, hi_b = f32_to_f16_bits(min(vals)), f32_to_f16_bits(max(vals))
        lo_bits.append(lo_b)
        hi_bits.append(hi_b)
        lo_f, hi_f = f16_bits_to_f32(lo_b), f16_bits_to_f32(hi_b)
        inv_span = 255.0 / max(hi_f - lo_f, 1e-6)
        for t, v in enumerate(vals):
            buf[t * n_ch + c] = max(0, min(255, int(round((v - lo_f) * inv_span))))
    last_row = bytes(buf[(t_ns - 1) * n_ch : t_ns * n_ch])
    for t in range(t_ns, padded_rows):
        buf[t * n_ch : (t + 1) * n_ch] = last_row
    return PackedKvsnTile(t_total, n_sink, n_ch, tile_h, n_chunks, sinks, perm, lo_bits, hi_bits, bytes(buf))


def unpack_kvsn_v2_tile(packed: PackedKvsnTile) -> list[list[int]]:
    """Unpack KVSN v2 u8 tiles + sidecar back into [t_total, n_ch] FP16 bit rows."""
    expected_len = packed.n_chunks * packed.tile_h * packed.n_ch
    if len(packed.tiles) < expected_len:
        raise ValueError(f"truncated tile buffer: {len(packed.tiles)} < {expected_len}")
    if len(packed.sinks_f16_bits) != packed.n_sink:
        raise ValueError("sink row count mismatch")
    out: list[list[int]] = [list(r) for r in packed.sinks_f16_bits]
    t_ns = packed.t_total - packed.n_sink
    if t_ns == 0:
        return out
    if len(packed.perm) != packed.n_ch or len(packed.lo_f16_bits) != packed.n_ch or len(packed.hi_f16_bits) != packed.n_ch:
        raise ValueError("sidecar length mismatch")
    if sorted(packed.perm) != list(range(packed.n_ch)):
        raise ValueError("perm is not a valid bijection")
    lo_f = [f16_bits_to_f32(b) for b in packed.lo_f16_bits]
    step_f = [(f16_bits_to_f32(hb) - lo_f[c]) / 255.0 for c, hb in enumerate(packed.hi_f16_bits)]
    for t in range(t_ns):
        row = [0] * packed.n_ch
        base = t * packed.n_ch
        for c, orig_c in enumerate(packed.perm):
            row[orig_c] = f32_to_f16_bits(lo_f[c] + float(packed.tiles[base + c]) * step_f[c])
        out.append(row)
    return out


def encode_av1_records(packets: Sequence[bytes]) -> bytes:
    """Frame AV1 packets as repeated [u32_le pkt_size][pkt_bytes] records."""
    out = bytearray()
    for pkt in packets:
        out.extend(struct.pack("<I", len(pkt)))
        out.extend(pkt)
    return bytes(out)


def decode_av1_records(stream: bytes) -> list[bytes]:
    """Parse repeated [u32_le pkt_size][pkt_bytes] records."""
    packets: list[bytes] = []
    off, total = 0, len(stream)
    while off < total:
        if off + 4 > total:
            raise ValueError("truncated AV1 packet length prefix")
        (sz,) = struct.unpack_from("<I", stream, off)
        off += 4
        if off + sz > total:
            raise ValueError(f"truncated AV1 packet payload: need {sz}, have {total - off}")
        packets.append(stream[off : off + sz])
        off += sz
    return packets
