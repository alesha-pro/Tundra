# SPDX-License-Identifier: MIT
"""Cleanroom stdlib reference codec for K4V2 (D=128) asymmetric KV compression."""

from __future__ import annotations

import math
import struct
from typing import Sequence

K4V2_HEAD_DIM = 128
K4V2_DEFAULT_KV_HEADS = 8
K4V2_DEFAULT_GLOBAL_LAYERS = 8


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


def k4_dot_score(query: Sequence[float], packed_k4: bytes, scale_f16_bits: int) -> float:
    """Compute Q.K directly in the FWHT-128 domain without inverting K."""
    q_rot = fwht128(query)
    k_rot = unpack_k4_head(packed_k4, scale_f16_bits, inverse_fwht=False)
    return sum(a * b for a, b in zip(q_rot, k_rot))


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
