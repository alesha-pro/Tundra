# SPDX-License-Identifier: MIT
"""Dense Muse-Glimmer FROST validator and Full-K CD-GPTAQ calibrator scaffold.

Implements:
  1. Native 2D dense FROST metadata/layout validator for Muse-Glimmer-1.5-30B
     (D=6656, FF=19968, 52 layers, no MoE expert or PLE assumptions).
  2. Independent dense 16x128 tile packer and decoder (types 160 and 161)
     with exact decode_max_diff == 0 verification.
  3. Memory-bounded Full-K CD-GPTAQ calibrator scaffold for dense FFN layers:
     - Exact VRAM/RAM budget estimator for D=6656 and FF=19968 (19968^2 Hessian)
     - Streaming chunked Gram accumulation (A^T A and streaming W @ C^T = (W @ Delta^T) @ A)
     - Activation quantizers matching SM86 kernels (a32 K32 FP16 for gate/up, a64 K64 FP32 for down)
     - SwiGLU channel scaling (swi_power, clamped [0.25, 4.0])
     - Hierarchical actorder preserving 128/8 tile boundaries for lossless unpermute
     - FP32 non-TF32 Cholesky with automatic FP64 and optional CPU fallback
     - Sequential Full-K GPTQ + monotonic coordinate descent (cd_passes)
     - Single synthetic layer dry-run mode (--synthetic-layer)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np

# Reuse canonical FROST codebooks from tundra_quantize_frost without importing torch at top level.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.tundra_quantize_frost import FREE, MAG, PROFILES, ZERO  # noqa: E402

FROST3 = 160
FROST4 = 161
TILE_ROWS = 16
TILE_COLS = 128
DEFAULT_HIDDEN = 6656
DEFAULT_FFN = 19968
DEFAULT_LAYERS = 52

PROFILE_TYPES: dict[str, tuple[int, int, int]] = {
    "frost3": (FROST3, FROST3, FROST3),
    "frost3.5": (FROST3, FROST3, FROST4),
    "frost4": (FROST4, FROST4, FROST4),
}

PROFILE_BPW: dict[str, float] = {
    "frost3": 3.7500,
    "frost3.5": (2.0 * 3.7500 + 4.6250) / 3.0,  # 4.0416667 bpw
    "frost4": 4.6250,
}


def frost_row_bytes(qtype: int) -> int:
    if qtype == FROST3:
        return 60
    if qtype == FROST4:
        return 74
    raise ValueError(f"Unsupported FROST qtype: {qtype}")


def frost_tile_bytes(qtype: int) -> int:
    return TILE_ROWS * frost_row_bytes(qtype)


def frost_dense_bytes(qtype: int, n_out: int, k_in: int) -> int:
    if n_out <= 0 or k_in <= 0 or (n_out % TILE_ROWS) != 0 or (k_in % TILE_COLS) != 0:
        raise ValueError(f"Invalid dense FROST shape: N={n_out}, K={k_in}")
    return (n_out // TILE_ROWS) * (k_in // TILE_COLS) * frost_tile_bytes(qtype)


def codebook_table(bits: int, zero: bool = False) -> np.ndarray:
    if bits == 3:
        arr = np.asarray(ZERO if zero else FREE, dtype=np.int8)
        assert arr.shape == (64, 8)
        return arr
    if bits == 4:
        arr = np.asarray(MAG, dtype=np.int8)
        assert arr.shape == (32, 8)
        return arr
    raise ValueError(f"Unsupported FROST bit width: {bits}")


# ---------------------------------------------------------------------------
# Independent Dense Tile Packer & Decoder (NumPy, clean-room bit-exact match)
# ---------------------------------------------------------------------------


def pack_dense_tiles(
    bits: int,
    codes: np.ndarray,
    table_ids: np.ndarray,
    scales_fp16: np.ndarray,
) -> bytes:
    """Pack dense [N, K] codes, [N, K//8] table IDs, and [N, K//128] signed FP16 scales.

    scales_fp16 must be uint16 IEEE-754 half-precision bit patterns where bit 15
    selects codebook bank 0/1 and bits 0..14 hold the positive FP16 magnitude.
    Returns row-group-major [N//16, K//128, tile_bytes] bytes.
    """
    if bits not in (3, 4):
        raise ValueError(f"bits must be 3 or 4, got {bits}")
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    table_ids = np.ascontiguousarray(table_ids, dtype=np.uint8)
    scales_fp16 = np.ascontiguousarray(scales_fp16, dtype=np.uint16)
    if codes.ndim != 2:
        raise ValueError("codes must be 2D [N, K]")
    n_out, k_in = codes.shape
    if (n_out % 16) != 0 or (k_in % 128) != 0:
        raise ValueError(f"N={n_out} must divide 16 and K={k_in} must divide 128")
    if table_ids.shape != (n_out, k_in // 8):
        raise ValueError(f"table_ids shape mismatch: {table_ids.shape}")
    if scales_fp16.shape != (n_out, k_in // 128):
        raise ValueError(f"scales_fp16 shape mismatch: {scales_fp16.shape}")
    max_code = 7 if bits == 3 else 15
    max_tid = 31 if bits == 3 else 15
    if int(codes.max(initial=0)) > max_code:
        raise ValueError(f"codes exceed max {max_code} for FROST{bits}")
    if int(table_ids.max(initial=0)) > max_tid:
        raise ValueError(f"table_ids exceed max {max_tid} for FROST{bits}")

    n_rg = n_out // 16
    n_kt = k_in // 128
    # Reshape to [n_rg, n_kt, 2 (row_hi), 8 (r), 2 (half), 2 (j_hi), 4 (cg), 8 (v)]
    c_view = (
        codes.reshape(n_rg, 2, 8, n_kt, 2, 2, 4, 8)
        .transpose(0, 3, 4, 2, 6, 5, 1, 7)  # [n_rg, n_kt, half, r, cg, j_hi, j_lo, v]
        .reshape(n_rg, n_kt, 2, 32, 4, 8)  # [n_rg, n_kt, half, lane, j, v]
        .astype(np.uint32)
    )
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, None, None, :]
    words = np.bitwise_or.reduce(c_view << shifts, axis=-1)  # [n_rg, n_kt, half, lane, 4]

    t_view = (
        table_ids.reshape(n_rg, 2, 8, n_kt, 2, 2, 4)
        .transpose(0, 3, 4, 2, 6, 5, 1)
        .reshape(n_rg, n_kt, 2, 32, 4)
        .astype(np.uint16)
    )
    j_shifts = (np.arange(4, dtype=np.uint16) * 4)[None, None, None, None, :]
    t_low = np.bitwise_or.reduce((t_view & 15) << j_shifts, axis=-1)  # [n_rg, n_kt, 2, 32]

    # Scales: [n_rg, 2, 8, n_kt] -> [n_rg, n_kt, 8, 2] -> uint32 [n_rg, n_kt, 8]
    s_view = (
        scales_fp16.reshape(n_rg, 2, 8, n_kt)
        .transpose(0, 3, 2, 1)
        .astype(np.uint32)
    )
    s_packed = s_view[..., 0] | (s_view[..., 1] << 16)  # [n_rg, n_kt, 8]

    tb = 960 if bits == 3 else 1184
    out = np.empty((n_rg, n_kt, tb), dtype=np.uint8)
    if bits == 3:
        t_hi_bits = ((t_view >> 4) & 1).astype(np.uint8)  # [n_rg, n_kt, 2, 32, 4]
        hi_shifts = (np.arange(4, dtype=np.uint8))[None, None, None, :]
        hi0 = np.bitwise_or.reduce(t_hi_bits[:, :, 0] << hi_shifts, axis=-1)
        hi1 = np.bitwise_or.reduce(t_hi_bits[:, :, 1] << (hi_shifts + 4), axis=-1)
        hi = (hi0 | hi1).astype(np.uint8)  # [n_rg, n_kt, 32]

        for half in range(2):
            a0 = words[:, :, half, :, 0]
            a1 = words[:, :, half, :, 1]
            a2 = words[:, :, half, :, 2]
            a3 = words[:, :, half, :, 3]
            x = a0 | ((a3 & np.uint32(0x11111111)) << np.uint32(3))
            y = a1 | ((a3 & np.uint32(0x22222222)) << np.uint32(2))
            z = a2 | ((a3 & np.uint32(0x44444444)) << np.uint32(1))
            xy = np.ascontiguousarray(np.stack([x, y], axis=-1), dtype="<u4").reshape(n_rg, n_kt, 64)
            z_c = np.ascontiguousarray(z, dtype="<u4")
            t_low_c = np.ascontiguousarray(t_low[:, :, half], dtype="<u2")
            base = half * 448
            out[:, :, base : base + 256] = xy.view(np.uint8)
            out[:, :, base + 256 : base + 384] = z_c.view(np.uint8)
            out[:, :, base + 384 : base + 448] = t_low_c.view(np.uint8)
        out[:, :, 896:928] = hi
        out[:, :, 928:960] = np.ascontiguousarray(s_packed, dtype="<u4").view(np.uint8)
    else:
        for half in range(2):
            q = np.ascontiguousarray(words[:, :, half], dtype="<u4").reshape(n_rg, n_kt, 128)
            t_low_c = np.ascontiguousarray(t_low[:, :, half], dtype="<u2")
            base = half * 576
            out[:, :, base : base + 512] = q.view(np.uint8)
            out[:, :, base + 512 : base + 576] = t_low_c.view(np.uint8)
        out[:, :, 1152:1184] = np.ascontiguousarray(s_packed, dtype="<u4").view(np.uint8)
    return out.tobytes()


def decode_dense_tiles(
    buf: bytes | memoryview,
    bits: int,
    n_out: int,
    k_in: int,
    book: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independently decode packed dense FROST tiles into integer levels [N, K]
    and FP32 scales [N, K//128]. Mirrors C++ tundra::frost::decode()."""
    if bits not in (3, 4):
        raise ValueError(f"bits must be 3 or 4, got {bits}")
    qtype = FROST3 if bits == 3 else FROST4
    expected_bytes = frost_dense_bytes(qtype, n_out, k_in)
    if len(buf) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes, got {len(buf)}")
    n_rg = n_out // 16
    n_kt = k_in // 128
    tb = frost_tile_bytes(qtype)
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_rg, n_kt, tb)

    # Extract scales [n_rg, n_kt, 8, 2] -> [n_rg, 2, 8, n_kt] -> [N, n_kt]
    s_u16 = (
        np.ascontiguousarray(raw[:, :, tb - 32 : tb])
        .view("<u2")
        .reshape(n_rg, n_kt, 8, 2)
    )
    bank = (s_u16 >> np.uint16(15)).astype(np.int32)  # [n_rg, n_kt, 8, 2]
    mag_u16 = (s_u16 & np.uint16(0x7FFF)).astype("<u2")
    scales_f32 = mag_u16.view(np.float16).astype(np.float32)  # [n_rg, n_kt, 8, 2]
    scales_out = scales_f32.transpose(0, 3, 2, 1).reshape(n_out, n_kt)

    words = np.empty((n_rg, n_kt, 2, 32, 4), dtype=np.uint32)
    t_idx = np.empty((n_rg, n_kt, 2, 32, 4), dtype=np.int32)
    if bits == 3:
        hi = raw[:, :, 896:928].astype(np.int32)
        for half in range(2):
            base = half * 448
            xy = (
                np.ascontiguousarray(raw[:, :, base : base + 256])
                .view("<u4")
                .reshape(n_rg, n_kt, 32, 2)
            )
            z = (
                np.ascontiguousarray(raw[:, :, base + 256 : base + 384])
                .view("<u4")
                .reshape(n_rg, n_kt, 32)
            )
            t_low = (
                np.ascontiguousarray(raw[:, :, base + 384 : base + 448])
                .view("<u2")
                .reshape(n_rg, n_kt, 32)
                .astype(np.int32)
            )
            x, y = xy[..., 0], xy[..., 1]
            words[:, :, half, :, 0] = x & np.uint32(0x77777777)
            words[:, :, half, :, 1] = y & np.uint32(0x77777777)
            words[:, :, half, :, 2] = z & np.uint32(0x77777777)
            words[:, :, half, :, 3] = (
                ((x >> np.uint32(3)) & np.uint32(0x11111111))
                | ((y >> np.uint32(2)) & np.uint32(0x22222222))
                | ((z >> np.uint32(1)) & np.uint32(0x44444444))
            )
            for j in range(4):
                t_idx[:, :, half, :, j] = ((t_low >> (4 * j)) & 15) | (
                    ((hi >> (4 * half + j)) & 1) << 4
                )
    else:
        for half in range(2):
            base = half * 576
            words[:, :, half] = (
                np.ascontiguousarray(raw[:, :, base : base + 512])
                .view("<u4")
                .reshape(n_rg, n_kt, 32, 4)
            )
            t_low = (
                np.ascontiguousarray(raw[:, :, base + 512 : base + 576])
                .view("<u2")
                .reshape(n_rg, n_kt, 32)
                .astype(np.int32)
            )
            for j in range(4):
                t_idx[:, :, half, :, j] = (t_low >> (4 * j)) & 15

    # Unpack 8 nibbles per 32-bit word: [n_rg, n_kt, 2, 32, 4, 8]
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, None, None, :]
    nib = ((words[..., None] >> shifts) & np.uint32(15)).astype(np.int32)

    # Reshape lane -> (r=8, cg=4), j -> (j_hi=2, j_lo=2)
    nib = nib.reshape(n_rg, n_kt, 2, 8, 4, 2, 2, 8)
    t_idx = t_idx.reshape(n_rg, n_kt, 2, 8, 4, 2, 2)
    # bank is [n_rg, n_kt, 8 (r), 2 (j_lo)] -> broadcast to [n_rg, n_kt, 1, 8, 1, 1, 2]
    b_bcast = bank[:, :, None, :, None, None, :]
    bank_stride = 32 if bits == 3 else 16
    row_table = t_idx + b_bcast * bank_stride  # [n_rg, n_kt, 2, 8, 4, 2, 2]
    flat_book = np.asarray(book, dtype=np.int32)
    levels = flat_book[row_table[..., None], nib & 7]
    if bits == 4:
        levels = np.where((nib & 8) != 0, -levels, levels)

    # Transpose back to [n_rg, j_lo(2), r(8), n_kt, half(2), j_hi(2), cg(4), v(8)] -> [N, K]
    levels_out = (
        levels.transpose(0, 6, 3, 1, 2, 5, 4, 7).reshape(n_out, k_in).astype(np.int32)
    )
    return levels_out, scales_out


# ---------------------------------------------------------------------------
# Dense Muse-Glimmer FROST GGUF Metadata & Layout Validator
# ---------------------------------------------------------------------------


def validate_dense_frost_gguf(path: Path) -> dict[str, Any]:
    """Validate a dense Muse-Glimmer FROST GGUF v3 file header and tensor layout."""
    path = Path(path)
    with path.open("rb") as h:
        file_size = h.seek(0, 2)
        h.seek(0)

        def read(n: int) -> bytes:
            b = h.read(n)
            if len(b) != n:
                raise ValueError("Truncated GGUF header")
            return b

        def num(fmt: str):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def read_str() -> str:
            return read(num("Q")).decode("utf-8")

        def read_val(vtype: int):
            if vtype == 8:
                return read_str()
            if vtype == 9:
                et, cnt = num("I"), num("Q")
                if et == 9 or cnt > (1 << 24):
                    raise ValueError("Invalid GGUF array metadata")
                if et == 1 and cnt <= 4096:
                    return np.frombuffer(read(cnt), dtype=np.int8).copy()
                if et == 8:
                    return [read_str() for _ in range(cnt)]
                fmt = "BbHhIif?xxQqd"[et]
                elem_sz = struct.calcsize("<" + fmt)
                raw = read(elem_sz * cnt)
                if cnt <= 1024:
                    return list(struct.unpack("<" + fmt * cnt, raw))
                return None
            return num("BbHhIif?xxQqd"[vtype])

        if read(4) != b"GGUF":
            raise ValueError("Bad GGUF magic")
        version = num("I")
        if version != 3:
            raise ValueError(f"Expected GGUF v3, got v{version}")
        n_tensors = num("Q")
        n_kv = num("Q")

        meta: dict[str, Any] = {}
        meta_types: dict[str, int] = {}
        for _ in range(n_kv):
            key = read_str()
            vt = num("I")
            meta_types[key] = vt
            meta[key] = read_val(vt)

        arch = meta.get("general.architecture")
        if arch != "muse-glimmer":
            raise ValueError(f"Expected general.architecture='muse-glimmer', got {arch!r}")
        alignment = int(meta.get("general.alignment", 32))
        if alignment <= 0 or (alignment % 16) != 0:
            raise ValueError(f"general.alignment={alignment} must be a positive multiple of 16")

        if meta.get("tundra.frost.version") != 1 or meta_types.get("tundra.frost.version") != 4:
            raise ValueError("Missing or invalid tundra.frost.version (expected U32=1)")
        profile = meta.get("tundra.frost.profile")
        if profile not in PROFILE_TYPES:
            raise ValueError(f"Invalid tundra.frost.profile={profile!r}")
        method = meta.get("tundra.frost.method")
        if not isinstance(method, str) or not method:
            raise ValueError(f"Invalid tundra.frost.method={method!r}")

        cb3 = meta.get("tundra.frost.codebook3")
        cb4 = meta.get("tundra.frost.codebook4")
        if cb3 is not None:
            if not isinstance(cb3, np.ndarray) or cb3.dtype != np.int8 or cb3.size != 512:
                raise ValueError("tundra.frost.codebook3 must be I8[512]")
            if int(cb3.min()) < -127:
                raise ValueError("tundra.frost.codebook3 contains invalid level < -127")
        if cb4 is not None:
            if not isinstance(cb4, np.ndarray) or cb4.dtype != np.int8 or cb4.size != 256:
                raise ValueError("tundra.frost.codebook4 must be I8[256]")
            if int(cb4.min()) < 0:
                raise ValueError("tundra.frost.codebook4 contains negative magnitude")

        tensors = []
        seen: set[str] = set()
        for _ in range(n_tensors):
            name = read_str()
            if name in seen:
                raise ValueError(f"Duplicate tensor: {name}")
            seen.add(name)
            nd = num("I")
            if nd == 0 or nd > 4:
                raise ValueError(f"Invalid ndims={nd} for {name}")
            dims = tuple(num("Q") for _ in range(nd))
            qtype = num("I")
            offset = num("Q")
            tensors.append((name, dims, qtype, offset))

        data_start = ((h.tell() + alignment - 1) // alignment) * alignment
        if data_start > file_size:
            raise ValueError("GGUF data_start past EOF")

        expected_g, expected_u, expected_d = PROFILE_TYPES[profile]
        frost_tensors = []
        spans: list[tuple[int, int, str]] = []
        for name, dims, qtype, offset in tensors:
            if qtype not in (FROST3, FROST4):
                continue
            if "_exps." in name:
                raise ValueError(f"Unexpected MoE expert tensor in dense Glimmer GGUF: {name}")
            if len(dims) < 2 or any(d != 1 for d in dims[2:]):
                raise ValueError(f"Dense FROST tensor must be 2D [K, N]: {name} {dims}")
            k_in, n_out = int(dims[0]), int(dims[1])
            if name.endswith(".ffn_gate.weight"):
                want_type = expected_g
            elif name.endswith(".ffn_up.weight"):
                want_type = expected_u
            elif name.endswith(".ffn_down.weight"):
                want_type = expected_d
            else:
                raise ValueError(f"Non-FFN tensor typed as FROST: {name}")
            if qtype != want_type:
                raise ValueError(
                    f"Tensor {name} has qtype={qtype}, expected {want_type} for profile {profile}"
                )
            need = frost_dense_bytes(qtype, n_out, k_in)
            if (offset % 16) != 0 or ((data_start + offset) % 16) != 0:
                raise ValueError(f"FROST tensor {name} is not 16-byte aligned")
            if offset + need > file_size - data_start:
                raise ValueError(f"FROST tensor {name} payload exceeds file bounds")
            spans.append((offset, offset + need, name))
            frost_tensors.append((name, (k_in, n_out), qtype, need))

        spans.sort()
        for i in range(1, len(spans)):
            if spans[i - 1][1] > spans[i][0]:
                raise ValueError(
                    f"Overlapping FROST tensors: {spans[i - 1][2]} and {spans[i][2]}"
                )

    return {
        "architecture": arch,
        "alignment": alignment,
        "profile": profile,
        "method": method,
        "frost_tensor_count": len(frost_tensors),
        "frost_bytes": sum(item[3] for item in frost_tensors),
    }


# ---------------------------------------------------------------------------
# Exact Full-K CD-GPTAQ Memory Budget Planner for Dense Glimmer (D=6656, FF=19968)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectionMemoryBudget:
    role: str
    n_out: int
    k_in: int
    chunk_tokens: int
    hessian_fp32_gib: float
    hessian_fp64_gib: float
    weight_fp32_gib: float
    w_ct_stream_fp32_gib: float
    saved_by_streaming_c_gib: float
    stage1_accum_peak_gib: float
    stage2_chol_fp32_peak_gib: float
    stage2_chol_fp64_gpu_peak_gib: float
    stage2_chol_cpu_fallback_gpu_gib: float
    stage3_cd_peak_gib: float
    fits_fp32_on_vram: bool
    fits_fp64_on_vram: bool
    recommended_chol_device: str


def estimate_full_k_memory(
    hidden: int = DEFAULT_HIDDEN,
    ffn: int = DEFAULT_FFN,
    chunk_tokens: int = 2048,
    vram_budget_gib: float = 24.0,
    cusolver_workspace_gib: float = 1.5,
) -> dict[str, ProjectionMemoryBudget]:
    """Compute exact working-set GiB budgets for Full-K CD-GPTAQ on dense FFN.

    Key memory optimization for down (K=19968):
      Never materialize full C = A^T (X - A) of shape [19968, 19968] (1.485 GiB).
      Instead stream W @ C^T = sum_chunk (W @ (X_c - A_c)^T) @ A_c of shape
      [N, K] = [6656, 19968] (0.495 GiB), saving 0.990 GiB and one 19968^2 GEMM.
    """
    gib = float(1 << 30)
    out: dict[str, ProjectionMemoryBudget] = {}
    for role, n_out, k_in in [("gate_up", ffn, hidden), ("down", hidden, ffn)]:
        h_f32 = (k_in * k_in * 4) / gib
        h_f64 = (k_in * k_in * 8) / gib
        w_f32 = (n_out * k_in * 4) / gib
        w_ct = w_f32  # [N, K] FP32
        saved_c = max(0.0, h_f32 - w_ct)
        chunk_acts = (2 * chunk_tokens * k_in * 4 + n_out * chunk_tokens * 4) / gib

        # Stage 1: W + H + W@C^T + streaming chunk buffers
        stage1 = w_f32 + h_f32 + w_ct + chunk_acts
        # Stage 2 (FP32 GPU Cholesky): H + L + H_inv/U + W + W@C^T + cuSOLVER ws
        stage2_f32 = 3.0 * h_f32 + 2.0 * w_f32 + cusolver_workspace_gib
        # Stage 2 (FP64 GPU Cholesky fallback): H_f64 + L_f64 + H_inv_f64 + W_f32 + ws
        stage2_f64 = 3.0 * h_f64 + w_f32 + cusolver_workspace_gib
        # Stage 2 (CPU Cholesky fallback): keep only W_f32 + W*_f32 on GPU while CPU solves H
        stage2_cpu = 2.0 * w_f32 + 0.5
        # Stage 3 (Coordinate Descent): H_perm + W* + W_hat + G + K128 block scratch
        block_ws = (128 * k_in * 4 + 3 * n_out * 128 * 4) / gib
        stage3_cd = h_f32 + 3.0 * w_f32 + block_ws

        usable = vram_budget_gib * 0.90  # reserve 10% for PyTorch caching allocator headroom
        fits_f32 = max(stage1, stage2_f32, stage3_cd) <= usable
        fits_f64 = max(stage1, stage2_f64, stage3_cd) <= usable
        rec = "cuda" if fits_f64 else "cpu"
        out[role] = ProjectionMemoryBudget(
            role=role,
            n_out=n_out,
            k_in=k_in,
            chunk_tokens=chunk_tokens,
            hessian_fp32_gib=round(h_f32, 4),
            hessian_fp64_gib=round(h_f64, 4),
            weight_fp32_gib=round(w_f32, 4),
            w_ct_stream_fp32_gib=round(w_ct, 4),
            saved_by_streaming_c_gib=round(saved_c, 4),
            stage1_accum_peak_gib=round(stage1, 4),
            stage2_chol_fp32_peak_gib=round(stage2_f32, 4),
            stage2_chol_fp64_gpu_peak_gib=round(stage2_f64, 4),
            stage2_chol_cpu_fallback_gpu_gib=round(stage2_cpu, 4),
            stage3_cd_peak_gib=round(stage3_cd, 4),
            fits_fp32_on_vram=fits_f32,
            fits_fp64_on_vram=fits_f64,
            recommended_chol_device=rec,
        )
    return out


# ---------------------------------------------------------------------------
# Full-K CD-GPTAQ Calibrator Scaffold (PyTorch, GPU/CPU memory-bounded)
# ---------------------------------------------------------------------------


def quantize_act_a32(x):
    """K32 Q8_1 fake-quant matching frost_dense.cu quantize_bf16_a32_kernel."""
    import torch as t

    if x.size(-1) % 32 != 0:
        raise ValueError("a32 requires K divisible by 32")
    v = x.float().reshape(-1, 32)
    peak = v.abs().amax(dim=1, keepdim=True)
    d = (peak / 127.0).clamp_max(65504.0).half().float()
    inv = t.where(d > 0.0, 1.0 / d, t.zeros_like(d))
    q = (v * inv).round().clamp_(-127.0, 127.0)
    return (q * d).view_as(x)


def quantize_act_a64(x):
    """K64 Q8Pair fake-quant matching frost_dense.cu quantize_bf16_a64_kernel."""
    import torch as t

    if x.size(-1) % 64 != 0:
        raise ValueError("a64 requires K divisible by 64")
    v = x.float().reshape(-1, 64)
    peak = v.abs().amax(dim=1, keepdim=True)
    d = peak / t.full_like(peak, 127.0)
    inv = t.where(d > 0.0, d.reciprocal(), t.zeros_like(d))
    q = (v * inv).round().clamp_(-127.0, 127.0)
    return (q * d).view_as(x)


def compute_swi_scale(h_abs_mean, swi_power: float = 0.45):
    """Compute per-channel SwiGLU smooth scale clamped to [0.25, 4.0]."""
    import torch as t

    mean_val = h_abs_mean.float().mean().clamp_min(1e-8)
    ratio = (h_abs_mean.float() / mean_val).clamp_min(0.01)
    return ratio.pow(swi_power).clamp_(0.25, 4.0)


def build_hierarchical_actorder(diag_h):
    """Build a column permutation preserving K128 and K8 tile boundaries.

    Sorts K128 blocks by descending mean diag_h, then sorts the 16 K8 subgroups
    within each K128 block by descending mean diag_h, then sorts the 8 elements
    within each K8 subgroup by descending diag_h. Because all 8 elements of a K8
    subgroup share one table selector and all 16 K8 subgroups of a K128 block
    share one FP16 scale, unpermuting codes/table_ids/scales back to original
    column order is 100% lossless (decode_max_diff == 0).
    """
    import torch as t

    k = int(diag_h.numel())
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"Hierarchical actorder requires K % 128 == 0, got {k}")
    device = diag_h.device
    n_k128 = k // 128
    d3 = diag_h.float().reshape(n_k128, 16, 8)
    # 1) Order K128 blocks
    p128 = d3.mean(dim=(1, 2)).argsort(descending=True, stable=True)  # [n_k128]
    d3_1 = d3[p128]
    # 2) Order K8 subgroups inside each K128 block
    p8 = d3_1.mean(dim=2).argsort(dim=1, descending=True, stable=True)  # [n_k128, 16]
    d3_2 = t.gather(d3_1, 1, p8.unsqueeze(-1).expand(-1, -1, 8))
    # 3) Order elements inside each K8 subgroup
    p1 = d3_2.argsort(dim=2, descending=True, stable=True)  # [n_k128, 16, 8]

    # Compose global column permutation perm[new_idx] = old_idx
    base128 = (p128 * 128)[:, None, None]
    base8 = (p8 * 8)[:, :, None]
    perm = (base128 + base8 + p1).reshape(k)
    inv_perm = t.empty_like(perm)
    inv_perm[perm] = t.arange(k, device=device, dtype=perm.dtype)
    return perm, inv_perm, p128, p8, p1


def _fit_k128_block(w_block, bits: int, book_t, diag_weights=None):
    """Fit one [N, 128] block to FROST3 or FROST4 codes, K8 table IDs, and signed FP16 scales.

    Vectorized across all N rows on GPU/CPU. Returns:
      q_block:    [N, 128] float32 dequantized block
      codes:      [N, 128] uint8 (0..7 for FROST3, 0..15 for FROST4)
      tids:       [N, 16]  uint8 (0..31 for FROST3, 0..15 for FROST4)
      scales_u16: [N]      uint16 signed FP16 (sign bit = bank 0/1)
    """
    import torch as t

    n_out, k_blk = w_block.shape
    assert k_blk == 128
    device = w_block.device
    w_f = w_block.float()
    if diag_weights is None:
        wt = t.ones((1, 16, 8), device=device, dtype=t.float32)
    else:
        wt = diag_weights.float().reshape(1, 16, 8).clamp_min(1e-12)

    levels_per_bank = 32 if bits == 3 else 16
    book_f = book_t.float().to(device)  # [2*levels_per_bank, 8]
    mids = 0.5 * (book_f[:, :-1] + book_f[:, 1:])  # [2*L, 7]

    base_s = (w_f.abs().amax(dim=1) / 127.0).clamp_min(2.0 ** -24)  # [N]
    starts = (1.0, 0.91, 0.82, 0.71, 1.12, 0.60)

    best_cost = t.full((n_out,), float("inf"), device=device, dtype=t.float32)
    best_s = base_s.clone()
    best_bank = t.zeros((n_out,), device=device, dtype=t.int64)
    best_tids = t.zeros((n_out, 16), device=device, dtype=t.int64)
    best_codes = t.zeros((n_out, 16, 8), device=device, dtype=t.int64)
    best_q = t.zeros((n_out, 16, 8), device=device, dtype=t.float32)

    w_g = w_f.reshape(n_out, 16, 8)  # [N, 16, 8]

    def eval_bank_scale(bank_id: int, s_vec):
        s_fp16 = s_vec.clamp_min(2.0 ** -24).half().float()  # [N]
        vs = w_g / s_fp16[:, None, None]  # [N, 16, 8]
        b_start = bank_id * levels_per_bank
        b_end = b_start + levels_per_bank
        b_vals = book_f[b_start:b_end]  # [L, 8]
        b_mids = mids[b_start:b_end]  # [L, 7]

        # Vectorize over chunks of rows to cap temporary VRAM at ~40 MiB.
        row_chunk = 512 if n_out > 512 else n_out
        out_cost = t.empty((n_out,), device=device, dtype=t.float32)
        out_tid = t.empty((n_out, 16), device=device, dtype=t.int64)
        out_code = t.empty((n_out, 16, 8), device=device, dtype=t.int64)
        out_q = t.empty((n_out, 16, 8), device=device, dtype=t.float32)

        for r0 in range(0, n_out, row_chunk):
            r1 = min(n_out, r0 + row_chunk)
            vc = vs[r0:r1]  # [C, 16, 8]
            if bits == 4:
                v_cmp = vc.abs()
                neg = vc < 0
            else:
                v_cmp = vc
                neg = None
            # Compare [C, 16, 1, 8, 1] > [1, 1, L, 1, 7] -> code idx in 0..7
            k_idx = (v_cmp[:, :, None, :, None] > b_mids[None, None, :, None, :]).sum(dim=-1)
            # Gather quantized magnitudes/levels: b_vals[L, 8] indexed by k_idx [C, 16, L, 8]
            q_cand = t.gather(
                b_vals[None, None, :, :].expand(r1 - r0, 16, -1, -1),
                dim=-1,
                index=k_idx,
            )
            if bits == 4:
                q_signed = t.where(neg[:, :, None, :], -q_cand, q_cand)
            else:
                q_signed = q_cand
            err = ((vc[:, :, None, :] - q_signed).square() * wt[:, :, None, :]).sum(dim=-1)  # [C, 16, L]
            min_err, pick = err.min(dim=-1)  # [C, 16]
            out_cost[r0:r1] = min_err.sum(dim=-1) * (s_fp16[r0:r1] * s_fp16[r0:r1])
            out_tid[r0:r1] = pick
            pick_exp = pick[:, :, None, None].expand(-1, -1, 1, 8)
            sel_k = t.gather(k_idx, dim=2, index=pick_exp).squeeze(2)
            sel_q = t.gather(q_signed, dim=2, index=pick_exp).squeeze(2)
            if bits == 4:
                sel_code = t.where(neg, sel_k + 8, sel_k)
            else:
                sel_code = sel_k
            out_code[r0:r1] = sel_code
            out_q[r0:r1] = sel_q * s_fp16[r0:r1, None, None]
        return s_fp16, out_cost, out_tid, out_code, out_q

    for bank_id in (0, 1):
        for mult in starts:
            s_fp16, cost, tid, code, q_val = eval_bank_scale(bank_id, base_s * mult)
            better = cost < best_cost
            if better.any():
                best_cost = t.where(better, cost, best_cost)
                best_s = t.where(better, s_fp16, best_s)
                best_bank = t.where(better, t.full_like(best_bank, bank_id), best_bank)
                best_tids = t.where(better[:, None], tid, best_tids)
                best_codes = t.where(better[:, None, None], code, best_codes)
                best_q = t.where(better[:, None, None], q_val, best_q)

    # Two scale refit steps per row using each row's winning bank/table assignment.
    for _ in range(2):
        q_int = best_q / best_s[:, None, None].clamp_min(2.0 ** -24)
        cross = (wt * w_g * q_int).sum(dim=(1, 2))
        sq = (wt * q_int * q_int).sum(dim=(1, 2)).clamp_min(1e-30)
        s_refit = (cross / sq).clamp_min(2.0 ** -24)
        for bank_id in (0, 1):
            mask = best_bank == bank_id
            if not mask.any():
                continue
            s_fp16, cost, tid, code, q_val = eval_bank_scale(bank_id, s_refit)
            better = mask & (cost < best_cost)
            if better.any():
                best_cost = t.where(better, cost, best_cost)
                best_s = t.where(better, s_fp16, best_s)
                best_tids = t.where(better[:, None], tid, best_tids)
                best_codes = t.where(better[:, None, None], code, best_codes)
                best_q = t.where(better[:, None, None], q_val, best_q)

    s_i32 = best_s.half().view(t.int16).to(t.int32) & 0x7FFF
    s_i32 = t.where(best_bank == 1, s_i32 | 0x8000, s_i32)
    s_u16 = s_i32.to(t.uint16)
    return (
        best_q.reshape(n_out, 128),
        best_codes.reshape(n_out, 128).to(t.uint8),
        best_tids.to(t.uint8),
        s_u16,
    )


def safe_cholesky_gptq(H_perm, WCt_perm, ridge: float = 0.02, shrink: float = 0.0, chol_device: str = "auto"):
    """Compute regularized Cholesky L, W_corr = WCt @ H^-1, and GPTQ upper factor U.

    Tries FP32 (TF32 disabled) first; automatically falls back to FP64 (and CPU if
    requested or on CUDA OOM) while validating finiteness and Cholesky info == 0.
    """
    import torch as t

    k = H_perm.size(0)
    H_sym = 0.5 * (H_perm + H_perm.T)
    diag = H_sym.diagonal()
    diag_mean = float(diag.mean().clamp_min(1e-8).item())
    if shrink > 0.0:
        H_reg = (1.0 - shrink) * H_sym
        H_reg.diagonal().add_(shrink * diag)
    else:
        H_reg = H_sym.clone()
    H_reg.diagonal().add_(ridge * diag_mean + 1e-10)

    use_cpu = (chol_device == "cpu") or (not H_perm.is_cuda)
    attempts = []
    if not use_cpu:
        attempts.extend([("cuda", t.float32, 1.0), ("cuda", t.float64, 1.0), ("cuda", t.float64, 4.0)])
    attempts.extend([("cpu", t.float64, 1.0), ("cpu", t.float64, 4.0), ("cpu", t.float64, 16.0)])

    last_err = ""
    for dev_name, dtype, mult in attempts:
        try:
            dev = t.device(dev_name)
            H_try = H_reg.to(device=dev, dtype=dtype)
            if mult > 1.0:
                H_try.diagonal().add_((mult - 1.0) * ridge * diag_mean + 1e-8)
            L, info = t.linalg.cholesky_ex(H_try)
            if int(info.item()) != 0 or not bool(t.isfinite(L).all().item()):
                last_err = f"cholesky_ex info={int(info.item())} on {dev_name}/{dtype}"
                del H_try, L
                continue
            wct_dev = WCt_perm.to(device=dev, dtype=dtype)
            w_corr = t.cholesky_solve(wct_dev.T, L).T.to(device=H_perm.device, dtype=t.float32)
            del wct_dev
            H_inv = t.cholesky_inverse(L)
            del L
            # Upper triangular Cholesky of H^-1: H^-1 = U^T U -> U = cholesky(H^-1, upper=True)
            U, u_info = t.linalg.cholesky_ex(0.5 * (H_inv + H_inv.T), upper=True)
            del H_inv
            if int(u_info.item()) != 0 or not bool(t.isfinite(U).all().item()):
                last_err = f"upper cholesky_ex info={int(u_info.item())} on {dev_name}/{dtype}"
                del U, H_try
                continue
            U_out = U.to(device=H_perm.device, dtype=t.float32)
            H_out = H_try.to(device=H_perm.device, dtype=t.float32)
            del U, H_try
            if not (t.isfinite(w_corr).all() and t.isfinite(U_out).all()):
                last_err = f"non-finite output on {dev_name}/{dtype}"
                continue
            return H_out, w_corr, U_out, f"{dev_name}:{str(dtype).split('.')[-1]}:ridge_x{mult:g}"
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                last_err = f"OOM on {dev_name}/{dtype}"
                if t.cuda.is_available():
                    t.cuda.empty_cache()
                continue
            raise
    raise RuntimeError(f"Cholesky failed for K={k}: {last_err}")


def quantize_matrix_full_k_cd_gptaq(
    w_fp32,
    activations_iter,
    *,
    bits: int,
    zero: bool,
    act_mode: str,
    ridge: float = 0.02,
    shrink: float = 0.0,
    cd_passes: int = 3,
    chol_device: str = "auto",
    verify_decode: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Run memory-bounded Full-K CD-GPTAQ on one dense matrix W [N, K].

    activations_iter yields FP32/BF16 chunks X_c of shape [T_c, K] (kept bounded
    by chunk_tokens so peak VRAM never holds full [T, K] activations).
    """
    import torch as t

    t0 = time.monotonic()
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    device = w_fp32.device
    n_out, k_in = int(w_fp32.shape[0]), int(w_fp32.shape[1])
    if (n_out % 16) != 0 or (k_in % 128) != 0:
        raise ValueError(f"Dense FROST requires N%16==0, K%128==0; got ({n_out}, {k_in})")
    if act_mode not in ("a32", "a64"):
        raise ValueError(f"act_mode must be 'a32' or 'a64', got {act_mode!r}")

    q_fn = quantize_act_a32 if act_mode == "a32" else quantize_act_a64
    book_np = codebook_table(bits, zero=zero)
    book_t = t.tensor(book_np, device=device, dtype=t.int8)

    # Stage 1: Streaming chunked accumulation of H = A^T A and W@C^T = (W @ Delta^T) @ A
    H = t.zeros((k_in, k_in), device=device, dtype=t.float32)
    WCt = t.zeros((n_out, k_in), device=device, dtype=t.float32)
    total_tokens = 0
    for chunk in activations_iter:
        xc = chunk.to(device=device, dtype=t.float32, non_blocking=True)
        ac = q_fn(xc)
        delta = xc - ac
        H.addmm_(ac.T, ac)
        # Streaming W @ C^T avoids materializing a second K x K matrix.
        w_delta_t = t.mm(w_fp32, delta.T)  # [N, T_c]
        WCt.addmm_(w_delta_t, ac)  # [N, K]
        total_tokens += int(xc.size(0))
        del xc, ac, delta, w_delta_t

    if total_tokens <= 0:
        raise ValueError("Empty activation stream")
    inv_tok = 1.0 / float(total_tokens)
    H.mul_(inv_tok)
    WCt.mul_(inv_tok)

    # Stage 2: Hierarchical 128/8 actorder + regularized Cholesky + GPTQ inverse factor
    perm, inv_perm, p128, p8, p1 = build_hierarchical_actorder(H.diagonal())
    H_perm = H.index_select(0, perm).index_select(1, perm)
    del H
    W_perm = w_fp32.index_select(1, perm)
    WCt_perm = WCt.index_select(1, perm)
    del WCt

    H_reg, w_corr, U, chol_info = safe_cholesky_gptq(
        H_perm, WCt_perm, ridge=ridge, shrink=shrink, chol_device=chol_device
    )
    del H_perm, WCt_perm
    W_star = W_perm + w_corr
    del W_perm, w_corr

    # Stage 3a: Sequential Full-K GPTQ over K128 blocks using full upper factor U
    n_k128 = k_in // 128
    W_work = W_star.clone()
    W_hat = t.empty_like(W_star)
    codes_perm = t.empty((n_out, k_in), device=device, dtype=t.uint8)
    tids_perm = t.empty((n_out, k_in // 8), device=device, dtype=t.uint8)
    scales_perm = t.empty((n_out, n_k128), device=device, dtype=t.uint16)

    diag_h_reg = H_reg.diagonal()
    for b_idx in range(n_k128):
        c0 = b_idx * 128
        c1 = c0 + 128
        w_blk = W_work[:, c0:c1]
        q_blk, c_blk, tid_blk, s_blk = _fit_k128_block(
            w_blk, bits, book_t, diag_weights=diag_h_reg[c0:c1]
        )
        W_hat[:, c0:c1] = q_blk
        codes_perm[:, c0:c1] = c_blk
        tids_perm[:, b_idx * 16 : (b_idx + 1) * 16] = tid_blk
        scales_perm[:, b_idx] = s_blk

        if c1 < k_in:
            # Propagate exact block error across remaining K128 blocks:
            # err_u = (W_blk - Q_blk) @ U_BB^{-1}, W_rem -= err_u @ U_{B, rem}
            err = w_blk - q_blk  # [N, 128]
            U_bb = U[c0:c1, c0:c1]
            # Solve U_bb^T X^T = err^T => X = err @ U_bb^{-1}
            err_scaled = t.linalg.solve_triangular(U_bb.T, err.T, upper=False).T
            W_work[:, c1:].addmm_(err_scaled, U[c0:c1, c1:], beta=1.0, alpha=-1.0)
            del err, err_scaled

    del W_work, U

    def quad_loss(w_q, w_ref, h_mat) -> float:
        diff = w_q - w_ref
        return float((diff * (diff @ h_mat)).sum().item())

    loss_after_gptq = quad_loss(W_hat, W_star, H_reg)

    # Stage 3b: Monotonic Coordinate Descent over K128 blocks (cd_passes)
    # Maintains G = (W_hat - W_star) @ H_reg, accepting only updates with delta_loss < 0.
    G = (W_hat - W_star) @ H_reg  # [N, K]
    cd_accepted_rows = 0
    cd_total_rows = 0
    for _pass in range(max(0, cd_passes)):
        for b_idx in range(n_k128):
            c0 = b_idx * 128
            c1 = c0 + 128
            H_bb = H_reg[c0:c1, c0:c1]  # [128, 128]
            G_b = G[:, c0:c1]  # [N, 128]
            # Exact block Newton target: W_target = W_hat_B - G_B @ H_BB^{-1}
            L_bb, info_bb = t.linalg.cholesky_ex(0.5 * (H_bb + H_bb.T))
            if int(info_bb.item()) != 0:
                continue
            step = t.cholesky_solve(G_b.T, L_bb).T  # [N, 128]
            w_target = W_hat[:, c0:c1] - step
            q_new, c_new, tid_new, s_new = _fit_k128_block(
                w_target, bits, book_t, diag_weights=H_bb.diagonal()
            )
            dw = q_new - W_hat[:, c0:c1]  # [N, 128]
            # Exact quadratic change per row: dL = sum(dw * (2*G_b + dw @ H_bb))
            delta_loss = (dw * (2.0 * G_b + dw @ H_bb)).sum(dim=1)
            accept = delta_loss < 0.0
            cd_total_rows += n_out
            if accept.any():
                n_acc = int(accept.sum().item())
                cd_accepted_rows += n_acc
                dw_acc = t.where(accept[:, None], dw, t.zeros_like(dw))
                W_hat[:, c0:c1] = t.where(accept[:, None], q_new, W_hat[:, c0:c1])
                codes_perm[:, c0:c1] = t.where(accept[:, None], c_new, codes_perm[:, c0:c1])
                tids_perm[:, b_idx * 16 : (b_idx + 1) * 16] = t.where(
                    accept[:, None], tid_new, tids_perm[:, b_idx * 16 : (b_idx + 1) * 16]
                )
                scales_perm[:, b_idx] = t.where(accept, s_new, scales_perm[:, b_idx])
                G.addmm_(dw_acc, H_reg[c0:c1, :])

    loss_after_cd = quad_loss(W_hat, W_star, H_reg)
    del G, W_star, H_reg

    # Stage 4: Lossless hierarchical unpermute back to original column order
    inv_p128 = t.empty_like(p128)
    inv_p128[p128] = t.arange(n_k128, device=device, dtype=p128.dtype)
    scales_orig = scales_perm.index_select(1, inv_p128)

    # Unpermute K8 table IDs: first undo within-K128 p8, then undo p128
    tids_3d = tids_perm.reshape(n_out, n_k128, 16)
    inv_p8 = t.empty_like(p8)
    inv_p8.scatter_(1, p8, t.arange(16, device=device, dtype=p8.dtype).unsqueeze(0).expand(n_k128, -1))
    tids_unp8 = t.gather(tids_3d, 2, inv_p8.unsqueeze(0).expand(n_out, -1, -1))
    tids_orig = tids_unp8.index_select(1, inv_p128).reshape(n_out, k_in // 8)

    # Unpermute individual codes directly via inv_perm
    codes_orig = codes_perm.index_select(1, inv_perm)
    w_hat_orig = W_hat.index_select(1, inv_perm)

    codes_np = codes_orig.cpu().numpy()
    tids_np = tids_orig.cpu().numpy()
    scales_np = scales_orig.cpu().numpy()
    packed = pack_dense_tiles(bits, codes_np, tids_np, scales_np)

    decode_max_diff = 0
    dequant_max_diff = 0.0
    if verify_decode:
        dec_levels, dec_scales = decode_dense_tiles(packed, bits, n_out, k_in, book_np)
        # Reconstruct expected levels & FP32 values directly from unpermuted arrays.
        bank = (scales_np >> np.uint16(15)).astype(np.int32)  # [N, n_k128]
        bank_k8 = np.repeat(bank, 16, axis=1)  # [N, K//8]
        row_t = tids_np.astype(np.int32) + bank_k8 * (32 if bits == 3 else 16)
        row_t_k = np.repeat(row_t, 8, axis=1)  # [N, K]
        exp_levels = book_np.astype(np.int32)[row_t_k, codes_np.astype(np.int32) & 7]
        if bits == 4:
            exp_levels = np.where((codes_np & 8) != 0, -exp_levels, exp_levels)
        decode_max_diff = int(np.max(np.abs(dec_levels - exp_levels)))
        dec_w = dec_levels.astype(np.float32) * np.repeat(dec_scales, 128, axis=1)
        dequant_max_diff = float(np.max(np.abs(dec_w - w_hat_orig.cpu().numpy())))
        if decode_max_diff != 0:
            raise RuntimeError(f"Tile roundtrip failed: decode_max_diff={decode_max_diff}")

    elapsed = time.monotonic() - t0
    stats = {
        "n_out": n_out,
        "k_in": k_in,
        "bits": bits,
        "act_mode": act_mode,
        "tokens": total_tokens,
        "chol_solver": chol_info,
        "loss_after_gptq": loss_after_gptq,
        "loss_after_cd": loss_after_cd,
        "cd_improved": loss_after_cd <= loss_after_gptq + 1e-6 * max(1.0, abs(loss_after_gptq)),
        "cd_accepted_rows": cd_accepted_rows,
        "cd_total_rows": cd_total_rows,
        "decode_max_diff": decode_max_diff,
        "dequant_max_diff": dequant_max_diff,
        "packed_bytes": len(packed),
        "elapsed_s": round(elapsed, 3),
    }
    return packed, stats


def run_synthetic_layer_dry_run(
    *,
    hidden: int = DEFAULT_HIDDEN,
    ffn: int = DEFAULT_FFN,
    profile: str = "frost3.5",
    tokens: int = 256,
    chunk_tokens: int = 128,
    swi_power: float = 0.45,
    cd_passes: int = 3,
    ridge: float = 0.02,
    device_str: str = "auto",
    chol_device: str = "auto",
    seed: int = 2027,
) -> dict[str, Any]:
    """Run a full 1-layer synthetic dense FROST calibration dry run (no real model weights)."""
    import torch as t

    if device_str == "auto":
        device = t.device("cuda" if t.cuda.is_available() else "cpu")
    else:
        device = t.device(device_str)

    if device.type == "cuda":
        t.cuda.reset_peak_memory_stats(device)

    g_type, u_type, d_type = PROFILE_TYPES[profile]
    zero = (profile == "frost3.5")
    g_bits, u_bits, d_bits = g_type - 157, u_type - 157, d_type - 157

    gen = t.Generator(device="cpu").manual_seed(seed)
    # Generate compact low-rank-plus-noise synthetic weights and activations on CPU,
    # streamed in chunks to GPU so memory stays strictly bounded.
    w_gate = (t.randn((ffn, hidden), generator=gen) * (1.0 / math.sqrt(hidden))).to(device)
    w_up = (t.randn((ffn, hidden), generator=gen) * (1.0 / math.sqrt(hidden))).to(device)
    w_down = (t.randn((hidden, ffn), generator=gen) * (1.0 / math.sqrt(ffn))).to(device)

    # Synthetic pre-FFN activations on CPU (BF16), streamed in chunk_tokens chunks.
    x_cpu = (t.randn((tokens, hidden), generator=gen) * 0.5).bfloat16()

    # Pass 1: Collect SwiGLU activation mean-abs for swi_power channel scaling.
    h_abs_sum = t.zeros((ffn,), device=device, dtype=t.float32)
    for t0 in range(0, tokens, chunk_tokens):
        xc = x_cpu[t0 : t0 + chunk_tokens].to(device=device, dtype=t.float32)
        g = xc @ w_gate.T
        u = xc @ w_up.T
        h = (g * t.sigmoid(g)) * u
        h_abs_sum += h.abs().sum(dim=0)
        del xc, g, u, h
    alpha = compute_swi_scale(h_abs_sum / float(tokens), swi_power=swi_power)

    # Apply SwiGLU scaling: W_up /= alpha[:, None], W_down *= alpha[None, :]
    w_up_scaled = w_up / alpha[:, None]
    w_down_scaled = w_down * alpha[None, :]

    def gu_chunks():
        for t0 in range(0, tokens, chunk_tokens):
            yield x_cpu[t0 : t0 + chunk_tokens]

    def down_chunks():
        for t0 in range(0, tokens, chunk_tokens):
            xc = x_cpu[t0 : t0 + chunk_tokens].to(device=device, dtype=t.float32)
            xq = quantize_act_a32(xc)
            g = xq @ w_gate.T
            u = xq @ w_up.T
            h = (g * t.sigmoid(g)) * u
            yield h / alpha[None, :]
            del xc, xq, g, u, h

    _, st_gate = quantize_matrix_full_k_cd_gptaq(
        w_gate, gu_chunks(), bits=g_bits, zero=zero, act_mode="a32",
        ridge=ridge, cd_passes=cd_passes, chol_device=chol_device,
    )
    _, st_up = quantize_matrix_full_k_cd_gptaq(
        w_up_scaled, gu_chunks(), bits=u_bits, zero=zero, act_mode="a32",
        ridge=ridge, cd_passes=cd_passes, chol_device=chol_device,
    )
    _, st_down = quantize_matrix_full_k_cd_gptaq(
        w_down_scaled, down_chunks(), bits=d_bits, zero=zero, act_mode="a64",
        ridge=ridge, cd_passes=cd_passes, chol_device=chol_device,
    )

    peak_vram_gib = 0.0
    if device.type == "cuda":
        peak_vram_gib = round(t.cuda.max_memory_allocated(device) / float(1 << 30), 4)

    budgets = estimate_full_k_memory(hidden=hidden, ffn=ffn, chunk_tokens=chunk_tokens)
    return {
        "device": str(device),
        "profile": profile,
        "hidden": hidden,
        "ffn": ffn,
        "tokens": tokens,
        "chunk_tokens": chunk_tokens,
        "swi_power": swi_power,
        "alpha_min_mean_max": [
            round(float(alpha.min().item()), 4),
            round(float(alpha.mean().item()), 4),
            round(float(alpha.max().item()), 4),
        ],
        "peak_vram_gib": peak_vram_gib,
        "memory_budget": {k: asdict(v) for k, v in budgets.items()},
        "gate": st_gate,
        "up": st_up,
        "down": st_down,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--memory-plan", action="store_true", help="Print Full-K CD-GPTAQ memory plan JSON")
    parser.add_argument("--validate-gguf", type=Path, help="Validate a dense Glimmer FROST GGUF file")
    parser.add_argument("--synthetic-layer", action="store_true", help="Run 1-synthetic-layer dry run")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--ffn", type=int, default=DEFAULT_FFN)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="frost3.5")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--chunk-tokens", type=int, default=128)
    parser.add_argument("--swi-power", type=float, default=0.45)
    parser.add_argument("--cd-passes", type=int, default=3)
    parser.add_argument("--ridge", type=float, default=0.02)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chol-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--vram-budget-gib", type=float, default=24.0)
    args = parser.parse_args(argv)

    if args.memory_plan:
        plan = estimate_full_k_memory(
            hidden=args.hidden,
            ffn=args.ffn,
            chunk_tokens=args.chunk_tokens,
            vram_budget_gib=args.vram_budget_gib,
        )
        print(json.dumps({k: asdict(v) for k, v in plan.items()}, indent=2))
        return 0

    if args.validate_gguf:
        summary = validate_dense_frost_gguf(args.validate_gguf)
        print(json.dumps(summary, indent=2))
        return 0

    if args.synthetic_layer:
        result = run_synthetic_layer_dry_run(
            hidden=args.hidden,
            ffn=args.ffn,
            profile=args.profile,
            tokens=args.tokens,
            chunk_tokens=args.chunk_tokens,
            swi_power=args.swi_power,
            cd_passes=args.cd_passes,
            ridge=args.ridge,
            device_str=args.device,
            chol_device=args.chol_device,
        )
        print(json.dumps(result, indent=2))
        assert result["gate"]["decode_max_diff"] == 0
        assert result["up"]["decode_max_diff"] == 0
        assert result["down"]["decode_max_diff"] == 0
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
