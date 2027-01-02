# SPDX-License-Identifier: MIT
"""Dense Muse-Glimmer FROST validator, Full-K CD-GPTAQ calibrator, and GGUF exporter.

Implements:
  1. Native 2D dense FROST metadata/layout validator for Muse-Glimmer-1.5-30B
     (D=6656, FF=19968, 52 layers, 32-byte alignment, explicit codebook3/4).
  2. Independent dense 16x128 tile packer and decoder (types 160 and 161)
     with exact decode_max_diff == 0 and dequant_max_diff == 0.0 verification.
  3. Memory-bounded Full-K CD-GPTAQ calibrator for dense FFN layers:
     - Exact VRAM/RAM budget estimator for D=6656 and FF=19968 (19968^2 Hessian)
     - Streaming chunked Gram accumulation (A^T A and streaming W @ C^T)
     - Activation quantizers matching SM86 kernels (a32 for gate/up, a64 for down)
     - SwiGLU channel scaling (swi_power, clamped [0.25, 4.0]) with quantized
       gate/up readback (no double-division by alpha) and down_local_aq blending
     - Hierarchical actorder preserving 128/8 tile boundaries for lossless unpermute
     - Separated shrink/ridge, condition estimate, relative residual <= 1e-4 gate,
       and FP32->FP64 escalation without FP32+FP64 GPU coexistence
     - max_shift <= 0.10 * ||W|| clamp and ||dW||F/||W||F telemetry before W*
     - Precomputed per-block L_bb before CD passes with skip detection
     - Decoupled --zero/--no-zero from --profile
     - Streaming BF16 safetensors loader (--layer-stream) and 32B-aligned GGUF exporter
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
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
REQUIRED_GGUF_ALIGNMENT = 32
ACCEPTANCE_MAX_REL_RESIDUAL = 1e-4
ALLOWED_DOWN_LOCAL_AQ: tuple[float, ...] = (0.20, 0.25)

# Exact GGML / FROST block geometry mirroring engine/include/strata/artifact/gguf_reader.hpp.
# Maps GGUF qtype -> (block_elems, block_bytes).
GGML_BLOCK_GEOMETRY: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # TQ1_0
    43: (1, 1),     # F8_E4M3
    143: (128, 28),
    144: (128, 34),
    145: (128, 26),
    146: (128, 30),
    147: (128, 42),
    148: (128, 50),
    149: (128, 58),
    160: (128, 60), # FROST3 dense
    161: (128, 74), # FROST4 dense
}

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


def gguf_tensor_payload_bytes(qtype: int, dims: tuple[int, ...], name: str = "") -> int:
    """Compute exact byte size of any GGUF tensor matching strata::tensor_payload_bytes.

    Raises ValueError for unknown tensor types, non-positive dimensions, or dimensions
    incompatible with the type's block geometry.
    """
    label = name or "<unnamed>"
    if not dims:
        raise ValueError(f"Tensor {label} has empty dims")
    for d in dims:
        if int(d) <= 0:
            raise ValueError(f"Tensor {label} has non-positive dim in {dims}")
    if qtype not in GGML_BLOCK_GEOMETRY:
        raise ValueError(f"Unsupported GGUF tensor type {qtype} for {label}")
    if qtype in (FROST3, FROST4):
        if len(dims) < 2 or any(int(d) != 1 for d in dims[2:]):
            raise ValueError(f"Dense FROST tensor must be 2D [K, N]: {label} {dims}")
        return frost_dense_bytes(qtype, int(dims[1]), int(dims[0]))
    block_elems, block_bytes = GGML_BLOCK_GEOMETRY[qtype]
    dim0 = int(dims[0])
    if (dim0 % block_elems) != 0:
        raise ValueError(
            f"Tensor {label} qtype={qtype} dim0={dim0} is not divisible by block_elems={block_elems}"
        )
    n_rows = 1
    for d in dims[1:]:
        n_rows *= int(d)
    return (dim0 // block_elems) * block_bytes * n_rows


def default_zero_for_profile(profile: str) -> bool:
    return profile == "frost3.5"


def codebook_table(
    bits: int,
    zero: bool = False,
    custom_books: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    if custom_books is not None:
        key = "codebook3" if bits == 3 else "codebook4"
        if key in custom_books:
            arr = np.asarray(custom_books[key], dtype=np.int8)
            want_shape = (64, 8) if bits == 3 else (32, 8)
            arr = arr.reshape(want_shape)
            return arr
    if bits == 3:
        arr = np.asarray(ZERO if zero else FREE, dtype=np.int8)
        assert arr.shape == (64, 8)
        return arr
    if bits == 4:
        arr = np.asarray(MAG, dtype=np.int8)
        assert arr.shape == (32, 8)
        return arr
    raise ValueError(f"Unsupported FROST bit width: {bits}")


def load_custom_books_json(path: Path | None) -> dict[str, np.ndarray] | None:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, np.ndarray] = {}
    if "codebook3" in raw:
        cb3 = np.asarray(raw["codebook3"], dtype=np.int8).reshape(64, 8)
        if int(cb3.min()) < -127:
            raise ValueError("Custom codebook3 contains invalid value < -127")
        out["codebook3"] = cb3
    if "codebook4" in raw:
        cb4 = np.asarray(raw["codebook4"], dtype=np.int8).reshape(32, 8)
        if int(cb4.min()) < 0:
            raise ValueError("Custom codebook4 contains negative magnitude")
        out["codebook4"] = cb4
    return out


# ---------------------------------------------------------------------------
# Independent Dense Tile Packer & Decoder (NumPy, clean-room bit-exact match)
# ---------------------------------------------------------------------------


def pack_dense_tiles(
    bits: int,
    codes: np.ndarray,
    table_ids: np.ndarray,
    scales_fp16: np.ndarray,
) -> bytes:
    """Pack dense [N, K] codes, [N, K//8] table IDs, and [N, K//128] signed FP16 scales."""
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
    c_view = (
        codes.reshape(n_rg, 2, 8, n_kt, 2, 2, 4, 8)
        .transpose(0, 3, 4, 2, 6, 5, 1, 7)
        .reshape(n_rg, n_kt, 2, 32, 4, 8)
        .astype(np.uint32)
    )
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, None, None, :]
    words = np.bitwise_or.reduce(c_view << shifts, axis=-1)

    t_view = (
        table_ids.reshape(n_rg, 2, 8, n_kt, 2, 2, 4)
        .transpose(0, 3, 4, 2, 6, 5, 1)
        .reshape(n_rg, n_kt, 2, 32, 4)
        .astype(np.uint16)
    )
    j_shifts = (np.arange(4, dtype=np.uint16) * 4)[None, None, None, None, :]
    t_low = np.bitwise_or.reduce((t_view & 15) << j_shifts, axis=-1)

    s_view = (
        scales_fp16.reshape(n_rg, 2, 8, n_kt)
        .transpose(0, 3, 2, 1)
        .astype(np.uint32)
    )
    s_packed = s_view[..., 0] | (s_view[..., 1] << 16)

    tb = 960 if bits == 3 else 1184
    out = np.empty((n_rg, n_kt, tb), dtype=np.uint8)
    if bits == 3:
        t_hi_bits = ((t_view >> 4) & 1).astype(np.uint8)
        hi_shifts = (np.arange(4, dtype=np.uint8))[None, None, None, :]
        hi0 = np.bitwise_or.reduce(t_hi_bits[:, :, 0] << hi_shifts, axis=-1)
        hi1 = np.bitwise_or.reduce(t_hi_bits[:, :, 1] << (hi_shifts + 4), axis=-1)
        hi = (hi0 | hi1).astype(np.uint8)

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

    s_u16 = (
        np.ascontiguousarray(raw[:, :, tb - 32 : tb])
        .view("<u2")
        .reshape(n_rg, n_kt, 8, 2)
    )
    bank = (s_u16 >> np.uint16(15)).astype(np.int32)
    mag_u16 = (s_u16 & np.uint16(0x7FFF)).astype("<u2")
    scales_f32 = mag_u16.view(np.float16).astype(np.float32)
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

    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, None, None, :]
    nib = ((words[..., None] >> shifts) & np.uint32(15)).astype(np.int32)

    nib = nib.reshape(n_rg, n_kt, 2, 8, 4, 2, 2, 8)
    t_idx = t_idx.reshape(n_rg, n_kt, 2, 8, 4, 2, 2)
    b_bcast = bank[:, :, None, :, None, None, :]
    bank_stride = 32 if bits == 3 else 16
    row_table = t_idx + b_bcast * bank_stride
    flat_book = np.asarray(book, dtype=np.int32)
    levels = flat_book[row_table[..., None], nib & 7]
    if bits == 4:
        levels = np.where((nib & 8) != 0, -levels, levels)

    levels_out = (
        levels.transpose(0, 6, 3, 1, 2, 5, 4, 7).reshape(n_out, k_in).astype(np.int32)
    )
    return levels_out, scales_out


def decode_dense_matrix_f32(
    buf: bytes | memoryview,
    bits: int,
    n_out: int,
    k_in: int,
    book: np.ndarray,
) -> np.ndarray:
    """Decode packed dense FROST tiles directly into an exact FP32 [N, K] weight matrix."""
    dec_lv, dec_sc = decode_dense_tiles(buf, bits, n_out, k_in, book)
    return dec_lv.astype(np.float32) * np.repeat(dec_sc, 128, axis=1)


# ---------------------------------------------------------------------------
# Dense Muse-Glimmer FROST GGUF Validator & 32-Byte Aligned GGUF Exporter
# ---------------------------------------------------------------------------


def _gguf_pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_read_raw_kv_bytes(h) -> tuple[str, int, bytes]:
    """Read one GGUF KV entry, returning (key, vtype, raw_value_bytes)."""
    def read_exact(n: int) -> bytes:
        b = h.read(n)
        if len(b) != n:
            raise ValueError("Truncated GGUF metadata")
        return b

    key_len = struct.unpack("<Q", read_exact(8))[0]
    key = read_exact(key_len).decode("utf-8")
    vtype = struct.unpack("<I", read_exact(4))[0]
    start = h.tell()

    def skip_val(vt: int) -> None:
        if vt == 8:
            slen = struct.unpack("<Q", read_exact(8))[0]
            read_exact(slen)
        elif vt == 9:
            et, cnt = struct.unpack("<IQ", read_exact(12))
            if et == 9 or cnt > (1 << 26):
                raise ValueError("Invalid GGUF array metadata")
            if et == 8:
                for _ in range(cnt):
                    slen = struct.unpack("<Q", read_exact(8))[0]
                    read_exact(slen)
            else:
                elem_sz = struct.calcsize("<" + "BbHhIif?xxQqd"[et])
                read_exact(elem_sz * cnt)
        else:
            elem_sz = struct.calcsize("<" + "BbHhIif?xxQqd"[vt])
            read_exact(elem_sz)

    skip_val(vtype)
    end = h.tell()
    h.seek(start)
    raw_val = read_exact(end - start)
    return key, vtype, raw_val


def validate_dense_frost_gguf(path: Path) -> dict[str, Any]:
    """Validate a dense Muse-Glimmer FROST GGUF v3 file header and tensor layout.

    Enforces:
      - 32-byte GGUF alignment (matching engine/src/glimmer/sm86/glimmer/weights/gguf.cpp:70)
      - Explicit tundra.frost.codebook3 (I8[512]) and tundra.frost.codebook4 (I8[256])
      - Strict 2D FFN shapes and uniform per-layer FROST/non-FROST typing
    """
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
        alignment = int(meta.get("general.alignment", REQUIRED_GGUF_ALIGNMENT))
        if alignment <= 0 or (alignment % REQUIRED_GGUF_ALIGNMENT) != 0:
            raise ValueError(
                f"general.alignment={alignment} must be a positive multiple of {REQUIRED_GGUF_ALIGNMENT}"
            )

        if meta.get("tundra.frost.version") != 1 or meta_types.get("tundra.frost.version") != 4:
            raise ValueError("Missing or invalid tundra.frost.version (expected U32=1)")
        profile = meta.get("tundra.frost.profile")
        if profile not in PROFILE_TYPES:
            raise ValueError(f"Invalid tundra.frost.profile={profile!r}")
        method = meta.get("tundra.frost.method")
        if not isinstance(method, str) or not method:
            raise ValueError(f"Invalid tundra.frost.method={method!r}")

        # Always require explicit codebook3 and codebook4 (no silent fallback to FREE).
        cb3 = meta.get("tundra.frost.codebook3")
        cb4 = meta.get("tundra.frost.codebook4")
        if cb3 is None:
            raise ValueError("Missing explicit tundra.frost.codebook3 (I8[512])")
        if not isinstance(cb3, np.ndarray) or cb3.dtype != np.int8 or cb3.size != 512:
            raise ValueError("tundra.frost.codebook3 must be I8[512]")
        if int(cb3.min()) < -127:
            raise ValueError("tundra.frost.codebook3 contains invalid level < -127")
        if cb4 is None:
            raise ValueError("Missing explicit tundra.frost.codebook4 (I8[256])")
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
        if (data_start % REQUIRED_GGUF_ALIGNMENT) != 0:
            raise ValueError(f"GGUF data_start={data_start} is not 32-byte aligned")

        expected_g, expected_u, expected_d = PROFILE_TYPES[profile]
        frost_tensors = []
        all_offsets = sorted((offset, name) for name, _, _, offset in tensors)
        next_offset_by_name: dict[str, int] = {}
        for idx_o, (off_o, nm_o) in enumerate(all_offsets):
            if off_o > file_size - data_start:
                raise ValueError(f"Tensor {nm_o} offset={off_o} exceeds file bounds")
            nxt_o = all_offsets[idx_o + 1][0] if (idx_o + 1 < len(all_offsets)) else (file_size - data_start)
            if nxt_o <= off_o:
                raise ValueError(f"Duplicate or non-monotonic tensor offset for {nm_o}")
            next_offset_by_name[nm_o] = nxt_o

        spans: list[tuple[int, int, str]] = []
        layer_ffn_frost: dict[int, dict[str, bool]] = {}
        data_avail = file_size - data_start
        for name, dims, qtype, offset in tensors:
            if (offset % REQUIRED_GGUF_ALIGNMENT) != 0 or ((data_start + offset) % REQUIRED_GGUF_ALIGNMENT) != 0:
                raise ValueError(f"Tensor {name} offset={offset} is not 32-byte aligned")
            need = gguf_tensor_payload_bytes(qtype, dims, name)
            if offset + need > data_avail:
                raise ValueError(
                    f"Tensor {name} payload ({offset} + {need} > {data_avail}) exceeds file bounds"
                )
            if offset + need > next_offset_by_name[name]:
                raise ValueError(
                    f"Tensor {name} payload ({offset} + {need} > {next_offset_by_name[name]}) "
                    "overlaps following tensor"
                )
            if name.startswith("blk."):
                parts = name.split(".")
                if len(parts) == 4 and parts[1].isdigit() and parts[2] in ("ffn_gate", "ffn_up", "ffn_down"):
                    layer_ffn_frost.setdefault(int(parts[1]), {})[parts[2]] = qtype in (FROST3, FROST4)
            spans.append((offset, offset + need, name))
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
            frost_tensors.append((name, (k_in, n_out), qtype, need))

        for layer_idx, flags in layer_ffn_frost.items():
            if any(flags.values()):
                if set(flags.keys()) != {"ffn_gate", "ffn_up", "ffn_down"} or not all(flags.values()):
                    raise ValueError(
                        f"Incomplete or mixed FROST FFN tensors in blk.{layer_idx}: {flags}"
                    )

        spans.sort()
        for i in range(1, len(spans)):
            if spans[i - 1][1] > spans[i][0]:
                raise ValueError(
                    f"Overlapping tensors: {spans[i - 1][2]} and {spans[i][2]}"
                )

    return {
        "architecture": arch,
        "alignment": alignment,
        "profile": profile,
        "method": method,
        "codebook3_zero_match": bool(np.array_equal(cb3.reshape(64, 8), np.asarray(ZERO, dtype=np.int8))),
        "codebook3_free_match": bool(np.array_equal(cb3.reshape(64, 8), np.asarray(FREE, dtype=np.int8))),
        "frost_tensor_count": len(frost_tensors),
        "frost_bytes": sum(item[3] for item in frost_tensors),
    }


def _parse_i8_array_kv(vt: int, rv: bytes, expected_len: int) -> np.ndarray | None:
    if vt != 9 or len(rv) < 12:
        return None
    elem_t, arr_n = struct.unpack("<IQ", rv[:12])
    if elem_t != 1 or arr_n != expected_len or len(rv) != 12 + expected_len:
        return None
    return np.frombuffer(rv[12:], dtype=np.int8).copy()


def export_dense_frost_gguf(
    template_gguf: Path,
    output_gguf: Path,
    replacements: dict[str, tuple[int, tuple[int, int], bytes]],
    *,
    profile: str = "frost3.5",
    zero: bool | None = None,
    method: str = "full_k_cd_gptaq",
    custom_books: dict[str, np.ndarray] | None = None,
    alignment: int = REQUIRED_GGUF_ALIGNMENT,
) -> dict[str, Any]:
    """Rewrite a Muse-Glimmer GGUF template replacing selected FFN weights with FROST payloads.

    `replacements` maps GGUF tensor name (e.g. 'blk.0.ffn_gate.weight') to
    `(qtype, (k_in, n_out), packed_bytes)`. Refuses in-place overwrite (samefile/symlink),
    validates exact requested/found/replaced names, shapes, per-layer FFN triples, and
    codebook compatibility on reused FROST tiles, writes to a sibling temporary file,
    validates fully, and commits via atomic `os.replace`.
    """
    if alignment <= 0 or (alignment % REQUIRED_GGUF_ALIGNMENT) != 0:
        raise ValueError(f"alignment must be a positive multiple of {REQUIRED_GGUF_ALIGNMENT}")
    if profile not in PROFILE_TYPES:
        raise ValueError(f"Unsupported profile: {profile}")
    if not replacements:
        raise ValueError("replacements must not be empty")
    use_zero = default_zero_for_profile(profile) if zero is None else bool(zero)
    cb3 = codebook_table(3, zero=use_zero, custom_books=custom_books).reshape(-1)
    cb4 = codebook_table(4, zero=False, custom_books=custom_books).reshape(-1)
    expected_g, expected_u, expected_d = PROFILE_TYPES[profile]

    template_gguf = Path(template_gguf)
    output_gguf = Path(output_gguf)
    if not template_gguf.is_file():
        raise FileNotFoundError(f"Template GGUF not found: {template_gguf}")
    if output_gguf.exists() and os.path.samefile(template_gguf, output_gguf):
        raise ValueError("output_gguf must not refer to the same file as template_gguf")
    if template_gguf.resolve() == output_gguf.resolve():
        raise ValueError("output_gguf resolves to the same path as template_gguf")

    # Validate replacement names, profile types, and full 3-matrix layer triples upfront.
    rep_layers: dict[int, set[str]] = {}
    for rname, (rep_qtype, (k_in, n_out), payload) in replacements.items():
        parts = rname.split(".")
        if len(parts) != 4 or parts[0] != "blk" or not parts[1].isdigit() or parts[3] != "weight":
            raise ValueError(f"Invalid dense FROST replacement tensor name: {rname}")
        role = parts[2]
        if role == "ffn_gate":
            want_q = expected_g
        elif role == "ffn_up":
            want_q = expected_u
        elif role == "ffn_down":
            want_q = expected_d
        else:
            raise ValueError(f"Replacement tensor is not a dense FFN projection: {rname}")
        if rep_qtype != want_q:
            raise ValueError(f"Replacement {rname} qtype={rep_qtype} != expected {want_q} for {profile}")
        if len(payload) != frost_dense_bytes(rep_qtype, n_out, k_in):
            raise ValueError(f"Replacement payload size mismatch for {rname}")
        rep_layers.setdefault(int(parts[1]), set()).add(role)

    for layer_idx, roles in rep_layers.items():
        if roles != {"ffn_gate", "ffn_up", "ffn_down"}:
            raise ValueError(
                f"Partial layer replacement in blk.{layer_idx}: expected all 3 FFN matrices, got {sorted(roles)}"
            )

    tmp_path: Path | None = None
    try:
        with template_gguf.open("rb") as src:
            file_size = src.seek(0, 2)
            src.seek(0)
            if src.read(4) != b"GGUF":
                raise ValueError("Template is not a GGUF file")
            version, n_tensors, n_kv = struct.unpack("<IQQ", src.read(20))
            if version != 3:
                raise ValueError(f"Expected GGUF v3 template, got v{version}")

            kvs: list[tuple[str, int, bytes]] = []
            tpl_align = REQUIRED_GGUF_ALIGNMENT
            tpl_cb3: np.ndarray | None = None
            tpl_cb4: np.ndarray | None = None
            for _ in range(n_kv):
                k, vt, rv = _gguf_read_raw_kv_bytes(src)
                if k == "general.alignment" and vt == 4 and len(rv) == 4:
                    tpl_align = struct.unpack("<I", rv)[0]
                elif k == "tundra.frost.codebook3":
                    tpl_cb3 = _parse_i8_array_kv(vt, rv, 512)
                elif k == "tundra.frost.codebook4":
                    tpl_cb4 = _parse_i8_array_kv(vt, rv, 256)
                if k.startswith("tundra.frost.") or k == "general.alignment":
                    continue
                kvs.append((k, vt, rv))

            if tpl_align <= 0:
                raise ValueError(f"Invalid template alignment: {tpl_align}")
            out_align = max(alignment, tpl_align if (tpl_align % REQUIRED_GGUF_ALIGNMENT) == 0 else alignment)
            kvs.append(("general.alignment", 4, struct.pack("<I", out_align)))
            kvs.append(("tundra.frost.version", 4, struct.pack("<I", 1)))
            kvs.append(("tundra.frost.profile", 8, _gguf_pack_str(profile)))
            kvs.append(("tundra.frost.method", 8, _gguf_pack_str(method)))
            kvs.append(("tundra.frost.codebook3", 9, struct.pack("<IQ", 1, 512) + cb3.tobytes()))
            kvs.append(("tundra.frost.codebook4", 9, struct.pack("<IQ", 1, 256) + cb4.tobytes()))

            tpl_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
            tpl_seen: set[str] = set()
            for _ in range(n_tensors):
                nlen = struct.unpack("<Q", src.read(8))[0]
                tname = src.read(nlen).decode("utf-8")
                if tname in tpl_seen:
                    raise ValueError(f"Duplicate tensor in template: {tname}")
                tpl_seen.add(tname)
                nd = struct.unpack("<I", src.read(4))[0]
                dims = struct.unpack("<" + "Q" * nd, src.read(8 * nd))
                qtype, offset = struct.unpack("<IQ", src.read(12))
                tpl_tensors.append((tname, dims, qtype, offset))

            missing_rep = sorted(set(replacements.keys()) - tpl_seen)
            if missing_rep:
                raise ValueError(f"Requested replacement tensors not found in template: {missing_rep}")

            tpl_data_start = ((src.tell() + tpl_align - 1) // tpl_align) * tpl_align
            if tpl_data_start > file_size:
                raise ValueError("Template GGUF data_start exceeds file size")

            # Compute and validate exact payload size of EVERY template tensor from type+shape,
            # rejecting unknown types, truncations past EOF, and overlaps with following tensors.
            by_off = sorted((off, idx) for idx, (_, _, _, off) in enumerate(tpl_tensors))
            tpl_sizes = [0] * len(tpl_tensors)
            data_avail = file_size - tpl_data_start
            for pos_idx, (off, tidx) in enumerate(by_off):
                tname, dims, qtype, _ = tpl_tensors[tidx]
                if off > data_avail:
                    raise ValueError(f"Template tensor {tname} offset past EOF")
                nxt = by_off[pos_idx + 1][0] if (pos_idx + 1 < len(by_off)) else data_avail
                if nxt <= off:
                    raise ValueError(f"Duplicate or overlapping offsets in template at {tname}")
                need = gguf_tensor_payload_bytes(qtype, dims, tname)
                if off + need > data_avail:
                    raise ValueError(
                        f"Template tensor {tname} payload ({off} + {need} > {data_avail}) exceeds EOF"
                    )
                if off + need > nxt:
                    raise ValueError(
                        f"Template tensor {tname} payload ({off} + {need} > {nxt}) overlaps following tensor"
                    )
                tpl_sizes[tidx] = need

            # Validate preserved FROST tiles share identical codebooks, and verify replacement shapes.
            out_entries: list[tuple[str, tuple[int, ...], int, int, bytes | tuple[int, int]]] = []
            cur_off = 0
            replaced_count = 0
            for tidx, (tname, dims, qtype, off) in enumerate(tpl_tensors):
                if tname in replacements:
                    rep_qtype, (k_in, n_out), payload = replacements[tname]
                    if len(dims) < 2 or int(dims[0]) != k_in or int(dims[1]) != n_out or any(d != 1 for d in dims[2:]):
                        raise ValueError(
                            f"Replacement shape mismatch for {tname}: replacement=({k_in}, {n_out}), template={dims}"
                        )
                    out_dims = (k_in, n_out)
                    out_qtype = rep_qtype
                    sz = len(payload)
                    source_ref: bytes | tuple[int, int] = payload
                    replaced_count += 1
                else:
                    if qtype == FROST3:
                        if tpl_cb3 is None or not np.array_equal(tpl_cb3, cb3):
                            raise ValueError(
                                f"Partial export preserves FROST3 tensor {tname} with incompatible codebook3; "
                                "match the template codebook or re-quantize all FROST3 layers"
                            )
                    elif qtype == FROST4:
                        if tpl_cb4 is None or not np.array_equal(tpl_cb4, cb4):
                            raise ValueError(
                                f"Partial export preserves FROST4 tensor {tname} with incompatible codebook4; "
                                "match the template codebook or re-quantize all FROST4 layers"
                            )
                    out_dims = dims
                    out_qtype = qtype
                    sz = tpl_sizes[tidx]
                    source_ref = (tpl_data_start + off, sz)
                out_entries.append((tname, out_dims, out_qtype, cur_off, source_ref))
                cur_off = ((cur_off + sz + out_align - 1) // out_align) * out_align

            if replaced_count != len(replacements):
                raise ValueError(
                    f"Replaced {replaced_count} tensors, expected {len(replacements)}"
                )

            output_gguf.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_gguf.parent,
                prefix=f".{output_gguf.name}.",
                suffix=".tmp",
                delete=False,
            ) as dst:
                tmp_path = Path(dst.name)
                dst.write(struct.pack("<4sIQQ", b"GGUF", 3, len(out_entries), len(kvs)))
                for k, vt, rv in kvs:
                    dst.write(_gguf_pack_str(k))
                    dst.write(struct.pack("<I", vt))
                    dst.write(rv)
                for tname, dims, qtype, off, _ in out_entries:
                    dst.write(_gguf_pack_str(tname))
                    dst.write(struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, qtype, off))
                header_end = dst.tell()
                out_data_start = ((header_end + out_align - 1) // out_align) * out_align
                if out_data_start > header_end:
                    dst.write(b"\x00" * (out_data_start - header_end))
                for _, _, _, off, source_ref in out_entries:
                    target_pos = out_data_start + off
                    cur_pos = dst.tell()
                    if target_pos > cur_pos:
                        dst.write(b"\x00" * (target_pos - cur_pos))
                    if isinstance(source_ref, bytes):
                        dst.write(source_ref)
                    else:
                        src_off, sz = source_ref
                        src.seek(src_off)
                        rem = sz
                        while rem > 0:
                            chunk = src.read(min(rem, 16 << 20))
                            if not chunk:
                                raise ValueError("Unexpected EOF copying template tensor")
                            dst.write(chunk)
                            rem -= len(chunk)
                dst.flush()
                os.fsync(dst.fileno())

        validation = validate_dense_frost_gguf(tmp_path)
        os.replace(tmp_path, output_gguf)
        tmp_path = None
        return validation
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Streaming BF16 Safetensors Loader for meta-models/Muse-Glimmer-1.5-30B
# ---------------------------------------------------------------------------


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        return hdr, 8 + hlen


def _load_safetensors_tensor_f32(path: Path, name: str):
    """Lazily read one tensor from a safetensors shard as CPU float32 torch.Tensor."""
    import torch as t

    hdr, data_base = _read_safetensors_header(path)
    if name not in hdr:
        raise KeyError(f"Tensor {name!r} not found in {path}")
    info = hdr[name]
    dtype_str = info["dtype"]
    shape = tuple(int(d) for d in info["shape"])
    b0, b1 = (int(x) for x in info["data_offsets"])
    nbytes = b1 - b0
    with path.open("rb") as f:
        f.seek(data_base + b0)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(f"Truncated safetensors payload for {name} in {path}")

    buf = bytearray(raw)
    if dtype_str == "BF16":
        u16 = t.frombuffer(buf, dtype=t.uint16).reshape(shape)
        return u16.view(t.bfloat16).float().clone()
    if dtype_str == "F16":
        return t.frombuffer(buf, dtype=t.float16).reshape(shape).float().clone()
    if dtype_str == "F32":
        return t.frombuffer(buf, dtype=t.float32).reshape(shape).clone()
    raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name}")


class MuseGlimmerBF16Loader:
    """Layer-streaming BF16 safetensors loader for Muse-Glimmer-1.5-30B."""

    def __init__(self, bf16_dir: Path):
        self.bf16_dir = Path(bf16_dir)
        cfg_path = self.bf16_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in {self.bf16_dir}")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        text_cfg = self.config.get("text_config", self.config)
        self.hidden_size = int(text_cfg.get("hidden_size", DEFAULT_HIDDEN))
        self.intermediate_size = int(text_cfg.get("intermediate_size", DEFAULT_FFN))
        self.num_layers = int(text_cfg.get("num_hidden_layers", DEFAULT_LAYERS))
        self.head_dim = int(text_cfg.get("head_dim", 128))

        index_path = self.bf16_dir / "model.safetensors.index.json"
        single_path = self.bf16_dir / "model.safetensors"
        self.weight_map: dict[str, Path] = {}
        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            for k, fname in idx.get("weight_map", {}).items():
                self.weight_map[k] = self.bf16_dir / fname
        elif single_path.is_file():
            hdr, _ = _read_safetensors_header(single_path)
            for k in hdr:
                if k != "__metadata__":
                    self.weight_map[k] = single_path
        else:
            # Scan any model-*.safetensors present (allows inspecting partial downloads).
            for shard in sorted(self.bf16_dir.glob("*.safetensors")):
                hdr, _ = _read_safetensors_header(shard)
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = shard

    def _prefix(self, layer_idx: int) -> str:
        cand = f"model.language_model.layers.{layer_idx}."
        if any(k.startswith(cand) for k in self.weight_map):
            return cand
        alt = f"model.layers.{layer_idx}."
        if any(k.startswith(alt) for k in self.weight_map):
            return alt
        return cand

    def audit_layer_tensors(self, layer_idx: int) -> dict[str, Any]:
        """Verify expected FFN tensor names, header shapes/dtypes, and optional q_norm/k_norm."""
        pref = self._prefix(layer_idx)
        req = {
            "gate": pref + "mlp.gate_proj.weight",
            "up": pref + "mlp.up_proj.weight",
            "down": pref + "mlp.down_proj.weight",
        }
        expected_shapes = {
            "gate": (self.intermediate_size, self.hidden_size),
            "up": (self.intermediate_size, self.hidden_size),
            "down": (self.hidden_size, self.intermediate_size),
        }
        missing: list[str] = []
        shape_errors: list[str] = []
        header_cache: dict[Path, dict[str, Any]] = {}
        ffn_headers: dict[str, dict[str, Any]] = {}
        for role, name in req.items():
            shard = self.weight_map.get(name)
            if shard is None or not shard.is_file():
                missing.append(name)
                continue
            if shard not in header_cache:
                header_cache[shard], _ = _read_safetensors_header(shard)
            info = header_cache[shard].get(name)
            if info is None:
                missing.append(name)
                continue
            shape = tuple(int(d) for d in info.get("shape", ()))
            dtype_str = str(info.get("dtype", ""))
            ffn_headers[role] = {"shape": list(shape), "dtype": dtype_str}
            if shape != expected_shapes[role]:
                shape_errors.append(
                    f"{name}: shape {shape} != expected {expected_shapes[role]}"
                )
            if dtype_str not in ("BF16", "F16", "F32"):
                shape_errors.append(f"{name}: unsupported dtype {dtype_str!r}")

        qn_name = pref + "self_attn.q_norm.weight"
        kn_name = pref + "self_attn.k_norm.weight"
        qk_info: dict[str, Any] = {
            "q_norm_declared": qn_name in self.weight_map,
            "k_norm_declared": kn_name in self.weight_map,
            "q_norm_present": False,
            "k_norm_present": False,
            "qk_norm_ok": True,
        }
        for norm_key, norm_name, target_val, diff_field in (
            ("q_norm", qn_name, 3.87, "q_norm_max_diff_from_3_87"),
            ("k_norm", kn_name, 1.00, "k_norm_max_diff_from_1_00"),
        ):
            if norm_name not in self.weight_map:
                continue
            norm_shard = self.weight_map[norm_name]
            if not norm_shard.is_file():
                missing.append(norm_name)
                qk_info["qk_norm_ok"] = False
                qk_info[f"{norm_key}_ok"] = False
                qk_info[f"{norm_key}_missing_shard"] = str(norm_shard)
                continue
            if norm_shard not in header_cache:
                header_cache[norm_shard], _ = _read_safetensors_header(norm_shard)
            if norm_name not in header_cache[norm_shard]:
                missing.append(norm_name)
                qk_info["qk_norm_ok"] = False
                qk_info[f"{norm_key}_ok"] = False
                qk_info[f"{norm_key}_missing_in_shard"] = True
                continue
            vec = _load_safetensors_tensor_f32(norm_shard, norm_name)
            vec_finite = bool(vec.isfinite().all().item())
            vec_diff = float((vec - target_val).abs().max().item()) if vec_finite else float("inf")
            vec_ok = (tuple(vec.shape) == (self.head_dim,)) and vec_finite and (vec_diff <= 0.05)
            qk_info[f"{norm_key}_present"] = True
            qk_info[f"{norm_key}_shape"] = list(vec.shape)
            qk_info[f"{norm_key}_finite"] = vec_finite
            qk_info[diff_field] = vec_diff
            qk_info[f"{norm_key}_ok"] = vec_ok
            if not vec_ok:
                qk_info["qk_norm_ok"] = False
                shape_errors.append(
                    f"{norm_name}: invalid shape/values shape={tuple(vec.shape)} "
                    f"finite={vec_finite} max_diff={vec_diff}"
                )
        if not qk_info["q_norm_declared"] and not qk_info["k_norm_declared"]:
            qk_info["note"] = "absent_in_hf_inherited_from_gguf_template"

        return {
            "layer": layer_idx,
            "prefix": pref,
            "ffn_names": req,
            "ffn_headers": ffn_headers,
            "missing": missing,
            "shape_errors": shape_errors,
            "qk_norm": qk_info,
            "audit_ok": (not missing and not shape_errors),
        }

    def load_layer_ffn(self, layer_idx: int):
        """Stream and validate (w_gate, w_up, w_down) FP32 CPU tensors for one layer."""
        audit = self.audit_layer_tensors(layer_idx)
        if audit["missing"]:
            raise FileNotFoundError(f"Layer {layer_idx} missing safetensors weights: {audit['missing']}")
        if audit["shape_errors"]:
            raise ValueError(f"Layer {layer_idx} tensor audit failed: {audit['shape_errors']}")
        names = audit["ffn_names"]
        w_gate = _load_safetensors_tensor_f32(self.weight_map[names["gate"]], names["gate"])
        w_up = _load_safetensors_tensor_f32(self.weight_map[names["up"]], names["up"])
        w_down = _load_safetensors_tensor_f32(self.weight_map[names["down"]], names["down"])
        if tuple(w_gate.shape) != (self.intermediate_size, self.hidden_size):
            raise ValueError(f"Layer {layer_idx} gate_proj shape {tuple(w_gate.shape)} != ({self.intermediate_size}, {self.hidden_size})")
        if tuple(w_up.shape) != (self.intermediate_size, self.hidden_size):
            raise ValueError(f"Layer {layer_idx} up_proj shape {tuple(w_up.shape)} != ({self.intermediate_size}, {self.hidden_size})")
        if tuple(w_down.shape) != (self.hidden_size, self.intermediate_size):
            raise ValueError(f"Layer {layer_idx} down_proj shape {tuple(w_down.shape)} != ({self.hidden_size}, {self.intermediate_size})")
        for role, wt in (("gate", w_gate), ("up", w_up), ("down", w_down)):
            if not bool(wt.isfinite().all().item()):
                raise ValueError(f"Layer {layer_idx} {role} weight contains non-finite values")
        return w_gate, w_up, w_down, audit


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
    """Compute exact working-set GiB budgets for Full-K CD-GPTAQ on dense FFN."""
    gib = float(1 << 30)
    out: dict[str, ProjectionMemoryBudget] = {}
    for role, n_out, k_in in [("gate_up", ffn, hidden), ("down", hidden, ffn)]:
        h_f32 = (k_in * k_in * 4) / gib
        h_f64 = (k_in * k_in * 8) / gib
        w_f32 = (n_out * k_in * 4) / gib
        w_ct = w_f32
        saved_c = max(0.0, h_f32 - w_ct)
        chunk_acts = (2 * chunk_tokens * k_in * 4 + n_out * chunk_tokens * 4) / gib

        stage1 = w_f32 + h_f32 + w_ct + chunk_acts
        stage2_f32 = 3.0 * h_f32 + 2.0 * w_f32 + cusolver_workspace_gib
        # FP32 H buffers are freed to CPU before CUDA FP64 escalation, so FP32+FP64 never coexist.
        stage2_f64 = 3.0 * h_f64 + w_f32 + cusolver_workspace_gib
        stage2_cpu = 2.0 * w_f32 + 0.5
        block_ws = (128 * k_in * 4 + 3 * n_out * 128 * 4) / gib
        stage3_cd = h_f32 + 3.0 * w_f32 + block_ws

        usable = vram_budget_gib * 0.90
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
# Full-K CD-GPTAQ Calibrator (PyTorch, GPU/CPU memory-bounded)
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
    """Build a column permutation preserving K128 and K8 tile boundaries."""
    import torch as t

    k = int(diag_h.numel())
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"Hierarchical actorder requires K % 128 == 0, got {k}")
    device = diag_h.device
    n_k128 = k // 128
    d3 = diag_h.float().reshape(n_k128, 16, 8)
    p128 = d3.mean(dim=(1, 2)).argsort(descending=True, stable=True)
    d3_1 = d3[p128]
    p8 = d3_1.mean(dim=2).argsort(dim=1, descending=True, stable=True)
    d3_2 = t.gather(d3_1, 1, p8.unsqueeze(-1).expand(-1, -1, 8))
    p1 = d3_2.argsort(dim=2, descending=True, stable=True)

    base128 = (p128 * 128)[:, None, None]
    base8 = (p8 * 8)[:, :, None]
    perm = (base128 + base8 + p1).reshape(k)
    inv_perm = t.empty_like(perm)
    inv_perm[perm] = t.arange(k, device=device, dtype=perm.dtype)
    return perm, inv_perm, p128, p8, p1


_CUDA_FITTER_LIB = None
_CUDA_FITTER_SEARCHED = False


def _get_cuda_fitter():
    """Load optional libtundra_frost_fit_dense.so for fast SM86 CUDA K128 fitting."""
    global _CUDA_FITTER_LIB, _CUDA_FITTER_SEARCHED
    if _CUDA_FITTER_SEARCHED:
        return _CUDA_FITTER_LIB
    _CUDA_FITTER_SEARCHED = True
    candidates: list[Path] = []
    env_so = os.environ.get("TUNDRA_FROST_FIT_SO")
    if env_so:
        candidates.append(Path(env_so))
    candidates.append(Path(__file__).resolve().with_name("libtundra_frost_fit_dense.so"))
    for cand in candidates:
        if cand.is_file():
            lib = ctypes.CDLL(str(cand))
            fn = lib.tundra_fit_k128_block
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            _CUDA_FITTER_LIB = lib
            break
    return _CUDA_FITTER_LIB


def _prepare_cuda_fitter_inputs(w_block, bits: int, book_t, diag_weights=None, device=None):
    """Validate shapes and enforce float4 (16B) / uint2 (8B) / float (4B) pointer alignment."""
    import torch as t

    if int(bits) not in (3, 4):
        raise ValueError(f"CUDA K128 fitter supports bits in (3, 4), got {bits}")
    if w_block.ndim != 2 or int(w_block.shape[0]) <= 0 or int(w_block.shape[1]) != 128:
        raise ValueError(f"CUDA K128 fitter requires w_block shape (N>0, 128), got {tuple(w_block.shape)}")
    expected_book_shape = (64, 8) if int(bits) == 3 else (32, 8)
    if book_t.ndim != 2 or tuple(int(x) for x in book_t.shape) != expected_book_shape:
        raise ValueError(
            f"CUDA K128 fitter (bits={int(bits)}) requires book_t shape {expected_book_shape}, got {tuple(book_t.shape)}"
        )
    if diag_weights is not None and (diag_weights.ndim != 1 or int(diag_weights.shape[0]) != 128):
        raise ValueError(f"CUDA K128 fitter requires diag_weights shape (128,), got {tuple(diag_weights.shape)}")

    target = w_block.device if device is None else device
    w_c = w_block.to(device=target, dtype=t.float32).contiguous()
    if int(w_c.data_ptr()) % 16 != 0:
        w_c = w_c.clone()
    if int(w_c.data_ptr()) % 16 != 0:
        raise RuntimeError(f"CUDA K128 fitter w_block pointer not 16-byte aligned: {hex(int(w_c.data_ptr()))}")

    book_c = book_t.to(device=target, dtype=t.int8).contiguous()
    if int(book_c.data_ptr()) % 8 != 0:
        book_c = book_c.clone()
    if int(book_c.data_ptr()) % 8 != 0:
        raise RuntimeError(f"CUDA K128 fitter book_t pointer not 8-byte aligned: {hex(int(book_c.data_ptr()))}")

    wt_c = None
    if diag_weights is not None:
        wt_c = diag_weights.to(device=target, dtype=t.float32).contiguous()
        if int(wt_c.data_ptr()) % 4 != 0:
            wt_c = wt_c.clone()
        if int(wt_c.data_ptr()) % 4 != 0:
            raise RuntimeError(f"CUDA K128 fitter diag_weights pointer not 4-byte aligned: {hex(int(wt_c.data_ptr()))}")
    return w_c, book_c, wt_c


def _fit_k128_block_cuda(w_block, bits: int, book_t, diag_weights=None, rounds: int = 2):
    """Fast CUDA half-warp K128 fitter matching _fit_k128_block on the exact indexed CUDA device."""
    import torch as t

    lib = _get_cuda_fitter()
    if lib is None:
        raise RuntimeError("CUDA fitter library libtundra_frost_fit_dense.so not found")
    device = _resolve_indexed_device(w_block.device)
    if device.type != "cuda":
        raise RuntimeError("_fit_k128_block_cuda requires a CUDA tensor")
    with t.cuda.device(device):
        w_c, book_c, wt_c = _prepare_cuda_fitter_inputs(w_block, bits, book_t, diag_weights=diag_weights, device=device)
        n_out = int(w_c.shape[0])

        q_out = t.empty((n_out, 128), device=device, dtype=t.float32)
        codes_out = t.empty((n_out, 128), device=device, dtype=t.uint8)
        tids_out = t.empty((n_out, 16), device=device, dtype=t.uint8)
        scales_out = t.empty((n_out,), device=device, dtype=t.uint16)

        stream_ptr = int(t.cuda.current_stream(device).cuda_stream)
        err = lib.tundra_fit_k128_block(
            int(bits),
            int(n_out),
            int(rounds),
            ctypes.c_void_p(int(w_c.data_ptr())),
            ctypes.c_void_p(int(wt_c.data_ptr()) if wt_c is not None else 0),
            ctypes.c_void_p(int(book_c.data_ptr())),
            ctypes.c_void_p(int(q_out.data_ptr())),
            ctypes.c_void_p(int(codes_out.data_ptr())),
            ctypes.c_void_p(int(tids_out.data_ptr())),
            ctypes.c_void_p(int(scales_out.data_ptr())),
            ctypes.c_void_p(stream_ptr),
        )
        if err != 0:
            raise RuntimeError(f"tundra_fit_k128_block failed with cudaError={err}")
    return q_out, codes_out, tids_out, scales_out


def _resolve_fit_backend(fit_backend: str, target_device) -> str:
    if fit_backend not in ("auto", "cuda", "torch"):
        raise ValueError(f"fit_backend must be 'auto', 'cuda', or 'torch', got {fit_backend!r}")
    if fit_backend == "cuda":
        if target_device.type != "cuda":
            raise RuntimeError("fit_backend='cuda' requires a CUDA target device")
        if _get_cuda_fitter() is None:
            raise RuntimeError("fit_backend='cuda' requires libtundra_frost_fit_dense.so")
        return "cuda"
    if fit_backend == "auto" and target_device.type == "cuda" and _get_cuda_fitter() is not None:
        return "cuda"
    return "torch"


def _fit_k128_block(w_block, bits: int, book_t, diag_weights=None, fit_backend: str = "auto"):
    """Fit one [N, 128] block to FROST3 or FROST4 codes, K8 table IDs, and signed FP16 scales."""
    import torch as t

    eff_backend = _resolve_fit_backend(fit_backend, w_block.device)
    if eff_backend == "cuda":
        return _fit_k128_block_cuda(w_block, bits, book_t, diag_weights=diag_weights)

    n_out, k_blk = w_block.shape
    assert k_blk == 128
    device = w_block.device
    w_f = w_block.float()
    if diag_weights is None:
        wt = t.ones((1, 16, 8), device=device, dtype=t.float32)
    else:
        wt = diag_weights.float().reshape(1, 16, 8).clamp_min(1e-12)

    levels_per_bank = 32 if bits == 3 else 16
    book_f = book_t.float().to(device)
    mids = 0.5 * (book_f[:, :-1] + book_f[:, 1:])

    base_s = (w_f.abs().amax(dim=1) / 127.0).clamp_min(2.0 ** -24)
    starts = (1.0, 0.91, 0.82, 0.71, 1.12, 0.60)

    best_cost = t.full((n_out,), float("inf"), device=device, dtype=t.float32)
    best_s = base_s.clone()
    best_bank = t.zeros((n_out,), device=device, dtype=t.int64)
    best_tids = t.zeros((n_out, 16), device=device, dtype=t.int64)
    best_codes = t.zeros((n_out, 16, 8), device=device, dtype=t.int64)
    best_q = t.zeros((n_out, 16, 8), device=device, dtype=t.float32)

    w_g = w_f.reshape(n_out, 16, 8)

    def eval_bank_scale(bank_id: int, s_vec):
        s_fp16 = s_vec.clamp_min(2.0 ** -24).half().float()
        vs = w_g / s_fp16[:, None, None]
        b_start = bank_id * levels_per_bank
        b_end = b_start + levels_per_bank
        b_vals = book_f[b_start:b_end]
        b_mids = mids[b_start:b_end]

        row_chunk = 512 if n_out > 512 else n_out
        out_cost = t.empty((n_out,), device=device, dtype=t.float32)
        out_tid = t.empty((n_out, 16), device=device, dtype=t.int64)
        out_code = t.empty((n_out, 16, 8), device=device, dtype=t.int64)
        out_q = t.empty((n_out, 16, 8), device=device, dtype=t.float32)

        for r0 in range(0, n_out, row_chunk):
            r1 = min(n_out, r0 + row_chunk)
            vc = vs[r0:r1]
            if bits == 4:
                v_cmp = vc.abs()
                neg = vc < 0
            else:
                v_cmp = vc
                neg = None
            k_idx = (v_cmp[:, :, None, :, None] > b_mids[None, None, :, None, :]).sum(dim=-1)
            q_cand = t.gather(
                b_vals[None, None, :, :].expand(r1 - r0, 16, -1, -1),
                dim=-1,
                index=k_idx,
            )
            if bits == 4:
                q_signed = t.where(neg[:, :, None, :], -q_cand, q_cand)
            else:
                q_signed = q_cand
            err = ((vc[:, :, None, :] - q_signed).square() * wt[:, :, None, :]).sum(dim=-1)
            min_err, pick = err.min(dim=-1)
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


def _validate_calibration_params(
    *,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_shift: float = 0.10,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    down_local_aq: float = 0.25,
    swi_power: float = 0.45,
    cd_passes: int = 3,
    tokens: int = 1,
    chunk_tokens: int = 1,
    allow_research_overrides: bool = False,
    fit_backend: str = "auto",
) -> None:
    if not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge < 0.0:
        raise ValueError(f"ridge must be finite and >= 0.0, got {ridge!r}")
    if not isinstance(shrink, (int, float)) or not math.isfinite(shrink) or not (0.0 <= shrink < 1.0):
        raise ValueError(f"shrink must be finite and in [0.0, 1.0), got {shrink!r}")
    if not isinstance(max_shift, (int, float)) or not math.isfinite(max_shift) or not (0.0 <= max_shift <= 0.10):
        raise ValueError(f"max_shift must be finite and in [0.0, 0.10], got {max_shift!r}")
    max_res_cap = 1e-2 if allow_research_overrides else ACCEPTANCE_MAX_REL_RESIDUAL
    if (
        not isinstance(max_rel_residual, (int, float))
        or not math.isfinite(max_rel_residual)
        or not (0.0 < max_rel_residual <= max_res_cap)
    ):
        mode = "research override" if allow_research_overrides else "acceptance"
        raise ValueError(
            f"max_rel_residual must be finite and in (0.0, {max_res_cap:.1e}] in {mode} mode, "
            f"got {max_rel_residual!r}"
        )
    if not isinstance(down_local_aq, (int, float)) or not math.isfinite(down_local_aq):
        raise ValueError(f"down_local_aq must be finite, got {down_local_aq!r}")
    if allow_research_overrides:
        if not (0.0 <= down_local_aq <= 0.50):
            raise ValueError(
                f"down_local_aq must be in [0.0, 0.50] in research override mode, got {down_local_aq!r}"
            )
    else:
        if not any(math.isclose(down_local_aq, v, rel_tol=0.0, abs_tol=1e-12) for v in ALLOWED_DOWN_LOCAL_AQ):
            raise ValueError(
                f"down_local_aq must be in {ALLOWED_DOWN_LOCAL_AQ} in acceptance mode "
                f"(pass allow_research_overrides=True / --allow-research-overrides for research ablations), "
                f"got {down_local_aq!r}"
            )
    if not isinstance(swi_power, (int, float)) or not math.isfinite(swi_power) or not (0.0 <= swi_power <= 1.0):
        raise ValueError(f"swi_power must be finite and in [0.0, 1.0], got {swi_power!r}")
    if not isinstance(cd_passes, int) or cd_passes < 0:
        raise ValueError(f"cd_passes must be an integer >= 0, got {cd_passes!r}")
    if not isinstance(tokens, int) or tokens <= 0:
        raise ValueError(f"tokens must be > 0, got {tokens!r}")
    if not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be > 0, got {chunk_tokens!r}")
    if fit_backend not in ("auto", "cuda", "torch"):
        raise ValueError(f"fit_backend must be 'auto', 'cuda', or 'torch', got {fit_backend!r}")


def _resolve_indexed_device(dev) -> Any:
    import torch as t

    d = t.device(dev)
    if d.type == "cuda" and d.index is None:
        return t.device("cuda", t.cuda.current_device())
    return d


def prepare_regularized_hessian_cpu(
    H_perm,
    WCt_perm,
    *,
    ridge: float = 0.02,
    shrink: float = 0.0,
) -> tuple[Any, Any, float]:
    """Symmetrize and apply shrink/ridge to H_perm, returning CPU float32 (H_reg_cpu, WCt_cpu, diag_mean)."""
    import torch as t

    _validate_calibration_params(ridge=ridge, shrink=shrink)
    H_sym = 0.5 * (H_perm + H_perm.T)
    diag = H_sym.diagonal().clone()
    diag_mean = float(diag.mean().clamp_min(1e-8).item())
    if shrink > 0.0:
        H_sym.mul_(1.0 - shrink)
        H_sym.diagonal().add_(shrink * diag)
    H_sym.diagonal().add_(ridge * diag_mean + 1e-10)
    del diag
    H_reg_cpu = H_sym.detach().to(device="cpu", dtype=t.float32, copy=True)
    WCt_cpu = WCt_perm.detach().to(device="cpu", dtype=t.float32, copy=True)
    del H_sym
    return H_reg_cpu, WCt_cpu, diag_mean


def safe_cholesky_gptq_from_cpu(
    H_reg_cpu,
    WCt_cpu,
    diag_mean: float,
    orig_device,
    *,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    chol_device: str = "auto",
    force_dtype: str | None = None,
    allow_research_overrides: bool = False,
):
    """Solve regularized Cholesky and GPTQ upper factor from CPU-staged inputs.

    Caller MUST drop all GPU Hessian/WCt/weight references before calling this function
    so FP32 and FP64 Hessians never coexist on GPU. Always operates strictly on the
    exact indexed CUDA device (`orig_device`) via `torch.cuda.device(target_device)`.
    Checks solve residual on the actual cast FP32 correction before clipping, records
    the full attempt trace, and reports both `l_diag_ratio_sq` and exact
    `cond_h_inf = ||H||_inf * ||H^-1||_inf`.
    """
    import torch as t

    _validate_calibration_params(
        ridge=ridge,
        shrink=shrink,
        max_rel_residual=max_rel_residual,
        allow_research_overrides=allow_research_overrides,
    )
    if force_dtype not in (None, "float32", "float64"):
        raise ValueError(f"force_dtype must be None, 'float32', or 'float64', got {force_dtype!r}")
    if H_reg_cpu.device.type != "cpu" or WCt_cpu.device.type != "cpu":
        raise ValueError("safe_cholesky_gptq_from_cpu requires CPU-staged H_reg_cpu and WCt_cpu tensors")

    target_device = _resolve_indexed_device(orig_device)
    k = int(H_reg_cpu.size(0))
    use_cpu = (chol_device == "cpu") or (target_device.type != "cuda")

    attempts: list[tuple[Any, Any, float]] = []
    if not use_cpu:
        if force_dtype != "float64":
            attempts.append((target_device, t.float32, 1.0))
        if force_dtype != "float32":
            attempts.append((target_device, t.float64, 1.0))
            attempts.append((target_device, t.float64, 4.0))
    if force_dtype != "float32":
        attempts.extend([
            (t.device("cpu"), t.float64, 1.0),
            (t.device("cpu"), t.float64, 4.0),
            (t.device("cpu"), t.float64, 16.0),
        ])
    else:
        attempts.append((t.device("cpu"), t.float32, 1.0))

    last_err = ""
    attempt_trace: list[dict[str, Any]] = []
    for attempt_idx, (dev, dtype, mult) in enumerate(attempts, start=1):
        dtype_name = str(dtype).split(".")[-1]
        H_try = None
        L = None
        wct_dev = None
        w_corr_d = None
        w_corr_f32_cpu = None
        w_corr_eval = None
        H_inv = None
        U = None
        U_cpu = None
        try:
            ctx = t.cuda.device(dev) if dev.type == "cuda" else None
            if ctx is not None:
                ctx.__enter__()
            try:
                if dev.type == "cuda":
                    t.cuda.empty_cache()
                H_try = H_reg_cpu.to(device=dev, dtype=dtype)
                if mult > 1.0:
                    H_try.diagonal().add_((mult - 1.0) * ridge * diag_mean + 1e-8)
                L, info = t.linalg.cholesky_ex(H_try)
                if int(info.item()) != 0 or not bool(t.isfinite(L).all().item()):
                    last_err = f"cholesky_ex info={int(info.item())} on {dev}/{dtype}"
                    attempt_trace.append({
                        "attempt": attempt_idx,
                        "device": str(dev),
                        "dtype": dtype_name,
                        "ridge_mult": float(mult),
                        "status": "rejected",
                        "reason": last_err,
                    })
                    continue

                l_diag = L.diagonal().abs()
                l_max = float(l_diag.max().item())
                l_min = float(l_diag.min().clamp_min(1e-30).item())
                l_diag_ratio_sq = (l_max / l_min) ** 2

                wct_dev = WCt_cpu.to(device=dev, dtype=dtype)
                w_corr_d = t.cholesky_solve(wct_dev.T, L).T
                if not bool(t.isfinite(w_corr_d).all().item()):
                    last_err = f"non-finite w_corr_d on {dev}/{dtype}"
                    attempt_trace.append({
                        "attempt": attempt_idx,
                        "device": str(dev),
                        "dtype": dtype_name,
                        "ridge_mult": float(mult),
                        "status": "rejected",
                        "l_diag_ratio_sq": float(l_diag_ratio_sq),
                        "reason": last_err,
                    })
                    continue

                # Check residual of the ACTUAL cast FP32 correction before clipping.
                w_corr_f32_cpu = w_corr_d.detach().to(device="cpu", dtype=t.float32)
                del w_corr_d
                w_corr_d = None
                if not bool(t.isfinite(w_corr_f32_cpu).all().item()):
                    last_err = f"non-finite FP32 cast w_corr on {dev}/{dtype}"
                    attempt_trace.append({
                        "attempt": attempt_idx,
                        "device": str(dev),
                        "dtype": dtype_name,
                        "ridge_mult": float(mult),
                        "status": "rejected",
                        "l_diag_ratio_sq": float(l_diag_ratio_sq),
                        "reason": last_err,
                    })
                    continue

                wct_norm = float(t.linalg.vector_norm(wct_dev).item())
                if wct_norm > 0.0:
                    w_corr_eval = w_corr_f32_cpu.to(device=dev, dtype=dtype)
                    res_norm = float(t.linalg.vector_norm((w_corr_eval @ H_try) - wct_dev).item())
                    del w_corr_eval
                    w_corr_eval = None
                    rel_residual = res_norm / wct_norm
                else:
                    rel_residual = 0.0
                del wct_dev
                wct_dev = None
                if not math.isfinite(rel_residual) or rel_residual > max_rel_residual:
                    last_err = (
                        f"rel_residual={rel_residual:.3e} > {max_rel_residual:.1e} "
                        f"(l_diag_ratio_sq={l_diag_ratio_sq:.3e}) on {dev}/{dtype}"
                    )
                    attempt_trace.append({
                        "attempt": attempt_idx,
                        "device": str(dev),
                        "dtype": dtype_name,
                        "ridge_mult": float(mult),
                        "status": "rejected",
                        "l_diag_ratio_sq": float(l_diag_ratio_sq),
                        "rel_residual": float(rel_residual),
                        "reason": last_err,
                    })
                    continue

                # Compute ||H||_inf and free H_try BEFORE cholesky_inverse(L) so H_try, L,
                # and H_inv never coexist in FP64 on GPU; then compute ||H^-1||_inf and U.
                h_norm_inf = float(t.linalg.matrix_norm(H_try, ord=float("inf")).item())
                del H_try
                H_try = None
                if dev.type == "cuda":
                    t.cuda.empty_cache()

                H_inv = t.cholesky_inverse(L)
                del L
                L = None
                if dev.type == "cuda":
                    t.cuda.empty_cache()

                hinv_norm_inf = float(t.linalg.matrix_norm(H_inv, ord=float("inf")).item())
                cond_h_inf = h_norm_inf * hinv_norm_inf
                # Symmetrize H_inv in-place (peak 2x instead of 4x from 0.5*(H_inv + H_inv.T)).
                H_inv.add_(H_inv.T.clone()).mul_(0.5)
                if dev.type == "cuda":
                    t.cuda.empty_cache()

                U, u_info = t.linalg.cholesky_ex(H_inv, upper=True)
                del H_inv
                H_inv = None
                if int(u_info.item()) != 0 or not bool(t.isfinite(U).all().item()):
                    last_err = f"upper cholesky_ex info={int(u_info.item())} on {dev}/{dtype}"
                    attempt_trace.append({
                        "attempt": attempt_idx,
                        "device": str(dev),
                        "dtype": dtype_name,
                        "ridge_mult": float(mult),
                        "status": "rejected",
                        "l_diag_ratio_sq": float(l_diag_ratio_sq),
                        "rel_residual": float(rel_residual),
                        "reason": last_err,
                    })
                    continue

                U_cpu = U.detach().to(device="cpu", dtype=t.float32)
                del U
                U = None
                if dev.type == "cuda":
                    t.cuda.empty_cache()
                if not bool(t.isfinite(U_cpu).all().item()):
                    last_err = f"non-finite FP32 cast U on {dev}/{dtype}"
                    attempt_trace.append({
                        "attempt": attempt_idx,
                        "device": str(dev),
                        "dtype": dtype_name,
                        "ridge_mult": float(mult),
                        "status": "rejected",
                        "l_diag_ratio_sq": float(l_diag_ratio_sq),
                        "rel_residual": float(rel_residual),
                        "reason": last_err,
                    })
                    continue
            finally:
                del H_try, L, wct_dev, w_corr_d, w_corr_eval, H_inv, U
                H_try = L = wct_dev = w_corr_d = w_corr_eval = H_inv = U = None
                if dev.type == "cuda":
                    t.cuda.empty_cache()
                if ctx is not None:
                    ctx.__exit__(None, None, None)

            # All FP64 GPU allocations are completely freed; stage FP32 outputs on target_device.
            out_ctx = t.cuda.device(target_device) if target_device.type == "cuda" else None
            if out_ctx is not None:
                out_ctx.__enter__()
            try:
                H_out = H_reg_cpu.to(device=target_device, dtype=t.float32)
                if mult > 1.0:
                    H_out.diagonal().add_((mult - 1.0) * ridge * diag_mean + 1e-8)
                w_corr = w_corr_f32_cpu.to(device=target_device, dtype=t.float32)
                U_out = U_cpu.to(device=target_device, dtype=t.float32)
            finally:
                if out_ctx is not None:
                    out_ctx.__exit__(None, None, None)
            del w_corr_f32_cpu, U_cpu

            attempt_trace.append({
                "attempt": attempt_idx,
                "device": str(dev),
                "dtype": dtype_name,
                "ridge_mult": float(mult),
                "status": "passed",
                "l_diag_ratio_sq": float(l_diag_ratio_sq),
                "cond_h_inf": float(cond_h_inf),
                "rel_residual": float(rel_residual),
            })
            chol_meta = {
                "solver": f"{dev}:{dtype_name}:ridge_x{mult:g}",
                "shrink": float(shrink),
                "ridge_applied": float(ridge * mult),
                "l_diag_ratio_sq": float(l_diag_ratio_sq),
                "cond_h_inf": float(cond_h_inf),
                "rel_residual": float(rel_residual),
                "attempts": attempt_trace,
            }
            return H_out, w_corr, U_out, chol_meta
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                last_err = f"OOM on {dev}/{dtype}"
                attempt_trace.append({
                    "attempt": attempt_idx,
                    "device": str(dev),
                    "dtype": dtype_name,
                    "ridge_mult": float(mult),
                    "status": "oom",
                    "reason": last_err,
                })
                continue
            raise

    raise RuntimeError(f"Cholesky failed for K={k}: {last_err}")


def safe_cholesky_gptq(
    H_perm,
    WCt_perm,
    *,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    chol_device: str = "auto",
    force_dtype: str | None = None,
    target_device: Any = "cpu",
    allow_research_overrides: bool = False,
):
    """CPU-only compatibility wrapper staging inputs and dropping local refs before solving.

    Rejects CUDA inputs explicitly so caller GPU tensors can never coexist with FP64 solve
    buffers; for GPU inputs, use the two-phase API:
      1. H_reg_cpu, WCt_cpu, diag_mean = prepare_regularized_hessian_cpu(H_perm, WCt_perm, ...)
      2. del H_perm, WCt_perm; torch.cuda.empty_cache()
      3. safe_cholesky_gptq_from_cpu(H_reg_cpu, WCt_cpu, diag_mean, orig_device, ...)
    """
    if H_perm.device.type != "cpu" or WCt_perm.device.type != "cpu":
        raise ValueError(
            "safe_cholesky_gptq accepts CPU tensors only to guarantee zero FP32/FP64 GPU coexistence; "
            "for GPU tensors call prepare_regularized_hessian_cpu(), drop GPU references, and call "
            "safe_cholesky_gptq_from_cpu()"
        )
    dest_device = _resolve_indexed_device(target_device)
    H_reg_cpu, WCt_cpu, diag_mean = prepare_regularized_hessian_cpu(
        H_perm, WCt_perm, ridge=ridge, shrink=shrink
    )
    # Drop local input references BEFORE invoking safe_cholesky_gptq_from_cpu.
    del H_perm, WCt_perm
    return safe_cholesky_gptq_from_cpu(
        H_reg_cpu,
        WCt_cpu,
        diag_mean,
        dest_device,
        ridge=ridge,
        shrink=shrink,
        max_rel_residual=max_rel_residual,
        chol_device=chol_device,
        force_dtype=force_dtype,
        allow_research_overrides=allow_research_overrides,
    )


def quantize_matrix_full_k_cd_gptaq(
    w_fp32,
    activations_iter,
    *,
    bits: int,
    zero: bool,
    act_mode: str,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_shift: float = 0.10,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    cd_passes: int = 3,
    chol_device: str = "auto",
    verify_decode: bool = True,
    custom_books: dict[str, np.ndarray] | None = None,
    allow_cd_skip: bool = False,
    device=None,
    force_chol_dtype: str | None = None,
    fit_backend: str = "auto",
    allow_research_overrides: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Run memory-bounded Full-K CD-GPTAQ on one dense matrix W [N, K].

    `w_fp32` may reside on CPU or GPU; if `device` is supplied it controls the compute
    device while keeping inactive copies offloaded to CPU during Stage 2 Cholesky so
    FP32 and FP64 Hessians never coexist on GPU.
    """
    import torch as t

    _validate_calibration_params(
        ridge=ridge,
        shrink=shrink,
        max_shift=max_shift,
        max_rel_residual=max_rel_residual,
        cd_passes=cd_passes,
        allow_research_overrides=allow_research_overrides,
        fit_backend=fit_backend,
    )

    t0 = time.monotonic()
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    target_device = _resolve_indexed_device(w_fp32.device if device is None else device)
    eff_fit_backend = _resolve_fit_backend(fit_backend, target_device)
    n_out, k_in = int(w_fp32.shape[0]), int(w_fp32.shape[1])
    if (n_out % 16) != 0 or (k_in % 128) != 0:
        raise ValueError(f"Dense FROST requires N%16==0, K%128==0; got ({n_out}, {k_in})")
    if act_mode not in ("a32", "a64"):
        raise ValueError(f"act_mode must be 'a32' or 'a64', got {act_mode!r}")

    q_fn = quantize_act_a32 if act_mode == "a32" else quantize_act_a64
    book_np = codebook_table(bits, zero=zero, custom_books=custom_books)

    dev_ctx = t.cuda.device(target_device) if target_device.type == "cuda" else None
    if dev_ctx is not None:
        dev_ctx.__enter__()
    try:
        book_t = t.tensor(book_np, device=target_device, dtype=t.int8)
        w_stage1 = w_fp32.to(device=target_device, dtype=t.float32)

        # Stage 1: Streaming chunked accumulation of H = A^T A and W@C^T = (W @ Delta^T) @ A
        H = t.zeros((k_in, k_in), device=target_device, dtype=t.float32)
        WCt = t.zeros((n_out, k_in), device=target_device, dtype=t.float32)
        total_tokens = 0
        for item in activations_iter:
            if isinstance(item, tuple):
                ac_raw, delta_raw = item
                ac = ac_raw.to(device=target_device, dtype=t.float32, non_blocking=True)
                delta = delta_raw.to(device=target_device, dtype=t.float32, non_blocking=True)
            else:
                xc = item.to(device=target_device, dtype=t.float32, non_blocking=True)
                ac = q_fn(xc)
                delta = xc - ac
                del xc
            H.addmm_(ac.T, ac)
            w_delta_t = t.mm(w_stage1, delta.T)
            WCt.addmm_(w_delta_t, ac)
            total_tokens += int(ac.size(0))
            del ac, delta, w_delta_t

        if total_tokens <= 0:
            raise ValueError("Empty activation stream")
        inv_tok = 1.0 / float(total_tokens)
        H.mul_(inv_tok)
        WCt.mul_(inv_tok)

        # Stage 2: Hierarchical 128/8 actorder + CPU staging BEFORE Cholesky.
        # Drop ALL GPU FP32 H, WCt, and W references before entering Cholesky so FP32+FP64 never coexist.
        perm, inv_perm, p128, p8, p1 = build_hierarchical_actorder(H.diagonal())
        W_perm_cpu = w_stage1.index_select(1, perm).detach().cpu()
        del w_stage1
        H_perm = H.index_select(0, perm).index_select(1, perm)
        del H
        WCt_perm = WCt.index_select(1, perm)
        del WCt
        H_reg_cpu, WCt_cpu, diag_mean = prepare_regularized_hessian_cpu(
            H_perm, WCt_perm, ridge=ridge, shrink=shrink
        )
        del H_perm, WCt_perm
        if target_device.type == "cuda":
            t.cuda.empty_cache()

        H_reg, w_corr, U, chol_meta = safe_cholesky_gptq_from_cpu(
            H_reg_cpu,
            WCt_cpu,
            diag_mean,
            target_device,
            ridge=ridge,
            shrink=shrink,
            max_rel_residual=max_rel_residual,
            chol_device=chol_device,
            force_dtype=force_chol_dtype,
            allow_research_overrides=allow_research_overrides,
        )
        del H_reg_cpu, WCt_cpu
        W_perm = W_perm_cpu.to(device=target_device, dtype=t.float32)
        del W_perm_cpu

        # Fix 1 / P1-3: max_shift in [0.0, 0.10] strictly enforced; max_shift==0 zeroes w_corr.
        w_norm = float(t.linalg.vector_norm(W_perm).item())
        corr_norm = float(t.linalg.vector_norm(w_corr).item())
        shift_ratio_raw = corr_norm / max(w_norm, 1e-12)
        shift_clipped = False
        if max_shift == 0.0:
            if corr_norm > 0.0:
                w_corr.zero_()
                shift_clipped = True
            shift_ratio_applied = 0.0
        elif w_norm > 0.0 and corr_norm > max_shift * w_norm:
            w_corr.mul_((max_shift * w_norm) / corr_norm)
            shift_clipped = True
            shift_ratio_applied = float(max_shift)
        else:
            shift_ratio_applied = float(shift_ratio_raw)

        W_star = W_perm + w_corr
        del W_perm, w_corr

        # Stage 3a: Sequential Full-K GPTQ over K128 blocks using full upper factor U
        n_k128 = k_in // 128
        W_work = W_star.clone()
        W_hat = t.empty_like(W_star)
        codes_perm = t.empty((n_out, k_in), device=target_device, dtype=t.uint8)
        tids_perm = t.empty((n_out, k_in // 8), device=target_device, dtype=t.uint8)
        scales_perm = t.empty((n_out, n_k128), device=target_device, dtype=t.uint16)

        diag_h_reg = H_reg.diagonal()
        for b_idx in range(n_k128):
            c0 = b_idx * 128
            c1 = c0 + 128
            w_blk = W_work[:, c0:c1]
            q_blk, c_blk, tid_blk, s_blk = _fit_k128_block(
                w_blk, bits, book_t, diag_weights=diag_h_reg[c0:c1], fit_backend=eff_fit_backend
            )
            W_hat[:, c0:c1] = q_blk
            codes_perm[:, c0:c1] = c_blk
            tids_perm[:, b_idx * 16 : (b_idx + 1) * 16] = tid_blk
            scales_perm[:, b_idx] = s_blk

            if c1 < k_in:
                err = w_blk - q_blk
                U_bb = U[c0:c1, c0:c1]
                err_scaled = t.linalg.solve_triangular(U_bb.T, err.T, upper=False).T
                W_work[:, c1:].addmm_(err_scaled, U[c0:c1, c1:], beta=1.0, alpha=-1.0)
                del err, err_scaled

        del W_work, U

        def quad_loss(w_q, w_ref, h_mat) -> float:
            diff = w_q - w_ref
            return float((diff * (diff @ h_mat)).sum().item())

        loss_after_gptq = quad_loss(W_hat, W_star, H_reg)

        # Stage 3b: Monotonic Coordinate Descent over K128 blocks (cd_passes).
        cd_accepted_rows = 0
        cd_total_rows = 0
        cd_skipped_blocks = 0
        cd_chol_calls = 0
        if cd_passes > 0:
            L_blocks: list[Any] = []
            for b_idx in range(n_k128):
                c0 = b_idx * 128
                c1 = c0 + 128
                H_bb = H_reg[c0:c1, c0:c1]
                L_bb, info_bb = t.linalg.cholesky_ex(0.5 * (H_bb + H_bb.T))
                cd_chol_calls += 1
                if int(info_bb.item()) != 0 or not bool(t.isfinite(L_bb).all().item()):
                    cd_skipped_blocks += 1
                    L_blocks.append(None)
                else:
                    L_blocks.append(L_bb)
            if cd_skipped_blocks > 0 and not allow_cd_skip:
                raise RuntimeError(
                    f"CD block Cholesky failed on {cd_skipped_blocks}/{n_k128} K128 blocks"
                )

            G = (W_hat - W_star) @ H_reg
            for _pass in range(cd_passes):
                for b_idx in range(n_k128):
                    L_bb = L_blocks[b_idx]
                    if L_bb is None:
                        continue
                    c0 = b_idx * 128
                    c1 = c0 + 128
                    H_bb = H_reg[c0:c1, c0:c1]
                    G_b = G[:, c0:c1]
                    step = t.cholesky_solve(G_b.T, L_bb).T
                    w_target = W_hat[:, c0:c1] - step
                    q_new, c_new, tid_new, s_new = _fit_k128_block(
                        w_target, bits, book_t, diag_weights=H_bb.diagonal(), fit_backend=eff_fit_backend
                    )
                    dw = q_new - W_hat[:, c0:c1]
                    delta_loss = (dw * (2.0 * G_b + dw @ H_bb)).sum(dim=1)
                    accept = delta_loss < 0.0
                    cd_total_rows += n_out
                    if accept.any():
                        cd_accepted_rows += int(accept.sum().item())
                        dw_acc = t.where(accept[:, None], dw, t.zeros_like(dw))
                        W_hat[:, c0:c1] = t.where(accept[:, None], q_new, W_hat[:, c0:c1])
                        codes_perm[:, c0:c1] = t.where(accept[:, None], c_new, codes_perm[:, c0:c1])
                        tids_perm[:, b_idx * 16 : (b_idx + 1) * 16] = t.where(
                            accept[:, None], tid_new, tids_perm[:, b_idx * 16 : (b_idx + 1) * 16]
                        )
                        scales_perm[:, b_idx] = t.where(accept, s_new, scales_perm[:, b_idx])
                        G.addmm_(dw_acc, H_reg[c0:c1, :])
            del G, L_blocks

        loss_after_cd = quad_loss(W_hat, W_star, H_reg)
        del W_star, H_reg

        # Stage 4: Lossless hierarchical unpermute back to original column order
        inv_p128 = t.empty_like(p128)
        inv_p128[p128] = t.arange(n_k128, device=target_device, dtype=p128.dtype)
        scales_orig = scales_perm.index_select(1, inv_p128)

        tids_3d = tids_perm.reshape(n_out, n_k128, 16)
        inv_p8 = t.empty_like(p8)
        inv_p8.scatter_(1, p8, t.arange(16, device=target_device, dtype=p8.dtype).unsqueeze(0).expand(n_k128, -1))
        tids_unp8 = t.gather(tids_3d, 2, inv_p8.unsqueeze(0).expand(n_out, -1, -1))
        tids_orig = tids_unp8.index_select(1, inv_p128).reshape(n_out, k_in // 8)

        codes_orig = codes_perm.index_select(1, inv_perm)
        w_hat_orig = W_hat.index_select(1, inv_perm)

        codes_np = codes_orig.cpu().numpy()
        tids_np = tids_orig.cpu().numpy()
        scales_np = scales_orig.cpu().numpy()
        w_hat_np = w_hat_orig.cpu().numpy() if verify_decode else None
        del codes_orig, tids_orig, scales_orig, w_hat_orig, codes_perm, tids_perm, scales_perm, W_hat
    finally:
        if target_device.type == "cuda":
            t.cuda.empty_cache()
        if dev_ctx is not None:
            dev_ctx.__exit__(None, None, None)

    packed = pack_dense_tiles(bits, codes_np, tids_np, scales_np)

    decode_max_diff: int | None
    dequant_max_diff: float | None
    if verify_decode:
        dec_levels, dec_scales = decode_dense_tiles(packed, bits, n_out, k_in, book_np)
        bank = (scales_np >> np.uint16(15)).astype(np.int32)
        bank_k8 = np.repeat(bank, 16, axis=1)
        row_t = tids_np.astype(np.int32) + bank_k8 * (32 if bits == 3 else 16)
        row_t_k = np.repeat(row_t, 8, axis=1)
        exp_levels = book_np.astype(np.int32)[row_t_k, codes_np.astype(np.int32) & 7]
        if bits == 4:
            exp_levels = np.where((codes_np & 8) != 0, -exp_levels, exp_levels)
        decode_max_diff = int(np.max(np.abs(dec_levels - exp_levels)))
        dec_w = dec_levels.astype(np.float32) * np.repeat(dec_scales, 128, axis=1)
        dequant_max_diff = float(np.max(np.abs(dec_w - w_hat_np)))
        if decode_max_diff != 0 or dequant_max_diff != 0.0:
            raise RuntimeError(
                f"Tile roundtrip failed: decode_max_diff={decode_max_diff}, "
                f"dequant_max_diff={dequant_max_diff}"
            )
        verify_decode_status = "passed"
    else:
        decode_max_diff = None
        dequant_max_diff = None
        verify_decode_status = "skipped"

    elapsed = time.monotonic() - t0
    stats = {
        "n_out": n_out,
        "k_in": k_in,
        "bits": bits,
        "zero": bool(zero),
        "act_mode": act_mode,
        "tokens": total_tokens,
        "chol_solver": chol_meta["solver"],
        "chol_attempts": chol_meta["attempts"],
        "fit_backend_requested": fit_backend,
        "fit_backend_effective": eff_fit_backend,
        "shrink": chol_meta["shrink"],
        "ridge_applied": chol_meta["ridge_applied"],
        "l_diag_ratio_sq": chol_meta["l_diag_ratio_sq"],
        "cond_h_inf": chol_meta["cond_h_inf"],
        "rel_residual": chol_meta["rel_residual"],
        "max_shift": float(max_shift),
        "shift_ratio_raw": float(shift_ratio_raw),
        "shift_ratio_applied": float(shift_ratio_applied),
        "shift_clipped": bool(shift_clipped),
        "loss_after_gptq": loss_after_gptq,
        "loss_after_cd": loss_after_cd,
        "cd_improved": loss_after_cd <= loss_after_gptq + 1e-6 * max(1.0, abs(loss_after_gptq)),
        "cd_accepted_rows": cd_accepted_rows,
        "cd_total_rows": cd_total_rows,
        "cd_chol_calls": cd_chol_calls,
        "cd_skipped_blocks": cd_skipped_blocks,
        "verify_decode_status": verify_decode_status,
        "decode_max_diff": decode_max_diff,
        "dequant_max_diff": dequant_max_diff,
        "packed_bytes": len(packed),
        "elapsed_s": round(elapsed, 3),
    }
    return packed, stats


def calibrate_layer_ffn(
    w_gate_cpu,
    w_up_cpu,
    w_down_cpu,
    x_cpu,
    *,
    profile: str = "frost3.5",
    zero: bool | None = None,
    chunk_tokens: int = 128,
    swi_power: float = 0.45,
    down_local_aq: float = 0.25,
    cd_passes: int = 3,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_shift: float = 0.10,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    device_str: str = "auto",
    chol_device: str = "auto",
    custom_books: dict[str, np.ndarray] | None = None,
    force_chol_dtype: str | None = None,
    fit_backend: str = "auto",
    allow_research_overrides: bool = False,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Calibrate one dense FFN layer (gate, up, down) sequentially with quantized readback.

    Fix 2, Fix 7, P1-2, P1-3:
      - Validates all calibration parameters upfront.
      - Pins all CUDA work strictly to the exact indexed device via torch.cuda.device(device).
      - Keeps inactive matrices on CPU so caller holds ZERO GPU weight copies during Stage 2 Cholesky.
      - Quantizes gate and up sequentially, reads back packed tiles via decode_dense_matrix_f32
        using the active codebooks, and forms hq_raw WITHOUT double-dividing up by alpha.
      - Feeds down (a64(hq_raw), Delta_h) where:
          Delta_h = hq_raw - a64(hq_raw) + down_local_aq * (h_local - hq_raw).
    """
    import torch as t

    if profile not in PROFILE_TYPES:
        raise ValueError(f"Unsupported FROST profile {profile!r}")
    if x_cpu.ndim != 2 or int(x_cpu.shape[0]) <= 0:
        raise ValueError(f"x_cpu must be 2D [T, hidden] with T > 0, got shape {tuple(x_cpu.shape)}")
    ffn, hidden = int(w_gate_cpu.shape[0]), int(w_gate_cpu.shape[1])
    if int(x_cpu.shape[1]) != hidden:
        raise ValueError(f"x_cpu hidden dim {int(x_cpu.shape[1])} != weight hidden dim {hidden}")
    if tuple(w_up_cpu.shape) != (ffn, hidden) or tuple(w_down_cpu.shape) != (hidden, ffn):
        raise ValueError(
            f"FFN shape mismatch: gate={tuple(w_gate_cpu.shape)} up={tuple(w_up_cpu.shape)} down={tuple(w_down_cpu.shape)}"
        )
    if not bool(t.isfinite(x_cpu.float()).all().item()):
        raise ValueError("x_cpu contains non-finite values")
    tokens = int(x_cpu.shape[0])
    _validate_calibration_params(
        ridge=ridge,
        shrink=shrink,
        max_shift=max_shift,
        max_rel_residual=max_rel_residual,
        down_local_aq=down_local_aq,
        swi_power=swi_power,
        cd_passes=cd_passes,
        tokens=tokens,
        chunk_tokens=chunk_tokens,
        allow_research_overrides=allow_research_overrides,
        fit_backend=fit_backend,
    )

    if device_str == "auto":
        device = _resolve_indexed_device("cuda" if t.cuda.is_available() else "cpu")
    else:
        device = _resolve_indexed_device(device_str)

    g_type, u_type, d_type = PROFILE_TYPES[profile]
    use_zero = default_zero_for_profile(profile) if zero is None else bool(zero)
    g_bits, u_bits, d_bits = g_type - 157, u_type - 157, d_type - 157

    dev_ctx = t.cuda.device(device) if device.type == "cuda" else None
    if dev_ctx is not None:
        dev_ctx.__enter__()
    try:
        if device.type == "cuda":
            t.cuda.init()
            t.cuda.reset_peak_memory_stats(device)

        # Pass 1: SwiGLU channel scaling (keep only gate + up active briefly, then release both).
        w_gate_dev = w_gate_cpu.to(device=device, dtype=t.float32)
        w_up_dev = w_up_cpu.to(device=device, dtype=t.float32)
        h_abs_sum = t.zeros((ffn,), device=device, dtype=t.float32)
        for t0 in range(0, tokens, chunk_tokens):
            xc = x_cpu[t0 : t0 + chunk_tokens].to(device=device, dtype=t.float32)
            g = xc @ w_gate_dev.T
            u = xc @ w_up_dev.T
            h = (g * t.sigmoid(g)) * u
            h_abs_sum += h.abs().sum(dim=0)
            del xc, g, u, h
        alpha = compute_swi_scale(h_abs_sum / float(tokens), swi_power=swi_power)
        alpha_cpu = alpha.detach().cpu()
        del w_gate_dev, w_up_dev, h_abs_sum, alpha
        if device.type == "cuda":
            t.cuda.empty_cache()

        def gu_chunks():
            for t0 in range(0, tokens, chunk_tokens):
                yield x_cpu[t0 : t0 + chunk_tokens]

        # Step 2a: Quantize gate from CPU weight (caller holds zero GPU weight copies during Cholesky).
        packed_gate, st_gate = quantize_matrix_full_k_cd_gptaq(
            w_gate_cpu,
            gu_chunks(),
            bits=g_bits,
            zero=use_zero,
            act_mode="a32",
            ridge=ridge,
            shrink=shrink,
            max_shift=max_shift,
            max_rel_residual=max_rel_residual,
            cd_passes=cd_passes,
            chol_device=chol_device,
            custom_books=custom_books,
            device=device,
            force_chol_dtype=force_chol_dtype,
            fit_backend=fit_backend,
            allow_research_overrides=allow_research_overrides,
        )

        # Step 2b: Quantize scaled up from CPU weight.
        w_up_scaled_cpu = w_up_cpu.float() / alpha_cpu[:, None]
        packed_up, st_up = quantize_matrix_full_k_cd_gptaq(
            w_up_scaled_cpu,
            gu_chunks(),
            bits=u_bits,
            zero=use_zero,
            act_mode="a32",
            ridge=ridge,
            shrink=shrink,
            max_shift=max_shift,
            max_rel_residual=max_rel_residual,
            cd_passes=cd_passes,
            chol_device=chol_device,
            custom_books=custom_books,
            device=device,
            force_chol_dtype=force_chol_dtype,
            fit_backend=fit_backend,
            allow_research_overrides=allow_research_overrides,
        )

        # Step 2c: Read back quantized gate/up matrices from packed FROST tiles and active books!
        book_g = codebook_table(g_bits, zero=use_zero, custom_books=custom_books)
        book_u = codebook_table(u_bits, zero=use_zero, custom_books=custom_books)
        w_hat_gate_cpu = t.from_numpy(decode_dense_matrix_f32(packed_gate, g_bits, ffn, hidden, book_g))
        w_hat_up_scaled_cpu = t.from_numpy(decode_dense_matrix_f32(packed_up, u_bits, ffn, hidden, book_u))

        # Keep w_down_scaled on CPU so caller holds ZERO GPU tensors during down Stage 2 Cholesky!
        w_down_scaled_cpu = w_down_cpu.float() * alpha_cpu[None, :]
        dn = float(down_local_aq)

        hq_rms_acc = 0.0
        hloc_rms_acc = 0.0
        hdiff_rms_acc = 0.0

        def down_pair_chunks():
            nonlocal hq_rms_acc, hloc_rms_acc, hdiff_rms_acc
            wg_q = w_hat_gate_cpu.to(device=device, dtype=t.float32)
            wu_q_s = w_hat_up_scaled_cpu.to(device=device, dtype=t.float32)
            wg_fp = w_gate_cpu.to(device=device, dtype=t.float32) if dn != 0.0 else None
            wu_fp_s = w_up_scaled_cpu.to(device=device, dtype=t.float32) if dn != 0.0 else None
            try:
                for t0 in range(0, tokens, chunk_tokens):
                    xc = x_cpu[t0 : t0 + chunk_tokens].to(device=device, dtype=t.float32)
                    xq = quantize_act_a32(xc)
                    # IMPORTANT: wu_q_s already has / alpha baked in -- do NOT divide by alpha again!
                    g_q = xq @ wg_q.T
                    u_q = xq @ wu_q_s.T
                    hq_raw = (g_q * t.sigmoid(g_q)) * u_q
                    a_down = quantize_act_a64(hq_raw)
                    delta = hq_raw - a_down
                    hq_rms_acc += float((hq_raw * hq_raw).sum().item())
                    if dn != 0.0:
                        g_fp = xc @ wg_fp.T
                        u_fp_s = xc @ wu_fp_s.T
                        h_local = (g_fp * t.sigmoid(g_fp)) * u_fp_s
                        diff_h = h_local - hq_raw
                        hloc_rms_acc += float((h_local * h_local).sum().item())
                        hdiff_rms_acc += float((diff_h * diff_h).sum().item())
                        delta = delta + dn * diff_h
                        del g_fp, u_fp_s, h_local, diff_h
                    yield (a_down, delta)
                    del xc, xq, g_q, u_q, hq_raw, a_down, delta
            finally:
                # Release gate/up copies before Stage 2 Cholesky on down!
                del wg_q, wu_q_s, wg_fp, wu_fp_s
                if device.type == "cuda":
                    t.cuda.empty_cache()

        packed_down, st_down = quantize_matrix_full_k_cd_gptaq(
            w_down_scaled_cpu,
            down_pair_chunks(),
            bits=d_bits,
            zero=use_zero,
            act_mode="a64",
            ridge=ridge,
            shrink=shrink,
            max_shift=max_shift,
            max_rel_residual=max_rel_residual,
            cd_passes=cd_passes,
            chol_device=chol_device,
            custom_books=custom_books,
            device=device,
            force_chol_dtype=force_chol_dtype,
            fit_backend=fit_backend,
            allow_research_overrides=allow_research_overrides,
        )
        del w_down_scaled_cpu, w_up_scaled_cpu, w_hat_gate_cpu, w_hat_up_scaled_cpu
        if device.type == "cuda":
            t.cuda.empty_cache()

        peak_vram_gib = 0.0
        if device.type == "cuda":
            peak_vram_gib = round(t.cuda.max_memory_allocated(device) / float(1 << 30), 4)
    finally:
        if dev_ctx is not None:
            dev_ctx.__exit__(None, None, None)

    n_elems = float(tokens * ffn)
    hq_rms = math.sqrt(hq_rms_acc / max(n_elems, 1.0))
    hloc_rms = math.sqrt(hloc_rms_acc / max(n_elems, 1.0)) if dn != 0.0 else hq_rms
    hdiff_rel = math.sqrt(hdiff_rms_acc / max(hloc_rms_acc, 1e-12)) if dn != 0.0 else 0.0

    budgets = estimate_full_k_memory(hidden=hidden, ffn=ffn, chunk_tokens=chunk_tokens)
    packed_map = {"gate": packed_gate, "up": packed_up, "down": packed_down}
    summary = {
        "device": str(device),
        "profile": profile,
        "zero": use_zero,
        "hidden": hidden,
        "ffn": ffn,
        "tokens": tokens,
        "chunk_tokens": chunk_tokens,
        "swi_power": swi_power,
        "down_local_aq": dn,
        "acceptance_eligible": not bool(allow_research_overrides),
        "allow_research_overrides": bool(allow_research_overrides),
        "fit_backend_requested": fit_backend,
        "fit_backend_effective": st_down["fit_backend_effective"],
        "hq_eval_precision": "fp32_proxy",
        "alpha_min_mean_max": [
            round(float(alpha_cpu.min().item()), 4),
            round(float(alpha_cpu.mean().item()), 4),
            round(float(alpha_cpu.max().item()), 4),
        ],
        "hq_raw_rms": round(hq_rms, 6),
        "h_local_rms": round(hloc_rms, 6),
        "hq_to_hlocal_rms_ratio": round(hq_rms / max(hloc_rms, 1e-12), 6),
        "hq_rel_err": round(hdiff_rel, 6),
        "peak_vram_gib": peak_vram_gib,
        "memory_budget": {k: asdict(v) for k, v in budgets.items()},
        "gate": st_gate,
        "up": st_up,
        "down": st_down,
    }
    return packed_map, summary


def run_synthetic_layer_dry_run(
    *,
    hidden: int = DEFAULT_HIDDEN,
    ffn: int = DEFAULT_FFN,
    profile: str = "frost3.5",
    zero: bool | None = None,
    tokens: int = 256,
    chunk_tokens: int = 128,
    swi_power: float = 0.45,
    down_local_aq: float = 0.25,
    cd_passes: int = 3,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_shift: float = 0.10,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    device_str: str = "auto",
    chol_device: str = "auto",
    seed: int = 2027,
    custom_books: dict[str, np.ndarray] | None = None,
    force_chol_dtype: str | None = None,
    fit_backend: str = "auto",
    allow_research_overrides: bool = False,
) -> dict[str, Any]:
    """Run a full 1-layer synthetic dense FROST calibration dry run (no real model weights)."""
    import torch as t

    _validate_calibration_params(
        ridge=ridge,
        shrink=shrink,
        max_shift=max_shift,
        max_rel_residual=max_rel_residual,
        down_local_aq=down_local_aq,
        swi_power=swi_power,
        cd_passes=cd_passes,
        tokens=tokens,
        chunk_tokens=chunk_tokens,
        allow_research_overrides=allow_research_overrides,
        fit_backend=fit_backend,
    )
    gen = t.Generator(device="cpu").manual_seed(seed)
    w_gate = t.randn((ffn, hidden), generator=gen) * (1.0 / math.sqrt(hidden))
    w_up = t.randn((ffn, hidden), generator=gen) * (1.0 / math.sqrt(hidden))
    w_down = t.randn((hidden, ffn), generator=gen) * (1.0 / math.sqrt(ffn))
    x_cpu = (t.randn((tokens, hidden), generator=gen) * 0.5).bfloat16()

    _, summary = calibrate_layer_ffn(
        w_gate,
        w_up,
        w_down,
        x_cpu,
        profile=profile,
        zero=zero,
        chunk_tokens=chunk_tokens,
        swi_power=swi_power,
        down_local_aq=down_local_aq,
        cd_passes=cd_passes,
        ridge=ridge,
        shrink=shrink,
        max_shift=max_shift,
        max_rel_residual=max_rel_residual,
        device_str=device_str,
        chol_device=chol_device,
        custom_books=custom_books,
        force_chol_dtype=force_chol_dtype,
        fit_backend=fit_backend,
        allow_research_overrides=allow_research_overrides,
    )
    summary["weight_source"] = "synthetic_randn"
    summary["activation_source"] = "synthetic_randn_0.5_bf16"
    summary["activation_tokens"] = int(tokens)
    summary["activation_seed"] = int(seed)
    return summary


def run_bf16_layer_stream(
    *,
    bf16_dir: Path,
    layer_indices: list[int],
    profile: str = "frost3.5",
    zero: bool | None = None,
    tokens: int = 256,
    chunk_tokens: int = 128,
    swi_power: float = 0.45,
    down_local_aq: float = 0.25,
    cd_passes: int = 3,
    ridge: float = 0.02,
    shrink: float = 0.0,
    max_shift: float = 0.10,
    max_rel_residual: float = ACCEPTANCE_MAX_REL_RESIDUAL,
    device_str: str = "auto",
    chol_device: str = "auto",
    template_gguf: Path | None = None,
    output_gguf: Path | None = None,
    activations_dir: Path | None = None,
    synthetic_activations: bool = False,
    custom_books: dict[str, np.ndarray] | None = None,
    seed: int = 2027,
    force_chol_dtype: str | None = None,
    fit_backend: str = "auto",
    allow_research_overrides: bool = False,
) -> dict[str, Any]:
    """Stream selected BF16 layers from a Muse-Glimmer safetensors directory and optionally export GGUF.

    Requires EITHER --activations-dir (real saved FFN inputs) OR explicit synthetic_activations=True;
    never silently substitutes random activations. Forbids GGUF export when allow_research_overrides=True.
    """
    import torch as t

    if (template_gguf is None) != (output_gguf is None):
        raise ValueError("template_gguf and output_gguf must be specified together")
    if allow_research_overrides and (template_gguf is not None or output_gguf is not None):
        raise ValueError(
            "GGUF export is forbidden when allow_research_overrides=True (acceptance_eligible=False)"
        )
    if (activations_dir is not None) == bool(synthetic_activations):
        raise ValueError(
            "Specify exactly one activation source: activations_dir (real FFN inputs) "
            "or synthetic_activations=True (explicit synthetic smoke test)"
        )
    if not layer_indices:
        raise ValueError("layer_indices must not be empty")
    _validate_calibration_params(
        ridge=ridge,
        shrink=shrink,
        max_shift=max_shift,
        max_rel_residual=max_rel_residual,
        down_local_aq=down_local_aq,
        swi_power=swi_power,
        cd_passes=cd_passes,
        tokens=tokens,
        chunk_tokens=chunk_tokens,
        allow_research_overrides=allow_research_overrides,
        fit_backend=fit_backend,
    )

    loader = MuseGlimmerBF16Loader(bf16_dir)
    g_type, u_type, d_type = PROFILE_TYPES[profile]
    use_zero = default_zero_for_profile(profile) if zero is None else bool(zero)
    replacements: dict[str, tuple[int, tuple[int, int], bytes]] = {}
    layer_reports: list[dict[str, Any]] = []

    for idx in layer_indices:
        w_gate, w_up, w_down, audit = loader.load_layer_ffn(idx)
        if activations_dir is not None:
            act_dir = Path(activations_dir)
            act_path = act_dir / f"layer_{idx}.pt"
            if not act_path.is_file():
                alt_path = act_dir / f"calib_L{idx}_x.pt"
                if alt_path.is_file():
                    act_path = alt_path
            if not act_path.is_file():
                raise FileNotFoundError(f"Missing activation tensor for layer {idx}: {act_path}")
            x_cpu = t.load(act_path, map_location="cpu", weights_only=True)
            if not isinstance(x_cpu, t.Tensor) or x_cpu.ndim != 2:
                raise ValueError(f"{act_path}: expected 2D tensor [T, {loader.hidden_size}], got {type(x_cpu).__name__}")
            if int(x_cpu.shape[0]) <= 0 or int(x_cpu.shape[1]) != loader.hidden_size:
                raise ValueError(
                    f"{act_path}: expected shape [T>0, {loader.hidden_size}], got {tuple(x_cpu.shape)}"
                )
            if not bool(t.isfinite(x_cpu.float()).all().item()):
                raise ValueError(f"{act_path}: activation tensor contains non-finite values")
            act_source = f"file:{act_path}"
            act_tokens = int(x_cpu.shape[0])
            act_seed: int | None = None
        else:
            layer_seed = int(seed) + int(idx)
            gen = t.Generator(device="cpu").manual_seed(layer_seed)
            x_cpu = (t.randn((tokens, loader.hidden_size), generator=gen) * 0.5).bfloat16()
            act_source = "synthetic_randn_0.5_bf16"
            act_tokens = int(tokens)
            act_seed = layer_seed

        packed, summary = calibrate_layer_ffn(
            w_gate,
            w_up,
            w_down,
            x_cpu,
            profile=profile,
            zero=use_zero,
            chunk_tokens=chunk_tokens,
            swi_power=swi_power,
            down_local_aq=down_local_aq,
            cd_passes=cd_passes,
            ridge=ridge,
            shrink=shrink,
            max_shift=max_shift,
            max_rel_residual=max_rel_residual,
            device_str=device_str,
            chol_device=chol_device,
            custom_books=custom_books,
            force_chol_dtype=force_chol_dtype,
            fit_backend=fit_backend,
            allow_research_overrides=allow_research_overrides,
        )
        summary["layer"] = idx
        summary["activation_source"] = act_source
        summary["activation_tokens"] = act_tokens
        summary["activation_seed"] = act_seed
        summary["audit"] = audit
        layer_reports.append(summary)

        replacements[f"blk.{idx}.ffn_gate.weight"] = (
            g_type,
            (loader.hidden_size, loader.intermediate_size),
            packed["gate"],
        )
        replacements[f"blk.{idx}.ffn_up.weight"] = (
            u_type,
            (loader.hidden_size, loader.intermediate_size),
            packed["up"],
        )
        replacements[f"blk.{idx}.ffn_down.weight"] = (
            d_type,
            (loader.intermediate_size, loader.hidden_size),
            packed["down"],
        )
        del w_gate, w_up, w_down, x_cpu

    export_info = None
    if template_gguf is not None and output_gguf is not None:
        export_info = export_dense_frost_gguf(
            template_gguf,
            output_gguf,
            replacements,
            profile=profile,
            zero=use_zero,
            custom_books=custom_books,
        )

    return {
        "bf16_dir": str(bf16_dir),
        "profile": profile,
        "zero": use_zero,
        "layers": layer_indices,
        "acceptance_eligible": not bool(allow_research_overrides),
        "allow_research_overrides": bool(allow_research_overrides),
        "fit_backend": fit_backend,
        "activation_mode": "file" if activations_dir is not None else "synthetic_explicit",
        "activation_dir": str(activations_dir) if activations_dir is not None else None,
        "seed": int(seed),
        "layer_reports": layer_reports,
        "export_validation": export_info,
    }


def _parse_layers_arg(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--memory-plan", action="store_true", help="Print Full-K CD-GPTAQ memory plan JSON")
    parser.add_argument("--validate-gguf", type=Path, help="Validate a dense Glimmer FROST GGUF file")
    parser.add_argument("--synthetic-layer", action="store_true", help="Run 1-synthetic-layer dry run")
    parser.add_argument("--layer-stream", action="store_true", help="Stream selected BF16 safetensors layers")
    parser.add_argument("--bf16-dir", type=Path, help="Path to BF16 safetensors directory for --layer-stream")
    parser.add_argument("--layers", default="0,51", help="Comma-separated layer list or range for --layer-stream")
    parser.add_argument("--activations-dir", type=Path, help="Directory containing layer_{i}.pt real FFN calibration inputs")
    parser.add_argument(
        "--synthetic-activations",
        action="store_true",
        help="Explicitly run --layer-stream with synthetic Gaussian activations (smoke test only)",
    )
    parser.add_argument("--template-gguf", type=Path, help="Template GGUF for exporting FROST weights (requires --output-gguf)")
    parser.add_argument("--output-gguf", type=Path, help="Output 32B-aligned FROST GGUF path (requires --template-gguf)")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--ffn", type=int, default=DEFAULT_FFN)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="frost3.5")
    zero_grp = parser.add_mutually_exclusive_group()
    zero_grp.add_argument("--zero", dest="zero", action="store_true", default=None, help="Use ZERO codebook3 table")
    zero_grp.add_argument("--no-zero", dest="zero", action="store_false", help="Use FREE codebook3 table")
    parser.add_argument("--book-json", type=Path, help="Optional JSON overriding codebook3/codebook4")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--chunk-tokens", type=int, default=128)
    parser.add_argument("--swi-power", type=float, default=0.45)
    parser.add_argument("--down-local-aq", type=float, default=0.25)
    parser.add_argument("--cd-passes", type=int, default=3)
    parser.add_argument("--ridge", type=float, default=0.02)
    parser.add_argument("--shrink", type=float, default=0.0)
    parser.add_argument("--max-shift", type=float, default=0.10)
    parser.add_argument("--max-rel-residual", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chol-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--fit-backend", choices=("auto", "cuda", "torch"), default="auto")
    parser.add_argument(
        "--allow-research-overrides",
        action="store_true",
        help="Opt-in research ablation overrides (relaxes max_rel_residual and down_local_aq; disables acceptance GGUF export)",
    )
    parser.add_argument("--vram-budget-gib", type=float, default=24.0)
    args = parser.parse_args(argv)

    if (args.template_gguf is None) != (args.output_gguf is None):
        parser.error("--template-gguf and --output-gguf must be provided together")
    if args.allow_research_overrides and (args.template_gguf is not None or args.output_gguf is not None):
        parser.error("--allow-research-overrides cannot be combined with GGUF export (--template-gguf/--output-gguf)")

    custom_books = load_custom_books_json(args.book_json)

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

    try:
        _validate_calibration_params(
            ridge=args.ridge,
            shrink=args.shrink,
            max_shift=args.max_shift,
            max_rel_residual=args.max_rel_residual,
            down_local_aq=args.down_local_aq,
            swi_power=args.swi_power,
            cd_passes=args.cd_passes,
            tokens=args.tokens,
            chunk_tokens=args.chunk_tokens,
            allow_research_overrides=args.allow_research_overrides,
            fit_backend=args.fit_backend,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.synthetic_layer:
        result = run_synthetic_layer_dry_run(
            hidden=args.hidden,
            ffn=args.ffn,
            profile=args.profile,
            zero=args.zero,
            tokens=args.tokens,
            chunk_tokens=args.chunk_tokens,
            swi_power=args.swi_power,
            down_local_aq=args.down_local_aq,
            cd_passes=args.cd_passes,
            ridge=args.ridge,
            shrink=args.shrink,
            max_shift=args.max_shift,
            max_rel_residual=args.max_rel_residual,
            device_str=args.device,
            chol_device=args.chol_device,
            custom_books=custom_books,
            fit_backend=args.fit_backend,
            allow_research_overrides=args.allow_research_overrides,
        )
        print(json.dumps(result, indent=2))
        assert result["gate"]["decode_max_diff"] == 0
        assert result["up"]["decode_max_diff"] == 0
        assert result["down"]["decode_max_diff"] == 0
        assert result["gate"]["dequant_max_diff"] == 0.0
        assert result["up"]["dequant_max_diff"] == 0.0
        assert result["down"]["dequant_max_diff"] == 0.0
        return 0

    if args.layer_stream:
        if args.bf16_dir is None:
            parser.error("--layer-stream requires --bf16-dir")
        if (args.activations_dir is not None) == bool(args.synthetic_activations):
            parser.error(
                "--layer-stream requires exactly one of --activations-dir or --synthetic-activations"
            )
        result = run_bf16_layer_stream(
            bf16_dir=args.bf16_dir,
            layer_indices=_parse_layers_arg(args.layers),
            profile=args.profile,
            zero=args.zero,
            tokens=args.tokens,
            chunk_tokens=args.chunk_tokens,
            swi_power=args.swi_power,
            down_local_aq=args.down_local_aq,
            cd_passes=args.cd_passes,
            ridge=args.ridge,
            shrink=args.shrink,
            max_shift=args.max_shift,
            max_rel_residual=args.max_rel_residual,
            device_str=args.device,
            chol_device=args.chol_device,
            template_gguf=args.template_gguf,
            output_gguf=args.output_gguf,
            activations_dir=args.activations_dir,
            synthetic_activations=args.synthetic_activations,
            custom_books=custom_books,
            fit_backend=args.fit_backend,
            allow_research_overrides=args.allow_research_overrides,
        )
        print(json.dumps(result, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
