# K4V2 (D128) Asymmetric KV Cache

Status: Design specification and standalone MIT-cleanroom Python reference codec (`tools/k4v2_ref.py`).
All runtime integration in Tundra is intended as **strictly opt-in**; existing GGUF, KV-cache, prefix-cache, and server defaults remain unchanged.

On-disk AV1 prefix-cache snapshots (`KVSN v2`) have been split out into a separate design proposal issue so this PR stays focused on the checkable D128 `K4V2` reference codec.

## 1. Relationship to KVarN (#62 / PR stack #63-#68)

Open tracking issue [#62](https://github.com/alesha-pro/Tundra/issues/62) and PR stack #63-#68 (atop `main` `3747d9690`) add **KVarN** with a rolling precision tail (`--kv-tail N`). The default KVarN pair set (`STRATA_KVARN_PAIR_SET_ID == 0`) includes `(k=4, v=2)` via `k == v + 2`, so it is important to clarify how `K4V2` differs:

| Dimension | KVarN (#62 / #63-#68) | K4V2 (this spec) |
| :--- | :--- | :--- |
| Granularity | 128x128 token-channel tiles | Per-token, per-head streaming |
| Transform | 128-pt WHT + Sinkhorn balancing | Normalized 128-pt FWHT on Q & K only |
| Bit widths | Configurable 2-8 bit K and V | Fixed K=4-bit signed, V=2-bit affine |
| Tail handling | Rolling exact precision tail (`--kv-tail N`) | Immediate commit on write (no open group) |
| Storage footprint (8 global layers, 8 KV heads, D=128) | Tile-dependent (variable metadata + tail) | Fixed `6,528 B/tok` (`6.375 KiB/tok`) |

`K4V2` avoids Sinkhorn iteration and 128-token block buffering, making it simple for streaming single-token writes and tiny fixed-budget global KV rings.

## 2. K4V2 Asymmetric KV Cache Specification

Each attention head has dimension `D = 128` (`N_KV_HEADS = 8` per layer in the reference geometry).

### 2.1 Keys (K): Normalized FWHT-128 + Symmetric INT4

Before quantization, apply the normalized 128-point Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`) to both keys `k` and queries `q`. Because `H_128 / sqrt(128)` is symmetric and orthogonal, `dot(H q, H k) = dot(q, k)`.

Per `(token, kv_head)` key vector `x` of length 128:

1. `u = fwht128(x)` (scaled by `rsqrt(128.0)`).
2. `amax = max_i |u[i]|`.
3. `sc = amax / 7.0` if `amax > 0` else `1.0`; store `k_scale = fp16(sc)` (`2 B/head`).
4. `inv_sc = 7.0 / amax` if `amax > 0` else `0.0`.
5. `q_i = clamp(rint(u[i] * inv_sc), -7, 7) + 8` (biased unsigned nibble in `[1..15]`).
6. Pack two nibbles per byte (`lo = q_{2j} & 0xF`, `hi = (q_{2j+1} & 0xF) << 4`) into `64 B/head` (`[cap, n_kv_heads, 64]`).

Dequantization: `u_hat[i] = (nibble[i] - 8) * float(k_scale)`.
Attention scores can be computed directly in the rotated domain as `dot(fwht128(q), u_hat)` without inverting `H_128` on cached keys.

### 2.2 Values (V): Unrotated Affine 2-bit

Values remain in original coordinate space (no FWHT). Per `(token, kv_head)` value vector `v` of length 128:

1. `vmin = min_i v[i]`, `vmax = max_i v[i]`, `span = vmax - vmin`.
2. `step = span / 3.0` if `span > 0` else `1.0`; `inv_step = 3.0 / span` if `span > 0` else `0.0`.
3. Store `v_scale = (fp16(step), fp16(vmin))` (`4 B/head`, packed as `half2(step, vmin)`).
4. `q2_i = clamp(rint((v[i] - vmin) * inv_step), 0, 3)`.
5. Pack four 2-bit codes per byte (`b = q2_0 | (q2_1 << 2) | (q2_2 << 4) | (q2_3 << 6)`) into `32 B/head` (`[cap, n_kv_heads, 32]`).

Dequantization: `v_hat[i] = fma(float(q2_i), float(step), float(vmin))`.

### 2.3 Exact Byte/Token Accounting

For `N_KV_HEADS = 8`, `D = 128`, `n_global_layers = 8`:

- Per head: `K = 64 B + 2 B = 66 B`, `V = 32 B + 4 B = 36 B`, total `102 B/head` (vs `512 B/head` FP16).
- Per global layer per token: `8 * 102 B = 816 B/layer/tok`.
- Across 8 global layers: `8 * 816 B = 6,528 B/tok = 6.375 KiB/tok` (vs `32,768 B/tok` FP16: `32768 / 6528 = 5.02`, i.e., **`5.0x`** smaller than FP16).
- Global KV at 64K / 128K context: `408.0 MiB @ 65,536`, `816.0 MiB @ 131,072` (excluding sliding-window rings).

## 3. Upstream Reference Check (Not Ampere `sm_86`)

In `neolite/inkling-metal` (`./inkling_parity` on Apple M1 Pro 16 GB; **not** Ampere `sm_86`):
- `K4V2` attention kernel parity against an `f64` oracle: `dec_oracle_err = 2.33e-7` (`0.056 + 0.014 ms`).

## 4. Required Measurements Before Engine Integration

1. **Attention and generation quality isolating `V2`:** Golden-36 KLD, top-1 agreement, and total-variation drift comparing `K4V2` vs `FP16` and `Q8`/`INT8` KV (plus `K4V16`/`K4V8` ablation to isolate the 2-bit value error).
2. **Ampere `sm_86` kernel validation:** Isolated CUDA kernels behind an opt-in flag, `SpillGate`, `ModularSpillGate`, and A-B-B-A decode/prefill comparisons against KVarN (`#63-#68`) on RTX 3090.

## 5. Attribution

Design and constants derive from `neolite/inkling-metal` at revision `24bdcb8584bcf8129a4c8e2659fbc46f05c3699a` (author: `neolite`):
- `src/kernels/metal/inkling_ops.metal` (`fwht128_simd`, `ink_unpack_q4`, `ink_unpack_v2`, `attn_prepare_k4v2_f32`, `attn_decode_k4v2_f32`)
- `src/engine.zig` (`enableKvK4v2`, global KV buffer sizing)

The specification text and pure-stdlib Python reference codec (`tools/k4v2_ref.py` and `tools/test_k4v2_ref.py`) are cleanroom implementations licensed under Tundra's MIT License (`SPDX-License-Identifier: MIT`).
