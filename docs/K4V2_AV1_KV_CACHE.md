# K4V2 Asymmetric KV Cache & AV1 KVSN v2 Prefix-Cache Snapshots

Status: Design specification and standalone MIT-cleanroom Python reference codec (`tools/k4v2_kvsn_ref.py`).
All runtime integration in Tundra is intended as **strictly opt-in**; existing GGUF, KV-cache, prefix-cache, and server defaults remain unchanged.

## 1. Relationship to KVarN (#62 / PR stack #63-#68)

Open tracking issue [#62](https://github.com/alesha-pro/Tundra/issues/62) and PR stack #63-#68 (atop `main` `3747d9690`) add **KVarN** with a rolling precision tail (`--kv-tail N`). The default KVarN pair set (`STRATA_KVARN_PAIR_SET_ID == 0`) includes `(k=4, v=2)` via `k == v + 2`, so it is important to clarify how this proposal differs and why the two are complementary:

| Dimension | KVarN (#62 / #63-#68) | K4V2 (this spec) | KVSN v2 / AV1 (this spec) |
| :--- | :--- | :--- | :--- |
| Primary scope | In-VRAM active KV cache | In-VRAM active KV cache | On-disk prefix-cache snapshots |
| Granularity | 128x128 token-channel tiles | Per-token, per-head streaming | 256-row (snapshot) / 64-row (block) tiles |
| Transform | 128-pt WHT + Sinkhorn balancing | Normalized 128-pt FWHT on Q & K only | Greedy channel correlation permutation |
| Bit widths | Configurable 2-8 bit K and V | Fixed K=4-bit signed, V=2-bit affine | 8-bit luma AV1 (`mono_chrome=1`) + FP16 sinks |
| Tail handling | Rolling exact precision tail (`--kv-tail N`) | Immediate commit on write (no open group) | 4 verbatim FP16 sink tokens preserved |
| Storage footprint (8 global layers, 8 KV heads, D=128) | Tile-dependent (variable metadata + tail) | Fixed `6,528 B/tok` (`6.375 KiB/tok`) | ~10.5x smaller than FP16 at 1.8K+ tok |

`K4V2` avoids Sinkhorn iteration and 128-token block buffering, making it simple for streaming single-token writes and tiny fixed-budget global KV rings. `KVSN v2` is orthogonal to both KVarN and K4V2 because it compresses persisted prefix-cache snapshots on disk.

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
- Across 8 global layers: `8 * 816 B = 6,528 B/tok = 6.375 KiB/tok` (vs `32,768 B/tok` FP16, `5.02x` exact / `5.1x` rounded).
- At 64K / 128K context (including sliding-window ring overhead): `~0.41 GiB @ 64K`, `~0.83 GiB @ 128K` (`816.0 MiB` global KV at 131,072 tokens).

## 3. KVSN v2 (AV1 `mono_chrome=1`) Prefix-Cache Snapshots

### 3.1 Container Header (`64` bytes, little-endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| 0 | 4 | `magic` | ASCII `KVSN` (or `KVBL` for 64-token radix blocks) |
| 4 | 4 | `version` | `1` (raw KV payload) or `2` (AV1 `mono_chrome=1` payload) |
| 8 | 4 | `flags` | Bit 0: `kv_q8`, Bit 1: `has_dspark`, Bit 2: `kv_q4`, Bit 3: `FLAG_AV1` (`8`) |
| 12 | 4 | `pos` | Cached token count (`pos > 0`) |
| 16 | 4 | `n_tokens` | Must equal `pos` |
| 20 | 4 | `swa_window` | Sliding-window token count saved |
| 24 | 4 | `ds_swa_window` | Draft sliding-window count (`0` if absent) |
| 28 | 8 | `fingerprint` | FNV-1a model/format/adapter identity hash |
| 36 | 8 | `tokens_hash` | FNV-1a hash of the `pos` little-endian `u32` token IDs |
| 44 | 8 | `payload_bytes` | Byte size of payload after header + token ID array |
| 52 | 12 | reserved | Zero-padded |

Immediately following the 64-byte header are `pos * 4` bytes of `u32` token IDs. For `version = 2` with `FLAG_AV1`, the payload starts with `Av1Meta` (`u32 total_frames, u32 qindex, u32 swa_chunks, u32 glb_chunks, u64 av1_bytes`), an array of `TensorSidecar` structs, the packed AV1 stream, and trailing conv-ring / drafter state.

### 3.2 Sink Tokens, Channel Permutation, and 8-bit Tile Packing

For each FP16 KV tensor of shape `[t_total, n_ch]` (`n_ch = 1024`, or `512` for Q4 mode):

1. **Verbatim sink tokens:** Preserve the first `n_sink = min(t_total, 4)` rows as raw IEEE 754 `u16` bits in the sidecar. Restoration copies those bits verbatim (100% bit-exact).
2. **Tiling:** Partition remaining `t_ns = t_total - n_sink` rows into chunks of `TILE_H = 256` (`BLOCK_TILE_H = 64` for `KVBL` blocks). Edge-replicate the final non-sink row to fill the last tile.
3. **Greedy channel correlation permutation (`greedyCorrPermN`):**
   - If `t_ns <= 1`, emit the identity permutation `[0..n_ch-1]`.
   - Subsample up to `SUB_ROWS = 64` evenly-spaced row indices `floor(si * (t_ns - 1) / (m - 1))`.
   - Mean-center and L2-normalize each channel column (zero vector if `norm_sq <= 1e-12`).
   - Compute pairwise Pearson correlation matrix (diagonal `-2.0`).
   - Starting from channel `0`, greedily pick the unused channel with maximum correlation to the current channel. This places strongly correlated channels adjacent along the horizontal image axis to improve AV1 intra prediction.
4. **Per-channel FP16 min/max scaling:** For each permuted column `c` (`orig_c = perm[c]`), compute `min_v`, `max_v`, round to FP16 `lo_h`, `hi_h`, and quantize: `q = clamp(round((v - lo_f) * 255.0 / max(hi_f - lo_f, 1e-6)), 0, 255)`. Unpack via `lo_f + q * (hi_f - lo_f) / 255.0` back into `orig_c`.

### 3.3 AV1 Frame Contract

Monochrome 8-bit tiles (`w = n_ch`, `h = tile_h`) are encoded with `mono_chrome=1`, `bitdepth=8`, `qindex=170`, `keyint=8`, `color_range=1`, `tile_cols_log2=1`, `loop_filter=1`, `cdef=0`, `restoration=0`, and fast intra settings (`turbo=1`, `fast=1`, `rd_recost=1`, `no_leaf=1`, `flat_qp=1`, `no_tf=1`). Encoded packets are framed as repeated `[u32_le pkt_size][pkt_bytes]` records and decoded with `dav1d`.

## 4. Measured Reference Benchmarks (Apple Silicon, Upstream)

Reported in `neolite/inkling-metal` (`README.md`, Apple M1 Pro 16 GB; **not** Ampere `sm_86` measurements):

- `K4V2` global KV footprint: `6.375 KiB/tok` -> `+0.41 GiB @ 64K / +0.83 GiB @ 128K` (`5.1x` rounded vs FP16).
- `KVSN v2` snapshot size at 191 tokens: `42 MiB` (`KVSN v1`) -> `12 MiB` (`KVSN v2`), scaling to `~10.5x` on `1.8K+` token FP16 KV caches.
- Prefix restore latency (191 tokens, M1 Pro): `19.03 s` cold prefill -> `300.9 ms` warm restore (bit-identical `--det 2` greedy decode).

## 5. Proposed Opt-In Integration Plan for Tundra

1. Keep this specification and standalone stdlib codec (`tools/k4v2_kvsn_ref.py`) isolated as the format reference and test vectors.
2. **Optional follow-up PR (disk snapshots):** Add an opt-in `kv_archive` codec backend behind an explicit flag to encode/decode `KVSN v2` tiles without changing existing snapshot formats or defaults.
3. **Optional follow-up PR (K4V2 CUDA kernels):** Implement isolated `sm_86` FWHT-128 INT4-K + affine-2b-V kernels only after benchmarking against KVarN (`#63-#68`) on RTX 3090 (`SpillGate`, `ModularSpillGate`, Golden-36 KLD, and A-B-B-A decode/prefill).

## 6. Attribution

Design and constants derive from `neolite/inkling-metal` at revision `24bdcb8584bcf8129a4c8e2659fbc46f05c3699a` (author: `neolite`):
- `src/kernels/metal/inkling_ops.metal` (`fwht128_simd`, `ink_unpack_q4`, `ink_unpack_v2`, `attn_prepare_k4v2_f32`, `attn_decode_k4v2_f32`)
- `src/engine.zig` (`enableKvK4v2`, global KV buffer sizing)
- `src/kv_av1.zig`, `src/kv_av1_c.c`, `src/prefix_cache.zig` (`SnapshotHeader`, `greedyCorrPermN`, `packTensorF16`, `unpackTensorF16`, AV1 `mono_chrome=1` framing)

The specification text and pure-stdlib Python reference codec (`tools/k4v2_kvsn_ref.py` and `tools/test_k4v2_kvsn_ref.py`) are cleanroom implementations licensed under Tundra's MIT License (`SPDX-License-Identifier: MIT`).
