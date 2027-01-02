# Ampere code origins

## DeepSeek header audit

Niko1221/Strata 5a390ff9c9b4091b4dfa290328e0588fcdf18537 had 26 files matching
`git grep -inE 'Peasant Smith|project-maya|project maya' -- engine/src/dsv41`.
Lines below refer to that revision, including subsequent port notes and references in comments.
Most headers cite mw00/project-maya v1.1.17, Peasant Smith and the Project Maya contributors, MIT.
The packaging notice (tools/packaging/dsv41/NOTICE-dsv41.txt line 3) described a cleanroom runtime.
The referenced third_party/project-maya/NOTICE.md and LICENSE were absent. Both are restored here.
This inventories declarations, not an independent chain-of-title review.

- `engine/src/dsv41/ds4_attn_split.cuh` lines 1, 2
- `engine/src/dsv41/ds4_engram_io.hpp` lines 1, 2
- `engine/src/dsv41/ds4_gguf.cu` lines 1, 2
- `engine/src/dsv41/ds4_gguf.cuh` lines 1, 2
- `engine/src/dsv41/ds4_gguf_cpu.cpp` lines 1, 2
- `engine/src/dsv41/ds4_gguf_cpu.hpp` lines 1, 2
- `engine/src/dsv41/ds4_iq.cu` lines 1, 2
- `engine/src/dsv41/ds4_iq.cuh` lines 1, 2
- `engine/src/dsv41/ds4_kernels.cu` lines 1, 2, 510, 1804
- `engine/src/dsv41/ds4_kernels.cuh` lines 1, 2
- `engine/src/dsv41/ds4_main.cpp` lines 1, 2, 238, 1142, 1551, 1649, 1716, 1993
- `engine/src/dsv41/ds4_model.cu` lines 1, 2, 914, 1017, 1341, 1349, 1570, 2711, 3760, 4224, 4469, 4814, 5546, 7522, 8927, 9626, 9664, 9698, 9853, 11792, 11965, 12485, 13318, 14058, 15472, 15767
- `engine/src/dsv41/ds4_model.hpp` lines 1, 2, 192, 221
- `engine/src/dsv41/ds4_mx_kern.inc` lines 1, 2
- `engine/src/dsv41/ds4_numerics.cuh` lines 1, 2, 21
- `engine/src/dsv41/ds4_os.hpp` lines 1, 2, 50
- `engine/src/dsv41/ds4_pool.hpp` lines 1, 2
- `engine/src/dsv41/ds4_q6k.cuh` lines 1, 2
- `engine/src/dsv41/ds4_ring_link.hpp` lines 3
- `engine/src/dsv41/ds4_vision.cu` lines 1, 2
- `engine/src/dsv41/ds4_vision.cuh` lines 1, 2
- `engine/src/dsv41/vendor/exl3.cu` lines 1, 2
- `engine/src/dsv41/vendor/exl3_cpu.cpp` lines 5, 6
- `engine/src/dsv41/vendor/exl3_legacy.cu` lines 1, 2
- `engine/src/dsv41/vendor/moe_win.cu` lines 1, 2, 4
- `engine/src/dsv41/vendor/sampler.cu` lines 1, 2

## Additional MIT sources

The full notices are in third_party/project-maya/LICENSE. No external quantization codebooks are imported.

- H3. alesha-pro/project-maya b95b59edc4e5cd2bd059834d0a317f4b410e4498, src/ds4/ds4_gguf.cu lines 501-682, 1629-1678, alesha-pro, MIT. CUDA Q8 staging, tensor core math, checks and dispatch adapted to Strata launches.
- H1. alesha-pro/maya-inkling-mini 262540e42ddc3523ee8b0e1cb94fa3cd9d879210, src/ik2/ik2_kernels.cu lines 32-33, 189-203, 1017-1022, 3201-3209, 6030-6033, 6704-6710, 7522-7855, 7888-7895, 7982-8143 and launch choices 9274-9282. MIT, alesha-pro (grouped and IQ changes), Project Maya contributors including OscarSheng and cobra91. Uses Strata routing, SITU and existing grids. STRATA_INK_VERIFY_IQ=1 changes the activation arithmetic for both decode and short windows. No new dense repack. The existing compact CUDA trunk now requires STRATA_INK_GGUF_COMPACT=1. Otherwise an IQ expert type alone cannot trigger dense requantization.
- H4. alesha-pro/project-maya edd579899a70879c7a67822713b336b40678582e, src/ds4/ds4_model.cu lines 5108-5110, 5963-5971, 17228-17243, alesha-pro, MIT. Adapted to Strata partial registration and scratch allocation. The 747e1d8999b55696519d6f9643a0eb13d89abd85 tree has no serve/test_prompt_memo.py. The edit and literal test scenarios follow mw00/project-maya e64dbd3fa2a9a0be88ae2b0ab68246f59783b925, serve/test_prompt_memo.py, mw00, MIT. No loan allocator imported.
- H6. alesha-pro/project-maya 7aa0a459ead4bd0f6349c64a40073a885ca6f887, src/ling/ling_sys.hpp (alesha-pro, 0b14d20253cebb69f7269a082b301506b7cb192a), src/ling/ling_model.cu (Project Maya contributors), MIT. Design reference for bounded validation, read calibration and buffered fallback. Strata keeps its own in-memory KDA snapshot and asynchronous Linux reader.
- H2. alesha-pro/maya-inkling-mini 262540e42ddc3523ee8b0e1cb94fa3cd9d879210, src/ik2/ik2_ablate.hpp lines 1-221 (alesha-pro, aafa3f9fd7bab4363059fbfc79174a4e57e4d77a) and src/ik2/ik2_kernels.cu lines 10422-10489 (alesha-pro and Project Maya contributors), MIT. GGUF schema, injection sites and independent projection semantics. The loader, CUDA row masks, warp reductions, graph identity and snapshot integration are implemented for Strata.

- DS4 prompt kernels. mw00/project-maya v1.2.44 (ccad28156d673d34e767ceaacef4e43f4d0fe7c8, root LICENSE plain MIT, Peasant Smith and the Project Maya contributors), src/ds4/ds4_iq.cu, src/ds4/ds4_kernels.cu, src/ds4/ds4_kernels.cuh and src/ds4/ds4_model.cu. Ported: double-buffered expert tensor-core tiles (set_tc2_kernel / DS4_TC_TILES), multi-row router GEMV (DS4_ROUTER_ROWS), RoPE-only finish (DS4_ROPE_FAST), float4 expert combine (DS4_COMBINE_F4), and fused mHC pre-norm + FP16 output (DS4_HC_X16). Local Tundra adaptations: all five switches default off (opt-in), the approximate FP16-scale IQ2_XXS fast path (DS4_TC_FAST_IQ2) is omitted so IQ2_XXS keeps exact FP32-then-FP16 rounding, finish_rope_only_kernel uses fmaf to match finish_kernel FP32 rounding, and DS4_HC_X16 is restricted to CUDA so HIP/Metal fallbacks are untouched.

## Using the optional paths

The CUDA request switches default to the original arithmetic unless a bank is loaded or a kernel is explicitly selected.

- `STRATA_INK_VERIFY_IQ=1` selects uniform IQ gate/up with IQ4_NL or Q2_0 down and one to eight tokens on SM80+. The grouped path uses FP16 high and low activation limbs and FP32 accumulation. Compare rows against its one-token path. The original quantized activation path has a different numerical profile.
- `STRATA_DS4_Q8MV_TC=1` selects eligible CUDA Q8 jobs with three to sixteen columns. The alias `DS4_Q8MV_TC` also works. Unaligned jobs and other backends keep their existing dispatch.
- `DS4_FLOW_COPY_DMA=1` admits a single contiguous, registered partial slot. `DS4_AI_RUN=1` sizes the indexer stride from the live keys inside the existing score element budget.
- `--control-bank FILE` takes GGUF architecture `controlvector` and F32 `directions[dim,K,P]`, with one to 64 directions per point. Set `maya.ablate.scope` to `shared`, `layer`, `visit` or `visit_both` (1, 24, 48 or 96 points in Inkling). In the last layout the attention point precedes the MoE point at each visit. The positive numeric `maya.ablate.scale` defaults to one. Rows are normalized independently. Every dot product reads the original input.
- Inkling uses `maya.ablate.site` of `writes` or `writes_moe` before residual addition, and `stream_both` or `stream_moe` after it. A two-site visit requires both sites. This runner requires one CUDA device and resident experts. The general HC runner supports the MoE sites with a shared direction set or one set per physical layer. Use the legacy control vector flags separately.
- A loaded bank defaults to active. The native protocol accepts `cvec=0` per request. The server maps `experimental_speed_projection` to this switch. Graphs own stable mask pointers. Profiles hash the normalized data, shape, scale, scope and site. Inkling v1 disk conversations remain readable as unsteered entries, while v2 stores a nonzero profile with its payload. The untagged BCO prewarm is disabled while a bank is loaded.
