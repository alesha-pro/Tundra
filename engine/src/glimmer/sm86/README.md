# Muse Glimmer 1.5 on Ampere

The Ampere runner uses the CUDA architectures selected by the parent build. The filename stays the same for SM 8.0, SM 8.6 and dual-architecture builds. It requires Linux, a C++20 host compiler, OpenMP, OpenSSL and the NVIDIA CUDA toolkit. Configure from the repository root:

```sh
cmake -S engine --preset ampere-80 -B build/ampere
cmake --build build/ampere --target strata-glimmer-sm86
```

The `tundra-glimmer-sm86` runner in `build/ampere/glimmer/sm86` and its `tundra-glimmer-tp-probe` belong together. Use an exclusive reservation with the intended CUDA devices visible. The executable keeps the ATEM protocol used by the Python frontend in this directory. It has different command arguments and transport from the standard `tundra-glimmer`.

* With packed INT4 weights, point the runner to the model root containing `packed-int4` and its tokenizer. A single-card task is `MODEL_ROOT 1 serial a8 fp32 128 IDS.json`. The input JSON array contains only prompt IDs. Use `graph` for speculative decoding.
* With GGUF, use `MODEL_ROOT --gguf TARGET.gguf PLAN.txt` and a line such as `1 serial a16 fp32 128 /absolute/path/IDS.json`. Use `graph` and `--draft-gguf DRAFT.gguf` for DFlash-2. A compatible control vector can be supplied via `--cvec FILE.gguf`.
* For the HTTP endpoint use `glimmer_serve.py serve --model-dir MODEL_ROOT --runner PATH --capacity 8192 --vision-device gpu` with the same optional GGUF flags. Use `--vision-device cpu` for host vision. The frontend needs a Python environment with the tokenizer and template dependencies, PyTorch, matching torchvision (0.27 or newer) and Pillow for images. Packed vision also needs safetensors. The tests in `tests/` cover the frontend, live API, vision and teacher-forced comparisons.
* The experimental global attention path requires an external FlashInfer data directory with the matching headers, set via `GLIMMER_FLASHINFER_ROOT` at configure time. It is disabled in the default build. Set `GLIMMER_LONG_EXACT=1` to force the ordinary path in an enabled build.

## Concurrent serving

For tiled GGUF weights, start with `--parallel 2 --kv-type q8 --fast-prefill --no-draft`. The runner accepts up to 64 requested slots and schedules at most 16 active slots together. Concurrent mode supports one, two or three cards with Q8 or Q4 cache. Use `--tp 2` or `--tp 3` to divide work across visible devices. The memory budget includes shared and per-slot allocations. Check the capacity reported at startup before sending long requests.

Keep a single GPU for active `--lora` adapters. The HTTP service listens on loopback. Check `/health` and `/v1/models` before submitting a conversation. Browser clients can open `/`.

## Two-rank mapped-host component checks

On two cards without peer access, the direct-peer `tp2` test does not
exercise the mapped-host transport. The general `tp` mode also requests
four devices. Enable the existing tests in a separate SM80 build:

```sh
cmake -S engine --preset ampere-80 -B build/glimmer-host2 -DSTRATA_BUILD_TESTS=ON
cmake --build build/glimmer-host2 --target glimmer86_block_de
build/glimmer-host2/glimmer/sm86/glimmer86_block_de /tmp/unused /tmp/unused host2
```

This mode calls the existing `Bench(2, false).run()` checks. It does not
read model weights or require four GPUs. The original `tp2` mode keeps
its peer-access requirement. A passing component test does not establish
full-model correctness, throughput or supported context length.

## Vision weight loading

The default source is the packed vision shard.
Use `--mmproj /path/to/mmproj.gguf` to select a
Muse-Glimmer 1.5 GGUF v3 projector.

Both sources load all decoded weights on the first image and keep them on
the selected device for later images.

When using both `--gguf` and `--mmproj`, you can omit the packed vision
shard. Packed INT4 text targets still verify all
shards at startup, including the vision shard.
Keep the tokenizer, chat template, `config.json` and `processor_config.json`
in `MODEL_ROOT/packed-int4/`.

```sh
python glimmer_serve.py serve --model-dir MODEL_ROOT --runner /path/to/tundra-glimmer-sm86 \
  --gguf TARGET.gguf --no-draft --kv-type q4 --capacity 8192 \
  --mmproj /path/to/mmproj.gguf --vision-device cpu
```

The projector must match the Muse tower and adapter shapes. For still images,
the loader accepts both the two-slice Muse 1.5 patch embedding and a single
folded patch kernel explicitly tagged `muse-glimmer`. An untagged projector
still requires both slices. Supported tensor types are F32, F16, BF16, Q8_0 and Q4_1.
Check tensor types when choosing a quantized file. The tested Q4_K_M file
mixes Q4_1, Q8_0, BF16 and F32. These are storage formats. Encoding uses
FP32 on CPU and BF16 on CUDA. Allow memory for the decoded weights even
when using a small quantized file. The frontend keeps the last request's image features.

With `--vision-device auto`, CUDA selection requires 2304 MiB of free memory
plus 3,840,000,000 bytes for resident weights. Both sources retry
on CPU after a CUDA allocation failure in auto mode.
Explicit `gpu` reports the failure. The text runner must fit its KV cache and
workspace before image encoding begins. Up to 4096 merged tokens per image
count toward the context limit.
