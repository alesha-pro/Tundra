# Muse Glimmer 1.5 on Ampere

The Ampere runner uses the CUDA architectures selected by the parent build. The filename stays the same for SM 8.0, SM 8.6 and dual-architecture builds. It requires Linux, a C++20 host compiler, OpenMP, OpenSSL and the NVIDIA CUDA toolkit. Configure from the repository root:

```sh
cmake -S engine --preset ampere-80 -B build/ampere
cmake --build build/ampere --target strata-glimmer-sm86
```

The `tundra-glimmer-sm86` runner in `build/ampere/glimmer/sm86` and its `tundra-glimmer-tp-probe` belong together. Use an exclusive reservation with the intended CUDA devices visible. The executable keeps the ATEM protocol used by the Python frontend in this directory. It has different command arguments and transport from the standard `tundra-glimmer`.

* With packed INT4 weights, point the runner to the model root containing `packed-int4` and its tokenizer. A single-card task is `MODEL_ROOT 1 serial a8 fp32 128 IDS.json`. The input JSON array contains only prompt IDs. Use `graph` for speculative decoding.
* With GGUF, use `MODEL_ROOT --gguf TARGET.gguf PLAN.txt` and a line such as `1 serial a16 fp32 128 /absolute/path/IDS.json`. Use `graph` and `--draft-gguf DRAFT.gguf` for DFlash-2. A compatible control vector can be supplied via `--cvec FILE.gguf`.
* For the HTTP endpoint use `glimmer_serve.py serve --model-dir MODEL_ROOT --runner PATH --capacity 8192 --vision-device gpu` with the same optional GGUF flags. Use `--vision-device cpu` for host vision. The frontend needs a Python environment with the tokenizer and template dependencies, PyTorch, Pillow and safetensors for images. The tests in `tests/` cover the frontend, live API, vision and teacher-forced comparisons.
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
