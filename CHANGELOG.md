# Changelog

## [0.3.1] - 2027-01-01

- Qwen4 FROST now reuses weights across 32 prompt rows and groups codebook lookups when checking draft tokens. On one 300 W RTX 3090, FROST3 read 8,192 tokens at 6,113.43 tokens/s without drafting. FROST3.5 generated at 239.84 tokens/s with DFlash-2 on a separate writing task.
- Fixed slow generation and greedy output differences when only some experts fit in VRAM. DFlash-2 matched plain generation across six [capped cache tests](docs/FROST.md) on the RTX 3090. Physical 12 GB and 16 GB cards were not tested.
- The server can find its bundled expert ranking when launched from another directory. It honors the profile switch and explicit CPU and PCIe settings. Shared profile links stay intact.
- Added [GPU memory guidance and optional Linux driver changes](docs/HARDWARE.md) for RTX 3090 users.

## ❄️ Tundra 0.3.0

A 35-billion-parameter model, a quarter-million tokens of context and an image reader on one RTX 3090. This release brings a new family of Qwen4 weights, faster prompt processing, more ways to share GPUs and a simpler path from a fresh install to a running server.

### 🚀 Start with FROST

```sh
python configs/prepare.py qwen4 --quick-start
```

- Choose **FROST3.5** for balance, **FROST3** for memory headroom or **FROST4** for fidelity. A single download of the n-gram table serves all three. [Choose a profile](docs/FROST.md).
- Keep all 10,240 experts on one RTX 3090 during generation at 262,144 tokens with FROST3 or FROST3.5 and an INT8 cache. The CPU image encoder added zero measured GPU memory in 14 tests.
- With FROST4 and a split GPU and RAM cache, one RTX 3090 generated at 195.6 tokens/s after a 261,888-token prompt.
- Generate at up to 238 tokens/s on the short writing test with DFlash-2. FROST4 reduced confident next-token disagreements from 125 to 94 across 48 prompts and from 22 to 17 on a separate 32-prompt set.
- Read native GGUF blocks directly. Shared codebooks and integer Tensor Core instructions let the prompt kernel reuse decoded weights across 16 rows. The source tree includes conversion and calibration tools.

### ⚡ More work per card

- **Qwen4 and Qwen3.8-Flash-Next** gain optional integer expert prefill, parallel n-gram lookup, batched attention and fewer expert reloads. Adaptive DFlash-2 verification, a choice between drafters and a recent-answer lookup can accelerate repetitive work.
- **Muse-Glimmer 1.5 30B** adds fast prompt processing, concurrent chat slots with a shared memory budget, and two- and three-card modes in the Linux Ampere runner.
- **Inkling-2-Mini** adds a fast prompt path and a two-card mode with sharded attention and split experts. Concurrent requests keep separate speculative state.
- **Mistral 5 Nano 95B** adds faster expert kernels, a three-card layout and a faster sampled output projection. The original weights support `--weights fast` in the native runner.
- **DeepSeek V4.1** gains CPU dispatch for multiple instruction sets, lazy context allocation, native low-bit DSpark and spill-free IQ2_XXS kernels.
- **Hy4.1-Flash** keeps direct Maya-S loading and gains runtime adapters. The FROST loader leaves the independent Maya-S and Engram files on their native path.

### 🖥️ One workstation, several workloads

- Independent Linux services now use different CPU cores when possible and honor restricted CPU sets. In the two-process test, one worker went from 145 to 263 generated tokens/s and from 1,524 to 2,930 prompt tokens/s.
- Route requests across mixed replica groups, reuse conversations from a pinned RAM archive and bring an image projector onto the GPU only when needed.
- Load GGUF LoRA adapters with `--lora`. Qwen4 and Flash-Next accept routed-expert adapters. Hy4.1-Flash, Glimmer, Nano and DeepSeek have compatible dense paths. Supported workers can change adapter strengths per request with `lora_scales`. [Serving guide](docs/SERVING.md).

### 💬 Clients and setup

- A hardware probe, model catalog and setup wizard recommend configurations that fit. Choose a bind address, port and GPU list at preparation time or override them at launch (#72).
- Glimmer serves the browser landing page, API discovery and favicon requests consistently (#71). The runtime pins the tokenizer version used by the supported Python builds (#57).
- Anthropic clients get streaming heartbeats, compatible tool IDs and error forwarding. Optional task instructions and reasoning levels keep changing clock data out of the reusable prefix.
- The terminal server header no longer carries a trailing space (#27).

### 📦 Install, update and verify

- Check stable and nightly releases, validate downloads and roll back an extracted installation. Linux Docker builds and Compose profiles include the OpenMP runtime required by Inkling, Glimmer and Nano. The scheduled workflow builds both Linux variants and runs an archive smoke test. [Update guide](docs/UPDATING.md).
- Compare HTTP endpoints with a repeatable benchmark harness. Inspect token probabilities, worst-case differences, confident prediction changes and likelihood drift with the quality tools.
- Validation now covers IQ1_S dequantization and matrix-vector multiplication (#18), an isolated two-rank host-memory test (#4) and rejection of unusable research-hook files (#21). The release includes the required third-party attribution notices.
