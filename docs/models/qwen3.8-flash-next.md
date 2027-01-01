<p align="center"><img src="../media/models/qwen.svg" width="72" alt="Qwen"></p>
<h1 align="center">Qwen3.8-Flash-Next on Tundra</h1>
<p align="center"><b>A large Qwen model that starts on one RTX 3090 and scales to four,<br>with a 256K-token window and up to 165 tok/s on code.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-24_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 24 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DFlash--2_(optional)-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DFlash-2, optional">
  <img src="https://img.shields.io/badge/Batching-Up_to_8_slots-047857?style=flat-square&labelColor=0F172A" alt="Batching up to 8 slots">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Serving in 0.3.1

Keep the `flash_next` build for this model. FROST files target the smaller Qwen4 geometry. The native Flash-Next path now accepts GGUF LoRA on dense projections and routed experts. Start on one GPU with `bin/tundra serve --config flash.json --lora adapters/domain.gguf:0.75`. Leave adapters off when testing the optional integer prompt kernel. [Serving and adapter options](../SERVING.md).

## Why run it on Tundra

- **Its own Ampere build.** Flash-Next has a different shape from Qwen4, so Tundra ships a separate `flash_next` package with kernels compiled for that shape on `sm_86`.
- **One card works, two cards are the sweet spot.** One RTX 3090 gives 98 tok/s on prose and 122 tok/s on code. Two cards reach 96% of the four-card code speed.
- **A 256K window with an 8-bit KV cache.** The default profile asks for 262,144 tokens. Experts that do not fit in VRAM wait in system RAM and are fetched when needed.
- **The same answer at any draft width.** The normalization step runs in a fixed row-by-row order, so checking one token or eight at once gives bit-identical numbers. [How it works](../RESEARCH.md#batch-invariant-rmsnorm).
- **Extras you will not find elsewhere.** A looped adapter that reuses layers for more depth (`--looped-adapter`), a pruned Coder variant, and control vectors on layers 1 to 47.

## Quick start

Flash-Next uses the Linux **flash_next** archive. Download it from the [model list in the README](../../README.md#models) and extract it into its own folder. On Windows, [build flash_next](../../downstream/docs/BUILDING.md#qwen4-and-flash-next) from source.

```sh
hf download alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF --include "IQ3_S/*.gguf" --include "mmproj-Qwen3.8-Flash-Next-BF16.gguf" --include "Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf" --local-dir models/flash
python configs/prepare.py flash
bin/tundra serve --config flash.json
```

**More cards.** List them in the profile, for example `"gpu": [0, 1]`. The engine splits the layers across the cards by itself.

**Pruned Coder.** A smaller IQ1_M build for coding:

```sh
hf download alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Coder-Strata-GGUF --include "IQ1_M/*.gguf" --include "mmproj-Qwen3.8-Flash-Next-BF16.gguf" --local-dir models/coder
python configs/prepare.py coder
bin/tundra serve --config coder.json
```

Put the second weight file on fast storage: the engine reads it directly from disk. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

RTX 3090 cards at 300 W each, Linux, CUDA 12.8. Prefill is prompt reading, decode is generation.

| GPUs | Weights and drafter | Prompt | Prefill tok/s (prose / code) | Decode tok/s (prose / code) |
| ---: | --- | ---: | ---: | ---: |
| 1 | Unsloth UD-IQ4_XS + DFlash-2 | 16K | 2,478 / 2,695 | 97.7 / 122.3 |
| 2 | Unsloth UD-IQ4_XS + DFlash-2 | 16K | 2,859 / 2,945 | 125.8 / 158.8 |
| 3 | Unsloth UD-IQ4_XS + DFlash-2 | 16K | 3,656 / 3,764 | 127.8 / 164.8 |
| 4 | Unsloth UD-IQ4_XS + DFlash-2 | 16K | 3,729 / 3,841 | 127.7 / 165.2 |
| 4 | Unsloth UD-IQ4_XS + DFlash-2 | 38,800 | 6,052 | 139.3 |

How to read it:

- Rows 1 to 4 are medians of three fresh 16K prompts per task with 512 greedy output tokens, thinking off and no cache reuse. They used the v0.1.0 `flash_next` runner, a 262,144-token window, an 8-bit KV cache, experts cached in VRAM with the rest in RAM, and a steering vector on layers 1 to 47.
- Row 5 is Tundra v0.2.0 with 256 output tokens and an 8-bit KV cache.
- Peak VRAM was not recorded for these runs.
- These runs used the Unsloth UD-IQ4_XS weights with a DFlash-2 drafter. The quick start above uses the GSQ-RCO IQ3_S weights and starts without a drafter, so expect lower decode speed from it.

## Recommended weights and key flags

| Your rig | Weights | Notes |
| --- | --- | --- |
| 1 × 24 GB | GSQ-RCO IQ3_S | The README profile. Part of the experts stays in RAM |
| 2 to 4 × 24 GB | GSQ-RCO IQ3_S or Unsloth UD-IQ4_XS | More experts on the cards, faster prefill |
| Coding on one card | Pruned Coder IQ1_M | Smaller, tuned for code |

| Flag | What it does |
| --- | --- |
| `--kv-type q8` or `q4` | How the chat memory is stored. The profile starts with 8-bit |
| `--max-context N` | Smaller window, less memory |
| `--offload ram` or `nvme` | Where the weights beyond VRAM live |
| `--specdec dflash2` or `off` | Use a DFlash-2 drafter when the profile names one |
| `--adaptive-draft` | Experimental. Let DFlash-2 vary the number of guesses on one GPU |
| `--corpus-draft` | Experimental. Reuse guesses from recent replies in a single-user process |
| `--parallel N` | Serve N chats at once, see below |
| `--gpu 0,1,2 --split mixed` | A pair and a single card serve separate chats. The pair shares output projections only. Each engine loads its own model copy. |
| `--kv-archive-gb N` | Set a parked-chat budget per engine, with KV pages in locked RAM. |
| `--vision-mode on-demand` | Keep the projector in locked RAM between pictures. |
| `--cvec FILE:SCALE --cvec-layers 1:47` | Steer answers with a control vector |
| `--looped-adapter FILE.safetensors` | Load the [Looped checkpoint](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) |
| `python configs/prepare.py flash --kv-type q4` | Write the KV format into the profile |

Both options are off by default. Pass them to `configs/prepare.py` with a matching DFlash-2 pack. See [how drafting works and when to leave it off](../RESEARCH.md#adaptive-drafting).

Mixed replicas, the RAM archive and the on-demand picture reader use the shared CUDA runner. We have not measured these options with Flash-Next weights.

Flash-Next keeps its usual prompt kernels by default. On one RTX 30 card without an active LoRA adapter, `TUNDRA_W4A8_PREFILL=1` lets you try [integer expert tiles](../RESEARCH.md#ampere-kernel-and-quantization-stack). It does not change how experts move from RAM.

## Capabilities

| Feature | Status |
| --- | --- |
| Context | 262,144 tokens by default |
| Vision | Yes, with the `mmproj` file |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | DFlash-2 is supported. The README profile starts without a drafter |
| Control vectors | Yes, including gated reasoning vectors |
| Continuous batching | Up to 8 slots on one card |

## Continuous batching

Flash-Next runs on the same engine program as Qwen4, so it has the same batch slots. Turn them on with `bin/tundra serve --config flash.json --parallel 2`, or put `"parallel": 2` into the profile. The server passes it to the engine as `--batch N`.

- Two to eight chats on one card. Each slot holds its own conversation, so each one costs VRAM.
- Slots are not available together with `--looped-adapter`.
- Status: the code path is in every release. We have not published multi-chat speeds for this model on Ampere yet.

## Good to know

- The low-bit Unsloth Dynamic v3.5 formats (`UD-IQ1_S` to `UD-IQ2_XS`) are verified end to end on Qwen4. For Flash-Next only the kernel tests have run on this build, so we do not list those weights here yet.
- The fixed-order normalization costs about 3% in that one step on this build. It was measured on the step alone, not on whole-model speed.
