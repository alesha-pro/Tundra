<p align="center"><img src="../media/models/qwen.svg" width="72" alt="Qwen"></p>
<h1 align="center">Qwen4-35B-A3B on Tundra</h1>
<p align="center"><b>One RTX 3090, 262,144 tokens of context and CPU vision with FROST3.5.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-12_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 12 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DFlash--2-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DFlash-2">
  <img src="https://img.shields.io/badge/Batching-Up_to_8_slots-047857?style=flat-square&labelColor=0F172A" alt="Batching up to 8 slots">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Recommended on an RTX 3090

Start with [FROST3.5](../FROST.md). It leaves room for 262,144 tokens with DFlash-2 and the CPU image encoder. After [installation](../../README.md#install), run

```sh
python configs/prepare.py qwen4 --quick-start
```

Open **http://127.0.0.1:8080/**. The command fetches one main shard and the shared files from [the FROST collection](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-FROST-Uncensored-GGUF). It writes `qwen4.json` and starts the server. Add `--cvec` for optional steering. The `mmproj-F16.gguf` image encoder runs on the CPU and added 0 MiB of measured VRAM.

| Profile | Main shard | On one RTX 3090 with INT8 chat memory |
| --- | ---: | --- |
| FROST3.5 | 18.28 GiB | 239.84 tokens/s with DFlash-2 on a 128-token writing task |
| FROST3 | 17.18 GiB | 6,113.43 tokens/s reading 8,192 tokens without drafting |
| FROST4 | 20.46 GiB | 196.56 tokens/s with DFlash-2 after 261,888 prompt tokens, streaming the INT8 cache from RAM |

These v0.3.1 speeds come from a 300 W RTX 3090. For a smaller card, see [12 GB and 16 GB budgets](../HARDWARE.md) measured with capped expert caches on that RTX 3090. Physical 12 GB and 16 GB cards were not tested.

Select another profile with `--frost frost3` or `--frost frost4`. For local files, `python configs/prepare.py qwen4` prepares the selected model without downloading or starting a server. The n-gram table stays in host RAM. See [window sizes and quality results](../FROST.md) and [LoRA and multi-GPU serving](../SERVING.md).

## Why run it on Tundra

- **256K of context in a 12 GiB budget.** With the Unsloth Dynamic `UD-IQ2_XS` weights and an 8-bit KV cache, Tundra read a 248,000-token prompt at 5,092 tok/s and answered at 164.8 tok/s. Memory peaked at 11,846 MiB. This was an RTX 3090 held to a strict 12,288 MiB budget. A physical 12 GB card has not been tested yet.
- **Unsloth Dynamic v3.5 loads as is.** `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS` and `UD-IQ2_XS` run next to the ISTA GSQ-RCO weights, and Unsloth's own `dflash-*.gguf` drafters load directly. No conversion step for the drafter.
- **DFlash-2 guesses ahead.** A small draft model proposes several tokens and the big model checks them in one pass. On one RTX 3090 that gives 240 tok/s for prose and 359 tok/s for code.
- **The same answer at any draft width.** The normalization step is computed row by row in a fixed order, so checking 2 tokens or 16 at once gives bit-identical numbers. [How it works](../RESEARCH.md#batch-invariant-rmsnorm).
- **Long chats stay warm.** After a pause, a 247,510-token conversation reused 247,495 tokens from the cache. The prompt pass took 31 ms in place of 51 s.

## Alternative weights

Install Tundra first with the [install steps](../../README.md#install). On Windows use `bin\tundra.cmd`.

**24 GB card (RTX 3090 / 3090 Ti).** ISTA GSQ-RCO IQ3_XXS with DFlash-2 and vision:

```sh
hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" --include "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" --include "mmproj-F16.gguf" --include "dflash2-q4_0-sel4.pack" --include "expert-profile-40x256.bin" --local-dir models/qwen4
python configs/prepare.py qwen4
bin/tundra serve --config qwen4.json
```

**12 GB card.** Unsloth Dynamic UD-IQ2_XS with Unsloth's DFlash-2 drafter. Setup finds the drafter by itself:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ2_XS/*.gguf" --include "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" --local-dir models/ud
python configs/prepare.py ud
bin/tundra serve --config ud.json
```

Both profiles ask for a 262,144-token window and an 8-bit KV cache. Weights that do not fit the card stay in system RAM. With UD-IQ2_XS that is the 10.7 GiB second weight file plus part of the chat memory. Add `--plan` to see the launch without loading anything. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

All rows are one GPU on Linux, CUDA 12.8. Prefill is prompt reading, decode is generation.

| Hardware | Weights and drafter | Prompt | Prefill tok/s | Decode tok/s | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3090 24 GB | GSQ-RCO IQ3_XXS + DFlash-2 | 2,048 / 36 | 3,098 | 239.7 prose, 358.8 code | not recorded |
| RTX 3090 24 GB | GSQ-RCO IQ3_XXS, no drafter | 2,048 / 36 | 3,713 | 187.5 prose, 189.0 code | not recorded |
| RTX 3090 24 GB | GSQ-RCO IQ3_XXS + DFlash-2 | 38,800 | 6,436 | 223.1 | not recorded |
| RTX 3090 24 GB | GSQ-RCO IQ3_XXS + DFlash-2 | 200,000 | not recorded | 184.9 | not recorded |
| RTX 3090 24 GB | UD-IQ2_XS + DFlash-2 | 248,000 | not recorded | 189.9 | 21,917 MiB |
| RTX 3090, 12 GiB budget | UD-IQ2_XS + DFlash-2 | 131,072 | 5,812 | 162.4 | 11,846 MiB |
| RTX 3090, 12 GiB budget | UD-IQ2_XS + DFlash-2 | 248,000 | 5,092 | 164.8 | 11,846 MiB |

How to read it:

- Rows 1 and 2 are medians of four runs at 300 W. Prefill used 2,048 tokens, decode used 36 tokens in and 256 out.
- Rows 3 and 4 are greedy runs with 256 output tokens in a 262,144-token window, Tundra v0.2.0.
- Row 5 is the median of two sampled runs (temperature 1.0, 192 output tokens) with the vision encoder on the GPU.
- The 12 GiB rows are one run with 128 output tokens. The limit was enforced on a 24 GB card, the drafter was the `.pack` file, and the peak is the highest `nvidia-smi` sample over the whole run.
- Draft speed depends on the text. Predictable code is accepted more often than prose.

## Recommended weights and key flags

| Your card | Weights | Notes |
| --- | --- | --- |
| 24 GB | GSQ-RCO IQ3_XXS | Best quality that fits with every expert on the card |
| 12 GB | Unsloth UD-IQ2_XS | 256K window with RAM offload |
| Any | UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL | See [Unsloth Dynamic setup](../../downstream/docs/BUILDING.md#qwen4-and-flash-next) |

| Flag | What it does |
| --- | --- |
| `--kv-type q8` or `q4` | How the chat memory is stored. `q4` halves it again and can change draft acceptance |
| `--max-context N` | Smaller window, less memory |
| `--specdec dflash2`, `mtp` or `off` | Pick the drafter or turn drafting off |
| `--adaptive-draft` | Experimental. Let DFlash-2 vary the number of guesses on one GPU |
| `--corpus-draft` | Experimental. Reuse guesses from recent replies in a single-user process |
| `--offload ram` or `nvme` | Where the weights beyond VRAM live |
| `--parallel N` | Serve N chats at once, see below |
| `--gpu 0,1,2 --split mixed` | Run a pair and a single card behind one port. The pair shares output projections only. Each engine needs its own model copy. With four cards the default is two pairs; add `--replicas 4` for four singles. |
| `--kv-archive-gb N` | Give each engine N GiB for parked chats. KV pages use locked RAM. Keep the prompt cache on. |
| `--vision-mode on-demand` | Keep picture weights in locked RAM. The GPU reader loads them for each uncached picture, then releases the card. The profile needs a projector. |
| `--cvec FILE:SCALE --cvec-layers 1:39` | Steer answers with a control vector |
| `python configs/prepare.py ud --drafting off` | Write a profile without a drafter |
| `python configs/prepare.py qwen4 --kv-type q4` | Write the KV format into the profile |

Both options are off by default. Pass them to `configs/prepare.py` with a matching DFlash-2 pack. See [how drafting works and when to leave it off](../RESEARCH.md#adaptive-drafting).

Set `TUNDRA_W4A8_PREFILL=1` before launch to try faster prompt reading on one RTX 30 card. With automatic sizing and all experts on the card, it can use free VRAM instead of evicting experts. It leaves at least 2 GiB or your larger reserve at allocation time. Generation can slow down slightly. Leave the variable unset or set it to `0` for the usual behavior.

## Capabilities

| Feature | Status |
| --- | --- |
| Context | 262,144 tokens by default |
| Vision | Yes, with the `mmproj` file. The image reader runs on the CPU in the default profile |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes, including after an idle pause |
| Speculative decoding | DFlash-2 (`.pack` or Unsloth `.gguf`), MTP as an option |
| Continuous batching | Up to 8 slots on one card |

## Continuous batching

The engine keeps several chats open and decodes them together. Turn it on with `bin/tundra serve --config qwen4.json --parallel 2`, or put `"parallel": 2` into the profile. The server passes it to the engine as `--batch N` (`--slots N` is the same flag).

- Two to eight chats on one card. Each slot holds its own conversation, so each one costs VRAM.
- On RTX 30 cards, when more than four slots are open, at most four of them draft with DFlash-2 at a time.
- With the MTP drafter, `--batch-mtp` in the profile's `args` lets every slot check one draft per step.
- Slots are not available together with `--looped-adapter`.
- Status: the code path is in every release. We have not published multi-chat speeds for Ampere yet.
