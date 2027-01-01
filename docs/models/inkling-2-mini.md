<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" width="72" alt="Thinking Machines"></picture></p>
<h1 align="center">Inkling 2 Mini on Tundra</h1>
<p align="center"><b>A compact model from Thinking Machines that fits whole on one RTX 3090,<br>writes at 136 to 152 tok/s and still answers after a 256,000-token prompt.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-12_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 12 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DSpark-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DSpark">
  <img src="https://img.shields.io/badge/Batching-Up_to_64_slots-047857?style=flat-square&labelColor=0F172A" alt="Batching up to 64 slots">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Faster prompts and two-card execution

The native CUDA runner accepts `--fast-prefill` for integer Tensor Core prompt processing. On IQ2_S, a 2,048-token prompt reached 4,391 tokens/s on one RTX 3090 and 5,476 on two with `--tp 2`. These short tests used an 8,192-token context and FP8 cache. The fast path changes numerical rounding. Compare quality with the default before deploying it.

Two-card mode splits attention heads and experts. It can move data through pinned host RAM when peer access is unavailable. Native `--tp 2` is separate from a profile that splits whole layers. Use `--parallel` for concurrent chats. Each slot keeps its own draft and prefix state.

## Why run it on Tundra

- **Everything on one card.** With the IQ2_S weights every expert sits in VRAM. A 970-token task read at about 2,050 tok/s and wrote at 136 tok/s for a report and 152 tok/s for Python.
- **A real 256K window.** After a 256,000-token prompt the model still wrote at 43.8 tok/s with a 4-bit KV cache, and the whole test series peaked at 14,320 MiB.
- **Room to shrink.** Held to a 12 GiB memory budget, it wrote at 81 to 94 tok/s with 41K to 72K tokens of history. Pick how the chat memory is stored with `--kv-type`.
- **Several chats at once.** The engine keeps a slot per conversation. Two slots were checked on an RTX 3090: one chat's steering never changed the other chat's answer.
- **Steer the thinking.** Control vectors can switch on only while the model is thinking and stop after a token budget. [How it works](../RESEARCH.md#reasoning-control-vectors).

## Quick start

Install Tundra first with the [install steps](../../README.md#install). On Windows use `bin\tundra.cmd`.

```sh
hf download alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF --include "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf" --include "mmproj-Inkling-2-Mini-BF16.gguf" --include "dspark-Inkling-2-Mini-Q8_0.gguf" --include "tokenizer/*" --include "refusal-directions/Inkling-2-Mini-GSQ-RCO-IQ3_XXS-refusal-direction.gguf" --local-dir models/inkling
python configs/prepare.py inkling
bin/tundra serve --config inkling.json
```

**With the control vector** that ships next to the weights:

```sh
bin/tundra serve --config inkling.json --cvec models/inkling/refusal-directions/Inkling-2-Mini-GSQ-RCO-IQ3_XXS-refusal-direction.gguf:1.0
```

**For very long chats** turn the drafter off and use the 4-bit KV cache:

```sh
bin/tundra serve --config inkling.json --specdec off --kv-type q4
```

The profile asks for a 262,144-token window and starts with the DSpark drafter. Add `--plan` to see the launch without loading anything. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

One RTX 3090 on Linux, CUDA 12.8. Prefill is prompt reading, decode is generation.

| Setup | Weights and drafter | Prompt | Prefill tok/s | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| 24 GB, 8-bit float KV | IQ2_S + DSpark | 969 (report) | 2,075 | 136.3 |
| 24 GB, 8-bit float KV | IQ2_S + DSpark | 978 (Python) | 2,028 | 151.9 |
| 24 GB, 8-bit float KV | IQ3_XXS, no drafter | 65,000 | not listed | 78.1 |
| 24 GB, 8-bit float KV | IQ3_XXS, no drafter | 256,000 | 1,261 | 38.7 |
| 24 GB, 4-bit KV | IQ3_XXS, no drafter | 65,000 | not listed | 83.8 |
| 24 GB, 4-bit KV | IQ3_XXS, no drafter | 256,000 | 963 | 43.8 |
| 12 GiB budget, 4-bit KV | IQ3_XXS, no drafter | 40,960 | not listed | 93.8 |
| 12 GiB budget, 4-bit KV | IQ3_XXS, no drafter | 72,000 | not listed | 81.4 |
| 12 GiB budget, 4-bit KV | IQ3_XXS, no drafter | 131,072 | not listed | 13.3 |

How to read it:

- Rows 1 and 2 are Tundra v0.1.0 at 300 W with an 8,192-token window. On short prompts of about 50 tokens IQ2_S reached 157.9 and 165.2 tok/s, and IQ3_XXS reached 151.4 and 155.6 tok/s.
- Rows 3 to 9 are Tundra v0.2.0 with a filled prompt and greedy output. The 256,000-token rows wrote 128 tokens.
- The 12 GiB rows ran on a 24 GB card with 12,288 MiB taken away after the experts were placed. A physical 12 GB card has not been tested yet.
- Series peaks on the 24 GB card were 16,418 MiB with the 8-bit float KV and 14,320 MiB with the 4-bit KV.
- At 131,072 tokens inside the 12 GiB budget part of the chat memory moves to system RAM, and speed drops sharply.

## Recommended weights and key flags

| Your card | Weights | Notes |
| --- | --- | --- |
| 24 GB | IQ3_XXS + DSpark | The README profile |
| 24 GB, speed first | IQ2_S + DSpark | Every expert on the card |
| 12 to 16 GB | IQ3_XXS, `--specdec off --kv-type q4` | Keep history under about 72K tokens for full speed |

More builds, including IQ3_S and Q2_K_XL, are listed in [Inkling 2 Mini builds](../../downstream/docs/HARDWARE.md#inkling-2-mini-builds).

| Flag | What it does |
| --- | --- |
| `--kv-type fp8` or `q4` | How the chat memory is stored. `q4` is smaller and was faster on long prompts |
| `--max-context N` | Smaller window, less memory |
| `--specdec dspark` or `off` | Drafter on or off |
| `--offload ram` or `nvme` | Where the weights beyond VRAM live |
| `--parallel N` | Serve N chats at once, see below |
| `--cvec FILE:SCALE` | Steer answers with one control vector, on one GPU |
| `--cvec-gate think` | Apply the vector only while the model is thinking |
| `python configs/prepare.py inkling --kv-type q4` | Write the KV format into the profile |

## Capabilities

| Feature | Status |
| --- | --- |
| Context | 262,144 tokens by default |
| Vision | Yes, with the `mmproj` file |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | DSpark |
| Control vectors | One at a time, including gated reasoning vectors |
| Continuous batching | Up to 64 slots in the engine, eight checked in a live CUDA service |

## Continuous batching

The engine keeps one conversation per slot and decodes the open slots together. Turn it on with `bin/tundra serve --config inkling.json --parallel 2`, or put `"parallel": 2` into the profile. The engine accepts 1 to 64 slots.

- Verified on RTX 3090: two slots with a 25-token and a 271-token prompt. Turning a control vector on or off in one slot did not change any of the 16 tokens written by the other slot.
- Each slot has its own chat memory, so each one costs VRAM. We have not measured the cost per slot on Ampere.
- On Ampere the DSpark drafter works in the first slot only. The other slots decode without drafts.
- A client that sends short side requests next to a long main chat keeps the main chat in its own slot, so it is not read again.
- We have not published multi-chat speeds for Ampere yet.

## Good to know

- On very long prompts the drafter stops paying off. From about 65,000 tokens plain decoding was faster (78.1 against 71.1 tok/s at 65,000 and 56.0 against 35.2 tok/s at 131,072), so use `--specdec off` there.
- The reasoning-vector file used in our tests is not in the public download yet.
