<p align="center"><img src="../media/models/meta.svg" width="72" alt="Meta"></p>
<h1 align="center">Muse-Glimmer-1.5-30B on Tundra</h1>
<p align="center"><b>Meta's 30B reasoning model at 420 to 455 tok/s on code with one RTX 3090,<br>or with a full 256K-token window inside a 12 GiB memory budget.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-12_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 12 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DFlash--2-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DFlash-2">
  <img src="https://img.shields.io/badge/Batching-Up_to_64_slots-047857?style=flat-square&labelColor=0F172A" alt="Batching up to 64 slots">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Serve several chats on Linux

The Ampere runner adds `--fast-prefill`, two- and three-card layouts and a shared budget for concurrent slots. A three-card launch needs tiled GGUF weights with a Q8 or Q4 cache. Use one GPU for a compatible GGUF LoRA. The local HTTP service now answers browser requests at `/`, API discovery at `/v1` and favicon requests. It binds to loopback. [Detailed launch options](../../engine/src/glimmer/sm86/README.md).

## Why run it on Tundra

- **Faster answers with DFlash-2.** By default, `tundra-glimmer-sm86` checks a [16-node tree of guesses](../RESEARCH.md#training-free-tree-speculation-pastree-16) in the same pass that used to check one chain. PASTree-16 needs no extra weights and adds under 1 MiB of GPU memory. On one RTX 3090, `IQ3_XXS` decode improved by 27.5% on code at T=0, 27.3% on chat and 23.9% on code at T=1.0. With `IQ2_XS`, code improved by 20.8%. The output tokens matched in every comparison.
- **256K of context in a 12 GiB budget.** With a 4-bit KV cache and a narrow prefill step (`--ubatch 128`), a 262,144-token window ran inside 11,672 MiB without the drafter, and still answered at 52 tok/s after a 250,000-token prompt. This was an RTX 3090 held to a 12 GiB budget. A physical 12 GB card has not been tested yet.
- **Long prompts need far less memory.** A 256,000-token prompt with the drafter peaked at 14,172 MiB on a 24 GB card.
- **Packed token embeddings.** When a GGUF stores its embedding table in `Q4_K`, Tundra keeps it packed and reads it with its own kernel. The table is 1.80 GiB smaller than the usual BF16 one. Without the drafter, reading it cost no measurable speed (within 0.3%). [Details](../RESEARCH.md#packed-token-embeddings).
- **Shorter thinking with a reasoning vector.** Tundra can add a small steering vector only while the model is thinking. In our evaluation it cut output length by about 48% on the full-precision model. [Numbers and limits](../RESEARCH.md#reasoning-control-vectors).

## Quick start

Install Tundra first with the [install steps](../../README.md#install). The fast runner needs Linux and a few extra Python packages. On Windows the standard runner starts with the same first serve line, without steering.

```sh
python -m pip install tokenizers torch torchvision safetensors pillow
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata --include "gsq-rco-gguf/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" --include "gsq-rco-gguf/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" --include "gsq-rco-gguf/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --include "packed-int4/*.json" --include "packed-int4/chat_template.jinja" --include "packed-int4/model-00004-of-00004.safetensors" --local-dir models/glimmer
python configs/prepare.py glimmer
```

**24 GB card.** The drafter is on and the window is as long as fits:

```sh
bin/tundra serve --config glimmer.json
```

**12 GB card.** Turn the drafter off to make room for the long window:

```sh
bin/tundra serve --config glimmer.json --specdec off --kv-type q4 --ubatch 128
```

The profile uses `--kv-type auto` and sets no fixed window, so the runner aims for 256K and picks a smaller window or a tighter KV format when the card is short of memory. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

One RTX 3090, Linux, CUDA 12.8, GSQ-RCO IQ3_XXS. Prefill is prompt reading, decode is generation.

| Hardware | Setup | Prompt | Prefill tok/s | Decode tok/s | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3090 24 GB, 300 W | DFlash-2, code | 2,183 | 1,726 | 420.9 | not recorded |
| RTX 3090 24 GB, 350 W | DFlash-2, code | 2,183 | 1,838 to 1,845 | 450.1 to 455.1 | not recorded |
| RTX 3090 24 GB | DFlash-2, 8-bit KV | 256,000 | 1,398 | 66.5 | 14,172 MiB |
| RTX 3090, 12 GiB budget | No drafter, 4-bit KV, `--ubatch 128` | 512 | 1,662 | 61.7 | 11,672 MiB |
| RTX 3090, 12 GiB budget | No drafter, 4-bit KV, `--ubatch 128` | 131,072 | 1,359 | 56.9 | 11,672 MiB |
| RTX 3090, 12 GiB budget | No drafter, 4-bit KV, `--ubatch 128` | 250,000 | 1,195 | 52.3 | 11,672 MiB |

How to read it:

- The code prompt in rows 1 and 2 was unusually predictable, so the drafter was accepted very often. Each row is two runs with 128 output tokens. The two power limits used different Tundra builds.
- Row 3 is Tundra v0.2.0 with 128 output tokens.
- The 12 GiB rows ran with `--vram-budget 12G` on a 24 GB card in a 262,144-token window. The embedding table stayed in system RAM, as it does with the default download.
- `--ubatch 128` reads the prompt 14 to 15% slower than the default 512. Generation speed does not change.

**Chain vs. PASTree-16.** One RTX 3090 at 300 W, DFlash-2 `Q4_K`, `q8` KV cache and 256 output tokens. We ran chain, tree, tree, chain and averaged each pair. These short prompts differ from the predictable code example above.

| Weights | Prompt | Temperature | Chain tok/s | Tree tok/s | Decode gain |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ3_XXS | Code | 0 | 100.1 | 128.1 | +27.93% |
| IQ3_XXS | Code | 1.0 | 85.9 | 106.8 | +24.25% |
| IQ3_XXS | Chat | 0 | 107.0 | 136.2 | +27.3% |
| IQ2_XS | Code | 0 | 133.5 | 161.3 | +20.8% |

After a sampling update, we repeated the two `IQ3_XXS` code tests. Decode rose from 104.2 to 132.7 tok/s at T=0 (+27.5%) and from 89.8 to 111.2 tok/s at T=1.0 (+23.9%). Percentages use the unrounded means.

## Recommended weights and key flags

| Your card | Setup | Notes |
| --- | --- | --- |
| 24 GB | IQ3_XXS + DFlash-2 `Q4_K` drafter | The default profile |
| 12 GB | IQ3_XXS, `--specdec off --kv-type q4 --ubatch 128` | Target and drafter together need about 12,350 MiB, so the drafter is left out |
| Two or four cards | `"--gpus", "2"` in the profile's `args` | The layers are split across the cards |

| Flag | What it does |
| --- | --- |
| `--kv-type q8` or `q4` | How the chat memory is stored. These two use the fast attention path. `fp8` and `fp16` are slower here |
| `--ubatch 16`, `64`, `128`, `256` or `512` | Prefill step width. Smaller saves memory. 128 is chosen for you at budgets of 12 GiB or less |
| `--max-context N` | Fix the window. Without it the runner fits the largest one |
| `--specdec dflash2` or `off` | Drafter on or off. Off saves about 2.2 GiB |
| `--draft-tree pastree` or `chain` | The fast Linux runner defaults to `pastree`. Use `chain` to restore linear verification |
| `--cvec FILE:SCALE` | One control vector, for example the refusal direction from the README |
| `--cvec-start N`, `--cvec-gate think`, `--cvec-deadline N` | When a reasoning vector switches on, and where it stops |
| `"--vram-budget", "12G"` in `args` | Fit the KV format and prefill width to a memory budget |
| `"--gpu-embed"` in `args` | Keep the embedding table on the card |

## Capabilities

| Feature | Status |
| --- | --- |
| Context | Up to 262,144 tokens. The runner lowers it when memory is short |
| Vision | Yes. The image encoder runs on the GPU or the CPU, chosen by free memory |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | DFlash-2 with PASTree-16 tree verification by default on the fast Linux runner |
| Control vectors | Refusal direction (public file) and gated reasoning vectors |
| Continuous batching | Up to 64 requested slots, 16 active at a time on the Linux Ampere runner |

## Continuous batching

For the Linux Ampere service with tiled GGUF weights, start with `--parallel 2 --kv-type q8 --no-draft --fast-prefill`. Each active conversation uses memory. Check the effective capacity at startup before increasing the count. The concurrent path supports one, two or three cards. The single-chat speeds above measure one conversation.

The standard runner (`tundra-glimmer`, used on Windows) has its own batch slots: put `"--parallel", "2"` into the profile's `args`. We have not measured it with several chats on Ampere. Wiring slots into the fast runner is planned.

## Notes on the research features

- **Packed embeddings.** The saving applies to a GGUF whose token table is already `Q4_K`. The default download stores it in BF16, and Tundra then keeps the table in system RAM. With a `Q4_K` table on the card (`--gpu-embed`), a 131,072-token window fit at 11,722 MiB in the same 12 GiB budget, where the BF16 table did not fit at all. A re-packed table can change how many draft tokens DFlash-2 gets accepted, so compare on your own prompts.
- **Reasoning vector.** The engine support is in v0.2.1. The vector file from our evaluation is not part of the public download yet. On Tundra itself, one long math problem went from 3,963 to 3,174 thinking tokens with the vector on.
