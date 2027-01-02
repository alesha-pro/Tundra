# Tundra benchmarks

## At a Glance

**RTX 3090, 24 GB per card.** Both rates are in tokens per second.
Prefill (PP) measures prompt processing. Decode (TG) measures generation.
Pairs read **prose / code**. DeepSeek 1017 is a pre-Tundra reference.

| Model | Quant | GPUs | Speculation | Prefill | Decode |
| --- | --- | ---: | --- | ---: | ---: |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | IQ3_XXS | 1 | DFlash-2 | 3098 | 240 / 359 |
| [Qwen3.8-Flash-Next](#qwen38-flash-next) | UD-IQ4_XS | 4 | DFlash-2 | 3729 / 3841 | 128 / 165 |
| [Hy4.1-Flash](#hy41-flash) | IQ2_S | 4 | DFly2.1 | 2151 | 188 |
| [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b) | IQ3_XXS | 1 | DFlash-2 | 1726 | 421 |
| [Inkling-2-Mini](#inkling-2-mini) | IQ2_S | 1 | DSpark | 2075 / 2028 | 136 / 152 |
| [Mistral-5-Nano](#mistral-5-nano) | MXFP4 | 1 | MTP | 189 / 181 | 53 / 39 |
| [DeepSeek-V4.1-Flash 1017](#deepseek-v41-flash) | IQ1_S | 4 | DSpark + lookup | 2642 | 57 |

Hy4.1 and Glimmer report code generation.
Prompt lengths and tasks vary by model. Select a model for the test conditions.

## Qwen4-35B-A3B

[FROST on Tundra v0.3.1](../../docs/FROST.md) on one 300 W RTX 3090, 32K INT8 cache and all experts resident. Each rate is the median of three runs in tokens/s. We measured 8,192-token prefill separately from a 128-token greedy answer.

| Weights | Plain prefill | Draft prefill | Plain decode | DFlash-2 decode |
| --- | ---: | ---: | ---: | ---: |
| FROST3 | 6,113.43 | 6,034.62 | 176.89 | 238.98 |
| FROST3.5 | 6,140.93 | 6,035.96 | 177.58 | 239.84 |
| FROST4 | 6,019.10 | 5,938.81 | 173.09 | 187.46 |

Capping resident experts on that RTX 3090 gave 150.98 to 168.51 tokens/s with DFlash-2 at a 12 GB budget and 208.13 to 271.88 at 16 GB on a separate repeated 64-token task (median of three runs). Physical 12 GB and 16 GB cards were not tested. GPU memory and PCIe bandwidth affect speed.

For the GSQ-RCO results below, all experts fit on one GPU. Choose DFlash-2 for generation or turn it off
for the fastest prompt processing. Both modes use GSQ-RCO IQ3_XXS.

| Priority | Draft | Prefill 2K | Prose | Code |
| --- | --- | ---: | ---: | ---: |
| Decode | DFlash-2 Q4_0 | 3098 | 239.7 | 358.8 |
| Prefill | Off | 3713 | 187.5 | 189.0 |

Medians of four runs at 300 W. Decode used 36 input and 256 output
tokens. The separate prefill test used 2048 input tokens.

### RTX 3060 12 GB

Tundra v0.3.2 with GSQ-RCO IQ3_XXS (`trunk40.gguf`, SHA-256 prefix
`9d64929a3823`) on a physical 12 GB card. Each rate is the median of six
requests in tokens/s, from two `bench run` standard-v1 passes per mode.

| Draft | Prefill 4K | Prefill 16K | Decode, short | Decode, 4K | Decode, 16K |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash-2 Q4_0 | 2170 | 2435 | 132.5 | 137.3 | 128.1 |
| Off | 2180 | 2434 | 85.4 | 84.0 | 83.3 |

Decode ranged from 117 to 155 with DFlash-2 and from 83 to 86 without it.
The prompts had 48, 4,064 and 16,358 input tokens. Each answer stopped at 512
output tokens, with thinking on and temperature 1.0.

The 32K window used INT8 KV, automatic expert caching in VRAM and direct NVMe
reads for the n-gram table. VRAM peaked at 10,315 MiB, sampled every 2 seconds.
The Windows 11 host has a Ryzen 5 8600G, 32 GB DDR5-4800 and driver 621.47.
The card ran at 170 W on PCIe 4.0 x8.

## Qwen3.8-Flash-Next

**Two cards** deliver 96% of the four-card code rate. Three nearly
match four on both decode tasks. Four give the fastest prefill.

| GPUs | Prose PP | Code PP | Prose TG | Code TG |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2477.6 | 2695.3 | 97.7 | 122.3 |
| 2 | 2858.7 | 2944.6 | 125.8 | 158.8 |
| 3 | 3655.8 | 3764.0 | 127.8 | 164.8 |
| 4 | 3729.1 | 3840.7 | 127.7 | 165.2 |

The v0.1.0 `flash_next` runner (SHA-256 prefix `7022b5a16849`) used Unsloth UD-IQ4_XS (`d962012`)
with automatic layer splits. The [quickstart](../../README.md#models) uses a different pack.
Each rate is the median of three fresh 16K prompts per task after warmup.
The tasks were a database essay and a Python LRU cache, each with
512 greedy output tokens, thinking off and no prefix reuse.
Generated text varied across runs, which affects draft acceptance.

The 262,144-token window used INT8 KV, automatic expert caching in VRAM,
RAM for the remaining experts and direct NVMe reads for the n-gram table.
DFlash-2 used a six-token window, confidence 0.5 and the Cyrillic draft
vocabulary. The mix-r1 vector ran at 1.0 on layers 1-47.

## Hy4.1-Flash

Use native tensor parallelism (TP) with DFly2.1 and NVMe Engram.
The fastest short-code pack depends on the number of cards.

| GPUs | Pack | Prefill 32K | Code | Decode 256K |
| ---: | --- | ---: | ---: | ---: |
| 2 | XS 8GB | 1035 | 132.6 | 120.1 |
| 4 | S (IQ2_S) | 2151 | 188.4 | 147.0 |

Build `e0a4b2e64`, 300 W per card. The short code prompt used 129 tokens.
On four cards, Russian prose reached 63.2 tok/s.

## Muse-Glimmer-1.5-30B

One GPU, GSQ-RCO IQ3_XXS and a Q4_K DFlash-2 draft.
The code prompt was unusually predictable, with 2183 uncached input
tokens and 128 output tokens.

| Limit | Runs | Prefill | Decode | Statistic |
| --- | ---: | ---: | ---: | --- |
| 300 W | 2 | 1726 | 420.9 | Median |
| 350 W | 2 | 1838-1845 | 450.1-455.1 | Range |

The two power limits used different Tundra builds. The 350 W range
includes both runs.

## Inkling-2-Mini

Tundra v0.1.0 used GSQ-RCO IQ2_S, DSpark Q8_0, FP8 KV and an 8192-token
window. All experts fit on one card. The tasks used 90 weeks of bakery
sales to write a report or plot the data in Python.

| Task | Input | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Report | 969 | 2074.9 | 136.3 |
| Python | 978 | 2028.2 | 151.9 |

Short prompts gave higher decode rates. With 51 / 49 input and 160 output
tokens, IQ2_S reached 157.9 / 165.2 and IQ3_XXS reached 151.4 / 155.6.

## Mistral-5-Nano

Tundra v0.1.0 used MXFP4, Q6 dense weights, MTP depth 3 and an 8704-token
window. Each MoE layer kept 203 of 512 experts on the GPU. The rest used
27.89 GiB of RAM. The split used eight CPU threads, 256-token chunks and
a frozen expert profile (SHA-256 prefix `7867eaf50a52`). Both tasks used
the hardware guide.

| Task | Input | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Hardware advice | 1066 | 188.9 | 52.7 |
| Python GPU selector | 1072 | 181.1 | 38.5 |

Prefill ranged from 175 to 201 across the six runs. During a heavier
CPU build, the same 1066-token request fell to 81.5 prefill and 12.4
decode. A separate 196-slot run fell to 56.8 and 6.9. The earlier 77.6
prefill figure came from just 24 tokens in 309.35 ms.

## DeepSeek-V4.1-Flash

The October 2026 test of revision 1017 predates Tundra.
Build `v1.1.26-opt1` used the XS pack, a four-card layer
split, 16 CPU threads, NVMe Engram and a 256K window with vision enabled.
Three warm runs with 32,768 uncached input and 512 greedy output tokens
gave medians of 2642.2 prefill and 57.2 decode. The 1214 IQ2_XXS profile
remains unmeasured. Its GGUF weights were unavailable.

## Run a model

Follow the [model setup](../../README.md#models) to prepare a profile.
For example, start Qwen4 with the Linux package.

```sh
bin/tundra serve --config qwen4.json
```

## Test conditions

These Linux measurements span Tundra development and release builds.
Engine timings exclude loading and HTTP. Inkling IQ2_S and Nano report
medians of three warm runs per task with 256 greedy output tokens,
thinking off and no prefix reuse. Decode counts 255 steps after the first
token. CPU builds ran alongside the tests. These runs and Flash-Next used an
EPYC 7642, 512 GB DDR4, Ubuntu 22.04, CUDA 12.8, driver 610.43.02
and a 300 W limit per GPU. See the [hardware guide](HARDWARE.md).

### SpillGate and CUPTI

The [build checks](BUILDING.md) recorded zero spill loads or stores
across 35,207 launches of 353 Tundra kernels. The trace excluded Inkling.
