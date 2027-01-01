<h1 align="center">Research in Tundra</h1>
<p align="center"><b>Ideas from papers and labs that already run on your RTX 30 card, with what we measured and what we did not.</b></p>
<p align="center"><a href="../README.md">← Back to Tundra</a> · <a href="../downstream/docs/BENCHMARKS.md">Benchmarks</a> · <a href="../README.md#models">All Models</a></p>

Everything on this page is in the source tree. Each entry says what it gives you, how to turn it on, and how far the evidence goes. Numbers come from RTX 3090 cards on Linux with CUDA 12.8. Where a test used a memory limit on a 24 GB card and not a physical 12 GB card, we say so.

## At a glance

| Technique | Models | Measured Win | Flag / Default | Reference |
| --- | --- | --- | --- | --- |
| [FROST weights](#frost-on-ampere) | Qwen4-35B-A3B | 94 versus 125 confident disagreements on 48 prompts | `python configs/prepare.py qwen4 --quick-start` | [Format and measurements](FROST.md) |
| [CPU placement](#several-servers-on-one-host) | Independent GPU services | Host wait fell from 2,743 to 1.4 ms per request | Automatic on Linux | [Serving](SERVING.md) |
| [Unsloth Dynamic v3.5 and DFlash-2](#unsloth-dynamic-v35-and-dflash-2) | Qwen4-35B-A3B | A 248,000-token prompt inside a 12 GiB budget: 11,846 MiB peak, 164.8 tok/s decode | `python configs/prepare.py ud`, loads as is | [Unsloth weights](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| [Batch-invariant RMSNorm](#batch-invariant-rmsnorm) | Qwen4-35B-A3B, Qwen3.8-Flash-Next, Mistral 5 Nano | 350 of 350 kernel checks bit-identical, up to 16 tokens per pass on Qwen4 and 8 on Flash-Next | Always on | [Thinking Machines article](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) |
| [Training-free tree speculation (PASTree-16)](#training-free-tree-speculation-pastree-16) | Muse-Glimmer 1.5 30B | RTX 3090, IQ3_XXS, +23.9% to +27.5% decode on code (T=0 and T=1.0) and chat (T=0), no extra weights | `--draft-tree pastree` by default on the SM86 runner | [Muse-Glimmer guide](models/muse-glimmer-1.5-30b.md#verified-performance) |
| [Packed token embeddings](#packed-token-embeddings) | Muse-Glimmer 1.5 30B | 1.80 GiB less VRAM for the token table, speed within 0.3% | Automatic for a `Q4_K` table, `--ubatch N` | [Runner notes](../engine/src/glimmer/sm86/README.md) |
| [Reasoning control vectors](#reasoning-control-vectors) | Muse-Glimmer, Qwen4, Flash-Next, Inkling 2 Mini, Mistral 5 Nano | 19.9% fewer thinking tokens on a test problem in Tundra | `--cvec FILE`, `--cvec-gate think` by default | [The Halt Vector](https://arxiv.org/abs/2608.28859v2) (related work) |
| [Ampere kernel and quantization stack](#ampere-kernel-and-quantization-stack) | All seven families | 0 register spills across 353 profiled kernels | Built in | [Models and weight formats](../README.md#models) |

## FROST on Ampere

A common bottleneck in a mixture of experts is moving many weights for very little arithmetic. [FROST](FROST.md) keeps the dense path at eight bits and gives each group of eight expert weights a choice of learned tables. Encoding the table bank in the sign of the block scale saves a separate selector. The GPU decodes into signed bytes through shared memory. Weights and activations use the same permutation inside 32 columns, so their dot product is unchanged. Two consecutive integer matrix operations share an accumulator before rescaling. During prefill, two groups of eight rows reuse the same decoded weights.

With Tundra v0.3.1 on one 300 W RTX 3090, FROST3.5 processed 8,192 tokens at **6,140.93 tokens/s** without drafting. On a separate writing prompt it generated 128 tokens at **239.84 tokens/s** with DFlash-2. Both results are medians of three runs with 32K INT8 KV and all 10,240 experts resident. See [the full results](FROST.md) for wall times and peak memory.

The prompt kernel switches to 32 rows when there are at least 24 routed rows per expert on average. Four groups of eight reuse each decoded weight fragment. During draft verification, the 3-bit and 4-bit gate and up kernels pack four selectors into one word. The SM86 kernels used at most 64 registers per thread and spilled no registers.

With a partial expert cache, a layer-ordered profile can leave whole layers without a slot. The server uses calibrated ranks to spread slots across layers. When the transfer buffer fills, the GPU reads overflow weights directly from mapped, pinned host memory. With expert counts capped on the RTX 3090, plain and drafted greedy tokens matched in all six tests at 12 GB and 16 GB budgets. We did not test physical 12 GB or 16 GB cards. Throughput depends on GPU memory and PCIe bandwidth.

### Memory and quality

At 262,144 tokens the ten attention layers use 5,120 MiB for FP16 chat memory, 2,640 MiB for INT8 or 2,040 MiB for eight-bit keys and four-bit values. In the earlier capacity tests, FROST3.5 with INT8 peaked at 23,553 MiB and retained all 10,240 experts during decode. CPU image encoding kept the measured peak unchanged. The [capacity table](FROST.md) includes the individual full-window runs.

For quality, replay the same token sequence for each candidate. `bench/quality_metrics.py` compares per-token probability distributions, mean total variation, worst 10% and 1% averages, confident changes in the preferred token and logit drift. The FROST4 release weights reduced the mean distance from 0.03637 to 0.03309 on the 48-prompt test and from 0.03342 to 0.03101 on the held-out set compared with UD-IQ4_XS. See the [benchmark protocol](../bench/README.md) before comparing different servers.

### Prior work and methodology

[MultiFloat](https://github.com/srose69/mf) and its BSMF low-precision number formats inspired our exploration of how Ampere can store and decode expert weights. [OptiQ](https://github.com/srose69/optiq) provided the evaluation methodology for full-vocabulary total variation (TV), the mean of the worst tail of errors (CVaR), hidden-state displacement relative to the decision boundary (LDD) and confident flips. LDD requires hidden states and output weights in addition to logits.

Tundra's FROST format, CUDA kernels and evaluation tools are independent clean-room implementations released under the MIT license. These references credit the ideas and measurement methods. Tundra uses no code from either project.

## Several servers on one host

Two separate services can pin their busiest threads to the same CPU even when their GPUs are independent. Tundra partitions eligible Linux cores by device and respects explicit placement and constrained CPU masks. In a simultaneous two-process run, a worker with 8,250 resident expert slots improved from 145.3 to 263.1 generated tokens/s (+81%) and from 1,524 to 2,930 prompt tokens/s (+92%). Host queue time per request fell from 2,743.1 to 1.4 ms. A single uncontended process should not expect this gain.

Mixed replicas can route a turn to a worker that already has its prefix. A pinned host archive avoids rebuilding long conversations from scratch. [Serving options](SERVING.md) cover both paths, image placement and LoRA. To compare adapters, hold the base checkpoint and prompt fixed. Dense adapters change a projection for every row. Routed-expert adapters on Qwen4 and Flash-Next apply only to selected experts. Per-request scaling requires the worker to expose a matching adapter list.

## More Ampere runners

- [Glimmer](models/muse-glimmer-1.5-30b.md) shares a paged cache budget across slots. Its faster prefill and three-card layout work with the tiled weight path.
- [Inkling](models/inkling-2-mini.md) can split attention heads and experts across two cards. Its optional integer prompt path trades some rounding differences for throughput.
- [Nano](models/mistral-5-nano-95b.md) adds two- and three-card fast weights and a sampled output head. [DeepSeek](models/deepseek-v4.1-flash.md) can reuse idle cache memory and process low-bit draft weights directly.
- [Ling-3.2-Air](LING.md) has a separate source runner. Its checkpoint format and measurements are independent of the packaged Qwen4 profile.

## Unsloth Dynamic v3.5 and DFlash-2

**What you get.** The smallest Unsloth Dynamic builds of Qwen4 load directly, together with Unsloth's own DFlash-2 draft model. That is what lets a 35B model keep a 256K-token window inside a 12 GiB memory budget.

**How it works.** Unsloth Dynamic mixes several bit widths inside one model, and in the low-bit builds two halves of the same expert can use different formats. Tundra's weight packer and its CPU and CUDA kernels now accept that mix for `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS` and `UD-IQ2_XS`. The DFlash-2 drafter is read straight from its GGUF file, with its metadata and layer count checked at load.

**What we measured.** Qwen4 `UD-IQ2_XS` with DFlash-2 and an 8-bit KV cache, on an RTX 3090 held to a strict 12,288 MiB budget:

- 131,072-token prompt: 5,812 tok/s prefill, 162.4 tok/s decode.
- 248,000-token prompt: 5,092 tok/s prefill, 164.8 tok/s decode, 11,846 MiB peak.
- With the full 24 GB: 189.9 tok/s decode after a 248,000-token prompt, 21,917 MiB peak.

**Limits.** The 12 GiB rows are single runs with 128 output tokens, and the limit was enforced on a 24 GB card. The second weight file (10.7 GiB) stays in system RAM. Flash-Next has only kernel tests for these formats so far.

**Try it.** See the 12 GB quick start in the [Qwen4 guide](models/qwen4-35b-a3b.md).

## Adaptive drafting

Qwen4 and Flash-Next can try different numbers of guesses on one GPU with one active chat. Both options below are experimental and off by default. They need a compatible DFlash-2 pack. Use a source build.

- `--adaptive-draft` weighs the expected number of accepted tokens against the time to check each window. With `--spec 8`, the model checks zero to seven guesses. The native runner can also compare DFlash-2 and MTP by tokens per millisecond when `--serve --draft auto` loads both.
- `--corpus-draft` looks for at least 12 matching tokens in recent replies. The target model checks each continuation. The process holds up to 32,768 tokens in memory, shared across chats. Use this only on a single-user server. Requests with caching turned off bypass this history.

Pass either flag to `configs/prepare.py` for `qwen4`, `ud` or `flash`. The native runner also reads `TUNDRA_ADAPTIVE_DRAFT=1` and `TUNDRA_CORPUS_DRAFT=1`. Use the standard settings when you need repeatable output. Checking a different number of tokens at a time can change floating-point rounding.

The calibration and lookup design draw on bpx03/QEngine ([MIT license](../notices/QENGINE-BPX03-MIT.txt)).

## Batch-invariant RMSNorm

**What you get.** The same numbers whether the model checks one token or sixteen at once. Speculative decoding checks several draft tokens in one pass, so without this a draft could be accepted or rejected differently depending on how wide the pass was.

**How it works.** Floating-point sums depend on the order of the additions. A kernel that handles several rows at once tends to add in a different order than a kernel that handles one row, and the results drift apart in the last bits. Tundra now keeps the one-row order for every row in the normalization step (RMSNorm) and in the fused read of the model's parallel residual streams that follows it. Wider passes are cut into slices of at most eight tokens that follow the same order. The idea is described in the Thinking Machines article [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

**What we measured.** On an RTX 3090, 350 of 350 kernel checks matched the one-token result bit for bit, with no fallback to the old path. The Qwen4 build was checked up to 16 tokens at once and the Flash-Next build up to 8.

**Limits.**

- These are kernel tests on synthetic inputs, and the 350 checks cover the Qwen4 and Flash-Next builds. We have not run a whole-model quality comparison.
- Speed was timed on this step alone. On Qwen4 in the usual Ampere mode it got 15 to 16% faster at 16 tokens. On Flash-Next it got 2.6 to 2.9% slower at 8 tokens.
- It makes one step independent of batch width. It does not make whole answers identical across different settings or cards.

**Try it.** Nothing to set. It is on for [Qwen4](models/qwen4-35b-a3b.md), [Flash-Next](models/qwen3.8-flash-next.md) and the output normalization of [Nano](models/mistral-5-nano-95b.md).

## Training-free tree speculation (PASTree-16)

**What you get.** Faster code and chat with the DFlash-2 weights you already have. The extra GPU buffer takes about 0.87 MiB.

**How it works.** With a single chain, one wrong guess makes the rest of the draft useless. PASTree-16 lets the drafter offer alternatives where it is unsure. Muse-Glimmer checks all 16 nodes in one pass and keeps the path that matches its own choices. On our code prompt, that cut the number of passes from 103 to 79.

**What we measured.** On one RTX 3090 with `IQ3_XXS` weights and a `q8` KV cache, code generation sped up by 27.5% at T=0 and 23.9% at T=1.0. An earlier run on chat gained 27.3% at T=0. Chain and tree produced identical tokens in each comparison. See the [paired results](models/muse-glimmer-1.5-30b.md#verified-performance).

On Linux `sm_86`, we checked token agreement on one card (TP=1) and two cards (TP=2). The two-card check used the earlier build. The Glimmer SM86 kernels had zero register spills. Compute Sanitizer found no memory errors or races with either `q8` or `fp16` KV caches in `memcheck` and `racecheck`.

**Limits.** At T=1.0 without sampling filters, the GPU uses a deterministic Philox Gumbel-max sampler. With the same seed and settings, the tree matched serial sampling on this runner. The older CPU sampler used a different random stream (`mt19937_64`). Windows uses the portable runner without PASTree-16.

**Try it.** Follow the [Muse-Glimmer quick start](models/muse-glimmer-1.5-30b.md#quick-start). The fast Linux runner uses `--draft-tree pastree` by default. Add `--draft-tree chain` to compare on your own prompts.

## Packed token embeddings

**What you get.** More free VRAM on Muse-Glimmer, and a prefill setting that trims memory further on small cards.

**How it works.** The token table turns each input token into a vector. It is large, and it is usually stored in BF16. When a GGUF stores the table in the 4-bit `Q4_K` format, Tundra keeps it packed on the GPU and unpacks only the rows a prompt needs, with a kernel written for `sm_86`. Separately, `--ubatch N` sets how many prompt tokens are read per step. A smaller step needs a smaller work buffer.

**What we measured.** Muse-Glimmer 1.5 30B on an RTX 3090:

- The `Q4_K` table is 1,843.64 MiB (1.80 GiB) smaller than the BF16 one. Without the drafter, speed stayed within 0.3%.
- `--ubatch 128` saves 84.5 MiB against the default 512 and reads the prompt 13.7 to 15.1% slower.
- With a 12 GiB budget, a 4-bit KV cache, `--ubatch 128` and no drafter, a 262,144-token window ran in 11,672 MiB and decoded at 52.3 tok/s after a 250,000-token prompt.

**Limits.** The public Glimmer download stores the table in BF16, so the saving applies only to a GGUF that already has a `Q4_K` table. The 12 GiB figures come from a 24 GB card with a memory budget. The model and its drafter together need about 12,350 MiB, so the drafter is off in that setup.

**Try it.** `bin/tundra serve --config glimmer.json --specdec off --kv-type q4 --ubatch 128`. More in the [Muse-Glimmer guide](models/muse-glimmer-1.5-30b.md).

## Reasoning control vectors

**What you get.** A way to nudge how a model thinks without retraining it. The first use is shorter thinking: the model reaches its answer with fewer reasoning tokens.

**How it works.** A control vector is a small file with one direction per layer. Tundra adds it to the model's internal state while it runs. Two things are new. The vector is added, not projected out, so it can push the model toward a behaviour. And it has a gate: by default it is active only while the model is thinking, and only after the first 1,024 thinking tokens, so short answers are untouched. The prompt cache and speculative checks keep track of each request's vector, so a steered chat and a plain chat never share state.

| Flag | What it does |
| --- | --- |
| `--cvec FILE[:SCALE]` | Load the vector, with an optional strength |
| `--cvec-gate think` or `always` | Apply only while thinking (default) or all the time |
| `--cvec-start N` | Thinking tokens to wait before it switches on (default 1,024) |
| `--cvec-deadline N` | Optional token window for wrapping up the thinking (default off) |
| `--cvec-layers A:B` | Limit the vector to a range of layers |

**What we measured.**

- In Tundra, on Muse-Glimmer: one math problem went from 3,963 to 3,174 thinking tokens (19.9% fewer). The gate, the prompt cache, tool calls and vision were each checked with the vector loaded.
- In a separate evaluation outside Tundra, on the full-precision model with 160 problems: 48.2% fewer output tokens on average. GPQA Diamond accuracy moved from 82.9% to 91.4% on 70 questions, which is not statistically significant at that size. AIME25 moved from 93.3% to 90.0%.
- The same vector on quantized models cut tokens by 44.6 to 45.6%. At 4 bits overall accuracy held (94.3% to 94.6%). At 2 to 3 bits competition math lost about 10 points.

**Limits.** The reasoning vector from these tests is about 679 KB and is not in a public download yet. You can use the mechanism today with your own vector. Results from the evaluation do not carry over to other models automatically. Hy4.1-Flash takes projection vectors only, and DeepSeek-V4.1-Flash takes none.

**Related work.** Steering the end of a reasoning phase is an active research topic, for example [The Halt Vector](https://arxiv.org/abs/2608.28859v2) and [RIFT](https://arxiv.org/abs/2612.11290v1). Tundra's vector was fitted separately, and those papers' results are not ours.

## Ampere kernel and quantization stack

**What you get.** Kernels written for the cards you own, not for the newest generation. That is where the headline speeds on the [benchmarks page](../downstream/docs/BENCHMARKS.md) come from.

- **Compiled for `sm_86` and `sm_80`.** Every model family has CUDA 12.8 kernels built for RTX 30 cards and the A100. In a trace of 35,207 launches of 353 kernels on an RTX 3090, none spilled registers to memory. The trace did not cover Inkling. See [how we check it](../downstream/docs/BENCHMARKS.md#spillgate-and-cupti).
- **Low-bit weights without unpacking.** The engine computes directly on packed weights, from 2-bit and 3-bit GSQ-RCO files to `Q4_K`, `Q8_0` and MXFP4.
- **Integer expert tiles.** With `TUNDRA_W4A8_PREFILL=1` on one `sm_86` card without an active LoRA adapter, selected expert pairs use 8-bit inputs when the average group holds 8 to 384 routed rows. Larger groups keep the usual kernel. Qwen4 also batches more attention queries and gathers compressed embedding rows in parallel. [QEngine](https://github.com/bpx03/QEngine) inspired the scheduling; see its [MIT notice](../notices/QENGINE-BPX03-MIT.txt).
- **[Hy4.1-Flash](models/hy4.1-flash.md#verified-performance).** During prompt reading, Tensor Cores multiply BF16 weights by two BF16 parts of each input and add the results in FP32. This changes rounding. Set `TUNDRA_HY41_BF16_PROMPT=0` to use the previous calculation. Short generation steps read packed `IQ4_XS` weights directly.
- **A selectable KV cache.** `--kv-type` stores the chat memory in `fp16`, `bf16`, `fp8`, `q8` or `q4`. Smaller formats are what make 256K windows fit.
- **Sharing GPUs and system memory.** The experimental [Qwen4 options](models/qwen4-35b-a3b.md) draw on QEngine f5d940ad (Copyright (c) 2026 Krzysztof Jagus, MIT, `notices/QENGINE-BPX03-MIT.txt`). The router weighs cached prompt tokens against the queue and the measured reading rate. A parked chat can return in one KV upload when there is room for a temporary GPU buffer. Otherwise it returns in pieces. The picture reader trades a fresh upload for no resident GPU weights. These options make no speed guarantee.
- **Guess, then check.** Draft models (DFlash-2, DFly2.1, DSpark, MTP) propose tokens that the big model verifies in one pass.
- **Models larger than VRAM.** Hot experts stay on the GPU, the rest come from RAM or NVMe. See [Hardware and profiles](../downstream/docs/HARDWARE.md).
- **Sharing chat memory.** The experimental [DeepSeek runner](models/deepseek-v4.1-flash.md#experimental-native-options) can store hot experts in the unused ends of compressed chat buffers. A long prompt reclaims those slots. The effect on 1214 generation speed is not measured.
- **Credits.** Where the Ampere code comes from is listed in [Ampere code origins](AMPERE_HARVEST_ATTRIBUTION.md).

Want the numbers for one model? Open its guide: [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) · [Muse-Glimmer 1.5 30B](models/muse-glimmer-1.5-30b.md) · [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md) · [Hy4.1-Flash](models/hy4.1-flash.md) · [Inkling 2 Mini](models/inkling-2-mini.md) · [Mistral 5 Nano](models/mistral-5-nano-95b.md) · [DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md)
