<p align="center"><img src="../media/models/deepseek.svg" width="72" alt="DeepSeek"></p>
<h1 align="center">DeepSeek-V4.1-Flash on Tundra</h1>
<p align="center"><b>DeepSeek's large Flash model on RTX 3090 cards, with experts streamed from a fast SSD.<br>It is the newest model in Tundra, and its speed on this release is not measured yet.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-Not_measured-B45309?style=flat-square&labelColor=0F172A" alt="Min VRAM not measured">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DSpark_(optional)-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DSpark, optional">
  <img src="https://img.shields.io/badge/Batching-Up_to_8_slots_(untested)-B45309?style=flat-square&labelColor=0F172A" alt="Batching up to 8 slots, untested on Ampere">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Serving in 0.3.1

The native runner can reuse free context memory for experts, select CPU kernels for the host and run low-bit DSpark directly. IQ2_XXS has a spill-free Ampere path. Check the [native options](#experimental-native-options) before sizing the cache. Compatible dense GGUF adapters can be attached at startup with `--lora FILE.gguf:0.75` on one card. [Request-level controls](../SERVING.md) depend on the active worker.

## Why run it on Tundra

- **A model far larger than your VRAM.** The most used experts stay on the GPU. The rest are read from NVMe (`--offload nvme`) or system RAM when a token needs them.
- **Its own native program.** Tundra ships `tundra-dsv41`, built for `sm_86`, with the model's Engram table loaded as a separate file next to the weights.
- **Four cards can work as one.** Add `--tp 4` and the cards compute every layer together (tensor parallelism). `--tp 2` works for two.
- **The usual comforts.** Vision, tool calling, thinking and prompt caching are on by default, with a 262,144-token window in the profile.
- **Honest status.** The setup below starts the 1214 IQ2_XXS weights, but we have no speed or memory numbers for them yet. The only measured run is an older one, shown below and labelled as such.

## Quick start

Install Tundra first with the [install steps](../../README.md#install). On Windows use `bin\tundra.cmd`. Keep the model folder on a fast NVMe drive.

```sh
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf" --include "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" --include "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" --local-dir models/dsv41
python configs/prepare.py dsv41
bin/tundra serve --config dsv41.json --offload nvme
```

**Four cards:**

```sh
bin/tundra serve --config dsv41.json --offload nvme --tp 4
```

Add `--plan` to see the launch without loading anything. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

There is one measured run, and it predates Tundra. Read it as a rough guide, not as a result of this release.

| Hardware | Weights | Prompt | Prefill tok/s | Decode tok/s | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 × RTX 3090, layer split | Revision 1017, XS pack | 32,768 | 2,642 | 57.2 | not recorded |
| Any | Revision 1214, GSQ-RCO IQ2_XXS | not measured | not measured | not measured | not measured |

How to read it:

- Row 1 is from October 2026 on an earlier engine build. It used a 256K window, vision enabled, the Engram table on NVMe and 16 CPU threads. The numbers are medians of three warm runs with 32,768 uncached input tokens and 512 greedy output tokens.
- Row 2 is the profile from the quick start. On Tundra v0.2.0 we only confirmed that the program starts its command line and accepts `--kv-type`. No full model run was made.
- When we measure the 1214 weights, the numbers will appear on the [benchmarks page](../../downstream/docs/BENCHMARKS.md#deepseek-v41-flash).

## Recommended weights and key flags

| Your rig | Setup | Notes |
| --- | --- | --- |
| 1 × 24 GB + fast NVMe | GSQ-RCO IQ2_XXS, `--offload nvme` | The README profile. Speed and memory not measured |
| 4 × 24 GB + fast NVMe | GSQ-RCO IQ2_XXS, `--offload nvme --tp 4` | Tensor parallelism. Speed not measured |

| Flag | What it does |
| --- | --- |
| `--offload nvme` or `ram` | Where the experts beyond VRAM live |
| `--tp 2` or `--tp 4` | Use more cards. When expert blocks do not divide evenly, the runner can split by layer instead |
| `--kv-type FORMAT` | How the chat memory is stored: `fp16`, `bf16`, `fp8`, `q8` or `q4` |
| `--max-context N` | Smaller window, less memory |
| `--specdec dspark`, `dfly` or `off` | Pick a drafter when you have its file. The README download has none |
| `--parallel N` | Serve N chats at once, see below |
| `python configs/prepare.py dsv41 --kv-type q4` | Write the KV format into the profile |

This model does not take control vectors: the program rejects `--cvec`.

### Experimental native options

These are options for `tundra-dsv41` itself, not the server wrapper. Full runs with the 1214 weights are still unmeasured.

- `--cards 3 --tp 3` uses three visible cards. For IQ2_XXS, three cards share the expert work and two handle attention. Use `--gpus 2,0,1` to set their order.
- `--layer-split 10,10,10,10` assigns ten of the 40 main layers to each card. Use one positive count per card. Leave out `--tp` or set it to 1.
- `--lazy-context` lets hot experts use the unused ends of the compressed chat buffers. The runner gives that space to a growing chat, then reloads experts when the chat resets. This shares an allocation, not a promise that a larger window will fit. Use one chat, split mode and direct GGUF weights.
- `--dspark path/to/dspark-xs2.json` reads a DSpark-3 index and its matching `.bin`. IQ2_XXS and IQ3_XXS expert blocks stay compressed.
- `TUNDRA_DSV4_CPU_ISA=auto` selects a CPU path. Use `avx2`, `avx512` or `skx` to request one. The AVX-512BW path for older servers is opt-in. Unsupported requests fall back to a safe path.

## Capabilities

| Feature | Status |
| --- | --- |
| Context | 262,144 tokens by default. Not timed on this release |
| Vision | Yes, with the `mmproj` file |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | DSpark or DFly when the drafter file is present. Not in the README download |
| Control vectors | No |
| Continuous batching | Up to 8 slots in the engine, not yet run on Ampere |

## Continuous batching

The engine can hold up to eight conversations and step them together. Ask for it with `bin/tundra serve --config dsv41.json --parallel 2`, or put `"parallel": 2` into the profile. The server passes at most 8 to the engine.

- Each conversation keeps its own chat memory, so each one costs VRAM.
- On a single small card (about 16 GB or less) the engine keeps one conversation, so all VRAM stays with the experts.
- Status: the code is in the release, but we have not run several chats on RTX 30 cards yet. Treat it as experimental until we publish a measurement.

## Good to know

- Put the weights and the Engram table on a fast NVMe drive. With `--offload nvme` the experts that do not fit the card are read from it while the model writes.
- If you hit a problem with this model, please [open an issue](https://github.com/alesha-pro/Tundra/issues) with your card, drive and the `--plan` output.
