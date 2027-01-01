<p align="center"><img src="../media/models/hunyuan.svg" width="72" alt="Tencent Hunyuan"></p>
<h1 align="center">Hy4.1-Flash on Tundra</h1>
<p align="center"><b>Tencent's big Hy4.1-Flash on the cards you already own: it fits inside a 12 GB VRAM budget with GSQ-RCO,<br>runs on one RTX 3090, and scales across four cards with EP or TP.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-12_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 12 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DFly2.1-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DFly2.1">
  <img src="https://img.shields.io/badge/Batching-Single--slot_(planned)-475569?style=flat-square&labelColor=0F172A" alt="Batching single-slot, planned">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Serving in 0.3.1

Keep the Maya-S model and Engram table as separate downloads. The direct loader accepts the first Maya-S shard even when the second file has an independent Engram name. The FROST setup is specific to Qwen4. For a compatible dense adapter, start on one card with `bin/tundra serve --config hy41.json --lora adapters/domain.gguf:0.75`. Use an unmodified profile when testing multi-card speed. [Adapter and CPU placement guide](../SERVING.md).

## Why run it on Tundra

- **Loads the GGUF directly.** Tundra has a native engine for Hy4.1-Flash on `sm_86`. There is no conversion step: download, write the profile, serve.
- **Scales with your rig.** One, two or four RTX 3090 cards. With `--tp 2` or `--tp 4` the cards compute every layer together (tensor parallelism). Four cards reached 200.9 tok/s on a short code prompt with Maya-S.
- **Bigger than your VRAM is fine.** The hottest experts sit on the GPU. The large Engram table streams from NVMe or system RAM (`--offload nvme` or `--offload ram`).
- **A 256K window you can actually fill.** On one card it still generated at 29.6 tok/s after a 256,000-token prompt.
- **Everything is on by default.** Vision, tool calling, thinking, prompt caching and the DFly2.1 drafter, plus a control vector for steering.

## Quick start

Install Tundra first with the [install steps](../../README.md#install). On Windows use `bin\tundra.cmd`.

```sh
hf download alesha-pro/Hy4.1-Flash-Uncensored --include "Maya-S/*" --include "Engram/*" --include "Hy4.1-flash-DFly2.1-Q8_0.gguf" --include "mmproj-Hy4.1-flash-bf16.gguf" --include "tokenizer/*" --local-dir models/hy41
```

**One 24 GB card:**

```sh
python configs/launch.py 1 --weights models/hy41 --context 262144 --print-config > hy41.json
bin/tundra serve --config hy41.json
```

**Two or four cards.** Change the first number and add the matching `--tp`:

```sh
python configs/launch.py 4 --weights models/hy41 --context 262144 --print-config > hy41.json
bin/tundra serve --config hy41.json --tp 4
```

These examples request a 262,144-token window and read the Engram table from disk. Keep the model folder on a fast SSD. Open **http://127.0.0.1:8080/** when the server is ready.

### ISTA-DASLab GSQ-RCO mixed-precision builds (12 GB to 4 × 24 GB)

Tundra supports the four non-uniform mixed-precision releases from [`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) (`IQ2_XXS`, `IQ2_S`, `Q2_K_XL`, `Q3_K_S`), including native `Q1_0` experts, per-layer asymmetric `gate/up != down` expert quants, BF16 MLA projections, the standalone `Hy4.1-flash-Engram-BF16.gguf` table, `dfly-Hy4.1-flash-Q8_0.gguf` (or `BF16`), and `mmproj-Hy4.1-flash-Q8_0.gguf` (or `BF16`). End-to-end RTX 3090 generation and benchmarks below were measured on real `IQ2_XXS` + `Engram-BF16` + `dfly-Q8_0` + `mmproj-Q8_0` weights; `IQ2_S`, `Q2_K_XL`, and `Q3_K_S` (all 32 manifest quant pairs and projection types) are covered by synthetic GGUF loader/planner tests and CPU/CUDA kernel parity tests.

```sh
hf download ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF \
  Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf \
  Hy4.1-flash-Engram-BF16.gguf \
  dfly-Hy4.1-flash-Q8_0.gguf \
  mmproj-Hy4.1-flash-Q8_0.gguf \
  --local-dir models/hy41-gsq-rco
```

When `Hy4.1-flash-Engram-BF16.gguf`, `dfly-Hy4.1-flash-*.gguf`, and `mmproj-Hy4.1-flash-*.gguf` sit next to the model file, `configs/launch.py` auto-discovers them and passes `--engram-shard` automatically (and extracts the embedded GGUF tokenizer on first start). By default, the 126.7 GB Engram table stays on the SSD (`--offload nvme`).

**12 GB VRAM budget (32K context, CPU Vision, DFly2.1):**

```sh
python configs/launch.py 1 --weights models/hy41-gsq-rco --model IQ2_XXS \
  --expert-vram 2.0 --context 32768 --vision-mode cpu --print-config > hy41-12g.json
bin/tundra serve --config hy41-12g.json
```

**One 24 GB card (64K context, GPU Vision, DFly2.1):**

```sh
python configs/launch.py 1 --weights models/hy41-gsq-rco --model IQ2_XXS \
  --expert-vram 12.5 --context 65536 --vision-mode gpu --print-config > hy41-24g.json
bin/tundra serve --config hy41-24g.json
```

**Four 24 GB cards (all routed experts resident in VRAM; Engram disk-mapped, 128K context, GPU Vision, DFly2.1):**

```sh
python configs/launch.py 4 --weights models/hy41-gsq-rco --model IQ2_XXS \
  --context 131072 --vision-mode gpu --print-config > hy41-4x.json
bin/tundra serve --config hy41-4x.json --tp 4
```

With `--tp 4`, all four cards share the work on text even with Vision loaded. To split the experts instead, replace `--tp 4` with `--ep 4`.

## Verified performance

These are **GSQ-RCO IQ2_XXS** results on RTX 3090 cards at 300 W each, Linux, CUDA 12.8 and a host with 512 GiB of RAM. We used the BF16 Engram table, Q8_0 DFly2.1 and Q8_0 Vision from the download above, with an 8-bit KV cache. All speeds are in tokens per second.

| Cards and mode | Engram | Input tokens | Prefill | Code, T=0 | Code, T=0.9 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 × 24 GB, TP | SATA SSD | 32,768 | 1,325 | 140.4 | 121.5 |
| 4 × 24 GB, TP | RAM | 32,768 | 1,578 | 141.3 | 122.0 |
| 4 × 24 GB, EP | SATA SSD | 32,768 | 1,136 | 107.5 | 75.3 |
| 2 × 24 GB, TP | SATA SSD | 32,768 | 883 | 40.3 | 38.9 |
| 1 × 24 GB | SATA SSD | 32,768 | 864 | 18.2 | 16.6 |
| 1 × 24 GB, 12 GiB cap | SATA SSD | 14,400 | 498 | 19.0 | 15.0 |

- **Prefill** measures reading a separate input of mixed text and Git history, with no prompt reuse. We asked for eight output tokens at T=0. The context limit was 65,536 tokens with GPU Vision, or 32,768 with CPU Vision under the cap. The four-card TP rows average two runs each. The other rows are single runs.
- **Code** measures the first 128 generated tokens, including reasoning, after a 129-token request for Python RMSNorm, SwiGLU and a CUDA launch calculator. We used high reasoning effort, `top_p=1`, seed 42 and up to seven draft tokens. On four cards with TP and RAM at T=0.9, a math proof reached 184.3 tok/s and Russian prose reached 101.9 tok/s.
- **12 GiB** was emulated on a 24 GB RTX 3090 by reserving memory until exactly 12,288 MiB was free. In a separate server session with CPU Vision, a tool call, prefix reuse and recall from an 18,400-token prompt, peak process memory was 12,234 MiB. With so little headroom, close other GPU applications first.
- **Engram** used a SATA SSD with a warm file cache. To try RAM, use `--engram-mode ram` with `configs/launch.py` or `--offload ram` with the native runner. Allow space for the 126.7 GB table plus the rest of the model. For longer answers, try `--draft-max 3` in the native runner or change the value after `--draft-max` in the profile's `args` list. Check the speed on your own prompts.

**Why answers may change.** Tensor Cores speed up BF16 prompt reading. Rounding can change the generated text. On four cards with TP and 4,096 tokens of technical prose, the most likely next token matched the earlier BF16 calculation at 97.3% of positions. The next-token prediction score (PPL, lower is better) fell from 6.24 to 6.19. On a second 4,096-token sample containing Git hashes, agreement was 90.4% and PPL rose from 657.40 to 677.32. Set `TUNDRA_HY41_BF16_PROMPT=0` before starting the process to use the earlier BF16 calculation.

**Other weights.** With the same short code request, four-card TP and Engram on NVMe, Maya-S reached 200.9 tok/s at T=0 and 2,023 tok/s reading 32,768 tokens. In a separate test on Tundra v0.2.0 with 4-bit KV and a filled 256,000-token prompt, Maya-S generated 128 tokens at 29.6, 48.8 and 55.8 tok/s on one, two and four cards respectively. See [more benchmarks](../../downstream/docs/BENCHMARKS.md#hy41-flash).

## Recommended weights and key flags

| Your rig | Setup | Notes |
| --- | --- | --- |
| 1 × 12 to 16 GB | GSQ-RCO `IQ2_XXS`, `--expert-vram 2.0 --context 32768 --vision-mode cpu` | Peak process memory was 12,234 MiB under an emulated 12 GiB limit |
| 1 × 24 GB | Maya-S or GSQ-RCO `IQ2_XXS`, `launch.py 1` | 12.5 GiB of experts on the card, the rest streams in |
| 2 × 24 GB | Maya-S or GSQ-RCO `IQ2_XXS`, `launch.py 2`, `--tp 2` | In our benchmark the XS 8GB pack was the fastest for short code |
| 4 × 24 GB | GSQ-RCO (`IQ2_XXS` to `Q3_K_S`) or Maya-S, `launch.py 4` | All routed experts in VRAM (Engram stays disk-mapped); `--ep 4` or `--tp 4` |

| Flag | What it does |
| --- | --- |
| `--ep 4` | Expert parallelism across four cards |
| `--tp 2` or `--tp 4` | Tensor parallelism across two or four cards |
| `--engram-shard FILE` | Path to a standalone Engram GGUF file (auto-detected if placed beside the model) |
| `--expert-vram GIB` | Cap resident expert VRAM (we used `2.0` with `--context 32768 --vision-mode cpu` for the 12 GiB test) |
| `--offload ram` or `nvme` | Where the Engram table lives (`nvme` disk-maps it from SSD or NVMe) |
| `--kv-type q4`, `fp8` or `fp16` | How the chat memory is stored |
| `--context N` | Smaller window, less memory |
| `--specdec dfly` or `off` | Drafter on or off |
| `--cvec FILE:SCALE` | Steer answers with a control vector |
| `python configs/launch.py 1 --vision-mode cpu` | Run the image encoder on the CPU to free VRAM |
| `python configs/launch.py 1 --kv-type q4` | Write the KV format into the profile |

The Maya-S download also includes an optional control vector. Add `--include "refusal-directions/Hy4.1-Flash-refusal-direction.gguf"` and start with `--cvec models/hy41/refusal-directions/Hy4.1-Flash-refusal-direction.gguf:1.0`.

## Capabilities

| Feature | Status |
| --- | --- |
| Context | Up to 262,144 tokens. Filled-prompt decode measured at 256,000 on Maya-S. GSQ-RCO tested with 32K, 64K and 128K windows. |
| Vision | Yes, with the `mmproj` file, on the GPU or the CPU |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | DFly2.1 |
| Control vectors | Yes. Gated reasoning vectors are not available for this model yet |
| Continuous batching | Single-slot today |

## Continuous batching

Hy4.1-Flash serves one chat at a time. More requests wait in the server's queue, and the profile is written with one slot. The direct GGUF engine has no batch slots yet, so `--parallel N` with a number does not speed up several chats here.

Note the two meanings of the flag: `--parallel tp` chooses how several cards share the model, while `--parallel 2` asks for two chats at once. Multi-chat serving for this model is planned.

## Good to know

- Results on one card do not predict multi-card scaling. Measure on your own rig.
