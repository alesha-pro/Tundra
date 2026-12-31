<p align="center"><img src="../media/models/mistral.svg" width="72" alt="Mistral AI"></p>
<h1 align="center">Mistral 5 Nano 95B on Tundra</h1>
<p align="center"><b>A 95B model that runs on one RTX 3090 with help from system RAM,<br>and reaches 222 tok/s when four cards compute it together.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-24_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 24 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-MTP-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter MTP">
  <img src="https://img.shields.io/badge/Batching-Single--slot_(planned)-475569?style=flat-square&labelColor=0F172A" alt="Batching single-slot, planned">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Faster execution on Ampere

For the original MXFP4 weights, the native `tundra-nemochonk-sm86` runner adds `--weights fast` and two- or three-card tensor parallel execution. With a 1,024-token prompt and greedy decoding, `--tp 2 --weights fast` reached 1,475 prompt and 139 generated tokens/s on two RTX 3090s. Three cards reached 1,737 and 177. These use different launch settings from the layer-split table below.

A faster sampled output head is available in the Ampere path. For a matching dense GGUF LoRA, start with one card and `--lora FILE.gguf:0.75`. [Serving options](../SERVING.md) include per-request scales on capable workers.

## Why run it on Tundra

- **95B on a single 24 GB card.** The busiest experts live in VRAM and the rest wait in system RAM. With a 262,144-token window open, one RTX 3090 wrote at 50.2 tok/s.
- **One download, everything inside.** The MXFP4 weights already contain the Pixtral image encoder and the MTP drafter. No extra files to match.
- **A smaller chat memory buys more experts.** With the 4-bit KV cache the 256K window took 810 MiB in place of 2,880 MiB. The engine used the freed space for 193 expert slots per layer in place of 170.
- **More cards, much more speed.** Two cards wrote at 123 tok/s. Four cards in tensor-parallel mode wrote at 222 tok/s and read the prompt at 4,641 tok/s.
- **Steering included.** The download ships a ready control bank, used at scale 0.7.

## Quick start

Install Tundra first with the [install steps](../../README.md#install). On Windows use `bin\tundra.cmd`. Plan for about 28 GiB of free system RAM next to the card.

```sh
hf download alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata --include "consolidated*" --include "params.json" --include "tekken.json" --include "mistral5-nano-cvec-uncensored.ncb" --local-dir models/nano
python configs/prepare.py nano
bin/tundra serve --config nano.json
```

**With the control bank:**

```sh
bin/tundra serve --config nano.json --cvec models/nano/mistral5-nano-cvec-uncensored.ncb:0.7
```

**Prefer GGUF?** The Unsloth `UD-Q4_K_XL` weights use a separate profile, `python configs/prepare.py nano-gguf`. See [Muse-Glimmer and Nano setup](../../downstream/docs/BUILDING.md#muse-glimmer-and-nano).

The profile asks for a 262,144-token window. Add `--plan` to see the launch without loading anything. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

RTX 3090 cards on Linux, CUDA 12.8, MXFP4 weights with the MTP drafter. Prefill is prompt reading, decode is generation.

| GPUs | Window | KV cache | Prompt | Prefill tok/s | Decode tok/s |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 8,704 | automatic | 1,066 (hardware advice) | 188.9 | 52.7 |
| 1 | 8,704 | automatic | 1,072 (Python script) | 181.1 | 38.5 |
| 1 | 262,144 | 4-bit | 2,048 | 223.7 | 50.2 |
| 2 | 262,144 | 4-bit | 2,048 | not listed | 108.0 |
| 2 | 65,536 | automatic | 8,192 | 1,064 | 122.6 |
| 4 | 65,536 | automatic | 8,192 | 4,641 | 222.2 |
| 4 | 262,144 | automatic | 8,192 | not listed | 198.6 |
| 4 | 262,144 | automatic | 32,768 | not listed | 154.2 |

How to read it:

- Rows 1 and 2 are Tundra v0.1.0 at 300 W. Each layer kept 203 of 512 experts on the GPU, and the rest used 27.89 GiB of RAM.
- Rows 3 to 8 are Tundra v0.2.0. The four-card rows use tensor-parallel mode.
- The window is the space reserved for the chat. The longest prompt we timed is 32,768 tokens, so a filled 256K chat is not measured yet.
- On one card, the CPU matters. The same 1,066-token request fell to 12.4 tok/s while a heavy build was running on the same machine.
- Peak VRAM on one card was about 23,700 MiB with the 262,144-token window.

## Recommended weights and key flags

| Your rig | Setup | Notes |
| --- | --- | --- |
| 1 × 24 GB | MXFP4, `prepare.py nano` | The README profile. Needs about 28 GiB of free RAM |
| 2 × 24 GB | MXFP4, `"--gpus", "2"` in the profile's `args` | More experts in VRAM |
| 4 × 24 GB | MXFP4, `"--placement", "tp4"` in the profile's `args` | All four cards compute every layer. Measured on Linux |
| GGUF tools | Unsloth UD-Q4_K_XL, `prepare.py nano-gguf` | External MTP and vision files, no steering |

| Flag | What it does |
| --- | --- |
| `--kv-type q4` | Smaller chat memory, more room for experts |
| `--max-context N` | Smaller window, less memory |
| `--offload ram` | Keep the experts that do not fit in system RAM. There is no NVMe tier for this model |
| `--specdec mtp` or `off` | Drafter on or off |
| `--cvec FILE:0.7` | Steer answers with one control bank |
| `--cvec-gate think` | With a reasoning vector in GGUF form: apply it only while the model is thinking |
| `python configs/prepare.py nano --kv-type q4` | Write the KV format into the profile |

## Capabilities

| Feature | Status |
| --- | --- |
| Context | 262,144-token window by default. Timed with prompts up to 32,768 tokens |
| Vision | Yes, the Pixtral encoder is inside the weights and runs on the GPU or the CPU |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | MTP, built into the weights |
| Control vectors | One at a time, including gated reasoning vectors |
| Continuous batching | Single-slot today |

## Continuous batching

Nano serves one chat at a time. More requests wait in the server's queue. Neither Nano engine has batch slots yet, so `--parallel N` does not speed up several chats here. Multi-chat serving for this model is planned.

## Good to know

- The older `--placement tp4` configuration needs the original Nano weights and four cards that hold the whole model. In our runs it used more VRAM in total than a layer split.
- Draft acceptance depends on the answer, so decode speed moves with the task. The two one-card rows above differ only in the task.
- The fast runner is built with `-DSTRATA_NANO_SM86=ON`. The prebuilt archives already include it. See [build notes](../../downstream/docs/BUILDING.md#fast-ampere-engines).
