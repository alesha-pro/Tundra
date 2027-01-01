# Hardware and profiles

[Overview](../../README.md) · [Building](BUILDING.md) · [Benchmarks](BENCHMARKS.md)

The Tundra v0.3.1 Linux package targets `sm_86`. A100 uses `sm_80` and needs a
source build. A compatible CUDA target means the code can be built for
the card. The measured speeds here cover one RTX 3090.

## Ampere targets

| NVIDIA GPU | VRAM per card | Architecture | Starting point |
| --- | --- | --- | --- |
| GeForce RTX 3060 | 12 GB | `sm_86` | Check the 12 GB profiles and budget for a short context. |
| GeForce RTX 3080 / 3080 Ti | 10 or 12 GB / 12 GB | `sm_86` | Use `ampere-first` and check actual free VRAM. |
| GeForce RTX 3090 / 3090 Ti | 24 GB | `sm_86` | Plan for one, two or four cards where the runner supports it. |
| RTX A6000 | 48 GB | `sm_86` | Use `ampere-first`. |
| A100 | 40 or 80 GB | `sm_80` | Use `ampere-80` or `ampere-pair`. |

## Choosing weights

Start with the [model commands](../../README.md#models). Use one folder per pack.

- [Qwen4 FROST](../../docs/FROST.md) uses the standard build. FROST3.5 kept all experts on a 24 GB RTX 3090 with 262,144 INT8 cache positions. FROST4 reached 131,072 with the same placement. Budget system RAM for the shared n-gram table and CPU image encoder.
- [Qwen4 GSQ-RCO](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) and [Qwen4 Unsloth Dynamic](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF) use the standard build. Allow extra disk space for the trunk and pack.
- [Flash-Next](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF) and [Coder](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Coder-Strata-GGUF) use the flash_next build. Put the second shard on fast storage. The [Looped checkpoint](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) goes with the full model.
- [Hy4.1-Flash](https://huggingface.co/alesha-pro/Hy4.1-Flash-Uncensored) supports one, two or four cards. Keep Maya-S and Engram together.
- [Nano MXFP4](https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata) includes Pixtral and MTP. Its SM86 runner ships on both platforms.
- [Muse-Glimmer](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) supports [runtime projection](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction) with the Linux SM86 runner. The Windows ZIP supports standard Glimmer.
- [DeepSeek V4.1](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) uses a separate Engram table. Its runner has no control-vector option.


The Linux Ampere Glimmer runner also accepts three GPUs with tiled weights and Q8 or Q4 chat memory. Its concurrent mode supports one to three cards. Multi-GPU capacity depends on
the runner and weight layout. One card's result does not predict scaling.

## Linux runtime

See [GPU memory budgets and optional RTX 3090 Linux driver mods](../../docs/HARDWARE.md) for the 12 GB and 16 GB tests with capped expert caches on a 24 GB RTX 3090. Physical 12 GB and 16 GB cards were not tested. FROST INT8 decode works with the standard driver.

Use Ubuntu 22.04+ on x86_64, Python 3.10+ with `venv`, a compatible NVIDIA
driver, the CUDA 12.8 runtime and cuBLAS. Install `libssl3` and `libgomp1`
on Ubuntu 22.04 for `libcrypto.so.3` and `libgomp.so.1` respectively.
Check these library names on newer distributions. Keep CUDA libraries
on the loader path. Start with the [install steps](../../README.md#install).

The highest glibc symbol version required by the 11 ELF files is
`GLIBC_2.34`, which is also the packaging ceiling. Newer compatible
glibc versions work. The C++ runtime must also provide `GLIBCXX_3.4.30`
and `CXXABI_1.3.13`. The optional Glimmer frontend has additional
[Python and model dependencies](BUILDING.md#fast-ampere-engines).

## Multiple services

On a Linux host with independent GPU services, leave CPU affinity on automatic unless you have a specific placement requirement. Restricted `taskset`, container and systemd CPU sets remain in force. Measure each worker under simultaneous load. [Deployment details](../../docs/SERVING.md).

## Memory and placement

Budget for weights, the KV cache, prefill workspace, vision tower and
any draft model. Leave room for the driver and display. Shorten context
or use a smaller quant before moving to more cards.

- **Qwen4.** Match the PLE table, trunk and expert profile to the pack.
  Saved sessions must match the active model and layer split.
- **Glimmer.** Automatic placement checks free VRAM after the target,
  draft and cache load. It can fall back to CPU Vision. The tokenizer
  and image processor must match the model.
- **Nano.** Plan for host RAM and CPU threads alongside expert slots in
  VRAM. Automatic placement used CPU Pixtral BF16 on the tested card.
- **DeepSeek-V4.1-Flash.** Use the native `tundra-dsv41` binary. Keep
  hot experts in VRAM and budget for the remaining weights in system RAM.
  Profile the actual request mix before tuning `--vram-experts`.
- **Hy4.1-Flash.** The direct GGUF engine runs it on one, two or four
  cards. `configs/launch.py` writes the profile, and both `tundra` and
  `tundra-hy4` take its `--hy41-direct` arguments. Add `--tp 2` or
  `--tp 4` for more cards. `--offload ram` or `--offload nvme` places
  the Engram table. No speeds are published yet.

## Choosing a profile

[Release profiles](../../configs/ampere-profiles/) cover six families
on one to four RTX 3090 cards, in strict and fast-adaptive modes.
The [candidate matrix](../profiles/) also includes RTX 3060 and Looped
plans. A missing weight hash or validation record means a row is still
experimental. A profile records required behavior, not evidence that
each family has passed the corresponding test.

| Family | Vision | Prompt Cache | Tools | Thinking |
|---|---|---|---|---|
| Qwen4-35B-A3B | Required | Required | Required | Required |
| Mistral 5 Nano / NemoChonk 95B | Required | Required | Required | Required |
| Muse Glimmer 1.5 30B | Required | Required | Required | Required |
| Inkling 2 Mini | Required | Required | Required | Required |
| Hy4.1 Flash | Required | Required | Required | Required |
| DeepSeek V4.1 Flash | Required | Required | Required | Required |

Run the validators from a source checkout.

```sh
python3 configs/ampere-profiles/validate_profiles.py
python3 downstream/profiles/validate.py
```

The validators check the 48 release profiles, 28 matrix entries and
36 overlapping projections. They do not load weights or run inference.
The strict target calls for matching IDs and mean KL below 0.01 against
FP32 on the same weights. [Benchmarks](BENCHMARKS.md) identifies the
reference actually used in each test.

## Inkling 2 Mini builds

| Provider | Choices |
| --- | --- |
| **[alesha-pro](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF)** | IQ3_XXS, IQ3_S, IQ2_S and Q2_K_XL with matching refusal banks |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Weights, DSpark, Vision and vectors](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF) · [Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
