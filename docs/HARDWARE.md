# Choosing a GPU for Qwen4 FROST

Use the standard Linux `q4_lite` archive for an RTX 30 series card. Keep the n-gram table in system RAM, use INT8 chat memory and run the image encoder on the CPU. For everyday use, leave the expert cache on `auto`.

| VRAM budget | Starting point | Context |
| --- | --- | --- |
| 12 GB | FROST3 or FROST3.5 with frequently used experts on the GPU | 32,768 |
| 16 GB | FROST3 or FROST3.5 with fewer resident experts for longer chats | 32,768 or 131,072 |
| 24 GB | FROST3 or FROST3.5 with all 10,240 experts on the GPU | 262,144 |
| 24 GB | FROST4 with all experts on the GPU | 131,072, or 262,144 with part of the INT8 cache in RAM |

We tested the 12 GB and 16 GB budgets by capping the number of resident experts on a 24 GB RTX 3090. We did not test physical 12 GB or 16 GB cards. GPU memory bandwidth and the PCIe link both affect speed. See [FROST measurements and settings](FROST.md) for the exact limits and results.

## Recommended RTX 3090 Linux driver mods

FROST INT8 decode works with the standard NVIDIA driver. Both Linux mods below are optional third-party projects. Check compatibility with your kernel and driver first.

- [gpu-unlock](https://github.com/Zagitta/gpu-unlock) targets FP16 and BF16 Tensor Core operations with FP32 accumulation. Any prompt processing benefit depends on the kernels your model uses.
- [Patched NVIDIA open GPU kernel modules](https://github.com/aikitoria/open-gpu-kernel-modules) enable direct GPU-to-GPU transfers over PCIe (P2P) on compatible multi-card systems. A single GPU does not use peer-to-peer transfers.

See [Hardware and profiles](../downstream/docs/HARDWARE.md) for other GPUs and runtime requirements. The single-card tests did not compare drivers.
