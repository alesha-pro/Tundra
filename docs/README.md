# Tundra Documentation

Start with [installation](../README.md#install), then choose a model guide for weights, launch commands and measured performance.

## Start here for 0.3.1

- [FROST on an RTX 3090](FROST.md) covers setup, the three weight options, context memory and accuracy.
- [GPU memory and optional Linux driver changes](HARDWARE.md) covers 12 GB, 16 GB and 24 GB budgets.
- [Serving](SERVING.md) covers adapters, CPU placement, multiple GPUs, Docker and client compatibility.
- [Release highlights](../CHANGELOG.md) and [updates and rollback](UPDATING.md).

## Model Guides

- [Qwen4-35B-A3B](models/qwen4-35b-a3b.md)
- [Muse-Glimmer 1.5 30B](models/muse-glimmer-1.5-30b.md)
- [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md)
- [Ling-3.2-Air, source build](LING.md)
- [Hy4.1-Flash](models/hy4.1-flash.md)
- [Inkling 2 Mini](models/inkling-2-mini.md)
- [Mistral 5 Nano 95B](models/mistral-5-nano-95b.md)
- [DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md)

## Research & Shipped Techniques

[Research in Tundra](RESEARCH.md) explains which models support each technique, how to enable it and what the tests measured.

## Architecture & Internals

- [Modular architecture](MODULAR_ARCHITECTURE.md)
- [Ampere kernel attribution](AMPERE_HARVEST_ATTRIBUTION.md)
- [Images in MCP](MCP_IMAGES.md)

## Building, Hardware & Benchmarks

- [Build from source](../downstream/docs/BUILDING.md)
- [Check hardware support](../downstream/docs/HARDWARE.md)
- [Compare benchmark results](../downstream/docs/BENCHMARKS.md)
