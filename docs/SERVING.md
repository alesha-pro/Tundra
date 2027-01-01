# Serving Tundra on Ampere

## Choose a launch shape

Start with one local endpoint. A profile records paths and device selection. The command line can override the saved host, port and devices for one launch.

```sh
python configs/prepare.py qwen4 --gpu 0 --host 127.0.0.1 --port 8080
bin/tundra serve --config qwen4.json
```

Check `/health` and `/v1/models`. Send chat to `/v1/chat/completions`. For a LAN deployment, use `--host 0.0.0.0` only after configuring network access controls. The dedicated Glimmer service binds to loopback.

- **A model larger than one card.** On Qwen4, `python configs/prepare.py qwen4 --gpus 2` records a layer split. Use `--gpu 1,3` to select cards explicitly. A runner's native tensor parallel mode divides work inside each layer and has its own model-specific limits.
- **Several independent chats.** Start with `--parallel 2` on a runner with batch slots. Each slot needs its own working memory. Check actual capacity before increasing the count.
- **Multiple copies.** A configuration with `"gpu": [0,1,2,3]` and `"replicas": 2` groups the cards into two independent workers. The router considers available slots, cached prefixes and the estimated time to the first token. For mixed groups on supported engines, `--split mixed` pairs cards in order and leaves an odd card alone.
- **Independent PCIe servers.** On Linux, automatic thread placement separates workers that would otherwise compete for the same CPU core. Explicit CPU placement and restricted affinity masks still apply. Check the service's allowed CPUs before changing `taskset`, container or systemd limits.

In a two-process test, one worker with 8,250 expert slots improved from 145.3 to 263.1 generated tokens/s and from 1,524 to 2,930 prompt tokens/s. Its measured host scheduling wait dropped from 2,743.1 to 1.4 ms per request. These are contention results for simultaneous servers.

## Cache, images and clients

Keep prefix caching on for repeated turns. On engines with a conversation archive, `--kv-archive-gb 4` sets a 4 GiB pinned host-memory budget per engine. Budget separately for host weights and n-gram tables. The archive holds reusable conversation state. Streaming a live context uses a separate `--kv-resident` setting on Qwen4.

The [FROST setup](FROST.md) sets `vision.gpu` to `false` and uses `mmproj-F16.gguf` on the CPU. For supported GPU projectors, `--vision-mode on-demand` keeps the projector in pinned RAM and releases device memory after encoding. Leave space for the temporary GPU peak.

Anthropic streaming clients receive ping events during long waits, tool identifiers use the `toolu_` prefix, and failed tool results retain their error status. For a supported chat template, `--agent-template on` enables the reasoning effort controls and puts changing clock information after the stable prefix.

## LoRA adapters

Load a matching GGUF adapter at startup. Start with one GPU. A scale of 0 disables the adapter's contribution. A scale of 1 uses its trained strength.

```sh
bin/tundra serve --config qwen4.json --lora adapters/domain.gguf:0.75
```

Qwen4 and Flash-Next support dense and routed-expert adapters. On Qwen4 FROST packs, only dense and shared-expert adapters are currently supported; routed-expert adapters require standard GGUF/IQ expert layouts. Hy4.1-Flash and Muse-Glimmer support compatible dense projections. Mistral 5 Nano and DeepSeek V4.1 add adapter loading on their supported runners. Check target tensor names, shapes and base weights before loading. Use a single device with active adapters. Inkling does not accept this flag.

If the running worker advertises `lora_dynamic_scales=1`, include `"lora_scales": [0.5]` in a chat request for a single loaded adapter. For several adapters, provide one scale per adapter in load order or use an object such as `"lora_scales": {"0": 0.5}`. Omitted object entries keep their startup values. Use finite numbers. Only workers with compatible adapter order and defaults can share these requests. A request changes strengths for that generation only.

## Docker and upgrades

From a source checkout on Linux, install Docker Compose and NVIDIA Container Toolkit. Place weights under `packaging/docker/models/<profile>/`. Make `models/` and `config/` writable by container UID 10001. The image build downloads the matching published Linux release.

```sh
cd packaging/docker
docker compose build
docker compose run --rm tundra-prepare
docker compose up -d
```

Set `TUNDRA_PROFILE` to choose a model. Set `TUNDRA_GEOMETRY=flash_next` for Flash-Next. A CPU-only archive smoke test checks extraction, libraries and launcher startup without loading a model. Real inference requires GPU access.

For an extracted installation, use `bin/tundra update --check` before updating. Stable is the default channel. The rolling nightly builds both Linux variants and checks each archive in Docker. See the [channel and rollback guide](UPDATING.md). For containers, rebuild with the desired image version.
