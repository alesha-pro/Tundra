# Ling-3.2-Air on Ampere

Ling has a dedicated source runner for `.strata` v1.1 models. Build it separately from the seven packaged profiles. It does not use the Qwen4 download command or the FROST format.

## Build and inspect a checkpoint

Run from the repository root on a Linux host with CMake, CUDA and a C++ compiler. This example builds for RTX 30 series.

```sh
cmake -S engine/src/ling32 -B build-ling32 -DLING32_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLING32_VENDORED_ZSTD=ON
cmake --build build-ling32 --target strata-ling32 -j 8
build-ling32/strata-ling32 --info model.strata
build-ling32/strata-ling32 --selfcheck model.strata
```

Inspect the reported model layout and run the self-check before measuring performance. The model combines 35 recurrent attention blocks and seven latent attention blocks. A routed layer selects from 512 experts.

## Generate from token IDs

Use a prompt tokenized for this exact checkpoint. Supply a file of token IDs or pass comma-separated IDs with `--ids`.

```sh
build-ling32/strata-ling32 --model model.strata --tokens ids.txt --gen 64
```

Record the checkpoint, prompt length, GPU model and available host memory with any timing. The [packaged benchmarks](../downstream/docs/BENCHMARKS.md) cover different models. No Ling throughput is inferred from them.
