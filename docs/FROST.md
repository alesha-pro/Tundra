<p align="center"><img src="media/frost.png" width="840" alt="FROST, Ampere-native quantization"></p>

# FROST for Qwen4-35B-A3B

Start with **FROST3.5** for long conversations on a 24 GB RTX 3090. It leaves room for 262,144 tokens with an INT8 cache and all 10,240 experts on the GPU. The image encoder runs on the CPU. On a short writing task, Tundra v0.3.1 generated **239.84 tokens/s** with DFlash-2.

FROST is a family of weights built for Tundra. Qwen4 chooses a small set of expert networks for each token. Those experts take up most of the space, so FROST compresses them more than the parts that every token uses. The smaller models leave more room for conversation history. The largest one stays closest to the reference model in our tests.

## One command after installation

From the extracted **q4_lite** release with the Python environment active and `huggingface_hub` installed, run

```sh
python configs/prepare.py qwen4 --quick-start
```

Open **http://127.0.0.1:8080/**. The command downloads missing files from [the FROST collection](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-FROST-Uncensored-GGUF), prepares a local index, writes `qwen4.json` and starts the server on loopback. It replaces an existing `qwen4.json`, so save any manual edits first. Add `--cvec` for the optional steering vector. Restart without the flag to turn steering off.

| Add to the command | Main shard | Choose it when |
| --- | ---: | --- |
| `--frost frost3.5` (default) | 18.28 GiB | You want a 262,144-token window with an INT8 cache. |
| `--frost frost3` | 17.18 GiB | Other applications need some of the card's memory. |
| `--frost frost4` | 20.46 GiB | Accuracy comes first. Start with a 131,072-token window for all experts on an RTX 3090. |

**Budget for the shared files too.** The main shard sizes exclude the 10.73 GiB n-gram table, which lives in system RAM. Keep the `ngram/` directory and the small files beside the main shard. Allow disk space for the download and about 0.8 GiB per local index. The three profiles can share one n-gram table, image encoder, DFlash-2 pack, expert profile and control vector.

## Already downloaded the weights?

Put the files below in `models/qwen4/`. Download only one first shard unless you want to compare profiles.

```text
Qwen4-35B-A3B-FROST3.5-00001-of-00002.gguf
ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf
mmproj-F16.gguf
dflash2-q4_0-sel4.pack
expert-profile-40x256.bin
qwen4-35b-a3b-cvec-nht.gguf
```

```sh
python configs/prepare.py qwen4
bin/tundra serve --config qwen4.json
```

On Windows use `bin\tundra.cmd`. Preparation creates a second-shard link next to the first one. It needs a writable model directory and support for symbolic links or hard links. It leaves existing conflicting files alone. With several FROST profiles installed, selection prefers 3.5, then 3, then 4. Set `--frost frost4` explicitly if the same directory contains other formats. For a conventional two-file split, keep the matching second shard next to the first.

Use `python configs/prepare.py qwen4 --frost frost4` followed by `bin/tundra serve --config qwen4.json --max-context 131072` to set a shorter window. For optional steering on a prepared profile, append `--cvec models/qwen4/qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-layers 1:39` to the serve command. To disable drafting at preparation time, add `--drafting off`.

## What fits on a 12 or 16 GB card?

Start with FROST3, INT8 KV and CPU Vision. Prepare the model and start a 32K window with

```sh
python configs/prepare.py qwen4 --frost frost3
bin/tundra serve --config qwen4.json --max-context 32768
```

On a 16 GB card, try `--max-context 131072` if you need more history. Leave `--expert-cache` on `auto` for everyday use. The server keeps frequently used experts on the GPU and reads missing weights from pinned system RAM over PCIe. Leave DFlash-2 and prefill borrowing enabled. Allow enough free system RAM for the expert weights and n-gram table.

### Tundra v0.3.1 with a capped expert cache

We limited the number of GPU experts on one 24 GB RTX 3090 at 300 W. **We did not test physical 12 GB or 16 GB cards.** GPU memory bandwidth and PCIe speed affect both tests. Our peak limits were 11,600 and 15,500 MiB. NVML sampled the whole card every 10 ms. Peaks are rounded up.

Each pair shows the first timed run and the median of three runs in tokens/s. After an eight-token warmup, we repeated a 30-token question about CPU caches with 64 greedy output tokens. DFlash-2 used a window of eight tokens. Each process kept its adaptive expert cache between requests, with prefix reuse disabled. A repeated question can be faster than a new one. The 24 GB writing task below uses a different prompt.

| Profile | Budget | INT8 KV | GPU experts | Plain, first / median | DFlash-2, first / median | Peak MiB, plain / draft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FROST3 | 12 GB | 32K | 4,544 | 108.44 / 115.27 | 126.08 / 150.98 | 10,940 / 11,440 |
| FROST3.5 | 12 GB | 32K | 4,224 | 104.95 / 110.25 | 141.69 / 168.51 | 10,956 / 11,456 |
| FROST3 | 16 GB | 32K | 7,296 | 138.26 / 154.96 | 183.64 / 218.88 | 14,834 / 15,334 |
| FROST3.5 | 16 GB | 32K | 6,784 | 133.50 / 152.06 | 209.49 / 271.88 | 14,858 / 15,358 |
| FROST3 | 16 GB | 128K | 6,480 | 130.43 / 150.55 | 167.28 / 208.13 | 14,824 / 15,324 |
| FROST3.5 | 16 GB | 128K | 6,016 | 125.96 / 145.09 | 192.42 / 243.90 | 14,832 / 15,332 |

On the same capped RTX 3090 we followed each answer with 2,048 and 8,192 invoice tokens. These rates are medians in tokens/s with eight output tokens per request.

| Profile | KV | GPU experts | Plain 2K / 8K | DFlash-2 2K / 8K |
| --- | ---: | ---: | ---: | ---: |
| FROST3 | 32K | 4,544 | 2,276.82 / 5,930.22 | 2,269.50 / 5,913.52 |
| FROST3.5 | 32K | 4,224 | 2,051.28 / 5,911.39 | 2,028.73 / 5,836.00 |
| FROST3 | 32K | 7,296 | 3,502.65 / 5,986.55 | 3,482.40 / 5,950.46 |
| FROST3.5 | 32K | 6,784 | 3,001.17 / 5,939.68 | 2,989.34 / 5,906.27 |
| FROST3 | 128K | 6,480 | 3,041.28 / 5,981.75 | 2,993.28 / 5,935.80 |
| FROST3.5 | 128K | 6,016 | 2,648.73 / 5,952.62 | 2,587.17 / 5,857.29 |

Across all six placements, plain and drafted generation matched on every timed greedy token (1,440 IDs, including the prompt tests). The runner reported zero CPU expert rows in both modes. This compares the same weights and placement each time. Changing the placement can change the answer.

## How much fits on one RTX 3090?

The numbers below are **tokens / peak VRAM in MiB**. In an earlier capacity test, we increased windows in 32,768-token increments up to 262,144. Each run used one RTX 3090, DFlash-2 and CPU Vision with 10,240 experts resident at load and decode. Prefill can borrow expert memory temporarily.

| Profile | INT8 | FP16 | INT8 keys, 4-bit values |
| --- | ---: | ---: | ---: |
| FROST3 | 262,144 / 22,377 | 229,376 / 24,169 | 262,144 / 21,777 |
| FROST3.5 | 262,144 / 23,553 | 163,840 / 23,915 | 262,144 / 22,901 |
| FROST4 | 131,072 / 24,285 | 65,536 / 24,145 | 163,840 / 24,289 |

The test filled each window to within 256 tokens, then generated 64 tokens without a cached prefix. These are the largest passing points on that grid. A display or another process can reduce the space available. The CPU image encoder added **0 MiB** across 14 image runs and took a median 1.15 seconds per image after startup. Image tokens still occupy context.

### A longer window with FROST4

Keep the experts on the card and let older chat memory spill into system RAM. In the `args` array of `qwen4.json`, set `--max-context` to `262144`, `--kv` to `int8` and `--expert-cache` to `10240`. Add `"--kv-resident", "98304", "--vram-reserve-mib", "512"`. Avoid repeating a flag already present. Start with `bin/tundra serve --config qwen4.json`. This is a measured configuration for an idle 24 GB card. Keep the automatic cache setting if other applications share the card.

One v0.3.1 run read 261,888 tokens at **5,284.03 tokens/s**, then generated 64 tokens at **196.56 tokens/s** with DFlash-2. Peak VRAM was 24,111 MiB. This prompt repeated a ledger passage. Other texts can require more transfers.

## What the scores mean

We replayed the same text through each model and measured how far its next-token predictions moved from a common reference. Smaller numbers are better. The last two columns count changes in the most likely token when the reference strongly preferred one answer. These scores measure individual tokens. They do not grade whole answers.

| Set | Weights | Mean distance | Worst 1% mean | Strong disagreements | Reference at least 90% sure |
| --- | --- | ---: | ---: | ---: | ---: |
| 48 prompts | FROST4 | 0.03309 | 0.42594 | 94 | 9 |
| 48 prompts | UD-IQ4_XS | 0.03637 | 0.47606 | 125 | 12 |
| 32 held-out prompts | FROST4 | 0.03101 | 0.39682 | 17 | 0 |
| 32 held-out prompts | UD-IQ4_XS | 0.03342 | 0.44548 | 22 | 2 |

We measured total variation over 24,249 main and 7,738 held-out positions. A strong disagreement means the reference favored its best token over the runner-up by a factor of at least e. The 90% column uses the reference probability. FROST4 here is the four-bit file distributed with this release.

## How quickly does it answer?

The v0.3.1 Linux release ran on one 24 GB RTX 3090 at 300 W with all 10,240 experts resident, a 32,768-token INT8 cache and the n-gram table in system RAM. Rates are medians of three runs in tokens/s after a 16-token warmup. We asked for a 128-token explanation of database recovery. Generation excludes prompt time. Temperature was zero unless marked 0.8 (top-p 0.8, top-k 20). Tokens per step include the target token.

| Weights | Plain 8K prefill | Plain | DFlash-2 | DFlash-2 at 0.8 | Tokens/step at 0 / 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FROST3 | 6,113.43 | 176.89 | 238.98 | 237.08 | 2.21 / 2.21 |
| FROST3.5 | 6,140.93 | 177.58 | 239.84 | 232.26 | 2.17 / 2.17 |
| FROST4 | 6,019.10 | 173.09 | 187.46 | 208.91 | 1.71 / 1.94 |
| UD-IQ4_XS | 5,953.49 | 182.54 | 214.19 | 206.85 | 1.94 / 1.86 |

The prompt tests used 2,048 or 8,192 tokens without prefix reuse. Wall speed includes prompt time on the writing task at temperature zero. NVML sampled peak memory every 10 ms over each process.

| Weights | Plain 2K / 8K | DFlash-2 2K / 8K | Wall, plain / draft | Peak MiB, plain / draft |
| --- | ---: | ---: | ---: | ---: |
| FROST3 | 4,649.26 / 6,113.43 | 4,477.48 / 6,034.62 | 162.76 / 213.28 | 19,391 / 19,793 |
| FROST3.5 | 4,585.76 / 6,140.93 | 4,413.79 / 6,035.96 | 163.25 / 213.25 | 20,513 / 20,897 |
| FROST4 | 4,390.14 / 6,019.10 | 4,221.81 / 5,938.81 | 159.18 / 170.98 | 22,761 / 23,145 |
| UD-IQ4_XS | 4,235.78 / 5,953.49 | 4,093.54 / 5,870.30 | 163.04 / 187.46 | 21,337 / 21,729 |

All 1,920 timed greedy output IDs matched between plain and drafted runs at the same placement. Draft acceptance varies with the text.

## Format and execution

Tundra reads standard GGUF containers with two additional tensor types. Use a reader with explicit FROST support. The shared layers use Q8_0. Each routed expert block covers 128 weights in 16 groups of eight. The sign bit of the half-precision block scale picks one of two codebook banks. The GGUF stores codebooks under `tundra.frost.*`.

| Type | Bytes per block | Bits per weight | Encoding |
| --- | ---: | ---: | --- |
| FROST3 (160) | 60 | 3.75 | 5-bit table index per group and 3-bit values |
| FROST4 (161) | 74 | 4.625 | 4-bit table index per group and signed 4-bit values |

FROST3.5 uses type 160 for gate and up projections and type 161 for down projections, about 4.04 bits per routed weight. The converter is `tools/tundra_quantize_frost.py` in the source tree. Downloaded files need no conversion.

In v0.3.1, large prompt batches reuse one decoded weight fragment across four groups of eight rows (M=32). Smaller batches keep the 8- and 16-row paths. When verifying several draft tokens, the 3-bit and 4-bit gate and up projections unpack four codebook selectors together. On SM86 the FROST kernels used at most 64 registers per thread with zero spills.

When only some experts fit, the server uses the bundled ranking to distribute cache slots across layers. If the transfer buffer fills, the GPU can read remaining expert weights directly from mapped, pinned system RAM. Those reads count as PCIe traffic. The server preserves custom rankings and explicit CPU or PCIe settings. Set `STRATA_QWEN4_STRP_PROFILE=0` to keep a uniform profile.

## Technical references

- [MultiFloat and BSMF](https://github.com/srose69/mf) inspired the exploration of low-precision number formats for Ampere.
- [OptiQ](https://github.com/srose69/optiq) provided the quality evaluation methodology, including full-vocabulary TV, CVaR, LDD and confident flips.

Tundra's FROST format, kernels and evaluation tools are independent clean-room MIT implementations. Neither reference project supplies code to Tundra.

<p align="center"><b>FROST + Tundra = 💙</b><br>For everyone making room for one more conversation on a card they already own.</p>
