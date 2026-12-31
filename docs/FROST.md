<p align="center"><img src="media/frost.png" width="840" alt="FROST, Ampere-native quantization"></p>

# FROST for Qwen4-35B-A3B

Want a long conversation, an image and a fast answer on the same 24 GB card? Start with **FROST3.5**. One RTX 3090 read 261,888 tokens and generated at 189.6 tokens/s with all 10,240 experts on the card during decode. The image encoder ran on the CPU. The Linux release reached 238.2 tokens/s with this profile on a short writing task.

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

## How much fits on one RTX 3090?

The numbers below are **tokens / peak VRAM in MiB**. We tested windows in 32,768-token increments up to 262,144. Each run used one RTX 3090, DFlash-2 and CPU Vision with 10,240 experts resident at load and decode. Prefill can borrow expert memory temporarily.

| Profile | INT8 | FP16 | INT8 keys, 4-bit values |
| --- | ---: | ---: | ---: |
| FROST3 | 262,144 / 22,377 | 229,376 / 24,169 | 262,144 / 21,777 |
| FROST3.5 | 262,144 / 23,553 | 163,840 / 23,915 | 262,144 / 22,901 |
| FROST4 | 131,072 / 24,285 | 65,536 / 24,145 | 163,840 / 24,289 |

The test filled each window to within 256 tokens, then generated 64 tokens without a cached prefix. FROST4 with INT8 generated at **207.7 tokens/s** after a 130,816-token prompt. These are the largest passing points on that grid. A display or another process can reduce the space available. The CPU image encoder added **0 MiB** across 14 image runs and took a median 1.15 seconds per image after startup. Image tokens still occupy context.

### A longer window with FROST4

Keep the experts on the card and let older chat memory spill into system RAM. In the `args` array of `qwen4.json`, set `--max-context` to `262144`, `--kv` to `int8` and `--expert-cache` to `10240`. Add `"--kv-resident", "98304", "--vram-reserve-mib", "512"`. Avoid repeating a flag already present. Start with `bin/tundra serve --config qwen4.json`. This is a measured configuration for an idle 24 GB card. Keep the automatic cache setting if other applications share the card.

One release run read 261,888 tokens at 5,012 tokens/s, then generated 64 tokens at **195.6 tokens/s** with DFlash-2. Peak VRAM was 24,111 MiB. The runner kept 990 MiB of KV data on the card and reserved 2.58 GiB in pinned RAM. The cache hit rate was 83.6% on that repeated-text example. Other texts can require more transfers.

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

The Linux release ran on a single RTX 3090 at 300 W with a 32,768-token INT8 cache. Each number is the median of three runs in tokens per second. We timed prompt processing with drafting off, then asked for a 128-token explanation of database recovery with and without DFlash-2. Generation speeds exclude prompt time.

| Weights | Read 2,048 | Read 8,192 | Generate | DFlash-2 | DFlash-2 at temperature 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FROST3 | 4,294 | 5,757 | 176.7 | 237.5 | 235.5 |
| FROST3.5 | 4,207 | 5,731 | 176.6 | 238.2 | 230.4 |
| FROST4 | 4,060 | 5,671 | 172.3 | 186.6 | 207.5 |
| UD-IQ4_XS | 4,014 | 5,850 | 180.8 | 213.3 | 206.3 |

UD-IQ4_XS led with drafting off on this prompt. FROST3.5 accepted more draft tokens per step and finished fastest at temperature zero. FROST4 traded speed for fewer confident disagreements. For every profile the greedy output matched with drafting on and off. Draft acceptance varies with the text.

## Format and execution

Tundra reads standard GGUF containers with two additional tensor types. Use a reader with explicit FROST support. The shared layers use Q8_0. Each routed expert block covers 128 weights in 16 groups of eight. The sign bit of the half-precision block scale picks one of two codebook banks. The GGUF stores codebooks under `tundra.frost.*`.

| Type | Bytes per block | Bits per weight | Encoding |
| --- | ---: | ---: | --- |
| FROST3 (160) | 60 | 3.75 | 5-bit table index per group and 3-bit values |
| FROST4 (161) | 74 | 4.625 | 4-bit table index per group and signed 4-bit values |

FROST3.5 uses type 160 for gate and up projections and type 161 for down projections, about 4.04 bits per routed weight. Ampere kernels decode these tables in shared memory and use K32 integer matrix instructions. A 16-row prompt tile reuses the same weights twice. The measured SM86 kernels used at most 64 registers per thread with zero spills. The converter is `tools/tundra_quantize_frost.py` in the source tree. Downloaded files need no conversion.

## Technical references

- [MultiFloat and BSMF](https://github.com/srose69/mf) inspired the exploration of low-precision number formats for Ampere.
- [OptiQ](https://github.com/srose69/optiq) provided the quality evaluation methodology, including full-vocabulary TV, CVaR, LDD and confident flips.

Tundra's FROST format, kernels and evaluation tools are independent clean-room MIT implementations. Neither reference project supplies code to Tundra.

<p align="center"><b>FROST + Tundra = 💙</b><br>For everyone making room for one more conversation on a card they already own.</p>
