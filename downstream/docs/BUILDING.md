# Building Tundra v0.3.2

[Overview](../../README.md) · [Hardware](HARDWARE.md) · [Benchmarks](BENCHMARKS.md)

Start in a source checkout with a compatible NVIDIA driver, the CUDA 12.8
toolkit, CMake 3.31.10, Ninja and Python 3.10+. Keep Vision enabled. Use
a separate build directory for each architecture and geometry.

| Preset | Native CUDA targets | Choose for |
| --- | --- | --- |
| `ampere-first` or `ampere-86` | `sm_86` | GeForce RTX 30 series or RTX A6000 |
| `ampere-pair` | `sm_86` and `sm_80` | One build for both chip families |
| `ampere-80` | `sm_80` | A100 or CMP 170HX |

The presets build Release binaries with native SASS and the `q4_lite`
geometry. The pair preset selects two architectures, independent of
the number of GPUs installed. Run preset commands from `engine/`.

## Linux x86_64

On Ubuntu 22.04 or newer, install CUDA first. Then run from the repository root.

```sh
sudo apt-get install build-essential git ninja-build python3-venv libssl-dev libgomp1
python3 -m venv .venv
. .venv/bin/activate
python -m pip install cmake==3.31.10 -r terminal/requirements.txt
export CUDAToolkit_ROOT=/usr/local/cuda-12.8
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"
(cd engine && cmake --preset ampere-first && cmake --build --preset ampere-first -j 10)
engine/build/ampere-first/bin/tundra --version
cmake --build engine/build/ampere-first --target SpillGate -j 10
```

Use the same preset name for configure and build. For example, to add
A100 support alongside the RTX targets, run

```sh
(cd engine && cmake --preset ampere-pair && cmake --build --preset ampere-pair -j 10)
```

For A100 alone substitute `ampere-80` in both places. Use the corresponding
directory under `engine/build/` in the examples below.

### Fast Ampere engines

On Linux x86-64, the Ampere presets build both fast runners with the
selected CUDA architectures. The `-sm86` filenames are kept for existing
profiles. Use a C++20 host compiler, OpenMP and OpenSSL development headers.
To omit one runner, pass `-DSTRATA_GLIMMER_SM86=OFF` or
`-DSTRATA_NANO_SM86=OFF` at configure time. Start with a fresh build
directory if an old cache has either option disabled.

For A100 or CMP 170HX, download the Glimmer files shown in the README,
install the frontend dependencies below and run from the repository root.

```sh
(cd engine && cmake --preset ampere-80 && cmake --build --preset ampere-80 -j 10)
cmake --build engine/build/ampere-80 --target SpillGate
python configs/prepare.py glimmer --build engine/build/ampere-80
engine/build/ampere-80/bin/tundra serve --config glimmer.json --plan --output json --specdec dflash2 --cvec models/glimmer/Muse-Glimmer-1.5-30B-refusal-direction.gguf:1.0
```

Check that the plan names `glimmer/sm86/tundra-glimmer-sm86`, the target
GGUF and the DFlash-2 draft. Remove `--plan --output json` to serve.
The optional `--build` selects the directory when several builds exist.
Regenerate an older standard Glimmer profile with the prepare command
to switch to the packed frontend.

Keep `nemochonk/tundra-nano-tp-probe` next to `nemochonk/tundra-nemochonk-sm86`.
This engine reads a Nano safetensors directory. Pixtral BF16 can run on
GPU or CPU. The SM86 runner treats `--expert-profile` as a read-only
input. Avoid passing that text profile to the standard Nano executable.

```sh
engine/build/ampere-first/nemochonk/tundra-nemochonk-sm86 --model models/nano --port 8080
```

Keep `glimmer/sm86/tundra-glimmer-tp-probe` next to `glimmer/sm86/tundra-glimmer-sm86`.
The [SM86 frontend](../../engine/src/glimmer/sm86/README.md) uses its own
protocol. Even with GGUF weights, `--model-dir` needs a `packed-int4/`
subdirectory with the tokenizer, chat template, model and processor
configs. Install `tokenizers` and Jinja2 for text, plus Pillow for images,
PyTorch and matching torchvision (0.27 or newer). Packed vision also
requires `safetensors`. The SM86 image
reader loads `packed-int4/model-00004-of-00004.safetensors` by default.
Use `--mmproj /path/to/mmproj.gguf` to select a Muse-Glimmer 1.5 projector.
Both sources keep decoded weights in memory after the first image.
Only GGUF text targets with `--mmproj` can omit the packed vision shard for
image requests. Both sources support `--vision-device cpu`, `gpu` and `auto`.
The image token limit and the text KV cache are unchanged.

```sh
python engine/src/glimmer/sm86/glimmer_serve.py serve --model-dir models/glimmer \
  --runner engine/build/ampere-first/glimmer/sm86/tundra-glimmer-sm86 \
  --gguf target.gguf --draft-gguf draft.gguf --capacity 8192 --vision-device auto
```

In the archive, use `python glimmer_serve.py` and omit `--runner` to
select the adjacent executable. Replace both GGUF names with matching
weights. Use `--no-draft` instead of `--draft-gguf draft.gguf` for Base.

## Windows x64


Open Developer PowerShell for Visual Studio 2022 with the x64 C++ toolchain.
Select CUDA 12.8 as `CUDA_PATH`. Keep the x64 developer shell open for
the MSVC compiler, the OpenMP redistributable and the symbol tools.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install cmake==3.31.10 ninja -r terminal/requirements.txt
$env:CUDAToolkit_ROOT = $env:CUDA_PATH.Replace("\","/")
Set-Location engine
cmake --preset ampere-first
cmake --build --preset ampere-first -j 10
Set-Location ..
.\engine\build\ampere-first\bin\tundra.cmd --version
```

To check and package the seven default programs, run from the repository root.
Use an unused output directory.

```powershell
python -m pip install -r terminal/requirements-dev.txt
python -m pytest -q tools/ampere_gate downstream
cmake --build engine/build/ampere-first --target SpillGate
python downstream/ci/package.py engine/build/ampere-first --version 0.3.2 --arch 86 --out dist
```

The Windows ZIP includes the CUDA 12 runtime, cuBLAS, cuBLASLt and Microsoft
OpenMP. The machine running it needs an NVIDIA driver, Python and the packages
in requirements.txt. The CUDA toolkit and Visual Studio are build dependencies.
For a paired build, use the ampere-pair preset and `--arch pair`.

Use `tundra-glimmer.exe` with GGUF, DFlash-2 and CPU vision on Windows.
The separate `STRATA_GLIMMER_SM86` runner still requires Linux. Its weight
loader verifies mapped files with OpenSSL. Its tensor parallel probe needs
POSIX process creation, timeout handling and /proc/self/exe.

For the optional Nano safetensors program, add `-DSTRATA_NANO_SM86=ON`
when configuring ampere-first. Build target `strata-nemochonk-sm86` and keep
`tundra-nano-tp-probe.exe` beside `tundra-nemochonk-sm86.exe`. Start with one GPU. The four-GPU peer probe
and CPU affinity code are Linux-only. A kernel benchmark does not establish
full-model throughput or memory requirements.

The packaged executables use `tundra` and `tundra-*`. CMake target
names, component IDs and engine protocol identifiers retain the upstream
spelling. Existing run configs can use either filename. When both exist
in the same folder, the launcher prefers the tundra program.

## Model profiles

Start in the extracted release directory with the [model commands](../../README.md#models).
On Windows use Command Prompt and replace `bin/tundra` with `bin\tundra.cmd`.
The setup command writes a JSON profile with absolute paths. Run it again if you move the folder.
Use a fresh model directory for each quant. Add `--plan` to a serve command to see the launch without loading weights.
Run one server at a time. Stop it with Ctrl+C before changing modes.

### Let the setup wizard choose

Not sure which model fits your card? One command looks at your GPUs, RAM and drive, offers the setups that fit,
downloads the weights together with the image file, writes the profile and starts the server.

```sh
./start.sh                  # Linux
```

```bat
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Press Enter at any question to take the recommended answer, or type `c` to pick the model, quant, KV format, context and cards yourself.
Both scripts pass their options to `configs/wizard.py`, which you can also run directly with Python 3.10 or newer.

- `--plan` shows your hardware and every offer and changes nothing. `--json` prints the same for a script.
- `--yes` takes the recommended offer without questions. `--dry-run` prints each step and runs nothing.
- `--model qwen4` keeps one model (`qwen4`, `glimmer`, `flash`, `hy41`, `inkling`, `nano` or `dsv41`). `--option ID` names one setup from the `--plan` list.
- `--kv-type`, `--context` and `--gpus 0,1` change the KV format, the window and the cards. `--no-serve` stops after the profile is written.
- `--mock-hardware FILE.json` plans for another computer. Examples are in `downstream/ci/wizard/hardware/` of the source tree.

Speeds are quoted from the [benchmarks](BENCHMARKS.md) and the model guides only when that exact setup was measured on that kind of card.
Everything else is marked `estimated / not measured`. Run the install steps first: the wizard uses their `.venv` folder and its `hf` downloader.
The scripts are in the source tree and in packages built from it.

### Qwen4 and Flash-Next

For [FROST](../../docs/FROST.md) on a 24 GB card, start in the extracted `q4_lite` package with `python configs/prepare.py qwen4 --quick-start`. It downloads FROST3.5, uses DFlash-2 and runs the image encoder on the CPU. Add `--frost frost3` or `--frost frost4` to change weights. For a pre-downloaded folder, omit `--quick-start` and run `bin/tundra serve --config qwen4.json` separately. The local pack indexes the existing shard instead of copying the expert weights.

For [Qwen4 GSQ-RCO](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF), setup splits the 40-layer trunk and builds the native pack and tokenizer.
Keep the original GGUF, n-gram table, projector, expert profile and DFlash-2 pack together.
After the Qwen4 GSQ-RCO download, run these commands from the extracted folder in Windows Command Prompt.
Setup rewrites `qwen4.json`, so save any edits first.

```bat
python configs\prepare.py qwen4
bin\tundra.cmd serve --config qwen4.json
```

If the original v0.1.0 ZIP exits with code 2, check `args` in `qwen4.json`.
Add `"--prefill", "auto"` if `--prefill` is missing. To capture the engine output, add
`"log": "qwen4-engine.log"` alongside `"args"`. Run the serve command again without repeating setup.

For a `missing model shard` error, check that `--native` points to the generated
`models/qwen4/trunk40.gguf`. The downloaded `-00001-of-00002.gguf` is input to setup.
Using it directly makes the engine look for the matching second shard. The separate
`ngram` file goes in `--ple-gguf`. The projector belongs in `vision.mmproj`.
The `--model` and `--mmproj` arguments in the Glimmer example below are specific to that runner.

The generated profile uses `"--cvec-mode", "project", "--cvec-dir", "per-layer"`.
With a unit refusal direction, this subtracts `scale * (h dot r) * r` from the residual.
Use scale 1 and layers 1:39 on Qwen4 or 1:47 on [Flash-Next](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF).
Without `--cvec`, no projection is applied. Generic profiles default to additive steering.

For [Unsloth Dynamic](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF) use both shards. This repository has no projector.

```sh
hf download alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF --include "UD-IQ4_XS/*.gguf" --include "qwen4-35b-a3b-cvec-nht.gguf" --local-dir models/ud
python configs/prepare.py ud
bin/tundra serve --config ud.json
bin/tundra serve --config ud.json --cvec models/ud/qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-layers 1:39
```

Use the Linux flash_next archive for Flash-Next. To build a separate package from source
on Windows, run these commands from the repository root in a Visual Studio developer shell
after installing the Windows build dependencies. Extract the resulting ZIP in a new folder.

```sh
cmake -S engine --preset ampere-first -B engine/build/flash_next -DSTRATA_GEOMETRY=flash_next -DAMPERE_LOOPED_FLASH_NEXT=ON -DSTRATA_GLIMMER_SM86=ON -DSTRATA_NANO_SM86=ON
cmake --build engine/build/flash_next -j 4
python downstream/ci/package.py engine/build/flash_next --version 0.3.2 --arch 86 --out dist-flash
```

For [Looped Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), first prepare the full IQ3_S profile from the README.
Keep the JSON beside the safetensors file. The CUDA loader reads it directly.

```sh
hf download alesha-pro/Looped-Qwen3.8-Flash-Next --include "ckpt_final.json" --include "ckpt_final.safetensors" --local-dir models/loop
bin/tundra serve --config flash.json --looped-adapter models/loop/ckpt_final.safetensors
```

For [pruned Coder](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Coder-Strata-GGUF), use the IQ1_M folder and its matching vector.

```sh
hf download alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Coder-Strata-GGUF --include "IQ1_M/*.gguf" --include "mmproj-Qwen3.8-Flash-Next-BF16.gguf" --include "Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf" --local-dir models/coder
python configs/prepare.py coder
bin/tundra serve --config coder.json
bin/tundra serve --config coder.json --cvec models/coder/Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf:1.0 --cvec-layers 1:47
```

### Muse-Glimmer and Nano

The Linux [Glimmer](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) profile uses the SM86 chat completions API at
`http://127.0.0.1:8080/v1/chat/completions`. It reads the tokenizer and template from
`packed-int4/` even for GGUF. It also reads the image encoder there unless
you supply `--mmproj`. Use the supplied vector or the [standalone download](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction).
The layer range is 1:51. The standard Windows runner uses the GGUF projector and has no steering.
For packed INT4, download both packed directories, remove `--gguf` and `--draft-gguf`
and their values from the Linux JSON, and keep `--model-dir`.

[Nano MXFP4](https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata) uses `tundra-nemochonk-sm86` on both platforms.
The NCV1 file uses scale 0.7. The same runner accepts a compatible GGUF bank
on a GGUF model with MTP off. Its layer range is 0:39. For [UD-Q4_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)
with external MTP and Vision use the standard runner without steering.
Download the Tekken tokenizer alongside the GGUF files.

```sh
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*.gguf" --include "mmproj-BF16.gguf" --include "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" --local-dir models/nano-gguf
hf download alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata tekken.json --local-dir models/nano-gguf
python configs/prepare.py nano-gguf
bin/tundra serve --config nano-gguf.json
```

### Hy4.1, Inkling and DeepSeek

For [Hy4.1-Flash](https://huggingface.co/alesha-pro/Hy4.1-Flash-Uncensored) use Maya-S with its Engram scales. Change the first argument to
`configs/launch.py` and the tensor-parallel degree together. Here are both multi-GPU starts
after the README download. The same `--cvec` option works with either GPU count.

```sh
python configs/launch.py 2 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --cvec models/hy41/refusal-directions/Hy4.1-Flash-refusal-direction.gguf:1.0 --tp 2
python configs/launch.py 4 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --cvec models/hy41/refusal-directions/Hy4.1-Flash-refusal-direction.gguf:1.0 --tp 4
```

On [Inkling 2 Mini](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF), use the bank fitted to your quant on one CUDA GPU.
The default scale uses the native bank. For a visit/stream_moe bank,
`--cvec-scale 0.8 --cvec-layers 1:23` after the vector changes the strength and physical layer range.

[DeepSeek V4.1-Flash](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) runs with its Engram sidecar. The executable rejects
`--cvec` on both platforms. Use the standard launch.

## Serve a model with a run config

Use a trusted configuration file with an `exe` matching your binary.
Qwen4 uses the native `tundra` program. The Python launcher lives in `bin/`. Keep its pack, native GGUF, tokenizer, PLE and
draft paths consistent with the weights you downloaded. The standard
Nano GGUF path uses `nemochonk/tundra-nemochonk`. The separate `ncx`
program for NemoChonk .strata packs is outside the presets.

For the Linux archive, install `requirements.txt` at the archive root.
The executables sit at that root, so replace `engine/build/ampere-first/`
with `./` in the paths below. Use `.exe` for Windows executables. The
archive does not include the source-only Ling option.

### Export a tokenizer and write the config

This example uses the standard `tundra-glimmer` with an image projector.
It is independent of the SM86 frontend described above. Check the model
terms and disk space. Install the Hugging Face CLI with
`python -m pip install huggingface_hub` and fetch both files.

```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF --revision 50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1 --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" --local-dir models/glimmer
mkdir models/glimmer/tokenizer
engine/build/ampere-first/tundra-glimmer --export-tokenizer models/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf models/glimmer/tokenizer
```

Save this as `run.json` at the repository root. Keep the working directory
there for the following commands. This example uses CPU Vision to leave
more memory on the card. Use `gpu` if the reader fits.

```json
{
  "exe": "engine/build/ampere-first/tundra-glimmer",
  "cwd": ".",
  "backend": "cuda",
  "arch": "muse-glimmer",
  "model_name": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS",
  "tokenizer": "models/glimmer/tokenizer",
  "args": [
    "--model", "models/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "--ctx", "32768",
    "--mmproj", "models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "--vision-mode", "cpu"
  ],
  "glimmer_mmproj": "models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
  "glimmer_vision_device": "cpu"
}
```

```sh
engine/build/ampere-first/bin/tundra serve --config run.json --host 127.0.0.1 --port 8080 --plan
engine/build/ampere-first/bin/tundra serve --config run.json --host 127.0.0.1 --port 8080
```

On Windows use `.\engine\build\ampere-first\bin\tundra.cmd` with the
same arguments. Wait for the server to be ready, then open
`http://127.0.0.1:8080/` or use `http://127.0.0.1:8080/v1` as the API base.
Stop the foreground server with Ctrl+C. Check old configs first with
`python downstream/compat/check_hf_configs.py run.json`.

## Serving more than one client

Set `--host` and `--port` when preparing a profile or override them when serving. Use `--gpus auto` to choose a supported number of visible cards or `--gpu 1,3` for explicit placement. Each runner has different device limits. See [serving, adapters and Docker](../../docs/SERVING.md) before combining workers, pinned cache archives or adapters.

## Optional settings

The branded `TUNDRA_*` variables map to the engine's `STRATA_*`
settings. If both names are set, the branded value takes precedence.
Keep the existing engine names in run configs.

| Option | Scope | Effect |
| --- | --- | --- |
| `-DSTRATA_WINDOW_MAX_T=64` | CMake | Compile wide Qwen4 kernels in a separate `q4_lite` build. Split sessions also work at the default width. |
| `STRATA_HEAD_IL16=1` | Runtime | Opt into the wide Qwen4 head dispatch. |
| `STRATA_ROUTE_PLAN16=1` | Runtime | Opt into the 16-wide routing plan. |
| `STRATA_INK_VERIFY_IQ=1` | Runtime | Opt into IQ verification for Inkling. |
| `STRATA_INK_GGUF_COMPACT=1` | Runtime | Enable compact CUDA requantization for Inkling GGUF. |

These switches change the work done by the engine. Check output IDs,
memory and speed on your own prompts before adopting them.

## Check a build and import upstream changes

Run `cmake --build engine/build/ampere-first --target SpillGate` to check
the build against the pinned upstream baseline. To check active kernels,
configure with `-DACTIVE_KERNEL_TRACES=/absolute/path/trace.json` and
use traces matched to the binaries. `SpillGateStrict` includes every
upstream object. Without a trace, the compiler report alone cannot
show which kernels ran. See [measurements](BENCHMARKS.md#spillgate-and-cupti).

Strata releases are no longer imported automatically. To read one, add
an `upstream` remote pointing to `https://github.com/Niko1221/Strata.git`
and run `downstream/sync/sync.sh review "$TAG"` with `TAG` set to that
release. It lists what changed and merges nothing. Use `--offline` with
a local tag or a file-only remote. Port a change by hand, then run
`downstream/sync/sync.sh check`. See [Upstream Sync](UPSTREAM-SYNC.md).

## HTTP clients

Check `/health` for service `tundra` and version `0.3.2`. Read
`product_version` in `/props` for the release and `engine_build` for engine
compatibility. New keys start with `sk-tundra-`. Existing configured keys
still work. Send `"tundra_mcp": true` to opt in to server tools on chat
requests. Tool events use `tundra_mcp` and tool images use
`tundra-tool-media:`. Tool diagnostics use `tundra_rejected_tool_calls`
and `tundra_unread_tool_markup`. Update custom Prometheus queries to use
the `tundra:` prefix. Standard vLLM metrics keep their names.
