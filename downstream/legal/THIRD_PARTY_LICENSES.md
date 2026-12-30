# {{BRAND_NAME}} third-party materials

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 Alexey Fateev (alesha-pro)

This index accompanies the full texts. Ship the applicable originals in
source archives, binary packages and containers. Paths start at the repository root.

| Component | Terms | Text or credit |
|---|---|---|
| Strata 0.2.43 | MIT | LICENSE, Niko1221 and the Strata contributors |
| Project Maya, DS4 and Inkling portions | MIT | third_party/project-maya/LICENSE, third_party/project-maya/NOTICE.md and docs/AMPERE_HARVEST_ATTRIBUTION.md |
| Glimmer SM86 and nlohmann/json | MIT | engine/src/glimmer/sm86/LICENSE and engine/src/glimmer/sm86/third_party/nlohmann/LICENSE.MIT |
| ggml | MIT | engine/third_party/ggml/LICENSE and engine/third_party/strata-ggml/LICENSE |
| gguf-py and converter | MIT | engine/third_party/strata-gguf-py/LICENSE and engine/third_party/strata-gguf-py/converter/LICENSE |
| stb | MIT or public domain | engine/third_party/stb/LICENSE |
| zstd decoder | BSD-3-Clause | engine/third_party/zstd-dec/LICENSE |
| sFNX | MIT | engine/third_party/sfnx/LICENSE and engine/third_party/sfnx/NOTICE.md |
| gufo | MIT | engine/third_party/gufo/NOTICE.md, source headers and engine/src/glimmer/hip/LICENSE.gufo |
| libstrix | MIT | engine/third_party/libstrix/NOTICE.md |
| SYCL dpct | Apache-2.0 WITH LLVM-exception | engine/sycl/include/dpct/LICENSE.TXT |
| Basalt design credits | MIT | engine/src/nemochonk/NOTICE.md |
| DFlash 2 code | MIT | notices/DFLASH2-TJM8874-MIT.txt |
| QEngine methods and ported code | MIT | notices/QENGINE-BPX03-MIT.txt, Krzysztof Jagus |
| ODS setup design | Apache-2.0 | notices/ODS-OSMANTIC-APACHE-2.0.txt, Osmantic |
| Experimental speed projection | Qwen Community License 1.0 | terminal/data/experimental-speed-projection/README.md (origin and terms) |
| Tuned weights | Apache-2.0 | terminal/data/dflash2-tuned/LICENSE and terminal/data/dflash2-tuned/NOTICE.md |
| Inkling and Qwen assets | Apache-2.0 | notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt and notices/QWEN4-35B-A3B-APACHE-2.0.txt |
| KaTeX | MIT | terminal/serve/web/vendor/katex/LICENSE |
| Outfit | OFL-1.1 | terminal/serve/web/fonts/OFL.txt |
| LobeHub icons | MIT | docs/media/models/LICENSE |

Check the final package for extra runtime dependencies, model files and
platform notices under tools/packaging. This list does not relicense them.

## Windows CUDA package

The following unmodified runtime libraries remain under their own licenses.
The MIT grant for the application does not cover them.

- NVIDIA Corporation, CUDA Toolkit 12.8.1 runtime (cudart64_12.dll) and
  cuBLAS (cublas64_12.dll and cublasLt64_12.dll). For use only with this
  application. See the [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html),
  distribution requirements and Attachment A.
- Microsoft Corporation, Visual C++ 2022 x64 OpenMP runtime (VCOMP140.DLL).
  Redistribution with the application requires a valid Visual Studio license
  and compliance with its Distributable Code terms. See the
  [Visual Studio 2022 redistribution list](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution).
