// Standalone CLI entry point for strata-hy4 (Hy4.1-Flash unified NVIDIA CUDA + CPU GGUF engine).
#include "strata/hy4flash_gguf/engine.hpp"
#include "../../include/strata/platform/product.hpp"   // the product name and release number --version prints
#ifdef TUNDRA_HAVE_MODULAR_HY41
#include "tundra/core/adapter_registry.hpp"
TUNDRA_USE_ADAPTER(hy41)
#endif

#include <cstdio>
#include <cstring>

#ifndef STRATA_ENGINE_VERSION
#define STRATA_ENGINE_VERSION "0.1.95"
#endif

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0) {
            std::printf(TUNDRA_PRODUCT "-hy4 %s\n", TUNDRA_PRODUCT_VERSION);
            return 0;
        }
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("usage: strata-hy4 --native MODEL.gguf [--pack PACK_DIR | --hy41-direct] [--context N] [--expert-vram GIB] [--vision-shard MMPROJ.gguf] [--vision-mode cpu|gpu] [--draft dfly2.1 --draft-model DFLY.gguf] [--serve]\n");
#ifdef TUNDRA_HAVE_HY41
            std::printf("  direct GGUF: [--parallel tp|ep] [--tp 1|2|4] [--ep 1|2|4] [--offload vram|ram|nvme]\n"
                        "  [--kv-type FMT | --kv FMT] auto (preset), fp16, bf16, fp8, q8, q4; TUNDRA_KV_TYPE or STRATA_KV_TYPE\n"
                        "  Explicit q8/int8 stores latent and RoPE in 592 B/layer; TP auto may use legacy Q8_0 + F16 RoPE\n"
                        "  (672 B/layer). Only the legacy layout uses fused peer attention; other layouts use local MLA.\n"
                        "  [--specdec auto|dfly|mtp|off] [--expert-profile FILE] [--cvec FILE[:SCALE] [--cvec-scale N] [--cvec-layers FIRST:LAST]]...\n"
                        "  [--lora FILE[:SCALE]]... [--no-vision] [--no-prompt-cache] [--no-tools] [--no-thinking]\n");
#endif
            return 0;
        }
    }
#ifdef TUNDRA_HAVE_HY41
    bool pack = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--hy41-direct")) return strata::hy41_flash::run(argc, argv);
        if (!std::strcmp(argv[i], "--pack")) pack = true;
    }
    if (!pack) return strata::hy41_flash::run(argc, argv);
#endif
    return strata::hy4_flash::run(argc, argv);
}
