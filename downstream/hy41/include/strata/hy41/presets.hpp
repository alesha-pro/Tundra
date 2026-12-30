// SPDX-License-Identifier: MIT
#pragma once
#include <map>
#include <string>
#include <string_view>

namespace strata::hy41_flash {
using Settings = std::map<std::string, std::string>;

// Defaults for direct GGUF only. A pack launch, or a legacy EP launch without
// a TP selection, must not inherit the native tensor-parallel placement.
inline Settings tp_defaults(int ranks, std::string_view model, bool vision) {
    struct Row { const char *name, *one, *two, *four; };
    static constexpr Row settings[] = {
        {"STRATA_DF_PDL", "0", nullptr, nullptr},
        {"STRATA_HY41_COMPACT_MLA", "1", "1", "1"},
        {"STRATA_HY41_DFLY_FAST_HEAD", "1", "0", "0"},
        {"STRATA_HY41_DFLY_Q8", "1", "1", "1"},
        {"STRATA_HY41_FUSED_MOE", "1", "1", "1"},
        {"STRATA_HY41_HC_TRANSITION", "1", "1", "1"},
        {"STRATA_HY41_MOE_MMA_MIN", "256", "256", "256"},
        {"STRATA_HY41_MOE_REUSE", "1", "1", "1"},
        {"STRATA_HY41_MOE_TC", "int8", "int8", "int8"},
        {"STRATA_HY41_OFFLOAD_K", "1", "1", nullptr},
        {"STRATA_HY41_ROUTER_FIRST", nullptr, nullptr, "1"},
        {"STRATA_HY41_TP_HEAD", nullptr, "1", "1"},
        {"STRATA_HY4_EP_SEQ_PAR", nullptr, "0", "0"},
        {"STRATA_HY4_EXPERTNET_PREFETCH", nullptr, "0", nullptr},
        {"STRATA_HY4_FLASH_ASYNC_MOE", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_CPU_WORKERS", "24", "24", "24"},
        {"STRATA_HY4_FLASH_DENSE_ARENA", "2", "2", "2"},
        {"STRATA_HY4_FLASH_DFLY_GATE_FORK", nullptr, nullptr, "1"},
        {"STRATA_HY4_FLASH_DFLY_GRAPH", "1", "1", "1"},
        {"STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH", nullptr, "1", "1"},
        {"STRATA_HY4_FLASH_DSA_TIERED", "1", "auto", "auto"},
        {"STRATA_HY4_FLASH_ENGRAM_PREFETCH", "0", nullptr, nullptr},
        {"STRATA_HY4_FLASH_EP", nullptr, "0", "0"},
        {"STRATA_HY4_FLASH_EP_ADAPTIVE", nullptr, "0", "0"},
        {"STRATA_HY4_FLASH_EP_CANONICAL", nullptr, "3", "0"},
        {"STRATA_HY4_FLASH_EP_DMA", nullptr, "2", "5"},
        {"STRATA_HY4_FLASH_EP_DSA_STAGE", nullptr, "1", "1"},
        {"STRATA_HY4_FLASH_EP_HEADS", nullptr, "39", "150255"},
        {"STRATA_HY4_FLASH_EP_INDEXER", nullptr, "1", "1"},
        {"STRATA_HY4_FLASH_EP_LIVE_SLOTS", nullptr, "0", "0"},
        {"STRATA_HY4_FLASH_EP_ORDERED", nullptr, "0", "0"},
        {"STRATA_HY4_FLASH_EP_PREFETCH", nullptr, "1", "1"},
        {"STRATA_HY4_FLASH_EP_ROOT", nullptr, "2", "2"},
        {"STRATA_HY4_FLASH_EP_SLOTS", nullptr, "105,245", "98,138,138,138"},
        {"STRATA_HY4_FLASH_EP_THREADS", nullptr, "24", "24"},
        {"STRATA_HY4_FLASH_EP_UPLOAD", nullptr, "2", "2"},
        {"STRATA_HY4_FLASH_FAST_INDEXER", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_FUSED_GLUE", "1", "1", "1"},
        {"STRATA_HY4_FLASH_FUSED_ROUTER", "1", "1", "1"},
        {"STRATA_HY4_FLASH_GPU_SAMPLE", nullptr, "1", "1"},
        {"STRATA_HY4_FLASH_GRAPHS", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_HEAD_SCREEN", nullptr, "1", "0"},
        {"STRATA_HY4_FLASH_INDEXER_FMT", "f16", nullptr, nullptr},
        {"STRATA_HY4_FLASH_KV", "f16", "q8", "q8"},
        {"STRATA_HY4_FLASH_PERSISTENT_GRAPH", nullptr, "1", "1"},
        {"STRATA_HY4_FLASH_PREFILL_AUTO", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_PREFILL_BORROW", "3", "0", "0"},
        {"STRATA_HY4_FLASH_PREFILL_CHUNK", "512", "512", "1024"},
        {"STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR", "1", "1", "1"},
        {"STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR", nullptr, "0", "0"},
        {"STRATA_HY4_FLASH_PREFILL_LM_R", nullptr, "vram", "vram"},
        {"STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ", "128", nullptr, nullptr},
        {"STRATA_HY4_FLASH_PREFILL_SUPERCHUNK", "57600", "4096", "2048"},
        {"STRATA_HY4_FLASH_SMART_CACHE", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_SMART_CANONICAL", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_SMART_FREEZE", "0", nullptr, nullptr},
        {"STRATA_HY4_FLASH_SMART_MIN_PICKS", "2", nullptr, nullptr},
        {"STRATA_HY4_FLASH_SMART_MOVES", "8", nullptr, nullptr},
        {"STRATA_HY4_FLASH_SMART_PEER_GIB", "0", nullptr, nullptr},
        {"STRATA_HY4_FLASH_SUFFIX", "1", "1", "1"},
        {"STRATA_HY4_FLASH_SWA_RING", "1", "1", "1"},
        {"STRATA_HY4_FLASH_VERIFY_GRAPH_MAX_NT", "8", nullptr, nullptr},
        {"STRATA_HY4_FLASH_WINDOW", "1", nullptr, nullptr},
        {"STRATA_HY4_FLASH_WINDOW_GRAPH", "1", nullptr, nullptr},
    };
    Settings out;
    for (const auto& r : settings) {
        const char* value = ranks == 4 ? r.four : ranks == 2 ? r.two : r.one;
        if (value) out.emplace(r.name, value);
    }
    const bool xs = model.find("Maya-XS") != model.npos;
    const bool gsq = model.find("GSQ-RCO") != model.npos;
    const bool q3 = model.find("Q3_K") != model.npos && model.find("Maya-") == model.npos;
    if (ranks == 2 && xs) {
        // The reduction order must not depend on the requested context.
        out["STRATA_HY4_FLASH_EP_SLOTS"] = "209,303";
        out["STRATA_HY4_FLASH_EP_LIVE_SLOTS"] = "0";
        out["STRATA_HY4_FLASH_KV"] = "f16";
        out["STRATA_HY4_FLASH_DSA_TIERED"] = "1";
        out["STRATA_HY4_FLASH_EP_HEADS"] = "32";
        out["STRATA_HY4_FLASH_HEAD_SCREEN"] = "0";
        out["STRATA_HY41_OFFLOAD_K"] = "0";
        out["STRATA_HY4_FLASH_DSA_VRAM_PAGES"] = "128";
        out["STRATA_HY4_FLASH_PREFILL_SUPERCHUNK"] = "1024";
    }
    if (ranks == 2 && q3) out["STRATA_HY4_FLASH_EP_SLOTS"] = "56,112";
    else if (ranks == 2 && gsq) {
        if (model.find("Q2_K_XL") != model.npos) out["STRATA_HY4_FLASH_EP_SLOTS"] = "72,152";
        else if (model.find("IQ2_S") != model.npos) out["STRATA_HY4_FLASH_EP_SLOTS"] = "96,204";
        else if (model.find("IQ2_XXS") != model.npos) out["STRATA_HY4_FLASH_EP_SLOTS"] = "116,260";
    }
    if (ranks == 4 && q3) {
        out["STRATA_HY4_FLASH_EP_SLOTS"] = vision ? "92,140,140,140" : "96,139,139,138";
        if (vision) {
            out["STRATA_HY41_HC_TRANSITION"] = "2";
            out["STRATA_HY4_FLASH_EP_DMA"] = "6";
            out["STRATA_HY4_FLASH_EP_HEADS"] = "11684591";
            out["STRATA_HY41_DFLY_LOCAL_KV"] = "2";
            out["STRATA_HY4_FLASH_PREFILL_CHUNK"] = "512";
        }
    }
    if (ranks == 4 && !vision) {
        // All five proposal layers on rank zero; lazily fill verifier stripes.
        out["STRATA_HY41_HC_TRANSITION"] = "2";
        out["STRATA_HY4_FLASH_EP_DMA"] = "6";
        out["STRATA_HY4_FLASH_EP_HEADS"] = "129420015";
        out["STRATA_HY41_DFLY_LOCAL_KV"] = "3";
        out["STRATA_HY41_ROUTER_TILE"] = "1";
        out["STRATA_HY4_FLASH_PREFILL_SUPERCHUNK"] = "8192";
    }
    return out;
}
} // namespace strata::hy41_flash
