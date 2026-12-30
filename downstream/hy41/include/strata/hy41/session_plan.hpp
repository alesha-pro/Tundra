// SPDX-License-Identifier: MIT
#pragma once
#include "tundra/core/execution_config.hpp"
#include "strata/hy41/presets.hpp"
#include "strata/hy41/companions.hpp"
#include "strata/hy41/kv_format.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace strata::hy41_flash {
// Translate a resolved modular request once, outside the inference loop.
struct SessionPlan {
    int context;
    std::vector<std::string> args;
    Settings settings;
    static int parse_context(std::string_view s) {
        int n = 0;
        const auto end = s.data() + s.size();
        const auto r = std::from_chars(s.data(), end, n);
        if (r.ec != std::errc{} || r.ptr != end || n < 64 || n > 262144)
            throw std::invalid_argument("Hy4.1 context must be 64..262144");
        return n;
    }
    template<class Config> static int context_of(const Config& cfg) {
        if constexpr (requires { cfg.max_context; })
            if (cfg.max_context) return parse_context(std::to_string(cfg.max_context));
        if (auto* s = launch_env("MAX_CONTEXT")) return parse_context(s);
        return 262144;
    }
    explicit SessionPlan(const tundra::core::ExecutionConfig& config, int ranks, int requested_context = 0,
                         std::optional<KvFormat> kv = std::nullopt)
        : context(requested_context ? parse_context(std::to_string(requested_context)) : context_of(config)) {
        using namespace tundra::core;
        if (config.model_path.empty()) throw std::invalid_argument("Hy4.1 needs a GGUF file");
        if (ranks != 1 && ranks != 2 && ranks != 4) throw std::invalid_argument("Hy4.1 needs 1, 2 or 4 ranks");
        if (config.parallel_mode == ParallelMode::Hybrid || (config.tp_degree > 1 && config.ep_degree > 1))
            throw std::invalid_argument("Hy4.1 does not support --parallel hybrid; choose TP or EP");
        if (!config.expert_predictor_path.empty())
            throw std::invalid_argument("Hy4.1 --expert-predictor is not connected to the native expert cache");
        if (config.specdec_max_draft < 0 || config.specdec_max_draft > 7)
            throw std::invalid_argument("Hy4.1 supports at most seven draft tokens");
        for (const auto& l : config.lora_adapters) {
            if (l.path.empty() || !std::isfinite(l.scale))
                throw std::invalid_argument("Hy4.1 --lora requires a file path and finite scale");
            if (ranks > 1 && l.scale != 0.0f)
                throw std::invalid_argument("Hy4.1 multi-GPU TP/EP does not support active --lora yet (Phase 2C)");
        }
        const bool vision = config.defaults.vision && !config.vision_path.empty();
        const bool ep = config.parallel_mode == ParallelMode::EP && ranks > 1;
        const int tp = ep ? 1 : ranks;
        args = {"hy41", "--serve", "--hy41-direct", "--native", config.model_path, "--context",
                std::to_string(context), "--tp", std::to_string(tp)};
        auto option = [&](const char* key, std::string value) {
            args.emplace_back(key);
            args.push_back(std::move(value));
        };
        settings = tp_defaults(ranks, config.model_path, vision);
        if (!kv) kv = kv_type_env();
        if (kv) settings["STRATA_KV_TYPE"] = kv_format_name(*kv);
        if (ep) {
            settings.erase("STRATA_HY4_FLASH_EP_SLOTS");
            settings["STRATA_TP"] = "1";
            settings["STRATA_HY4_FLASH_EP_HEADS"] = "32";
            settings["STRATA_HY4_FLASH_EP_ROOT"] = "5";
            settings["STRATA_HY4_FLASH_EP_DMA"] = "2";
        }
        settings["STRATA_HY4_FLASH_EP"] = ep ? std::to_string(ranks) : "0";
        if (ranks == 1) option("--expert-vram", vision ? "9.5" : "17");
        if (vision) option("--vision-shard", config.vision_path);
        if (config.defaults.prompt_cache) {
            option("--conversation-cache-mib", "256");
            option("--conversation-cache-slots", "2");
        } else {
            args.emplace_back("--no-prompt-cache");
        }
        if (!config.expert_profile_path.empty()) {
            settings[ranks == 1 ? "STRATA_HY4_FLASH_SMART_PROFILE" : "STRATA_HY4_FLASH_EP_PROFILE"] =
                config.expert_profile_path;
            settings["STRATA_HY4_FLASH_SMART_SAVE_PROFILE"] = "";
        }
        if (config.cpu_lane_threads < 0) throw std::invalid_argument("invalid Hy4.1 CPU lane size");
        if (config.cpu_lane_threads) {
            settings["STRATA_HY4_FLASH_CPU_WORKERS"] = std::to_string(config.cpu_lane_threads);
            settings["STRATA_HY4_FLASH_EP_THREADS"] = std::to_string(config.cpu_lane_threads);
        }
        if (config.vram_live_ring_slots > 64 || config.vram_hot_slots > 512)
            throw std::invalid_argument("Hy4.1 allows 512 hot slots and 64 live slots per layer");
        if (config.vram_live_ring_slots)
            settings[ranks == 1 ? "STRATA_HY4_FLASH_SMART_MOVES" : "STRATA_HY4_FLASH_EP_LIVE_SLOTS"] =
                std::to_string(config.vram_live_ring_slots);
        if (const auto hot = config.vram_hot_slots) {
            if (hot < std::size_t(std::max(2, ranks)) || (tp == 4 && hot < 512))
                throw std::invalid_argument("incompatible Hy4.1 hot slot count for this topology");
            if (ranks == 1) settings["STRATA_HY4_FLASH_SMART_SLOTS"] = std::to_string(hot);
            else {
                std::string slots;
                for (int r = 0; r < ranks; ++r) {
                    if (r) slots += ',';
                    slots += std::to_string(hot / ranks + (std::size_t(r) < hot % ranks));
                }
                settings["STRATA_HY4_FLASH_EP_SLOTS"] = slots;
            }
        }
        const bool nvme = config.offload_tier == OffloadTier::NVMe;
        option("--engram-mode", nvme && config.nvme_direct_io ? "nvme" : "ram");
        if (nvme && !config.nvme_direct_io) settings["STRATA_HY4_FLASH_ENGRAM_PREFETCH"] = "0";
        if (config.offload_tier == OffloadTier::RAM && ranks < 4) settings["STRATA_HY41_OFFLOAD_K"] = "1";
        const int draft = config.specdec_max_draft;
        switch (config.specdec_kind) {
        case SpecDecKind::Auto:
            if (config.drafter_path.empty()) break;
            [[fallthrough]];
        case SpecDecKind::DFly:
            if (config.drafter_path.empty()) throw std::invalid_argument("DFly needs a drafter GGUF");
            option("--draft", "dfly");
            option("--draft-model", config.drafter_path);
            option("--draft-max", std::to_string(draft ? draft : 7));
            break;
        case SpecDecKind::MTP:
            args.emplace_back("--mtp");
            option("--draft-tokens", std::to_string(draft ? draft : 3));
            break;
        case SpecDecKind::Off: settings["STRATA_HY4_FLASH_SUFFIX"] = "0"; break;
        default: throw std::invalid_argument("Hy4.1 supports auto, dfly, mtp or off");
        }
        for (const auto& l : config.lora_adapters) {
            if (l.scale_explicit || l.scale != 1.0f) {
                std::ostringstream sc;
                sc.imbue(std::locale::classic());
                sc << l.path << ':' << std::setprecision(9) << l.scale;
                option("--lora", sc.str());
            } else {
                option("--lora", l.path);
            }
        }
    }
};
} // namespace strata::hy41_flash
