// SPDX-License-Identifier: MIT
#pragma once
#include "tundra/core/cli_parser.hpp"
#include "strata/hy41/session_plan.hpp"

namespace strata::hy41_flash {
// Both executables use the same plan as the in-process adapter. Keep
// family-specific options (sampling, probes, explicit budgets) intact.
struct CliLaunch {
    std::vector<std::string> args;
    std::vector<char*> argv;
    Settings settings;
    std::vector<tundra::core::ControlVecSpec> vectors;
    std::vector<tundra::core::LoraSpec> loras;

    CliLaunch(int argc, char** raw) {
        using namespace tundra::core;
        auto parsed = parse_cli(argc, raw);
        if (!parsed.ok()) throw std::invalid_argument(parsed.errors.front());
        auto& c = parsed.config;
        if (!c.router_plugin_spec.empty() || !c.looped_adapter_path.empty())
            throw std::invalid_argument("Hy4.1 does not support --router-plugin or --looped-adapter");
        auto& a = parsed.passthrough;
        auto has = [&](std::string_view flag) { return std::find(a.begin(), a.end(), flag) != a.end(); };
        auto requested = [&](std::string_view flag, const char* suffix) {
            for (int i = 1; i < argc; ++i) {
                const std::string_view word(raw[i]);
                if (word.substr(0, word.find('=')) == flag) return true;
            }
            return launch_env(suffix) != nullptr;
        };
        const bool spec = requested("--specdec", "SPECDEC");
        const bool offload = requested("--offload", "OFFLOAD");
        const bool replace_draft = spec && c.specdec_kind != SpecDecKind::Auto;
        int context = 0;
        std::optional<KvFormat> kv;
        args.emplace_back(raw[0]);
        for (size_t i = 0; i < a.size(); ++i) {
            std::string_view word(a[i]);
            const auto eq = word.find('=');
            const auto key = word.substr(0, eq);
            auto value = [&]() -> std::string {
                if (eq != word.npos) return std::string(word.substr(eq + 1));
                if (i + 1 == a.size() || a[i + 1].starts_with("--"))
                    throw std::invalid_argument(std::string(key) + " needs a value");
                return a[++i];
            };
            if (key == "--native" || key == "--model") c.model_path = value();
            else if (key == "--kv-type" || key == "--kv") {
                if (eq == word.npos && (i + 1 == a.size() || a[i + 1].starts_with("--")))
                    throw std::invalid_argument("Hy4.1 --kv-type/--kv needs auto, fp16, bf16, fp8, q8 or q4");
                kv = parse_kv_type(value());
            }
            else if (key == "--context" || key == "--max-context") context = SessionPlan::parse_context(value());
            else if (key == "--vision-shard") {
                const auto file = value();
                if (c.defaults.vision) c.vision_path = file;
            } else if (key == "--engram-shard") {
                args.insert(args.end(), {"--engram-shard", value()});
            } else if (key == "--expert-profile") c.expert_profile_path = value();
            else if (key == "--draft-model") c.drafter_path = value();
            else if (key == "--hy41-direct" || key == "--serve") continue;
            else if (key == "--mtp" && replace_draft) continue;
            else if ((key == "--engram-mode" && offload) ||
                     (key == "--draft" && replace_draft) ||
                     ((key == "--draft-max" || key == "--draft-window") && replace_draft &&
                      c.specdec_kind != SpecDecKind::DFly) ||
                     (key == "--draft-tokens" && replace_draft && c.specdec_kind != SpecDecKind::MTP) ||
                     (!c.defaults.prompt_cache && (key == "--conversation-cache-mib" ||
                                                   key == "--conversation-cache-slots"))) {
                value();
            } else args.push_back(a[i]);
        }
        const bool serve = has("--serve") || (!has("--tokens") && !has("--tokens-file"));
        if (c.model_path.empty()) throw std::invalid_argument("Hy4.1 needs --native MODEL.gguf");
        if (!offload && !has("--engram-mode")) c.offload_tier = OffloadTier::NVMe;
        if (c.specdec_kind == SpecDecKind::DFly ||
            (spec && c.specdec_kind == SpecDecKind::Auto && !has("--draft") && !has("--mtp"))) {
            if (c.drafter_path.empty()) c.drafter_path = find_dfly(c.model_path);
        }
        if (!replace_draft && has("--draft") && !c.drafter_path.empty()) {
            args.insert(args.end(), {"--draft-model", c.drafter_path});
            c.drafter_path.clear();
        }
        const int ranks = std::max(c.tp_degree, c.ep_degree);
        SessionPlan plan(c, ranks, context, kv);
        settings = std::move(plan.settings);
        if (!c.defaults.prompt_cache) settings["STRATA_HY4_FLASH_NO_REUSE"] = "1";
        // Tool schemas and thinking templates belong to the text frontend.
        // This runner takes token IDs only, never templates or tool calls.
        vectors = std::move(c.control_vectors);
        loras = c.lora_adapters;
        for (size_t i = 1; i < plan.args.size(); ++i) {
            const auto& key = plan.args[i];
            if (key == "--serve" && !serve) continue;
            if (key == "--serve" || key == "--hy41-direct" || key == "--mtp" || key == "--no-prompt-cache") {
                args.push_back(key);
                continue;
            }
            const auto& v = plan.args.at(++i);
            if (key != "--lora" && std::find(args.begin(), args.end(), key) != args.end()) continue;
            if (key == "--expert-vram" && launch_env("HY4_FLASH_EXPERT_VRAM_GIB")) continue;
            args.insert(args.end(), {key, v});
        }
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
    }
};
} // namespace strata::hy41_flash
