// SPDX-License-Identifier: MIT
#include "hy41_adapter.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "strata/hy41/session_channel.hpp"
#include "strata/hy41/session_plan.hpp"
#include "../../../downstream/hy41/src/hy4flash_gguf/cli_launch.hpp"
#include <cstdio>
#include <thread>

namespace {
using namespace tundra::core;
using namespace strata::hy41_flash;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected rejection");
}
std::string option(const SessionPlan& p, std::string_view key) {
    auto it = std::find(p.args.begin(), p.args.end(), key);
    return it != p.args.end() && ++it != p.args.end() ? *it : "";
}

void plans() {
    {
        std::vector<std::string> words{"tundra-hy4", "--native", "model.gguf", "--serve", "--no-prompt-cache"};
        std::vector<char*> argv;
        for (auto& word : words) argv.push_back(word.data());
        CliLaunch cli(static_cast<int>(argv.size()), argv.data());
        check(std::count(cli.args.begin(), cli.args.end(), "--no-prompt-cache") == 1, "unpaired opt-out");
        check(cli.settings.at("STRATA_HY4_FLASH_NO_REUSE") == "1", "native reuse disabled");
    }
    ExecutionConfig c;
    c.model_path = "Hy4.1-Flash-Maya-S-IQ2_S.gguf";
    c.drafter_path = "dfly.gguf";
    c.parallel_mode = ParallelMode::TP;
    for (int cards : {1, 2, 4}) {
        c.tp_degree = cards;
        SessionPlan p(c, cards);
        check(p.context == 262144, "default 256K context");
        check(option(p, "--tp") == std::to_string(cards), "degree");
        check(option(p, "--context") == std::to_string(p.context), "resolved context");
        check(option(p, "--draft-max") == "7" && option(p, "--draft") == "dfly", "auto dfly");
        check(option(p, "--conversation-cache-slots") == "2", "cache default");
    }
    check(SessionPlan(c, 4, 262144).context == 262144, "256K context");
    reject([&] { SessionPlan bad(c, 4, 262145); });
    c.offload_tier = OffloadTier::NVMe;
    check(!SessionPlan(c, 4).settings.contains("STRATA_HY41_OFFLOAD_K"), "resident NVMe Engram");
    c.expert_predictor_path = "unconnected.gguf";
    reject([&] { SessionPlan bad(c, 4); });
    c.expert_predictor_path.clear();
    for (auto name : {"Maya-S", "Maya-XS-8GB", "AngelSlim/Q3_K"}) {
        auto s = tp_defaults(4, name, false);
        check(s.at("STRATA_HY41_DFLY_LOCAL_KV") == "3", "all five draft layers local");
        check(s.at("STRATA_HY4_FLASH_EP_HEADS") == "129420015", "lazy verifier");
        check(s.at("STRATA_HY4_FLASH_PREFILL_SUPERCHUNK") == "8192", "Q3 text superchunk");
    }
    auto xs = tp_defaults(2, "Maya-XS-8GB", false);
    check(xs.at("STRATA_HY4_FLASH_EP_SLOTS") == "209,303", "XS shard cuts");
    c.model_path = "Hy4.1-flash-Q3_K.gguf";
    c.vision_path = "mmproj.gguf";
    c.specdec_kind = SpecDecKind::MTP;
    c.specdec_max_draft = 4;
    SessionPlan q(c, 4);
    check(option(q, "--vision-shard") == c.vision_path && option(q, "--draft-tokens") == "4", "vision + MTP");
    check(q.settings.at("STRATA_HY4_FLASH_EP_SLOTS") == "92,140,140,140" &&
          q.settings.at("STRATA_HY4_FLASH_PREFILL_CHUNK") == "512", "Q3 vision headroom");
    c.defaults.vision = c.defaults.prompt_cache = false;
    c.specdec_kind = SpecDecKind::Off;
    c.parallel_mode = ParallelMode::Hybrid;
    c.tp_degree = c.ep_degree = 2;
    c.offload_tier = OffloadTier::RAM;
    c.vram_live_ring_slots = 8;
    c.cpu_lane_threads = 12;
    c.expert_profile_path = "immutable";
    reject([&] { SessionPlan bad(c, 4); });
    c.parallel_mode = ParallelMode::TP;
    c.ep_degree = 1;
    SessionPlan tp(c, 2);
    check(option(tp, "--vision-shard").empty() && option(tp, "--conversation-cache-slots").empty() &&
          option(tp, "--draft").empty() &&
          std::find(tp.args.begin(), tp.args.end(), "--no-prompt-cache") != tp.args.end(), "explicit opt outs");
    check(tp.settings.at("STRATA_HY4_FLASH_EP_LIVE_SLOTS") == "8" &&
          tp.settings.at("STRATA_HY4_FLASH_EP_THREADS") == "12", "CPU lane");
    check(tp.settings.at("STRATA_HY4_FLASH_EP_PROFILE") == "immutable" &&
          tp.settings.at("STRATA_HY4_FLASH_SMART_SAVE_PROFILE").empty(), "immutable profile");
    c.parallel_mode = ParallelMode::EP;
    c.tp_degree = 1;
    c.ep_degree = 2;
    c.offload_tier = OffloadTier::NVMe;
    SessionPlan ep(c, 2);
    check(option(ep, "--tp") == "1" && ep.settings.at("STRATA_TP") == "1" &&
          ep.settings.at("STRATA_HY4_FLASH_EP") == "2" &&
          option(ep, "--engram-mode") == "nvme", "EP NVMe");
    c.nvme_direct_io = false;
    check(option(SessionPlan(c, 2), "--engram-mode") == "ram", "mmap fallback");
    reject([&] { SessionPlan bad(c, 3); });
    c.specdec_kind = SpecDecKind::DFlash2;
    reject([&] { SessionPlan bad(c, 2); });
    c.specdec_kind = SpecDecKind::DFly;
    c.drafter_path.clear();
    reject([&] { SessionPlan bad(c, 2); });

    // Phase 2A: Hy4.1 single-GPU repeatable --lora accepted; TP/EP > 1 active --lora rejected, :0 no-op allowed.
    {
        ExecutionConfig lc;
        lc.model_path = "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf";
        lc.lora_adapters = {{"a.lora.gguf", 1.0f, false}, {"b.lora.gguf", 0.5f, true}};
        SessionPlan lp(lc, 1);
        std::vector<std::string> got_loras;
        for (std::size_t i = 0; i + 1 < lp.args.size(); ++i) {
            if (lp.args[i] == "--lora") got_loras.push_back(lp.args[i + 1]);
        }
        check(got_loras == (std::vector<std::string>{"a.lora.gguf", "b.lora.gguf:0.5"}),
              "Hy4.1 SessionPlan repeatable --lora");
        reject([&] { SessionPlan bad_tp(lc, 2); });
        reject([&] { SessionPlan bad_tp4(lc, 4); });
        lc.parallel_mode = ParallelMode::EP;
        lc.ep_degree = 2;
        reject([&] { SessionPlan bad_ep(lc, 2); });
        lc.lora_adapters = {{"a.lora.gguf", 0.0f, true}};
        check(option(SessionPlan(lc, 2), "--lora") == "a.lora.gguf:0", "Hy4.1 :0 no-op allowed on multi-GPU");
        lc.lora_adapters = {{"", 1.0f, false}};
        reject([&] { SessionPlan bad_empty(lc, 1); });

        // CliLaunch preserves repeatable --lora and rejects :1e-400 scale underflow (P2-G).
        std::vector<std::string> bad_words{"tundra-hy4", "--native", "model.gguf", "--lora", "a.gguf:1e-400"};
        std::vector<char*> bad_argv;
        for (auto& w : bad_words) bad_argv.push_back(w.data());
        reject([&] { CliLaunch bad_cli(static_cast<int>(bad_argv.size()), bad_argv.data()); });
    }
}

void channel() {
    SessionChannel failed;
    failed.close(std::make_exception_ptr(std::runtime_error("startup error")));
    bool rethrown = false;
    try { failed.wait_started(); }
    catch (const std::runtime_error& e) { rethrown = std::string_view(e.what()) == "startup error"; }
    check(rethrown, "startup error lost");
    SessionChannel port;
    std::vector<int32_t> got;
    std::thread native([&] {
        std::vector<int32_t> prompt;
        while (port.next(prompt)) {
            got = prompt;
            port.token(11);
            port.token(17);
        }
    });
    port.wait_started();
    const int32_t a[]{3, 4, 5}, b[]{42}, invalid[]{120832};
    std::vector<int32_t> accepted{99};
    const bool first = !port.submit(invalid, 1, 64) && !port.submit(a, 3, 3) && port.submit(a, 3, 64) &&
        port.take(&accepted) == 11 && accepted == std::vector<int32_t>{11};
    port.reset(2);
    const bool second = port.submit(b, 1, 64) && got == std::vector<int32_t>{3, 4, 42} &&
        port.take(nullptr) == 11 && port.take(nullptr) == 17 && port.take(nullptr) == -1;
    port.close();
    native.join();
    check(first && second, "prefix rollback or committed tokens");
}
} // namespace

int main(int argc, char** argv) try {
    tundra::adapters::Hy41Adapter adapter;
    auto caps = adapter.capabilities();
    check(caps.family_id == "hy41" && caps.supports_tp && caps.supports_ep && !caps.supports_hybrid_parallel &&
          caps.supports_vision && caps.supports_prompt_cache && caps.supports_tools && caps.supports_thinking &&
          caps.native_specdec == SpecDecKind::DFly, "capabilities");
    auto* registered = AdapterRegistry::instance().find_by_family("hy41");
    check(registered && registered->probe_gguf("hy_v4_flash", "a.gguf") &&
          !adapter.probe_gguf("qwen4", "Hy4.1-Flash.gguf") &&
          !adapter.probe_gguf("", "mmproj-Hy4.1-flash.gguf"), "registry or probe");
    reject([&] { adapter.create_session({}); });
    plans();
    channel();
    // Explicit opt-in for the live test; ordinary CTest never opens a GPU.
    if (argc == 4) {
        ExecutionConfig c;
        c.model_path = argv[1];
        c.tp_degree = std::stoi(argv[2]);
        c.parallel_mode = c.tp_degree == 1 ? ParallelMode::Single : ParallelMode::TP;
        c.offload_tier = OffloadTier::NVMe;
        c.defaults.vision = false;
        c.drafter_path = argv[3];
        auto session = registered->create_session({&c});
        const int32_t prompt[]{11, 13, 15, 17, 19, 21, 23, 25};
        check(session->prefill(prompt, 8), "live prefill");
        std::vector<int32_t> accepted;
        const int32_t token = session->decode_step(&accepted);
        check(token >= 0 && accepted == std::vector<int32_t>{token}, "live decode");
        for (int i = 1; i < 24; ++i) {
            const auto next = session->decode_step(&accepted);
            check(next >= 0 && accepted == std::vector<int32_t>{next}, "live DFly decode");
        }
        session->reset_kv(4);
        check(session->prefill(prompt + 4, 4) && session->decode_step() == token, "live prefix restore");
    }
    std::puts("adapter_hy41_test passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
