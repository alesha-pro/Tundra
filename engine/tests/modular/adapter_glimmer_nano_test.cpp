// SPDX-License-Identifier: MIT
#include "glimmer_adapter.hpp"
#include "nano_adapter.hpp"
#include "session.hpp"
#ifdef SM_GN_CORE
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/cli_parser.hpp"
#endif
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace tundra;
using namespace tundra::adapters;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void invalid(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid configuration accepted");
}

struct Trace : detail::Session {
    std::vector<int> input;
    int rounds = 0;
    Trace() : Session(64, 16) {}
    int start(const std::vector<int>& ids) override { input = ids; return 7; }
    bool round(std::vector<int>& ids) override { ++rounds; ids = {8, 9, 10}; return true; }
    void clear() override { input.clear(); }
};

#ifdef SM_GN_PLUGINS
struct Draft final : plugins::ISpecDrafterPlugin {
    int resets = 0, committed = 0;
    std::string_view name() const noexcept override { return "test"; }
    plugins::DrafterTraits traits() const noexcept override {
        return {plugins::DrafterKind::MTP, 3, 2, true, false};
    }
    int propose_tree(const plugins::DraftRequest& request, plugins::DraftTree* tree) override {
        check(request.history_len == 2 && request.history[1] == 7, "draft anchor");
        tree->nodes[0] = {1,-1,0,1};
        tree->nodes[1] = {8,-1,0,1};
        tree->nodes[2] = {12,1,0,2};
        tree->count = 3;
        return 3;
    }
    void commit_accepted(const plugins::DraftTree&, const int* path, int count, int bonus) override {
        check(count == 1 && path[0] == 1 && bonus == 9, "rejected branch committed");
        ++committed;
    }
    void on_reset(std::size_t keep) override { check(keep == 1, "reset length"); ++resets; }
};

struct Target final : Trace {
    using Trace::bind;
    bool round(std::vector<int>& ids) override { ids.assign(1, 8+rounds++); return true; }
};

void hooks() {
    core::ExecutionConfig c;
    c.specdec_kind = core::SpecDecKind::MTP;
    Draft d;
    plugins::HookChain chain;
    check(chain.attach(&d), "attach drafter");
    Target t;
    int id = 3;
    std::vector<int> span;
    check(t.bind({&c, nullptr, nullptr, &chain}, c), "hook binding");
    check(t.prefill(&id,1) && t.decode_step() == 7 && t.decode_step(&span) == 8, "hooked decode");
    t.reset_kv(1);
    check(span == std::vector<int>({8,9}) && d.resets == 1 && d.committed == 1, "hooked span");
}
#endif

void contracts() {
    GlimmerAdapter glimmer;
    NanoAdapter nano;
    core::ExecutionConfig c;
    core::RuntimeContext ctx{&c};
#ifdef SM_GN_CORE
    auto& registry = core::AdapterRegistry::instance();
    check(registry.find_by_family("glimmer") && registry.find_by_family("nano"), "missing registrar");
    const char* argv[] = {"test", "--tp", "2", "--parallel", "tp", "--offload", "vram", "--specdec", "auto"};
    const auto parsed = core::parse_cli(9, argv, {.check_files=false, .read_environment=false});
    check(parsed.ok() && parsed.passthrough.empty(), "modular CLI parse");
    auto g2 = glimmer.plan({&parsed.config});
    check(g2.ranks.size() == 2 && g2.ranks[1].query_begin == 16 && g2.ranks[1].kv_begin == 1, "CLI --tp 2");
    invalid([&]{ nano.plan({&parsed.config}); });
#endif
#ifdef SM_GN_PLUGINS
    hooks();
#endif
    check(c.defaults.vision && c.defaults.prompt_cache && c.defaults.tools && c.defaults.thinking, "defaults");
    for (auto cap : {glimmer.capabilities(), nano.capabilities()})
        check(cap.supports_vision && cap.supports_prompt_cache && cap.supports_tools &&
              cap.supports_thinking && cap.supports_tp && !cap.supports_hybrid_parallel, "capability");
    check(glimmer.capabilities().family_id == "glimmer" && !glimmer.capabilities().is_moe &&
          !glimmer.capabilities().supports_ep, "dense Glimmer");
    check(nano.capabilities().family_id == "nano" && nano.capabilities().is_moe, "Nano MoE");
    check(glimmer.probe_gguf("muse-glimmer", "") && !glimmer.probe_gguf("dflash", "Muse-Glimmer-1.5"), "arch");
    check(nano.probe_gguf("nemochonk", "") && !nano.probe_gguf("nemochonk", "NemoChonk-Flash-422B"), "arch");
    for (int tp : {1, 2, 4}) for (int ep : {1, 2, 4}) {
        c.tp_degree = tp;
        c.ep_degree = ep;
        if (ep > 1) invalid([&]{ glimmer.plan(ctx); });
        else {
          const auto g = glimmer.plan(ctx);
          check(int(g.ranks.size()) == tp, "world size");
          for (std::size_t i = 0; i < g.ranks.size(); ++i) {
            const auto a = g.ranks[i];
            check(a.query_count * tp == 32 && a.query_begin == int(i%tp)*a.query_count, "Glimmer heads");
            check(a.ffn_begin == int(i)*a.ffn_count && a.ffn_count*g.ranks.size() == 19968, "SwiGLU");
            check(a.kv_begin == int(i%tp)*2/tp && a.kv_count == std::max(1,2/tp), "GQA replication");
          }
        }
        if (tp == 2 || ep == 4 || (tp > 1 && ep > 1)) {
            invalid([&]{ nano.plan(ctx); });
            continue;
        }
        const auto n = nano.plan(ctx);
        check(n.config.specdec_kind == (tp*ep == 1 ? core::SpecDecKind::Off : core::SpecDecKind::MTP), "Nano auto");
        for (std::size_t i = 0; i < n.ranks.size(); ++i) {
            const auto b = n.ranks[i];
            check(b.kv_count == 1 && !b.kv_begin && b.query_count * tp == 16, "MQA replication");
            check(b.expert_count*ep == 512 && b.expert_begin == int(i*ep/n.ranks.size())*b.expert_count, "EP");
        }
    }
    c = {};
    c.ep_degree = 2;
    c.device_ids = {2, 3};
    check(nano.plan(ctx).ranks[1].device == 3, "device ordering");
    c.device_ids = {2, 2};
    invalid([&]{ nano.plan(ctx); });
    c = {};
    c.ep_degree = 2;
    check(nano.plan(ctx).layout == NativeLayout::PeerExperts, "peer expert dispatch");
    c.offload_tier = core::OffloadTier::RAM;
    invalid([&]{ nano.plan(ctx); });
    invalid([&]{ glimmer.plan(ctx); });
    c = {};
    c.tp_degree = 4;
    check(nano.plan(ctx).layout == NativeLayout::TensorFour, "TP4 dispatch");
    c = {};
    c.tp_degree = 3;
    invalid([&]{ glimmer.plan(ctx); });
    c = {};
    c.lora_adapters = {{"glimmer.lora.gguf", 0.75f, true}};
    check(glimmer.plan(ctx).config.lora_adapters.size() == 1, "Glimmer TP1 LoRA accepted");
    check(nano.plan(ctx).config.lora_adapters.size() == 1, "Nano TP1 LoRA accepted");
    c.tp_degree = 4;
    check(nano.plan(ctx).ranks.size() == 4 && nano.plan(ctx).config.lora_adapters.size() == 1,
          "Nano TP4 LoRA accepted");
    c.tp_degree = 2;
    invalid([&]{ glimmer.plan(ctx); });
    c.lora_adapters = {{"glimmer.lora.gguf", 0.0f, true}};
    check(glimmer.plan(ctx).ranks.size() == 2, "Glimmer TP2 zero-scale LoRA no-op accepted");
    c.tp_degree = 1;
    c.lora_adapters = {{"", 1.0f, false}};
    invalid([&]{ glimmer.plan(ctx); });
    invalid([&]{ nano.plan(ctx); });
    c = {};
    c.drafter_path = "draft.gguf";
    check(glimmer.plan(ctx).config.specdec_kind == core::SpecDecKind::DFlash2, "DFlash auto");
    c.specdec_kind = core::SpecDecKind::Off;
    check(glimmer.plan(ctx).config.drafter_path.empty() && !c.drafter_path.empty(), "off leaves config intact");
    c.specdec_kind = core::SpecDecKind::MTP;
    invalid([&]{ glimmer.plan(ctx); });
    c.specdec_kind = core::SpecDecKind::DFlash2;
    invalid([&]{ nano.plan(ctx); });
    c = {};
    c.expert_profile_path = "heat";
    c.vram_hot_slots = 203;
    for (auto tier : {core::OffloadTier::VRAM, core::OffloadTier::RAM, core::OffloadTier::NVMe}) {
        c.offload_tier = tier;
        auto p = nano.plan(ctx).config;
        check(p.offload_tier == tier && p.expert_profile_path == "heat" && p.vram_hot_slots == 203, "prior");
        check(p.specdec_kind == core::SpecDecKind::Off, "split defaults to base");
        c.specdec_kind = core::SpecDecKind::MTP;
        check(nano.plan(ctx).config.specdec_max_draft == 3, "explicit MTP-3");
        c.specdec_kind = core::SpecDecKind::Auto;
    }
    Trace s;
    std::vector<int> out{5};
    const int ids[] = {1,2,3,-1};
    check(s.decode_step(&out) == -1 && out.empty() && !s.prefill(ids,4), "unready session");
    check(s.prefill(ids,3) && s.decode_step() == 7 && s.decode_step() == 8, "scalar decode");
    check(s.decode_step(&out) == 9 && out == std::vector<int>({9,10}) && s.rounds == 1, "drain span");
    s.reset_kv(4);
    check(s.prefill(ids,1) && s.input == std::vector<int>({1,2,3,7,1}), "partial reset");
    s.reset_kv();
    check(s.decode_step() == -1 && s.input.empty(), "full reset");
    struct Failure : Trace {
        int start(const std::vector<int>& v) override {
            if (v.back() == 2) return -1;
            if (v.back() == 3) throw std::invalid_argument("prefill failed");
            return Trace::start(v);
        }
    } fail;
    check(fail.prefill(ids,1) && !fail.prefill(ids+1,1), "negative start");
    invalid([&]{ fail.prefill(ids+2,1); });
    check(fail.prefill(ids,1) && fail.input == std::vector<int>({1,1}), "failed prefill mutated history");
}

// Optional hardware test: pass the model and the identical prompt to both
// modes. Never manufacture tokens or compare a draft against itself.
void live(bool glimmer, const std::string& model, const std::string& companion, const char* prompt,
          const char* cvec, const char* reference) {
    GlimmerAdapter g;
    NanoAdapter n;
    core::IModelAdapter* adapter = glimmer ? static_cast<core::IModelAdapter*>(&g) : &n;
    core::ExecutionConfig c;
    c.model_path = model;
    if (glimmer) c.drafter_path = companion;
    else {
        c.offload_tier = core::OffloadTier::RAM;
        c.expert_profile_path = companion;
        c.vram_hot_slots = 203;
        c.cpu_lane_threads = 8;
    }
    std::ifstream f(prompt);
    std::string text((std::istreambuf_iterator<char>(f)), {});
    for (char& ch : text) if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
    std::istringstream input(text);
    std::vector<int> tokens, baseline;
    for (int id; input >> id;) tokens.push_back(id);
    check(input.eof() && !tokens.empty(), "missing token fixture");
    const std::size_t count = glimmer ? 128 : 400;
    if (cvec) {
        c.control_vectors.push_back({cvec});
        std::ifstream native(reference);
        for (int id; native >> id;) baseline.push_back(id);
        check(native.eof() && baseline.size() == count, "expected native --cvec token IDs");
    }
    for (auto mode : {glimmer ? core::SpecDecKind::Off : core::SpecDecKind::Auto, adapter->capabilities().native_specdec}) {
        if (cvec && mode == core::SpecDecKind::Off) continue; // compare graph to the supplied native graph
        c.specdec_kind = mode;
        if (!glimmer && mode == core::SpecDecKind::Auto)
            check(n.plan({&c}).config.specdec_kind == core::SpecDecKind::Off, "live split auto");
        auto session = adapter->create_session({&c});
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        check(session->prefill(tokens.data(), tokens.size()), "prefill");
        std::vector<int> ids{session->decode_step()}, span;
        check(ids.front() >= 0, "missing first id");
        auto first = Clock::now();
        while (ids.size() < count) {
            const int token = session->decode_step(&span);
            check(!span.empty() && span.front() == token, "short output");
            ids.insert(ids.end(), span.begin(), span.end());
        }
        auto end = Clock::now();
        ids.resize(count);
        std::cout << (mode == adapter->capabilities().native_specdec ? "spec" : "base")
                  << " PP=" << tokens.size()/std::chrono::duration<double>(first-start).count()
                  << " TG=" << (count-1)/std::chrono::duration<double>(end-first).count() << "\nids:";
        for (int v : ids) std::cout << " " << v;
        std::cout << std::endl;
        if (baseline.empty()) baseline = ids;
        else check(ids == baseline, cvec ? "native --cvec ID mismatch" : "base/spec ID mismatch");
    }
    std::cout << count << "/" << count << " matching IDs\n";
}
} // namespace

#if defined(SM_GN_CORE) && defined(SM_GN_PLUGINS)
#include "tundra/core/lora.hpp"
#include "../../src/nemochonk/sm86/nc_cli_devices.hpp"
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <random>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
std::vector<std::string> g_captured_native_argv;

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const char* prefix) {
        namespace fs = std::filesystem;
        const fs::path base = fs::temp_directory_path();
#ifndef _WIN32
        std::string tmpl = (base / (std::string(prefix) + "_XXXXXX")).string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* made = ::mkdtemp(buf.data());
        if (!made) throw std::runtime_error("mkdtemp failed for isolated test directory");
        dir = fs::path(made);
#else
        static std::atomic<uint64_t> counter{0};
        std::random_device rd;
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint64_t seq = ++counter;
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            fs::path cand = base / (std::string(prefix) + "_" + std::to_string(_getpid()) + "_" +
                                    std::to_string(stamp) + "_" + std::to_string(seq) + "_" +
                                    std::to_string(rd()));
            std::error_code ec;
            if (fs::create_directory(cand, ec)) {
                dir = std::move(cand);
                return;
            }
        }
        throw std::runtime_error("failed to create isolated test directory");
#endif
    }
    ~ScopedTempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

void set_test_env(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

struct ScopedLoraEnv {
    static constexpr const char* kKeys[] = {
        "TUNDRA_LORA", "TUNDRA_LORA_SCALE", "TUNDRA_LORA_SCALE_FLAG",
        "STRATA_LORA", "STRATA_LORA_SCALE", "STRATA_LORA_SCALE_FLAG",
        "TUNDRA_TP",   "STRATA_TP",
        "TUNDRA_EP",   "STRATA_EP",
        "TUNDRA_PARALLEL", "STRATA_PARALLEL",
        "TUNDRA_OFFLOAD",  "STRATA_OFFLOAD",
        "TUNDRA_SPECDEC",  "STRATA_SPECDEC"
    };
    void clear_all() {
        for (const char* k : kKeys) set_test_env(k, nullptr);
    }
    ScopedLoraEnv() { clear_all(); }
    ~ScopedLoraEnv() { clear_all(); }
};
} // namespace

int tundra_native_main(int argc, char** argv) {
    g_captured_native_argv.clear();
    for (int i = 0; i < argc; ++i) g_captured_native_argv.emplace_back(argv[i]);
    return 0;
}

#define SM_RUN_glimmer 1
#define SM_RUN_SM86 1
#define TUNDRA_NATIVE_ENTRY_MAIN glimmer_native_entry_test_main
#define TUNDRA_NATIVE_ENTRY_NS glimmer_native_entry_test_ns
#include "native_entry.cpp"
#undef TUNDRA_NATIVE_ENTRY_NS
#undef TUNDRA_NATIVE_ENTRY_MAIN
#undef SM_RUN_SM86
#undef SM_RUN_glimmer

#define SM_RUN_nano 1
#define SM_RUN_SM86 1
#define TUNDRA_NATIVE_ENTRY_MAIN nano_sm86_native_entry_test_main
#define TUNDRA_NATIVE_ENTRY_NS nano_sm86_native_entry_test_ns
#include "native_entry.cpp"
#undef TUNDRA_NATIVE_ENTRY_NS
#undef TUNDRA_NATIVE_ENTRY_MAIN
#undef SM_RUN_SM86
#undef SM_RUN_nano

namespace {
std::vector<core::LoraArgSpec> parse_second_stage_loras(const std::vector<std::string>& av) {
    std::vector<core::LoraArgSpec> out;
    for (std::size_t i = 1; i < av.size(); ++i) {
        if (av[i] == "--lora") {
            check(i + 1 < av.size(), "second parser: --lora missing value");
            core::LoraArgSpec sp;
            std::string err;
            check(core::parse_lora_arg(av[++i], sp, err), err.c_str());
            out.push_back(std::move(sp));
        }
    }
    if (out.empty()) {
        const char* env_val = std::getenv("TUNDRA_LORA");
        if (!env_val || !*env_val) env_val = std::getenv("STRATA_LORA");
        if (env_val && *env_val) {
            std::string err;
            check(core::parse_lora_env_list(env_val, out, err), err.c_str());
        }
    }
    return out;
}

int run_glimmer_entry(std::initializer_list<std::string> cli_words) {
    std::vector<std::string> buf(cli_words);
    std::vector<char*> ptrs;
    ptrs.reserve(buf.size() + 1);
    for (auto& s : buf) ptrs.push_back(s.data());
    ptrs.push_back(nullptr);
    g_captured_native_argv.clear();
    return glimmer_native_entry_test_main(static_cast<int>(buf.size()), ptrs.data());
}

int run_nano_sm86_entry(std::initializer_list<std::string> cli_words);

void test_native_entry_lora_bridge() {
    ScopedTempDir tmp("tundra_glimmer_lora_entry_test");
    const auto& dir = tmp.dir;
    const std::string f1 = (dir / "g1.lora.gguf").string();
    const std::string f2 = (dir / "g2.lora.gguf").string();
    const std::string f3 = (dir / "g3.lora.gguf").string();
    const std::string f4 = (dir / "g4.lora.gguf").string();
    for (const auto& p : {f1, f2, f3, f4}) {
        std::ofstream out(p, std::ios::binary);
        out << "GGUF";
    }

    {
        ScopedLoraEnv guard;
        struct Case {
            const char* lora_var;
            const char* flag_var;
            const char* flag_val;
            const char* suffix;
            float expected_scale;
        };
        const Case cases[] = {
            {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG", "0",   ":0",   0.0f},
            {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG", "0;1", ":0",   0.0f},
            {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG", "0",   ":0.5", 0.5f},
            {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG", "0;1", ":0.5", 0.5f},
            {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG", "0",   ":-1", -1.0f},
            {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG", "0;1", ":-1", -1.0f},
            {"STRATA_LORA", "STRATA_LORA_SCALE_FLAG", "0",   ":0",   0.0f},
            {"STRATA_LORA", "STRATA_LORA_SCALE_FLAG", "0;1", ":0",   0.0f},
            {"STRATA_LORA", "STRATA_LORA_SCALE_FLAG", "0",   ":0.5", 0.5f},
            {"STRATA_LORA", "STRATA_LORA_SCALE_FLAG", "0;1", ":-1", -1.0f},
            {"TUNDRA_LORA", "STRATA_LORA_SCALE_FLAG", "0;1", ":0",   0.0f},
        };
        for (const auto& tc : cases) {
            guard.clear_all();
            const std::string spec_val = f1 + tc.suffix;
            set_test_env(tc.lora_var, spec_val.c_str());
            set_test_env(tc.flag_var, tc.flag_val);
            check(run_glimmer_entry({"tundra-glimmer-sm86", "--no-draft"}) == 0, "glimmer entry rc");
            const auto second = parse_second_stage_loras(g_captured_native_argv);
            check(second.size() == 1 && second[0].path == f1 &&
                      second[0].scale == tc.expected_scale && second[0].scale_explicit,
                  "stale LORA_SCALE_FLAG altered second-parser scale");
        }

        // Multi-adapter stack with stale 0;1 mask preserves :0, :0.5, :-1 and implicit 1.0.
        guard.clear_all();
        const std::string stack = f1 + ":0;" + f2 + ":0.5;" + f3 + ":-1;" + f4 + ":1";
        set_test_env("TUNDRA_LORA", stack.c_str());
        set_test_env("TUNDRA_LORA_SCALE_FLAG", "0;1");
        check(run_glimmer_entry({"tundra-glimmer-sm86", "--no-draft"}) == 0, "stack entry rc");
        const auto st = parse_second_stage_loras(g_captured_native_argv);
        check(st.size() == 4 &&
                  st[0].scale == 0.0f && st[0].scale_explicit &&
                  st[1].scale == 0.5f && st[1].scale_explicit &&
                  st[2].scale == -1.0f && st[2].scale_explicit &&
                  st[3].scale == 1.0f && st[3].scale_explicit,
              "multi-adapter stack second-parser mismatch");

        // Mask=0 on scale==1.0 still drops the redundant :1 suffix cleanly.
        guard.clear_all();
        const std::string unity = f1 + ":1";
        set_test_env("TUNDRA_LORA", unity.c_str());
        set_test_env("TUNDRA_LORA_SCALE_FLAG", "0");
        check(run_glimmer_entry({"tundra-glimmer-sm86", "--no-draft"}) == 0, "unity entry rc");
        const auto un = parse_second_stage_loras(g_captured_native_argv);
        check(un.size() == 1 && un[0].path == f1 && un[0].scale == 1.0f && !un[0].scale_explicit,
              "unity mask=0 should emit bare path");

        // Explicit CLI --lora overrides TUNDRA_LORA/STRATA_LORA and stale LORA_SCALE_FLAG.
        guard.clear_all();
        const std::string env_active = f1 + ":0.5";
        set_test_env("TUNDRA_LORA", env_active.c_str());
        set_test_env("STRATA_LORA", env_active.c_str());
        set_test_env("TUNDRA_LORA_SCALE_FLAG", "0;1");
        check(run_glimmer_entry({"tundra-glimmer-sm86", "--no-draft", "--lora", f2 + ":0"}) == 0,
              "CLI priority entry rc");
        const auto cli_zero = parse_second_stage_loras(g_captured_native_argv);
        check(cli_zero.size() == 1 && cli_zero[0].path == f2 &&
                  cli_zero[0].scale == 0.0f && cli_zero[0].scale_explicit,
              "CLI --lora :0 must override env and stale mask");

        // Phase 2C: Nano SM86 native_entry forwards --lora across 1x and TP2/TP3/TP4, plus TUNDRA_LORA_SCALE.
        for (const char* tp : {"1", "2", "3", "4"}) {
            guard.clear_all();
            check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", tp, "--lora", f1 + ":0.5", "--lora", f2 + ":0"}) == 0,
                  "nano sm86 tp lora rc");
            const auto nl = parse_second_stage_loras(g_captured_native_argv);
            check(nl.size() == 2 && nl[0].path == f1 && nl[0].scale == 0.5f &&
                      nl[1].path == f2 && nl[1].scale == 0.0f && nl[1].scale_explicit,
                  "nano sm86 tp lora forwarding mismatch");
        }
        guard.clear_all();
        const std::string env_pair = f1 + ";" + f2 + ":0.25";
        set_test_env("TUNDRA_LORA", env_pair.c_str());
        set_test_env("TUNDRA_LORA_SCALE", "0.75;0.5");
        set_test_env("TUNDRA_LORA_SCALE_FLAG", "0;1");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86"}) == 0, "nano sm86 env LORA_SCALE rc");
        const auto env_nl = parse_second_stage_loras(g_captured_native_argv);
        check(env_nl.size() == 2 && env_nl[0].path == f1 && env_nl[0].scale == 0.75f &&
                  env_nl[1].path == f2 && env_nl[1].scale == 0.25f,
              "nano sm86 TUNDRA_LORA_SCALE must scale only unscaled entries");
    }
}

int run_nano_sm86_entry(std::initializer_list<std::string> cli_words) {
    std::vector<std::string> buf(cli_words);
    std::vector<char*> ptrs;
    ptrs.reserve(buf.size() + 1);
    for (auto& s : buf) ptrs.push_back(s.data());
    ptrs.push_back(nullptr);
    g_captured_native_argv.clear();
    return nano_sm86_native_entry_test_main(static_cast<int>(buf.size()), ptrs.data());
}

struct NanoStage2State {
    int tp_size = 0;
    std::string placement = "auto";
    std::string weights_mode = "original";
    std::string dense_quant;
    int num_gpus_flag = -1;
    bool gpu_ids_explicit = false;
    std::vector<int> gpu_ids = {0};
};

// Mirrors sm86/nc_main.cpp argument extraction and calls the shared nc_resolve_cli_devices helper.
bool resolve_nano_stage2(const std::vector<std::string>& av, NanoStage2State& st, std::string& err) {
    st = {};
    for (std::size_t i = 1; i < av.size(); ++i) {
        const std::string& a = av[i];
        auto nx = [&]() -> const std::string& {
            check(i + 1 < av.size(), "stage2 missing flag value");
            return av[++i];
        };
        if (a == "--tp") {
            int v = 0;
            const auto& raw = nx();
            if (!strata::nemochonk::nc_parse_strict_int(raw, v) || v < 1 || v > 4) {
                err = "invalid --tp";
                return false;
            }
            st.tp_size = v;
        } else if (a == "--placement") {
            st.placement = nx();
        } else if (a == "--weights") {
            st.weights_mode = nx();
        } else if (a == "--dense-quant") {
            st.dense_quant = nx();
        } else if (a == "--gpus") {
            int v = 0;
            const auto& raw = nx();
            if (!strata::nemochonk::nc_parse_strict_int(raw, v) || v < 1 || v > 8) {
                err = "invalid --gpus";
                return false;
            }
            if (st.num_gpus_flag > 0 && st.num_gpus_flag != v) {
                err = "conflicting --gpus";
                return false;
            }
            st.num_gpus_flag = v;
        } else if (a == "--gpu-ids") {
            std::vector<int> ids;
            if (!strata::nemochonk::nc_parse_gpu_ids_strict(nx(), ids, err)) return false;
            if (st.gpu_ids_explicit && st.gpu_ids != ids) {
                err = "conflicting --gpu-ids";
                return false;
            }
            st.gpu_ids = std::move(ids);
            st.gpu_ids_explicit = true;
        } else if (a == "--model") {
            (void)nx();
        }
    }
    return strata::nemochonk::nc_resolve_cli_devices(
        st.tp_size, st.placement, st.weights_mode,
        st.num_gpus_flag, st.gpu_ids_explicit, st.gpu_ids, err);
}

void test_native_entry_nano_sm86_cli() {
    ScopedLoraEnv guard;
    auto has_flag = [](const std::vector<std::string>& av, std::string_view key) {
        return std::find(av.begin(), av.end(), key) != av.end();
    };
    auto get_flag = [](const std::vector<std::string>& av, std::string_view key) -> std::string {
        for (std::size_t i = 1; i + 1 < av.size(); ++i) {
            if (av[i] == key) return av[i + 1];
        }
        return {};
    };

    // P1 #1: explicit ordered --gpu-ids preserved when combined with matching --gpus in either order.
    {
        NanoStage2State st;
        std::string err;
        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "1,2,3", "--gpus", "3"}) == 0,
              "tp3 gpu-ids + gpus 3 must succeed");
        check(get_flag(g_captured_native_argv, "--gpu-ids") == "1,2,3" &&
                  !has_flag(g_captured_native_argv, "--gpus"),
              "tp3 gpu-ids + gpus 3 must preserve --gpu-ids and drop redundant --gpus");
        check(resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({1, 2, 3}) && st.tp_size == 3 && st.placement == "tp3",
              "tp3 gpu-ids + gpus 3 stage2 must keep 1,2,3");

        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--gpus", "3", "--gpu-ids", "1,2,3", "--tp", "3"}) == 0,
              "reversed gpus 3 + gpu-ids + tp3 must succeed");
        check(resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({1, 2, 3}),
              "reversed order must keep 1,2,3");

        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "3,1,2", "--gpus", "3"}) == 0,
              "non-monotonic explicit order must succeed");
        check(resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({3, 1, 2}),
              "explicit rank order 3,1,2 must be preserved");

        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "1,2,3"}) == 0,
              "tp3 gpu-ids alone must succeed");
        check(resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({1, 2, 3}),
              "tp3 gpu-ids alone must keep 1,2,3");

        // Conflicting --gpus count vs --gpu-ids must fail with rc=2 in either order.
        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "1,2,3", "--gpus", "1"}) == 2,
              "tp3 gpu-ids 1,2,3 + gpus 1 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--gpus", "1", "--gpu-ids", "1,2,3", "--tp", "3"}) == 2,
              "reversed gpus 1 + gpu-ids 1,2,3 + tp3 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "1,2", "--gpus", "3"}) == 2,
              "tp3 gpu-ids 1,2 + gpus 3 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "2"}) == 2,
              "tp3 singleton --gpu-ids 2 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "1,1,2"}) == 2,
              "tp3 duplicate --gpu-ids must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpus", "1,2,3"}) == 2,
              "tp3 comma list in --gpus must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--gpu-ids", "1,2,3", "--gpus", "1"}) == 2,
              "no-tp conflicting --gpu-ids and --gpus must fail");
    }

    // P1 #2: --tp 3 / TUNDRA_TP=3 with --parallel ep/hybrid and unknown --placement must fail with rc=2.
    {
        NanoStage2State st;
        std::string err;
        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--parallel", "ep"}) == 2,
              "tp3 + parallel ep must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp=3", "--parallel=ep"}) == 2,
              "tp=3 + parallel=ep must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--parallel", "hybrid"}) == 2,
              "tp3 + parallel hybrid must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--parallel", "tp"}) == 0,
              "tp3 + parallel tp must succeed");
        check(resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({0, 1, 2}) && st.placement == "tp3",
              "tp3 + parallel tp stage2");

        guard.clear_all();
        set_test_env("TUNDRA_TP", "3");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--parallel", "ep"}) == 2,
              "TUNDRA_TP=3 + parallel ep must fail");
        guard.clear_all();
        set_test_env("STRATA_TP", "3");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--parallel", "ep"}) == 2,
              "STRATA_TP=3 + parallel ep must fail");
        guard.clear_all();
        set_test_env("TUNDRA_PARALLEL", "ep");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3"}) == 2,
              "tp3 + TUNDRA_PARALLEL=ep must fail");
        set_test_env("TUNDRA_TP", "3");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86"}) == 2,
              "TUNDRA_TP=3 + TUNDRA_PARALLEL=ep must fail");

        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--placement", "wrong"}) == 2,
              "tp3 + placement wrong must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "2", "--placement", "wrong"}) == 2,
              "tp2 + placement wrong must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "4", "--placement", "wrong"}) == 2,
              "tp4 + placement wrong must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--offload", "ram", "--placement", "wrong"}) == 2,
              "offload ram + placement wrong must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--placement", "wrong"}) == 2,
              "placement wrong alone must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--placement", "tp3", "--parallel", "ep"}) == 2,
              "placement tp3 + parallel ep must fail");
    }

    // Existing 14/14 native_entry CLI validation checks (9 negative + 5 positive + TP4 q6all default).
    {
        NanoStage2State st;
        std::string err;
        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "2", "--tp", "3"}) == 2,
              "duplicate --tp must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "2", "--placement", "tp4"}) == 2,
              "tp2 vs placement tp4 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "1", "--placement", "tp3"}) == 2,
              "tp1 vs placement tp3 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--placement", "split"}) == 2,
              "tp3 vs placement split must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--gpu-ids", "0,1"}) == 2,
              "tp3 vs 2 gpu-ids must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--ep", "2"}) == 2,
              "tp3 vs ep2 must fail");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3", "--offload", "ram"}) == 2,
              "tp3 vs offload ram must fail");
        set_test_env("TUNDRA_TP", "3");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--ep", "2"}) == 2,
              "TUNDRA_TP=3 vs ep2 must fail");
        guard.clear_all();
        set_test_env("TUNDRA_TP", "2");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--placement", "tp4"}) == 2,
              "TUNDRA_TP=2 vs placement tp4 must fail");

        guard.clear_all();
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "2"}) == 0 &&
                  resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({0, 1}) && st.placement == "tp2",
              "valid --tp 2");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3"}) == 0 &&
                  resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({0, 1, 2}) && st.placement == "tp3",
              "valid --tp 3");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "4"}) == 0 &&
                  resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.gpu_ids == std::vector<int>({0, 1, 2, 3}) && st.placement == "tp4" &&
                  st.dense_quant == "q6all",
              "valid --tp 4 keeps q6all default");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "4", "--weights", "fast"}) == 0 &&
                  resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.dense_quant.empty(),
              "valid --tp 4 --weights fast does not force q6all");
        set_test_env("TUNDRA_TP", "3");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86"}) == 0 &&
                  resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.tp_size == 3 && st.placement == "tp3",
              "valid TUNDRA_TP=3");
        guard.clear_all();
        set_test_env("TUNDRA_TP", "4");
        check(run_nano_sm86_entry({"tundra-nemochonk-sm86", "--tp", "3"}) == 0 &&
                  resolve_nano_stage2(g_captured_native_argv, st, err) &&
                  st.tp_size == 3 && st.placement == "tp3",
              "CLI --tp 3 overrides TUNDRA_TP=4");
    }

    // Direct stage-2 (nc_main.cpp) device resolver checks without native_entry mediation.
    {
        std::string err;
        std::vector<int> ids = {1, 2, 3};
        check(strata::nemochonk::nc_resolve_cli_devices(3, "auto", "fast", 3, true, ids, err) &&
                  ids == std::vector<int>({1, 2, 3}),
              "direct stage2 preserves explicit 1,2,3 when --gpus 3 matches");
        ids = {1, 2, 3};
        check(!strata::nemochonk::nc_resolve_cli_devices(3, "auto", "fast", 1, true, ids, err),
              "direct stage2 rejects --gpus 1 with 3 explicit ids");
        ids = {2};
        check(!strata::nemochonk::nc_resolve_cli_devices(3, "auto", "fast", -1, true, ids, err),
              "direct stage2 rejects singleton explicit id for --tp 3");
        ids = {2};
        check(strata::nemochonk::nc_resolve_cli_devices(0, "auto", "original", 1, true, ids, err) &&
                  ids == std::vector<int>({2}),
              "direct stage2 preserves explicit single gpu id with --gpus 1");
        ids = {0};
        check(!strata::nemochonk::nc_resolve_cli_devices(3, "wrong", "fast", -1, false, ids, err),
              "direct stage2 rejects unknown placement");
        check(!strata::nemochonk::nc_parse_gpu_ids_strict("1,,2", ids, err) &&
                  !strata::nemochonk::nc_parse_gpu_ids_strict("1,1,2", ids, err) &&
                  !strata::nemochonk::nc_parse_gpu_ids_strict("-1,2,3", ids, err),
              "direct stage2 rejects malformed/duplicate/negative gpu-ids");
    }
}

void test_native_entry_glimmer_sm86_cli() {
    ScopedTempDir tmp("tundra_glimmer_sm86_cli_test");
    const std::string f1 = (tmp.dir / "g1.lora.gguf").string();
    {
        std::ofstream out(f1, std::ios::binary);
        out << "GGUF";
    }
    ScopedLoraEnv guard;
    auto has_flag = [](const std::vector<std::string>& av, std::string_view key) {
        return std::find(av.begin(), av.end(), key) != av.end();
    };
    auto get_flag = [](const std::vector<std::string>& av, std::string_view key) -> std::string {
        for (std::size_t i = 1; i + 1 < av.size(); ++i) {
            if (av[i] == key) return av[i + 1];
        }
        return {};
    };

    // TP2, TP3, TP4 and TUNDRA_TP=3 translate cleanly to --tensor-degree with ordered --gpu-ids.
    guard.clear_all();
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "2"}) == 0 &&
              get_flag(g_captured_native_argv, "--tensor-degree") == "2",
          "glimmer sm86 --tp 2");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3"}) == 0 &&
              get_flag(g_captured_native_argv, "--tensor-degree") == "3",
          "glimmer sm86 --tp 3");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp=3", "--parallel", "4"}) == 0 &&
              get_flag(g_captured_native_argv, "--tensor-degree") == "3" &&
              get_flag(g_captured_native_argv, "--parallel") == "4",
          "glimmer sm86 --tp=3 --parallel 4");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--gpu-ids", "2,1,0"}) == 0 &&
              get_flag(g_captured_native_argv, "--tensor-degree") == "3" &&
              get_flag(g_captured_native_argv, "--gpu-ids") == "2,1,0",
          "glimmer sm86 --tp 3 --gpu-ids 2,1,0");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--gpu-ids=2,1,0", "--gpus=3"}) == 0 &&
              get_flag(g_captured_native_argv, "--gpu-ids") == "2,1,0" &&
              !has_flag(g_captured_native_argv, "--gpus"),
          "glimmer sm86 --tp 3 --gpu-ids=2,1,0 drops redundant --gpus=3");

    set_test_env("TUNDRA_TP", "3");
    check(run_glimmer_entry({"tundra-glimmer-sm86"}) == 0 &&
              get_flag(g_captured_native_argv, "--tensor-degree") == "3",
          "glimmer sm86 TUNDRA_TP=3");
    guard.clear_all();

    // Invalid TP degrees, duplicate/mismatched --gpu-ids, and EP conflicts fail with rc=2.
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "5"}) == 2, "glimmer sm86 --tp 5 must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp=0"}) == 2, "glimmer sm86 --tp=0 must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp"}) == 2, "glimmer sm86 bare --tp must fail");
    set_test_env("TUNDRA_TP", "5");
    check(run_glimmer_entry({"tundra-glimmer-sm86"}) == 2, "glimmer sm86 TUNDRA_TP=5 must fail");
    guard.clear_all();
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--gpu-ids", "1,1,1"}) == 2,
          "glimmer sm86 duplicate --gpu-ids must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--gpu-ids", "0,1"}) == 2,
          "glimmer sm86 mismatched --gpu-ids count must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "1", "--gpus", "2"}) == 2,
          "glimmer sm86 --tp 1 --gpus 2 must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--parallel", "ep"}) == 2,
          "glimmer sm86 --tp 3 --parallel ep must fail");

    // Active LoRA is accepted on 1 GPU and refused on TP > 1 / --gpus > 1 / multi-ID --gpu-ids; :0 is allowed.
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--gpu-ids", "2", "--lora", f1}) == 0,
          "glimmer sm86 single --gpu-ids 2 + active --lora must succeed");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "2", "--lora", f1}) == 2,
          "glimmer sm86 --tp 2 + active --lora must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--lora", f1}) == 2,
          "glimmer sm86 --tp 3 + active --lora must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--gpus", "2", "--lora", f1}) == 2,
          "glimmer sm86 --gpus 2 + active --lora must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--gpu-ids", "0,1", "--lora", f1}) == 2,
          "glimmer sm86 --gpu-ids 0,1 + active --lora must fail");
    check(run_glimmer_entry({"tundra-glimmer-sm86", "--tp", "3", "--lora", f1 + ":0"}) == 0,
          "glimmer sm86 --tp 3 + zero-scale --lora must succeed");
}
} // namespace
#endif

int main(int argc, char** argv) try {
    contracts();
#if defined(SM_GN_CORE) && defined(SM_GN_PLUGINS)
    test_native_entry_lora_bridge();
    test_native_entry_nano_sm86_cli();
    test_native_entry_glimmer_sm86_cli();
#endif
    if (argc != 1) {
        const bool glimmer = std::string(argv[1]) == "glimmer";
        check((argc == 5 && (glimmer || std::string(argv[1]) == "nano")) || (argc == 7 && glimmer),
              "expected: glimmer|nano MODEL DRAFT_OR_PROFILE IDS [CVEC NATIVE_IDS]");
        live(glimmer, argv[2], argv[3], argv[4], argc == 7 ? argv[5] : nullptr, argc == 7 ? argv[6] : nullptr);
    }
    std::cout << "adapter_glimmer_nano_test PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "adapter_glimmer_nano_test FAIL: " << e.what() << '\n';
    return 1;
}
