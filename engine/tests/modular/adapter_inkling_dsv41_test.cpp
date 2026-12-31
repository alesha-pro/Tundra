// SPDX-License-Identifier: MIT
#include "inkling_adapter.hpp"
#include "dsv41_adapter.hpp"
#include "looped_plugin.hpp"
#include "native_session.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "tundra/plugins/hook_chain.hpp"
#include "../../src/dsv41/ds4_engram_io.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#ifdef TUNDRA_MODEL_EXPERTS
#include "tundra/experts/tiered_expert_store.hpp"
#endif
#ifdef TUNDRA_LOOPED_CUDA
#include "../../../downstream/looped/identity.hpp"
#include "strata/kernels/control_bank.hpp"
#endif
#if defined(TUNDRA_LOOPED_CUDA) || defined(TUNDRA_MODEL_EXPERTS)
#include <cuda_runtime_api.h>
#endif

namespace {
using namespace tundra;
using namespace tundra::core;
using namespace tundra::plugins;
using namespace tundra::adapters;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input was accepted");
}
struct TestSession final : adapters::detail::NativeSession {
    std::vector<int> consumed, saved;
    TestSession() : NativeSession({}, {}, InklingAdapter{}.capabilities(), false) {
        vocab = 32;
        capacity = 16;
    }
    void clear() override { consumed.clear(); }
    bool save(int) override { saved = consumed; return true; }
    bool restore(int) override { consumed = saved; return true; }
    int feed(std::span<const int32_t> ids, int pos) override {
        check(int(consumed.size()) == pos, "duplicate or missing anchor");
        consumed.insert(consumed.end(), ids.begin(), ids.end());
        return ids.back() + 1;
    }
    std::vector<int32_t> generate(int anchor, int pos, bool batch) override {
        int t = feed({&anchor, 1}, pos);
        if (!batch) return {t};
        return {t, feed({&t, 1}, pos + 1)};
    }
};
struct Drafter final : ISpecDrafterPlugin {
    bool bad = false, committed = false;
    std::string_view name() const noexcept override { return "dfly"; }
    DrafterTraits traits() const noexcept override { return {DrafterKind::DFly, 5, 5}; }
    int propose_tree(const DraftRequest& r, DraftTree* tree) override {
        check(r.history_len == 3 && r.history[2] == 7 && r.max_nodes == 5, "B6 budget/history");
        for (int i = 0; i < 5; ++i) tree->nodes[i] = {8 + i, i - 1, 0, uint16_t(i + 1)};
        if (bad) tree->nodes[2].parent = 2;
        return tree->count = 5;
    }
    void commit_accepted(const DraftTree&, const int32_t* ids, int n, int32_t next) override {
        committed = n == 2 && ids[0] == 0 && ids[1] == 1 && next == 22;
    }
};
struct Vector final : IControlVectorPlugin {
    std::string_view name() const noexcept override { return "test"; }
    LayerSet layers() const noexcept override { return LayerSet::range(3, 4); }
    void on_layer_residual(int, void* ptr, int n, int width, int type, void*) override {
        check(n == 1 && width == 1 && type == kHiddenF32, "residual geometry");
        *static_cast<float*>(ptr) += 2;
    }
};
void host() {
    InklingAdapter ink;
    DeepSeekV41Adapter ds;
    auto& registry = AdapterRegistry::instance();
    check(registry.find_by_family("inkling") && registry.find_by_family("dsv41"), "family registration");
    check(PluginRegistry::global().contains(PluginKind::LoopedAdapter, "looped"), "loop registration");
    check(ink.probe_gguf("inkling2_loop", "") && ink.probe_gguf("inkling2", "") &&
          !ink.probe_gguf("clip", "inkling.gguf"), "inkling probe");
    check(ds.probe_gguf("deepseek41", "") && !ds.probe_gguf("deepseek_v41_dfly_b6", "") &&
          !ds.probe_gguf("dflash", "deepseek.gguf"), "target vs sidecar");
    for (auto caps : {ink.capabilities(), ds.capabilities()}) {
        check(caps.is_moe && caps.supports_vision && caps.supports_tools &&
              caps.supports_thinking && caps.supports_prompt_cache, "default capabilities");
    }
    check(ink.capabilities().native_specdec == SpecDecKind::DSpark &&
          ds.capabilities().native_specdec == SpecDecKind::DFly, "native drafter selection");
    ExecutionConfig c;
    c.model_path = "missing/base.gguf";
    RuntimeContext ctx{&c};
    c.parallel_mode = ParallelMode::Hybrid;
    rejects([&]{ adapters::detail::prepare(ctx, ink.capabilities()); });
    c.parallel_mode = ParallelMode::Single;
    c.tp_degree = 2;
    check(ink.capabilities().supports_tp, "inkling TP2 capability");
#if defined(TUNDRA_MODEL_PARALLEL) || defined(TUNDRA_MODEL_EXPERTS)
    const auto tp_cfg = adapters::detail::prepare(ctx, ink.capabilities());
    check(tp_cfg.parallel_mode == ParallelMode::TP && tp_cfg.tp_degree == 2, "inkling TP2 prepare");
#else
    rejects([&]{ adapters::detail::prepare(ctx, ink.capabilities()); });
#endif
    c.tp_degree = 1;
    c.ep_degree = 4;
    rejects([&]{ adapters::detail::prepare(ctx, ink.capabilities()); });
    c.ep_degree = 1;
    rejects([&]{ ink.create_session({}); });
    c.specdec_kind = SpecDecKind::DFly;
    rejects([&]{ ink.create_session(ctx); });
    c.specdec_kind = SpecDecKind::DSpark;
    rejects([&]{ ds.create_session(ctx); });
    c.tp_degree = 3;
    rejects([&]{ ink.create_session(ctx); });
    c.tp_degree = 1;
    c.drafter_path = "ignored.gguf";
    c.specdec_kind = SpecDecKind::Off;
    c.vision_path = "ignored.gguf";
    c.defaults.vision = false;
    for (auto tier : {OffloadTier::VRAM, OffloadTier::RAM, OffloadTier::NVMe}) {
        c.offload_tier = tier;
        const auto cfg = adapters::detail::prepare(ctx, ds.capabilities());
        check(cfg.offload_tier == tier && cfg.drafter_path.empty() && cfg.vision_path.empty(), "tier/opt-out");
    }
    // Phase 2C: DeepSeek-V4.1-Flash accepts --lora (TP1 always, TP2/TP4 when parallel built); Inkling rejects --lora.
#ifdef TUNDRA_MODEL_PARALLEL
    for (int tp : {1, 2, 4}) {
#else
    for (int tp : {1}) {
#endif
        ExecutionConfig lc;
        lc.model_path = "missing/base.gguf";
        lc.tp_degree = tp;
        lc.lora_adapters = {{"a.lora.gguf", 0.5f, true}, {"b.lora.gguf", 0.0f, true}};
        const auto cfg = adapters::detail::prepare({&lc}, ds.capabilities());
        check(cfg.tp_degree == tp && cfg.lora_adapters.size() == 2 &&
                  cfg.lora_adapters[0].scale == 0.5f && cfg.lora_adapters[1].scale == 0.0f,
              "dsv41 TP LoRA accept");
    }
    {
        ExecutionConfig bad_lc;
        bad_lc.model_path = "missing/base.gguf";
        bad_lc.lora_adapters = {{"", 1.0f, false}};
        rejects([&]{ adapters::detail::prepare({&bad_lc}, ds.capabilities()); });
        bad_lc.lora_adapters = {{"a.lora.gguf", 1.0f, true}};
        rejects([&]{ adapters::detail::prepare({&bad_lc}, ink.capabilities()); });
    }
    TestSession session;
    int32_t prompt[]{5, 6};
    std::vector<int32_t> out;
    check(!session.prefill(nullptr, 1) && session.prefill(prompt, 2), "prompt validation");
    check(session.decode_step() == 7 && session.decode_step(&out) == 8 &&
          out == std::vector<int32_t>({8,9}), "speculative accepted IDs");
    check(session.prefill(prompt, 1) && session.consumed == std::vector<int>({5,6,7,8,9,5}), "append after verification");
    session.reset_kv(6);
    check(session.decode_step() == 6, "cached prediction");
    session.reset_kv(2);
    check(session.decode_step() == 7, "prefix replay");
    rejects([&]{ session.reset_kv(4); });
    session.reset_kv();
    check(session.decode_step() < 0, "cleared prediction");
    Drafter drafter;
    Vector control;
    HookChain chain;
    check(chain.attach(&drafter) && chain.attach(&control), "hook registration");
    c.specdec_kind = SpecDecKind::DFly;
    ctx.hooks = &chain;
    adapters::detail::SessionHooks hooks(ctx, c, ds.capabilities(), false);
    int32_t history[]{5, 6, 7};
    check(hooks.draft(history, 32, 12) == std::vector<int>({8,9,10,11,12}), "DFly2 chain");
    hooks.commit(2, 22);
    check(drafter.committed, "DFly2 commit");
    drafter.bad = true;
    rejects([&]{ hooks.draft(history, 32, 5); });
    float x = 1;
    for (int i = 2; i <= 4; ++i) hooks.layers()->after_layer(i, i, &x, 1, 1, nullptr);
    check(x == 3, "control residual applied exactly once");
    std::cout << "PASS registry, capabilities, routing, hooks, DFly chain, KV replay\n";
}

// Run from a checkout on the target filesystem. This checks actual async I/O
// and scale offsets, not the availability of the full model's Engram table.
void engram(const char* path) {
    using namespace strata::ds4;
    std::ifstream input(path, std::ios::binary);
    std::array<uint8_t, 4096> reference{}, read{};
    check(bool(input.read(reinterpret_cast<char*>(reference.data()), reference.size())), "Engram fixture");
    EgReader reader;
    reader.start({path}, 2, {1});
    EgBatch batch;
    for (unsigned i = 0; i < 32; ++i) {
        const auto offset = (i * 13 % 32) * 128;
        batch.reads.push_back({0, offset, 124, read.data()+offset, read.data()+offset+124,
                               false, 0, offset+124, 4});
    }
    reader.submit(batch);
    reader.wait(batch);
    check(std::all_of(batch.ok.begin(), batch.ok.end(), [](int ok){return ok == 1;}) &&
          reference == read, "asynchronous Engram rows");
    batch.clear();
    read.fill(0);
    for (unsigned i = 0; i < 32; ++i)
        batch.reads.push_back({0, i * 128, 128, read.data() + i * 128});
    reader.submit(batch);
    reader.wait(batch);
    check(std::all_of(batch.ok.begin(), batch.ok.end(), [](int ok){return ok == 1;}) &&
          reference == read && !reader.check_bad_.load(), "direct Engram rows");
    std::cout << "PASS Engram reader 32/32 split rows, 32/32 contiguous, direct cross-checks="
              << reader.check_n_.load() << '\n';
}

void b6(const char* path) {
    ModuleManifest m;
    auto result = inspect_gguf_file(path, m);
    if (!result) throw std::runtime_error(result.message);
    std::int64_t block = 0;
    const auto* field = m.find("dfly.block_size");
    check(m.architecture == "deepseek_v41_dfly_b6" && field && field->to_int64(block)
          && block == 6 && !m.tensors.empty(), "DFly2 B6 geometry");
    std::cout << "PASS DFly2 B6 manifest: " << m.tensors.size() << " tensors, block=" << block << '\n';
}

#ifdef TUNDRA_MODEL_EXPERTS
struct Predictor final : IExpertPredictorPlugin {
    int32_t id = 1;
    std::string_view name() const noexcept override { return "fixture"; }
    int lookahead() const noexcept override { return 1; }
    ExpertPrediction on_layer_lookahead(int layer, const void*, int, void*) override {
        return {&id, 1, layer+1, false};
    }
};
void tiered(const char* path) {
    using namespace tundra::experts;
    std::array<uint8_t, 1024> expected{}, observed{};
    std::ifstream f(path, std::ios::binary);
    check(bool(f.seekg(3072).read(reinterpret_cast<char*>(expected.data()), expected.size())), "NVMe fixture");
    for (bool direct : {false, true}) {
        ExecutionConfig c;
        c.offload_tier = OffloadTier::NVMe;
        c.nvme_direct_io = direct;
        c.vram_hot_slots = c.vram_live_ring_slots = 1;
        c.cpu_lane_threads = 1;
        auto file = std::make_shared<NvmeDirectStream>(path, 1024, direct);
        std::vector<ExpertSource> sources(4);
        for (int i = 0; i < 4; ++i) {
            sources[i].bytes = 1024;
            sources[i].file = file;
            sources[i].offset = 1024*i;
        }
        TieredExpertStore store(c, 2, 2, std::move(sources));
        Predictor predictor;
        HookChain chain;
        check(chain.attach(&predictor), "predictor registration");
        RuntimeContext ctx{&c, nullptr, &store, &chain};
        adapters::detail::SessionHooks hooks(ctx, c, DeepSeekV41Adapter{}.capabilities(), false);
        cudaStream_t stream{};
        check(cudaStreamCreate(&stream) == cudaSuccess, "prefetch stream");
        hooks.before_route(0, 0, nullptr, 1, 0, stream);
        int slot = store.slot(1, 1);
        check(slot != MISS, "predictor prefetch miss");
        store.with_device_view(stream, [&](DeviceCache v) {
            check(cudaMemcpyAsync(observed.data(), v.base + slot * v.stride, observed.size(),
                                  cudaMemcpyDeviceToHost, stream) == cudaSuccess, "read slot");
        });
        check(cudaStreamSynchronize(stream) == cudaSuccess && expected == observed, "expert bytes");
        check(!direct || (file->direct() && file->direct_reads()), "no direct read");
        cudaStreamDestroy(stream);
        std::cout << "PASS predictor to tiered store, direct=" << direct << ", reads=" << file->direct_reads() << '\n';
    }
}
#endif

// Optional live mode. Read one prompt and one reference (space-separated
// IDs, one line each). A second check exercises native checkpoint restore.
void live(const char* family, const char* path, const char* drafter) {
    ExecutionConfig c;
    c.model_path = path;
    if (std::string_view(drafter) == "off") c.specdec_kind = SpecDecKind::Off;
    else c.drafter_path = drafter;
    if (std::string_view(family) == "dsv41") c.offload_tier = OffloadTier::NVMe;
    auto* adapter = AdapterRegistry::instance().find_by_family(family);
    check(adapter != nullptr, "unknown model family");
    auto s = adapter->create_session({&c});
    auto row = []{
        std::string line;
        std::getline(std::cin, line);
        std::istringstream input(line);
        std::vector<int32_t> ids;
        for (int id; input >> id;) ids.push_back(id);
        return ids;
    };
    while (std::cin.peek() != EOF) {
        auto prompt = row(), reference = row();
        check(!prompt.empty() && !reference.empty(), "missing reference");
        s->reset_kv();
        using clock = std::chrono::steady_clock;
        auto start = clock::now();
        check(s->prefill(prompt.data(), prompt.size()), "prefill");
        auto prefilled = clock::now();
        std::vector<int32_t> ids;
        std::size_t count = 0, rounds = 0;
        while (count < reference.size()) {
            int id = s->decode_step(&ids);
            check(!ids.empty() && id == ids.front(), "decode");
            for (int token : ids) {
                if (count == reference.size()) break;
                if (token != reference[count]) throw std::runtime_error("token mismatch at " + std::to_string(count));
                ++count;
            }
            ++rounds;
        }
        auto done = clock::now();
        s->reset_kv(prompt.size());
        check(s->decode_step() == reference.front(), "checkpoint replay");
        std::cout << "PASS " << count << "/" << count << " rounds=" << rounds
                  << " pp=" << prompt.size()/std::chrono::duration<double>(prefilled-start).count()
                  << " tg=" << (count-1)/std::chrono::duration<double>(done-prefilled).count() << std::endl;
    }
}
#ifdef TUNDRA_LOOPED_CUDA
void scaled_bank(const char* gguf) {
    constexpr int width = 2304, layers = 24, visits = 48;
    const auto bank = strata::kernels::ControlBank::load(gguf, width, layers, visits);
    check(bank.points == visits, "expected a visit bank");
    int visit = 0;
    auto row = [&]{ return bank.directions.data() + visit * bank.k * width; };
    while (visit < visits && std::all_of(row(), row()+width, [](float x){ return x == 0; })) ++visit;
    check(visit < visits, "empty directions");
    const int layer = visit < 6 ? visit : visit < 42 ? 6 + (visit-6)%12 : visit-24;
    ExecutionConfig c;
    c.control_vectors.push_back({gguf, .5f, layer, layer});
    c.device_ids = {0};
    adapters::detail::SessionHooks hooks({&c}, c, InklingAdapter{}.capabilities(), false);
    float* x = nullptr;
    check(cudaMallocManaged(reinterpret_cast<void**>(&x), width*sizeof(float)) == cudaSuccess, "bank allocation");
    std::copy_n(row(), width, x);
    hooks.after_layer((layer+1)%layers, visit, x, 1, width, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess && std::equal(row(), row()+width, x), "slice leaked");
    hooks.after_layer(layer, visit, x, 1, width, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "visit projection");
    for (int i=0; i<width; ++i)
        check(std::abs(x[i] - row()[i]*(1.f-.5f*bank.scale)) < 1e-5f, "incorrect scaled projection");
    cudaFree(x);
    std::cout << "PASS Inkling scaled and sliced visit bank on GPU\n";
}

void looped(const char* gguf) {
    ModelGeometry base{"qwen4exp", 48, 32};
    PluginCreateInfo info{PluginKind::LoopedAdapter, "looped", gguf, {}, nullptr, &base};
    LoopedPlugin plugin(info);
    strata::core::SessionInputs inputs;
    ampere::looped::inputs(inputs, strata::kernels::loop_adapter());
    check(inputs.loop_adapter == gguf, "Looped cache identity");
    HookChain chain;
    check(chain.attach(&plugin) && chain.plan_loop(0).visits(16) == 2 && !chain.plan_loop(1).loops(), "loop plan");
    float* data = nullptr;
    check(cudaMallocManaged(reinterpret_cast<void**>(&data), 128 * sizeof(float)) == cudaSuccess, "loop test allocation");
    std::fill_n(data, 128, 3.f);
    chain.block_residual({16, 0, 2, data, 1, 128});
    check(cudaDeviceSynchronize() == cudaSuccess, "anchor");
    std::fill_n(data, 128, 7.f);
    chain.block_residual({16, 1, 2, data, 1, 128});
    check(cudaDeviceSynchronize() == cudaSuccess, "loop mixer");
    // Fixture: entry gates = 0, mixer delta_kappa = 0.5 and gamma = 0.
    check(std::all_of(data, data+128, [](float v){return v == 4.5f;}), "loop residual");
    cudaFree(data);
    std::cout << "PASS Looped GGUF anchor and mixer on GPU\n";
}
#endif
} // namespace

int main(int argc, char** argv) try {
    host();
    if (argc == 1) return 0;
    if (argc == 3 && std::string_view(argv[1]) == "engram") { engram(argv[2]); return 0; }
    if (argc == 3 && std::string_view(argv[1]) == "b6") { b6(argv[2]); return 0; }
#ifdef TUNDRA_MODEL_EXPERTS
    if (argc == 3 && std::string_view(argv[1]) == "tiered") { tiered(argv[2]); return 0; }
#endif
#ifdef TUNDRA_LOOPED_CUDA
    if (argc == 3 && std::string_view(argv[1]) == "looped") { looped(argv[2]); return 0; }
    if (argc == 3 && std::string_view(argv[1]) == "scaled") { scaled_bank(argv[2]); return 0; }
#endif
    if (argc != 4) throw std::invalid_argument("expected FAMILY MODEL DRAFTER|off or looped FIXTURE");
    live(argv[1], argv[2], argv[3]);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
