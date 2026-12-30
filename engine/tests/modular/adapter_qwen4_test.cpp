// SPDX-License-Identifier: MIT
#include "qwen4_adapter.hpp"
#ifdef TUNDRA_QWEN4_HOOKS
#include "qwen4_runtime.hpp"
#endif
#ifdef TUNDRA_QWEN4_GPU_RUNTIME
#include "strata/artifact/gguf_reader.hpp"
#include <cstring>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

using namespace tundra;
using namespace tundra::adapters;
using Kind = core::SpecDecKind;

namespace {
void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid input accepted");
}
#ifdef TUNDRA_QWEN4_HOOKS
void hook_test() {
    struct Control final : plugins::IControlVectorPlugin {
        std::string_view name() const noexcept override { return "test"; }
        plugins::LayerSet layers() const noexcept override { return plugins::LayerSet::range(3, 4); }
        void on_layer_residual(int, void* p, int n, int d, int type, void*) override {
            check(type == plugins::kHiddenF32 && n == 4 && d == 2048, "HC residual layout");
            *static_cast<float*>(p) += 1;
        }
    } control;
    struct Predictor final : plugins::IExpertPredictorPlugin {
        int id = 17;
        std::string_view name() const noexcept override { return "lookahead"; }
        int lookahead() const noexcept override { return 1; }
        plugins::ExpertPrediction on_layer_lookahead(int l, const void*, int, void*) override {
            return {&id, 1, l+1, false};
        }
    } predictor;
    struct Sink final : plugins::IExpertPrefetchSink {
        int target = -1;
        void request_prefetch(int l, const int32_t* ids, int n) noexcept override {
            if (n == 1 && ids[0] == 17) target = l;
        }
    } sink;
    plugins::HookChain chain;
    check(!qwen4_layer_hooks(&chain).predict && !qwen4_layer_hooks(nullptr).residual, "empty hooks");
    chain.set_prefetch_sink(&sink);
    check(chain.attach(&predictor) && chain.attach(&control), "plugin registration");
    auto hooks = qwen4_layer_hooks(&chain);
    float x = 0;
    hooks.predict(hooks.user, 2, &x, 1, nullptr);
    hooks.residual(hooks.user, 2, &x, 4, 2048, nullptr);
    hooks.residual(hooks.user, 3, &x, 4, 2048, nullptr);
    check(x == 1 && sink.target == 3, "predictor or control layer");
    chain.clear();
}
#endif
#ifdef TUNDRA_QWEN4_GPU_RUNTIME
void gpu_test(int ngpu, const char* ple, const char* vector_path) {
    check(ngpu == 1 || ngpu == 2 || ngpu == 4, "GPU count");
    core::ExecutionConfig c;
    c.model_path = "Qwen4-35B-A3B.gguf";
    c.parallel_mode = ngpu == 1 ? core::ParallelMode::Single : core::ParallelMode::Hybrid;
    c.tp_degree = c.ep_degree = ngpu;
    for (int r = 0; r < ngpu; ++r) c.device_ids.push_back(r);
    auto plan = qwen4_plan(c);
    parallel::ParallelismEngine engine(c);
    auto cuda = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); };
    std::vector<float*> outputs(ngpu);
    for (int r = 0; r < ngpu; ++r) {
        Qwen4GpuRank rank(engine, nullptr, plan, r);
        check(rank.shard().expert_range.first == r * 256 / ngpu, "EP group rank");
        cuda(cudaSetDevice(r));
        cuda(cudaMalloc(reinterpret_cast<void**>(&outputs[r]), 2048 * sizeof(float)));
        std::vector<float> input(2048, float(r+1));
        cuda(cudaMemcpy(outputs[r], input.data(), 2048 * sizeof(float), cudaMemcpyHostToDevice));
    }
    cuda(cudaSetDevice(0));
    if (ngpu == 1) {
        using namespace experts;
        // Real Lite dimensions, top-8 on a single token. Force seven cold
        // experts and compare to the same eight weights resident on device.
        Projection gate{Quant::Q8_0,2048,512};
        Projection up{Quant::Q8_0,2048,512,gate.end()};
        SwiGLU op{gate, up, {Quant::Q8_0,512,2048,up.end()}};
        std::vector<uint8_t> blob(op.end(), 1);
        for (std::size_t i = 0; i < blob.size(); i += 34) {
            blob[i] = 0;
            blob[i+1] = 0x20;
        }
        std::vector<Act32> x(64);
        for (auto& b : x) {
            b.scale = 1.f / 64;
            for (auto& q : b.q) q = 1;
        }
        Route routes[8];
        for (int k = 0; k < 8; ++k) routes[k] = {k, 0.125f};
        Act32* dx;
        float* output;
        cuda(cudaMalloc(reinterpret_cast<void**>(&dx), x.size() * sizeof(Act32)));
        cuda(cudaMalloc(reinterpret_cast<void**>(&output), 2048 * sizeof(float)));
        cuda(cudaMemcpy(dx, x.data(), x.size()*sizeof(Act32), cudaMemcpyHostToDevice));
        std::vector<float> ref, out(2048);
        for (auto tier : {core::OffloadTier::VRAM, core::OffloadTier::RAM}) {
            c.offload_tier = tier;
            c.vram_hot_slots = c.vram_live_ring_slots = 1;
            c.cpu_lane_threads = 2;
            ExpertSource source{};
            source.bytes = blob.size();
            source.host = blob.data();
            TieredExpertStore store(c, 1, 8, std::vector<ExpertSource>(8, source));
            auto misses = Qwen4GpuRank(engine, &store, plan, 0).routed_row(
                0, routes, op, x.data(), dx, output, engine.stream(0));
            cuda(cudaStreamSynchronize(engine.stream(0)));
            cuda(cudaMemcpy(out.data(), output, 2048*sizeof(float), cudaMemcpyDeviceToHost));
            if (ref.empty()) {
                check(!misses && out[0] > 0, "resident SwiGLU");
                ref = out;
            } else {
                check(misses == 7, "cold expert count");
                for (int i = 0; i < 2048; ++i) check(std::abs(out[i]-ref[i]) < 1e-5f, "RAM fallback");
                std::cout << "SwiGLU CPU misses=" << misses << " ISA=" << store.cpu_isa() << '\n';
            }
        }
#ifdef TUNDRA_QWEN4_GPU_PLUGINS
        if (vector_path) {
            plan.config.control_vectors = {{vector_path, 1.f, 1, 39}};
            Qwen4SessionHooks chain(plan, nullptr);
            auto hooks = qwen4_layer_hooks(&chain);
            check(hooks.residual, "GPU ControlBank");
            cuda(cudaMemset(output, 0, 2048*sizeof(float)));
            for (int l = 1; l < 40; ++l)
                hooks.residual(hooks.user, l, output, 1, 2048, engine.stream(0));
            cuda(cudaStreamSynchronize(engine.stream(0)));
            cuda(cudaMemcpy(out.data(), output, 2048*sizeof(float), cudaMemcpyDeviceToHost));
            check(std::any_of(out.begin(), out.end(), [](float f){return std::isfinite(f) && f != 0;}), "steering");
            std::cout << "ControlBank: active\n";
        }
#else
        (void) vector_path;
#endif
        cuda(cudaFree(output));
        cuda(cudaFree(dx));
    }
    Qwen4GpuRank(engine, nullptr, plan, 0).combine_output(outputs.data(), 1);
    cuda(cudaStreamSynchronize(engine.stream(0)));
    for (int r = 0; r < ngpu; ++r) {
        cuda(cudaSetDevice(r));
        std::vector<float> out(2048);
        cuda(cudaMemcpy(out.data(), outputs[r], 2048 * sizeof(float), cudaMemcpyDeviceToHost));
        for (auto value : out) check(value == ngpu * (ngpu+1) / 2, "row parallel output");
        cuda(cudaFree(outputs[r]));
    }
    cuda(cudaSetDevice(0));
    if (!ple) return;
    strata::GgufFile gguf(ple);
    const auto* table = gguf.find("per_layer_token_embd.weight");
    check(table && table->shape.size() == 2, "PLE tensor");
    auto rows = table->shape[1], bytes = strata::tensor_payload_bytes(*table) / rows;
    uint64_t ids[] = {0, 17, rows-1, 17};
    for (bool direct : {false, true}) {
        c.nvme_direct_io = direct;
        Qwen4PleRows ple_rows(c, ple, gguf.data_start() + table->offset, rows, bytes);
        void* buffer;
        cuda(cudaMalloc(&buffer, 4 * bytes));
        ple_rows.gather(ids, 4, buffer, engine.stream(0));
        cuda(cudaStreamSynchronize(engine.stream(0)));
        std::vector<uint8_t> data(4 * bytes);
        cuda(cudaMemcpy(data.data(), buffer, data.size(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4; ++i)
            check(!std::memcmp(data.data() + i*bytes, gguf.tensor_data(*table) + ids[i]*bytes, bytes), "PLE row");
        cuda(cudaFree(buffer));
        std::cout << "PLE direct=" << ple_rows.file.direct() << " reads=" << ple_rows.file.direct_reads() << '\n';
    }
}
#endif
void check_plan(Qwen4Shape shape, GdnOrder order, int tp, int ep) {
    bool lite = shape == Qwen4Shape::Lite;
    const int values = lite ? 32 : 48;
    std::vector<int> heads(values), hist((32 + values) * 128 * 3), queries(lite ? 16 : 24), kv(2);
    auto mark = [](std::vector<int>& counts, Qwen4Range r) {
        for (int i = r.first; i < r.first + r.count; ++i) ++counts.at(i);
    };
    for (int t = 0; t < tp; ++t) {
        auto p = qwen4_tp_shard_plan(shape, tp, ep, t, 0, order);
        check(p.layers == (lite ? 40 : 48) && p.state_stride == 128 * values, "shape");
        int gdn = 0, full = 0;
        for (int l = 0; l < p.layers; ++l) {
            check(p.full_attention(l) == (l % 4 == 3), "layer type");
            check(p.state_ordinal(l) == (p.full_attention(l) ? full++ : gdn++), "state ordinal");
        }
        check(gdn == (lite ? 30 : 36) && full == (lite ? 10 : 12), "state counts");
        mark(queries, p.query); mark(kv, p.kv);
        for (int q = p.query.first; q < p.query.first + p.query.count; ++q)
            check(p.kv.contains(q / (lite ? 8 : 12)), "orphaned GQA query");
        mark(hist, p.q_history); mark(hist, p.k_history);
        for (auto s : p.gdn) {
            mark(heads, s.values); mark(hist, s.conv_history);
            for (int v = s.values.first; v < s.values.first + s.values.count; ++v) {
                check(p.keys.contains(order == GdnOrder::Tiled ? v % 16 : v / (values / 16)), "GDN pair");
                check(s.state_row.contains(v * 128 + 127), "GDN state");
                check(s.conv_history.contains(((32 + v) * 128 + 127) * 3 + 2), "ShortConv history");
            }
        }
    }
    for (auto* group : {&heads, &hist, &queries, &kv})
        for (int n : *group) check(n == (group == &kv && tp == 4 ? 2 : 1), "gap or overlap");
    for (int e = 0; e < ep; ++e) {
        auto p = qwen4_tp_shard_plan(shape, tp, ep, 0, e, order);
        for (int i = 0; i < p.experts; ++i)
            check(p.expert_range.contains(i) == (p.expert_owner(i) == e), "EP owner");
        rejects([&]{ p.expert_owner(p.experts); });
        rejects([&]{ p.state_ordinal(-1); });
    }
}
void host() {
    Qwen4Adapter adapter;
    auto caps = adapter.capabilities();
    check(caps.family_id == "qwen4" && caps.supports_vision && caps.supports_prompt_cache &&
          caps.supports_tools && caps.supports_thinking && caps.supports_tp && caps.supports_ep &&
          caps.supports_hybrid_parallel && caps.is_moe, "capabilities");
    for (auto arch : {"qwen4exp", "qwen4_moe", "q4_lite", "flash_next", "qwen4exp_q4_lite"})
        check(adapter.probe_gguf(arch, ""), "probe");
    check(adapter.probe_gguf("", "Qwen3.8-Flash-Next-Q4.gguf"), "Flash-Next fallback");
    check(!adapter.probe_gguf("qwen35moe", "Qwen4-35B-A3B.gguf"), "architecture wins");
    check(!adapter.probe_gguf("", "Qwen3.6-35B-A3B.gguf"), "unrelated model");
    for (auto shape : {Qwen4Shape::Lite, Qwen4Shape::FlashNext})
        for (auto order : {GdnOrder::Tiled, GdnOrder::Grouped})
            for (int tp : {1,2,4}) for (int ep : {1,2,4}) check_plan(shape, order, tp, ep);
    rejects([]{ qwen4_tp_shard_plan(Qwen4Shape::Lite, 3, 1, 0, 0); });
    rejects([]{ qwen4_tp_shard_plan(Qwen4Shape::FlashNext, 2, 2, 2, 0); });
    rejects([&]{ adapter.create_session({}); });
    core::ExecutionConfig c;
    c.model_path = "Qwen4-35B-A3B.gguf";
    c.drafter_path = "draft.pack";
    c.control_vectors = {{"a.gguf", 0.5f, 1, 39}, {"b.gguf", 1.f, 1, 39}};
    c.offload_tier = core::OffloadTier::NVMe;
    auto p = qwen4_plan(c);
    auto a = qwen4_native_args(p, {"--serve", "--prompt-cache", "9"});
    auto has = [&](const char* word) { return std::find(a.begin(), a.end(), word) != a.end(); };
    check(c.specdec_kind == Kind::Auto && p.config.specdec_kind == Kind::DFlash2 &&
          has("dflash2") && has("block-input") && has("--vision") && has("direct") &&
          has("a.gguf:0.5,b.gguf:1") && std::count(a.begin(),a.end(),"--prompt-cache") == 1, "auto");
    check(has("--prefill") && has("auto"), "automatic prefill");
    c.control_vectors = {{"steer.gguf", -0.5f, 0, 0}};
    a = qwen4_native_args(qwen4_plan(c), {"--prefill", "512"});
    auto range = std::find(a.begin(), a.end(), "--control-vector-layer-range");
    check(has("steer.gguf:-0.5") && range != a.end() && a.end() - range >= 3 &&
          range[1] == "0" && range[2] == "0", "signed steering at layer zero");
    check(std::count(a.begin(), a.end(), "--prefill") == 1 && has("512"), "explicit prefill");
    c.specdec_kind = Kind::Off;
    c.defaults.vision = false;
    c.defaults.prompt_cache = false;
    c.nvme_direct_io = false;
    a = qwen4_native_args(qwen4_plan(c), {"--serve", "--vision", "--prompt-cache", "9"});
    check(!has("--draft") && !has("--vision") && has("mmap") && !has("9"), "disabled defaults");
    c.specdec_kind = Kind::MTP;
    c.drafter_path = "mtp-rt";
    a = qwen4_native_args(qwen4_plan(c), {});
    check(has("--mtp") && has("mtp-rt") && !has("dflash2"), "explicit MTP");
    c.specdec_kind = Kind::DFly;
    rejects([&]{ qwen4_plan(c); });
    c.specdec_kind = Kind::DFlash2;
    c.drafter_path.clear();
    rejects([&]{ qwen4_plan(c); });

    // P1-A & P1-B: qwen4_translate_entry_args preserves base argv 1:1 with/without --lora and rejects qwen35moe.
    {
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path root = fs::temp_directory_path() / ("tundra_q4_entry_test_" + std::to_string(stamp));
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
        } cleanup{root};

        auto write_minimal_gguf = [](const fs::path& path, std::string_view arch, uint64_t embd = 2048) {
            fs::create_directories(path.parent_path());
            std::vector<uint8_t> buf;
            auto u32 = [&](uint32_t v) {
                for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
            };
            auto u64 = [&](uint64_t v) {
                for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
            };
            auto str = [&](std::string_view s) {
                u64(s.size());
                buf.insert(buf.end(), s.begin(), s.end());
            };
            buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
            u32(3u);
            u64(0ULL);
            const uint64_t n_kv = arch.empty() ? 0ULL : 2ULL;
            u64(n_kv);
            if (!arch.empty()) {
                str("general.architecture");
                u32(8u);
                str(arch);
                str(std::string(arch) + ".embedding_length");
                u32(4u);
                u32(static_cast<uint32_t>(embd));
            }
            while (buf.size() % 32u != 0u) buf.push_back(0u);
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        };

        auto write_df2p = [](const fs::path& path, int hidden) {
            fs::create_directories(path.parent_path());
            const std::string idx = "cfg hidden " + std::to_string(hidden) + "\n";
            std::array<uint32_t, 3> hdr{};
            std::memcpy(&hdr[0], "DF2P", 4);
            hdr[1] = 1u;
            hdr[2] = static_cast<uint32_t>(idx.size());
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(hdr.data()), 12);
            out.write(idx.data(), static_cast<std::streamsize>(idx.size()));
        };

        // Tree 1: bare Qwen4 GGUF (no sidecars)
        const fs::path m_bare = root / "bare" / "Qwen4-35B-A3B.gguf";
        write_minimal_gguf(m_bare, "qwen4exp", 2048);

        // Tree 2: Qwen4 GGUF + MTP sidecar
        const fs::path m_mtp = root / "with_mtp" / "Qwen4-35B-A3B.gguf";
        write_minimal_gguf(m_mtp, "qwen4exp", 2048);
        fs::create_directories(root / "with_mtp" / "MTP" / "rt-q4_0");
        { std::ofstream(root / "with_mtp" / "MTP" / "rt-q4_0" / "dense.bin") << "x"; }

        // Tree 3: Qwen4 GGUF + DFlash2 sidecar
        const fs::path m_df2 = root / "with_df2" / "Qwen4-35B-A3B.gguf";
        const fs::path df2_pack = root / "with_df2" / "DFlash2" / "dflash2-q4_0.pack";
        write_minimal_gguf(m_df2, "qwen4exp", 2048);
        write_df2p(df2_pack, 2048);

        // Tree 4: Qwen3.6 (qwen35moe) GGUF
        const fs::path m_q36 = root / "q36" / "Qwen3.6-35B-A3B.gguf";
        write_minimal_gguf(m_q36, "qwen35moe", 2048);

        // Tree 5: Hy4.1-Flash (hy_v4_flash) GGUF
        const fs::path m_hy41 = root / "hy41" / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf";
        write_minimal_gguf(m_hy41, "hy_v4_flash", 3072);

        // Stub .gguf files on disk so ParseOptions::check_files=true passes for valid test paths.
        const fs::path f_lora1 = root / "fix.lora.gguf";
        const fs::path f_lora2 = root / "second.lora.gguf";
        const fs::path f_lora_env = root / "env.lora.gguf";
        const fs::path f_steer = root / "steer.gguf";
        for (const auto& p : {f_lora1, f_lora2, f_lora_env, f_steer}) {
            std::ofstream(p, std::ios::binary) << "GGUF";
        }

        auto translate = [](const std::vector<std::string>& in,
                            const std::map<std::string, std::string>& env_map,
                            std::vector<std::string>& out) -> bool {
            std::vector<std::string_view> views(in.begin(), in.end());
            std::vector<std::string> errs;
            const core::EnvLookup env = [&](std::string_view k) -> std::optional<std::string> {
                auto it = env_map.find(std::string(k));
                return it == env_map.end() ? std::nullopt : std::optional<std::string>(it->second);
            };
            return qwen4_translate_entry_args(views, env, out, errs);
        };

        const std::vector<std::vector<std::string>> cases = {
            // Non-serve raw native call
            {"--native", m_bare.string(), "--pack", "/p/pack", "--spec", "8", "--max-new", "32"},
            // Serve with --spec 8 (passthrough non-modular)
            {"--serve", "--spec", "8", "--native", m_bare.string()},
            // Serve bare (modular auto-plan without sidecars)
            {"--serve", "--native", m_bare.string()},
            // Serve with MTP sidecar + --spec 8 + --no-vision (must keep MTP discovery AND --spec 8!)
            {"--serve", "--native", m_mtp.string(), "--spec", "8", "--no-vision"},
            // Serve with MTP sidecar bare
            {"--serve", "--native", m_mtp.string()},
            // Serve with DFlash2 sidecar + explicit --draft dflash2 + --no-vision (must keep --spec 8, NOT --spec 2!)
            {"--serve", "--native", m_df2.string(), "--draft", "dflash2", "--draft-model", df2_pack.string(), "--no-vision"},
            // Serve with DFlash2 sidecar + --cvec
            {"--serve", "--native", m_df2.string(), "--cvec", f_steer.string() + ":0.5"},
        };

        for (std::size_t idx = 0; idx < cases.size(); ++idx) {
            std::vector<std::string> base_out;
            check(translate(cases[idx], {}, base_out), "base translate ok");

            // Specific P1-A checks on cases 3 and 5:
            if (idx == 3) {
                check(std::find(base_out.begin(), base_out.end(), "--mtp") != base_out.end(), "MTP sidecar kept");
                auto sp = std::find(base_out.begin(), base_out.end(), "--spec");
                check(sp != base_out.end() && (sp + 1) != base_out.end() && *(sp + 1) == "8", "MTP --spec 8 kept");
            }
            if (idx == 5) {
                auto sp = std::find(base_out.begin(), base_out.end(), "--spec");
                check(sp != base_out.end() && (sp + 1) != base_out.end() && *(sp + 1) == "8", "DFlash2 --spec 8 kept");
            }

            // Adding --lora FILE:0, active --lora FILE:0.75, or TUNDRA_LORA / STRATA_LORA must keep base_out 100% identical!
            std::vector<std::string> with_zero = cases[idx];
            with_zero.insert(with_zero.end(), {"--lora", f_lora1.string() + ":0"});
            std::vector<std::string> zero_out;
            check(translate(with_zero, {}, zero_out), "zero lora translate ok");
            std::vector<std::string> expected_zero = base_out;
            expected_zero.insert(expected_zero.end(), {"--lora", f_lora1.string() + ":0"});
            check(zero_out == expected_zero, "P1-A :0 argv parity");

            std::vector<std::string> with_active = cases[idx];
            with_active.insert(with_active.end(),
                               {"--lora=" + f_lora1.string() + ":0.75", "--lora", f_lora2.string()});
            std::vector<std::string> active_out;
            check(translate(with_active, {}, active_out), "active lora translate ok");
            std::vector<std::string> expected_active = base_out;
            expected_active.insert(expected_active.end(),
                                   {"--lora", f_lora1.string() + ":0.75", "--lora", f_lora2.string()});
            check(active_out == expected_active, "P1-A active argv parity");

            std::vector<std::string> env_out;
            check(translate(cases[idx], {{"TUNDRA_LORA", f_lora_env.string() + ":0.5"}}, env_out), "env lora translate ok");
            std::vector<std::string> expected_env = base_out;
            expected_env.insert(expected_env.end(), {"--lora", f_lora_env.string() + ":0.5"});
            check(env_out == expected_env, "P1-A env argv parity");
        }

        // P1-B: qwen35moe passes through untouched without --lora, but fails closed (returns false -> exit 2) with --lora or TUNDRA_LORA!
        std::vector<std::string> q36_out;
        check(translate({"--serve", "--native", m_q36.string()}, {}, q36_out), "q36 without lora passes through");
        check(!translate({"--serve", "--native", m_q36.string(), "--lora", f_lora1.string()}, {}, q36_out),
              "P1-B q36 CLI --lora rejected");
        check(!translate({"--native", m_q36.string(), "--lora", f_lora1.string() + ":0"}, {}, q36_out),
              "P1-B q36 non-serve --lora:0 rejected");
        check(!translate({"--serve", "--native", m_q36.string()}, {{"TUNDRA_LORA", f_lora1.string()}}, q36_out),
              "P1-B q36 TUNDRA_LORA rejected");
        check(!translate({"--serve", "--native", m_q36.string()}, {{"STRATA_LORA", f_lora1.string()}}, q36_out),
              "P1-B q36 STRATA_LORA rejected");
        check(!translate({"--native", m_bare.string(), "--hy41-direct", "--lora", f_lora1.string()}, {}, q36_out),
              "P1-B non-hy41 --hy41-direct --lora rejected");
        std::vector<std::string> hy41_out;
        check(translate({"--native", m_hy41.string(), "--hy41-direct", "--lora", f_lora1.string() + ":0.5"}, {}, hy41_out),
              "Phase 2A hy41-direct --lora passes through");
        check(std::find(hy41_out.begin(), hy41_out.end(), "--lora") != hy41_out.end(), "hy41-direct --lora preserved");
        hy41_out.clear();
        check(translate({"--serve", "--native", m_hy41.string(), "--lora", f_lora1.string()}, {}, hy41_out),
              "Phase 2A direct hy_v4_flash GGUF --lora passes through");
        check(!translate({"--native", m_hy41.string(), "--pack", "/p/pack", "--lora", f_lora1.string()}, {}, hy41_out),
              "Phase 2A legacy --pack hy4 --lora rejected");
        check(translate({"--serve", "--native", m_bare.string(), "--lora", f_lora1.string() + ":0e-400"}, {}, hy41_out),
              "P2-G zero significand :0e-400 accepted");
        check(!translate({"--serve", "--native", m_bare.string(), "--lora", f_lora1.string() + ":1e-50"}, {}, q36_out),
              "P2-G scale underflow :1e-50 rejected");
        check(!translate({"--serve", "--native", m_bare.string(), "--lora", f_lora1.string() + ":1e-400"}, {}, q36_out),
              "P2-G scale underflow :1e-400 rejected");
        check(!translate({"--serve", "--native", m_bare.string(), "--lora", f_lora1.string() + ":-1e-400"}, {}, q36_out),
              "P2-G scale underflow :-1e-400 rejected");
        check(!translate({"--serve", "--native", m_bare.string(), "--lora", (root / "missing.lora.gguf").string()}, {}, q36_out),
              "missing lora file rejected");

        // FITQ 2.0 complete modular route: directory AND manifest -> route_session -> qwen4_plan -> qwen4_native_args & qwen4_translate_entry_args
        const fs::path fitq_dir = root / "qwen4_fitq2_ckpt";
        const fs::path fitq_manifest = fitq_dir / "fitq_manifest.json";
        fs::create_directories(fitq_dir);
        {
            std::ofstream out(fitq_manifest, std::ios::binary);
            out << "{\"format\":\"FITQ\",\"meta\":{\"model\":{\"model_type\":\"qwen4_moe\"},"
                   "\"snapshot\":\"2.0\"},\"tensors\":{},\"tile_order\":\"input_major\",\"version\":2}";
        }
        const fs::path fitq_df2 = fitq_dir / "DFlash2" / "dflash2-q4_0-sel4.pack";
        write_df2p(fitq_df2, 2048);

        auto has_arg = [](const std::vector<std::string>& v, std::string_view k) {
            return std::find(v.begin(), v.end(), k) != v.end();
        };
        auto arg_val = [](const std::vector<std::string>& v, std::string_view k) -> std::string {
            for (std::size_t i = 0; i + 1 < v.size(); ++i) {
                if (v[i] == k) return v[i + 1];
            }
            return {};
        };

        // 1. Complete route via qwen4_plan + qwen4_native_args for BOTH directory and manifest path:
        //    must emit --fitq <path>, NEVER --pack, --native, --expert-cache, --expert-profile, --mmap-experts, or --prefill auto!
        for (const fs::path& fpath : {fitq_dir, fitq_manifest}) {
            core::ExecutionConfig fc;
            fc.fitq_path = fpath.string();
            fc.offload_tier = core::OffloadTier::NVMe;
            fc.nvme_direct_io = true;
            fc.max_context = 16384;
            fc.control_vectors = {{f_steer.string(), 0.5f, 1, 39, true}};
            auto fp = qwen4_plan(fc);
            check(fp.shape == Qwen4Shape::Lite && fp.config.specdec_kind == Kind::DFlash2, "fitq plan shape + sidecar");
            auto fa = qwen4_native_args(fp, {"--serve"});
            check(arg_val(fa, "--fitq") == fpath.string(), "fitq emits --fitq path");
            check(!has_arg(fa, "--pack") && !has_arg(fa, "--native"), "fitq never emits --pack or --native");
            check(!has_arg(fa, "--expert-cache") && !has_arg(fa, "--expert-profile") && !has_arg(fa, "--mmap-experts"),
                  "fitq never emits pack-only flags");
            check(!has_arg(fa, "--prefill"), "fitq does not inject --prefill auto");
            check(arg_val(fa, "--ple-io") == "direct", "fitq nvme emits --ple-io direct");
            check(arg_val(fa, "--draft") == "dflash2" && arg_val(fa, "--spec") == "8", "fitq preserves DFlash2 draft");
            check(arg_val(fa, "--max-context") == "16384", "fitq preserves max-context");

            // Complete route via qwen4_translate_entry_args (serve + modular flags)
            std::vector<std::string> tr_out;
            check(translate({"--serve", "--fitq", fpath.string(), "--offload", "nvme", "--max-context", "8192"}, {}, tr_out),
                  "fitq translate_entry_args ok");
            check(arg_val(tr_out, "--fitq") == fpath.string(), "fitq entry emits --fitq");
            check(!has_arg(tr_out, "--pack") && !has_arg(tr_out, "--native") &&
                  !has_arg(tr_out, "--expert-cache") && !has_arg(tr_out, "--mmap-experts") &&
                  !has_arg(tr_out, "--expert-profile") && !has_arg(tr_out, "--prefill"),
                  "fitq entry omits pack-only flags");
            check(arg_val(tr_out, "--ple-io") == "direct", "fitq entry nvme -> direct");

            // Direct non-modular --fitq call preserves explicit compatible settings (--adapt-every 0, --ple-io mmap, --prefill 1024)
            std::vector<std::string> raw_out;
            check(translate({"--fitq=" + fpath.string(), "--spec", "2", "--adapt-every", "0", "--ple-io", "mmap", "--prefill", "1024"}, {}, raw_out),
                  "fitq raw compatible args ok");
            check(arg_val(raw_out, "--fitq") == fpath.string() && arg_val(raw_out, "--ple-io") == "mmap",
                  "fitq raw args preserved");
        }

        // 2. Reject conflicting weight sources early in qwen4_translate_entry_args and qwen4_plan
        std::vector<std::string> bad_out;
        check(!translate({"--fitq", fitq_dir.string(), "--pack", "/p/pack"}, {}, bad_out), "fitq + pack rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--native", m_bare.string()}, {}, bad_out), "fitq + native rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--ple-gguf", m_bare.string()}, {}, bad_out), "fitq + ple-gguf rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--embd-gguf", m_bare.string()}, {}, bad_out), "fitq + embd-gguf rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--expert-profile", "p.bin"}, {}, bad_out), "fitq + expert-profile rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--mmap-experts"}, {}, bad_out), "fitq + mmap-experts rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--lora", f_lora1.string()}, {}, bad_out), "fitq + lora rejected");
        {
            core::ExecutionConfig fc;
            fc.fitq_path = fitq_dir.string();
            fc.model_path = m_bare.string();
            rejects([&]{ qwen4_plan(fc); });
        }

        // 3. Reject unsupported explicit settings instead of silently replacing them
        check(!translate({"--fitq", fitq_dir.string(), "--adapt-every", "4"}, {}, bad_out), "fitq adapt-every 4 rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--ple-io", "anon"}, {}, bad_out), "fitq ple-io anon rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--ple-io", "ram"}, {}, bad_out), "fitq ple-io ram rejected");
        check(!translate({"--serve", "--fitq", fitq_dir.string(), "--offload", "ram"}, {}, bad_out), "fitq offload ram rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--expert-cache", "64"}, {}, bad_out), "fitq expert-cache 64 rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--expert-cache", "auto"}, {}, bad_out), "fitq expert-cache auto rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--spec", "1"}, {}, bad_out), "fitq spec 1 rejected");
        check(!translate({"--fitq", fitq_dir.string(), "--prefill", "0"}, {}, bad_out), "fitq prefill 0 rejected");
    }
}
} // namespace

int main(int argc, char** argv) try {
    host();
#ifdef TUNDRA_QWEN4_HOOKS
    hook_test();
#endif
#ifdef TUNDRA_QWEN4_GPU_RUNTIME
    if (argc >= 3 && std::string_view(argv[1]) == "--gpu-test") {
        gpu_test(std::stoi(argv[2]), argc > 3 ? argv[3] : nullptr, argc > 4 ? argv[4] : nullptr);
        std::cout << "adapter_qwen4_test: GPU OK\n";
        return 0;
    }
#endif
    if (argc > 1) {
        core::ExecutionConfig c;
        c.model_path = argv[1];
        auto p = qwen4_plan(c);
        check(Qwen4Adapter{}.probe_gguf("", c.model_path), "real model probe");
        check(p.config.specdec_kind == Kind::DFlash2 && !p.config.vision_path.empty(), "sidecars");
        auto args = qwen4_native_args(p, {"--serve"});
        check(std::count(args.begin(), args.end(), "--native") == 1 &&
              std::count(args.begin(), args.end(), "--pack") == 1, "pack and GGUF pairing");
        std::cout << p.shards.front().layers << " layers, " << p.config.drafter_path << '\n';
        if (argc > 2) {
            Qwen4Adapter adapter(argv[2], {argv+3, argv+argc});
            auto session = adapter.create_session({&c});
            int32_t ids[] = {9707, 11, 1879};
            check(session->prefill(ids, 3), "live prefill");
            std::vector<int32_t> accepted;
            int token = session->decode_step(&accepted);
            check(token >= 0 && accepted == std::vector<int32_t>{token}, "live decode");
            session->reset_kv(2);
            check(session->prefill(ids+2, 1) && session->decode_step() == token, "live rewind");
        }
    }
    std::cout << "adapter_qwen4_test: OK\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
