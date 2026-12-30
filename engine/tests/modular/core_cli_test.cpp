// Host test of tundra::core: the frozen contract, the unified command line and
// environment, the default capabilities rule, the adapter registry and the session
// router. No GPU, no model: the files it needs are written to a temporary folder.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/capabilities.hpp"
#include "tundra/core/cli_parser.hpp"
#include "strata/core/fitq_provider_policy.hpp"
#include "tundra/core/execution_config.hpp"
#include "tundra/core/model_adapter.hpp"

using namespace tundra::core;
namespace fs = std::filesystem;

// ---- the frozen contract: a change here breaks every other module ----------
static_assert(std::is_same_v<std::underlying_type_t<ParallelMode>, uint8_t>);
static_assert(std::is_same_v<std::underlying_type_t<OffloadTier>, uint8_t>);
static_assert(std::is_same_v<std::underlying_type_t<SpecDecKind>, uint8_t>);
static_assert(static_cast<int>(ParallelMode::Single) == 0 && static_cast<int>(ParallelMode::TP) == 1 &&
              static_cast<int>(ParallelMode::EP) == 2 && static_cast<int>(ParallelMode::Hybrid) == 3);
static_assert(static_cast<int>(OffloadTier::VRAM) == 0 && static_cast<int>(OffloadTier::RAM) == 1 &&
              static_cast<int>(OffloadTier::NVMe) == 2);
static_assert(static_cast<int>(SpecDecKind::Auto) == 0 && static_cast<int>(SpecDecKind::Off) == 1 &&
              static_cast<int>(SpecDecKind::DFlash2) == 2 && static_cast<int>(SpecDecKind::DFly) == 3 &&
              static_cast<int>(SpecDecKind::DSpark) == 4 && static_cast<int>(SpecDecKind::MTP) == 5);

static_assert(std::is_aggregate_v<ControlVecSpec> && std::is_aggregate_v<LoraSpec> &&
              std::is_aggregate_v<CapabilityDefaults> &&
              std::is_aggregate_v<ExecutionConfig> && std::is_aggregate_v<ModelCapabilities> &&
              std::is_aggregate_v<RuntimeContext>);
static_assert(std::is_same_v<decltype(ControlVecSpec::path), std::string> &&
              std::is_same_v<decltype(ControlVecSpec::scale), float> &&
              std::is_same_v<decltype(ControlVecSpec::layer_begin), int> &&
              std::is_same_v<decltype(ControlVecSpec::layer_end), int>);
static_assert(std::is_same_v<decltype(ExecutionConfig::model_path), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::vision_path), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::drafter_path), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::expert_profile_path), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::parallel_mode), ParallelMode> &&
              std::is_same_v<decltype(ExecutionConfig::tp_degree), int> &&
              std::is_same_v<decltype(ExecutionConfig::ep_degree), int> &&
              std::is_same_v<decltype(ExecutionConfig::device_ids), std::vector<int>> &&
              std::is_same_v<decltype(ExecutionConfig::offload_tier), OffloadTier> &&
              std::is_same_v<decltype(ExecutionConfig::vram_hot_slots), std::size_t> &&
              std::is_same_v<decltype(ExecutionConfig::vram_live_ring_slots), std::size_t> &&
              std::is_same_v<decltype(ExecutionConfig::cpu_lane_threads), int> &&
              std::is_same_v<decltype(ExecutionConfig::nvme_direct_io), bool> &&
              std::is_same_v<decltype(ExecutionConfig::specdec_kind), SpecDecKind> &&
              std::is_same_v<decltype(ExecutionConfig::specdec_max_draft), int> &&
              std::is_same_v<decltype(ExecutionConfig::expert_predictor_path), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::control_vectors), std::vector<ControlVecSpec>> &&
              std::is_same_v<decltype(ExecutionConfig::router_plugin_spec), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::looped_adapter_path), std::string> &&
              std::is_same_v<decltype(ExecutionConfig::defaults), CapabilityDefaults>);
static_assert(std::is_same_v<decltype(ModelCapabilities::family_id), std::string_view> &&
              std::is_same_v<decltype(ModelCapabilities::native_specdec), SpecDecKind>);
static_assert(std::is_same_v<decltype(RuntimeContext::config), const ExecutionConfig*> &&
              std::is_same_v<decltype(RuntimeContext::parallel), tundra::parallel::ParallelismEngine*> &&
              std::is_same_v<decltype(RuntimeContext::expert_store), tundra::experts::TieredExpertStore*> &&
              std::is_same_v<decltype(RuntimeContext::hooks), tundra::plugins::HookChain*>);
static_assert(std::is_abstract_v<IModelSession> && std::has_virtual_destructor_v<IModelSession>);
static_assert(std::is_abstract_v<IModelAdapter> && std::has_virtual_destructor_v<IModelAdapter>);
static_assert(std::is_same_v<decltype(&IModelSession::prefill), bool (IModelSession::*)(const int32_t*, std::size_t)>);
static_assert(std::is_same_v<decltype(&IModelSession::decode_step), int32_t (IModelSession::*)(std::vector<int32_t>*)>);
static_assert(std::is_same_v<decltype(&IModelSession::reset_kv), void (IModelSession::*)(std::size_t)>);
static_assert(std::is_same_v<decltype(&IModelAdapter::capabilities),
                             ModelCapabilities (IModelAdapter::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&IModelAdapter::probe_gguf),
                             bool (IModelAdapter::*)(std::string_view, std::string_view) const>);
static_assert(std::is_same_v<decltype(&IModelAdapter::create_session),
                             std::unique_ptr<IModelSession> (IModelAdapter::*)(const RuntimeContext&)>);

namespace {

int g_checks = 0, g_failed = 0;

#define CHECK(expr)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(expr)) {                                                                   \
            ++g_failed;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
        }                                                                                \
    } while (0)

using Env = std::map<std::string, std::string, std::less<>>;

EnvLookup lookup(const Env& env) {
    return [&env](std::string_view name) -> std::optional<std::string> {
        const auto at = env.find(name);
        if (at == env.end()) return std::nullopt;
        return at->second;
    };
}

// Parses without touching the disk unless the test says so.
ParseResult parse(std::vector<std::string> words, const Env& env = {}, bool check_files = false) {
    std::vector<std::string_view> views(words.begin(), words.end());
    ParseOptions options;
    options.check_files = check_files;
    return parse_cli(std::span<const std::string_view>(views), lookup(env), options);
}

bool has_error(const ParseResult& result, std::string_view part) {
    for (const std::string& error : result.errors)
        if (error.find(part) != std::string::npos) return true;
    return false;
}

bool has_text(const std::vector<std::string>& lines, std::string_view part) {
    for (const std::string& line : lines)
        if (line.find(part) != std::string::npos) return true;
    return false;
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("tundra-core-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string file(const std::string& name, std::string_view content = "x") const {
        fs::path full = path / name;
        full.make_preferred();
        fs::create_directories(full.parent_path());
        std::ofstream(full, std::ios::binary) << content;
        return full.string();
    }
};

struct FakeSession final : IModelSession {
    bool prefill(const int32_t*, std::size_t) override { return true; }
    int32_t decode_step(std::vector<int32_t>*) override { return 7; }
    void reset_kv(std::size_t) override {}
};

// One adapter class for every family: the capabilities are data.
struct FakeAdapter : IModelAdapter {
    ModelCapabilities caps;
    std::string arch;                       // the general.architecture it accepts
    const ExecutionConfig* seen = nullptr;  // the config create_session() was given
    explicit FakeAdapter(ModelCapabilities c, std::string a = {}) : caps(c), arch(std::move(a)) {}
    ModelCapabilities capabilities() const noexcept override { return caps; }
    bool probe_gguf(std::string_view gguf_arch, std::string_view) const override {
        return !arch.empty() && gguf_arch == arch;
    }
    std::unique_ptr<IModelSession> create_session(const RuntimeContext& ctx) override {
        seen = ctx.config;
        return std::make_unique<FakeSession>();
    }
};

ModelCapabilities family_caps(std::string_view id) {
    ModelCapabilities caps;
    caps.family_id = id;
    caps.supports_vision = true;
    caps.native_specdec = id == "hy41" || id == "dsv41"   ? SpecDecKind::DFly
                          : id == "qwen4" || id == "glimmer" ? SpecDecKind::DFlash2
                          : id == "nano"                     ? SpecDecKind::MTP
                                                             : SpecDecKind::DSpark;
    return caps;
}

// ---- static registration, the way a family's source file does it ----------
struct MacroAdapterA final : FakeAdapter {
    MacroAdapterA() : FakeAdapter(family_caps("macro_a"), "macro-a-arch") {}
};
struct MacroAdapterB final : FakeAdapter {
    MacroAdapterB() : FakeAdapter(family_caps("macro_b")) {}
};
struct MacroAdapterC final : FakeAdapter {
    MacroAdapterC() : FakeAdapter(family_caps("macro_c")) {}
};
struct MacroAdapterWrong final : FakeAdapter {
    MacroAdapterWrong() : FakeAdapter(family_caps("macro_real")) {}
};

} // namespace

TUNDRA_REGISTER_ADAPTER(MacroAdapterA)
TUNDRA_REGISTER_ADAPTER(macro_b, MacroAdapterB)
TUNDRA_REGISTER_ADAPTER("macro_c", MacroAdapterC)
TUNDRA_REGISTER_ADAPTER(macro_claimed, MacroAdapterWrong)
TUNDRA_ADAPTER_ANCHOR(core_cli_test)
TUNDRA_USE_ADAPTER(core_cli_test)

namespace {

void test_defaults() {
    const ExecutionConfig config;
    CHECK(config.parallel_mode == ParallelMode::Single && config.tp_degree == 1 && config.ep_degree == 1);
    CHECK(config.offload_tier == OffloadTier::VRAM && config.specdec_kind == SpecDecKind::Auto);
    CHECK(config.nvme_direct_io && config.vram_hot_slots == 0 && config.cpu_lane_threads == 0);
    // The default capabilities rule starts here: all four are on.
    CHECK(config.defaults.vision && config.defaults.prompt_cache && config.defaults.tools && config.defaults.thinking);
    const ControlVecSpec vec;
    CHECK(vec.scale == 1.0f && vec.layer_begin == 0 && vec.layer_end == -1);
    const ModelCapabilities caps;
    CHECK(caps.supports_tp && caps.supports_ep && caps.supports_hybrid_parallel && caps.is_moe);
    CHECK(!caps.supports_vision && caps.supports_prompt_cache && caps.supports_tools && caps.supports_thinking);
    CHECK(caps.native_specdec == SpecDecKind::Off);

    const ParseResult empty = parse({});
    CHECK(empty.ok() && empty.passthrough.empty() && !empty.parallel_mode_explicit);
    CHECK(empty.config.defaults.vision && empty.config.defaults.prompt_cache && empty.config.defaults.tools &&
          empty.config.defaults.thinking);
    CHECK(to_argv(empty.config).empty() && to_environment(empty.config).empty());
}

void test_names() {
    CHECK(to_string(ParallelMode::Single) == "single" && to_string(ParallelMode::TP) == "tp" &&
          to_string(ParallelMode::EP) == "ep" && to_string(ParallelMode::Hybrid) == "hybrid");
    CHECK(to_string(OffloadTier::VRAM) == "vram" && to_string(OffloadTier::RAM) == "ram" &&
          to_string(OffloadTier::NVMe) == "nvme");
    for (SpecDecKind kind : {SpecDecKind::Auto, SpecDecKind::Off, SpecDecKind::DFlash2, SpecDecKind::DFly,
                             SpecDecKind::DSpark, SpecDecKind::MTP})
        CHECK(parse_specdec_kind(to_string(kind)) == kind);
    CHECK(parse_parallel_mode("TP") == ParallelMode::TP && parse_parallel_mode("Hybrid") == ParallelMode::Hybrid);
    CHECK(!parse_parallel_mode("single") && !parse_parallel_mode("4") && !parse_parallel_mode(""));
    CHECK(parse_offload_tier("NVMe") == OffloadTier::NVMe && !parse_offload_tier("disk"));
    CHECK(!parse_specdec_kind("dflash") && !parse_specdec_kind("dflash-2"));
    CHECK(is_valid_parallel_degree(1) && is_valid_parallel_degree(2) && is_valid_parallel_degree(4));
    CHECK(!is_valid_parallel_degree(0) && !is_valid_parallel_degree(3) && !is_valid_parallel_degree(8) &&
          !is_valid_parallel_degree(-2));
    CHECK(unified_flags_help().find("--looped-adapter") != std::string_view::npos);
}

void test_every_flag() {
    const ParseResult r = parse({"--parallel", "hybrid", "--tp", "2", "--ep", "4", "--offload", "nvme",
                                 "--expert-predictor", "net.gguf", "--cvec", "a.gguf:0.75", "--cvec", "b.gguf",
                                 "--specdec", "dfly", "--router-plugin", "topk:8", "--looped-adapter", "loop.gguf"});
    CHECK(r.ok() && r.passthrough.empty() && r.parallel_mode_explicit);
    CHECK(r.config.parallel_mode == ParallelMode::Hybrid && r.config.tp_degree == 2 && r.config.ep_degree == 4);
    CHECK(r.config.offload_tier == OffloadTier::NVMe && r.config.specdec_kind == SpecDecKind::DFly);
    CHECK(r.config.expert_predictor_path == "net.gguf" && r.config.looped_adapter_path == "loop.gguf");
    CHECK(r.config.router_plugin_spec == "topk:8");
    CHECK(r.config.control_vectors.size() == 2);
    CHECK(r.config.control_vectors[0].path == "a.gguf" && r.config.control_vectors[0].scale == 0.75f);
    CHECK(r.config.control_vectors[1].path == "b.gguf" && r.config.control_vectors[1].scale == 1.0f);

    // The same with '=', in another order, and with upper case values.
    const ParseResult e = parse({"--looped-adapter=loop.gguf", "--router-plugin=topk:8", "--specdec=DFLY",
                                 "--cvec=a.gguf:0.75", "--cvec=b.gguf", "--expert-predictor=net.gguf",
                                 "--offload=NVME", "--ep=4", "--tp=2", "--parallel=HYBRID"});
    CHECK(e.ok() && to_argv(e.config) == to_argv(r.config));

    // The last word wins for a setting that holds one value.
    const ParseResult last = parse({"--tp", "2", "--tp", "4", "--offload", "ram", "--offload", "vram"});
    CHECK(last.ok() && last.config.tp_degree == 4 && last.config.offload_tier == OffloadTier::VRAM);
}

void test_parallel_modes() {
    CHECK(derive_parallel_mode(1, 1) == ParallelMode::Single && derive_parallel_mode(4, 1) == ParallelMode::TP &&
          derive_parallel_mode(1, 2) == ParallelMode::EP && derive_parallel_mode(2, 2) == ParallelMode::Hybrid);
    CHECK(parse({"--tp", "4"}).config.parallel_mode == ParallelMode::TP);
    CHECK(parse({"--ep", "2"}).config.parallel_mode == ParallelMode::EP);
    CHECK(parse({"--tp", "2", "--ep", "2"}).config.parallel_mode == ParallelMode::Hybrid);
    CHECK(parse({"--tp", "1", "--ep", "1"}).config.parallel_mode == ParallelMode::Single);
    CHECK(parse({"--parallel", "tp", "--tp", "2"}).ok());
    CHECK(parse({"--parallel", "ep", "--ep", "4"}).ok());

    // One rank is one GPU: --parallel tp --tp 1 and --parallel ep --ep 1 are the single mode, not an error.
    for (const auto& one : {parse({"--parallel", "tp", "--tp", "1"}), parse({"--parallel", "tp"}),
                            parse({"--parallel", "ep", "--ep", "1"}), parse({"--parallel", "ep"}),
                            parse({"--parallel=tp", "--tp=1"}), parse({"--tp", "1"}, {{"TUNDRA_PARALLEL", "tp"}}),
                            parse({}, {{"TUNDRA_PARALLEL", "ep"}, {"TUNDRA_EP", "1"}})}) {
        CHECK(one.ok() && one.parallel_mode_explicit && one.config.parallel_mode == ParallelMode::Single &&
              one.config.tp_degree == 1 && one.config.ep_degree == 1);
        CHECK(to_argv(one.config).empty() && to_environment(one.config).empty());
    }
    ExecutionConfig one_rank;
    one_rank.parallel_mode = ParallelMode::TP;          // built in code: the same rule
    CHECK(validate(one_rank, false).empty());
    one_rank.parallel_mode = ParallelMode::EP;
    CHECK(validate(one_rank, false).empty());
    one_rank.parallel_mode = ParallelMode::Hybrid;
    CHECK(has_text(validate(one_rank, false), "--parallel hybrid needs both"));
    CHECK(has_error(parse({"--parallel", "hybrid", "--tp", "2"}), "--parallel hybrid needs both"));
    CHECK(has_error(parse({"--parallel", "tp", "--tp", "2", "--ep", "2"}), "use --parallel hybrid"));
    CHECK(has_error(parse({"--parallel", "ep", "--tp", "4", "--ep", "2"}), "use --parallel hybrid"));
    CHECK(has_error(parse({"--parallel", "mesh"}), "tp, ep or hybrid is expected, got 'mesh'"));
    CHECK(has_error(parse({"--parallel"}), "a value is expected"));
    CHECK(has_error(parse({"--parallel", "--serve"}), "a value is expected"));

    for (const char* bad : {"0", "3", "8", "-2", "two", "2.0", ""}) {
        CHECK(has_error(parse({"--tp", bad}), "--tp"));
        CHECK(has_error(parse({std::string("--ep=") + bad}), "--ep"));
    }
    CHECK(has_error(parse({"--tp", "3"}), "1, 2 or 4 is expected, got '3'"));
}

void test_legacy_flags_stay() {
    // A number after --parallel is the family's own request count: it is not ours.
    const ParseResult r = parse({"--model", "m.gguf", "--parallel", "8", "--serve", "--tp", "2", "--port", "8080",
                                 "--parallel=16", "--vision", "mmproj.gguf", "--context", "32768"});
    CHECK(r.ok() && r.config.tp_degree == 2 && r.config.parallel_mode == ParallelMode::TP && !r.parallel_mode_explicit);
    const std::vector<std::string> expect{"--model", "m.gguf", "--parallel", "8", "--serve", "--port", "8080",
                                          "--parallel=16", "--vision", "mmproj.gguf", "--context", "32768"};
    CHECK(r.passthrough == expect);

    // Both meanings of --parallel on one line.
    const ParseResult both = parse({"--parallel", "4", "--parallel", "ep", "--ep", "2"});
    CHECK(both.ok() && both.config.parallel_mode == ParallelMode::EP && both.parallel_mode_explicit);
    CHECK((both.passthrough == std::vector<std::string>{"--parallel", "4"}));

    // After "--" nothing is ours.
    const ParseResult rest = parse({"--tp", "2", "--", "--tp", "9", "--no-vision"});
    CHECK(rest.ok() && rest.config.tp_degree == 2 && rest.config.defaults.vision);
    CHECK((rest.passthrough == std::vector<std::string>{"--", "--tp", "9", "--no-vision"}));

    // The older control vector form: --cvec FILE --cvec-scale S --cvec-layers FIRST:LAST (or two words).
    const ParseResult cv = parse({"--cvec", "direction.bin", "--cvec-scale", "0.85", "--cvec-layers", "2:40",
                                  "--cvec", "other.gguf", "--cvec-layers", "8", "35", "--serve"});
    CHECK(cv.ok() && cv.config.control_vectors.size() == 2);
    CHECK(cv.config.control_vectors[0].path == "direction.bin" && cv.config.control_vectors[0].scale == 0.85f &&
          cv.config.control_vectors[0].layer_begin == 2 && cv.config.control_vectors[0].layer_end == 40);
    CHECK(cv.config.control_vectors[1].path == "other.gguf" && cv.config.control_vectors[1].layer_begin == 8 &&
          cv.config.control_vectors[1].layer_end == 35);
    CHECK((cv.passthrough == std::vector<std::string>{"--serve"}));
    CHECK(has_error(parse({"--cvec-scale", "0.5"}), "it follows the --cvec"));
    CHECK(has_error(parse({"--cvec", "a.gguf", "--cvec-layers", "9:3"}), "FIRST:LAST"));
    // A negative scale steers away from the direction: any finite number is a scale.
    const ParseResult away = parse({"--cvec", "a.gguf", "--cvec-scale", "-0.5", "--cvec", "b.gguf", "--cvec-scale=-2"});
    CHECK(away.ok() && away.config.control_vectors.size() == 2 && away.config.control_vectors[0].scale == -0.5f &&
          away.config.control_vectors[1].scale == -2.0f);
    CHECK(has_error(parse({"--cvec", "a.gguf", "--cvec-scale", "nan"}), "a finite number is expected"));
    CHECK(has_error(parse({"--cvec", "a.gguf", "--cvec-scale", "inf"}), "a finite number is expected"));
    CHECK(has_error(parse({"--cvec", "a.gguf", "--cvec-scale", "1e99"}), "a finite number is expected"));
    CHECK(has_error(parse({"--cvec", "a.gguf", "--cvec-layers", "-1:4"}), "FIRST:LAST"));
    const ParseResult open_end = parse({"--cvec", "a.gguf", "--cvec-layers", "6:-1"});
    CHECK(open_end.ok() && open_end.config.control_vectors[0].layer_begin == 6 &&
          open_end.config.control_vectors[0].layer_end == -1);
}

void test_control_vectors() {
    ControlVecSpec spec;
    std::string error;
    CHECK(parse_control_vec("vec.gguf", spec, error) && spec.path == "vec.gguf" && spec.scale == 1.0f);
    CHECK(parse_control_vec("/models/a.b/vec.gguf:2", spec, error) && spec.path == "/models/a.b/vec.gguf" &&
          spec.scale == 2.0f);
    CHECK(parse_control_vec("vec.gguf:0", spec, error) && spec.scale == 0.0f);
    CHECK(parse_control_vec("vec.gguf:.5", spec, error) && spec.scale == 0.5f);
    CHECK(parse_control_vec("vec.gguf:2e-1", spec, error) && std::fabs(spec.scale - 0.2f) < 1e-7f);
    // A Windows drive letter is part of the path, with and without a scale.
    CHECK(parse_control_vec("C:\\vec\\steer.gguf", spec, error) && spec.path == "C:\\vec\\steer.gguf" &&
          spec.scale == 1.0f);
    CHECK(parse_control_vec("C:\\vec\\steer.gguf:0.5", spec, error) && spec.path == "C:\\vec\\steer.gguf" &&
          spec.scale == 0.5f);
    CHECK(parse_control_vec("C:steer.gguf", spec, error) && spec.path == "C:steer.gguf");
    CHECK(parse_control_vec("a:0.5", spec, error) && spec.path == "a" && spec.scale == 0.5f);   // one letter, then a number
    CHECK(parse_control_vec("a:-1", spec, error) && spec.path == "a" && spec.scale == -1.0f);
    CHECK(parse_control_vec("dir:2/steer.gguf", spec, error) && spec.path == "dir:2/steer.gguf");

    // A negative scale steers away from the direction. Only NaN, infinity and overflow are refused.
    CHECK(parse_control_vec("vec.gguf:-0.5", spec, error) && spec.path == "vec.gguf" && spec.scale == -0.5f);
    CHECK(parse_control_vec("/m/vec.gguf:-2e-1", spec, error) && std::fabs(spec.scale + 0.2f) < 1e-7f);
    CHECK(parse_control_vec("C:\\vec\\steer.gguf:-1.5", spec, error) && spec.path == "C:\\vec\\steer.gguf" &&
          spec.scale == -1.5f);
    CHECK(!parse_control_vec("vec.gguf:-inf", spec, error) && !parse_control_vec("vec.gguf:-nan", spec, error));
    CHECK(!parse_control_vec("vec.gguf:-1e99", spec, error) && error.find("finite") != std::string::npos);
    CHECK(parse_control_vec("vec.gguf:-0", spec, error) && spec.scale == 0.0f);   // minus zero is zero
    CHECK(!parse_control_vec("vec.gguf:", spec, error) && error.find("must be a number") != std::string::npos);
    CHECK(!parse_control_vec("vec.gguf:big", spec, error));
    CHECK(!parse_control_vec("vec.gguf:nan", spec, error));
    CHECK(!parse_control_vec("vec.gguf:inf", spec, error));
    CHECK(!parse_control_vec("vec.gguf:1e99", spec, error) && error.find("finite") != std::string::npos);
    CHECK(!parse_control_vec("vec.gguf:0x10", spec, error));
    CHECK(!parse_control_vec(":0.5", spec, error) && !parse_control_vec("", spec, error));

    const ParseResult minus = parse({"--cvec", "a.gguf:-1", "--cvec=b.gguf:-0.25"});
    CHECK(minus.ok() && minus.config.control_vectors.size() == 2 && minus.config.control_vectors[0].scale == -1.0f &&
          minus.config.control_vectors[1].scale == -0.25f);
    CHECK(has_error(parse({"--cvec", "a.gguf:-inf"}), "--cvec: the scale after ':' must be a number"));
    CHECK(has_error(parse({"--cvec"}), "--cvec: a value is expected"));
    CHECK(has_error(parse({"--cvec", "--serve"}), "--cvec: a value is expected"));

    // A config built in code is held to the same rules.
    ExecutionConfig config;
    config.control_vectors.push_back({"a.gguf", -0.25f, 0, -1});
    CHECK(validate(config, false).empty());             // a negative scale is a scale
    config.control_vectors[0] = {"a.gguf", std::nanf(""), 0, -1};
    CHECK(has_text(validate(config, false), "finite"));
    config.control_vectors[0] = {"a.gguf", -std::numeric_limits<float>::infinity(), 0, -1};
    CHECK(has_text(validate(config, false), "finite"));
    config.control_vectors[0] = {"", 1.0f, 0, -1};
    CHECK(has_text(validate(config, false), "a file is expected"));
    config.control_vectors[0] = {"a.gguf", 1.0f, 5, 2};
    CHECK(has_text(validate(config, false), "FIRST:LAST"));
}

void test_lora(const TempDir& tmp) {
    LoraSpec spec;
    std::string error;
    CHECK(parse_lora_spec("fix.lora.gguf", spec, error) && spec.path == "fix.lora.gguf" &&
          spec.scale == 1.0f && !spec.scale_explicit);
    CHECK(parse_lora_spec("fix.lora.gguf:1.0", spec, error) && spec.path == "fix.lora.gguf" &&
          spec.scale == 1.0f && spec.scale_explicit);
    CHECK(parse_lora_spec("fix.lora.gguf:0", spec, error) && spec.scale == 0.0f && spec.scale_explicit);
    CHECK(parse_lora_spec("fix.lora.gguf:-0", spec, error) && spec.scale == 0.0f && !std::signbit(spec.scale));
    CHECK(parse_lora_spec("fix.lora.gguf:-0.75", spec, error) && spec.scale == -0.75f && spec.scale_explicit);
    CHECK(parse_lora_spec("C:\\lora\\fix.lora.gguf", spec, error) && spec.path == "C:\\lora\\fix.lora.gguf" &&
          spec.scale == 1.0f && !spec.scale_explicit);
    CHECK(parse_lora_spec("C:\\lora\\fix.lora.gguf:0.5", spec, error) && spec.path == "C:\\lora\\fix.lora.gguf" &&
          spec.scale == 0.5f && spec.scale_explicit);
    CHECK(parse_lora_spec("C:fix.lora.gguf", spec, error) && spec.path == "C:fix.lora.gguf" && !spec.scale_explicit);
    CHECK(!parse_lora_spec("", spec, error) && !parse_lora_spec(":0.5", spec, error));
    CHECK(!parse_lora_spec("a.gguf:", spec, error) && !parse_lora_spec("a.gguf:nan", spec, error));
    CHECK(!parse_lora_spec("a.gguf:inf", spec, error) && !parse_lora_spec("a.gguf:1e99", spec, error));
    CHECK(!parse_lora_spec("a.gguf:1e400", spec, error) && !parse_lora_spec("a.gguf:-1e400", spec, error));
    CHECK(!parse_lora_spec("a.gguf:1e-50", spec, error) && !parse_lora_spec("a.gguf:-1e-50", spec, error));
    CHECK(!parse_lora_spec("a.gguf:1e-400", spec, error) && error.find("underflows float32") != std::string::npos);
    CHECK(!parse_lora_spec("a.gguf:-1e-400", spec, error) && error.find("underflows float32") != std::string::npos);
    CHECK(!parse_lora_spec("a.gguf:5e-46", spec, error) && error.find("underflows float32") != std::string::npos);
    CHECK(parse_lora_spec("a.gguf:1e-45", spec, error) && spec.scale > 0.0f);
    CHECK(parse_lora_spec("a.gguf:0.0", spec, error) && spec.scale == 0.0f && !std::signbit(spec.scale));
    CHECK(parse_lora_spec("a.gguf:-0.0", spec, error) && spec.scale == 0.0f && !std::signbit(spec.scale));
    CHECK(parse_lora_spec("a.gguf:0e-400", spec, error) && spec.scale == 0.0f && !std::signbit(spec.scale));
    CHECK(parse_lora_spec("a.gguf:-0.00e-400", spec, error) && spec.scale == 0.0f && !std::signbit(spec.scale));
    CHECK(!parse_lora_spec("a;b.gguf", spec, error));

    const ParseResult r = parse({"--lora", "a.gguf", "--lora=b.gguf:0.5", "--lora", "c.gguf:0", "--lora", "d.gguf:1.0"});
    CHECK(r.ok() && r.config.lora_adapters.size() == 4);
    CHECK(r.config.lora_adapters[0].path == "a.gguf" && !r.config.lora_adapters[0].scale_explicit);
    CHECK(r.config.lora_adapters[1].path == "b.gguf" && r.config.lora_adapters[1].scale == 0.5f);
    CHECK(r.config.lora_adapters[2].path == "c.gguf" && r.config.lora_adapters[2].scale == 0.0f);
    CHECK(r.config.lora_adapters[3].path == "d.gguf" && r.config.lora_adapters[3].scale == 1.0f &&
          r.config.lora_adapters[3].scale_explicit);

    const std::vector<std::string> argv = to_argv(r.config);
    CHECK((argv == std::vector<std::string>{"--lora", "a.gguf", "--lora", "b.gguf:0.5",
                                            "--lora", "c.gguf:0", "--lora", "d.gguf:1"}));
    Env env;
    for (const auto& [name, value] : to_environment(r.config)) env[name] = value;
    CHECK(env["TUNDRA_LORA"] == "a.gguf:1;b.gguf:0.5;c.gguf:0;d.gguf:1");
    CHECK(env["TUNDRA_LORA_SCALE_FLAG"] == "0;1;1;1");
    const ParseResult back = parse({}, env);
    CHECK(back.ok() && to_argv(back.config) == argv);
    CHECK(parse({"--lora", "cli.gguf"}, env).config.lora_adapters.size() == 1);
    CHECK(parse({}, {{"STRATA_LORA", "legacy.gguf:-0.25"}}).config.lora_adapters[0].scale == -0.25f);

    // P1 regression: stale LORA_SCALE_FLAG=0 or 0;1 must never erase explicit :0, :0.5, or :-1
    // in either TUNDRA_ or STRATA_ environment variables or in re-serialized second-parser argv.
    for (const char* mask : {"0", "0;1", "0;0;0"}) {
        for (const auto& [lvar, fvar] : std::vector<std::pair<std::string, std::string>>{
                 {"TUNDRA_LORA", "TUNDRA_LORA_SCALE_FLAG"},
                 {"STRATA_LORA", "STRATA_LORA_SCALE_FLAG"},
                 {"TUNDRA_LORA", "STRATA_LORA_SCALE_FLAG"}}) {
            const ParseResult p = parse({}, {{lvar, "z.gguf:0;h.gguf:0.5;n.gguf:-1"}, {fvar, mask}});
            CHECK(p.ok() && p.config.lora_adapters.size() == 3);
            const std::vector<std::string> av = to_argv(p.config);
            CHECK((av == std::vector<std::string>{"--lora", "z.gguf:0", "--lora", "h.gguf:0.5", "--lora", "n.gguf:-1"}));
            LoraSpec s0, s1, s2;
            CHECK(parse_lora_spec(av[1], s0, error) && s0.scale == 0.0f && s0.scale_explicit);
            CHECK(parse_lora_spec(av[3], s1, error) && s1.scale == 0.5f && s1.scale_explicit);
            CHECK(parse_lora_spec(av[5], s2, error) && s2.scale == -1.0f && s2.scale_explicit);

            const ParseResult cli_win = parse({"--lora", "win.gguf:0"},
                                              {{lvar, "z.gguf:1"}, {fvar, mask}});
            CHECK(cli_win.ok() && to_argv(cli_win.config) == std::vector<std::string>({"--lora", "win.gguf:0"}));
        }
    }

    CHECK(has_error(parse({"--lora"}), "--lora: a value is expected"));
    CHECK(has_error(parse({"--lora", "bad.bin"}), "--lora: a .gguf file is expected"));
    CHECK(has_error(parse({"--lora", "a.gguf:nan"}), "--lora: the scale after ':' must be a number"));
    CHECK(has_error(parse({"--lora", "a.gguf:1e-50"}), "--lora: non-zero LoRA scale underflows float32"));
    CHECK(has_error(parse({"--lora", "a.gguf:1e-400"}), "--lora: non-zero LoRA scale underflows float32"));
    CHECK(has_error(parse({"--lora", "a.gguf:-1e-400"}), "--lora: non-zero LoRA scale underflows float32"));
    CHECK(has_error(parse({}, {{"TUNDRA_LORA", "a.gguf:1e-400"}}), "TUNDRA_LORA: non-zero LoRA scale underflows float32"));
    CHECK(parse({"--lora", "a.gguf:0e-400"}).ok() && parse({"--lora", "a.gguf:-0.0"}).ok());

    const std::string f1 = tmp.file("lora/ok.lora.gguf");
    const std::string gone = (tmp.path / "lora" / "missing.lora.gguf").string();
    CHECK(parse({"--lora", f1 + ":0.5"}, {}, true).ok());
    CHECK(has_error(parse({"--lora", gone}, {}, true), "--lora: file not found"));
    CHECK(unified_flags_help().find("--lora FILE.gguf[:SCALE]") != std::string_view::npos);
}

void test_illegal_values() {
    CHECK(has_error(parse({"--offload", "disk"}), "vram, ram or nvme is expected, got 'disk'"));
    CHECK(has_error(parse({"--specdec", "dflash"}), "auto, dflash2, dfly, dspark, mtp or off is expected"));
    CHECK(has_error(parse({"--expert-predictor", "net.bin"}), "--expert-predictor: a .gguf file is expected"));
    CHECK(has_error(parse({"--looped-adapter", "loop.safetensors"}), "--looped-adapter: a .gguf file is expected"));
    CHECK(parse({"--expert-predictor", "NET.GGUF"}).ok());
    for (const char* flag : {"--tp", "--ep", "--offload", "--specdec", "--expert-predictor", "--cvec",
                             "--router-plugin", "--looped-adapter", "--cvec-scale", "--cvec-layers"}) {
        CHECK(has_error(parse({flag}), std::string(flag) + ": a value is expected"));
        CHECK(has_error(parse({std::string(flag) + "="}), std::string(flag) + ": a value is expected"));
        CHECK(has_error(parse({flag, "--serve"}), std::string(flag) + ": a value is expected"));
    }
    for (const char* bad : {":arg", "name:", "bad name", "-lead", "a/b"})
        CHECK(has_error(parse({"--router-plugin", bad}), "--router-plugin: name or name:arg is expected"));
    for (const char* good : {"topk", "topk:8", "my_router.v2:a:b", "r-1"})
        CHECK(parse({"--router-plugin", good}).ok());

    ExecutionConfig config;
    config.tp_degree = 3;
    CHECK(has_text(validate(config, false), "--tp must be 1, 2 or 4, got 3"));
    config = {};
    config.tp_degree = 2;                    // the mode was left at single
    CHECK(has_text(validate(config, false), "the parallel mode is single"));
    config.parallel_mode = ParallelMode::TP;
    CHECK(validate(config, false).empty());
    config.device_ids = {0, 1, 2};
    CHECK(has_text(validate(config, false), "--tp 2 needs 2 GPUs, 3 are named"));
    config.device_ids = {1, 1};
    CHECK(has_text(validate(config, false), "named twice"));
    config.device_ids = {0, -1};
    CHECK(has_text(validate(config, false), "cannot be negative"));
    config.device_ids = {2, 3};
    CHECK(validate(config, false).empty());
    config.cpu_lane_threads = -1;
    config.specdec_max_draft = -4;
    CHECK(validate(config, false).size() == 2);
    config = {};
    config.parallel_mode = static_cast<ParallelMode>(9);
    config.offload_tier = static_cast<OffloadTier>(9);
    config.specdec_kind = static_cast<SpecDecKind>(9);
    CHECK(validate(config, false).size() == 3);
}

void test_files(const TempDir& tmp) {
    const std::string predictor = tmp.file("files/expertnet.gguf");
    const std::string looped = tmp.file("files/looped.gguf");
    const std::string vec = tmp.file("files/steer.gguf");
    const std::string profile = tmp.file("files/profile.bin", "profile-bytes");
    const std::string gone = (tmp.path / "files" / "missing.gguf").string();

    const ParseResult ok = parse({"--expert-predictor", predictor, "--looped-adapter", looped, "--cvec",
                                  vec + ":0.5", "--expert-profile", profile}, {}, true);
    CHECK(ok.ok());
    CHECK(has_error(parse({"--expert-predictor", gone}, {}, true), "--expert-predictor: file not found"));
    CHECK(has_error(parse({"--looped-adapter", gone}, {}, true), "--looped-adapter: file not found"));
    CHECK(has_error(parse({"--cvec", gone + ":0.5"}, {}, true), "--cvec: file not found"));
    CHECK(has_error(parse({"--expert-profile", gone}, {}, true), "--expert-profile: file not found"));
    CHECK(has_error(parse({"--expert-predictor", tmp.path.string()}, {}, true), "a .gguf file is expected"));
    CHECK(parse({"--expert-predictor", gone}, {}, false).ok());     // a dry run does not look at the disk
    CHECK(has_error(parse({}, {{"TUNDRA_EXPERT_PREDICTOR", gone}}, true), "file not found"));

    // The expert profile is an input: it stays in the family's arguments, and
    // nothing may be told to write over it.
    const ParseResult kept = parse({"--expert-profile", profile, "--serve"}, {}, true);
    CHECK(kept.ok() && kept.config.expert_profile_path == profile);
    CHECK((kept.passthrough == std::vector<std::string>{"--expert-profile", profile, "--serve"}));
    const ParseResult clash = parse({"--expert-profile", profile, "--expert-profile-save", profile}, {}, true);
    CHECK(has_error(clash, "--expert-profile is read-only"));
    const std::string alias = (tmp.path / "files" / "." / "profile.bin").string();   // another name of the same file
    CHECK(has_error(parse({"--expert-profile=" + profile, "--expert-profile-save=" + alias}, {}, true), "read-only"));
    CHECK(parse({"--expert-profile", profile, "--expert-profile-save", (tmp.path / "files" / "new.bin").string()},
                {}, true).ok());
    CHECK(has_error(parse({"--expert-profile"}), "--expert-profile: a file is expected"));
    CHECK(is_expert_profile(kept.config, alias) && !is_expert_profile(kept.config, vec) &&
          !is_expert_profile(ExecutionConfig{}, profile));

    // Reading a config never changes the profile.
    std::ifstream in(profile, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(bytes == "profile-bytes");
}

void test_environment() {
    const Env all{{"TUNDRA_PARALLEL", "hybrid"}, {"TUNDRA_TP", "2"}, {"TUNDRA_EP", "4"},
                  {"TUNDRA_OFFLOAD", "ram"}, {"TUNDRA_EXPERT_PREDICTOR", "net.gguf"},
                  {"TUNDRA_CVEC", "a.gguf:0.5; b.gguf ;C:\\v\\c.gguf:2"}, {"TUNDRA_SPECDEC", "mtp"},
                  {"TUNDRA_ROUTER_PLUGIN", "topk:8"}, {"TUNDRA_LOOPED_ADAPTER", "loop.gguf"}};
    const ParseResult r = parse({"--serve"}, all);
    CHECK(r.ok() && r.parallel_mode_explicit && r.config.parallel_mode == ParallelMode::Hybrid);
    CHECK(r.config.tp_degree == 2 && r.config.ep_degree == 4 && r.config.offload_tier == OffloadTier::RAM);
    CHECK(r.config.expert_predictor_path == "net.gguf" && r.config.specdec_kind == SpecDecKind::MTP);
    CHECK(r.config.router_plugin_spec == "topk:8" && r.config.looped_adapter_path == "loop.gguf");
    CHECK(r.config.control_vectors.size() == 3 && r.config.control_vectors[1].path == "b.gguf" &&
          r.config.control_vectors[2].path == "C:\\v\\c.gguf" && r.config.control_vectors[2].scale == 2.0f);
    CHECK((r.passthrough == std::vector<std::string>{"--serve"}));

    // The older STRATA_ names still work; TUNDRA_ wins over them; the command line wins over both.
    CHECK(parse({}, {{"STRATA_TP", "4"}}).config.tp_degree == 4);
    CHECK(parse({}, {{"STRATA_EP", "2"}}).config.parallel_mode == ParallelMode::EP);
    CHECK(parse({}, {{"STRATA_TP", "4"}, {"TUNDRA_TP", "2"}}).config.tp_degree == 2);
    CHECK(parse({"--tp", "1"}, {{"STRATA_TP", "4"}, {"TUNDRA_TP", "2"}}).config.tp_degree == 1);
    CHECK(parse({}, {{"STRATA_OFFLOAD", "nvme"}}).config.offload_tier == OffloadTier::NVMe);
    CHECK(parse({"--offload", "ram"}, {{"TUNDRA_OFFLOAD", "nvme"}}).config.offload_tier == OffloadTier::RAM);
    CHECK(parse({"--specdec", "off"}, {{"TUNDRA_SPECDEC", "mtp"}}).config.specdec_kind == SpecDecKind::Off);
    const ParseResult cli_cvec = parse({"--cvec", "cli.gguf"}, {{"TUNDRA_CVEC", "env.gguf"}});
    CHECK(cli_cvec.config.control_vectors.size() == 1 && cli_cvec.config.control_vectors[0].path == "cli.gguf");
    CHECK(parse({"--parallel", "tp", "--tp", "2"}, {{"TUNDRA_PARALLEL", "ep"}}).config.parallel_mode ==
          ParallelMode::TP);
    CHECK(parse({}, {{"TUNDRA_TP", ""}, {"STRATA_TP", "2"}}).config.tp_degree == 2);   // empty is not set

    // A wrong value names the variable it came from.
    CHECK(has_error(parse({}, {{"TUNDRA_TP", "3"}}), "TUNDRA_TP: 1, 2 or 4 is expected"));
    CHECK(has_error(parse({}, {{"STRATA_EP", "8"}}), "STRATA_EP: 1, 2 or 4 is expected"));
    CHECK(has_error(parse({}, {{"TUNDRA_PARALLEL", "4"}}), "TUNDRA_PARALLEL: tp, ep or hybrid is expected"));
    CHECK(has_error(parse({}, {{"TUNDRA_OFFLOAD", "disk"}}), "TUNDRA_OFFLOAD"));
    CHECK(has_error(parse({}, {{"TUNDRA_SPECDEC", "fast"}}), "TUNDRA_SPECDEC"));
    const ParseResult env_minus = parse({}, {{"TUNDRA_CVEC", "a.gguf:-2;b.gguf:0.5"}});
    CHECK(env_minus.ok() && env_minus.config.control_vectors.size() == 2 &&
          env_minus.config.control_vectors[0].scale == -2.0f && env_minus.config.control_vectors[1].scale == 0.5f);
    CHECK(has_error(parse({}, {{"TUNDRA_CVEC", "a.gguf:nan"}}), "TUNDRA_CVEC: the scale after ':' must be a number"));

    // TUNDRA_CVEC_LAYERS: one FIRST:LAST for each entry of TUNDRA_CVEC, in order. An empty entry is every layer.
    const ParseResult ranged = parse({}, {{"TUNDRA_CVEC", "a.gguf:-0.5;b.gguf;c.gguf:2"},
                                          {"TUNDRA_CVEC_LAYERS", "3:12;;8:-1"}});
    CHECK(ranged.ok() && ranged.config.control_vectors.size() == 3);
    CHECK(ranged.config.control_vectors[0].layer_begin == 3 && ranged.config.control_vectors[0].layer_end == 12 &&
          ranged.config.control_vectors[1].layer_begin == 0 && ranged.config.control_vectors[1].layer_end == -1 &&
          ranged.config.control_vectors[2].layer_begin == 8 && ranged.config.control_vectors[2].layer_end == -1);
    const ParseResult legacy_ranged = parse({}, {{"STRATA_CVEC", "a.gguf"}, {"STRATA_CVEC_LAYERS", "1:41"}});
    CHECK(legacy_ranged.ok() && legacy_ranged.config.control_vectors[0].layer_begin == 1 &&
          legacy_ranged.config.control_vectors[0].layer_end == 41);
    CHECK(has_error(parse({}, {{"TUNDRA_CVEC", "a.gguf"}, {"TUNDRA_CVEC_LAYERS", "1:4;2:5"}}),
                    "TUNDRA_CVEC_LAYERS: more layer ranges than control vectors"));
    CHECK(has_error(parse({}, {{"TUNDRA_CVEC", "a.gguf"}, {"TUNDRA_CVEC_LAYERS", "9:3"}}),
                    "TUNDRA_CVEC_LAYERS: FIRST:LAST with 0 <= FIRST <= LAST is expected, got '9:3'"));
    CHECK(has_error(parse({}, {{"TUNDRA_CVEC_LAYERS", "1:4"}}), "TUNDRA_CVEC_LAYERS: it names layers of TUNDRA_CVEC"));
    // --cvec on the command line replaces both variables.
    const ParseResult cli_over = parse({"--cvec", "cli.gguf"}, {{"TUNDRA_CVEC", "env.gguf"},
                                                               {"TUNDRA_CVEC_LAYERS", "3:12"}});
    CHECK(cli_over.ok() && cli_over.config.control_vectors.size() == 1 &&
          cli_over.config.control_vectors[0].layer_begin == 0 && cli_over.config.control_vectors[0].layer_end == -1);
    CHECK(has_error(parse({}, {{"TUNDRA_DISABLE", "vision,audio"}}),
                    "TUNDRA_DISABLE: vision, prompt-cache, tools or thinking is expected, got 'audio'"));

    // read_environment off: the command line only.
    std::vector<std::string_view> none;
    ParseOptions quiet;
    quiet.check_files = false;
    quiet.read_environment = false;
    CHECK(parse_cli(std::span<const std::string_view>(none), lookup(all), quiet).config.tp_degree == 1);
}

void test_capability_switches() {
    const ParseResult off = parse({"--no-vision", "--no-prompt-cache", "--no-tools", "--no-thinking", "--serve"});
    CHECK(off.ok() && !off.config.defaults.vision && !off.config.defaults.prompt_cache &&
          !off.config.defaults.tools && !off.config.defaults.thinking);
    CHECK((off.passthrough == std::vector<std::string>{"--serve"}));
    const ParseResult one = parse({"--no-tools"});
    CHECK(one.config.defaults.vision && one.config.defaults.prompt_cache && !one.config.defaults.tools &&
          one.config.defaults.thinking);

    const ParseResult env = parse({}, {{"TUNDRA_DISABLE", "vision, Prompt-Cache,tools ,thinking,"}});
    CHECK(env.ok() && !env.config.defaults.vision && !env.config.defaults.prompt_cache &&
          !env.config.defaults.tools && !env.config.defaults.thinking);
    const ParseResult legacy_env = parse({}, {{"STRATA_DISABLE", "prompt_cache"}});
    CHECK(legacy_env.ok() && legacy_env.config.defaults.vision && !legacy_env.config.defaults.prompt_cache);
    // A flag and the variable add up: each switches off what it names.
    const ParseResult sum = parse({"--no-vision"}, {{"TUNDRA_DISABLE", "tools"}});
    CHECK(!sum.config.defaults.vision && !sum.config.defaults.tools && sum.config.defaults.thinking);
    // A name that meant something else before is not ours: it changes nothing.
    CHECK(parse({}, {{"STRATA_TOOLS", "/opt/tools"}, {"STRATA_VISION", "0"}}).config.defaults.tools);
    CHECK(parse({}, {{"STRATA_TOOLS", "/opt/tools"}, {"STRATA_VISION", "0"}}).config.defaults.vision);
    // The family's own --vision keeps its meaning and its value.
    const ParseResult legacy = parse({"--vision", "off", "--vision-mode", "cpu"});
    CHECK(legacy.config.defaults.vision && legacy.passthrough.size() == 4);

    ModelCapabilities none;                  // a text model: no pictures, the rest by default
    CHECK(!enabled_capabilities(ExecutionConfig{}.defaults, none).vision);
    CHECK(enabled_capabilities(ExecutionConfig{}.defaults, none).tools);
    ModelCapabilities all;
    all.supports_vision = true;
    const EnabledCapabilities on = enabled_capabilities(ExecutionConfig{}.defaults, all);
    CHECK(on.vision && on.prompt_cache && on.tools && on.thinking);
    const EnabledCapabilities user_off = enabled_capabilities(off.config.defaults, all);
    CHECK(!user_off.vision && !user_off.prompt_cache && !user_off.tools && !user_off.thinking);
    all.supports_tools = all.supports_thinking = all.supports_prompt_cache = false;
    const EnabledCapabilities model_off = enabled_capabilities(ExecutionConfig{}.defaults, all);
    CHECK(model_off.vision && !model_off.prompt_cache && !model_off.tools && !model_off.thinking);
}

void test_round_trip() {
    const ParseResult r = parse({"--parallel", "hybrid", "--tp", "4", "--ep", "2", "--offload", "ram",
                                 "--expert-predictor", "net.gguf", "--cvec", "a.gguf:0.8", "--cvec-layers", "4:30",
                                 "--cvec", "C:\\v\\b.gguf", "--specdec", "dspark", "--router-plugin", "topk:8",
                                 "--looped-adapter", "loop.gguf", "--no-vision", "--no-thinking"});
    CHECK(r.ok());
    const std::vector<std::string> argv = to_argv(r.config);
    const ParseResult again = parse(argv);
    CHECK(again.ok() && again.passthrough.empty() && to_argv(again.config) == argv);
    CHECK(again.config.control_vectors.size() == 2 && again.config.control_vectors[0].scale == 0.8f &&
          again.config.control_vectors[0].layer_begin == 4 && again.config.control_vectors[0].layer_end == 30 &&
          again.config.control_vectors[1].path == "C:\\v\\b.gguf");
    CHECK(!again.config.defaults.vision && again.config.defaults.tools && !again.config.defaults.thinking);

    Env env;
    for (const auto& [name, value] : to_environment(r.config)) {
        CHECK(name.rfind("TUNDRA_", 0) == 0);
        env[name] = value;
    }
    const ParseResult from_env = parse({}, env);
    CHECK(from_env.ok() && from_env.config.parallel_mode == ParallelMode::Hybrid && from_env.config.tp_degree == 4 &&
          from_env.config.ep_degree == 2 && from_env.config.offload_tier == OffloadTier::RAM &&
          from_env.config.specdec_kind == SpecDecKind::DSpark && from_env.config.control_vectors.size() == 2 &&
          from_env.config.control_vectors[0].scale == 0.8f && !from_env.config.defaults.vision &&
          !from_env.config.defaults.thinking && from_env.config.defaults.prompt_cache);
    // The layer range of a control vector survives the environment (TUNDRA_CVEC_LAYERS).
    CHECK(env.count("TUNDRA_CVEC_LAYERS") == 1 && env["TUNDRA_CVEC_LAYERS"] == "4:30;");
    CHECK(from_env.config.control_vectors[0].layer_begin == 4 && from_env.config.control_vectors[0].layer_end == 30 &&
          from_env.config.control_vectors[1].layer_begin == 0 && from_env.config.control_vectors[1].layer_end == -1);
    CHECK(to_argv(from_env.config) == argv);

    // Negative scales and a range on a later vector: flags -> variables -> flags, nothing lost.
    const ParseResult steer = parse({"--parallel", "tp", "--tp", "1", "--cvec", "a.gguf:-0.5", "--cvec", "b.gguf:-2",
                                     "--cvec-layers", "7:19", "--no-tools", "--no-prompt-cache"});
    CHECK(steer.ok() && steer.config.parallel_mode == ParallelMode::Single);
    Env steer_env;
    for (const auto& [name, value] : to_environment(steer.config)) steer_env[name] = value;
    CHECK(steer_env.count("TUNDRA_PARALLEL") == 0 && steer_env.count("TUNDRA_TP") == 0);
    CHECK(steer_env["TUNDRA_CVEC"] == "a.gguf:-0.5;b.gguf:-2" && steer_env["TUNDRA_CVEC_LAYERS"] == ";7:19");
    CHECK(steer_env["TUNDRA_DISABLE"] == "prompt-cache,tools");
    const ParseResult steer_back = parse({}, steer_env);
    CHECK(steer_back.ok() && steer_back.config.control_vectors.size() == 2 &&
          steer_back.config.control_vectors[0].scale == -0.5f && steer_back.config.control_vectors[1].scale == -2.0f &&
          steer_back.config.control_vectors[0].layer_end == -1 && steer_back.config.control_vectors[1].layer_begin == 7 &&
          steer_back.config.control_vectors[1].layer_end == 19);
    CHECK(!steer_back.config.defaults.tools && !steer_back.config.defaults.prompt_cache &&
          steer_back.config.defaults.vision && steer_back.config.defaults.thinking);
    CHECK(to_argv(steer_back.config) == to_argv(steer.config));
}

void test_max_context() {
    // ExecutionConfig::max_context: 0 is the model's or the adapter's own default.
    CHECK(ExecutionConfig{}.max_context == 0);
    const ParseResult flag = parse({"--native", "m.gguf", "--max-context", "4096", "--serve"});
    CHECK(flag.ok() && flag.config.max_context == 4096);
    // Recorded, and left in place: each engine takes its context under its own flag.
    CHECK((flag.passthrough == std::vector<std::string>{"--native", "m.gguf", "--max-context", "4096", "--serve"}));
    const ParseResult alias = parse({"--context=262144"});
    CHECK(alias.ok() && alias.config.max_context == 262144);
    CHECK((alias.passthrough == std::vector<std::string>{"--context=262144"}));
    const ParseResult last = parse({"--context", "8192", "--max-context", "16384"});
    CHECK(last.ok() && last.config.max_context == 16384);          // the last one wins
    const ParseResult zero = parse({"--max-context", "0"});
    CHECK(zero.ok() && zero.config.max_context == 0);
    CHECK(to_argv(zero.config).empty() && to_environment(zero.config).empty());
    // After "--" the words are the family's: nothing is recorded.
    CHECK(parse({"--", "--max-context", "9"}).config.max_context == 0);

    // A wrong value names the flag that was typed.
    CHECK(has_error(parse({"--max-context", "-1"}), "--max-context: a number of tokens, 0 or more, is expected, got '-1'"));
    CHECK(has_error(parse({"--context", "32k"}), "--context: a number of tokens, 0 or more, is expected, got '32k'"));
    CHECK(has_error(parse({"--max-context", "4096.5"}), "got '4096.5'"));
    CHECK(has_error(parse({"--max-context", "99999999999"}), "got '99999999999'"));
    CHECK(has_error(parse({"--max-context="}), "--max-context: a number of tokens"));
    CHECK(has_error(parse({"--max-context"}), "--max-context: a value is expected"));
    CHECK(has_error(parse({"--context", "--serve"}), "--context: a value is expected"));

    // The environment: TUNDRA_ first, then STRATA_. A flag wins, also when it says 0.
    CHECK(parse({}, {{"TUNDRA_MAX_CONTEXT", "32768"}}).config.max_context == 32768);
    CHECK(parse({}, {{"STRATA_MAX_CONTEXT", "8192"}}).config.max_context == 8192);
    CHECK(parse({}, {{"TUNDRA_MAX_CONTEXT", "32768"}, {"STRATA_MAX_CONTEXT", "8192"}}).config.max_context == 32768);
    CHECK(parse({"--max-context", "4096"}, {{"TUNDRA_MAX_CONTEXT", "32768"}}).config.max_context == 4096);
    CHECK(parse({"--context", "0"}, {{"TUNDRA_MAX_CONTEXT", "32768"}}).config.max_context == 0);
    CHECK(has_error(parse({}, {{"TUNDRA_MAX_CONTEXT", "many"}}), "TUNDRA_MAX_CONTEXT: a number of tokens"));
    CHECK(has_error(parse({}, {{"STRATA_MAX_CONTEXT", "-8"}}), "STRATA_MAX_CONTEXT: a number of tokens"));
    // A variable adds no word to the family's arguments: the family reads config.max_context.
    CHECK((parse({"--serve"}, {{"TUNDRA_MAX_CONTEXT", "32768"}}).passthrough == std::vector<std::string>{"--serve"}));

    // Flags -> variables -> flags.
    const ParseResult r = parse({"--tp", "2", "--max-context", "131072"});
    CHECK(r.ok() && r.config.max_context == 131072);
    const std::vector<std::string> argv = to_argv(r.config);
    CHECK((argv == std::vector<std::string>{"--parallel", "tp", "--tp", "2", "--max-context", "131072"}));
    Env env;
    for (const auto& [name, value] : to_environment(r.config)) env[name] = value;
    CHECK(env.count("TUNDRA_MAX_CONTEXT") == 1 && env["TUNDRA_MAX_CONTEXT"] == "131072");
    const ParseResult back = parse({}, env);
    CHECK(back.ok() && back.config.max_context == 131072 && to_argv(back.config) == argv);
    const ParseResult again = parse(argv);
    CHECK(again.ok() && again.config.max_context == 131072 && to_argv(again.config) == argv);

    // A config a program filled in is checked the same way.
    ExecutionConfig config;
    config.max_context = -4;
    CHECK(has_text(validate(config, false), "--max-context cannot be negative, got -4"));
    config.max_context = 262144;
    CHECK(validate(config, false).empty());
    CHECK(unified_flags_help().find("--max-context N") != std::string_view::npos);
    CHECK(unified_flags_help().find("TUNDRA_MAX_CONTEXT") != std::string_view::npos);
}

void test_argv_entry() {
    const char* argv[] = {"tundra-hy4", "--native", "model.gguf", "--tp", "2", "--serve", nullptr};
    ParseOptions options;
    options.check_files = false;
    options.read_environment = false;
    const ParseResult r = parse_cli(6, argv, options);
    CHECK(r.ok() && r.config.tp_degree == 2 && r.config.parallel_mode == ParallelMode::TP);
    CHECK((r.passthrough == std::vector<std::string>{"--native", "model.gguf", "--serve"}));   // argv[0] is skipped
    CHECK(static_cast<bool>(process_environment()));
    CHECK(!process_environment()("TUNDRA_CORE_TEST_SURELY_NOT_SET"));
}

void test_vision_discovery(const TempDir& tmp) {
    const std::string model = tmp.file("hy41/Hy4.1-flash-Q4_K_M.gguf");
    CHECK(discover_vision_companion(model).empty());                       // nothing beside the model yet
    CHECK(discover_vision_companion("").empty());
    CHECK(discover_vision_companion((tmp.path / "nowhere" / "m.gguf").string()).empty());

    const std::string strata = tmp.file("hy41/Hy41-Vision.strata");
    CHECK(discover_vision_companion(model) == strata);
    const std::string vision = tmp.file("hy41/hy41-vision-encoder.gguf");
    CHECK(discover_vision_companion(model) == vision);
    const std::string inner = tmp.file("hy41/hy41-mmproj-q8.gguf");
    CHECK(discover_vision_companion(model) == inner);
    const std::string sub = tmp.file("hy41/vision/mmproj-sub.gguf");
    CHECK(discover_vision_companion(model) == sub);
    const std::string q8 = tmp.file("hy41/mmproj-Hy4.1-flash-Q8_0.gguf");
    CHECK(discover_vision_companion(model) == q8);
    const std::string bf16 = tmp.file("hy41/MMPROJ-Hy4.1-flash-bf16.gguf");   // case does not matter
    CHECK(discover_vision_companion(model) == bf16);
    tmp.file("hy41/notes-mmproj.txt");
    tmp.file("hy41/tokenizer.json");
    fs::create_directories(tmp.path / "hy41" / "mmproj-folder.gguf");         // a folder is not a file
    const std::vector<std::string> all = vision_companion_candidates(model);
    CHECK((all == std::vector<std::string>{bf16, q8, sub, inner, vision, strata}));
    CHECK(discover_vision_companion((tmp.path / "hy41").string()) == bf16);   // the folder names the same place

    // A model that is itself named like a picture reader is not its own companion.
    const std::string lone = tmp.file("solo/mmproj-only.gguf");
    CHECK(discover_vision_companion(lone).empty());
}

void test_registry() {
    AdapterRegistry registry;
    CHECK(registry.size() == 0 && registry.families().empty() && !registry.find_by_family("hy41"));
    CHECK(!registry.probe_model("hy41-arch", "m.gguf"));

    for (std::string_view id : kFamilyIds)
        CHECK(registry.register_adapter(std::make_shared<FakeAdapter>(family_caps(id), std::string(id) + "-arch")));
    CHECK(registry.size() == 6);
    CHECK((registry.families() == std::vector<std::string>{"dsv41", "glimmer", "hy41", "inkling", "nano", "qwen4"}));
    for (std::string_view id : kFamilyIds) {
        CHECK(is_known_family(id));
        IModelAdapter* adapter = registry.find_by_family(id);
        CHECK(adapter && adapter->capabilities().family_id == id);
        CHECK(registry.probe_model(std::string(id) + "-arch", "m.gguf") == adapter);
    }
    CHECK(!is_known_family("gpt") && !is_known_family(""));
    CHECK(!registry.find_by_family("HY41") && !registry.probe_model("unknown-arch", "m.gguf"));

    // A second adapter of a family is refused, the first one stays.
    IModelAdapter* first = registry.find_by_family("hy41");
    CHECK(!registry.register_adapter(std::make_shared<FakeAdapter>(family_caps("hy41"))));
    CHECK(registry.find_by_family("hy41") == first && registry.size() == 6);
    CHECK(!registry.register_adapter(std::shared_ptr<IModelAdapter>{}));
    CHECK(!registry.register_adapter(std::make_shared<FakeAdapter>(ModelCapabilities{})));   // no family id
    CHECK(!registry.register_adapter(AdapterRegistry::Factory{}));
    CHECK(registry.registration_errors().size() == 4 && has_text(registry.registration_errors(), "registered already"));

    // unique_ptr works too, and a factory is not run until someone looks.
    CHECK(registry.register_adapter(std::make_unique<FakeAdapter>(family_caps("extra_a"), "shared-arch")));
    int built = 0;
    CHECK(registry.register_adapter([&built]() -> std::unique_ptr<IModelAdapter> {
        ++built;
        return std::make_unique<FakeAdapter>(family_caps("extra_b"), "shared-arch");
    }, "extra_b"));
    CHECK(built == 0);
    CHECK(registry.find_by_family("extra_b") && built == 1);
    CHECK(registry.find_by_family("extra_b") && built == 1);
    // Several adapters accept one model: family id order decides.
    const auto both = registry.probe_all("shared-arch", "m.gguf");
    CHECK(both.size() == 2 && both[0] == registry.find_by_family("extra_a") &&
          both[1] == registry.find_by_family("extra_b"));
    CHECK(registry.probe_model("shared-arch", "m.gguf") == both[0]);

    // A factory that throws, returns nothing or reports another family is refused with a line.
    const std::size_t errors_before = registry.registration_errors().size();
    registry.register_adapter([]() -> std::unique_ptr<IModelAdapter> { throw std::runtime_error("no GPU"); }, "boom");
    registry.register_adapter([]() -> std::unique_ptr<IModelAdapter> { return nullptr; });
    registry.register_adapter([]() -> std::unique_ptr<IModelAdapter> {
        return std::make_unique<FakeAdapter>(family_caps("other"));
    }, "claimed");
    CHECK(!registry.find_by_family("boom") && !registry.find_by_family("claimed") && !registry.find_by_family("other"));
    CHECK(registry.registration_errors().size() == errors_before + 3);
    CHECK(has_text(registry.registration_errors(), "no GPU") &&
          has_text(registry.registration_errors(), "'claimed' reports the family 'other'"));

    CHECK(registry.unregister_adapter("extra_a") && !registry.unregister_adapter("extra_a"));
    CHECK(!registry.find_by_family("extra_a") && registry.size() == 7);
    registry.clear();
    CHECK(registry.size() == 0 && registry.registration_errors().empty());
}

void test_registry_threads() {
    // Registration and lookups from many threads at once: every family lands once.
    AdapterRegistry registry;
    constexpr int kThreads = 8, kPerThread = 40;
    static std::vector<std::string> names;      // family_id is a view: the names outlive the adapters
    names.clear();
    for (int i = 0; i < kThreads * kPerThread; ++i) names.push_back("family_" + std::to_string(1000 + i));
    std::vector<std::thread> threads;
    std::vector<int> accepted(kThreads, 0);
    for (int t = 0; t < kThreads; ++t)
        threads.emplace_back([&, t] {
            for (int i = 0; i < kPerThread; ++i) {
                const std::string& mine = names[static_cast<std::size_t>(t * kPerThread + i)];
                const std::string& shared = names[static_cast<std::size_t>(i)];      // every thread fights for these
                if (i % 2 == 0)
                    accepted[static_cast<std::size_t>(t)] +=
                        registry.register_adapter(std::make_shared<FakeAdapter>(family_caps(mine)));
                else
                    accepted[static_cast<std::size_t>(t)] += registry.register_adapter(
                        [&mine]() -> std::unique_ptr<IModelAdapter> {
                            return std::make_unique<FakeAdapter>(family_caps(mine));
                        });
                registry.register_adapter(std::make_shared<FakeAdapter>(family_caps(shared)));
                (void)registry.find_by_family(shared);
                (void)registry.families();
                (void)registry.probe_model("nothing", "m.gguf");
            }
        });
    for (std::thread& thread : threads) thread.join();
    int total = 0;
    for (int count : accepted) total += count;
    const std::vector<std::string> families = registry.families();
    CHECK(families.size() == static_cast<std::size_t>(kThreads * kPerThread));
    CHECK(std::is_sorted(families.begin(), families.end()));
    for (const std::string& name : names) CHECK(registry.find_by_family(name) != nullptr);
    // Thread 0 owns names 0..39, which every thread also registered: some of its own were taken first.
    CHECK(total >= (kThreads - 1) * kPerThread && total <= kThreads * kPerThread);
}

void test_static_registration() {
    AdapterRegistry& registry = AdapterRegistry::instance();
    CHECK(&registry == &AdapterRegistry::instance());
    IModelAdapter* a = registry.find_by_family("macro_a");
    CHECK(a && a->capabilities().family_id == "macro_a");
    CHECK(registry.find_by_family("macro_b") && registry.find_by_family("macro_c"));
    CHECK(registry.probe_model("macro-a-arch", "m.gguf") == a);
    // The two-word form checks the name: the wrong one is refused and reported.
    CHECK(!registry.find_by_family("macro_claimed") && !registry.find_by_family("macro_real"));
    CHECK(has_text(registry.registration_errors(), "'macro_claimed' reports the family 'macro_real'"));
    CHECK((registry.families() == std::vector<std::string>{"macro_a", "macro_b", "macro_c"}));
}

// A small GGUF file: the header, some metadata of several types, then the architecture.
std::string write_gguf(const TempDir& tmp, const std::string& name, const std::string& arch, bool arch_first) {
    std::string bytes;
    const auto u32 = [&](std::uint32_t v) { for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<char>(v >> (8 * i))); };
    const auto u64 = [&](std::uint64_t v) { for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<char>(v >> (8 * i))); };
    const auto str = [&](std::string_view s) { u64(s.size()); bytes.append(s); };
    const auto key_arch = [&] { str("general.architecture"); u32(8); str(arch); };
    bytes.append("GGUF");
    u32(3);
    u64(0);
    u64(arch.empty() ? 5 : 6);
    if (arch_first && !arch.empty()) key_arch();
    str("general.alignment"); u32(4); u32(32);
    str("general.quantized"); u32(7); bytes.push_back(1);
    str("tokenizer.tokens"); u32(9); u32(8); u64(3); str("a"); str("bc"); str("");
    str("tokenizer.scores"); u32(9); u32(6); u64(4); bytes.append(16, '\0');
    str("general.size"); u32(10); u64(1234567890123ull);
    if (!arch_first && !arch.empty()) key_arch();
    return tmp.file(name, bytes);
}

void test_gguf_architecture(const TempDir& tmp) {
    CHECK(read_gguf_architecture(write_gguf(tmp, "gguf/first.gguf", "hy41", true)) == "hy41");
    CHECK(read_gguf_architecture(write_gguf(tmp, "gguf/last.gguf", "qwen4", false)) == "qwen4");
    CHECK(!read_gguf_architecture(write_gguf(tmp, "gguf/none.gguf", "", false)));
    CHECK(!read_gguf_architecture(tmp.file("gguf/text.gguf", "not a model file at all")));
    CHECK(!read_gguf_architecture(tmp.file("gguf/short.gguf", "GGUF")));
    CHECK(!read_gguf_architecture(tmp.file("gguf/empty.gguf", "")));
    CHECK(!read_gguf_architecture((tmp.path / "gguf").string()));            // a folder
    CHECK(!read_gguf_architecture((tmp.path / "gguf" / "absent.gguf").string()));
    CHECK(!read_gguf_architecture(""));
    // A file cut in the middle of its metadata gives no answer and no crash.
    std::ifstream in(write_gguf(tmp, "gguf/whole.gguf", "glimmer", false), std::ios::binary);
    const std::string whole((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (std::size_t cut : {std::size_t{8}, std::size_t{20}, std::size_t{60}, whole.size() - 3})
        CHECK(!read_gguf_architecture(tmp.file("gguf/cut.gguf", whole.substr(0, cut))));
    // A length that points far past the end of the file.
    std::string lying("GGUF");
    lying.append("\x03\0\0\0", 4).append(8, '\0').append("\x01\0\0\0\0\0\0\0", 8).append(8, '\xff');
    CHECK(!read_gguf_architecture(tmp.file("gguf/lying.gguf", lying)));
}

void test_router(const TempDir& tmp) {
    // Every family: the same flags, the same route, the capabilities on by default.
    AdapterRegistry registry;
    std::map<std::string, FakeAdapter*, std::less<>> adapters;
    for (std::string_view id : kFamilyIds) {
        auto adapter = std::make_shared<FakeAdapter>(family_caps(id), std::string(id));
        adapters[std::string(id)] = adapter.get();
        CHECK(registry.register_adapter(adapter));
    }
    for (std::string_view id : kFamilyIds) {
        const std::string folder = std::string(id);
        const std::string model = write_gguf(tmp, "route/" + folder + "/model.gguf", std::string(id), true);
        const std::string mmproj = tmp.file("route/" + folder + "/mmproj-" + folder + "-bf16.gguf");
        ParseResult parsed = parse({"--tp", "2", "--offload", "ram", "--cvec", "steer.gguf:0.5", "--serve"});
        CHECK(parsed.ok());
        parsed.config.model_path = model;

        // Found by the model alone, and by the family name: the same adapter.
        const SessionRoute route = route_session(parsed.config, {}, registry);
        CHECK(route.ok() && route.adapter == adapters[folder] && route.gguf_arch == id);
        CHECK(route_session(parsed.config, id, registry).adapter == route.adapter);
        CHECK(route.capabilities.family_id == id);
        CHECK(route.config.parallel_mode == ParallelMode::TP && route.config.tp_degree == 2);
        // On by default, and the picture reader beside the model is found.
        CHECK(route.enabled.vision && route.enabled.prompt_cache && route.enabled.tools && route.enabled.thinking);
        CHECK(route.config.vision_path == mmproj);
        // auto means the family's own drafter.
        CHECK(route.config.specdec_kind == family_caps(id).native_specdec);

        const std::unique_ptr<IModelSession> session = open_session(route);
        CHECK(session && session->decode_step() == 7 && adapters[folder]->seen == &route.config);

        // --no-vision: no picture reader is looked for, the rest stays on.
        ParseResult blind = parse({"--no-vision", "--specdec", "off"});
        blind.config.model_path = model;
        const SessionRoute dark = route_session(blind.config, id, registry);
        CHECK(dark.ok() && !dark.enabled.vision && dark.config.vision_path.empty() && dark.enabled.tools);
        CHECK(!dark.config.defaults.vision && dark.config.specdec_kind == SpecDecKind::Off);

        // A picture reader the user named is kept as it is.
        ExecutionConfig named = parsed.config;
        named.vision_path = "own-reader.gguf";
        CHECK(route_session(named, id, registry).config.vision_path == "own-reader.gguf");
    }

    // A model that cannot do something: it is off whatever the defaults say.
    ModelCapabilities plain = family_caps("plain");
    plain.supports_vision = plain.supports_tools = false;
    plain.native_specdec = SpecDecKind::Off;
    FakeAdapter text_only(plain);
    ExecutionConfig config;
    config.model_path = (tmp.path / "route" / "hy41" / "model.gguf").string();   // a picture reader lies beside it
    config.vision_path = "reader.gguf";
    const SessionRoute limited = route_session(config, text_only);
    CHECK(limited.ok() && !limited.enabled.vision && !limited.enabled.tools && limited.enabled.thinking &&
          limited.enabled.prompt_cache);
    CHECK(limited.config.vision_path.empty() && has_text(limited.warnings, "does not read pictures"));
    CHECK(!limited.config.defaults.vision && !limited.config.defaults.tools && limited.config.defaults.thinking);
    CHECK(limited.config.specdec_kind == SpecDecKind::Off);            // auto, and the model has no drafter

    // What a model cannot run is an error of the route, not a crash later.
    ModelCapabilities narrow = family_caps("narrow");
    narrow.supports_tp = narrow.supports_hybrid_parallel = false;
    FakeAdapter no_tp(narrow);
    ExecutionConfig wants_tp;
    wants_tp.tp_degree = 4;                                            // the mode is left to follow the degrees
    const SessionRoute refused = route_session(wants_tp, no_tp);
    CHECK(!refused.ok() && refused.config.parallel_mode == ParallelMode::TP &&
          has_text(refused.errors, "narrow does not run tensor parallel"));
    CHECK(!open_session(refused));
    ExecutionConfig wants_ep;
    wants_ep.ep_degree = 2;
    CHECK(route_session(wants_ep, no_tp).ok());
    wants_ep.tp_degree = 2;
    CHECK(has_text(route_session(wants_ep, no_tp).errors, "does not run hybrid parallel"));

    ModelCapabilities dense = family_caps("dense");
    dense.is_moe = false;
    FakeAdapter no_experts(dense);
    ExecutionConfig expert_options;
    expert_options.expert_predictor_path = "net.gguf";
    expert_options.router_plugin_spec = "topk";
    expert_options.expert_profile_path = "profile.bin";
    expert_options.ep_degree = 2;
    const SessionRoute dense_route = route_session(expert_options, no_experts);
    CHECK(dense_route.errors.size() == 4 && has_text(dense_route.errors, "--expert-predictor does not apply") &&
          has_text(dense_route.errors, "--router-plugin does not apply") &&
          has_text(dense_route.errors, "--expert-profile does not apply") &&
          has_text(dense_route.errors, "expert parallel does not apply"));
    ExecutionConfig dense_tp;
    dense_tp.tp_degree = 2;
    CHECK(route_session(dense_tp, no_experts).ok());                   // tensor parallel needs no experts

    // A config that is wrong on its own is refused before any adapter is asked.
    ExecutionConfig broken;
    broken.tp_degree = 3;
    CHECK(has_text(route_session(broken, text_only).errors, "--tp must be 1, 2 or 4"));

    // No adapter: the error says what is registered.
    ExecutionConfig unknown;
    unknown.model_path = write_gguf(tmp, "other/model.gguf", "llama", true);
    const SessionRoute lost = route_session(unknown, {}, registry);
    CHECK(!lost.ok() && !lost.adapter && has_text(lost.errors, "no adapter recognises") &&
          has_text(lost.errors, "architecture 'llama'") && has_text(lost.errors, "dsv41, glimmer, hy41"));
    CHECK(has_text(route_session(unknown, "gpt", registry).errors, "no adapter is registered for the family 'gpt'"));
    CHECK(has_text(route_session(ExecutionConfig{}, {}, registry).errors, "no model is named"));
    AdapterRegistry empty;
    CHECK(has_text(route_session(unknown, {}, empty).errors, "registered: none"));
    // Named, though the adapter does not recognise the file: used, with a warning.
    const SessionRoute forced = route_session(unknown, "hy41", registry);
    CHECK(forced.ok() && has_text(forced.warnings, "it is used because it was named"));
    // Two adapters claim one model: the first by family id, with a warning.
    registry.register_adapter(std::make_shared<FakeAdapter>(family_caps("alpha"), "llama"));
    registry.register_adapter(std::make_shared<FakeAdapter>(family_caps("beta"), "llama"));
    const SessionRoute twice = route_session(unknown, {}, registry);
    CHECK(twice.ok() && twice.capabilities.family_id == "alpha" && has_text(twice.warnings, "alpha, beta"));
}

void test_fitq_architecture_and_policy(const TempDir& tmp) {
    // FITQ 2.0 checkpoint folder (fitq_manifest.json)
    const fs::path v2_dir = tmp.path / "fitq_v2_model";
    fs::create_directories(v2_dir);
    const fs::path v2_manifest = v2_dir / "fitq_manifest.json";
    {
        std::ofstream f(v2_manifest, std::ios::binary);
        f << "{\"format\":\"FITQ\",\"meta\":{\"model\":{\"model_type\":\"qwen4_moe\"},"
             "\"snapshot\":\"2.0\"},\"tensors\":{},\"tile_order\":\"input_major\",\"version\":2}";
    }
    const auto a2 = read_fitq_architecture(v2_dir.string());
    CHECK(a2.has_value() && *a2 == "qwen4_moe");
    const auto a2m = read_fitq_architecture(v2_manifest.string());
    CHECK(a2m.has_value() && *a2m == "qwen4_moe");

    // Deprecated FITQ 1.0 binary container (.fitq) must be refused
    const fs::path v1_file = tmp.path / "legacy_v1.fitq";
    {
        std::string hdr = "{\"format\":\"FITQ\",\"meta\":{\"model\":{\"model_type\":\"qwen4_moe\"},"
                          "\"snapshot\":\"1.0.2\"},\"tensors\":{},\"version\":1}";
        while ((16 + hdr.size()) % 64 != 0) hdr.push_back(' ');
        std::ofstream f(v1_file, std::ios::binary);
        f.write("FITQ", 4);
        const uint32_t ver = 1;
        const uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }
    CHECK(!read_fitq_architecture(v1_file.string()).has_value());

    // CLI parser parses --fitq into ExecutionConfig::fitq_path and round-trips via to_argv
    {
        const std::string v2_dir_s = v2_dir.string();
        const std::vector<std::string_view> argv = {"--fitq", v2_dir_s, "--max-context", "8192"};
        const ParseResult pr = parse_cli(argv, EnvLookup{}, ParseOptions{false, false});
        CHECK(pr.ok() && pr.config.fitq_path == v2_dir_s && pr.config.model_path.empty());
        const auto rt = to_argv(pr.config);
        CHECK(std::find(rt.begin(), rt.end(), "--fitq") != rt.end() &&
              std::find(rt.begin(), rt.end(), v2_dir_s) != rt.end());
    }

    // Strict opt-in: ordinary model_path MUST NOT implicitly probe FITQ checkpoints!
    AdapterRegistry registry;
    registry.register_adapter(std::make_shared<FakeAdapter>(family_caps("qwen4"), "qwen4_moe"));
    {
        ExecutionConfig implicit_cfg;
        implicit_cfg.model_path = v2_dir.string();
        const SessionRoute r_imp = route_session(implicit_cfg, {}, registry);
        CHECK(!r_imp.ok() && r_imp.gguf_arch.empty());
    }

    // Explicit opt-in via fitq_path (directory AND manifest path) routes cleanly through AdapterRegistry
    {
        ExecutionConfig c_dir;
        c_dir.fitq_path = v2_dir.string();
        const SessionRoute r_dir = route_session(c_dir, {}, registry);
        CHECK(r_dir.ok() && r_dir.gguf_arch == "qwen4_moe" && r_dir.capabilities.family_id == "qwen4");

        ExecutionConfig c_man;
        c_man.fitq_path = v2_manifest.string();
        const SessionRoute r_man = route_session(c_man, {}, registry);
        CHECK(r_man.ok() && r_man.gguf_arch == "qwen4_moe" && r_man.capabilities.family_id == "qwen4");
    }

    // Conflicting model_path + fitq_path or invalid/FITQ1 fitq_path must be rejected early
    {
        ExecutionConfig c_conflict;
        c_conflict.model_path = (tmp.path / "other.gguf").string();
        c_conflict.fitq_path = v2_dir.string();
        const SessionRoute r_conflict = route_session(c_conflict, {}, registry);
        CHECK(!r_conflict.ok() && has_text(r_conflict.errors, "conflicting weight sources"));

        ExecutionConfig c_v1;
        c_v1.fitq_path = v1_file.string();
        const SessionRoute r_v1 = route_session(c_v1, {}, registry);
        CHECK(!r_v1.ok() && has_text(r_v1.errors, "FITQ 2.0"));
    }

    // Non-FITQ policy must be an exact no-op (no forced spec=2 or expert_cache changes)
    {
        strata::core::FitqCliState st;
        st.spec = 0;
        st.expert_cache = -1;
        st.prefill_chunk = 0;
        st.no_pool = false;
        st.adapt_every = 8;
        st.ple_io = "ram";
        st.ple_io_explicit = true;
        std::string err;
        CHECK(strata::core::apply_fitq_cli_policy(st, err));
        CHECK(st.spec == 0 && st.expert_cache == -1 && st.prefill_chunk == 0 &&
              !st.no_pool && st.adapt_every == 8 && st.ple_io == "ram");
    }

    // Opt-in --fitq populates unset defaults and preserves explicit compatible flags
    {
        strata::core::FitqCliState st;
        st.fitq_path = "/models/qwen4-fitq2";
        st.spec_given = true;
        st.spec = 6;
        st.prefill_given = true;
        st.prefill_chunk = 4096;
        st.adapt_every_given = true;
        st.adapt_every = 0;
        st.ple_io_explicit = true;
        st.ple_io = "mmap";
        std::string err;
        CHECK(strata::core::apply_fitq_cli_policy(st, err));
        CHECK(st.spec == 6 && st.prefill_chunk == 4096 && st.expert_cache == 0 && st.no_pool && st.adapt_every == 0);
    }
    {
        strata::core::FitqCliState st;
        st.fitq_path = "/models/qwen4-fitq2";
        std::string err;
        CHECK(strata::core::apply_fitq_cli_policy(st, err));
        CHECK(st.spec == 2 && st.prefill_chunk == 2048 && st.expert_cache == 0 && st.no_pool && st.adapt_every == 0);
    }

    // Opt-in --fitq rejects conflicting weight sources early
    auto check_policy_reject = [&](auto mutator, std::string_view expected_substr) {
        strata::core::FitqCliState st;
        st.fitq_path = "/models/qwen4-fitq2";
        mutator(st);
        std::string err;
        CHECK(!strata::core::apply_fitq_cli_policy(st, err) && err.find(expected_substr) != std::string::npos);
    };
    check_policy_reject([](auto& s) { s.pack_given = true; }, "--pack");
    check_policy_reject([](auto& s) { s.native_given = true; }, "--native");
    check_policy_reject([](auto& s) { s.ple_gguf_given = true; }, "--ple-gguf");
    check_policy_reject([](auto& s) { s.embd_gguf_given = true; }, "--embd-gguf");
    check_policy_reject([](auto& s) { s.expert_profile_given = true; }, "--expert-profile");
    check_policy_reject([](auto& s) { s.mmap_experts_given = true; }, "--mmap-experts");
    check_policy_reject([](auto& s) { s.lora_given = true; }, "--lora");

    // Opt-in --fitq rejects unsupported explicit settings instead of silently replacing them
    check_policy_reject([](auto& s) { s.expert_cache_given = true; s.expert_cache = 64; }, "--expert-cache");
    check_policy_reject([](auto& s) { s.adapt_every_given = true; s.adapt_every = 4; }, "--adapt-every");
    check_policy_reject([](auto& s) { s.ple_io_explicit = true; s.ple_io = "anon"; }, "--ple-io");
    check_policy_reject([](auto& s) { s.ple_io_explicit = true; s.ple_io = "ram"; }, "--ple-io");
    check_policy_reject([](auto& s) { s.spec_given = true; s.spec = 1; }, "--spec");
    check_policy_reject([](auto& s) { s.prefill_given = true; s.prefill_chunk = 0; }, "--prefill");
}

} // namespace

int main() {
    const TempDir tmp;
    test_defaults();
    test_names();
    test_every_flag();
    test_parallel_modes();
    test_legacy_flags_stay();
    test_control_vectors();
    test_lora(tmp);
    test_illegal_values();
    test_files(tmp);
    test_environment();
    test_capability_switches();
    test_round_trip();
    test_max_context();
    test_argv_entry();
    test_vision_discovery(tmp);
    test_registry();
    test_registry_threads();
    test_static_registration();
    test_gguf_architecture(tmp);
    test_router(tmp);
    test_fitq_architecture_and_policy(tmp);
    std::printf("core_cli_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
