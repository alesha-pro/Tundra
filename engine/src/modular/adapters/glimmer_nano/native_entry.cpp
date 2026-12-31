// SPDX-License-Identifier: MIT
// The native runner still owns the protocol, graphs and token loop. Translate
// only at process start; do not reinterpret a legacy request count as TP.
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/cli_parser.hpp"
#include "tundra/plugins/plugin_api.hpp"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <vector>

#if defined(SM_RUN_glimmer)
TUNDRA_USE_ADAPTER(glimmer)
#elif defined(SM_RUN_nano)
TUNDRA_USE_ADAPTER(nano)
#elif defined(SM_RUN_inkling)
TUNDRA_USE_ADAPTER(inkling)
#else
TUNDRA_USE_ADAPTER(dsv41)
#endif

#ifdef SM_RUN_inkling
int tundra_native_main(int, char**, const tundra::core::ExecutionConfig&);
#else
int tundra_native_main(int, char**);
#endif

#ifdef TUNDRA_NATIVE_ENTRY_NS
namespace TUNDRA_NATIVE_ENTRY_NS {
#else
namespace {
#endif
using namespace tundra::core;
namespace fs = std::filesystem;
using Kind = SpecDecKind;
#if defined(SM_RUN_glimmer)
constexpr auto family = "glimmer";
#elif defined(SM_RUN_nano)
constexpr auto family = "nano";
#elif defined(SM_RUN_inkling)
constexpr auto family = "inkling";
#else
constexpr auto family = "dsv41";
#endif

using Args = std::vector<std::string>;
void require(bool ok, const std::string& error) {
    if (!ok) throw std::invalid_argument(error);
}

struct Options {
    Args args;
    bool has(std::string_view key) const {
        return std::find(args.begin(), args.end(), key) != args.end();
    }
    std::string get(std::string_view key) const {
        const auto it = std::find(args.rbegin(), args.rend(), key);
        if (it == args.rend()) return {};
        require(it != args.rbegin() && !(it-1)->starts_with("--"), std::string(key) + " needs a value");
        return *(it-1);
    }
    std::vector<std::string> get_all(std::string_view key) const {
        std::vector<std::string> out;
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (args[i] != key) continue;
            require(i + 1 < args.size() && !args[i + 1].starts_with("--"), std::string(key) + " needs a value");
            out.push_back(args[++i]);
        }
        return out;
    }
    static bool parse_nonneg_int(std::string_view s, int& out) {
        if (s.empty()) return false;
        int val = 0;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), val);
        if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || val < 0) return false;
        out = val;
        return true;
    }
    static bool parse_id_list(std::string_view v, std::vector<int>& out) {
        out.clear();
        if (v.empty()) return false;
        std::size_t pos = 0;
        while (true) {
            const std::size_t comma = v.find(',', pos);
            const std::string_view part = (comma == std::string_view::npos)
                ? v.substr(pos)
                : v.substr(pos, comma - pos);
            int id = 0;
            if (!parse_nonneg_int(part, id)) return false;
            if (std::find(out.begin(), out.end(), id) != out.end()) return false;
            out.push_back(id);
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
        }
        return !out.empty();
    }
    void drop(std::string_view key) {
        for (auto it = args.begin(); it != args.end();) {
            if (*it != key) { ++it; continue; }
            require(it+1 != args.end() && !(it+1)->starts_with("--"), std::string(key) + " needs a value");
            it = args.erase(it, it+2);
        }
    }
    void set(std::string key, std::string value) {
        drop(key);
        args.push_back(std::move(key));
        args.push_back(std::move(value));
    }
    void ranks(int n, bool ids = false) {
        if (n == 1) return;
        bool has_selector = false;
        bool has_explicit_ids = false;
        bool has_count_gpus = false;
        for (auto flag : {"--gpu-ids", "--devices", "--gpus"}) {
            const auto values = get_all(flag);
            for (const auto& v : values) {
                has_selector = true;
                const bool list = ids || std::string_view(flag) != "--gpus";
                if (list) {
                    std::vector<int> parsed_ids;
                    require(parse_id_list(v, parsed_ids) && static_cast<int>(parsed_ids.size()) == n,
                            std::string(flag) + " disagrees with --tp/--ep");
                    if (std::string_view(flag) != "--gpus") has_explicit_ids = true;
                } else {
                    int count = 0;
                    require(parse_nonneg_int(v, count) && count == n,
                            std::string(flag) + " disagrees with --tp/--ep");
                    has_count_gpus = true;
                }
            }
        }
        if (has_explicit_ids && has_count_gpus && !ids) {
            // Preserve explicit ordered device IDs instead of letting a matching --gpus count overwrite them.
            drop("--gpus");
        }
        if (!has_selector) {
            std::string def;
            if (ids) {
                for (int i = 0; i < n; ++i) {
                    if (i) def += ',';
                    def += std::to_string(i);
                }
            } else {
                def = std::to_string(n);
            }
            set("--gpus", std::move(def));
        }
    }
};

// Prefer an explicit companion. Ambiguity is an error, not a dependence
// on directory enumeration order or on which quantization was installed last.
[[maybe_unused]] std::string companion(const std::string& model, std::string_view prefix) {
    if (model.empty()) return {};
    const fs::path path(model);
    auto dir = fs::is_directory(path) ? path : path.parent_path();
    if (dir.empty()) dir = ".";
    if (!fs::is_directory(dir)) return {};
    std::string found;
    for (const auto& item : fs::directory_iterator(dir)) {
        const auto& p = item.path();
        if (!p.filename().string().starts_with(prefix) || p.extension() != ".gguf" || !item.is_regular_file()) continue;
        require(found.empty(), "multiple matching drafters; select one with --drafter");
        found = p.string();
    }
    return found;
}

[[maybe_unused]] std::string strength(float value) {
    char buffer[48];
    auto result = std::to_chars(buffer, buffer+sizeof(buffer), value);
    return {buffer, result.ptr};
}

void translate(Options& o, ExecutionConfig& c, bool spec, [[maybe_unused]] bool offload,
               [[maybe_unused]] bool tp, [[maybe_unused]] std::optional<ParallelMode> explicit_parallel = std::nullopt) {
    auto* adapter = AdapterRegistry::instance().find_by_family(family);
    require(adapter != nullptr, "missing model adapter");
    auto caps = adapter->capabilities();
#ifdef SM_RUN_dsv41
    // This executable loads DSpark directly. It has no DFly executor.
    caps.native_specdec = Kind::DSpark;
#endif
    if (const auto errors = capability_errors(c, caps); !errors.empty()) throw std::invalid_argument(errors.front());
    require(c.router_plugin_spec.empty(), "--router-plugin requires a pluggable native router");
    require(c.expert_predictor_path.empty(), "--expert-predictor requires a connected in-process expert store");
    require(c.looped_adapter_path.empty(), "--looped-adapter requires a compatible recurrent core, not this fixed schedule");
    require(c.control_vectors.size() <= 1, "this runner accepts one --cvec");
    const auto k = c.specdec_kind;
    require(k == Kind::Off || k == Kind::Auto || k == caps.native_specdec,
            "unsupported --specdec " + std::string(to_string(k)));
    require(k != Kind::Off || c.drafter_path.empty(), "--drafter conflicts with --specdec off");
    if (!c.drafter_path.empty()) {
        require(fs::exists(c.drafter_path), "--drafter not found: " + c.drafter_path);
        spec = true;
    }
    if (!c.expert_profile_path.empty() && c.expert_profile_path != "auto" &&
        c.expert_profile_path != "off" && c.expert_profile_path != "none")
        require(fs::is_regular_file(c.expert_profile_path), "--expert-profile not found: " + c.expert_profile_path);
    if (!c.control_vectors.empty())
        require(fs::is_regular_file(c.control_vectors.front().path), "--cvec not found: " + c.control_vectors.front().path);
    if (c.drafter_path.ends_with(".gguf")) {
        tundra::plugins::ModuleManifest manifest;
        const auto status = tundra::plugins::inspect_gguf_file(c.drafter_path, manifest);
        if (!status) throw std::invalid_argument(status.message);
        require(manifest.drafter_kind.empty() || manifest.drafter_kind == to_string(caps.native_specdec),
                "--drafter kind does not match this runner");
    }
    c.model_path = o.get("--model");
    if (c.model_path.empty()) c.model_path = o.get("--native");
    const bool serve = o.has("--serve") || o.has("--serve-stdio") || o.has("--port");
    if (!c.defaults.vision) {
        o.drop("--mmproj");
        require(!o.has("--image") && !o.has("--images") && !o.has("--encode-image"), "--no-vision conflicts with image input");
    }
    if (!c.defaults.tools || !c.defaults.thinking) {
        // The raw token protocols never parse tool calls or render templates.
        // Only Nano's own --chat path builds a reasoning prompt here.
        require(!o.has("--port"), "tool/thinking policy must be set by the HTTP frontend");
        if (serve) std::fprintf(stderr, "%s: tools and thinking are controlled by the caller supplying token IDs\n", family);
    }
    if (c.max_context > 0) {
        const std::string ctx = std::to_string(c.max_context);
#if defined(SM_RUN_glimmer)
#ifdef SM_RUN_SM86
        o.drop("--max-ctx");
        o.set("--capacity", ctx);
#else
        o.drop("--capacity");
        o.set("--ctx", ctx);
#endif
#elif defined(SM_RUN_nano)
        o.set("--ctx", ctx);
#elif defined(SM_RUN_inkling)
        o.drop("--ctx");
        o.set("--max-context", ctx);
#else
        o.set("--max-context", ctx);
#endif
    }
    const bool nvme = c.offload_tier == OffloadTier::NVMe;
    [[maybe_unused]] const bool ram = c.offload_tier == OffloadTier::RAM;
    [[maybe_unused]] int glimmer_eff_devs = c.tp_degree;
#if defined(SM_RUN_glimmer)
    require(!ram && !nvme, "dense Glimmer supports only --offload vram");
#ifdef SM_RUN_SM86
    require(c.tp_degree >= 1 && c.tp_degree <= 4,
            "--tp: 1, 2, 3 or 4 is expected");
    {
        std::vector<int> explicit_ids;
        for (const auto& v : o.get_all("--gpu-ids")) {
            std::vector<int> ids;
            require(Options::parse_id_list(v, ids) && ids.size() >= 1 && ids.size() <= 4,
                    "--gpu-ids expects 1..4 non-negative distinct device IDs");
            if (!explicit_ids.empty()) require(explicit_ids == ids, "conflicting --gpu-ids flags");
            explicit_ids = std::move(ids);
        }
        int explicit_gpus = -1;
        for (const auto& v : o.get_all("--gpus")) {
            int cnt = 0;
            require(Options::parse_nonneg_int(v, cnt) && cnt >= 1 && cnt <= 4,
                    "--gpus: 1, 2, 3 or 4 is expected, got '" + v + "'");
            if (explicit_gpus >= 0) require(explicit_gpus == cnt, "conflicting --gpus flags");
            explicit_gpus = cnt;
        }
        if (!explicit_ids.empty() && explicit_gpus > 0) {
            require(static_cast<int>(explicit_ids.size()) == explicit_gpus,
                    "--gpus disagrees with --gpu-ids count");
            o.drop("--gpus");
        }
        if (tp) {
            if (!explicit_ids.empty()) {
                require(static_cast<int>(explicit_ids.size()) == c.tp_degree,
                        "--gpu-ids disagrees with --tp");
            }
            if (explicit_gpus > 0) {
                require(explicit_gpus == c.tp_degree,
                        "--gpus disagrees with --tp");
            }
            o.set("--tensor-degree", std::to_string(c.tp_degree));
        }
        glimmer_eff_devs = std::max({c.tp_degree,
                                     explicit_gpus > 0 ? explicit_gpus : 1,
                                     static_cast<int>(explicit_ids.size())});
    }
    const char* draft = "--draft-gguf";
    c.model_path = o.get("--gguf");
    if (o.has("--draft")) { o.set(draft, o.get("--draft")); o.drop("--draft"); }
    if (!c.defaults.vision) o.args.push_back("--no-vision");
    if (!c.defaults.prompt_cache) o.args.push_back("--no-prompt-cache");
#else
    const char* draft = "--draft";
    require(c.tp_degree == 1, "tensor parallelism requires tundra-glimmer-sm86; --gpus on this runner splits layers");
    if (!c.defaults.prompt_cache) o.args.push_back("--no-prompt-cache");
#endif
    if (spec) {
        std::string path = c.drafter_path.empty() ? o.get(draft) : c.drafter_path;
        if (k != Kind::Off && path.empty() && !o.has("--no-draft"))
            path = companion(c.model_path, "dflash-Muse-Glimmer-1.5-30B-");
        const bool packed = c.model_path.empty() && !o.args.empty() && fs::is_directory(fs::path(o.args.front())/"packed-int4-assistant");
        if (k == Kind::Off || (path.empty() && !packed) || o.has("--no-draft")) {
            require(k != Kind::DFlash2, "DFlash-2 needs --drafter or a matching Glimmer sidecar");
            o.drop(draft);
#ifdef SM_RUN_SM86
            if (!o.has("--no-draft")) o.args.push_back("--no-draft");
#endif
        } else if (!path.empty()) {
            require(fs::is_regular_file(path), "DFlash-2 sidecar not found: " + path);
            o.set(draft, path);
        }
    }
#elif defined(SM_RUN_nano)
    const bool gguf = fs::path(c.model_path).extension() == ".gguf";
#ifdef SM_RUN_SM86
    require(c.ep_degree <= 2 && c.tp_degree >= 1 && c.tp_degree <= 4,
            "Nano SM86 supports --tp 1..4 or --ep 2");
    std::string place;
    for (const auto& pv : o.get_all("--placement")) {
        require(pv == "auto" || pv == "split" ||
                pv == "tp" || pv == "tp2" || pv == "tp3" || pv == "tp4",
                "unknown --placement: " + pv);
        if (!place.empty()) require(place == pv, "conflicting --placement flags");
        place = pv;
    }
    {
        std::vector<int> explicit_ids;
        for (const auto& v : o.get_all("--gpu-ids")) {
            std::vector<int> ids;
            require(Options::parse_id_list(v, ids), "--gpu-ids expects non-negative distinct device IDs");
            if (!explicit_ids.empty()) require(explicit_ids == ids, "conflicting --gpu-ids flags");
            explicit_ids = std::move(ids);
        }
        int explicit_count = -1;
        for (const auto& v : o.get_all("--gpus")) {
            int cnt = 0;
            require(Options::parse_nonneg_int(v, cnt) && cnt >= 1 && cnt <= 8,
                    "--gpus disagrees with --tp/--ep");
            if (explicit_count >= 0) require(explicit_count == cnt, "conflicting --gpus flags");
            explicit_count = cnt;
        }
        if (!explicit_ids.empty() && explicit_count > 0) {
            require(static_cast<int>(explicit_ids.size()) == explicit_count,
                    "--gpus disagrees with --gpu-ids count");
            o.drop("--gpus");
        }
    }
    int place_tp = 0;
    if (place == "tp2") place_tp = 2;
    else if (place == "tp3") place_tp = 3;
    else if (place == "tp4") place_tp = 4;
    if (tp) {
        if (c.tp_degree == 1) {
            require(place_tp == 0 && place != "tp", "--tp 1 conflicts with TP --placement");
        } else {
            require(place != "split", "--tp conflicts with --placement split");
            require(place_tp == 0 || place_tp == c.tp_degree, "--tp conflicts with --placement");
        }
    } else if (place_tp >= 2) {
        require(c.ep_degree == 1, "--placement tp conflicts with expert parallelism");
        if (explicit_parallel) {
            require(*explicit_parallel == ParallelMode::TP,
                    "--placement " + place + " conflicts with --parallel");
        }
        c.tp_degree = place_tp;
        c.parallel_mode = ParallelMode::TP;
    }
#else
    require(c.ep_degree <= 2 && c.tp_degree != 2, "Nano supports --tp 4 or --ep 2, not TP2 or EP4");
#endif
    if (c.tp_degree > 1 || c.ep_degree > 1)
        require(!gguf && !nvme && !ram && c.expert_profile_path.empty() && !o.has("--fixed-slots"),
                "Nano parallelism requires resident safetensors");
    if (c.ep_degree == 2) {
        require(!o.has("--gpu-ids") && (!o.has("--gpus") || o.get("--gpus") == "1"),
                "peer EP uses a single trunk GPU and --peer-device");
        if (!o.has("--peer-device")) o.set("--peer-device","1");
    }
#ifdef SM_RUN_SM86
    require(c.drafter_path.empty(), "SM86 Nano uses embedded MTP, not --drafter");
    require(k != Kind::MTP || !gguf, "SM86 MTP requires safetensors");
    if (c.tp_degree == 4) {
        o.ranks(4);
        o.set("--tp", "4");
        o.set("--placement", "tp4");
        if (!o.has("--dense-quant") && o.get("--weights") != "fast")
            o.set("--dense-quant", "q6all");
    } else if (c.tp_degree == 2 || c.tp_degree == 3) {
        o.ranks(c.tp_degree);
        o.set("--tp", std::to_string(c.tp_degree));
        o.set("--placement", c.tp_degree == 2 ? "tp2" : "tp3");
    } else if (ram || nvme) {
        require(!o.has("--peer-device") && o.get("--placement") != "tp4" &&
                o.get("--placement") != "tp3" && o.get("--placement") != "tp2",
                "cannot offload resident Nano ranks");
        if (tp && c.tp_degree == 1) o.set("--tp", "1");
        o.set("--placement", "split");
        if (!gguf) {
            if (!o.has("--dense-quant")) o.set("--dense-quant", "q6all");
            if (!o.has("--split-fast")) o.args.push_back("--split-fast");
        }
        if (nvme) {
            require(!gguf, "NVMe requires static split MXFP4 safetensors");
            o.args.push_back("--nvme-planes");
        }
    } else if (tp && c.tp_degree == 1) {
        o.set("--tp", "1");
    }
    if (!c.defaults.vision && serve && !gguf)
        throw std::invalid_argument("embedded Pixtral cannot be disabled in this native server");
    if (!c.defaults.prompt_cache) o.args.push_back("--no-prompt-cache");
#else
    require(c.tp_degree == 1, "Nano TP4 requires tundra-nemochonk-sm86");
    require(!nvme, "NVMe requires tundra-nemochonk-sm86");
    if (!c.drafter_path.empty()) o.set("--mtp-dir", c.drafter_path);
    if (ram && !o.has("--vram-reserve-gb")) o.set("--vram-reserve-gb", "0.5");
    if (!c.defaults.prompt_cache) o.args.push_back("--no-prompt-cache");
#endif
    if (!c.defaults.thinking) o.set("--reasoning", "none");
    if (spec) {
        const auto pl = o.get("--placement");
        const bool resident = pl == "tp4" || pl == "tp3" || pl == "tp2" || o.has("--peer-device");
        const bool use = k == Kind::MTP || (k == Kind::Auto && (resident || !c.drafter_path.empty()));
        o.set("--mtp", use ? "1" : "0");
    }
#elif defined(SM_RUN_inkling)
    require(c.ep_degree <= 2 && (c.ep_degree == 1 || !o.has("--layer-split")), "Inkling supports only EP2 without layer splitting");
    o.ranks(c.ep_degree);
    if (!c.defaults.vision) o.drop("--vision");
    if (!c.defaults.prompt_cache) o.args.push_back("--no-prompt-cache");
    if (nvme && !o.has("--ssd-experts")) o.args.push_back("--ssd-experts");
    if (offload && !nvme) require(!o.has("--ssd-experts"), "--ssd-experts conflicts with --offload");
    if (ram && !o.has("--vram-reserve-mib")) o.set("--vram-reserve-mib", "512");
    if (offload && !ram && !nvme)
        require(!o.has("--vram-reserve-mib") && !o.has("--ram-experts-gb") && !o.has("--vram-experts-gb"),
                "--offload vram conflicts with explicit Inkling host placement");
    if (spec) {
        auto path = c.drafter_path.empty() ? o.get("--dspark") : c.drafter_path;
        if (k != Kind::Off && path.empty()) path = companion(c.model_path, "dspark-Inkling-2-Mini-");
        if (k == Kind::Off || path.empty()) {
            require(k != Kind::DSpark || fs::path(c.model_path).extension() == ".strata",
                    "DSpark needs --drafter or a matching Inkling sidecar");
            o.drop("--dspark");
            o.set("--draft", k == Kind::Off || fs::path(c.model_path).extension() != ".strata" ? "off" : "dspark");
        } else {
            require(fs::is_regular_file(path), "DSpark sidecar not found: " + path);
            o.set("--dspark", path);
            o.set("--draft", "dspark");
        }
    }
    if (!c.expert_profile_path.empty()) o.drop("--expert-profile");
#else
    require(k != Kind::DFly, "DFly2 B6 weight executor unavailable; native DSpark is not DFly");
    if (!c.drafter_path.empty()) {
        require(!o.has("--dspark") && !o.has("--dspark-gguf"), "select only one DSpark file");
        o.set("--dspark", c.drafter_path);
    } else if (spec && (k == Kind::Off || (!o.has("--dspark") && !o.has("--dspark-gguf"))))
        o.set("--dspark", k == Kind::Off ? "none" : k == Kind::DSpark ? "on" : "auto");
    if (tp) o.set("--tp", std::to_string(c.tp_degree));
    // An explicit card count can describe multiple native groups (e.g.
    // two TP2 pairs). Do not replace it by a list of just the first pair.
    if (c.tp_degree == 3 && !o.has("--cards")) o.set("--cards", "3");
    if (!o.has("--cards") || c.ep_degree > 1) o.ranks(std::max(c.tp_degree, c.ep_degree), true);
    if (c.ep_degree > 1) o.set("--gpu-mode", "peer");
    if (offload) {
        o.set("--mmap-experts", nvme ? "on" : "off");
        if (!nvme) o.set("--ssd-cache","0");
    }
    if (!c.defaults.vision) o.set("--vision","off");
    if (!c.defaults.prompt_cache) {
#ifdef _WIN32
        _putenv_s("STRATA_DS4_REUSE","0");
#else
        setenv("STRATA_DS4_REUSE","0",1);
#endif
    }
    if (!c.expert_profile_path.empty() && !o.has("--profile-readonly")) o.args.push_back("--profile-readonly");
#endif
    if (!c.control_vectors.empty()) {
#if defined(SM_RUN_glimmer) || defined(SM_RUN_nano)
        const auto& v = c.control_vectors.front();
        o.set("--cvec", v.path);
        if (v.scale_explicit) o.set("--cvec-scale", strength(v.scale));
        if (v.layer_begin != 0 || v.layer_end != -1) {
#ifdef SM_RUN_glimmer
            o.set("--cvec-layers", std::to_string((std::max)(1, v.layer_begin)) + ":" + std::to_string(v.layer_end < 0 ? 51 : v.layer_end));
#else
            o.set("--cvec-layers", std::to_string(v.layer_begin));
            o.args.push_back(std::to_string(v.layer_end < 0 ? 39 : v.layer_end));
#endif
        }
        if (c.cvec_start_explicit || c.cvec_start != 1024) o.set("--cvec-start", std::to_string(c.cvec_start));
        if (c.cvec_gate_explicit || c.cvec_gate != "think") o.set("--cvec-gate", c.cvec_gate);
        if (c.cvec_deadline_explicit || c.cvec_deadline != 0) o.set("--cvec-deadline", std::to_string(c.cvec_deadline));
#elif defined(SM_RUN_inkling)
        require(!o.has("--control-bank") && !o.has("--cpu") && c.ep_degree == 1,
                "--cvec requires one GPU and no separate --control-bank");
#else
        throw std::invalid_argument("--cvec is unavailable on this native runner");
#endif
    }
    if (!c.lora_adapters.empty()) {
#if defined(SM_RUN_glimmer)
        for (const auto& item : c.lora_adapters) {
            require(fs::is_regular_file(item.path), "--lora not found: " + item.path);
            if (item.scale != 0.0f) {
                require(glimmer_eff_devs == 1,
                        "--lora is not supported with multi-GPU tensor parallelism on Glimmer in Phase 2A");
            }
            o.args.push_back("--lora");
            o.args.push_back((item.scale_explicit || item.scale != 1.0f)
                                 ? (item.path + ":" + strength(item.scale))
                                 : item.path);
        }
#elif (defined(SM_RUN_nano) && defined(SM_RUN_SM86)) || defined(SM_RUN_dsv41)
        for (const auto& item : c.lora_adapters) {
            require(fs::is_regular_file(item.path), "--lora not found: " + item.path);
            o.args.push_back("--lora");
            o.args.push_back((item.scale_explicit || item.scale != 1.0f)
                                 ? (item.path + ":" + strength(item.scale))
                                 : item.path);
        }
#else
        throw std::invalid_argument("--lora is unavailable on this native runner");
#endif
    }
}
} // namespace

#ifndef TUNDRA_NATIVE_ENTRY_MAIN
#define TUNDRA_NATIVE_ENTRY_MAIN main
#endif
int TUNDRA_NATIVE_ENTRY_MAIN(int argc, char** argv) try {
#ifdef TUNDRA_NATIVE_ENTRY_NS
    using namespace TUNDRA_NATIVE_ENTRY_NS;
#endif
    std::vector<std::string_view> args;
    std::string drafter;
    auto env = [](const char* name) {
        const char* p = std::getenv(name);
        return p && *p;
    };
    bool spec = env("TUNDRA_SPECDEC") || env("STRATA_SPECDEC");
    bool offload = env("TUNDRA_OFFLOAD") || env("STRATA_OFFLOAD");
    bool tp = env("TUNDRA_TP") || env("STRATA_TP");
#if defined(SM_RUN_dsv41) || ((defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86))
    bool tp3 = false, cli_tp = false;
#endif
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
    std::optional<ParallelMode> explicit_parallel;
    bool cli_parallel = false;
    auto parse_sm86_tp_degree = [](std::string_view raw, int& deg_out) -> bool {
        while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
            raw.remove_prefix(1);
        while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
            raw.remove_suffix(1);
        if (!raw.empty() && raw.front() == '+') raw.remove_prefix(1);
        if (raw.empty()) return false;
        int val = 0;
        const auto r = std::from_chars(raw.data(), raw.data() + raw.size(), val);
        if (r.ec != std::errc{} || r.ptr != raw.data() + raw.size()) return false;
        if (val < 1 || val > 4) return false;
        deg_out = val;
        return true;
    };
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string_view token(argv[i]);
        if (token == "--") {
            for (; i < argc; ++i) args.push_back(argv[i]);
            break;
        }
        const auto flag = token.substr(0, token.find('='));
#if defined(SM_RUN_dsv41) || ((defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86))
        // Three-way sharding is native to this runner, not a degree offered
        // by the shared collective backend or other families.
        if (flag == "--tp") {
            require(!cli_tp, "specify --tp once");
            cli_tp = true;
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
            std::string_view tp_raw;
            if (token != flag) {
                tp_raw = token.substr(flag.size() + 1);
                require(!tp_raw.empty(), "--tp: a value is expected");
            } else {
                require(i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--"),
                        "--tp: a value is expected");
                tp_raw = argv[i + 1];
            }
            int deg = 0;
            require(parse_sm86_tp_degree(tp_raw, deg),
                    "--tp: 1, 2, 3 or 4 is expected, got '" + std::string(tp_raw) + "'");
            if (deg == 3) {
                if (token == flag) ++i;
                tp3 = tp = true;
                continue;
            }
#else
            if (token == "--tp=3" || (token == flag && i + 1 < argc && std::string_view(argv[i+1]) == "3")) {
                if (token == flag) ++i;
                tp3 = tp = true;
                continue;
            }
#endif
        }
#endif
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
        if (flag == "--parallel") {
            const std::string_view next = (token != flag)
                ? token.substr(flag.size() + 1)
                : (i + 1 < argc ? std::string_view(argv[i + 1]) : std::string_view{});
            if (const auto mode = parse_parallel_mode(next)) {
                explicit_parallel = *mode;
                cli_parallel = true;
            }
        }
#endif
        if (flag == "--drafter") {
            if (token == flag) {
                require(++i < argc && !std::string_view(argv[i]).starts_with("--"), "--drafter needs a path");
                drafter = argv[i];
            } else drafter = token.substr(flag.size()+1);
            require(!drafter.empty(), "--drafter needs a path");
            continue;
        }
        spec |= flag == "--specdec";
        offload |= flag == "--offload";
        tp |= flag == "--tp";
        if (flag == "--expert-profile" && token != flag) {
            args.push_back(flag);
            args.push_back(token.substr(flag.size()+1));
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
        } else if ((flag == "--gpu-ids" || flag == "--gpus") && token != flag) {
            args.push_back(flag);
            args.push_back(token.substr(flag.size()+1));
#endif
        } else args.push_back(token);
    }
    auto lookup = process_environment();
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
    auto trim_ws = [](std::string_view sv) -> std::string_view {
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) sv.remove_prefix(1);
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) sv.remove_suffix(1);
        return sv;
    };
    if (!cli_tp) {
        std::string env_name, env_val;
        if (auto v = lookup("TUNDRA_TP"); v && !trim_ws(*v).empty()) {
            env_name = "TUNDRA_TP";
            env_val = std::string(trim_ws(*v));
        } else if (auto v2 = lookup("STRATA_TP"); v2 && !trim_ws(*v2).empty()) {
            env_name = "STRATA_TP";
            env_val = std::string(trim_ws(*v2));
        }
        if (!env_val.empty()) {
            int deg = 0;
            require(parse_sm86_tp_degree(env_val, deg),
                    env_name + ": 1, 2, 3 or 4 is expected, got '" + env_val + "'");
            if (deg == 3) { tp3 = tp = true; }
        }
    }
    if (!cli_parallel) {
        auto read_par_env = [&]() -> std::string {
            if (auto v = lookup("TUNDRA_PARALLEL"); v && !trim_ws(*v).empty()) return std::string(trim_ws(*v));
            if (auto v = lookup("STRATA_PARALLEL"); v && !trim_ws(*v).empty()) return std::string(trim_ws(*v));
            return {};
        };
        if (const auto pv = read_par_env(); !pv.empty()) {
            if (const auto mode = parse_parallel_mode(pv)) explicit_parallel = *mode;
        }
    }
    const bool mask_tp_env = tp3;
    EnvLookup effective_env = [lookup, mask_tp_env](std::string_view name) -> std::optional<std::string> {
        if (mask_tp_env && (name == "TUNDRA_TP" || name == "STRATA_TP")) return std::nullopt;
        return lookup(name);
    };
    auto parsed = parse_cli(args, effective_env, {.check_files=false});
#else
    auto parsed = parse_cli(args, lookup, {.check_files=false});
#endif
    if (!parsed.ok()) throw std::invalid_argument(parsed.errors.front());
    auto& c = parsed.config;
#if defined(SM_RUN_dsv41) || ((defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86))
    if (tp3) {
        require(c.ep_degree == 1, "--tp 3 cannot be combined with expert parallelism");
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
        if (explicit_parallel) {
            require(*explicit_parallel == ParallelMode::TP,
                    "--parallel " + std::string(to_string(*explicit_parallel)) + " cannot be combined with --tp 3");
        }
#endif
        c.tp_degree = 3;
        c.parallel_mode = ParallelMode::TP;
    }
#endif
    c.drafter_path = std::move(drafter);
    Options o{std::move(parsed.passthrough)};
#if (defined(SM_RUN_nano) || defined(SM_RUN_glimmer)) && defined(SM_RUN_SM86)
    translate(o, c, spec, offload, tp, explicit_parallel);
#else
    translate(o, c, spec, offload, tp);
#endif
    std::vector<char*> av{argv[0]};
    for (auto& s : o.args) av.push_back(s.data());
    av.push_back(nullptr);
#ifdef SM_RUN_inkling
    return tundra_native_main(int(av.size()-1), av.data(), c);
#else
    return tundra_native_main(int(av.size()-1), av.data());
#endif
} catch (const std::exception& e) {
#ifdef TUNDRA_NATIVE_ENTRY_NS
    using namespace TUNDRA_NATIVE_ENTRY_NS;
#endif
    std::fprintf(stderr, "%s: %s\n", family, e.what());
    return 2;
}
